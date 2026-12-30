# SPDX-License-Identifier: GPL-3.0-or-later
"""What a run reads: the checks of a form's values, the files of its inputs and the job given to `janus run`."""

import os
from pathlib import Path

from qgis.core import (
    NULL,
    QgsCoordinateReferenceSystem,
    QgsProcessingException,
    QgsVectorLayer,
)

from . import params, samples, series


def given(parameters, name):
    value = parameters.get(name)
    if isinstance(value, (str, list, tuple)):
        return len(value) > 0
    return value is not None and value != NULL    # (an empty box of the window gives NULL)


def _one_of(parameters, key, what):
    """The message when not exactly one of a pair (layers or files, folder) was given, else None."""
    layers, folder = given(parameters, key), given(parameters, f"{key}_FOLDER")
    if layers == folder:
        return (f"Give {what} as layers or files OR as a folder"
                + (", not both." if layers else ": neither was given."))
    return None


def _enum(algorithm, parameters, context, name):
    return algorithm.parameterAsEnumString(parameters, name.upper(), context)


def problem(algorithm, parameters, context):
    """Why these values cannot run, else None."""
    tool = algorithm.tool
    kind = params.input_kind(tool)
    if kind == "series":
        why = _one_of(parameters, "SERIES", "the time series")
        if why:
            return why
    elif kind == "layers":
        maps = parameters.get("MAPS")
        if not given(parameters, "MAPS") or isinstance(maps, str) or isinstance(maps, (list, tuple)) and len(maps) < 2:
            return "Give two maps or more."
    elif not given(parameters, next(params.key_of(p) for p in tool["params"] if p["type"] == "folder")):
        return "Give the folder of the Level 1C products."

    ids = {p["id"] for p in tool["params"]}
    for p in params.second_series(tool):
        key = params.key_of(p)
        if params.needs_second(tool["id"], lambda i: _enum(algorithm, parameters, context, i)):
            why = _one_of(parameters, key, p["label"].lower())
            if why:
                return why

    taken = params.sampled(tool)
    if taken:
        layer, field = given(parameters, "SAMPLES"), given(parameters, "SAMPLES_FIELD")
        if taken == "required" and not layer:
            return "Give the places with a class: a layer of points or polygons."
        if layer != field and (layer or taken == "required"):
            return "Give the field of the samples that holds the class."
        if field and not layer:
            return "A class field was chosen with no samples."

    for p in params.shown_params(tool, algorithm.folder_results):
        # (not given at all, it takes its default)
        if p["type"] == "multi" and parameters.get(params.key_of(p)) in ([], (), ""):
            return f"Choose at least one of \"{p['label']}\"."
    if {"y_mode", "y_file"} <= ids and _enum(algorithm, parameters, context, "y_mode") == "file" \
            and not given(parameters, "Y_FILE"):
        return "Give the CSV of the driver."
    if {"dem_source", "dem"} <= ids and _enum(algorithm, parameters, context, "dem_source") == "file" \
            and not given(parameters, "DEM"):
        return "Give the DEM file, or choose a Copernicus DEM as the source."
    return None


class Inputs:
    """The files of a run, read in the main thread (the layers are the project's)."""

    def __init__(self):
        self.items, self.folder = [], None    # the series: [(path, layer name)] or a folder
        self.second = None    # the other series: its paths
        self.maps, self.scenes = [], None    # agreement's maps; level2's folder
        self.files = {}    # parameter id: path
        self.region = None    # (features, crs) of a vector noise region

    def name(self):
        """What the run's layers are grouped under."""
        if self.maps:
            return series.name_of(self.maps, None)
        if self.scenes:
            return Path(self.scenes).name
        return series.name_of(self.items, self.folder)

    def read(self, algorithm, parameters, context):
        why = problem(algorithm, parameters, context)
        if why:
            raise QgsProcessingException(why)
        tool = algorithm.tool
        kind = params.input_kind(tool)
        if kind == "series":
            if given(parameters, "SERIES_FOLDER"):
                self.folder = folder_of(algorithm, parameters, context, "SERIES_FOLDER")
            else:
                self.items = series.resolve(parameters.get("SERIES"), "SERIES", algorithm, parameters, context)
                if not self.items:
                    raise QgsProcessingException("The time series has no file.")
        elif kind == "layers":
            self.maps = series.resolve(parameters.get("MAPS"), "MAPS", algorithm, parameters, context)
            if len(self.maps) < 2:
                raise QgsProcessingException("Give two maps or more.")
        else:
            key = next(params.key_of(p) for p in tool["params"] if p["type"] == "folder")
            self.scenes = folder_of(algorithm, parameters, context, key)
        self._second(algorithm, parameters, context)
        self._files(algorithm, parameters, context)

    def _second(self, algorithm, parameters, context):
        tool = algorithm.tool
        for p in params.second_series(tool):
            if not params.needs_second(tool["id"], lambda i: _enum(algorithm, parameters, context, i)):
                continue
            key = params.key_of(p)
            if given(parameters, f"{key}_FOLDER"):
                self.second = [folder_of(algorithm, parameters, context, f"{key}_FOLDER")]
            else:
                self.second = [path for path, _ in series.resolve(parameters.get(key), key, algorithm, parameters,
                                                                  context)]
                if not self.second:
                    raise QgsProcessingException(f"{p['label']}: no file.")

    def _files(self, algorithm, parameters, context):
        for p in algorithm.tool["params"]:
            key = params.key_of(p)
            if p["type"] != "file" or not given(parameters, key):
                continue
            picker = params.FILES.get(p["id"])
            if picker is None:
                path = algorithm.parameterAsString(parameters, key, context)
                if not os.path.isfile(path) and not path.startswith("/vsi"):
                    raise QgsProcessingException(f"{path}: no such file.")
                self.files[p["id"]] = os.path.abspath(path) if os.path.isfile(path) else path
                continue
            layer = (algorithm.parameterAsRasterLayer if picker == "raster" else algorithm.parameterAsLayer)(
                parameters, key, context)
            if layer is None:
                raise QgsProcessingException(f"{p['label']}: not a layer nor a file QGIS opens.")
            if isinstance(layer, QgsVectorLayer):
                self.region = (samples.collect(layer), layer.crs())
                if not self.region[0]:
                    raise QgsProcessingException(f"{p['label']}: the layer has no feature.")
                self.files[p["id"]] = None    # (written beside the job)
            else:
                self.files[p["id"]] = series.of_layer(layer)

    # -- the job ------------------------------------------------------------------------------------------------

    def job(self, algorithm, parameters, context, output_dir, work):
        tool = algorithm.tool
        kind = params.input_kind(tool)
        job = {"tool": tool["id"], "params": {}, "output_dir": str(output_dir)}
        if kind == "series":
            job["series"] = self._series_spec(algorithm, parameters, context)
            roles = self._roles(algorithm, parameters, context)
            if roles:
                job["roles"] = roles
            if given(parameters, "EXTENT"):
                job["bbox"] = self._bbox(algorithm, parameters, context)
        elif kind == "layers":
            job["maps"] = [path for path, _ in self.maps]
        values = job["params"]
        for p in params.shown_params(tool, algorithm.folder_results):
            if p["type"] == "file":
                if p["id"] not in self.files:
                    continue
                path = self.files[p["id"]]
                if path is None:
                    path = samples.write(work / "region.gpkg", *self.region)
                values[p["id"]] = path
            else:
                values[p["id"]] = value_of(algorithm, parameters, context, p, params.key_of(p))
        if kind == "folder":
            values[next(p["id"] for p in tool["params"] if p["type"] == "folder")] = self.scenes
        for name in params.switches(tool, algorithm.folder_results):
            values[name] = any(given(parameters, f"OUTPUT_{o['id'].upper()}")
                               for o in tool["outputs"] if o.get("when") == name)
        if self.second:
            job["coarse"] = {"paths": self.second}
        if params.sampled(tool) and given(parameters, "SAMPLES"):
            source = algorithm.parameterAsSource(parameters, "SAMPLES", context)
            if source is None:
                raise QgsProcessingException("The samples are not a layer of points or polygons.")
            field = algorithm.parameterAsString(parameters, "SAMPLES_FIELD", context)
            found = samples.collect(source, field)
            if not found:
                raise QgsProcessingException(f"No feature of the samples has a class in {field!r}.")
            job["vector"] = samples.write(work / "samples.gpkg", found, source.sourceCrs(), True)
            job["field"] = samples.CLASS
        if params.takes_date(tool) and given(parameters, "DATE"):
            date = algorithm.parameterAsDateTime(parameters, "DATE", context)
            if date.isValid():
                job["date"] = date.date().toString("yyyy-MM-dd")
        return job

    def _series_spec(self, algorithm, parameters, context):
        spec = {"paths": [self.folder] if self.folder else [path for path, _ in self.items]}
        if params.wants_band(algorithm.tool):
            _add_band(spec, algorithm, parameters, context)
        if params.wants_qa(algorithm.tool):
            _add_qa(spec, algorithm, parameters, context)
        return spec

    def _roles(self, algorithm, parameters, context):
        requires = algorithm.tool["requires"]
        roles = {}
        for role in [*(requires.get("bands") or []), *(requires.get("optional_bands") or [])]:
            key = f"ROLE_{role.upper()}"
            if given(parameters, key):
                roles[role] = algorithm.parameterAsInt(parameters, key, context)
        return roles

    def _bbox(self, algorithm, parameters, context):
        return bbox(algorithm, parameters, context,
                    series.first_raster(self.folder) if self.folder else self.items[0][0])


def _add_band(spec, algorithm, parameters, context):
    if given(parameters, "BAND"):
        spec["band"] = algorithm.parameterAsInt(parameters, "BAND", context)
    expression = algorithm.parameterAsString(parameters, "EXPRESSION", context).strip()
    if expression:
        spec["expression"] = expression


def _add_qa(spec, algorithm, parameters, context):
    if given(parameters, "QA_BAND"):
        spec["qa_band"] = algorithm.parameterAsInt(parameters, "QA_BAND", context)
        rule = algorithm.parameterAsEnumString(parameters, "QA_RULE", context)
        if rule and rule != "automatic":
            spec["qa_rule"] = rule


def add_bands(spec, algorithm, parameters, context):
    """The band, the index and the quality band the form gives, in a series of the job."""
    _add_band(spec, algorithm, parameters, context)
    _add_qa(spec, algorithm, parameters, context)


def bbox(algorithm, parameters, context, path):
    """The form's extent in the CRS of the series, whose first raster is `path`: [xmin, ymin, xmax, ymax]."""
    from osgeo import gdal

    try:
        ds = gdal.Open(path) if path else None
    except RuntimeError as e:
        raise QgsProcessingException(f"{path}: {e}") from None
    if ds is None:
        raise QgsProcessingException("The extent needs a series GDAL can open to learn its CRS.")
    wkt = ds.GetProjection()
    crs = QgsCoordinateReferenceSystem.fromWkt(wkt) if wkt else QgsCoordinateReferenceSystem()
    r = algorithm.parameterAsExtent(parameters, "EXTENT", context, crs)
    if r.isNull() or r.isEmpty():
        raise QgsProcessingException("The extent is empty.")
    return [r.xMinimum(), r.yMinimum(), r.xMaximum(), r.yMaximum()]


def decimal_year(date):
    """A QDate as a decimal year; Janus takes the series' date nearest to it."""
    if not date.isValid():
        raise QgsProcessingException("Not a date.")
    return date.year() + (date.dayOfYear() - 1) / date.daysInYear()


def folder_of(algorithm, parameters, context, key):
    folder = algorithm.parameterAsString(parameters, key, context)
    if not folder.startswith("/vsi"):
        folder = os.path.abspath(folder)
        if not os.path.isdir(folder):
            raise QgsProcessingException(f"{folder}: no such folder.")
    return folder


def value_of(algorithm, parameters, context, p, key):
    kind = p["type"]
    if params.is_moment(p):
        return decimal_year(algorithm.parameterAsDateTime(parameters, key, context).date()) \
            if given(parameters, key) else 0.0
    if kind == "bool":
        return algorithm.parameterAsBool(parameters, key, context)
    if kind == "int":
        return algorithm.parameterAsInt(parameters, key, context)
    if kind == "float":
        return algorithm.parameterAsDouble(parameters, key, context)
    if kind == "enum":
        chosen = algorithm.parameterAsEnumString(parameters, key, context)
        return next((o for o in p["options"] if params.stored(o) == chosen), chosen)
    if kind == "multi":
        return algorithm.parameterAsEnumStrings(parameters, key, context)
    return algorithm.parameterAsString(parameters, key, context)
