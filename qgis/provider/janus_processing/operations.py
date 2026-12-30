# SPDX-License-Identifier: GPL-3.0-or-later
"""Janus's own operations (the catalogue's `operations`): downloads, data preparation, the calculator, the classifiers,
vectors and tables. Their descriptors name every input, so the form and the job are made from the parameters alone."""

import csv
import html
import json
import os
from pathlib import Path

from qgis.core import (
    QgsCoordinateReferenceSystem,
    QgsProcessingException,
    QgsProcessingParameterBand,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterCrs,
    QgsProcessingParameterDateTime,
    QgsProcessingParameterExtent,
    QgsProcessingParameterFeatureSource,
    QgsProcessingParameterField,
    QgsProcessingParameterFile,
    QgsProcessingParameterMultipleLayers,
    QgsProcessingParameterNumber,
    QgsProcessingParameterRasterLayer,
    QgsProcessingParameterString,
)

from . import compat, inputs, outputs, params, samples, series, styles
from .algorithm import JanusAlgorithm

KINDS = {"int", "float", "bool", "enum", "text", "multi", "series", "raster", "rasters", "vector", "field", "extent",
         "extent_lonlat", "crs", "date", "month", "file", "ints", "folder", "formula", "layers"}
NAMES = "abcd"    # what the calculator's layers are called
AUTOMATIC = "automatic"    # an option whose value is empty
KEYS = {"text": "EXPRESSION", "area": "EXTENT"}    # a parameter's id: its key in the form
POINTS, POLYGONS = [compat.VECTOR_POINT], [compat.VECTOR_POLYGON]
GEOMETRIES = {("warp", "cutline"): POLYGONS, ("zonal", "vector"): POLYGONS,
              ("train_classifier", "vector"): POINTS + POLYGONS, ("vector_series", "vector"): POINTS + POLYGONS}
SUFFIXES = {"table": (".csv",), "model": (".janusmodel",), "vector": (".gpkg",), "raster": (".tif", ".tiff")}
# outputs written only with a switch of the form on
SWITCHED = {"classify": {"aoa": ("di", "aoa", "lpd", "accuracy")}}
# the outputs asked for unless the user says otherwise, when they are not the first three; and what others need
ASKED = {"official_alerts": ("date", "confidence")}
NOTES = {("official_alerts", o): "Needs a map of change to compare." for o in
         ("agreement", "summary", "classes", "alerts", "lags")} | {("official_alerts", "polygons"): "Of DETER only."}
EVERY_BAND = ("delineate_fields", "ard_chain")    # they find the bands they read by their names
CHAINS = ("tsa_chain", "ard_chain")
ONLINE = {"official_alerts": "the internet, for DETER and for alerts without files",
          "delineate_fields": "the internet, once, to download a model"}
A_LAYER = [AUTOMATIC, *NAMES]


def _say(p, **new):
    return {**p, **new}


def for_qgis(op):
    """The descriptor as this plugin uses it: with the parts of a tool's that its outputs need, and what QGIS does in
    another way left out or said for it."""
    name, listed = op["id"], []
    for p in op["params"]:
        if p["type"] not in KINDS:
            raise params.Unsupported(f"its parameter {p['id']} is of the kind {p['type']}")
        # (a layer of QGIS is one layer of its file already; the format comes from the file's extension)
        if p["id"] == "layer" or p["id"] in SWITCHED.get(name, {}) \
                or (name, p["id"]) in {("areas", "window"), ("save_series", "format")}:
            continue
        if name == "warp" and p["id"] == "format":
            keep = [k for k, o in enumerate(p["options"]) if o != "vrt"]
            p = _say(p, options=[p["options"][k] for k in keep], labels=[p["labels"][k] for k in keep],
                     help="Of a .tif file; a file named .vrt is a virtual raster.")
        if name == "calculate" and p["id"] in ("options.dates_from", "options.grid_from"):
            p = _say(p, type="enum", options=["", *NAMES], labels=["Automatic", *(f"Layer {n}" for n in NAMES)],
                     default="", help="")
        if name == "rasterize" and p["id"] == "vector":
            p = _say(p, label="Vector layer")
        if p["type"] == "formula":
            p = _say(p, help="The layers below are called a, b, c and d: a (its band), a.nir or a.band4 (a band by "
                     "name or number), (a.nir - a.red) / (a.nir + a.red). A series gives a series: median(a), max(a), "
                     "count(a > 0.5) or at(a, 2020) reduce it to an image; a - mean(a) keeps every date.")
        if p["type"] == "enum" and "" in p["options"]:
            p = _say(p, options=[o or AUTOMATIC for o in p["options"]], default=p.get("default") or AUTOMATIC)
        if name == "save_series" and "format" in p.get("when", {}):
            p = _say(p, when=None, help=f"{p.get('help', '')} Of a NetCDF (.nc) or a Zarr only.".strip())
        if name == "stac_series" and p["id"] == "collection":
            p = _say(p, default="sentinel-2-c1-l2a")
        listed.append(p)
    made = []
    switched = {o: s for s, ids in SWITCHED.get(name, {}).items() for o in ids}
    for o in op["outputs"]:
        suffixes = SUFFIXES.get(o["kind"], ())
        if o["kind"] == "raster" and name == "warp":
            suffixes += (".vrt",)
        elif name == "build_vrt":
            suffixes = (".vrt",)
        elif name == "save_series":
            suffixes = (".tif", ".tiff", ".nc", ".zarr")
        elif name == "train_classifier" and o["id"] == "log":
            suffixes = (".log",)
        made.append({**o, "vector": o["kind"] == "vector", "suffixes": suffixes, "when": switched.get(o["id"]),
                     "note": NOTES.get((name, o["id"]))})
    return {**op, "asked": ASKED.get(name), "params": listed, "outputs": made, "input": "operation", "requires": {},
            "folder": any(o["kind"] == "series" for o in made) or name == "tune_tool"}


def key_of(p):
    if p["id"] in KEYS:
        return KEYS[p["id"]]
    return p["id"].replace("options.", "").replace(".", "_").upper()


def _of_type(op, *kinds):
    return [p for p in op["params"] if p["type"] in kinds]


def _is_input(p):
    return p["type"] in ("series", "raster", "rasters", "vector", "folder", "file", "layers")


def _needed(op, p):
    """Whether the form must have it."""
    return not p.get("optional") and p.get("default") is None


def _when(op, p):
    """What the other parameters must say for this one to count, as text."""
    said = []
    for name, values in (p.get("when") or {}).items():
        other = next(q for q in op["params"] if q["id"] == name)
        labels = dict(zip(other.get("options", []), other.get("labels", [])))
        verb = "include" if other["type"] == "multi" else "is"
        said.append(f"{other['label']} {verb} {' or '.join(labels.get(v, str(v)) for v in values)}")
    return f"Used when {' and '.join(said)}." if said else ""


def help_of(op, p):
    return " ".join(t for t in (p.get("help", ""), _when(op, p)) if t)


def _series(add, op, p):
    key, label, needed = key_of(p), p["label"], _needed(op, p)
    text = ("One file per date, or one file with a band per date. The dates come from the file names (or band "
            "descriptions), not from the layer names. Give this or the folder below.")
    add(QgsProcessingParameterMultipleLayers(key, f"{label}: layers open in QGIS, or files", compat.RASTER,
                                             optional=True), " ".join(t for t in (p.get("help", ""), text) if t))
    add(QgsProcessingParameterFile(f"{key}_FOLDER", f"or: folder of the {label[0].lower()}{label[1:]} (one file per "
                                   "date)", compat.FOLDER, optional=True),
        "A folder with one raster per date, the date in each file's name.")
    if key != "SERIES" or not needed:
        return
    if op["id"] not in EVERY_BAND:
        _band(add)
    add(QgsProcessingParameterNumber("QA_BAND", "Quality band (cloud mask)", compat.INTEGER, None, True, 1),
        "The band of each file whose codes mask cloud, shadow, cirrus and snow (not water). Not set: found by its "
        "name, when the files have one.", True)
    add(params.qa_rule(), "How the quality band's values are read.", True)


def _band(add):
    add(QgsProcessingParameterNumber("BAND", "Band (of files with several bands)", compat.INTEGER, 1, True, 1),
        "The band read from each date's file.")
    add(QgsProcessingParameterString("EXPRESSION", "Index or formula instead of a band (NDVI, EVI...)", optional=True),
        "An index by name or a formula of the bands; the files' bands need names.")


def _layers(add, op, p):
    for k, name in enumerate(NAMES):
        add(QgsProcessingParameterMultipleLayers(name.upper(), f"Layer {name}: an image or the files of a series",
                                                 compat.RASTER, optional=True),
            f"What {name} is in the expression. One file, or a series of one file per date.", k > 1)
        add(QgsProcessingParameterFile(f"{name.upper()}_FOLDER", f"or: folder of the series {name}", compat.FOLDER,
                                       optional=True), "A folder with one raster per date.", k > 1)


def add_params(add, op):
    first = [p for p in op["params"] if p["type"] == "formula"]
    for p in first + [p for p in op["params"] if p not in first and p["type"] != "extent"]:
        _add_one(add, op, p)


def _add_one(add, op, p):
    key, label, kind = key_of(p), p["label"], p["type"]
    help_text, advanced, optional = help_of(op, p), bool(p.get("advanced")), not _needed(op, p)
    default = p.get("default")
    if p.get("unit") and kind not in ("int", "float", "enum", "multi", "bool"):
        label = f"{label} ({p['unit']})"
    if kind == "series":
        return _series(add, op, p)
    if kind == "layers":
        return _layers(add, op, p)
    if kind == "raster":
        q = QgsProcessingParameterRasterLayer(key, label, optional=optional)
    elif kind == "rasters":
        # (optional: QGIS is not asked to look at its files, `problem` says when it is missing)
        q = QgsProcessingParameterMultipleLayers(key, f"{label}: layers open in QGIS, or files", compat.RASTER,
                                                 optional=True)
    elif kind == "vector":
        q = QgsProcessingParameterFeatureSource(key, label, GEOMETRIES.get((op["id"], p["id"]), [compat.VECTOR]),
                                                optional=optional)
    elif kind == "field":
        of = next(v for v in op["params"] if v["id"] == p["of"])
        q = QgsProcessingParameterField(key, label, None, key_of(of), compat.ANY_FIELD, False, optional)
    elif kind == "extent_lonlat":
        q = QgsProcessingParameterExtent(key, label.replace(" (longitude, latitude)", ""), optional=optional)
        help_text = "In any CRS: it is turned into longitude and latitude."
    elif kind == "crs":
        q = QgsProcessingParameterCrs(key, label, optional=optional)
    elif kind in ("date", "month"):
        if kind == "month":
            label = f"{label} (any day of it)"
        q = QgsProcessingParameterDateTime(key, label, compat.DATE_ONLY, optional=optional)
    elif kind == "file":
        ext = p.get("ext")
        q = QgsProcessingParameterFile(key, label, compat.FILE, ext or "", optional=optional)
    elif kind == "folder":
        q = QgsProcessingParameterFile(key, label, compat.FOLDER, optional=optional)
    elif kind in ("text", "formula", "ints"):
        q = QgsProcessingParameterString(key, label, default, kind == "formula", optional)
    elif kind == "bool":
        q = QgsProcessingParameterBoolean(key, label, defaultValue=bool(default))
    elif p["id"] == "band" and _of_type(op, "raster"):
        q = QgsProcessingParameterBand(key, label, default, key_of(_of_type(op, "raster")[0]))
    else:    # int, float, enum, multi
        q = params.parameter(p, key)
        if kind in ("int", "float") and default is None:
            q.setFlags(q.flags() | compat.OPTIONAL)
    add(q, help_text, advanced)


def _is_on(op, p, value):
    """Whether the parameter counts, by its `when`; `value(id)` is another's."""
    def holds(now, values):    # (of several options: one of the values is among those chosen)
        return any(v in values for v in now) if isinstance(now, list) else now in values
    return all(holds(value(name), values) for name, values in (p.get("when") or {}).items())


def _ints(text, label):
    try:
        return [int(t) for t in text.replace(";", ",").replace(" ", ",").split(",") if t]
    except ValueError:
        raise QgsProcessingException(f"{label}: whole numbers separated by commas, not {text!r}.") from None


def _nest(job, name, value):
    """job["a"]["b"] = value for "a.b"."""
    *path, last = name.split(".")
    for part in path:
        job = job.setdefault(part, {})
    job[last] = value


class OperationInputs(inputs.Inputs):
    """What an operation reads. The files are found in the main thread (the layers are the project's)."""

    def __init__(self):
        super().__init__()
        self.paths = {}    # a parameter's key: [(path, layer name)] or a folder
        self.projects = {}    # a vector parameter's key: its file, read as it is

    def name(self):
        for found in self.paths.values():
            if found:
                return series.name_of([], found) if isinstance(found, str) else series.name_of(found, None)
        return ""

    def _pair(self, algorithm, parameters, context, key):
        if inputs.given(parameters, f"{key}_FOLDER"):
            self.paths[key] = inputs.folder_of(algorithm, parameters, context, f"{key}_FOLDER")
        elif inputs.given(parameters, key):
            self.paths[key] = series.resolve(parameters.get(key), key, algorithm, parameters, context)

    def read(self, algorithm, parameters, context):
        op = algorithm.tool
        why = problem(op, parameters)
        if why:
            raise QgsProcessingException(why)
        for p in op["params"]:
            key, kind = key_of(p), p["type"]
            if kind == "series":
                self._pair(algorithm, parameters, context, key)
            elif kind == "layers":
                for name in NAMES:
                    self._pair(algorithm, parameters, context, name.upper())
            elif not inputs.given(parameters, key):
                continue
            elif kind == "rasters":
                self.paths[key] = series.resolve(parameters.get(key), key, algorithm, parameters, context)
            elif kind == "raster":
                layer = algorithm.parameterAsRasterLayer(parameters, key, context)
                if layer is None:
                    raise QgsProcessingException(f"{p['label']}: not a layer nor a file QGIS opens.")
                self.paths[key] = [(series.of_layer(layer), layer.name())]
            elif kind == "folder":
                self.paths[key] = inputs.folder_of(algorithm, parameters, context, key)
            elif kind == "file":
                path = algorithm.parameterAsString(parameters, key, context)
                if not os.path.isfile(path):
                    raise QgsProcessingException(f"{path}: no such file.")
                self.paths[key] = [(os.path.abspath(path), None)]
            elif kind == "vector" and op["id"] == "tune_tool" and not inputs.given(parameters, "FIELD"):
                layer = algorithm.parameterAsVectorLayer(parameters, key, context)
                path = layer.source().split("|")[0] if layer else ""
                if not os.path.isfile(path):
                    raise QgsProcessingException("Give the field with the date of the change (only a validation "
                                                 "project of Janus has none to give).")
                self.projects[key] = os.path.abspath(path)

    # -- the job ------------------------------------------------------------------------------------------------

    def _spec(self, key):
        found = self.paths[key]
        return {"paths": [found] if isinstance(found, str) else [path for path, _ in found]}

    def job(self, algorithm, parameters, context, output_dir, work):
        op = algorithm.tool
        job = {"tool": op["id"], "output_dir": str(output_dir)}
        by_id = {p["id"]: p for p in op["params"]}
        for o in op["outputs"]:    # (asking for an output turns its switch on)
            if o["when"]:
                job[o["when"]] = job.get(o["when"], False) or inputs.given(parameters, outputs.key_of(o))

        def value(name):
            return inputs.value_of(algorithm, parameters, context, by_id[name], key_of(by_id[name]))

        for p in op["params"]:
            key, kind = key_of(p), p["type"]
            if kind == "layers":
                job[p["id"]] = {n: self._spec(n.upper()) for n in NAMES if n.upper() in self.paths}
                continue
            if not _is_on(op, p, value):
                continue
            if kind == "extent":
                if inputs.given(parameters, "EXTENT"):
                    found = self.paths["SERIES"]
                    first = series.first_raster(found) if isinstance(found, str) else found[0][0]
                    job["bbox"] = inputs.bbox(algorithm, parameters, context, first)
                continue
            if kind == "series":
                if key in self.paths:
                    job[p["id"]] = self._spec(key)
                    if key == "SERIES":
                        inputs.add_bands(job[p["id"]], algorithm, parameters, context)
                continue
            if kind in ("rasters", "raster", "folder", "file"):
                if key in self.paths:
                    found = self.paths[key]
                    job[p["id"]] = found if isinstance(found, str) else \
                        [path for path, _ in found] if kind == "rasters" else found[0][0]
                continue
            if kind == "bool" or p.get("default") is not None:
                pass    # (they always have a value)
            elif not inputs.given(parameters, key):
                continue
            v = self._value(algorithm, parameters, context, op, p, work)
            if v is not None:
                _nest(job, p["id"], v)
        return job

    def _value(self, algorithm, parameters, context, op, p, work):
        key, kind = key_of(p), p["type"]
        if kind == "vector":
            if key in self.projects:
                return self.projects[key]
            source = algorithm.parameterAsSource(parameters, key, context)
            if source is None:
                raise QgsProcessingException(f"{p['label']}: not a vector layer.")
            fields = [algorithm.parameterAsString(parameters, key_of(f), context) for f in _of_type(op, "field")
                      if f["of"] == p["id"] and inputs.given(parameters, key_of(f))]
            path, count = samples.copy(source, work / f"{key.lower()}.gpkg", fields)
            if not count:
                raise QgsProcessingException(f"{p['label']}: the layer has no feature with a geometry.")
            return path
        if kind == "field":
            return algorithm.parameterAsString(parameters, key, context)
        if kind == "extent_lonlat":
            r = algorithm.parameterAsExtent(parameters, key, context, QgsCoordinateReferenceSystem("EPSG:4326"))
            if r.isNull() or r.isEmpty():
                raise QgsProcessingException(f"{p['label']}: the extent is empty.")
            return [r.xMinimum(), r.yMinimum(), r.xMaximum(), r.yMaximum()]
        if kind == "crs":
            crs = algorithm.parameterAsCrs(parameters, key, context)
            return (crs.authid() or crs.toWkt()) if crs.isValid() else None
        if kind in ("date", "month"):
            date = algorithm.parameterAsDateTime(parameters, key, context).date()
            if not date.isValid():
                raise QgsProcessingException(f"{p['label']}: not a date.")
            return date.toString("yyyy-MM" if kind == "month" else "yyyy-MM-dd")
        if kind == "ints":
            return _ints(algorithm.parameterAsString(parameters, key, context), p["label"])
        v = inputs.value_of(algorithm, parameters, context, p, key)
        if kind in ("text", "formula"):
            v = v.strip()
        return None if v in ("", AUTOMATIC) else v


def problem(op, parameters):
    """Why these values cannot run, else None."""
    for p in op["params"]:
        key, kind = key_of(p), p["type"]
        if kind == "series":
            layers, folder = inputs.given(parameters, key), inputs.given(parameters, f"{key}_FOLDER")
            if layers and folder or _needed(op, p) and not layers and not folder:
                return (f"{p['label']}: give layers or files OR a folder"
                        + (", not both." if layers else "; neither was given."))
        elif kind == "layers":
            for name in NAMES.upper():
                if inputs.given(parameters, name) and inputs.given(parameters, f"{name}_FOLDER"):
                    return f"Layer {name.lower()}: give layers or files OR a folder, not both."
            if not any(inputs.given(parameters, k) for n in NAMES.upper() for k in (n, f"{n}_FOLDER")):
                return "Give at least the layer a."
        elif _needed(op, p) and kind != "extent" and not inputs.given(parameters, key):
            return f"Give: {p['label']}."
    if op["id"] in ("build_series", "build_vrt") and not any(inputs.given(parameters, k) for k in ("FILES", "FOLDER")):
        return "Give the files, or their folder."
    if op["id"] == "official_alerts":
        if not any(inputs.given(parameters, k) for k in ("LIKE", "MAP", "BBOX_LONLAT")):
            return "Give the grid of a raster, a map of change or an area."
        if parameters.get("SOURCE") == "vector" and not (
                inputs.given(parameters, "VECTOR") and inputs.given(parameters, "DATE_FIELD")):
            return "Give the alert polygons and their date field."
    if op["id"] == "rasterize" and str(parameters.get("BURN")) == "attribute" and not inputs.given(parameters, "FIELD"):
        return "Give the field whose value is written."
    return None


def told(value, indent=0, most=20):
    """An operation's answer as lines for the log."""
    pad = "  " * indent
    if isinstance(value, dict):
        for k, v in value.items():
            if v is None or v in ({}, []):
                continue
            simple = not isinstance(v, (dict, list)) or isinstance(v, list) and not isinstance(v[0], (dict, list))
            if simple:
                yield f"{pad}{k}: {_flat(v)}"
            else:
                yield f"{pad}{k}:"
                yield from told(v, indent + 1, most)
    elif isinstance(value, list):
        for v in value[:most]:
            yield pad + _flat(v)
        if len(value) > most:
            yield f"{pad}... {len(value) - most} more"


def _flat(v):
    if isinstance(v, float):
        return f"{v:.6g}"
    if isinstance(v, dict):
        return ", ".join(f"{k} {_flat(x)}" for k, x in v.items() if x is not None)
    if isinstance(v, list):
        return ", ".join(_flat(x) for x in v[:12]) + (f", ... ({len(v)})" if len(v) > 12 else "")
    return str(v)


class OperationAlgorithm(JanusAlgorithm):
    """An operation of the catalogue; `tool` is its descriptor from `for_qgis`."""

    make_inputs = OperationInputs

    def createInstance(self):
        return OperationAlgorithm(self.tool, self.program, self.colormaps)

    def tags(self):
        return ["janus", self.tool["id"], *self.tool["name"].lower().split()]

    def shortHelpString(self):
        op, e = self.tool, html.escape

        def rows(title, items):
            return f"<h3>{title}</h3>" + "".join(f"<p><b>{e(a)}</b>: {e(b)}</p>" for a, b in items if b)

        def text(p):
            if p["type"] == "series":
                return " ".join(t for t in (p.get("help", ""), "Files, layers open in QGIS or a folder; the dates come "
                                            "from the file names.") if t)
            return help_of(op, p) + (f" ({p['unit']})" if p.get("unit") else "")

        needs = "the internet" if op["category"] == "Download data" else ONLINE.get(op["id"])
        needs = f"<p><b>Needs:</b> {needs}.</p>" if needs else ""
        return (f"<p>{e(op['description'])}</p>{needs}"
                + rows("Inputs", [(p["label"], text(p)) for p in op["params"] if _is_input(p)])
                + rows("Parameters", [(p["label"], text(p)) for p in op["params"] if not _is_input(p)]
                       + [params.CORES_HELP])
                + rows("Outputs", outputs.rows(op)) + "<p>Computed by Janus, in another process.</p>")

    def initAlgorithm(self, configuration=None):
        add_params(self._add, self.tool)
        if _of_type(self.tool, "extent"):
            params.add_extent(self._add)
        params.add_cores(self._add)
        outputs.add(self._add, self.tool)

    def _problem(self, parameters, context):
        return problem(self.tool, parameters)

    def _file_lists(self):
        """The parameters whose files are only looked at when the tool runs."""
        layers = [n.upper() for n in NAMES] if _of_type(self.tool, "layers") else []
        return [key_of(p) for p in _of_type(self.tool, "series", "rasters")] + layers

    def _hear(self, event, feedback):
        if event["event"] != "result":
            return
        value = dict(event.get("value") or {})
        if value.get("warning"):
            feedback.pushWarning(value.pop("warning"))
        if self.tool["id"] == "tune_tool":
            value["sets"] = (value.get("sets") or [])[:3]    # (all of them are in the table)
        for line in told(value):
            feedback.pushInfo(line)

    def _tables(self, events, folder):
        """The sets a tuning tried as a table, the best first."""
        report = next((e["path"] for e in events if e["id"] == "report"), None) \
            if self.tool["id"] == "tune_tool" else None
        if report is None:
            return []
        with open(report, encoding="utf-8") as f:
            sets = json.load(f).get("sets") or []
        lines = [{"rank": s.get("rank"), "set": s.get("set"), "kind": s.get("kind"), **s.get("scores", {}),
                  **s.get("params", {})} for s in sets]
        if not lines:
            return []
        path = Path(folder) / "ranking.csv"
        with open(path, "w", encoding="utf-8", newline="") as f:
            made = csv.DictWriter(f, list(dict.fromkeys(k for line in lines for k in line)))
            made.writeheader()
            made.writerows(lines)
        return [outputs.table(path, "Ranking of the parameter sets")]

    def _style(self, path, event, output):
        # (a colormap only where Janus gives one: an image or a mosaic keeps QGIS's colours)
        if event.get("classes") or event.get("colormap"):
            return styles.of(self.colormaps, path, event, output)
        if self.tool["id"] in ("calculate", *CHAINS):
            return styles.of(self.colormaps, path, {**event, "colormap": styles.for_values(path)}, output)
        return None

    def _direct(self, output, dest):
        """What the job says to have Janus write the output straight at `dest`; None: it is moved there."""
        suffix = Path(dest).suffix.lower()
        said = {}
        if self.tool["id"] == "save_series":
            said["format"] = {".nc": "netcdf", ".zarr": "zarr"}.get(suffix, "cog")
        if suffix in (".vrt", ".zarr"):    # (a VRT names its files from where it is; a Zarr is a folder)
            said[output["dst"]] = dest
            if self.tool["id"] == "warp":
                said["format"] = "vrt"
        return said
