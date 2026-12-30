# SPDX-License-Identifier: GPL-3.0-or-later
"""A tool's outputs: the destinations of its form, the delivery of the maps and the folder of a run's results."""

import os
import shutil
from pathlib import Path

from qgis.core import (
    QgsProcessingContext,
    QgsProcessingException,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterFileDestination,
    QgsProcessingParameterFolderDestination,
    QgsProcessingParameterRasterDestination,
    QgsProcessingParameterVectorDestination,
)

from . import compat, styles

# the tools whose outputs are written as folders of files, which the descriptor does not say
FOLDER_WRITTEN = ("coregister", "topocorr", "radcal", "mnf", "level2")
MOST_MAPS = 12    # opened from a folder of results
TIFF = (".tif", ".tiff")
MOST_FILES = 6    # of a series of a file per date; more: the first and the last


def folder_results(tool):
    """Whether a run's results go to one folder: how many there are depends on the run."""
    return tool.get("folder") or tool["id"] in FOLDER_WRITTEN or any(o.get("each") for o in tool["outputs"])


def suffixes(output):
    """The extensions its file may have, the default first."""
    return output.get("suffixes") or ((".gpkg",) if output.get("vector") else TIFF)


class _RasterFile(QgsProcessingParameterRasterDestination):
    """A raster destination whose files are not GeoTIFFs only."""

    def __init__(self, name, label, output, by_default):
        super().__init__(name, label, optional=True, createByDefault=by_default)
        self.output, self.wanted = output, by_default

    def clone(self):
        made = _RasterFile(self.name(), self.description(), self.output, self.wanted)
        made.setFlags(self.flags())
        made.setHelp(self.help())
        made.setDefaultValue(self.defaultValue())
        return made

    def defaultFileExtension(self):
        return suffixes(self.output)[0][1:]

    def createFileFilter(self):
        names = {".tif": "GeoTIFF", ".vrt": "Virtual raster", ".nc": "NetCDF", ".zarr": "Zarr"}
        return ";;".join(f"{names[s]} (*{s})" for s in suffixes(self.output) if s in names)


def fixed(tool):
    """The outputs that each have a destination of their own."""
    return [] if folder_results(tool) else tool["outputs"]


def key_of(output):
    return f"OUTPUT_{output['id'].upper()}"


def _switched_on(tool, output):
    """Whether the output is written with the default parameters."""
    when = output.get("when")
    return not when or bool(next((p.get("default") for p in tool["params"] if p["id"] == when), False))


def by_default(tool):
    """The ids of the outputs asked for unless the user says otherwise: the first three that show."""
    if tool.get("asked"):
        return set(tool["asked"])
    shown = [o["id"] for o in fixed(tool) if not o.get("hidden") and _switched_on(tool, o)]
    return set(shown[:3])


def description(output):
    """What an output's help says."""
    said = [f"Unit: {output['unit']}."] if output.get("unit") else []
    if output.get("kind") == "series":
        return "A folder with a GeoTIFF per date."
    if output.get("kind") in ("table", "model", "file"):
        return {"table": "A CSV table.", "model": "The model, which \"Classify with a model\" applies.",
                "file": "A text file."}[output["kind"]]
    if output.get("series"):
        said.append("A GeoTIFF with a band per " + ("lag." if output["id"] == "r_lags" else "date."))
    elif output.get("bands"):
        said.append("A GeoTIFF with several bands.")
    return " ".join(said) or ("A vector layer (GeoPackage)." if output.get("vector") else "A map.")


def _title(tool, output):
    """An output's name in the help: of one a band, mode or option, which of them."""
    name = output["name"]
    if not output.get("each"):
        return name
    if name != "{}":
        return name.replace("{}", "N")
    label = next((p["label"] for p in tool["params"] if p["id"] == output["each"]), output["each"])
    return f"One map for each of the {label.lower()} chosen"


def rows(tool):
    """[(name, text)] of the help."""
    listed = [(_title(tool, o), description(o)) for o in tool["outputs"]]
    if folder_results(tool):
        listed.insert(0, ("Folder of the results", "Every map the run writes, and its tables. A folder that has files "
                          "gets a subfolder of its own, so nothing is overwritten."))
        listed.insert(1, ("Open the results in QGIS", "The maps are added as layers, in one group."))
    return listed


def add(add_parameter, tool):
    if folder_results(tool):
        add_parameter(QgsProcessingParameterFolderDestination("OUTPUT_FOLDER", "Folder of the results"),
                      "Where the results go. A folder that is not empty gets a new subfolder.")
        add_parameter(QgsProcessingParameterBoolean("LOAD", "Open the results in QGIS", True),
                      "Adds the maps of the folder as layers when the run ends (in the toolbox's window).")
        return
    default = by_default(tool)
    for o in fixed(tool):
        if o.get("vector"):
            p = QgsProcessingParameterVectorDestination(key_of(o), o["name"], optional=True,
                                                        createByDefault=o["id"] in default)
        elif o.get("kind") in ("table", "model", "file"):
            ext = suffixes(o)[0]
            p = QgsProcessingParameterFileDestination(key_of(o), o["name"], f"{o['name']} (*{ext})", optional=True,
                                                      createByDefault=o["id"] in default if tool.get("asked") else o["kind"] != "file")
        elif suffixes(o) != TIFF:
            p = _RasterFile(key_of(o), o["name"], o, o["id"] in default)
        else:
            p = QgsProcessingParameterRasterDestination(key_of(o), o["name"], optional=True,
                                                        createByDefault=o["id"] in default)
        add_parameter(p, " ".join(t for t in (description(o), o.get("note")) if t))
    if any(o.get("kind") == "table" for o in fixed(tool)):
        add_parameter(QgsProcessingParameterBoolean("LOAD", "Open the table in QGIS", True),
                      "Adds the table as a layer when the run ends.")


def _as_geopackage(path):
    """A vector layer Janus wrote in another format, as a GeoPackage beside it."""
    from osgeo import gdal

    made = str(Path(path).with_suffix(".gpkg"))
    if gdal.VectorTranslate(made, str(path), format="GPKG", layerName=Path(path).stem) is None:
        raise QgsProcessingException(f"{path} could not be written as a GeoPackage: {gdal.GetLastErrorMsg()}")
    return made


def deliver(files, feedback):
    """Moves the maps asked for, {id: (made, destination)}, to where the user wants them: each is first brought beside
    its destination (perhaps another disk) and then renamed over it, so no destination is left half written. False when
    cancelled."""
    ready = []    # (part, destination)
    try:
        for made, dest in files.values():
            dest = Path(dest)
            if dest.suffix.lower() == ".gpkg" and Path(made).suffix.lower() != ".gpkg":
                made = _as_geopackage(made)
            dest.parent.mkdir(parents=True, exist_ok=True)
            for suffix in ("", ".aux.xml"):
                source = Path(made + suffix)
                if suffix and not source.is_file():
                    continue
                if feedback.isCanceled():
                    return False
                part = dest.with_name(f"{dest.name}{suffix}.janus-part")
                ready.append((part, Path(str(dest) + suffix)))
                shutil.move(str(source), str(part))
        for part, dest in ready:
            if not dest.name.endswith(".aux.xml"):
                # what GDAL kept about the file that was there (statistics, overviews) is not this one's
                for old in (".aux.xml", ".ovr", ".msk"):
                    Path(str(dest) + old).unlink(missing_ok=True)
            try:
                os.replace(part, dest)
            except OSError as e:
                raise QgsProcessingException(f"{dest} could not be written ({e.strerror}). Is it open, as a layer of "
                                             "QGIS or in another program?") from None
        return True
    except OSError as e:
        raise QgsProcessingException(f"The results could not be written: {e}") from None
    finally:
        for part, _ in ready:
            part.unlink(missing_ok=True)


class RunFolder:
    """The folder a run writes its results in, directly (the VRTs written hold absolute paths): the one asked for when
    it is new or empty, else a subfolder of it named after the tool. `discard` removes what the run made, only."""

    def __init__(self, asked, tool_id):
        path = Path(os.path.abspath(asked))
        self.made = []    # the folders made, the deepest first
        self.was_empty = False
        try:
            if path.is_file():
                raise QgsProcessingException(f"{path} is a file, not a folder.")
            if not path.exists():
                self.made = [p for p in (path, *path.parents) if not p.exists()]
                path.mkdir(parents=True)
                self.path = path
                return
            if not any(path.iterdir()):
                self.path, self.was_empty = path, True
                return
            n = 1
            while True:
                self.path = path / (tool_id if n == 1 else f"{tool_id}_{n}")
                try:
                    self.path.mkdir()
                    self.made = [self.path]
                    return
                except FileExistsError:
                    n += 1
        except OSError as e:
            raise QgsProcessingException(f"{path}: {e}") from None

    def discard(self):
        if self.was_empty:
            for child in self.path.iterdir():
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
            return
        shutil.rmtree(self.path, ignore_errors=True)
        for parent in self.made[1:]:
            try:
                parent.rmdir()
            except OSError:
                break


def _files(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".tif", ".tiff", ".vrt"))


def _bands(path):
    from osgeo import gdal

    ds = gdal.Open(str(path))
    return ds.RasterCount if ds else 1


class Map:
    """A layer to load from a folder of results, and how it looks."""

    def __init__(self, path, name, event=None, vector=False, style=None):
        self.path, self.name, self.event, self.vector, self.style = str(path), name, event or {}, vector, style


def table(path, name):
    """A CSV as a layer, its numbers as numbers."""
    return Map(f"{path}|option:AUTODETECT_TYPE=YES", name, vector=True)


def to_load(tool, events, style, feedback):
    """The layers of a folder of results, in the events' order, styled; says in the log what is left out."""
    found = []
    for e in events:
        if e.get("hidden") or e.get("kind") in ("table", "model", "file"):
            continue
        path = Path(e["path"])
        if e.get("vector"):
            if path.is_file():
                found.append(Map(path, e["name"], e, vector=True))
            continue
        if path.is_dir() or "*" in path.name:
            files = _files(path) if path.is_dir() else sorted(path.parent.glob(path.name))
            if len(files) > MOST_FILES:
                feedback.pushInfo(f"{e['name']}: {len(files)} files, one per date, in {path}; only the first and the "
                                  "last are opened.")
                files = [files[0], files[-1]]
            found.extend(Map(f, f.stem, e) for f in files)
        elif path.is_file():
            found.append(Map(path, e["name"], e))
    if len(found) > MOST_MAPS:
        left = ", ".join(m.name for m in found[MOST_MAPS:])
        feedback.pushInfo(f"Only the first {MOST_MAPS} maps are opened; the others are in the folder: {left}.")
        found = found[:MOST_MAPS]
    for m in found:
        if not m.vector:
            # a file of all the bands of a date (a corrected series, surface reflectance) keeps QGIS's colours
            every_band = (Path(m.event["path"]).is_dir() or tool["id"] == "level2") and _bands(m.path) >= 3
            if not every_band:
                m.style = style(m.path, m.event, None)
    return found


def load(context, algorithm, key, maps, group):
    """Has QGIS load the maps when the run ends (only the toolbox, batch or runAndLoadResults do load them)."""
    for k, m in enumerate(maps):
        details = QgsProcessingContext.LayerDetails(m.name, context.project(), key,
                                                    compat.VECTOR_HINT if m.vector else compat.RASTER_HINT)
        details.forceName = True
        if hasattr(details, "groupName"):
            details.groupName = group
        details.layerSortKey = len(maps) - k    # (the first output on top)
        colormap, scale, classes, segments = m.style or (None, None, None, None)
        details.setPostProcessor(styles.Painted(algorithm, key, m.name, colormap, scale, classes, segments))
        context.addLayerToLoadOnCompletion(m.path, details)
