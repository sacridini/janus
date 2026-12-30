# SPDX-License-Identifier: GPL-3.0-or-later
"""A tool of Janus's catalogue: its form made from the descriptor, its run `janus run` on a job."""

import html
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from qgis.core import (
    NULL,
    QgsCoordinateReferenceSystem,
    QgsProcessingAlgorithm,
    QgsProcessingException,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterEnum,
    QgsProcessingParameterExtent,
    QgsProcessingParameterFile,
    QgsProcessingParameterMultipleLayers,
    QgsProcessingParameterNumber,
    QgsProcessingParameterRasterDestination,
    QgsProcessingParameterString,
    QgsProcessingUtils,
)
from qgis.PyQt.QtGui import QIcon

from . import compat, process, series, settings, styles

HERE = Path(__file__).parent
SITE = "https://github.com/sacridini/janus"

KINDS = ("int", "float", "bool", "enum", "text")
# the keys the form has of its own: a tool's parameter of one of these names gets the prefix P_
RESERVED = {"SERIES", "SERIES_FOLDER", "BAND", "EXPRESSION", "QA_BAND", "QA_RULE", "EXTENT", "THREADS"}
QA_RULES = {
    "automatic": "Automatic (from the band's name: QA_PIXEL, SCL or Fmask)",
    "fmask": "Fmask",
    "landsat_c2": "Landsat Collection 2 (QA_PIXEL)",
    "scl": "Sentinel-2 Scene Classification (SCL)",
    "hls_fmask": "HLS Fmask",
    "nonzero": "Any non-zero value",
}


class Unsupported(Exception):
    """A tool this plugin cannot make a form for yet."""


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def key_of(param):
    key = param["id"].upper()
    return f"P_{key}" if key in RESERVED or key.startswith(("OUTPUT_", "ROLE_")) else key


def check_supported(tool):
    """Raises Unsupported when the form of a tool cannot be made."""
    if tool.get("input") not in (None, "series"):
        raise Unsupported(f"it reads {tool['input']}, not a series")
    for p in tool["params"]:
        if p["type"] not in KINDS:
            raise Unsupported(f"its parameter {p['id']} is of the kind {p['type']}")
    for o in tool["outputs"]:
        if o.get("each") or o.get("bands") or o.get("when"):
            raise Unsupported(f"its output {o['id']} depends on the parameters")
    if not map_outputs(tool):
        raise Unsupported("it writes no map")


def map_outputs(tool):
    return [o for o in tool["outputs"] if not o.get("series") and not o.get("vector")]


def requirements(tool):
    r, out = tool["requires"], []
    if r.get("time") == "annual":
        out.append("an annual series (one value per year)")
    elif r.get("time") == "regular":
        out.append("a regular time step")
    out.append(f"at least {r['min_dates']} dates")
    if r.get("min_per_year"):
        out.append(f"at least {r['min_per_year']} dates per year")
    if r.get("bands"):
        out.append(f"several bands per date ({', '.join(r['bands'])})")
    return out


class JanusAlgorithm(QgsProcessingAlgorithm):
    def __init__(self, tool, program, colormaps):
        super().__init__()
        self.tool, self.program, self.colormaps = tool, program, colormaps
        self._items, self._folder, self._maps, self._why = [], None, [], None

    def createInstance(self):
        return JanusAlgorithm(self.tool, self.program, self.colormaps)

    def name(self):
        return self.tool["id"]

    def displayName(self):
        return self.tool["name"]

    def group(self):
        return self.tool["category"]

    def groupId(self):
        return slug(self.tool["category"])

    def tags(self):
        return ["janus", "zeit", "time series", self.tool["id"]]

    def shortDescription(self):
        return self.tool["description"].split(". ")[0] + "."

    def helpUrl(self):
        return SITE

    def icon(self):
        return QIcon(self.svgIconPath())

    def svgIconPath(self):
        return str(HERE / "icon.svg")

    def canExecute(self):
        if Path(self.program).is_file():
            return True, ""
        return False, f"Janus is no longer at {self.program}. Reload the plugin, or install Janus again."

    def shortHelpString(self):
        t = self.tool
        e = html.escape

        def rows(title, items):
            return f"<h3>{title}</h3>" + "".join(f"<p><b>{e(a)}</b>: {e(b)}</p>" for a, b in items)

        inputs = [
            ("Time series", "The files of the series, one per date, or one file of a band per date: layers open in QGIS "
             "or files; or the folder that holds them. The dates are read from the FILE names (or, of a file of "
             "several bands, from the band descriptions), not from the layers' names."),
        ]
        if not t["requires"].get("bands"):
            inputs.append(("Band, expression", "For files of several bands: the band read, or an index (NDVI, EVI, "
                           "NBR...) or a formula of the bands (b4, nir, red...), which needs band names."))
        inputs.append(("Quality band", "The band of each file that masks cloud, shadow, cirrus and snow (not water). "
                       "Not set: the tool finds it by its name when it can."))
        inputs.append(("Extent", "Only this area is computed."))
        params = [(p["label"], p["help"] + (f" ({p['unit']})" if p.get("unit") else "")) for p in t["params"]]
        outputs = [(o["name"], f"Unit: {o['unit']}." if o.get("unit") else "A map.") for o in map_outputs(t)]
        threads = [("CPU cores to use", "The most processor cores this run uses. The default is set in Plugins > Janus "
                    "> Settings, three quarters of the cores unless changed.")]
        return (f"<p>{e(t['description'])}</p><p><b>Needs:</b> {e('; '.join(requirements(t)))}.</p>"
                + rows("Inputs", inputs) + rows("Parameters", params + threads) + rows("Outputs", outputs)
                + "<p>Computed by Janus, in another process.</p>")

    # -- the form ---------------------------------------------------------------------------------------------------

    def _add(self, p, help_text="", advanced=False):
        if advanced:
            p.setFlags(p.flags() | compat.ADVANCED)
        p.setHelp(help_text)
        self.addParameter(p)

    def initAlgorithm(self, configuration=None):
        requires = self.tool["requires"]
        roles = [*(requires.get("bands") or []), *(requires.get("optional_bands") or [])]
        self._add(QgsProcessingParameterMultipleLayers("SERIES", "Time series: layers open in QGIS, or files",
                                                       compat.RASTER, optional=True),
                  "One file per date, or one file with a band per date. The dates come from the file names (or band "
                  "descriptions), not from the layer names. Give this or the folder below.")
        self._add(QgsProcessingParameterFile("SERIES_FOLDER", "or: folder of the series (one file per date)",
                                             compat.FOLDER, optional=True),
                  "A folder with one raster per date, the date in each file's name.")
        if not roles:
            self._add(QgsProcessingParameterNumber("BAND", "Band (of files with several bands)", compat.INTEGER, 1,
                                                   True, 1), "The band read from each date's file.")
            self._add(QgsProcessingParameterString("EXPRESSION", "Index or formula instead of a band (NDVI, EVI...)",
                                                   optional=True),
                      "An index by name or a formula of the bands; the files' bands need names.")
        for role in roles:
            optional = role in (requires.get("optional_bands") or [])
            self._add(QgsProcessingParameterNumber(f"ROLE_{role.upper()}",
                                                   f"{role.upper() if len(role) < 4 else role.title()} band "
                                                   "(automatic from the band names)", compat.INTEGER, None, True, 1),
                      "Only needed when the band names do not tell it." + (" Optional." if optional else ""), True)
        self._add(QgsProcessingParameterNumber("QA_BAND", "Quality band (cloud mask)", compat.INTEGER, None, True, 1),
                  "The band of each file whose codes mask cloud, shadow, cirrus and snow (not water). Not set: found by "
                  "its name, when the files have one.")
        rule = QgsProcessingParameterEnum("QA_RULE", "Quality band codes", list(QA_RULES), False, "automatic", True,
                                          True)
        rule.setMetadata({"widget_wrapper": {"class": f"{__package__}.widgets.LabelledEnum",
                                             "labels": list(QA_RULES.values())}})
        self._add(rule, "How the quality band's values are read.")
        for k, p in enumerate(self.tool["params"]):
            self._add(self._parameter(p), p["help"], k >= 4)
        self._add(QgsProcessingParameterExtent("EXTENT", "Only this extent", optional=True),
                  "In any CRS; the whole series when not set.")
        cores = settings.cores()
        self._add(QgsProcessingParameterNumber("THREADS", f"CPU cores to use (this computer has {cores})",
                                               compat.INTEGER, settings.default_threads(), False, 1, cores),
                  "The most processor cores this run uses at the same time.")
        for k, o in enumerate(map_outputs(self.tool)):
            self._add(QgsProcessingParameterRasterDestination(f"OUTPUT_{o['id'].upper()}", o["name"], optional=True,
                                                              createByDefault=k < 3),
                      f"Unit: {o['unit']}." if o.get("unit") else "")

    @staticmethod
    def _parameter(p):
        key, label, default = key_of(p), p["label"], p.get("default")
        if p.get("unit"):
            label = f"{label} ({p['unit']})"
        if p["type"] == "bool":
            return QgsProcessingParameterBoolean(key, label, defaultValue=default)
        if p["type"] == "enum":
            options = p["options"]
            q = QgsProcessingParameterEnum(key, label, options, False, default, False, True)
            q.setMetadata({"widget_wrapper": {"class": f"{__package__}.widgets.LabelledEnum",
                                              "labels": p.get("labels") or options}})
            return q
        if p["type"] in ("int", "float"):
            q = QgsProcessingParameterNumber(key, label, compat.INTEGER if p["type"] == "int" else compat.DOUBLE,
                                             default)
            if p.get("min") is not None:
                q.setMinimum(p["min"])
            if p.get("max") is not None:
                q.setMaximum(p["max"])
            if p["type"] == "float":
                # (the form shows 6 decimals unless told: 0.99999999 would be rounded to 1)
                written = [f"{v:.10f}".rstrip("0") for v in (default, p.get("min"), p.get("max")) if v is not None]
                decimals = max(len(v.partition(".")[2]) for v in written)
                if decimals > 6:
                    q.setMetadata({"widget_wrapper": {"decimals": min(decimals, 10)}})
            return q
        return QgsProcessingParameterString(key, label, default, optional=True)

    # -- the checks -------------------------------------------------------------------------------------------------

    def _given(self, parameters, name):
        value = parameters.get(name)
        if isinstance(value, (str, list, tuple)):
            return len(value) > 0
        return value is not None and value != NULL    # (an empty box of the window gives NULL)

    def _one_input(self, parameters):
        """The message when not exactly one of the two inputs was given, else None."""
        layers, folder = self._given(parameters, "SERIES"), self._given(parameters, "SERIES_FOLDER")
        if layers == folder:
            return ("Give the time series as layers or files OR as a folder"
                    + (", not both." if layers else ": neither was given."))
        return None

    def checkParameterValues(self, parameters, context):
        why = self._one_input(parameters)
        if why:
            return False, why
        if not any(self._given(parameters, f"OUTPUT_{o['id'].upper()}") for o in map_outputs(self.tool)):
            return False, "Ask for at least one output."
        checked = dict(parameters)
        # QGIS would load every file of the list as a layer to check it: they are checked when the tool runs
        checked.pop("SERIES", None)
        # a model or a batch saved on a computer with more cores runs on this one's (and says so in the log)
        try:
            if int(checked.get("THREADS")) > settings.cores():
                checked["THREADS"] = settings.cores()
        except (TypeError, ValueError):
            pass
        return super().checkParameterValues(checked, context)

    # -- the run ----------------------------------------------------------------------------------------------------

    def prepareAlgorithm(self, parameters, context, feedback):
        """In the main thread: the layers of the project are read here."""
        # (an error raised here reaches processing.run without its words: it is raised when the tool runs)
        self._folder, self._items, self._why = None, [], None
        try:
            self._read_series(parameters, context)
        except QgsProcessingException as e:
            self._why = str(e)
        return True

    def _read_series(self, parameters, context):
        why = self._one_input(parameters)
        if why:
            raise QgsProcessingException(why)
        if self._given(parameters, "SERIES_FOLDER"):
            folder = self.parameterAsString(parameters, "SERIES_FOLDER", context)
            if not folder.startswith("/vsi"):
                folder = os.path.abspath(folder)
                if not os.path.isdir(folder):
                    raise QgsProcessingException(f"{folder}: no such folder.")
            self._folder = folder
        else:
            self._items = series.resolve(parameters.get("SERIES"), "SERIES", self, parameters, context)
            if not self._items:
                raise QgsProcessingException("The time series has no file.")

    def _job(self, parameters, context, feedback, output_dir):
        requires = self.tool["requires"]
        paths = [self._folder] if self._folder else [path for path, _ in self._items]
        spec = {"paths": paths}
        roles = {}
        if requires.get("bands"):
            for role in [*requires["bands"], *(requires.get("optional_bands") or [])]:
                key = f"ROLE_{role.upper()}"
                if self._given(parameters, key):
                    roles[role] = self.parameterAsInt(parameters, key, context)
        else:
            if self._given(parameters, "BAND"):
                spec["band"] = self.parameterAsInt(parameters, "BAND", context)
            expression = self.parameterAsString(parameters, "EXPRESSION", context).strip()
            if expression:
                spec["expression"] = expression
        if self._given(parameters, "QA_BAND"):
            spec["qa_band"] = self.parameterAsInt(parameters, "QA_BAND", context)
            rule = self.parameterAsEnumString(parameters, "QA_RULE", context)
            if rule and rule != "automatic":
                spec["qa_rule"] = rule
        values = {}
        for p in self.tool["params"]:
            key = key_of(p)
            if p["type"] == "bool":
                values[p["id"]] = self.parameterAsBool(parameters, key, context)
            elif p["type"] == "int":
                values[p["id"]] = self.parameterAsInt(parameters, key, context)
            elif p["type"] == "float":
                values[p["id"]] = self.parameterAsDouble(parameters, key, context)
            elif p["type"] == "enum":
                values[p["id"]] = self.parameterAsEnumString(parameters, key, context)
            else:
                values[p["id"]] = self.parameterAsString(parameters, key, context)
        job = {"tool": self.tool["id"], "series": spec, "params": values, "output_dir": str(output_dir)}
        if roles:
            job["roles"] = roles
        if self._given(parameters, "EXTENT"):
            job["bbox"] = self._bbox(parameters, context)
        return job

    def _bbox(self, parameters, context):
        """The extent in the CRS of the series: [xmin, ymin, xmax, ymax]."""
        from osgeo import gdal

        path = series.first_raster(self._folder) if self._folder else self._items[0][0]
        try:
            ds = gdal.Open(path) if path else None
        except RuntimeError as e:
            raise QgsProcessingException(f"{path}: {e}") from None
        if ds is None:
            raise QgsProcessingException("The extent needs a series GDAL can open to learn its CRS.")
        wkt = ds.GetProjection()
        crs = QgsCoordinateReferenceSystem.fromWkt(wkt) if wkt else QgsCoordinateReferenceSystem()
        r = self.parameterAsExtent(parameters, "EXTENT", context, crs)
        if r.isNull() or r.isEmpty():
            raise QgsProcessingException("The extent is empty.")
        return [r.xMinimum(), r.yMinimum(), r.xMaximum(), r.yMaximum()]

    def processAlgorithm(self, parameters, context, feedback):
        if self._why:
            raise QgsProcessingException(self._why)
        cores = settings.cores()
        threads = self.parameterAsInt(parameters, "THREADS", context)
        if threads > cores:
            feedback.pushWarning(f"{threads} CPU cores were asked for and this computer has {cores}: {cores} are used.")
        threads = max(1, min(threads or settings.default_threads(), cores))
        wanted = {}
        for o in map_outputs(self.tool):
            key = f"OUTPUT_{o['id'].upper()}"
            if self._given(parameters, key):
                dest = self.parameterAsOutputLayer(parameters, key, context)
                if dest:
                    if Path(dest).suffix.lower() not in (".tif", ".tiff"):
                        raise QgsProcessingException(f"{o['name']}: the maps are written as GeoTIFF (.tif), not "
                                                     f"{Path(dest).name}.")
                    wanted[o["id"]] = (key, o, dest)
        if not wanted:
            raise QgsProcessingException("Ask for at least one output.")

        work = Path(tempfile.mkdtemp(prefix="janus_", dir=_temp()))
        try:
            made = self._janus(self._job(parameters, context, feedback, work / "out"), work, threads, feedback)
            if made is None:
                return {}
            lost = [o["name"] for i, (_, o, _) in wanted.items() if i not in made]
            if lost:
                raise QgsProcessingException(f"Janus did not write: {', '.join(lost)}.")
            if not _deliver({i: (made[i]["path"], dest) for i, (_, _, dest) in wanted.items()}, feedback):
                return {}
        finally:
            shutil.rmtree(work, ignore_errors=True)

        self._maps = []
        results = {}
        for i, (key, o, dest) in wanted.items():
            results[key] = dest
            if not context.willLoadLayerOnCompletion(dest):
                continue
            event = made[i]
            classes = event.get("classes")
            colormap = styles.palette(self.colormaps, event.get("colormap") or o.get("colormap"), classes)
            scale = None if classes else styles.limits(dest, colormap["kind"], event.get("range"))
            self._maps.append((dest, key, o["name"], colormap, scale, classes))
        feedback.setProgress(100)
        return results

    def _janus(self, job, work, threads, feedback):
        """Runs `janus run`: its outputs' events by id; None when the user cancelled."""
        file = work / "job.json"    # (the folder of the outputs gets a job.json of the engine's)
        file.write_text(json.dumps(job, ensure_ascii=False, indent=1), encoding="utf-8")
        outputs = {}

        def hear(e):
            kind = e["event"]
            if kind == "start":
                feedback.pushInfo(f"Janus uses up to {e.get('threads')} of {e.get('cores')} CPU cores.")
            elif kind == "progress":
                feedback.setProgress(100 * e.get("share", 0))
                if e.get("text"):
                    feedback.setProgressText(e["text"])
            elif kind == "output":
                outputs[e["id"]] = e
            elif kind == "warning":
                feedback.pushWarning(e.get("message", ""))
            elif kind == "done":
                feedback.pushInfo(f"Janus: {e.get('seconds', 0):.1f} s")
            elif kind == "line":
                (feedback.pushWarning if e["text"].startswith("Warning") else feedback.pushInfo)(e["text"])

        try:
            process.run(self.program, ["run", file, "--threads", threads], work, feedback.isCanceled, hear)
        except process.Cancelled:
            return None
        except process.Failed as e:
            raise QgsProcessingException(str(e)) from None
        except OSError as e:
            raise QgsProcessingException(f"Janus could not be started: {e}") from None
        return outputs

    def postProcessAlgorithm(self, context, feedback):
        """In the main thread: the names, the group and the colours of the layers QGIS is about to load."""
        if self._maps:
            group = f"{self.tool['name']}: {series.name_of(self._items, self._folder)}"
            project = context.project()
            if project:
                k, unique = 1, group
                while project.layerTreeRoot().findGroup(unique) is not None:
                    k += 1
                    unique = f"{group} ({k})"
                group = unique
            temporary = os.path.normcase(os.path.abspath(QgsProcessingUtils.tempFolder()))
            for k, (dest, key, name, colormap, scale, classes) in enumerate(self._maps):
                details = context.layerToLoadOnCompletionDetails(dest)
                # a file the user named keeps QGIS's way of naming it; a temporary one goes by the output's name
                ours = os.path.normcase(os.path.abspath(dest)).startswith(temporary)
                if ours:
                    details.name = name
                    if hasattr(details, "forceName"):
                        details.forceName = True
                if hasattr(details, "groupName"):
                    details.groupName = group
                details.layerSortKey = len(self._maps) - k    # (the first output on top)
                details.setPostProcessor(styles.Painted(self.id(), key, name if ours else None, colormap, scale,
                                                        classes))
        return {}


def _temp():
    folder = Path(QgsProcessingUtils.tempFolder())
    folder.mkdir(parents=True, exist_ok=True)
    return str(folder)


def _deliver(files, feedback):
    """Moves the maps asked for, {id: (made, destination)}, to where the user wants them: each is first brought beside
    its destination (perhaps another disk) and then renamed over it, so no destination is left half written. False when
    cancelled."""
    ready = []    # (part, destination)
    try:
        for made, dest in files.values():
            dest = Path(dest)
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
