# SPDX-License-Identifier: GPL-3.0-or-later
"""A tool of Janus's catalogue: its form made from the descriptor, its run `janus run` on a job."""

import json
import os
import shutil
import tempfile
from pathlib import Path

from qgis.core import (
    QgsProcessingAlgorithm,
    QgsProcessingException,
    QgsProcessingUtils,
)
from qgis.PyQt.QtGui import QIcon

from . import compat, inputs, outputs, params, process, settings, styles

HERE = Path(__file__).parent
SITE = "https://github.com/sacridini/janus"


class JanusAlgorithm(QgsProcessingAlgorithm):
    make_inputs = inputs.Inputs

    def __init__(self, tool, program, colormaps):
        super().__init__()
        self.tool, self.program, self.colormaps = tool, program, colormaps
        self.folder_results = outputs.folder_results(tool)
        self._inputs, self._maps, self._loads, self._why = self.make_inputs(), [], [], None

    def createInstance(self):
        return JanusAlgorithm(self.tool, self.program, self.colormaps)

    def name(self):
        return self.tool["id"]

    def displayName(self):
        return self.tool["name"]

    def group(self):
        return self.tool["category"]

    def groupId(self):
        return params.slug(self.tool["category"])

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
        return params.help_html(self.tool, self.folder_results, outputs.rows(self.tool))

    # -- the form ---------------------------------------------------------------------------------------------------

    def _add(self, p, help_text="", advanced=False):
        if advanced:
            p.setFlags(p.flags() | compat.ADVANCED)
        p.setHelp(help_text)
        self.addParameter(p)

    def initAlgorithm(self, configuration=None):
        params.add_inputs(self._add, self.tool)
        params.add_others(self._add, self.tool)
        params.add_parameters(self._add, self.tool, self.folder_results)
        if params.input_kind(self.tool) == "series":
            params.add_extent(self._add)
        params.add_cores(self._add)
        outputs.add(self._add, self.tool)

    # -- the checks -------------------------------------------------------------------------------------------------

    def _problem(self, parameters, context):
        return inputs.problem(self, parameters, context)

    def _file_lists(self):
        """The parameters whose files are only looked at when the tool runs."""
        return ["SERIES", "MAPS", *(params.key_of(p) for p in params.second_series(self.tool))]

    def checkParameterValues(self, parameters, context):
        why = self._problem(parameters, context)
        if why:
            return False, why
        fixed = outputs.fixed(self.tool)
        if fixed and not any(inputs.given(parameters, outputs.key_of(o)) for o in fixed):
            return False, "Ask for at least one output."
        checked = dict(parameters)
        # QGIS would load every file of the lists as a layer to check them: they are checked when the tool runs
        for name in self._file_lists():
            checked.pop(name, None)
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
        self._inputs, self._maps, self._loads, self._why = self.make_inputs(), [], [], None
        try:
            self._inputs.read(self, parameters, context)
        except QgsProcessingException as e:
            self._why = str(e)
        return True

    def processAlgorithm(self, parameters, context, feedback):
        if self._why:
            raise QgsProcessingException(self._why)
        cores = settings.cores()
        threads = self.parameterAsInt(parameters, "THREADS", context)
        if threads > cores:
            feedback.pushWarning(f"{threads} CPU cores were asked for and this computer has {cores}: {cores} are used.")
        threads = max(1, min(threads or settings.default_threads(), cores))
        run = self._run_folder if self.folder_results else self._run_maps
        return run(parameters, context, feedback, threads)

    def _run_maps(self, parameters, context, feedback, threads):
        """Each output has its destination: Janus writes in a temporary folder, the maps are moved from it."""
        wanted = {}
        for o in outputs.fixed(self.tool):
            key = outputs.key_of(o)
            if not inputs.given(parameters, key):
                continue
            dest = self.parameterAsOutputLayer(parameters, key, context)
            if not dest:
                continue
            suffixes = outputs.suffixes(o)
            if Path(dest).suffix.lower() not in suffixes:
                what = "vector layers are written as GeoPackage (.gpkg)" if o.get("vector") else \
                    "maps are written as GeoTIFF (.tif)" if suffixes == outputs.TIFF else \
                    f"file is written as {' or '.join(suffixes)}"
                raise QgsProcessingException(f"{o['name']}: the {what}, not {Path(dest).name}.")
            wanted[o["id"]] = (key, o, dest)
        if not wanted:
            raise QgsProcessingException("Ask for at least one output.")

        work = Path(tempfile.mkdtemp(prefix="janus_", dir=_temp()))
        try:
            job = self._inputs.job(self, parameters, context, work / "out", work)
            for _, o, dest in wanted.values():
                job.update(self._direct(o, dest))
            events = self._janus(job, work, threads, feedback)
            if events is None:
                return {}
            made = {e["id"]: e for e in events}
            lost = [o["name"] for i, (_, o, _) in wanted.items() if i not in made]
            wanted = {i: w for i, w in wanted.items() if i in made}
            if lost:
                # (which maps a run makes may depend on its bands: CVA's direction or its sectors)
                said = f"Janus did not write, with this series and these settings: {', '.join(lost)}."
                if not wanted:
                    raise QgsProcessingException(said)
                feedback.pushWarning(said)
            moved = {i: (made[i]["path"], dest) for i, (_, _, dest) in wanted.items()
                     if not _same(made[i]["path"], dest)}
            if not outputs.deliver(moved, feedback):
                return {}
        finally:
            shutil.rmtree(work, ignore_errors=True)

        results = {}
        for i, (key, o, dest) in wanted.items():
            results[key] = dest
            if o.get("kind") == "table" and self.parameterAsBool(parameters, "LOAD", context):
                self._loads.append(outputs.table(dest, o["name"]))
            if not context.willLoadLayerOnCompletion(dest):
                continue
            style = None if o.get("vector") else self._style(dest, made[i], o)
            self._maps.append((dest, key, o["name"], style))
        feedback.setProgress(100)
        return results

    def _run_folder(self, parameters, context, feedback, threads):
        """One folder for all the results, which Janus writes in directly."""
        asked = self.parameterAsString(parameters, "OUTPUT_FOLDER", context)
        if not asked or asked == "TEMPORARY_OUTPUT":
            asked = QgsProcessingUtils.generateTempFilename(self.tool["id"])
        folder = outputs.RunFolder(asked, self.tool["id"])
        done = False
        work = Path(tempfile.mkdtemp(prefix="janus_", dir=_temp()))
        try:
            job = self._inputs.job(self, parameters, context, folder.path, work)
            events = self._janus(job, work, threads, feedback)
            if events is None:
                return {}
            tables = self._tables(events, folder.path)
            if self.parameterAsBool(parameters, "LOAD", context):
                self._loads = outputs.to_load(self.tool, events, self._style, feedback) + tables
            done = True
        finally:
            shutil.rmtree(work, ignore_errors=True)
            if not done:
                folder.discard()
        feedback.pushInfo(f"The results are in {folder.path}")
        feedback.setProgress(100)
        return {"OUTPUT_FOLDER": str(folder.path)}

    # what an operation does in another way
    def _direct(self, output, dest):
        return {}

    def _style(self, path, event, output):
        return styles.of(self.colormaps, path, event, output)

    def _hear(self, event, feedback):
        pass

    def _tables(self, events, folder):
        return []

    def _janus(self, job, work, threads, feedback):
        """Runs `janus run`: its output events, in order; None when the user cancelled."""
        file = work / "job.json"    # (the folder of the outputs gets a job.json of the engine's)
        file.write_text(json.dumps(job, ensure_ascii=False, indent=1), encoding="utf-8")
        found = []

        def hear(e):
            kind = e["event"]
            if kind == "start":
                feedback.pushInfo(f"Janus uses up to {e.get('threads')} of {e.get('cores')} CPU cores.")
            elif kind == "progress":
                feedback.setProgress(100 * e.get("share", 0))
                if e.get("text"):
                    feedback.setProgressText(e["text"])
            elif kind == "output":
                found.append(e)
            elif kind == "warning":
                feedback.pushWarning(e.get("message", ""))
            elif kind == "done":
                feedback.pushInfo(f"Janus: {e.get('seconds', 0):.1f} s")
            elif kind == "line":
                (feedback.pushWarning if e["text"].startswith("Warning") else feedback.pushInfo)(e["text"])
            else:
                self._hear(e, feedback)

        try:
            process.run(self.program, ["run", file, "--threads", threads], work, feedback.isCanceled, hear)
        except process.Cancelled:
            return None
        except process.Failed as e:
            raise QgsProcessingException(str(e)) from None
        except OSError as e:
            raise QgsProcessingException(f"Janus could not be started: {e}") from None
        return found

    def _group(self, context):
        group = ": ".join(t for t in (self.tool["name"], self._inputs.name()) if t)
        project = context.project()
        if not project:
            return group
        k, unique = 1, group
        while project.layerTreeRoot().findGroup(unique) is not None:
            k += 1
            unique = f"{group} ({k})"
        return unique

    def postProcessAlgorithm(self, context, feedback):
        """In the main thread: the names, the group and the colours of the layers QGIS is about to load."""
        if not self._loads and not self._maps:
            return {}
        group = self._group(context)
        if self._loads:
            outputs.load(context, self.id(), "OUTPUT_FOLDER" if self.folder_results else "LOAD", self._loads, group)
        if self._maps:
            temporary = os.path.normcase(os.path.abspath(QgsProcessingUtils.tempFolder()))
            for k, (dest, key, name, style) in enumerate(self._maps):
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
                colormap, scale, classes, segments = style or (None, None, None, None)
                painted = styles.Painted(self.id(), key, name if ours else None, colormap, scale, classes, segments)
                if self.tool["id"] == "polygonize":
                    painted.by_value(self.colormaps)
                elif self.tool["id"] == "delineate_fields":
                    painted.only_outlines()
                details.setPostProcessor(painted)
        return {}


def _same(a, b):
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _temp():
    folder = Path(QgsProcessingUtils.tempFolder())
    folder.mkdir(parents=True, exist_ok=True)
    return str(folder)
