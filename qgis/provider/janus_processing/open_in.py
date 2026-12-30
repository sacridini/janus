# SPDX-License-Identifier: GPL-3.0-or-later
"""Layers of QGIS shown in Janus's own window (`janus open request.json`): in the right-click menu of the Layers panel
and in Plugins > Janus. The window already open takes them; else a new one opens."""

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from qgis.core import (
    Qgis,
    QgsMapLayer,
    QgsMessageLog,
    QgsProcessingException,
    QgsProcessingUtils,
    QgsRasterLayer,
    QgsVectorLayer,
)
from qgis.PyQt.QtCore import QTimer
from qgis.PyQt.QtGui import QIcon
from qgis.PyQt.QtWidgets import QAction

from . import process, samples, series

HERE = Path(__file__).parent
OPEN, SERIES = "Open in Janus", "Open as a time series in Janus"
# what Janus takes for a vector file (janus-geo's is_vector_path)
_VECTORS = (".geojson", ".json", ".shp", ".gpkg", ".kml", ".kmz", ".gml", ".fgb", ".gpx", ".tab", ".geojsonl")


def _whole_file(layer):
    """The file of a vector layer, when the layer is the whole of it; else None (a filter, one layer of several, a
    database, a memory layer)."""
    if layer.providerType() != "ogr" or layer.subsetString() or layer.isEditable() and layer.isModified():
        return None
    path = layer.source().split("|")[0]
    if not path.lower().endswith(_VECTORS) or not os.path.isfile(path):
        return None
    from osgeo import ogr

    store = ogr.Open(path)
    return os.path.abspath(path) if store is not None and store.GetLayerCount() == 1 else None


def of_vector(layer):
    """(the file to open, whether it is a copy)."""
    path = _whole_file(layer)
    if path:
        return path, False
    name = re.sub(r'[\\/:*?"<>|\s]+', "_", layer.name()).strip("._") or "layer"
    # (Processing's temporary folder, which QGIS removes as it closes)
    folder = tempfile.mkdtemp(prefix="janus-", dir=QgsProcessingUtils.tempFolder())
    made, _ = samples.copy(layer, Path(folder) / f"{name}.gpkg", [f.name() for f in layer.fields()])
    return made, True


def request(layers, as_series):
    """(the "paths" of the request, what there is to tell). Raises QgsProcessingException when nothing can be opened."""
    paths, told = [], []
    rasters = [layer for layer in layers if isinstance(layer, QgsRasterLayer)]
    if as_series:
        files = sorted({series.of_layer(layer) for layer in rasters})
        if not files:
            raise QgsProcessingException("Select a raster layer first: its folder is opened as a series.")
        if len(files) > 1:
            return [files], told
        folder = os.path.dirname(files[0])
        if not os.path.isfile(files[0]):
            raise QgsProcessingException(f"{files[0]} is not a file in a folder of this computer.")
        return [folder], told
    for layer in layers:
        try:
            if isinstance(layer, QgsRasterLayer):
                paths.append(series.of_layer(layer))
            elif isinstance(layer, QgsVectorLayer) and layer.isSpatial():
                path, copied = of_vector(layer)
                paths.append(path)
                if copied:
                    told.append(f"{layer.name()} went as a copy, kept until QGIS closes.")
            else:
                told.append(f"{layer.name()} is not a raster nor a vector layer: left out.")
        except (QgsProcessingException, RuntimeError) as e:
            told.append(str(e))
    paths = list(dict.fromkeys(paths))
    if not paths:
        raise QgsProcessingException(" ".join(told) or "Select a layer first, in the Layers panel.")
    return paths, told


class OpenIn:
    """The two actions, in the menus until `remove`."""

    def __init__(self, iface, program, menu):
        self.iface, self.program, self.menu = iface, program, menu
        self.running = []    # [(process, its folder)]
        self.timer = QTimer()
        self.timer.setInterval(300)
        self.timer.timeout.connect(self.look)
        icon = QIcon(str(HERE / "icon.svg"))
        self.actions = []
        for text, as_series, kinds in ((OPEN, False, (Qgis.LayerType.Raster, Qgis.LayerType.Vector)),
                                       (SERIES, True, (Qgis.LayerType.Raster,))):
            action = QAction(icon, text, iface.mainWindow())
            action.triggered.connect(lambda _checked=False, s=as_series: self.open(s))
            iface.addPluginToMenu(menu, action)
            for kind in kinds:
                iface.addCustomActionForLayerType(action, "", kind, True)
            self.actions.append(action)

    def remove(self):
        self.timer.stop()
        for action in self.actions:
            self.iface.removeCustomActionForLayerType(action)
            self.iface.removePluginMenu(self.menu, action)
        self.actions = []

    def selected(self):
        view = self.iface.layerTreeView()
        layers = list(view.selectedLayersRecursive()) if view is not None else []
        if not layers and self.iface.activeLayer() is not None:
            layers = [self.iface.activeLayer()]
        return [layer for layer in layers if isinstance(layer, QgsMapLayer)]

    def open(self, as_series):
        try:
            paths, told = request(self.selected(), as_series)
            self.start(paths)
        except (QgsProcessingException, OSError) as e:
            self.say(str(e), Qgis.MessageLevel.Warning)
            return
        self.say(" ".join(["Opening in Janus...", *told]), Qgis.MessageLevel.Info)

    def start(self, paths):
        folder = Path(tempfile.mkdtemp(prefix="janus-open-"))
        asked = folder / "request.json"
        asked.write_text(json.dumps({"paths": paths}), encoding="utf-8")
        # (what it says into a file: a pipe would be held by the window it opens; and not run in that folder, which the
        # window would hold too)
        with open(folder / "said.txt", "wb") as said:
            p = subprocess.Popen([self.program, "open", str(asked)], cwd=str(Path.home()), env=process.environment(),
                                 stdin=subprocess.DEVNULL, stdout=said, stderr=subprocess.STDOUT,
                                 creationflags=process.NO_WINDOW)
        self.running.append((p, folder))
        self.timer.start()

    def look(self):
        """The commands that ended: a failure is told, their folders removed."""
        for p, folder in list(self.running):
            if p.poll() is None:
                continue
            self.running.remove((p, folder))
            if p.returncode != 0:
                lines = (folder / "said.txt").read_text("utf-8", "replace").strip().splitlines()
                why = lines[-1] if lines else f"Janus ended with code {p.returncode}."
                try:
                    why = json.loads(why)["message"]
                except (ValueError, KeyError, TypeError):
                    pass
                self.say(why, Qgis.MessageLevel.Warning)
            shutil.rmtree(folder, ignore_errors=True)
        if not self.running:
            self.timer.stop()

    def say(self, text, level):
        QgsMessageLog.logMessage(text, "Janus", level)
        self.iface.messageBar().pushMessage("Janus", text, level)
