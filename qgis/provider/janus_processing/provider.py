# SPDX-License-Identifier: GPL-3.0-or-later
"""The provider "Janus" of the Processing toolbox: a tool for each descriptor of `janus tools --json`."""

from pathlib import Path

from qgis.core import Qgis, QgsApplication, QgsMessageLog, QgsProcessingProvider
from qgis.PyQt.QtGui import QIcon

from . import catalog, operations, settings, texts, widgets
from .algorithm import JanusAlgorithm
from .params import Unsupported, check_supported

HERE = Path(__file__).parent


class JanusProvider(QgsProcessingProvider):
    def __init__(self, program: str):
        super().__init__()
        self.program = program
        cache = Path(QgsApplication.qgisSettingsDirPath()) / "janus" / "catalog.json"
        self.catalogue = catalog.load(program, cache)

    def load(self):
        settings.add(self.icon())
        widgets.register()
        self.refreshAlgorithms()
        return True

    def unload(self):
        settings.remove()
        widgets.unregister()

    def loadAlgorithms(self):
        colormaps = self.catalogue["colormaps"]
        for op in self.catalogue.get("operations", []):
            try:
                self.addAlgorithm(operations.OperationAlgorithm(operations.for_qgis(op), self.program, colormaps))
            except Unsupported as e:
                self._warn(f"{op['id']} is not in the toolbox: {e}.")
            except Exception as e:  # noqa: BLE001 (as below)
                self._warn(f"{op.get('id')} could not be loaded: {type(e).__name__}: {e}")
        for tool in self.catalogue["tools"]:
            try:
                if "raster" not in tool["modes"]:    # (a tool of one pixel: nothing for a map)
                    continue
                check_supported(tool)
                self.addAlgorithm(JanusAlgorithm(texts.tool_for_qgis(tool), self.program, colormaps))
            except Unsupported as e:
                self._warn(f"{tool['id']} is not in the toolbox: {e}.")
            except Exception as e:  # noqa: BLE001 (a descriptor of a newer Janus must not take the other tools down)
                self._warn(f"{tool.get('id')} could not be loaded: {type(e).__name__}: {e}")

    @staticmethod
    def _warn(text):
        QgsMessageLog.logMessage(text, "Janus", Qgis.MessageLevel.Warning)

    def id(self):
        return "janus"

    def name(self):
        return "Janus"

    def longName(self):
        return f"Janus {self.catalogue.get('janus', '')}: raster time series".replace("  ", " ")

    def icon(self):
        return QIcon(str(HERE / "icon.svg"))

    def svgIconPath(self):
        return str(HERE / "icon.svg")

    def supportedOutputRasterLayerExtensions(self):
        return ["tif", "tiff", "vrt", "nc", "zarr"]

    def supportedOutputVectorLayerExtensions(self):
        return ["gpkg"]

    def defaultVectorFileExtension(self, hasGeometry=True):
        return "gpkg"

    def supportsNonFileBasedOutput(self):
        return False
