# SPDX-License-Identifier: GPL-3.0-or-later
"""The colours a map has in Janus, given to its layer once QGIS has loaded it."""

import numpy as np
from osgeo import gdal
from processing.core.ProcessingConfig import ProcessingConfig
from qgis.core import (
    QgsColorRampShader,
    QgsPalettedRasterRenderer,
    QgsProcessingLayerPostProcessorInterface,
    QgsRasterShader,
    QgsSingleBandPseudoColorRenderer,
)
from qgis.PyQt.QtGui import QColor

from . import compat

SAMPLE = 1000    # the longer side of the reading the colour scale is taken from


def palette(colormaps, name, classes=None):
    """The catalogue's colormap `name` ({"kind": ..., "colours": [...]}; Viridis for one it has none of) and, for a map
    of more classes than a qualitative one has colours, the one Janus takes instead."""
    entry = colormaps.get(name) or colormaps["Viridis"]
    count = len(classes or ())
    if entry["kind"] in ("qualitative", "classes") and count > len(entry["colours"]):
        entry = colormaps["Paired" if count <= 12 else "Tab20" if count <= 20 else "Glasbey 32"]
    return entry


def class_colour(entry, k, count):
    """The colour of class `k` (from 0) of `count`: a qualitative colormap's own (again past them), else a continuous
    one's at the class's place among them."""
    colours = entry["colours"]
    if entry["kind"] in ("qualitative", "classes"):
        return QColor(colours[k % len(colours)])
    at = (k + 0.5) / count * (len(colours) - 1)
    low = min(int(at), len(colours) - 2)
    a, b = QColor(colours[low]), QColor(colours[low + 1])
    return QColor(*(round(x + (y - x) * (at - low)) for x, y in zip(a.getRgb()[:3], b.getRgb()[:3])))


def limits(path, kind, fixed=None):
    """The colour scale of band 1: `fixed`, else its percentiles 2 and 98 (a diverging ramp across 0 centred at 0)."""
    if fixed:
        return float(fixed[0]), float(fixed[1])
    ds = gdal.Open(str(path))
    band = ds.GetRasterBand(1)
    scale = SAMPLE / max(ds.RasterXSize, ds.RasterYSize)
    size = (max(1, round(ds.RasterXSize * min(1, scale))), max(1, round(ds.RasterYSize * min(1, scale))))
    values = band.ReadAsArray(buf_xsize=size[0], buf_ysize=size[1]).astype("float64")
    nodata = band.GetNoDataValue()
    keep = np.isfinite(values) if nodata is None or np.isnan(nodata) else np.isfinite(values) & (values != nodata)
    if band.GetScale() not in (None, 1.0) or band.GetOffset() not in (None, 0.0):
        values = values * (band.GetScale() or 1.0) + (band.GetOffset() or 0.0)
    values = values[keep]
    if not values.size:
        return 0.0, 1.0
    low, high = (float(v) for v in np.percentile(values, (2, 98)))
    if kind == "diverging" and low < 0 < high:
        high = max(high, -low)
        low = -high
    return low, high if high > low else low + 1.0


def renderer(layer, colormap, scale, classes):
    """The renderer of a map: a paletted one for classes (value k is classes[k - 1]), else a continuous ramp."""
    if classes:
        rows = [QgsPalettedRasterRenderer.Class(k + 1, class_colour(colormap, k, len(classes)), name)
                for k, name in enumerate(classes)]
        return QgsPalettedRasterRenderer(layer.dataProvider(), 1, rows)
    low, high = scale
    ramp = QgsColorRampShader(low, high)
    ramp.setColorRampType(compat.INTERPOLATED)
    items = []
    colours = colormap["colours"]
    for k, colour in enumerate(colours):
        value = low + (high - low) * k / (len(colours) - 1)
        items.append(QgsColorRampShader.ColorRampItem(value, QColor(colour), f"{value:g}"))
    ramp.setColorRampItemList(items)
    shader = QgsRasterShader()
    shader.setRasterShaderFunction(ramp)
    r = QgsSingleBandPseudoColorRenderer(layer.dataProvider(), 1, shader)
    r.setClassificationMin(low)
    r.setClassificationMax(high)
    return r


def chosen(algorithm, output):
    """Whether the user chose a style for this output ("Edit rendering styles for outputs") or for every raster."""
    try:
        from processing.gui.RenderingStyles import RenderingStyles
    except ImportError:
        from processing.core.RenderingStyles import RenderingStyles    # (in case a later QGIS moves it)
    return bool(RenderingStyles.getStyle(algorithm, output) or
                ProcessingConfig.getSetting(ProcessingConfig.RASTER_STYLE))


# (QGIS does not keep the Python objects: without this they would be gone before the layers are loaded)
_painters = []


class Painted(QgsProcessingLayerPostProcessorInterface):
    def __init__(self, algorithm, output, name, colormap, scale, classes):
        super().__init__()
        self.algorithm, self.output, self.name = algorithm, output, name
        self.colormap, self.scale, self.classes = colormap, scale, classes
        _painters.append(self)

    def postProcessLayer(self, layer, context, feedback):
        if self in _painters:
            _painters.remove(self)
        if self.name:
            layer.setName(self.name)
        if self.colormap and not chosen(self.algorithm, self.output):
            layer.setRenderer(renderer(layer, self.colormap, self.scale, self.classes))
            layer.triggerRepaint()
