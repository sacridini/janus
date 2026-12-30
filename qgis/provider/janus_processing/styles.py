# SPDX-License-Identifier: GPL-3.0-or-later
"""The colours a map has in Janus, given to its layer once QGIS has loaded it."""

import math
import random

import numpy as np
from osgeo import gdal
from processing.core.ProcessingConfig import ProcessingConfig
from qgis.core import (
    QgsApplication,
    QgsBasicNumericFormat,
    QgsCategorizedSymbolRenderer,
    QgsColorRampLegendNodeSettings,
    QgsColorRampShader,
    QgsFillSymbol,
    QgsPalettedRasterRenderer,
    QgsProcessingLayerPostProcessorInterface,
    QgsRasterShader,
    QgsRendererCategory,
    QgsSingleBandPseudoColorRenderer,
    QgsSymbol,
    QgsVectorLayer,
)
from qgis.PyQt.QtGui import QColor

from . import compat

SAMPLE = 1000    # the longer side of the reading the colour scale is taken from
MOST_CLASSES = 32    # of polygons given a colour a class
MOST_LABELS = 100_000    # of a map of segments given a colour each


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


def for_values(path):
    """The colormap of a map nothing is known of: a diverging one when its values cross 0."""
    low, high = limits(path, "sequential")
    return "RdBu" if low < 0 < high else "Viridis"


def plain_numbers(ramp, low, high):
    """The legend's numbers with the decimals the scale needs, and a year as 1985: QGIS writes 1,985."""
    numbers = QgsBasicNumericFormat()
    numbers.setShowThousandsSeparator(False)
    numbers.setNumberDecimalPlaces(min(6, max(0, 2 - math.floor(math.log10(high - low)))))
    legend = QgsColorRampLegendNodeSettings()
    legend.setNumericFormat(numbers)
    ramp.setLegendSettings(legend)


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
    plain_numbers(ramp, low, high)
    shader = QgsRasterShader()
    shader.setRasterShaderFunction(ramp)
    r = QgsSingleBandPseudoColorRenderer(layer.dataProvider(), 1, shader)
    r.setClassificationMin(low)
    r.setClassificationMax(high)
    return r


def segment_renderer(layer, colormap, count):
    """A map of segment labels (thousands): a ramp with a colour of the palette, taken at random, at each label.
    Interpolated, so that the legend is one bar and not an entry a label."""
    low, high = count
    pick = random.Random(1)
    colours = [QColor(c) for c in colormap["colours"]]
    ramp = QgsColorRampShader(low, high)
    ramp.setColorRampType(compat.INTERPOLATED)
    ramp.setColorRampItemList([QgsColorRampShader.ColorRampItem(k, pick.choice(colours), str(k))
                               for k in range(low, high + 1)])
    plain_numbers(ramp, low, high)
    shader = QgsRasterShader()
    shader.setRasterShaderFunction(ramp)
    r = QgsSingleBandPseudoColorRenderer(layer.dataProvider(), 1, shader)
    r.setClassificationMin(low)
    r.setClassificationMax(high)
    return r


def labels(path):
    """(lowest, highest) label of a map of segments; None when there are too many to give each a colour."""
    ds = gdal.Open(str(path))
    low, high = (int(v) for v in ds.GetRasterBand(1).ComputeRasterMinMax(False))
    return (low, max(high, low + 1)) if high - low < MOST_LABELS else None


def of(colormaps, path, event, output=None):
    """(colormap, scale, classes, labels) of a map Janus wrote, from its event (and the output's descriptor)."""
    output = output or {}
    classes = event.get("classes")
    if event.get("unit") in ("segment", "parcel"):
        found = labels(path)
        return (palette(colormaps, "Glasbey 32"), None, None, found) if found else None
    colormap = palette(colormaps, event.get("colormap") or output.get("colormap"), classes)
    if classes and event.get("class_colors"):
        colormap = {"kind": "classes", "colours": [QColor(*c).name() for c in event["class_colors"]]}
    scale = None if classes else limits(path, colormap["kind"], event.get("range"))
    return colormap, scale, classes, None


def chosen(algorithm, output):
    """Whether the user chose a style for this output ("Edit rendering styles for outputs") or for every raster."""
    try:
        from processing.gui.RenderingStyles import RenderingStyles
        style = RenderingStyles.getStyle(algorithm, output)
    except ImportError:    # (QGIS 4.4)
        style = QgsApplication.processingRegistry().defaultStyleRegistry().defaultStyleForOutput(algorithm, output)
    return bool(style or
                ProcessingConfig.getSetting(ProcessingConfig.RASTER_STYLE))


def paint_values(layer, colormaps, field="value"):
    """Polygons of classes: a colour for each value of `field`, when there are few."""
    at = layer.fields().indexOf(field)
    values = sorted(layer.uniqueValues(at)) if at >= 0 else []
    if not 1 < len(values) <= MOST_CLASSES:
        return
    entry = palette(colormaps, "Paired", values)
    found = []
    for k, v in enumerate(values):
        symbol = QgsSymbol.defaultSymbol(layer.geometryType())
        symbol.setColor(class_colour(entry, k, len(values)))
        found.append(QgsRendererCategory(v, symbol, f"{v:g}" if isinstance(v, (int, float)) else str(v)))
    layer.setRenderer(QgsCategorizedSymbolRenderer(field, found))


# (QGIS does not keep the Python objects: without this they would be gone before the layers are loaded)
_painters = []


class Painted(QgsProcessingLayerPostProcessorInterface):
    def __init__(self, algorithm, output, name, colormap, scale, classes, segments=None):
        super().__init__()
        self.algorithm, self.output, self.name = algorithm, output, name
        self.colormap, self.scale, self.classes, self.segments = colormap, scale, classes, segments
        self.polygons, self.outlines = None, False
        _painters.append(self)

    def only_outlines(self):
        """Polygons without a fill, to be seen over an image."""
        self.outlines = True
        return self

    def by_value(self, colormaps):
        """Polygons coloured by the value of the raster they come from."""
        self.polygons = colormaps
        return self

    def postProcessLayer(self, layer, context, feedback):
        if self in _painters:
            _painters.remove(self)
        if self.name:
            layer.setName(self.name)
        if self.outlines and isinstance(layer, QgsVectorLayer):
            layer.renderer().setSymbol(QgsFillSymbol.createSimple(
                {"style": "no", "outline_color": "#202020", "outline_width": "0.4"}))
        if self.polygons:
            paint_values(layer, self.polygons)
        if self.colormap and not chosen(self.algorithm, self.output):
            layer.setRenderer(segment_renderer(layer, self.colormap, self.segments) if self.segments else
                              renderer(layer, self.colormap, self.scale, self.classes))
            layer.triggerRepaint()
