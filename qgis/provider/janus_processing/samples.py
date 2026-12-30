# SPDX-License-Identifier: GPL-3.0-or-later
"""The vector places Janus reads, written as a GeoPackage of the run's own: whatever the layer is (a memory layer,
filtered, or its selected features only)."""

from osgeo import ogr, osr
from qgis.core import NULL, QgsProcessingException, QgsWkbTypes

CLASS = "janus_class"    # (a name no layer's field takes, safe in a GeoPackage)


def _text(value):
    """A class as text: 1.0 is "1"."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def collect(source, field=None):
    """[(wkb, class or None)] of the features of a source (or layer); those without a class are left out."""
    at = -1
    if field is not None:
        at = source.fields().indexOf(field)
        if at < 0:
            raise QgsProcessingException(f"The samples have no field {field!r}.")
    found = []
    for feature in source.getFeatures():
        geometry = feature.geometry()
        if geometry.isNull() or geometry.isEmpty():
            continue
        value = None
        if field is not None:
            value = feature[at]
            if value is None or value == NULL or not _text(value):
                continue
            value = _text(value)
        multipoint = geometry.isMultipart() and geometry.type() == QgsWkbTypes.PointGeometry
        parts = geometry.asGeometryCollection() if multipoint else [geometry]
        found.extend((bytes(part.asWkb()), value) for part in parts)
    return found


def write(path, features, crs, field=False):
    """The features of `collect` as the layer of a GeoPackage, in `crs` (a QgsCoordinateReferenceSystem)."""
    store = ogr.GetDriverByName("GPKG").CreateDataSource(str(path))
    if store is None:
        raise QgsProcessingException(f"{path} could not be written.")
    srs = None
    if crs.isValid():
        srs = osr.SpatialReference()
        srs.ImportFromWkt(crs.toWkt())
        srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    layer = store.CreateLayer("samples", srs, ogr.wkbUnknown)
    if field:
        layer.CreateField(ogr.FieldDefn(CLASS, ogr.OFTString))
    for wkb, value in features:
        feature = ogr.Feature(layer.GetLayerDefn())
        if field:
            feature.SetField(CLASS, value)
        feature.SetGeometry(ogr.CreateGeometryFromWkb(wkb))
        layer.CreateFeature(feature)
    del layer, store
    return str(path)
