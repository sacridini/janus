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


def copy(source, path, fields):
    """The features of a source, with these fields only, as the layer of a GeoPackage: (path, how many)."""
    at = [source.fields().indexOf(f) for f in fields]
    if -1 in at:
        raise QgsProcessingException(f"The layer has no field {fields[at.index(-1)]!r}.")
    store = ogr.GetDriverByName("GPKG").CreateDataSource(str(path))
    if store is None:
        raise QgsProcessingException(f"{path} could not be written.")
    layer = store.CreateLayer("features", _srs(source.sourceCrs()), ogr.wkbUnknown, ["FID=janus_fid"])
    for k in at:
        layer.CreateField(ogr.FieldDefn(source.fields()[k].name(), _type(source.fields()[k])))
    count = 0
    layer.StartTransaction()
    for feature in source.getFeatures():
        geometry = feature.geometry()
        if geometry.isNull() or geometry.isEmpty():
            continue
        made = ogr.Feature(layer.GetLayerDefn())
        if feature.id() >= 0:    # (a memory layer being edited has negative ones)
            made.SetFID(feature.id())
        for k, i in enumerate(at):
            value = feature[i]
            if value is None or value == NULL:
                continue
            if hasattr(value, "toString"):    # (a QDate or a QDateTime)
                value = value.toString("yyyy-MM-dd" if _type(source.fields()[i]) == ogr.OFTDate else
                                       "yyyy-MM-ddTHH:mm:ss")
            made.SetField(k, value if isinstance(value, (int, float)) else str(value))
        made.SetGeometry(ogr.CreateGeometryFromWkb(bytes(geometry.asWkb())))
        layer.CreateFeature(made)
        count += 1
    layer.CommitTransaction()
    del layer, store
    return str(path), count


def _type(field):
    """OGR's type for a field of QGIS."""
    name = field.typeName().lower()
    if field.isNumeric():
        return ogr.OFTReal if field.precision() > 0 or any(t in name for t in ("real", "double", "float", "numeric")) \
            else ogr.OFTInteger64
    if field.isDateOrTime() and "time" in name:
        return ogr.OFTDateTime if "date" in name or "stamp" in name else ogr.OFTString
    return ogr.OFTDate if field.isDateOrTime() else ogr.OFTString


def _srs(crs):
    if not crs.isValid():
        return None
    srs = osr.SpatialReference()
    srs.ImportFromWkt(crs.toWkt())
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return srs


def write(path, features, crs, field=False):
    """The features of `collect` as the layer of a GeoPackage, in `crs` (a QgsCoordinateReferenceSystem)."""
    store = ogr.GetDriverByName("GPKG").CreateDataSource(str(path))
    if store is None:
        raise QgsProcessingException(f"{path} could not be written.")
    layer = store.CreateLayer("samples", _srs(crs), ogr.wkbUnknown)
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
