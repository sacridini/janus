# SPDX-License-Identifier: GPL-3.0-or-later
"""The files of a series: from what a form, a model, qgis_process or a script gave."""

import os
from pathlib import Path

from qgis.core import (
    NULL,
    QgsMapLayer,
    QgsProcessingException,
    QgsProcessingUtils,
    QgsProperty,
)

# what a folder is searched for, to learn the series' CRS (Janus reads the folder itself)
_RASTERS = (".tif", ".tiff", ".vrt", ".img", ".jp2", ".nc", ".hdf", ".h5", ".zarr", ".asc")


def _path(value):
    """A file as Janus, which runs in another folder, finds it."""
    return value if value.startswith("/vsi") or not os.path.exists(value) else os.path.abspath(value)


def _of_layer(layer):
    if layer.providerType() != "gdal":
        raise QgsProcessingException(f"{layer.name()} is not a raster file (it comes from {layer.providerType()}). "
                                     "Save it as a file first.")
    source = layer.source()
    if "|" in source and os.path.exists(source.split("|")[0]):    # (GDAL's open options)
        source = source.split("|")[0]
    return _path(source)


def _named_layer(text, context):
    """A layer of the project or of the run by its id or name; None when there is none."""
    project = context.project()
    stores = [context.temporaryLayerStore()]
    layer = project.mapLayer(text) if project else None
    for store in stores:
        layer = layer or store.mapLayer(text)
    if layer is None:
        for holder in [*([project] if project else []), *stores]:
            named = holder.mapLayersByName(text)
            if named:
                return named[0]
    return layer


def _one(value, context):
    """(path, the layer's name or None) of one entry of the list."""
    if isinstance(value, QgsMapLayer):
        return _of_layer(value), value.name()
    text = str(value).strip()
    layer = _named_layer(text, context)
    if layer is not None:
        return _of_layer(layer), layer.name()
    if os.path.exists(text) or text.startswith("/vsi"):    # (a file: not loaded as a layer, there may be hundreds)
        return _path(text), None
    layer = QgsProcessingUtils.mapLayerFromString(text, context)    # (QGIS's own way for anything else)
    if layer is None:
        raise QgsProcessingException(f"{text}: not a layer of the project nor a file.")
    return _of_layer(layer), layer.name()


def resolve(raw, parameter, algorithm, parameters, context):
    """[(path, layer name or None)] for the value of a multiple layers parameter; empty when none was given."""
    if raw is None or isinstance(raw, str) and not raw.strip() or raw == NULL:
        return []
    if isinstance(raw, QgsProperty):
        layers = algorithm.parameterAsLayerList(parameters, parameter, context) or []
        return [(_of_layer(layer), layer.name()) for layer in layers]
    if not isinstance(raw, (list, tuple)):
        raw = [raw]
    found = []
    for value in raw:
        if isinstance(value, (list, tuple)):
            found.extend(resolve(value, parameter, algorithm, parameters, context))
        elif value is not None and str(value).strip():
            found.append(_one(value, context))
    return found


def first_raster(folder):
    """A raster of a folder, for its CRS; None when GDAL opens none."""
    from osgeo import gdal

    for file in sorted(Path(folder).iterdir()):
        if file.suffix.lower() in _RASTERS:
            try:
                if gdal.Open(str(file)) is not None:
                    return str(file)
            except RuntimeError:
                continue
    return None


def name_of(items, folder):
    """What a run's series is called in the layers panel."""
    if folder:
        return Path(folder).name or str(folder)
    if len(items) == 1:
        path, name = items[0]
        return name or Path(path).stem
    parent = Path(items[0][0]).parent.name
    return parent or (items[0][1] or Path(items[0][0]).stem)
