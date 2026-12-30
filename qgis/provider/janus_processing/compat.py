# SPDX-License-Identifier: GPL-3.0-or-later
"""The names that changed place between QGIS 3 and QGIS 4, looked up once."""

from qgis.core import (
    Qgis,
    QgsColorRampShader,
    QgsProcessing,
    QgsProcessingParameterDateTime,
    QgsProcessingParameterDefinition,
    QgsProcessingParameterField,
    QgsProcessingParameterFile,
    QgsProcessingParameterNumber,
    QgsProcessingUtils,
)


def _first(*places):
    for holder, names in places:
        try:
            for name in names.split("."):
                holder = getattr(holder, name)
            return holder
        except AttributeError:
            continue
    raise ImportError(f"this QGIS has none of {[n for _, n in places]}")


RASTER = _first((Qgis, "ProcessingSourceType.Raster"), (QgsProcessing, "TypeRaster"))
ADVANCED = _first((Qgis, "ProcessingParameterFlag.Advanced"), (QgsProcessingParameterDefinition, "FlagAdvanced"))
OPTIONAL = _first((Qgis, "ProcessingParameterFlag.Optional"), (QgsProcessingParameterDefinition, "FlagOptional"))
INTEGER = _first((Qgis, "ProcessingNumberParameterType.Integer"), (QgsProcessingParameterNumber, "Integer"))
DOUBLE = _first((Qgis, "ProcessingNumberParameterType.Double"), (QgsProcessingParameterNumber, "Double"))
FILE = _first((Qgis, "ProcessingFileParameterBehavior.File"), (QgsProcessingParameterFile, "File"))
FOLDER = _first((Qgis, "ProcessingFileParameterBehavior.Folder"), (QgsProcessingParameterFile, "Folder"))
INTERPOLATED = _first((Qgis, "ShaderInterpolationMethod.Linear"), (QgsColorRampShader, "Interpolated"),
                      (QgsColorRampShader, "Type.Interpolated"))
VECTOR_POINT = _first((Qgis, "ProcessingSourceType.VectorPoint"), (QgsProcessing, "TypeVectorPoint"))
VECTOR_POLYGON = _first((Qgis, "ProcessingSourceType.VectorPolygon"), (QgsProcessing, "TypeVectorPolygon"))
VECTOR = _first((Qgis, "ProcessingSourceType.Vector"), (QgsProcessing, "TypeVector"))
ANY_FIELD = _first((Qgis, "ProcessingFieldParameterDataType.Any"), (QgsProcessingParameterField, "Any"))
DATE_ONLY = _first((Qgis, "ProcessingDateTimeParameterDataType.Date"), (QgsProcessingParameterDateTime, "Date"))
RASTER_HINT = _first((QgsProcessingUtils, "LayerHint.Raster"), (Qgis, "ProcessingLayerHint.Raster"))
VECTOR_HINT = _first((QgsProcessingUtils, "LayerHint.Vector"), (Qgis, "ProcessingLayerHint.Vector"))
