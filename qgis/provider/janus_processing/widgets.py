# SPDX-License-Identifier: GPL-3.0-or-later
"""The list of an enum parameter: the labels shown, the option stored (stable in models and scripts). A parameter of
several options is a list of boxes to tick.

QGIS 3 makes it from the class named in the parameter's metadata (LabelledEnum); QGIS 4.4 no longer has those classes and
makes it from a factory, by the type named there (WIDGET)."""

from qgis.gui import (
    QgsAbstractProcessingParameterWidgetWrapper,
    QgsCheckableComboBox,
    QgsGui,
    QgsProcessingParameterWidgetFactoryInterface,
)
from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtWidgets import QComboBox, QLabel

try:
    from processing.gui.wrappers import WidgetWrapper
except ImportError:
    WidgetWrapper = None

WIDGET = "janus_enum"


def make(parameter, labels):
    combo = QgsCheckableComboBox() if parameter.allowMultiple() else QComboBox()
    options = parameter.options()
    for value, label in zip(options, labels or options):
        combo.addItem(label, value)
    return combo


def put(parameter, combo, value):
    if not parameter.allowMultiple():
        at = combo.findData(value)
        if at >= 0:
            combo.setCurrentIndex(at)
        return
    chosen = value.split(",") if isinstance(value, str) else list(value or [])
    for k in range(combo.count()):
        ticked = combo.itemData(k) in chosen
        combo.setItemCheckState(k, Qt.CheckState.Checked if ticked else Qt.CheckState.Unchecked)


def take(parameter, combo):
    if parameter.allowMultiple():
        return [str(v) for v in combo.checkedItemsData()]
    return combo.currentData()


if WidgetWrapper:
    class LabelledEnum(WidgetWrapper):
        def createWidget(self, labels=None):
            return make(self.parameterDefinition(), labels)

        def setValue(self, value):
            put(self.parameterDefinition(), self.widget, value)

        def value(self):
            return take(self.parameterDefinition(), self.widget)


class _Wrapper(QgsAbstractProcessingParameterWidgetWrapper):
    combo = None

    def createWidget(self):
        parameter = self.parameterDefinition()
        self.combo = make(parameter, parameter.metadata().get("widget_wrapper", {}).get("labels"))
        changed = self.combo.checkedItemsChanged if parameter.allowMultiple() else self.combo.currentIndexChanged
        changed.connect(lambda *_: self.widgetValueHasChanged.emit(self))
        return self.combo

    def createLabel(self):
        return QLabel(self.parameterDefinition().description())

    def setWidgetValue(self, value, context):
        put(self.parameterDefinition(), self.combo, value)

    def widgetValue(self):
        return take(self.parameterDefinition(), self.combo)


class _Factory(QgsProcessingParameterWidgetFactoryInterface):
    def parameterType(self):
        return WIDGET

    def createWidgetWrapper(self, parameter, type):    # noqa: A002 (QGIS's name)
        wrapper = _Wrapper(parameter, type)
        _kept.append(wrapper)    # (QGIS holds the widget, not the Python object behind it)
        wrapper.destroyed.connect(lambda *_, w=id(wrapper): _forget(w))
        return wrapper

    def compatibleParameterTypes(self):
        return ["enum", "string"]

    def compatibleOutputTypes(self):
        return ["outputString"]


_kept, _factory = [], None


def _forget(which):
    _kept[:] = [w for w in _kept if id(w) != which]


def register():
    global _factory
    if WidgetWrapper is None and _factory is None:
        _factory = _Factory()
        QgsGui.processingGuiRegistry().addParameterWidgetFactory(_factory)


def unregister():
    global _factory
    if _factory is not None:
        QgsGui.processingGuiRegistry().removeParameterWidgetFactory(_factory)
        _factory = None
