# SPDX-License-Identifier: GPL-3.0-or-later
"""The list of an enum parameter: the labels shown, the option stored (stable in models and scripts). A parameter of
several options is a list of boxes to tick."""

from processing.gui.wrappers import WidgetWrapper
from qgis.gui import QgsCheckableComboBox
from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtWidgets import QComboBox


class LabelledEnum(WidgetWrapper):
    def createWidget(self, labels=None):
        many = self.parameterDefinition().allowMultiple()
        combo = QgsCheckableComboBox() if many else QComboBox()
        options = self.parameterDefinition().options()
        for value, label in zip(options, labels or options):
            combo.addItem(label, value)
        return combo

    def setValue(self, value):
        if not self.parameterDefinition().allowMultiple():
            at = self.widget.findData(value)
            if at >= 0:
                self.widget.setCurrentIndex(at)
            return
        chosen = value.split(",") if isinstance(value, str) else list(value or [])
        for k in range(self.widget.count()):
            ticked = self.widget.itemData(k) in chosen
            self.widget.setItemCheckState(k, Qt.CheckState.Checked if ticked else Qt.CheckState.Unchecked)

    def value(self):
        if self.parameterDefinition().allowMultiple():
            return [str(v) for v in self.widget.checkedItemsData()]
        return self.widget.currentData()
