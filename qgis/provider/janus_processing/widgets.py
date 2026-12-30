# SPDX-License-Identifier: GPL-3.0-or-later
"""The list of an enum parameter: the labels shown, the option stored (stable in models and scripts)."""

from processing.gui.wrappers import WidgetWrapper
from qgis.PyQt.QtWidgets import QComboBox


class LabelledEnum(WidgetWrapper):
    def createWidget(self, labels=None):
        combo = QComboBox()
        options = self.parameterDefinition().options()
        for value, label in zip(options, labels or options):
            combo.addItem(label, value)
        return combo

    def setValue(self, value):
        at = self.widget.findData(value)
        if at >= 0:
            self.widget.setCurrentIndex(at)

    def value(self):
        return self.widget.currentData()
