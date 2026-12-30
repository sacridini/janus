# SPDX-License-Identifier: GPL-3.0-or-later
"""The plugin: loads the Processing provider that comes with the Janus installed on this computer, and holds its
Settings and Check installation windows."""

import html
import importlib
import os
import sys

from qgis.core import Qgis, QgsApplication, QgsMessageLog, QgsSettings
from qgis.PyQt.QtCore import Qt, QUrl
from qgis.PyQt.QtGui import QCursor, QDesktopServices
from qgis.PyQt.QtWidgets import (
    QAction,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from . import locate

DOWNLOAD = "https://github.com/sacridini/janus/releases/latest"
PROGRAM = "janus/program"    # the setting that names another janus
THREADS = "JANUS_THREADS"    # the provider's setting (janus_processing/settings.py), 0: automatic
MENU = "Janus"


def cores():
    return os.cpu_count() or 1


def recommended():
    return max(1, cores() * 3 // 4)


def _setting():
    """(ProcessingConfig, whether the provider registered the setting there)."""
    try:
        from processing.core.ProcessingConfig import ProcessingConfig
    except ImportError:
        return None, False
    return ProcessingConfig, THREADS in ProcessingConfig.settings


def stored_threads():
    config, registered = _setting()
    value = config.getSetting(THREADS) if registered else QgsSettings().value(f"Processing/Configuration/{THREADS}", 0)
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def store_threads(n):
    config, registered = _setting()
    if registered:
        config.setSettingValue(THREADS, n)
    else:
        QgsSettings().setValue(f"Processing/Configuration/{THREADS}", n)


class SettingsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Janus: settings")
        self.setMinimumWidth(560)
        n = stored_threads()
        self.automatic = n == 0
        layout = QVBoxLayout(self)

        layout.addWidget(QLabel("<b>CPU cores each tool uses by default</b>"))
        row = QHBoxLayout()
        self.spin = QSpinBox()
        self.spin.setRange(1, cores())
        self.spin.setValue(min(n, cores()) if n else recommended())
        self.spin.setSuffix(" cores")
        self.use = QPushButton("Use the recommended")
        row.addWidget(self.spin)
        row.addWidget(self.use)
        row.addStretch()
        layout.addLayout(row)
        told = QLabel(f"This computer has {cores()} cores; recommended: {recommended()} (three quarters).")
        layout.addWidget(told)
        self.state = QLabel()
        layout.addWidget(self.state)
        layout.addSpacing(12)

        layout.addWidget(QLabel("<b>Janus program</b>"))
        row = QHBoxLayout()
        self.program = QLineEdit(QgsSettings().value(PROGRAM, "", type=str))
        self.program.setPlaceholderText("Found automatically")
        browse = QPushButton("Browse...")
        row.addWidget(self.program)
        row.addWidget(browse)
        layout.addLayout(row)
        self.detected = QLabel()
        self.detected.setWordWrap(True)
        self.detected.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.detected)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.use.clicked.connect(self.use_recommended)
        self.spin.valueChanged.connect(self.chose)
        browse.clicked.connect(self.browse)
        self.program.textChanged.connect(self.detect)
        self.tell()
        self.detect()

    def use_recommended(self):
        self.spin.setValue(recommended())
        self.automatic = True
        self.tell()

    def chose(self, _value):
        self.automatic = False
        self.tell()

    def tell(self):
        self.state.setText("<i>Automatic: follows the computer the tools run on.</i>" if self.automatic else
                           "<i>Chosen: this number is used on this profile.</i>")

    def browse(self):
        path, _ = QFileDialog.getOpenFileName(self, "The Janus program", self.program.text())
        if path:
            self.program.setText(path)

    def detect(self):
        found = locate.find(self.program.text().strip())
        chosen = self.program.text().strip()
        if found is None:
            text = "Janus was not found on this computer."
        else:
            text = f"Detected: {found.program}"
            if chosen and os.path.normcase(str(found.program)) != os.path.normcase(os.path.abspath(chosen)):
                text = f"{chosen} is not a file. {text}"
        self.detected.setText(text)

    def threads_to_store(self):
        return 0 if self.automatic else self.spin.value()


class JanusPlugin:
    def __init__(self, iface):
        self.iface = iface
        self.provider = None
        self.opener = None    # "Open in Janus" (janus_processing/open_in.py)
        self.actions = []
        self.problem = ""
        self._folder = None

    def initGui(self):
        for text, act in (("Settings...", self.settings), ("Check installation...", self.check)):
            action = QAction(text, self.iface.mainWindow())
            action.triggered.connect(act)
            self.iface.addPluginToMenu(MENU, action)
            self.actions.append(action)
        self.initProcessing()

    def initProcessing(self):
        """Also what qgis_process calls, without a window."""
        self.problem = ""
        found = self._found()
        if found is None:
            self._say("Janus is not installed on this computer: its tools need it.", "Download", self._download)
            return
        if found.tools is None:
            self._say(f"{found.program} has no QGIS tools: update Janus.", "Download", self._download)
            return
        # (nothing written beside the tools: the folder is the program's, on macOS a signed application)
        kept, sys.dont_write_bytecode = sys.dont_write_bytecode, True
        try:
            self._folder = str(found.tools)
            sys.path.insert(0, self._folder)
            package = importlib.import_module(locate.PACKAGE)
            self.provider = package.provider(str(found.program))
            if self.iface is not None and hasattr(package, "opener"):
                self.opener = package.opener(self.iface, str(found.program), MENU)
        except Exception as e:  # noqa: BLE001 (a broken installation must not stop QGIS)
            self.provider = None
            self._forget()
            self._say(str(e) if type(e).__name__ == "JanusError" else
                      f"The tools of {found.program} were not loaded: {e}", "Download", self._download)
            return
        finally:
            sys.dont_write_bytecode = kept
        QgsApplication.processingRegistry().addProvider(self.provider)

    def unload(self):
        for action in self.actions:
            self.iface.removePluginMenu(MENU, action)
        self.actions = []
        self._remove()

    def _remove(self):
        if self.opener is not None:
            self.opener.remove()
            self.opener = None
        if self.provider is not None:
            QgsApplication.processingRegistry().removeProvider(self.provider)
            self.provider = None
        self._forget()

    def _forget(self):
        """The tools are read again the next time: those of a Janus updated meanwhile."""
        if self._folder in sys.path:
            sys.path.remove(self._folder)
        for name in [n for n in sys.modules if n.split(".")[0] == locate.PACKAGE]:
            del sys.modules[name]

    @staticmethod
    def _found():
        return locate.find(QgsSettings().value(PROGRAM, "", type=str))

    def settings(self):
        dialog = SettingsDialog(self.iface.mainWindow() if self.iface else None)
        if dialog.exec():
            self.apply(dialog)

    def apply(self, dialog):
        store_threads(dialog.threads_to_store())
        program = dialog.program.text().strip()
        if program != QgsSettings().value(PROGRAM, "", type=str):
            QgsSettings().setValue(PROGRAM, program)
            self._remove()
            self.initProcessing()

    def checks(self):
        """What is found: rows of (what, good, why). The tools are loaded again."""
        self._remove()
        self.initProcessing()
        found = self._found()
        if found is None:
            return [("Janus", False, "Not installed on this computer.")]
        rows = [("Program", True, str(found.program))]
        if self.provider is None:
            rows.append(("Tools", False, self.problem or "Not loaded."))
            return rows
        rows.append(("Version", True, f"Janus {self.provider.catalogue.get('janus')}"))
        rows.append(("QGIS tools", True, str(found.tools)))
        n = len(self.provider.algorithms())
        rows.append(("Processing toolbox", n > 0, f"{n} Janus tools are loaded."))
        return rows

    def check(self):
        QgsApplication.setOverrideCursor(QCursor(Qt.CursorShape.WaitCursor))
        try:
            rows = self.checks()
        finally:
            QgsApplication.restoreOverrideCursor()
        box = QMessageBox(self.iface.mainWindow() if self.iface else None)
        box.setWindowTitle("Janus")
        wrong = not all(good for _, good, _ in rows)
        box.setIcon(QMessageBox.Icon.Warning if wrong else QMessageBox.Icon.Information)
        box.setText("Something is left to put right." if wrong else "All is well with Janus in QGIS.")
        mark = {True: "\u2713", False: "\u2717"}
        box.setInformativeText("".join(f"<p>{mark[good]} <b>{html.escape(what)}</b><br>{html.escape(why)}</p>"
                                       for what, good, why in rows))
        if wrong:
            get = box.addButton("Download", QMessageBox.ButtonRole.AcceptRole)
            get.clicked.connect(self._download)
        box.addButton(QMessageBox.StandardButton.Close)
        box.exec()

    @staticmethod
    def _download():
        QDesktopServices.openUrl(QUrl(DOWNLOAD))

    def _say(self, text, button=None, act=None):
        self.problem = text
        QgsMessageLog.logMessage(text, "Janus", Qgis.MessageLevel.Warning)
        if self.iface is None:
            return
        bar = self.iface.messageBar()
        item = bar.createMessage("Janus", text)
        if button:
            b = QPushButton(button, item)
            b.clicked.connect(lambda: act())
            item.layout().addWidget(b)
        bar.pushWidget(item, Qgis.MessageLevel.Warning)
