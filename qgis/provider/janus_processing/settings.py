# SPDX-License-Identifier: GPL-3.0-or-later
"""The CPU cores each tool uses by default: one stored value, shown in QGIS's options (Settings > Options >
Processing > Providers > Janus) and in the plugin's own Settings window. 0 is "automatic": three quarters of the
cores of the computer that runs, whatever they are."""

import os

from processing.core.ProcessingConfig import ProcessingConfig, Setting
from qgis.core import QgsSettings

GROUP = "Janus"
THREADS = "JANUS_THREADS"
KEY = f"Processing/Configuration/{THREADS}"    # (where ProcessingConfig keeps it; the plugin writes there too)


def cores():
    return os.cpu_count() or 1


def recommended():
    return max(1, cores() * 3 // 4)


def _whole(value):
    """What the options' window takes; it shows the message of the ValueError."""
    try:
        n = int(value)
    except (TypeError, ValueError):
        n = -1
    if not 0 <= n <= cores():
        raise ValueError(f"CPU cores: a whole number from 1 to {cores()}, or 0 for automatic ({recommended()}).")


def add(icon):
    ProcessingConfig.setGroupIcon(GROUP, icon)
    setting = Setting(GROUP, THREADS, f"CPU cores each tool uses by default (1 to {cores()}; 0: automatic, "
                      f"{recommended()}, three quarters)", 0, valuetype=Setting.INT, validator=_whole)
    ProcessingConfig.addSetting(setting)
    setting.read()


def remove():
    if THREADS in ProcessingConfig.settings:
        ProcessingConfig.removeSetting(THREADS)


def stored():
    """The number chosen; 0 for automatic."""
    value = (ProcessingConfig.getSetting(THREADS) if THREADS in ProcessingConfig.settings
             else QgsSettings().value(KEY, 0))
    try:    # (the options' window keeps it as text)
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def default_threads():
    """The cores a form starts with."""
    n = stored()
    return min(n, cores()) if n else recommended()
