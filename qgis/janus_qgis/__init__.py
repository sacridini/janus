# SPDX-License-Identifier: GPL-3.0-or-later
"""Janus in QGIS: a thin loader of the tools that come with the Janus installed on this computer."""


def classFactory(iface):
    from .plugin import JanusPlugin

    return JanusPlugin(iface)
