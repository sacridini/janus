# SPDX-License-Identifier: GPL-3.0-or-later
"""Janus's tools for QGIS's Processing. It comes with Janus; the plugin `janus_qgis` loads it."""


def provider(program: str):
    """The Processing provider, its tools run by the Janus at `program`. Raises catalog.JanusError when that Janus
    cannot be asked for its tools (too old, broken)."""
    from .provider import JanusProvider

    return JanusProvider(program)


def opener(iface, program: str, menu: str):
    """"Open in Janus" in QGIS's menus, until its `remove()`."""
    from .open_in import OpenIn

    return OpenIn(iface, program, menu)
