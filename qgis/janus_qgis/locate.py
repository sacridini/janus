# SPDX-License-Identifier: GPL-3.0-or-later
"""Finds the Janus installed on this computer and the folder of its QGIS tools (no QGIS needed here)."""

import os
import shutil
import sys
from pathlib import Path
from typing import NamedTuple

PACKAGE = "janus_processing"


class Found(NamedTuple):
    program: Path
    tools: "Path | None"    # the folder that holds the package of the tools; None: a Janus without them


def _places():
    """Where the installers put the program, the most likely first."""
    if sys.platform == "win32":
        # installer/janus.iss: {autopf}\Janus, for the user or for everyone
        for var, sub in (("LOCALAPPDATA", "Programs/Janus"), ("ProgramFiles", "Janus")):
            if os.environ.get(var):
                yield Path(os.environ[var]) / sub / "janus.exe"
    elif sys.platform == "darwin":
        for base in (Path("/Applications"), Path.home() / "Applications"):
            yield base / "Janus.app" / "Contents" / "MacOS" / "janus"
    else:
        # tools/package.py: a folder extracted anywhere; the usual places of one
        yield Path("/opt/janus/janus")
        for base in (Path.home() / ".local", Path("/usr/local")):
            yield base / "bin" / "janus"
            yield base / "janus" / "janus"


def _told():
    """The Janus that put this plugin here writes its path beside this file."""
    try:
        return (Path(__file__).parent / "program.txt").read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _on_path():
    """janus on the PATH; on Windows the folder on PATH holds jn.com alone, janus.exe in the folder above."""
    for name in ("janus", "jn"):
        found = shutil.which(name)
        if not found:
            continue
        found = Path(found).resolve()
        program = "janus.exe" if sys.platform == "win32" else "janus"
        for beside in (found.parent / program, found.parent.parent / program):
            if beside.is_file():
                return beside
    return None


def tools_of(program: Path):
    """The folder of the QGIS tools that come with a program, or None."""
    here = program.resolve().parent
    for folder in (here / "qgis", here.parent / "Resources" / "qgis", here.parent / "share" / "janus" / "qgis"):
        if (folder / PACKAGE / "__init__.py").is_file():
            return folder
    return None


def find(chosen: str = ""):
    """The Janus to use: the one chosen in the settings, JANUS_EXE, the one that put the plugin here, the installers'
    places, then the PATH. JANUS_QGIS_TOOLS names another folder of tools (for development). None without a Janus."""
    given = [Path(p) for p in (chosen, os.environ.get("JANUS_EXE", ""), _told()) if p]
    program = next((p for p in [*given, *_places()] if p.is_file()), None) or _on_path()
    if program is None:
        return None
    other = os.environ.get("JANUS_QGIS_TOOLS")
    return Found(program, Path(other) if other else tools_of(program))
