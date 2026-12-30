# SPDX-License-Identifier: GPL-3.0-or-later
"""Runs Janus in another process: its events as they come, stopped when asked (no QGIS needed here)."""

import json
import os
import queue
import subprocess
import sys
import threading

# QGIS's own libraries, data and Python: Janus brings its GDAL and PROJ, another version of them
_QGIS_VARIABLES = ("GDAL_", "PROJ_", "OSGEO4W_", "QGIS_", "QT_", "PYTHON", "GEOTIFF_CSV", "SSL_CERT_FILE", "O4W_QT_")
_QGIS_PATHS = ("qgis", "osgeo4w")

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class Cancelled(Exception):
    pass


class Failed(Exception):
    pass


def environment():
    """The environment without what QGIS sets for itself."""
    keep = {k: v for k, v in os.environ.items() if not k.upper().startswith(_QGIS_VARIABLES)}
    if sys.platform == "win32":
        path = [p for p in os.environ.get("PATH", "").split(os.pathsep)
                if p and not any(q in p.lower() for q in _QGIS_PATHS)]
        keep = {k: v for k, v in keep.items() if k.upper() != "PATH"}
        keep["PATH"] = os.pathsep.join(path)
    return keep


def _event(line):
    """An event of `janus run`; None for any other line."""
    if line.startswith("{"):
        try:
            e = json.loads(line)
        except ValueError:
            return None
        if isinstance(e, dict) and "event" in e:
            return e
    return None


def run(program, args, folder, cancelled, hear):
    """`janus <args>` in `folder`. `cancelled()` is asked ten times a second; `hear(event)` gets every event, and any
    other line as {"event": "line", "text"}. Raises Cancelled, or Failed with the error."""
    p = subprocess.Popen([str(program), *map(str, args)], cwd=str(folder), env=environment(),
                         stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
    lines = queue.Queue()

    def read():
        for line in p.stdout:
            lines.put(line.rstrip())
        lines.put(None)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    said, error = [], None
    try:
        while True:
            if cancelled():
                raise Cancelled
            try:
                line = lines.get(timeout=0.1)
            except queue.Empty:
                continue
            if line is None:
                break
            if not line:
                continue
            event = _event(line)
            if event is None:
                said.append(line)
                event = {"event": "line", "text": line}
            if event["event"] == "error":
                error = event.get("message", "Janus failed")
            else:
                hear(event)
        if p.wait() != 0 or error:
            raise Failed(error or "\n".join(said[-20:]) or f"Janus ended with code {p.returncode}")
    finally:
        if p.poll() is None:    # only the process opened here
            p.kill()
            p.wait()
        reader.join(5)
        p.stdout.close()
