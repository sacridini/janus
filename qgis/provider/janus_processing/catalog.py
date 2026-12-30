# SPDX-License-Identifier: GPL-3.0-or-later
"""The catalogue of Janus's tools (`janus tools --json`), kept in the QGIS profile so that QGIS does not start Janus
every time (no QGIS needed here)."""

import json
import os
import re
import subprocess
from pathlib import Path

from . import process

PROTOCOL = 1    # what this plugin understands of `tools` and `run`
FORMAT = 2      # of the catalogue as kept: raised when what _good asks of it changes, so that it is asked again
# the first Janus with `tools` and `run`. An older one opens its window on arguments it does not know, so it is not
# asked: this changes at the release that ships them
MIN_JANUS = "1.37.0"


class JanusError(Exception):
    pass


def _ask(program, args, timeout):
    try:
        r = subprocess.run([str(program), *args], stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout,
                           env=process.environment(), creationflags=process.NO_WINDOW, check=False)
    except subprocess.TimeoutExpired:    # (subprocess.run ends the process it started)
        raise JanusError(f"{program} did not answer `{' '.join(args)}` in {timeout} s: update Janus.") from None
    except OSError as e:
        raise JanusError(f"{program} could not be started: {e}") from None
    if r.returncode != 0:
        said = (r.stderr or r.stdout).decode("utf-8", "replace").strip().splitlines()
        raise JanusError(f"{program} {' '.join(args)} failed: {said[-1] if said else r.returncode}")
    return r.stdout.decode("utf-8", "replace")


def _numbers(version):
    return tuple(int(n) for n in re.findall(r"\d+", version)[:3])


def check(program):
    """The version of a Janus that has `tools` and `run`. `--version` and `--help` answer without a window in every
    Janus, so they are asked first."""
    said = _ask(program, ["--version"], 30)
    found = re.search(r"^Janus (\d+\.\d+\.\d+)", said, re.MULTILINE)
    if not found:
        raise JanusError(f"{program} is not Janus: it says {said.strip()[:80]!r} to --version.")
    version = found.group(1)
    if _numbers(version) < _numbers(MIN_JANUS):
        raise JanusError(f"Janus {version} is too old for the QGIS tools ({MIN_JANUS} or later): update Janus.")
    if not re.search(r"\bjn tools\b", _ask(program, ["--help"], 30)):
        raise JanusError(f"This Janus {version} has no command line for other programs: update Janus.")
    return version


def _key(program):
    s = Path(program).stat()
    return {"program": str(Path(program).resolve()), "mtime": s.st_mtime_ns, "size": s.st_size, "format": FORMAT}


def _colormap(c):
    return (isinstance(c, dict) and isinstance(c.get("kind"), str) and isinstance(c.get("colours"), list)
            and len(c["colours"]) >= 2)


def _good(catalogue):
    if not (isinstance(catalogue, dict) and catalogue.get("protocol") == PROTOCOL
            and isinstance(catalogue.get("tools"), list) and isinstance(catalogue.get("colormaps"), dict)):
        return False
    colormaps = catalogue["colormaps"]
    # the ones the plugin falls back to, and every one with its kind and colours
    return ({"Viridis", "Paired", "Tab20", "Glasbey 32"} <= colormaps.keys()
            and all(_colormap(c) for c in colormaps.values()))


def load(program, cache):
    """The catalogue of the Janus at `program`, from the file `cache` when that program did not change."""
    key = _key(program)
    try:
        kept = json.loads(Path(cache).read_text(encoding="utf-8"))
        if kept["key"] == key and _good(kept["catalogue"]):
            return kept["catalogue"]
    except (OSError, ValueError, KeyError, TypeError):
        pass    # (no cache, or a broken one: asked again)
    check(program)
    said = _ask(program, ["tools", "--json"], 60)
    try:
        catalogue = json.loads(said)
    except ValueError:
        raise JanusError(f"{program} tools --json did not answer with JSON.") from None
    if not isinstance(catalogue, dict) or catalogue.get("protocol") != PROTOCOL:
        speaks = catalogue.get("protocol") if isinstance(catalogue, dict) else None
        raise JanusError(f"This Janus speaks protocol {speaks} and the plugin protocol {PROTOCOL}: update the "
                         "older of the two.")
    if not _good(catalogue):
        raise JanusError(f"{program} tools --json gave no tools.")
    try:
        cache = Path(cache)
        cache.parent.mkdir(parents=True, exist_ok=True)
        part = cache.with_name(cache.name + f".{os.getpid()}")
        part.write_text(json.dumps({"key": key, "catalogue": catalogue}), encoding="utf-8")
        os.replace(part, cache)
    except OSError:
        pass    # (a profile that cannot be written: asked again next time)
    return catalogue
