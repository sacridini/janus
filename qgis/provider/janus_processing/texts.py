# SPDX-License-Identifier: GPL-3.0-or-later
"""The descriptors' texts are written for Janus's own window (its pins, its chart, "File > Open"): said here for
QGIS."""

import re

# (pattern, what it becomes), in this order; a sentence is matched from its first letter to its full stop
_CHANGES = [(re.compile(a), b) for a, b in (
    # whole sentences about the chart, a pixel's run or a window of Janus
    (r" ?The result is a cluster map; hover it[^.]*\.", " The result is a cluster map."),
    (r" ?Run from the Classification window with samples, each", " With samples, each"),
    (r" ?On the chart: [^.]*\.", ""),
    (r" ?On the chart there is no scene[^.]*\.", ""),
    (r" ?The chart draws [^.]*\.", ""),
    (r" ?A pixel run [^.]*\.", ""),
    (r"; a pixel run [^.]*\.", "."),
    (r" ?Raster runs only\.", ""),
    (r" ?The (?:windows need their neighbours|neighbourhoods need the whole map): raster runs only\.", ""),
    (r": raster runs only\.", "."),
    (r"Observations the chart leaves out \((.*?)\) are left out", r"Observations without a value (\1) are left out"),
    # the places with a class
    (r"drop pins on places you know \((.*?)\), add them below as classes and name them",
     r"give a layer of places you know (\1) and the field with their class"),
    (r"The endmembers are the (?:bands|spectra) of pins(?: at the map's date)?\.",
     "The endmembers are the spectra of the places you give, one per class."),
    (r" \(a pin's whole series\)", ""),
    # what a run writes
    (r"; try the visible area, an ROI or fewer samples first", "; try a small extent or fewer samples first"),
    (r"choose the ROI, or the visible area, and", "choose a small extent and"),
    (r",? (?:and opens? (?:it|each) as a (?:new layer|series of its own)|opened as a (?:new|vector) layer)"
     r"(?:,? (?:ready )?for LandTrendr, BFAST and the other tools)?", ""),
    (r" \(opened as (?:a (?:new|vector) layer|layers)(?:: hover it[^)]*)?\)", ""),
    (r" and opened as a new layer with", " with"),
    (r"; they open as a new layer", ""),
    (r",? as a new layer\b", ""),
    (r"\b(?:A raster run|A run) writes", "It writes"),
    (r"; a raster run writes (.*?), a pixel run [^.]*\.", r"; it writes \1."),
    (r"^Raster runs: (\w)", lambda m: m[1].upper()),
    (r" \(raster runs\)", ""),
    # other series and layers
    (r"another open series \(File > Open\)", "another series"),
    (r"another open (series|layer)", r"another \1"),
    (r", picked below", ""),
    (r"so check such pixels on the chart", "so check such pixels"),
    # a decimal year, which the form asks as a date
    (r"; 0: (the (?:first|last) date|every date but the reference)\.", r"; not set: \1."),
)]

# what must not be left in a text (qgis/tests)
FOREIGN = re.compile(r"\bpins?\b|\bhover\b|File >|\bROI\b|visible area|on the chart|raster runs?\b|pixel run|"
                     r"new layer|open (?:series|layer)", re.IGNORECASE)


def for_qgis(text):
    for pattern, new in _CHANGES:
        text = pattern.sub(new, text)
    return text.strip()


def tool_for_qgis(tool):
    """The descriptor with its texts said for QGIS."""
    return {**tool, "description": for_qgis(tool["description"]),
            "params": [{**p, "help": for_qgis(p["help"])} for p in tool["params"]]}
