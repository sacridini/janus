"""Writes crates/janus-gpu/src/colormaps_data.rs: the colormaps Janus takes from elsewhere.

    conda run -n geo python -I tools/make_colormaps.py FOLDER

FOLDER holds the cmocean and cmcrameri packages extracted (cmocean/rgb/*.txt, cmcrameri/cmaps/*.txt): only their
tables are read, as text. matplotlib (3.10) is imported for its own maps and ColorBrewer's.

A continuous map is kept as equally spaced keys, between which janus-gpu interpolates (colormaps.rs): as many keys as
needed for every one of the 256 colours of the original to be within MAX_ERROR (of 255) in each channel. A map with a
step (Oleron, where the sea meets the land) ends with the 256 colours themselves. ColorBrewer's continuous maps are
its own 9 (sequential) or 11 (diverging) colours, and the qualitative ones their colours.
"""

import sys
from pathlib import Path

import numpy as np
from matplotlib import _cm, colormaps

OUT = Path(__file__).resolve().parent.parent / "crates" / "janus-gpu" / "src" / "colormaps_data.rs"
MAX_ERROR = 4
KEYS = (17, 33, 65, 129, 256)


def bytes_of(colours):
    """Colours in 0..1 as bytes."""
    return np.floor(np.clip(np.asarray(colours, dtype=float)[:, :3], 0.0, 1.0) * 255.0 + 0.5).astype(int)


def interpolated(keys):
    """The 256 colours janus-gpu draws from the keys (Colormap::entry: 255 steps between two keys, each mixed by
    s / 256 in integers)."""
    out = []
    for i in range(256):
        j, s = divmod(i * (len(keys) - 1), 255)
        a = keys[j]
        b = keys[min(j + 1, len(keys) - 1)]
        out.append((a * (256 - s) + b * s) >> 8)
    return np.array(out)


def fitted(table):
    """(keys, maximum error) of a continuous map given as its 256 colours in 0..1."""
    table = np.asarray(table, dtype=float)[:, :3]
    original = bytes_of(table)
    x = np.linspace(0.0, 1.0, len(table))
    for n in KEYS:
        at = np.linspace(0.0, 1.0, n)
        keys = bytes_of(np.stack([np.interp(at, x, table[:, c]) for c in range(3)], axis=1))
        error = int(np.abs(interpolated(keys) - original).max())
        if error <= MAX_ERROR:
            return keys, error
    raise SystemExit(f"no {MAX_ERROR}/255 fit: error {error}")


def from_matplotlib(name):
    return fitted(colormaps[name](np.arange(256)))


def from_file(path):
    table = np.loadtxt(path)
    if table.shape != (256, 3):
        raise SystemExit(f"{path}: {table.shape}, not 256 colours")
    return fitted(table)


def brewer(name):
    """ColorBrewer's own colours, checked against matplotlib's map of them."""
    keys = bytes_of(getattr(_cm, f"_{name}_data"))
    original = bytes_of(colormaps[name](np.arange(256)))
    return keys, int(np.abs(interpolated(keys) - original).max())


def listed(colours):
    return bytes_of(colours), 0


def hexes(*colours):
    return bytes_of([[int(c[i:i + 2], 16) / 255.0 for i in (0, 2, 4)] for c in colours]), 0


def main():
    source = Path(sys.argv[1])
    ocean = lambda name: from_file(source / "cmocean" / "rgb" / f"{name}-rgb.txt")
    crameri = lambda name: from_file(source / "cmcrameri" / "cmaps" / f"{name}.txt")
    maps = []

    def add(group, name, made):
        maps.append((group, name, *made))

    # the order is the maps' indices in Janus: only ever add at the end
    add("Sequential", "Magma", from_matplotlib("magma"))
    add("Sequential", "Inferno", from_matplotlib("inferno"))
    add("Sequential", "Cividis", from_matplotlib("cividis"))
    for name in ("Batlow", "Lajolla", "Bamako", "Davos"):
        add("Sequential", name, crameri(name.lower()))
    for name in ("Thermal", "Haline", "Algae", "Ice", "Matter", "Rain"):
        add("Sequential", name, ocean(name.lower()))
    add("Rainbow", "Turbo", from_matplotlib("turbo"))
    add("Rainbow", "Terrain", from_matplotlib("terrain"))
    add("Rainbow", "Oleron", crameri("oleron"))
    for name in ("Blues", "Greens", "Reds", "Oranges", "Purples", "YlGn", "YlGnBu", "YlOrRd", "YlOrBr", "BuPu",
                 "PuBuGn", "RdPu"):
        add("Brewer", name, brewer(name))
    for name in ("RdYlGn", "RdYlBu", "PuOr", "PRGn"):
        add("Diverging", name, brewer(name))
    add("Diverging", "Coolwarm", from_matplotlib("coolwarm"))
    for name in ("Vik", "Roma", "Cork"):
        add("Diverging", name, crameri(name.lower()))
    add("Diverging", "Balance", ocean("balance"))
    add("Cyclic", "RomaO", crameri("romaO"))
    add("Cyclic", "Phase", ocean("phase"))
    for name, of in (("Tab10", "tab10"), ("Tab20", "tab20"), ("Set2", "Set2"), ("Set3", "Set3"),
                     ("Accent", "Accent"), ("Dark2", "Dark2")):
        add("Qualitative", name, listed(colormaps[of].colors))
    # Okabe & Ito's colours for every kind of colour vision (Color Universal Design, 2008), black last
    add("Qualitative", "Okabe-Ito", hexes("E69F00", "56B4E9", "009E73", "F0E442", "0072B2", "D55E00", "CC79A7",
                                          "000000"))
    # Paul Tol's bright and muted schemes (https://sronpersonalpages.nl/~pault/), muted's grey of no value last
    add("Qualitative", "Tol bright", hexes("4477AA", "EE6677", "228833", "CCBB44", "66CCEE", "AA3377", "BBBBBB"))
    add("Qualitative", "Tol muted", hexes("CC6677", "332288", "DDCC77", "117733", "88CCEE", "882255", "44AA99",
                                          "999933", "AA4499", "DDDDDD"))

    lines = [
        "// Generated by tools/make_colormaps.py: do not edit.",
        "//",
        "// matplotlib's maps (magma and inferno CC0, the others under its license), ColorBrewer's (Cynthia Brewer,",
        "// Mark Harrower and The Pennsylvania State University, Apache-2.0), Turbo (Google LLC, Apache-2.0), cmocean",
        "// (Kristen M. Thyng, MIT), Fabio Crameri's scientific colour maps (MIT), Okabe & Ito's and Paul Tol's colours",
        "// (tools/notices.py).",
        "",
        "use super::Group;",
        "",
        "/// Name, group and keys (0xRRGGBB), in the order of their indices after ImPlot's and Janus' own.",
        "#[rustfmt::skip]",
        "pub(super) const GENERATED: &[(&str, Group, &[u32])] = &[",
    ]
    for group, name, keys, error in maps:
        lines.append(f'    ("{name}", Group::{group}, &[')
        words = [f"0x{r:02x}{g:02x}{b:02x}" for r, g, b in keys]
        for k in range(0, len(words), 10):
            lines.append("        " + ", ".join(words[k:k + 10]) + ",")
        lines.append("    ]),")
        print(f"{name:<12} {group:<12} {len(keys):>3} keys, maximum error {error}")
        if error > MAX_ERROR:
            raise SystemExit(f"{name}: error {error}")
    lines.append("];")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
