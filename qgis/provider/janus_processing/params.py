# SPDX-License-Identifier: GPL-3.0-or-later
"""A tool's form, from its descriptor: what it asks for, the Processing parameters and the help."""

import html
import re

from qgis.core import (
    QgsProcessingParameterBoolean,
    QgsProcessingParameterDateTime,
    QgsProcessingParameterEnum,
    QgsProcessingParameterExtent,
    QgsProcessingParameterFeatureSource,
    QgsProcessingParameterField,
    QgsProcessingParameterFile,
    QgsProcessingParameterMapLayer,
    QgsProcessingParameterMultipleLayers,
    QgsProcessingParameterNumber,
    QgsProcessingParameterRasterLayer,
    QgsProcessingParameterString,
)

from . import compat, settings, widgets

# the kinds of parameter and of input this plugin knows; a newer Janus may have others
KINDS = ("int", "float", "bool", "enum", "text", "multi", "file", "series", "layers", "folder", "patterns",
         "endmembers")
INPUTS = (None, "series", "layers", "folder")
SAMPLE_KINDS = ("patterns", "endmembers")    # asked as a vector layer and its class field
NAMING = ("som", "kmeans")    # samples only name their clusters
FILES = {"dem": "raster", "gswo": "raster", "noise_region": "map"}    # a parameter's id: its picker (else a file)
# the keys the form has of its own: a tool's parameter of one of these names gets the prefix P_
RESERVED = {"SERIES", "SERIES_FOLDER", "BAND", "EXPRESSION", "QA_BAND", "QA_RULE", "EXTENT", "THREADS", "SAMPLES",
            "SAMPLES_FIELD", "DATE", "LOAD"}
QA_RULES = {
    "automatic": "Automatic (from the band's name: QA_PIXEL, SCL or Fmask)",
    "fmask": "Fmask",
    "landsat_c2": "Landsat Collection 2 (QA_PIXEL)",
    "scl": "Sentinel-2 Scene Classification (SCL)",
    "hls_fmask": "HLS Fmask",
    "nonzero": "Any non-zero value",
}


CORES_HELP = ("CPU cores to use", "The most processor cores this run uses. The default is set in Plugins > Janus > "
              "Settings, three quarters of the cores unless changed.")


class Unsupported(Exception):
    """A tool this plugin cannot make a form for: of a newer Janus."""


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def key_of(param):
    key = param["id"].upper()
    return f"P_{key}" if key in RESERVED or key.startswith(("OUTPUT_", "ROLE_")) else key


def check_supported(tool):
    """Raises Unsupported when the form of a tool cannot be made."""
    if tool.get("input") not in INPUTS:
        raise Unsupported(f"it reads {tool['input']}")
    for p in tool["params"]:
        if p["type"] not in KINDS:
            raise Unsupported(f"its parameter {p['id']} is of the kind {p['type']}")


def stored(option):
    """An enum's option as the form stores it: QGIS splits a value at its commas ("8,16,32" is "8-16-32")."""
    return option.replace(",", "-")


def input_kind(tool):
    return tool.get("input") or "series"


def switches(tool, folder_results):
    """The bool parameters that only turn outputs on: not shown, on when one of their outputs is asked for."""
    if folder_results:
        return set()
    bools = {p["id"] for p in tool["params"] if p["type"] == "bool"}
    return {o["when"] for o in tool["outputs"] if o.get("when") in bools}


def takes_date(tool):
    """Whether the job's `date` says the map's date (unmix's endmembers, or a `date` parameter replaced by it)."""
    return tool["id"] == "unmix" or any(p["id"] == "date" for p in tool["params"])


def shown_params(tool, folder_results):
    """The descriptor's parameters that are fields of their own in the form."""
    hidden = switches(tool, folder_results)
    return [p for p in tool["params"]
            if p["type"] not in ("series", "layers", "folder", *SAMPLE_KINDS) and p["id"] != "date"
            and p["id"] not in hidden]


def second_series(tool):
    """The parameters that are another series (the job's `coarse`)."""
    return [p for p in tool["params"] if p["type"] == "series"]


def needs_second(tool_id, value):
    """Whether the other series is needed; `value(id)` is a parameter's value (as Janus's coregister_ui does)."""
    if tool_id == "lagged_correlation":
        return value("y_mode") != "file"
    if tool_id == "coregister":
        return value("reference") == "layer"
    return True


def sampled(tool):
    """"required" or "optional" when the tool takes places with a class, else None."""
    if any(p["type"] in SAMPLE_KINDS for p in tool["params"]):
        return "required"
    return "optional" if tool["id"] in NAMING else None


def wants_band(tool):
    requires = tool["requires"]
    return (input_kind(tool) == "series" and not requires.get("bands") and not requires.get("all_bands")
            and not requires.get("optional_bands") and requires.get("time") != "spectrum")


def wants_qa(tool):
    return input_kind(tool) == "series" and tool["requires"].get("time") != "spectrum"


def requirements(tool):
    r, kind = tool["requires"], input_kind(tool)
    if kind == "layers":
        return ["two or more maps of change dates (results of other tools, in years)"]
    if kind == "folder":
        return ["a folder of Sentinel-2 Level 1C products (.SAFE)"]
    out = []
    spectrum = r.get("time") == "spectrum"
    if spectrum:
        out.append("one image with a band per wavelength (hyperspectral)")
    elif r.get("time") == "annual":
        out.append("an annual series (one value per year)")
    elif r.get("time") == "regular":
        out.append("a regular time step")
    if r.get("min_dates") and not spectrum:
        out.append(f"at least {r['min_dates']} date{'s' if r['min_dates'] > 1 else ''}")
    if r.get("min_per_year"):
        out.append(f"at least {r['min_per_year']} date{'s' if r['min_per_year'] > 1 else ''} per year")
    if r.get("bands"):
        out.append(f"several bands per date ({', '.join(r['bands'])})")
    if r.get("all_bands"):
        out.append("every band of each date is read")
    if r.get("optional_bands"):
        out.append(f"{'may use' if not r.get('bands') else 'optional'}: {', '.join(r['optional_bands'])}")
    return out


SERIES_HELP = ("The files of the series, one per date, or one file of a band per date: layers open in QGIS "
               "or files; or the folder that holds them. The dates are read from the FILE names (or, of a file of "
               "several bands, from the band descriptions), not from the layers' names.")
SPECTRUM_HELP = ("One image with a band per wavelength (hyperspectral: EnMAP, PRISMA, EMIT...), as a layer open in "
                 "QGIS or a file; or the folder that holds it.")


def _roles(tool):
    r = tool["requires"]
    return [*(r.get("bands") or []), *(r.get("optional_bands") or [])]


def _date_help(tool):
    if tool["id"] == "unmix":
        return ("The date of the endmembers' spectra (the series' nearest). Not set: the median of all the dates.",
                "Date of the endmembers (not set: the median of the dates)")
    what = "predicted" if tool["id"] == "ccdc_synthetic" else "whose bands are transformed"
    return (f"The date {what} (the series' nearest). Not set: the last date of the series.",
            "Date (not set: the last date)")


def input_rows(tool):
    kind, t = input_kind(tool), tool["requires"]
    if kind == "layers":
        return [("Maps of change dates", "Two or more maps in years (layers open in QGIS, or files), band 1 of each. "
                 "The outputs are on the grid of the first one.")]
    if kind == "folder":
        return [("Level 1C folder", "A .SAFE folder of a Sentinel-2 Level 1C product, or a folder that holds them "
                 "(each is processed in turn, one at a time).")]
    spectrum = t.get("time") == "spectrum"
    rows = [("Hyperspectral image", SPECTRUM_HELP) if spectrum else ("Time series", SERIES_HELP)]
    if wants_band(tool):
        rows.append(("Band, expression", "For files of several bands: the band read, or an index (NDVI, EVI, "
                     "NBR...) or a formula of the bands (b4, nir, red...), which needs band names."))
    if wants_qa(tool):
        rows.append(("Quality band", "The band of each file that masks cloud, shadow, cirrus and snow (not water). "
                     "Not set: the tool finds it by its name when it can."))
    for p in second_series(tool):
        rows.append((p["label"], "Another series (layers or files, or a folder of files), with its dates in the file "
                     "names. All its bands of each date are read, except the quality band."
                     + (" The first band of each date is the driver." if tool["id"] == "lagged_correlation" else "")))
    samples = sampled(tool)
    if samples:
        rows.append(("Samples, class field", "Points or polygons of places whose class you know, and the field with "
                     "the class (features without one are left out). "
                     + ("Each cluster is named by the class of most samples in it (optional)." if samples == "optional"
                        else "One pattern or endmember is made per class.")))
    if takes_date(tool):
        rows.append(("Date", _date_help(tool)[0]))
    rows.append(("Extent", "Only this area is computed."))
    return rows


def help_html(tool, folder_results, outputs):
    """The tool's help; `outputs` is [(name, text)]."""
    e = html.escape

    def rows(title, items):
        return f"<h3>{title}</h3>" + "".join(f"<p><b>{e(a)}</b>: {e(b)}</p>" for a, b in items)

    params = [(p["label"], p["help"] + (f" ({p['unit']})" if p.get("unit") and not is_moment(p) else ""))
              for p in shown_params(tool, folder_results)]
    memory = ""
    if tool["id"] == "level2":
        memory = ("<p><b>Memory:</b> a Sentinel-2 scene needs about 13 GiB (18 GiB with the merge of the 20 m bands) "
                  "and takes minutes; close what you can before a run. It can be cancelled only between scenes.</p>")
    return (f"<p>{e(tool['description'])}</p><p><b>Needs:</b> {e('; '.join(requirements(tool)))}.</p>" + memory
            + rows("Inputs", input_rows(tool)) + rows("Parameters", [*params, CORES_HELP]) + rows("Outputs", outputs)
            + "<p>Computed by Janus, in another process.</p>")


def _wrapper(parameter, labels):
    # (QGIS 3 takes the class, QGIS 4.4 the type: see widgets.py)
    maker = {"class": f"{__package__}.widgets.LabelledEnum"} if widgets.WidgetWrapper else {"widget_type": widgets.WIDGET}
    parameter.setMetadata({"widget_wrapper": {"labels": labels, **maker}})


def qa_rule():
    rule = QgsProcessingParameterEnum("QA_RULE", "Quality band codes", list(QA_RULES), False, "automatic", True, True)
    _wrapper(rule, list(QA_RULES.values()))
    return rule


def is_moment(p):
    """Whether a number is a date (a decimal year, 0 for the tool's own choice): the form asks for a date."""
    return p["type"] == "float" and p.get("unit") == "decimal year"


def _number(key, label, p):
    default = p.get("default")
    q = QgsProcessingParameterNumber(key, label, compat.INTEGER if p["type"] == "int" else compat.DOUBLE, default)
    if p.get("min") is not None:
        q.setMinimum(p["min"])
    if p.get("max") is not None:
        q.setMaximum(p["max"])
    if p["type"] == "float":
        # (the form shows 6 decimals unless told: 0.99999999 would be rounded to 1)
        written = [f"{v:.10f}".rstrip("0") for v in (default, p.get("min"), p.get("max")) if v is not None]
        decimals = max((len(v.partition(".")[2]) for v in written), default=0)
        if decimals > 6:
            q.setMetadata({"widget_wrapper": {"decimals": min(decimals, 10)}})
    return q


def parameter(p, key=None):
    """The Processing parameter of one descriptor parameter."""
    key, label, default, kind = key or key_of(p), p["label"], p.get("default"), p["type"]
    if is_moment(p):
        return QgsProcessingParameterDateTime(key, label, compat.DATE_ONLY, optional=True)
    if p.get("unit"):
        label = f"{label} ({p['unit']})"
    if kind == "bool":
        return QgsProcessingParameterBoolean(key, label, defaultValue=default)
    if kind in ("enum", "multi"):
        options = [stored(o) for o in p["options"]]
        many = kind == "multi"
        q = QgsProcessingParameterEnum(key, label, options, many, default if many else stored(default), False, True)
        _wrapper(q, p.get("labels") or options)
        return q
    if kind in ("int", "float"):
        return _number(key, label, p)
    if kind == "file":
        picker = FILES.get(p["id"])
        if picker == "raster":
            return QgsProcessingParameterRasterLayer(key, label, optional=True)
        if picker == "map":
            return QgsProcessingParameterMapLayer(key, label, optional=True)
        return QgsProcessingParameterFile(key, label, optional=True)
    return QgsProcessingParameterString(key, label, default, optional=True)


def add_inputs(add, tool):
    """The inputs of a tool, before its parameters. `add(parameter, help, advanced=False)`."""
    kind = input_kind(tool)
    if kind == "layers":
        add(QgsProcessingParameterMultipleLayers("MAPS", "Maps of change dates: layers open in QGIS, or files",
                                                 compat.RASTER, optional=True),
            "Two or more maps whose values are years.")
        return
    if kind == "folder":
        p = next(p for p in tool["params"] if p["type"] == "folder")
        add(QgsProcessingParameterFile(key_of(p), p["label"], compat.FOLDER), p["help"])
        return
    spectrum = tool["requires"].get("time") == "spectrum"
    name = "Hyperspectral image: a layer open in QGIS, or a file" if spectrum else \
        "Time series: layers open in QGIS, or files"
    add(QgsProcessingParameterMultipleLayers("SERIES", name, compat.RASTER, optional=True),
        "One image with a band per wavelength. Give this or the folder below." if spectrum else
        "One file per date, or one file with a band per date. The dates come from the file names (or band "
        "descriptions), not from the layer names. Give this or the folder below.")
    add(QgsProcessingParameterFile("SERIES_FOLDER", "or: folder of the image" if spectrum else
                                   "or: folder of the series (one file per date)", compat.FOLDER, optional=True),
        "A folder with the image." if spectrum else "A folder with one raster per date, the date in each file's name.")
    requires = tool["requires"]
    if wants_band(tool):
        add(QgsProcessingParameterNumber("BAND", "Band (of files with several bands)", compat.INTEGER, 1, True, 1),
            "The band read from each date's file.")
        add(QgsProcessingParameterString("EXPRESSION", "Index or formula instead of a band (NDVI, EVI...)",
                                         optional=True),
            "An index by name or a formula of the bands; the files' bands need names.")
    for role in _roles(tool):
        optional = role in (requires.get("optional_bands") or [])
        add(QgsProcessingParameterNumber(f"ROLE_{role.upper()}", f"{role.upper() if len(role) < 4 else role.title()} "
                                         "band (automatic from the band names)", compat.INTEGER, None, True, 1),
            "Only needed when the band names do not tell it." + (" Optional." if optional else ""), True)
    if wants_qa(tool):
        add(QgsProcessingParameterNumber("QA_BAND", "Quality band (cloud mask)", compat.INTEGER, None, True, 1),
            "The band of each file whose codes mask cloud, shadow, cirrus and snow (not water). Not set: found by "
            "its name, when the files have one.")
        add(qa_rule(), "How the quality band's values are read.")


def add_others(add, tool):
    """The other series, the places with a class and the date."""
    for p in second_series(tool):
        key = key_of(p)
        sometimes = tool["id"] in ("lagged_correlation", "coregister")
        suffix = " (when the driver is a series)" if tool["id"] == "lagged_correlation" else \
            " (when the reference is a layer)" if tool["id"] == "coregister" else ""
        add(QgsProcessingParameterMultipleLayers(key, f"{p['label']}: layers open in QGIS, or files{suffix}",
                                                 compat.RASTER, optional=True),
            ("Only needed in that mode. " if sometimes else "") + "Give this or the folder below.")
        add(QgsProcessingParameterFile(f"{key}_FOLDER", f"or: folder of the {p['label'].lower()}", compat.FOLDER,
                                       optional=True), "A folder with one raster per date.")
    samples = sampled(tool)
    if samples:
        optional = samples == "optional"
        endmembers = any(p["type"] == "endmembers" for p in tool["params"])
        what = "Samples that name the clusters" if optional else \
            "Endmembers: points or polygons with a class field" if endmembers else \
            "Classes: points or polygons with a class field"
        add(QgsProcessingParameterFeatureSource("SAMPLES", what, [compat.VECTOR_POINT, compat.VECTOR_POLYGON],
                                                optional=optional),
            "Places whose class you know. The layer may be filtered, or use its selected features only.")
        add(QgsProcessingParameterField("SAMPLES_FIELD", "Field with the class", None, "SAMPLES", compat.ANY_FIELD,
                                        False, optional),
            "Features without a value in it are left out.")
    if takes_date(tool):
        help_text, label = _date_help(tool)
        add(QgsProcessingParameterDateTime("DATE", label, compat.DATE_ONLY, optional=True), help_text)


def add_parameters(add, tool, folder_results):
    for k, p in enumerate(shown_params(tool, folder_results)):
        add(parameter(p), p["help"], k >= 4 and p["type"] != "file")


def add_extent(add):
    add(QgsProcessingParameterExtent("EXTENT", "Only this extent", optional=True),
        "In any CRS; the whole series when not set.")


def add_cores(add):
    cores = settings.cores()
    add(QgsProcessingParameterNumber("THREADS", f"CPU cores to use (this computer has {cores})",
                                     compat.INTEGER, settings.default_threads(), False, 1, cores),
        "The most processor cores this run uses at the same time.")
