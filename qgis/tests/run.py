# SPDX-License-Identifier: GPL-3.0-or-later
"""The QGIS plugin tested in a QGIS without a window, with a Janus of this computer (JANUS_EXE, else target/release).

    python-qgis-ltr.bat qgis\\tests\\run.py                      (all)
    python-qgis-ltr.bat qgis\\tests\\run.py TestRuns TestStyle   (some classes: to run the suite in parts at a time)

The settings and the profile are made in a temporary folder: nothing of the user's QGIS is read or written. Every run of
Janus is held to JANUS_TEST_THREADS cores (2).
"""

import atexit
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TEMP = Path(tempfile.mkdtemp(prefix="janus-qgis-test-"))
atexit.register(shutil.rmtree, TEMP, True)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["QGIS_CUSTOM_CONFIG_PATH"] = str(TEMP / "profile")
os.environ["JANUS_QGIS_TOOLS"] = str(ROOT / "provider")
os.environ.setdefault("JANUS_EXE", str(ROOT.parent / "target" / "release" /
                                       ("janus.exe" if sys.platform == "win32" else "janus")))
sys.path[:0] = [str(ROOT), str(ROOT / "provider")]
sys.dont_write_bytecode = True
THREADS = int(os.environ.get("JANUS_TEST_THREADS", "2"))
JANUS = os.environ["JANUS_EXE"]

from qgis.PyQt.QtCore import QCoreApplication, QSettings  # noqa: E402

# a script's QgsSettings are the registry's unless told otherwise: ini files of the temporary folder
QSettings.setDefaultFormat(QSettings.Format.IniFormat)
QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(TEMP / "settings"))
QCoreApplication.setOrganizationName("JanusTest")
QCoreApplication.setApplicationName("JanusTest")

import numpy as np  # noqa: E402
from osgeo import gdal, osr  # noqa: E402
from qgis.core import (  # noqa: E402
    NULL,
    QgsApplication,
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsProcessingAlgRunnerTask,
    QgsProcessingContext,
    QgsProcessingException,
    QgsProcessingFeedback,
    QgsProcessingModelAlgorithm,
    QgsProcessingModelChildAlgorithm,
    QgsProcessingModelChildParameterSource,
    QgsProcessingModelOutput,
    QgsProcessingModelParameter,
    QgsProcessingParameterMultipleLayers,
    QgsProcessingUtils,
    QgsProject,
    QgsRasterLayer,
    QgsRectangle,
    QgsSettings,
)

APP = QgsApplication([], False)
APP.initQgis()
sys.path.append(os.path.join(QgsApplication.pkgDataPath(), "python", "plugins"))
assert str(TEMP) in QgsSettings().fileName().replace("/", os.sep), f"settings not isolated: {QgsSettings().fileName()}"

import processing  # noqa: E402
from processing.core.Processing import Processing  # noqa: E402
from processing.gui.RenderingStyles import RenderingStyles  # noqa: E402

Processing.initialize()

import janus_qgis  # noqa: E402
from janus_qgis import locate, plugin  # noqa: E402

gdal.UseExceptions()
PLUGIN = janus_qgis.classFactory(None)
PLUGIN.initProcessing()
if PLUGIN.provider is None:
    raise SystemExit(f"the provider did not load: {PLUGIN.problem}")

from janus_processing import algorithm as algorithm_module  # noqa: E402
from janus_processing import catalog, compat, process, settings, styles  # noqa: E402

CELL, ORIGIN = 30.0, (200000.0, 7500000.0)
EPSG = 31983
BEFORE = dict(blue=400, green=600, red=500, nir=3200, swir1=1500, swir2=700)
AFTER = dict(blue=900, green=1200, red=1600, nir=2000, swir1=2900, swir2=2200)


# -- data -------------------------------------------------------------------------------------------------------------


def write(path, bands, names=None, kind=gdal.GDT_Float32, compress=True):
    bands = np.asarray(bands)
    bands = bands if bands.ndim == 3 else bands[None]
    path.parent.mkdir(parents=True, exist_ok=True)
    options = ["COMPRESS=DEFLATE", "TILED=YES"] if compress else []
    d = gdal.GetDriverByName("GTiff").Create(str(path), bands.shape[2], bands.shape[1], bands.shape[0], kind, options)
    d.SetGeoTransform((ORIGIN[0], CELL, 0, ORIGIN[1], 0, -CELL))
    crs = osr.SpatialReference()
    crs.ImportFromEPSG(EPSG)
    d.SetProjection(crs.ExportToWkt())
    for k, band in enumerate(bands):
        b = d.GetRasterBand(k + 1)
        b.WriteArray(band)
        if names:
            b.SetDescription(names[k])
    d = None
    return str(path)


def annual(folder, rows=32, cols=40, years=14, compress=True):
    """An index near 0.8 that drops at a year of its own in part of the pixels, and recovers."""
    rng = np.random.default_rng(1)
    year = rng.integers(3, years - 3, (rows, cols))
    hit = rng.random((rows, cols)) < 0.6
    for k in range(years):
        since = k - year
        v = 0.8 + rng.normal(0, 0.02, (rows, cols))
        v = np.where(hit & (since >= 0), np.minimum(0.8, 0.25 + 0.03 * since) + rng.normal(0, 0.02, (rows, cols)), v)
        write(folder / f"ndvi_{2000 + k}-07-01.tif", v.astype("f4"), compress=compress)
    return str(folder)


def seasonal(folder, rows=12, cols=12, dates=23 * 3):
    rng = np.random.default_rng(2)
    shift = np.linspace(0, 30, cols)[None, :] * np.ones((rows, 1))
    for k in range(dates):
        d = dt.date(2018, 1, 1) + dt.timedelta(16 * k)
        v = 0.45 + 0.25 * np.sin(2 * np.pi * (d.timetuple().tm_yday - 100 - shift) / 365) + rng.normal(0, 0.01, shift.shape)
        write(folder / f"evi_{d}.tif", v.astype("f4"))
    return str(folder)


def landsat(folder, size=16, dates=23 * 5):
    """Six bands and an Fmask (band 7) a date; the left half changes in 2017."""
    rng = np.random.default_rng(3)
    half = np.zeros((size, size), bool)
    half[:, : size // 2] = True
    for k in range(dates):
        d = dt.date(2014, 1, 1) + dt.timedelta(16 * k)
        season = np.sin(2 * np.pi * d.timetuple().tm_yday / 365)
        changed = half & (d >= dt.date(2017, 1, 1))
        bands = [np.where(changed, AFTER[n], BEFORE[n]) * (1 + 0.08 * season) + rng.normal(0, 25, (size, size))
                 for n in BEFORE]
        qa = np.where(rng.random((size, size)) < 0.15, 4, 0)
        write(folder / f"LC08_{d}.tif", np.array([*bands, qa]).round().astype("i2"), [*BEFORE, "Fmask"], gdal.GDT_Int16)
    return str(folder)


DATA = TEMP / "data"
_made = {}


def data(name):
    if name not in _made:
        make = {"annual": annual, "seasonal": seasonal, "landsat": landsat}[name]
        _made[name] = make(DATA / name)
    return _made[name]


def files(folder):
    return sorted(str(p) for p in Path(folder).glob("*.tif"))


def read(path):
    return gdal.Open(str(path)).ReadAsArray()


def direct(tool, series, out, **job):
    """`janus run` with no plugin: {output id: path}."""
    out.mkdir(parents=True, exist_ok=True)
    spec = {"tool": tool, "series": series, "output_dir": str(out / "maps"), **job}
    (out / "job.json").write_text(json.dumps(spec), encoding="utf-8")
    r = subprocess.run([JANUS, "run", str(out / "job.json"), "--threads", str(THREADS)], capture_output=True,
                       env=process.environment(), check=False, creationflags=process.NO_WINDOW)
    events = [json.loads(line) for line in r.stdout.decode("utf-8").splitlines() if line.startswith("{")]
    assert r.returncode == 0, events[-1:]
    return {e["id"]: e["path"] for e in events if e["event"] == "output"}


class Feedback(QgsProcessingFeedback):
    def __init__(self):
        super().__init__()
        self.said = []

    def pushInfo(self, text):
        self.said.append(text)

    def pushWarning(self, text):
        self.said.append("WARNING " + text)

    def reportError(self, text, fatalError=False):
        self.said.append("ERROR " + text)


class Case(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(dir=TEMP))

    def asked(self, *outputs):
        return {f"OUTPUT_{o.upper()}": str(self.dir / "results" / f"{o}.tif") for o in outputs}

    def run_tool(self, name, parameters, feedback=None):
        context = QgsProcessingContext()
        context.setProject(QgsProject.instance())
        return processing.run(f"janus:{name}", {"THREADS": THREADS, **parameters}, context=context,
                              feedback=feedback or Feedback())

    def same_as(self, got, theirs, outputs):
        for o in outputs:
            mine = read(got[f"OUTPUT_{o.upper()}"])
            self.assertTrue(np.array_equal(mine, read(theirs[o]), equal_nan=True), o)

    def raises(self, text, name, parameters):
        with self.assertRaises(QgsProcessingException) as caught:
            self.run_tool(name, parameters)
        self.assertIn(text, str(caught.exception))
        return str(caught.exception)


class TestProvider(Case):
    def algorithm(self, name):
        return QgsApplication.processingRegistry().createAlgorithmById(f"janus:{name}")

    def test_the_three_tools_in_their_groups(self):
        provider = QgsApplication.processingRegistry().providerById("janus")
        self.assertEqual(sorted(a.name() for a in provider.algorithms()), ["ccdc", "landtrendr", "phenology"])
        self.assertEqual(self.algorithm("landtrendr").group(), "Change detection")
        self.assertEqual(self.algorithm("ccdc").groupId(), "change_detection")
        self.assertEqual(self.algorithm("phenology").group(), "Temporal dynamics")
        self.assertIn("annual series", self.algorithm("landtrendr").shortHelpString())

    def test_the_form(self):
        alg = self.algorithm("landtrendr")
        by = {p.name(): p for p in alg.parameterDefinitions()}
        threads = by["THREADS"]
        cores = os.cpu_count()
        self.assertFalse(threads.flags() & compat.ADVANCED)
        self.assertEqual(threads.description(), f"CPU cores to use (this computer has {cores})")
        self.assertEqual(threads.defaultValue(), max(1, cores * 3 // 4))
        self.assertEqual((threads.minimum(), threads.maximum()), (1, cores))
        params = [t["id"] for t in alg.tool["params"]]
        advanced = [bool(by[i.upper()].flags() & compat.ADVANCED) for i in params]
        self.assertEqual(advanced, [False] * 4 + [True] * (len(params) - 4))
        self.assertIn("loss", by["EVENT_TYPE"].options())
        outputs = [p for p in alg.parameterDefinitions() if p.name().startswith("OUTPUT_")]
        self.assertEqual([p.createByDefault() for p in outputs], [True] * 3 + [False] * (len(outputs) - 3))
        other = self.algorithm("ccdc")    # (its parameters die with it)
        ccdc = {p.name() for p in other.parameterDefinitions()}
        self.assertTrue({"ROLE_BLUE", "ROLE_THERMAL", "QA_BAND"} <= ccdc)
        self.assertFalse({"BAND", "EXPRESSION"} & ccdc)

    def test_a_tool_it_cannot_make_a_form_for_does_not_take_the_others(self):
        provider = PLUGIN.provider
        kept = provider.catalogue
        odd = json.loads(json.dumps(kept))
        odd["tools"][[t["id"] for t in odd["tools"]].index("ccdc")]["params"].append(
            {"id": "x", "label": "X", "type": "nonesuch", "default": 1, "help": ""})
        provider.catalogue = odd
        try:
            with mock.patch.object(provider, "_warn") as warned:
                provider.refreshAlgorithms()
            self.assertEqual(sorted(a.name() for a in provider.algorithms()), ["landtrendr", "phenology"])
            self.assertIn("ccdc", warned.call_args[0][0])
        finally:
            provider.catalogue = kept
            provider.refreshAlgorithms()


class TestRuns(Case):
    def test_landtrendr_by_folder_as_janus_alone(self):
        series = data("annual")
        theirs = direct("landtrendr", series, self.dir / "direct")
        feedback = Feedback()
        got = self.run_tool("landtrendr", {"SERIES_FOLDER": series, **self.asked("yod", "magnitude", "dsnr")}, feedback)
        self.same_as(got, theirs, ["yod", "magnitude", "dsnr"])
        self.assertIn(f"Janus uses up to {THREADS} of {os.cpu_count()} CPU cores.", feedback.said)
        self.assertEqual(sorted(p.name for p in (self.dir / "results").iterdir()), ["dsnr.tif", "magnitude.tif", "yod.tif"])

    def test_ccdc_by_folder_as_janus_alone(self):
        series = data("landsat")
        theirs = direct("ccdc", series, self.dir / "direct")
        got = self.run_tool("ccdc", {"SERIES_FOLDER": series, **self.asked("n_breaks", "last_break")})
        self.same_as(got, theirs, ["n_breaks", "last_break"])
        self.assertGreater(np.nanmax(read(got["OUTPUT_N_BREAKS"])), 0)
        # the quality band told, with its codes
        theirs = direct("ccdc", {"paths": [series], "qa_band": 7, "qa_rule": "fmask"}, self.dir / "told")
        got = self.run_tool("ccdc", {"SERIES_FOLDER": series, "QA_BAND": 7, "QA_RULE": "fmask", "ROLE_NIR": 4,
                                     "OUTPUT_N_BREAKS": str(self.dir / "told.tif")})
        self.same_as(got, theirs, ["n_breaks"])

    def test_phenology_by_folder_as_janus_alone(self):
        series = data("seasonal")
        theirs = direct("phenology", series, self.dir / "direct", params={"curve": "beck"})
        got = self.run_tool("phenology", {"SERIES_FOLDER": series, "CURVE": "beck", **self.asked("sos", "pos")})
        self.same_as(got, theirs, ["sos", "pos"])

    def test_layers_of_the_project_and_files(self):
        series = data("annual")
        theirs = direct("landtrendr", series, self.dir / "direct")
        layers = [QgsRasterLayer(f, f"layer {k}") for k, f in enumerate(files(series))]
        QgsProject.instance().addMapLayers(layers)
        self.addCleanup(QgsProject.instance().removeAllMapLayers)
        # by id, backwards: the dates are the files'
        got = self.run_tool("landtrendr", {"SERIES": [v.id() for v in layers[::-1]], **self.asked("yod")})
        self.same_as(got, theirs, ["yod"])
        # layer objects and files together
        mixed = layers[:5] + files(series)[5:]
        got = self.run_tool("landtrendr", {"SERIES": mixed, "OUTPUT_MAGNITUDE": str(self.dir / "m.tif")})
        self.same_as(got, theirs, ["magnitude"])
        # a file only is not loaded as a layer
        with mock.patch("qgis.core.QgsProcessingUtils.mapLayerFromString") as loads:
            got = self.run_tool("landtrendr", {"SERIES": files(series), "OUTPUT_YOD": str(self.dir / "y.tif")})
        loads.assert_not_called()
        self.same_as(got, theirs, ["yod"])

    def test_a_layer_of_one_band_per_date(self):
        folder = Path(data("annual"))
        stack = np.array([read(f) for f in files(folder)])
        path = write(self.dir / "stack.tif", stack, [f"{2000 + k}-07-01" for k in range(len(stack))])
        theirs = direct("landtrendr", path, self.dir / "direct")
        layer = QgsRasterLayer(path, "the stack")
        QgsProject.instance().addMapLayer(layer)
        self.addCleanup(QgsProject.instance().removeAllMapLayers)
        got = self.run_tool("landtrendr", {"SERIES": ["the stack"], **self.asked("yod")})
        self.same_as(got, theirs, ["yod"])

    def test_an_extent_in_another_crs(self):
        series = data("annual")
        here = QgsCoordinateReferenceSystem(f"EPSG:{EPSG}")
        there = QgsCoordinateReferenceSystem("EPSG:4326")
        box = QgsRectangle(ORIGIN[0] + 5 * CELL, ORIGIN[1] - 20 * CELL, ORIGIN[0] + 25 * CELL, ORIGIN[1] - 4 * CELL)
        over = QgsCoordinateTransform(here, there, QgsProject.instance()).transformBoundingBox(box)
        text = f"{over.xMinimum()},{over.xMaximum()},{over.yMinimum()},{over.yMaximum()} [EPSG:4326]"
        got = self.run_tool("landtrendr", {"SERIES_FOLDER": series, "EXTENT": text, **self.asked("yod")})
        ds = gdal.Open(got["OUTPUT_YOD"])
        x0, y0 = ds.GetGeoTransform()[0], ds.GetGeoTransform()[3]
        # (the box of the box: a pixel or so wider than the one asked)
        self.assertTrue(box.xMinimum() - 3 * CELL <= x0 <= box.xMinimum() + CELL, x0)
        self.assertTrue(box.yMaximum() - CELL <= y0 <= box.yMaximum() + 3 * CELL, y0)
        self.assertTrue(18 <= ds.RasterXSize <= 24 and 14 <= ds.RasterYSize <= 20, (ds.RasterXSize, ds.RasterYSize))

    def test_an_index_of_several_bands_with_a_quality_band(self):
        series = data("landsat")
        yearly = self.dir / "yearly"
        for k, f in enumerate(f for f in files(series) if "-07-" in f):
            ds = gdal.Open(f)
            write(yearly / f"LC08_{2014 + k}-07-01.tif", ds.ReadAsArray(), [*BEFORE, "Fmask"], gdal.GDT_Int16)
        years = len(files(yearly))
        self.assertGreaterEqual(years, 5)
        options = {"series": {"paths": [str(yearly)], "expression": "NDVI", "qa_band": 7},
                   "params": {"min_observations_needed": 3}}
        theirs = direct("landtrendr", options.pop("series"), self.dir / "direct", **options)
        got = self.run_tool("landtrendr", {"SERIES_FOLDER": str(yearly), "EXPRESSION": "NDVI", "QA_BAND": 7,
                                           "MIN_OBSERVATIONS_NEEDED": 3, **self.asked("yod", "magnitude")})
        self.same_as(got, theirs, ["yod", "magnitude"])

    def test_an_existing_destination_is_replaced(self):
        series = data("annual")
        dest = self.dir / "there.tif"
        write(dest, np.zeros((2, 2)))
        stale = Path(f"{dest}.aux.xml")
        stale.write_text("<PAMDataset/>", encoding="utf-8")
        self.run_tool("landtrendr", {"SERIES_FOLDER": series, "OUTPUT_YOD": str(dest)})
        self.assertEqual(gdal.Open(str(dest)).RasterXSize, 40)
        self.assertFalse(stale.exists())
        self.assertEqual([p.name for p in self.dir.glob("*.janus-part")], [])

    def test_errors_are_clean(self):
        series = data("annual")
        said = self.raises("annual", "landtrendr", {"SERIES_FOLDER": data("seasonal"), **self.asked("yod")})
        self.assertNotIn("Traceback", said)
        self.assertNotIn("{", said)
        self.raises("neither was given", "landtrendr", self.asked("yod"))
        self.raises("not both", "landtrendr", {"SERIES_FOLDER": series, "SERIES": files(series), **self.asked("yod")})
        self.raises("at least one output", "landtrendr", {"SERIES_FOLDER": series})
        self.raises("no such folder", "landtrendr", {"SERIES_FOLDER": str(self.dir / "nope"), **self.asked("yod")})
        self.raises("GeoTIFF", "landtrendr", {"SERIES_FOLDER": series, "OUTPUT_YOD": str(self.dir / "x.img")})
        web = QgsRasterLayer("type=xyz&url=http://127.0.0.1:9/{z}/{x}/{y}.png", "tiles", "wms")
        QgsProject.instance().addMapLayer(web)
        self.addCleanup(QgsProject.instance().removeAllMapLayers)
        self.raises("not a raster file", "landtrendr", {"SERIES": [web.id()], **self.asked("yod")})
        self.assertFalse((self.dir / "results").exists())

    def test_more_cores_than_there_are(self):
        series = data("annual")
        feedback = Feedback()
        with mock.patch.object(settings, "cores", return_value=THREADS):
            self.run_tool("landtrendr", {"SERIES_FOLDER": series, "THREADS": 999, **self.asked("yod")}, feedback)
        self.assertTrue(any("999 CPU cores" in s for s in feedback.said), feedback.said)
        self.assertIn(f"Janus uses up to {THREADS} of {os.cpu_count()} CPU cores.", feedback.said)

    def test_in_a_background_task(self):
        """As the toolbox's window runs it: prepared in the main thread, computed in another."""
        series = data("annual")
        layers = [QgsRasterLayer(f, Path(f).stem) for f in files(series)]
        QgsProject.instance().addMapLayers(layers)
        self.addCleanup(QgsProject.instance().removeAllMapLayers)
        context = QgsProcessingContext()
        context.setProject(QgsProject.instance())
        feedback, done = Feedback(), []
        alg = QgsApplication.processingRegistry().createAlgorithmById("janus:landtrendr")
        dest = str(self.dir / "task.tif")
        # as the window gives them: the empty box of the folder is NULL, the others None
        parameters = {"SERIES": [v.id() for v in layers], "SERIES_FOLDER": NULL, "QA_BAND": None, "EXTENT": None,
                      "THREADS": THREADS, "OUTPUT_YOD": dest}
        self.assertEqual(alg.checkParameterValues(parameters, context), (True, ""))
        none = alg.checkParameterValues(parameters | {"SERIES": None}, context)
        self.assertIn("neither was given", none[1])
        task = QgsProcessingAlgRunnerTask(alg, parameters, context, feedback)
        task.executed.connect(lambda ok, results: done.append((ok, results)))
        QgsApplication.taskManager().addTask(task)
        until = time.monotonic() + 60
        while not done and time.monotonic() < until:
            APP.processEvents()
            time.sleep(0.02)
        self.assertEqual(done, [(True, {"OUTPUT_YOD": dest})], feedback.said)
        theirs = direct("landtrendr", series, self.dir / "direct")
        self.assertTrue(np.array_equal(read(dest), read(theirs["yod"]), equal_nan=True))

    def test_a_model(self):
        series = data("annual")
        model = QgsProcessingModelAlgorithm("lt model", "test")
        model.addModelParameter(QgsProcessingParameterMultipleLayers("series", "Series", compat.RASTER),
                                QgsProcessingModelParameter("series"))
        child = QgsProcessingModelChildAlgorithm("janus:landtrendr")
        child.setChildId("lt")
        child.addParameterSources("SERIES", [QgsProcessingModelChildParameterSource.fromModelParameter("series")])
        child.addParameterSources("THREADS", [QgsProcessingModelChildParameterSource.fromStaticValue(THREADS)])
        out = QgsProcessingModelOutput("yod")
        out.setChildOutputName("OUTPUT_YOD")
        child.setModelOutputs({"yod": out})
        model.addChildAlgorithm(child)
        model.updateDestinationParameters()
        dest = str(self.dir / "model.tif")
        key = [p.name() for p in model.destinationParameterDefinitions()][0]
        context = QgsProcessingContext()
        context.setProject(QgsProject.instance())
        processing.run(model, {"series": files(series), key: dest}, context=context, feedback=Feedback())
        theirs = direct("landtrendr", series, self.dir / "direct")
        self.assertTrue(np.array_equal(read(dest), read(theirs["yod"]), equal_nan=True))


class TestStyle(Case):
    def load(self, parameters):
        project = QgsProject.instance()
        project.clear()
        self.addCleanup(project.clear)
        processing.runAndLoadResults("janus:landtrendr", {"THREADS": THREADS, **parameters}, feedback=Feedback())
        return project

    def test_the_layers_named_grouped_and_coloured(self):
        series = data("annual")
        project = self.load({"SERIES_FOLDER": series, "OUTPUT_YOD": "TEMPORARY_OUTPUT",
                             "OUTPUT_MAGNITUDE": "TEMPORARY_OUTPUT"})
        group = project.layerTreeRoot().findGroup("LandTrendr: annual")
        self.assertIsNotNone(group, [c.name() for c in project.layerTreeRoot().children()])
        layers = [n.layer() for n in group.findLayers()]
        self.assertEqual([v.name() for v in layers], ["Year of detection", "Magnitude"])
        year = layers[0]
        r = year.renderer()
        self.assertEqual(r.type(), "singlebandpseudocolor")
        values = read(year.source())
        low, high = np.nanpercentile(values, (2, 98))
        self.assertAlmostEqual(r.classificationMin(), low)
        self.assertAlmostEqual(r.classificationMax(), high if high > low else low + 1)
        items = r.shader().rasterShaderFunction().colorRampItemList()
        colormaps = PLUGIN.provider.catalogue["colormaps"]
        tool = next(t for t in PLUGIN.provider.catalogue["tools"] if t["id"] == "landtrendr")
        named = {o["name"]: o.get("colormap") or "Viridis" for o in tool["outputs"]}
        for layer in layers:
            items = layer.renderer().shader().rasterShaderFunction().colorRampItemList()
            entry = colormaps[named[layer.name()]]
            self.assertEqual([i.color.name() for i in items], entry["colours"], layer.name())
        self.assertTrue(year.dataProvider().sourceHasNoDataValue(1))
        # a second run of the same series has its own group
        processing.runAndLoadResults("janus:landtrendr", {"THREADS": THREADS, "SERIES_FOLDER": series,
                                                          "OUTPUT_YOD": "TEMPORARY_OUTPUT"}, feedback=Feedback())
        self.assertIsNotNone(project.layerTreeRoot().findGroup("LandTrendr: annual (2)"))

    def test_the_colours_by_the_colormaps_kind(self):
        colormaps = PLUGIN.provider.catalogue["colormaps"]
        self.assertEqual([colormaps[n]["kind"] for n in ("Viridis", "Spectral", "RomaO", "Okabe-Ito", "Strata")],
                         ["sequential", "diverging", "cyclic", "qualitative", "classes"])
        self.assertEqual(styles.palette(colormaps, "no such map"), colormaps["Viridis"])
        # a diverging map's scale is centred at 0, another's is not
        path = str(self.dir / "v.tif")
        write(self.dir / "v.tif", np.linspace(-1, 3, 100, dtype="float32").reshape(10, 10))
        low, high = styles.limits(path, colormaps["RdYlGn"]["kind"])
        self.assertEqual(low, -high)
        low, high = styles.limits(path, colormaps["Viridis"]["kind"])
        self.assertNotEqual(low, -high)
        # classes: each its colour, again past them; more classes than colours take another, as in Janus
        layer = QgsRasterLayer(path, "v")
        for name, count, taken in (("Strata", 5, "Strata"), ("Okabe-Ito", 8, "Okabe-Ito"), ("Okabe-Ito", 9, "Paired"),
                                   ("Paired", 13, "Tab20"), ("Paired", 21, "Glasbey 32"), ("Paired", 40, "Glasbey 32")):
            names = [str(k) for k in range(count)]
            entry = styles.palette(colormaps, name, names)
            self.assertEqual(entry, colormaps[taken], (name, count))
            r = styles.renderer(layer, entry, None, names)
            colours = colormaps[taken]["colours"]
            self.assertEqual([c.color.name() for c in r.classes()], [colours[k % len(colours)] for k in range(count)])

    def test_a_file_of_the_users_keeps_its_name(self):
        project = self.load({"SERIES_FOLDER": data("annual"), "OUTPUT_YOD": str(self.dir / "my_map.tif")})
        self.assertEqual([v.name() for v in project.mapLayers().values()], ["my_map"])
        self.assertEqual(next(iter(project.mapLayers().values())).renderer().type(), "singlebandpseudocolor")

    def test_a_style_chosen_by_the_user_is_kept(self):
        layer = QgsRasterLayer(files(data("annual"))[0], "x")
        qml = str(self.dir / "grey.qml")
        layer.saveNamedStyle(qml)
        RenderingStyles.styles["janus:landtrendr"] = {"OUTPUT_YOD": qml}
        self.addCleanup(RenderingStyles.styles.pop, "janus:landtrendr")
        project = self.load({"SERIES_FOLDER": data("annual"), "OUTPUT_YOD": "TEMPORARY_OUTPUT",
                             "OUTPUT_MAGNITUDE": "TEMPORARY_OUTPUT"})
        by = {v.name(): v.renderer().type() for v in project.mapLayers().values()}
        self.assertEqual(by, {"Year of detection": "singlebandgray", "Magnitude": "singlebandpseudocolor"})


class TestCancel(Case):
    def test_cancel_stops_janus_and_leaves_nothing(self):
        series = annual(self.dir / "big", 1400, 1400, 20, compress=False)
        feedback = Feedback()
        at = {}

        def cancel(_value):
            if "cancel" not in at:
                at["cancel"] = time.monotonic()
                feedback.cancel()

        feedback.progressChanged.connect(cancel)
        started, made = [], process.subprocess.Popen

        def popen(*args, **kwargs):
            started.append(made(*args, **kwargs))
            return started[-1]

        dest = self.dir / "results" / "yod.tif"
        temporary = Path(QgsProcessingUtils.tempFolder())
        before = set(temporary.glob("janus_*"))
        with mock.patch.object(process.subprocess, "Popen", popen):
            self.run_tool("landtrendr", {"SERIES_FOLDER": series, "OUTPUT_YOD": str(dest)}, feedback)
        self.assertIn("cancel", at, "no progress came")
        self.assertLess(time.monotonic() - at["cancel"], 2.0)
        self.assertEqual(len(started), 1)
        self.assertIsNotNone(started[0].poll())
        self.assertNotEqual(started[0].returncode, 0)
        self.assertFalse(dest.exists())
        self.assertEqual([p for p in self.dir.glob("results/*")], [])
        self.assertEqual(set(temporary.glob("janus_*")) - before, set())


class TestSettings(Case):
    def tearDown(self):
        plugin.store_threads(0)

    def default(self):
        alg = QgsApplication.processingRegistry().createAlgorithmById("janus:phenology")
        return alg.parameterDefinition("THREADS").defaultValue()

    def test_three_quarters_unless_chosen(self):
        cores = os.cpu_count()
        self.assertEqual(self.default(), max(1, cores * 3 // 4))
        plugin.store_threads(2)
        self.assertEqual((self.default(), settings.stored()), (2, 2))
        self.assertEqual(settings.ProcessingConfig.getSetting(settings.THREADS), 2)
        # a profile copied from a computer with more cores
        settings.ProcessingConfig.settings[settings.THREADS].value = str(cores + 40)
        self.assertEqual(self.default(), cores)
        plugin.store_threads(0)
        self.assertEqual(self.default(), max(1, cores * 3 // 4))

    def test_the_options_window_checks_the_number(self):
        setting = settings.ProcessingConfig.settings[settings.THREADS]
        for wrong in (-1, "x", os.cpu_count() + 1):
            with self.assertRaises(ValueError):
                setting.setValue(wrong)
        setting.setValue(0)

    def test_the_window_of_settings(self):
        dialog = plugin.SettingsDialog()
        self.assertEqual(dialog.spin.value(), max(1, os.cpu_count() * 3 // 4))
        self.assertEqual((dialog.spin.minimum(), dialog.spin.maximum()), (1, os.cpu_count()))
        self.assertEqual(dialog.threads_to_store(), 0)    # recommended is kept as automatic
        dialog.spin.setValue(2)
        self.assertEqual(dialog.threads_to_store(), 2)
        PLUGIN.apply(dialog)
        self.assertEqual(self.default(), 2)
        dialog = plugin.SettingsDialog()
        self.assertEqual((dialog.spin.value(), dialog.threads_to_store()), (2, 2))
        dialog.use.click()
        self.assertEqual(dialog.threads_to_store(), 0)
        self.assertIn(Path(JANUS).name, dialog.detected.text())


class TestProcess(Case):
    def test_the_environment_has_nothing_of_qgis(self):
        given = {"GDAL_DATA": "x", "PROJ_LIB": "x", "PROJ_DATA": "x", "PYTHONHOME": "x", "QT_PLUGIN_PATH": "x",
                 "PATH": os.pathsep.join([r"C:\Program Files\QGIS 3\bin", r"C:\OSGeo4W\bin", r"C:\Windows"])}
        with mock.patch.dict(os.environ, given):
            env = process.environment()
        self.assertFalse({"GDAL_DATA", "PROJ_LIB", "PROJ_DATA", "PYTHONHOME", "QT_PLUGIN_PATH"} & set(env))
        if sys.platform == "win32":
            self.assertEqual(env["PATH"], r"C:\Windows")

    def test_the_catalogue_is_kept(self):
        cache = self.dir / "catalog.json"
        first = catalog.load(JANUS, cache)
        self.assertIn("landtrendr", [t["id"] for t in first["tools"]])
        with mock.patch.object(catalog, "_ask", side_effect=AssertionError("Janus was started")):
            self.assertEqual(catalog.load(JANUS, cache), first)
        old = {**first, "colormaps": {"Viridis": ["#440154", "#fde725"]}}
        for broken in ("{", json.dumps({"key": catalog._key(JANUS), "catalogue": {"protocol": 1}}),
                       json.dumps({"key": catalog._key(JANUS), "catalogue": old})):
            cache.write_text(broken, encoding="utf-8")
            self.assertEqual(catalog.load(JANUS, cache)["tools"], first["tools"])

    def test_an_old_janus_is_not_asked_for_its_tools(self):
        for said, why in (({"--version": "Janus 1.30.0 (GDAL 3.11.5)"}, "too old"),
                          ({"--version": "something else"}, "not Janus"),
                          ({"--version": "Janus 1.37.0 (GDAL 3.11.5)", "--help": "Usage: jn mcp"}, "update Janus")):
            asked = []

            def ask(program, args, timeout, said=said):
                asked.append(args[0])
                return said[args[0]]

            with mock.patch.object(catalog, "_ask", ask), self.assertRaises(catalog.JanusError) as caught:
                catalog.load(JANUS, self.dir / "c.json")
            self.assertIn(why, str(caught.exception))
            self.assertNotIn("tools", asked)

    def test_another_protocol_is_refused(self):
        said = {"--version": "Janus 2.0.0 (GDAL 4)", "--help": "jn tools [--json]",
                "tools": json.dumps({"protocol": 2, "tools": []})}
        with mock.patch.object(catalog, "_ask", lambda p, a, t: said[a[0]]):
            with self.assertRaises(catalog.JanusError) as caught:
                catalog.load(JANUS, self.dir / "c.json")
        self.assertIn("protocol 2", str(caught.exception))


class TestLocate(Case):
    def program(self, *parts):
        path = self.dir.joinpath(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
        return path

    def test_the_order_and_the_tools(self):
        chosen, told = self.program("a", "janus.exe"), self.program("b", "janus.exe")
        with mock.patch.dict(os.environ, {"JANUS_EXE": str(told)}):
            os.environ.pop("JANUS_QGIS_TOOLS")
            self.assertEqual(locate.find(str(chosen)).program, chosen)
            self.assertEqual(locate.find(str(self.dir / "no.exe")).program, told)
            self.assertIsNone(locate.find(str(chosen)).tools)
            self.program("a", "qgis", locate.PACKAGE, "__init__.py")
            self.assertEqual(locate.find(str(chosen)).tools, chosen.resolve().parent / "qgis")

    def test_jn_on_the_path(self):
        program = "janus.exe" if sys.platform == "win32" else "janus"
        janus = self.program("app", program)
        jn = self.program("app", "bin", "jn.com" if sys.platform == "win32" else "jn")
        os.chmod(jn, 0o755)
        with mock.patch.dict(os.environ, {"PATH": str(jn.parent), "JANUS_EXE": "", "LOCALAPPDATA": str(self.dir),
                                          "ProgramFiles": str(self.dir)}):
            self.assertEqual(locate.find().program, janus.resolve())

    def test_no_janus(self):
        with mock.patch.object(locate, "_places", return_value=[]), mock.patch.object(locate, "_on_path",
                                                                                      return_value=None):
            with mock.patch.dict(os.environ, {"JANUS_EXE": ""}):
                self.assertIsNone(locate.find())


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0], *sys.argv[1:]], verbosity=2)
