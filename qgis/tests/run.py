# SPDX-License-Identifier: GPL-3.0-or-later
"""The QGIS plugin tested in a QGIS without a window, with a Janus of this computer (JANUS_EXE, else target/release).

    python-qgis-ltr.bat qgis\\tests\\run.py                      (all)
    python-qgis-ltr.bat qgis\\tests\\run.py TestRuns TestStyle   (some classes: to run the suite in parts at a time)

The settings and the profile are made in a temporary folder: nothing of the user's QGIS is read or written. Every run of
Janus is held to JANUS_TEST_THREADS cores (2). The classes are independent: run in parts, side by side, within the
cores the machine may give (at most 3 parts at a time of 2 cores each). JANUS_TEST_LIMIT ends a run that hangs after so
many seconds, with where it was.
"""

import atexit
import datetime as dt
import faulthandler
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
# a suite that hangs says where and ends, after so many seconds
if os.environ.get("JANUS_TEST_LIMIT"):
    faulthandler.dump_traceback_later(int(os.environ["JANUS_TEST_LIMIT"]), exit=True)
THREADS = int(os.environ.get("JANUS_TEST_THREADS", "2"))
JANUS = os.environ["JANUS_EXE"]

from qgis.PyQt.QtCore import QCoreApplication, QSettings  # noqa: E402

# a script's QgsSettings are the registry's unless told otherwise: ini files of the temporary folder
QSettings.setDefaultFormat(QSettings.Format.IniFormat)
QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(TEMP / "settings"))
QCoreApplication.setOrganizationName("JanusTest")
QCoreApplication.setApplicationName("JanusTest")

import numpy as np  # noqa: E402
from osgeo import gdal, ogr, osr  # noqa: E402
from qgis.core import (  # noqa: E402
    NULL,
    Qgis,
    QgsApplication,
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsFeature,
    QgsGeometry,
    QgsPointXY,
    QgsProcessingAlgRunnerTask,
    QgsProcessingContext,
    QgsProcessingException,
    QgsProcessingFeatureSourceDefinition,
    QgsNumericFormatContext,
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
    QgsVectorLayer,
)

APP = QgsApplication([], False)
APP.initQgis()
sys.path.append(os.path.join(QgsApplication.pkgDataPath(), "python", "plugins"))
assert str(TEMP) in QgsSettings().fileName().replace("/", os.sep), f"settings not isolated: {QgsSettings().fileName()}"

import processing  # noqa: E402
from processing.core.Processing import Processing  # noqa: E402

Processing.initialize()

import janus_qgis  # noqa: E402
from janus_qgis import locate, plugin  # noqa: E402

gdal.UseExceptions()
PLUGIN = janus_qgis.classFactory(None)
PLUGIN.initProcessing()
if PLUGIN.provider is None:
    raise SystemExit(f"the provider did not load: {PLUGIN.problem}")

from janus_processing import algorithm as algorithm_module  # noqa: E402
from janus_processing import catalog, compat, open_in, process, settings, styles, texts  # noqa: E402

CELL, ORIGIN = 30.0, (200000.0, 7500000.0)
EPSG = 31983
BEFORE = dict(blue=400, green=600, red=500, nir=3200, swir1=1500, swir2=700)
AFTER = dict(blue=900, green=1200, red=1600, nir=2000, swir1=2900, swir2=2200)


# -- data -------------------------------------------------------------------------------------------------------------


def write(path, bands, names=None, kind=gdal.GDT_Float32, compress=True, nm=None):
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
        if nm:
            b.SetMetadataItem("wavelength", str(nm[k]))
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


def multiband(folder, size=16, dates=12):
    """Six bands and an Fmask a date (16 days apart), with a texture; the left half changes in the middle."""
    rng = np.random.default_rng(4)
    texture = rng.normal(0, 1, (size, size))
    half = np.zeros((size, size), bool)
    half[:, : size // 2] = True
    for k in range(dates):
        d = dt.date(2016, 1, 1) + dt.timedelta(16 * k)
        season = np.sin(2 * np.pi * d.timetuple().tm_yday / 365)
        bands = [np.where(half & (k >= dates // 2), AFTER[n], BEFORE[n]) * (1 + 0.08 * season) + 300 * texture
                 + rng.normal(0, 25, (size, size)) for n in BEFORE]
        qa = np.where(rng.random((size, size)) < 0.05, 4, 0)
        write(folder / f"LC08_{d}.tif", np.array([*bands, qa]).round().astype("i2"), [*BEFORE, "Fmask"], gdal.GDT_Int16)
    return str(folder)


def shifted(folder, size=128, dates=9):
    """Patches of a few pixels, each date moved a pixel or two to the right: what co-registration finds."""
    rng = np.random.default_rng(4)
    texture = np.repeat(np.repeat(rng.normal(0, 1, (size // 4, size // 4)), 4, 0), 4, 1)
    for k in range(dates):
        d = dt.date(2016, 1, 1) + dt.timedelta(16 * k)
        bands = [np.roll(v + 300 * texture + rng.normal(0, 25, (size, size)), k % 3, axis=1) for v in BEFORE.values()]
        write(folder / f"LC08_{d}.tif", np.array([*bands, np.zeros((size, size))]).round().astype("i2"),
              [*BEFORE, "Fmask"], gdal.GDT_Int16)
    return str(folder)


def radar(folder, size=12, dates=20):
    rng = np.random.default_rng(5)
    for k in range(dates):
        d = dt.date(2020, 1, 1) + dt.timedelta(12 * k)
        step = 1.0 if k < dates // 2 else 4.0
        vv, vh = (rng.gamma(4.4, level / 4.4, (size, size)) * step for level in (0.1, 0.02))
        write(folder / f"S1_{d}.tif", np.array([vv, vh]).astype("f4"), ["VV", "VH"])
    return str(folder)


def spectrum(folder, size=12):
    """One scene of a band a wavelength (nm), a mixture of two spectra."""
    rng = np.random.default_rng(6)
    nm = list(range(450, 2450, 100))
    a, b = np.linspace(0.02, 0.3, len(nm)), np.linspace(0.4, 0.1, len(nm))
    share = np.linspace(0, 1, size)[None, :] * np.ones((size, 1))
    cube = np.array([share * x + (1 - share) * y + rng.normal(0, 0.003, (size, size)) for x, y in zip(a, b)])
    return write(folder / "scene_2020-07-01.tif", cube.astype("f4"), [f"b{n}" for n in nm], nm=nm)


def classes(folder, size=16, dates=6):
    rng = np.random.default_rng(7)
    for k in range(dates):
        v = np.ones((size, size), "i2")
        v[:, size // 2:] = 2
        v[rng.random((size, size)) < 0.05] = 3
        write(folder / f"class_{2000 + k}-07-01.tif", v, ["class"], gdal.GDT_Int16)
    return str(folder)


ANGLES = [*BEFORE, "sza", "saa", "vza", "vaa"]


def angles(folder, size=8, dates=6):
    rng = np.random.default_rng(8)
    for k in range(dates):
        d = dt.date(2020, 1, 1) + dt.timedelta(16 * k)
        values = (*BEFORE.values(), 30, 135, 5, 100)
        bands = [np.full((size, size), v) + rng.normal(0, 3, (size, size)) for v in values]
        write(folder / f"LC08_{d}.tif", np.array(bands).round().astype("i2"), ANGLES, gdal.GDT_Int16)
    return str(folder)


def gains(folder, size=48, dates=3):
    """One scene under another gain and offset at each date."""
    rng = np.random.default_rng(9)
    base = [rng.uniform(v * 0.5, v * 1.5, (size, size)) for v in BEFORE.values()]
    for k in range(dates):
        d = dt.date(2020, 1, 1) + dt.timedelta(32 * k)
        bands = [b * (1 + 0.1 * k) + 50 * k + rng.normal(0, 3, (size, size)) for b in base]
        write(folder / f"LC08_{d}.tif", np.array(bands).round().astype("i2"), [*BEFORE], gdal.GDT_Int16)
    return str(folder)


def driver(folder):
    """A monthly driver of another grid, at the dates of the seasonal series."""
    rng = np.random.default_rng(10)
    for k in range(23 * 3):
        d = dt.date(2018, 1, 1) + dt.timedelta(16 * k)
        v = np.sin(2 * np.pi * d.timetuple().tm_yday / 365) + rng.normal(0, 0.1, (4, 4))
        write(folder / f"d_{d}.tif", v.astype("f4"))
    return str(folder)


def dem(folder):
    ramp = np.add.outer(np.arange(40), np.arange(40)) * 3.0 + 500
    return write(folder / "dem.tif", ramp.astype("f4"))


PLACES = [(2, 2, "water"), (3, 2, "water"), (9, 9, "soil"), (2, 9, "forest"), (8, 3, None)]


def places(provider_uri="Point", name="places"):
    """A memory layer of points at pixels' centres of the grid of `write`, each with its class (one without)."""
    layer = QgsVectorLayer(f"{provider_uri}?crs=EPSG:{EPSG}&field=kind:string&field=id:integer", name, "memory")
    features = []
    for k, (col, row, kind) in enumerate(PLACES):
        f = QgsFeature(layer.fields())
        f.setAttributes([kind, k])
        at = QgsPointXY(ORIGIN[0] + CELL * (col + 0.5), ORIGIN[1] - CELL * (row + 0.5))
        f.setGeometry(QgsGeometry.fromPointXY(at))
        features.append(f)
    layer.dataProvider().addFeatures(features)
    return layer


DATA = TEMP / "data"
_made = {}


def data(name):
    if name not in _made:
        make = {f.__name__: f for f in (annual, seasonal, landsat, multiband, shifted, radar, spectrum, classes,
                                        angles, gains, driver, dem)}[name]
        _made[name] = make(DATA / name)
    return _made[name]


def files(folder):
    return sorted(str(p) for p in Path(folder).glob("*.tif"))


def read(path):
    return gdal.Open(str(path)).ReadAsArray()


def direct(tool, series, out, **job):
    """`janus run` with no plugin: {output id: path}; `series` None for a tool that takes none."""
    out.mkdir(parents=True, exist_ok=True)
    spec = {"tool": tool, "output_dir": str(out / "maps"), **job}
    if series is not None:
        spec["series"] = series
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

    @property
    def warnings(self):
        return [t for t in self.said if t.startswith("WARNING ")]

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

    def clear(self):
        """A project with nothing in it, emptied again after the test."""
        project = QgsProject.instance()
        project.clear()
        self.addCleanup(project.clear)
        return project

    def load_results(self, name, parameters, feedback=None):
        """As the toolbox's window does: the maps loaded into a project of its own."""
        project = self.clear()
        got = processing.runAndLoadResults(f"janus:{name}", {"THREADS": THREADS, **parameters},
                                           feedback=feedback or Feedback())
        return project, got

    def opens(self, path):
        if str(path).endswith(".gpkg"):
            self.assertTrue(QgsVectorLayer(str(path), "v", "ogr").isValid(), path)
        else:
            self.assertIsNotNone(gdal.Open(str(path)), path)

    def raises(self, text, name, parameters):
        with self.assertRaises(QgsProcessingException) as caught:
            self.run_tool(name, parameters)
        self.assertIn(text, str(caught.exception))
        return str(caught.exception)


class TestProvider(Case):
    def algorithm(self, name):
        return QgsApplication.processingRegistry().createAlgorithmById(f"janus:{name}")

    def test_every_tool_but_the_pixel_ones_in_its_group(self):
        provider = QgsApplication.processingRegistry().providerById("janus")
        tools = PLUGIN.provider.catalogue["tools"]
        self.assertEqual(len(tools), 49)
        wanted = sorted(t["id"] for t in tools if "raster" in t["modes"])
        operations = {o["id"]: o for o in PLUGIN.provider.catalogue["operations"]}
        self.assertEqual(sorted(a.name() for a in provider.algorithms()), sorted([*wanted, *operations]))
        for name, op in operations.items():
            alg = self.algorithm(name)
            self.assertEqual(alg.group(), op["category"], name)
            names = [p.name() for p in alg.parameterDefinitions()]
            self.assertEqual(len(names), len(set(names)), name)
            self.assertIn("THREADS", names, name)
            self.assertTrue(any(p.isDestination() for p in alg.parameterDefinitions()), name)
            for part in ("<h3>Parameters</h3>", "<h3>Outputs</h3>"):
                self.assertIn(part, alg.shortHelpString(), name)
        self.assertNotIn("smooth", wanted)
        self.assertEqual(len(wanted), 48)
        for t in tools:
            if t["id"] != "smooth":
                alg = self.algorithm(t["id"])
                self.assertEqual(alg.group(), t["category"], t["id"])
                names = [p.name() for p in alg.parameterDefinitions()]
                self.assertEqual(len(names), len(set(names)), t["id"])
                self.assertIn("THREADS", names, t["id"])
                text = alg.shortHelpString()
                for part in ("Needs:", "Inputs", "Parameters", "Outputs"):
                    self.assertIn(part, text, t["id"])
                # (written for Janus's window: texts.py)
                self.assertIsNone(texts.FOREIGN.search(text), t["id"])
        self.assertEqual(self.algorithm("landtrendr").group(), "Change detection")
        self.assertEqual(self.algorithm("ccdc").groupId(), "change_detection")
        self.assertEqual(self.algorithm("phenology").group(), "Temporal dynamics")
        self.assertIn("annual series", self.algorithm("landtrendr").shortHelpString())

    def test_the_forms_of_the_other_kinds(self):
        kept = []    # (the definitions die with their algorithm)

        def names(tool):
            alg = self.algorithm(tool)
            kept.append(alg)
            return {p.name(): p for p in alg.parameterDefinitions()}

        def has(tool, *wanted):
            self.assertTrue(set(wanted) <= set(names(tool)), (tool, sorted(names(tool))))

        def lacks(tool, *unwanted):
            self.assertFalse(set(unwanted) & set(names(tool)), (tool, sorted(names(tool))))

        metrics = names("temporal_metrics")["METRICS"]
        self.assertTrue(metrics.allowMultiple() and metrics.usesStaticStrings())
        has("temporal_metrics", "SERIES", "BAND", "EXPRESSION", "QA_BAND", "OUTPUT_FOLDER", "LOAD")
        self.assertFalse([n for n in names("temporal_metrics") if n.startswith("OUTPUT_M")])
        has("lagged_correlation", "Y", "Y_FOLDER", "Y_FILE", "OUTPUT_BEST_R")
        lacks("lagged_correlation", "P_Y", "Y_BAND")
        has("coregister", "REF_LAYER", "REF_LAYER_FOLDER", "OUTPUT_FOLDER")
        lacks("coregister", "BAND", "EXPRESSION")
        has("improphe", "COARSE", "COARSE_FOLDER")
        has("twdtw", "SAMPLES", "SAMPLES_FIELD", "BAND")
        lacks("twdtw", "PATTERNS")
        has("unmix", "SAMPLES", "DATE", "OUTPUT_FOLDER")
        lacks("unmix", "BAND", "ENDMEMBERS")
        has("unmix_spectrum", "SERIES", "SAMPLES")
        lacks("unmix_spectrum", "QA_BAND", "BAND", "DATE")
        has("som", "SAMPLES", "SAMPLES_FIELD")
        has("ccdc_synthetic", "DATE")
        lacks("ccdc_synthetic", "P_DATE")
        has("mnf", "DATE", "NOISE_REGION", "OUTPUT_FOLDER")
        has("cva", "BEFORE", "AFTER")
        has("nbar", "ROLE_SZA", "CFACTOR", "OUTPUT_FOLDER")
        lacks("nbar", "BAND", "EXPRESSION")
        has("topocorr", "DEM", "ROLE_NIR")
        has("agreement", "MAPS", "TOLERANCE", "OUTPUT_YOD")
        lacks("agreement", "SERIES", "QA_BAND", "EXTENT")
        has("level2", "INPUT", "DEM", "GSWO", "OUTPUT_FOLDER")
        lacks("level2", "SERIES", "QA_BAND", "EXTENT")
        self.assertIn("13 GiB", self.algorithm("level2").shortHelpString())
        lacks("ndfi", "FRACTIONS")
        has("ndfi", "OUTPUT_GV", "OUTPUT_NDFI")
        lacks("tmask", "WRITE_SERIES")
        lacks("snic", "POLYGONS")
        lacks("texture", "GLCM", "STATS")
        lacks("omnibus", "PER_DATE")
        def made(tool):
            return [n for n, p in names(tool).items() if n.startswith("OUTPUT_") and p.createByDefault()]

        self.assertEqual(made("ndfi"), ["OUTPUT_NDFI", "OUTPUT_NDFI_MEAN", "OUTPUT_NDFI_MIN"])
        self.assertEqual(made("snic"), ["OUTPUT_LABELS", "OUTPUT_MEAN", "OUTPUT_POLYGONS"])
        self.assertEqual(len(made("texture")), 3)
        self.assertEqual(made("hotspots"), ["OUTPUT_PATTERN", "OUTPUT_TREND_Z", "OUTPUT_N_HOT"])
        self.assertIn("a band per date", names("interpolate")["OUTPUT_SERIES"].help())
        self.assertIn("a band per lag", names("lagged_correlation")["OUTPUT_R_LAGS"].help())
        self.assertEqual(names("snic")["OUTPUT_POLYGONS"].type(), "vectorDestination")

    def test_the_list_of_several_in_every_window(self):
        try:
            from processing.gui.wrappers import WidgetWrapperFactory
        except ImportError:
            self.skipTest("QGIS 4.4 makes it from a factory: the next test")
        param = self.algorithm("temporal_metrics")
        definition = param.parameterDefinition("METRICS").clone()
        for window in ("AlgorithmDialog", "BatchAlgorithmDialog", "ModelerParametersDialog"):
            dialog = type(window, (), {})()
            wrapper = WidgetWrapperFactory.create_wrapper(definition, dialog, 0, 0)
            self.assertEqual(wrapper.value(), list(definition.defaultValue()), window)
            text = wrapper.widget.itemText(definition.options().index("p25"))
            self.assertTrue(text.startswith("25th percentile"), text)
            wrapper.setValue(["max", "std"])
            self.assertEqual(wrapper.value(), ["max", "std"], window)
            wrapper.setValue([])
            self.assertEqual(wrapper.value(), [], window)

    def test_the_list_of_several_from_the_factory(self):
        from janus_processing import widgets
        from qgis.gui import QgsGui

        if widgets.WidgetWrapper:
            self.skipTest("this QGIS makes it from the class: the test before")
        from qgis.PyQt.QtWidgets import QWidget
        alg = self.algorithm("temporal_metrics")
        definition, context = alg.parameterDefinition("METRICS"), QgsProcessingContext()
        for mode in (Qgis.ProcessingMode.Standard, Qgis.ProcessingMode.Batch, Qgis.ProcessingMode.Modeler):
            window = QWidget()
            wrapper = QgsGui.processingGuiRegistry().createParameterWidgetWrapper(definition, mode)
            combo = wrapper.createWrappedWidget(context)
            combo.setParent(window)
            self.assertEqual(wrapper.parameterValue(), list(definition.defaultValue()), mode)
            text = combo.itemText(definition.options().index("p25"))
            self.assertTrue(text.startswith("25th percentile"), text)
            wrapper.setParameterValue(["max", "std"], context)
            self.assertEqual(wrapper.parameterValue(), ["max", "std"], mode)
            wrapper.setParameterValue([], context)
            self.assertEqual(wrapper.parameterValue(), [], mode)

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
        odd["operations"][[o["id"] for o in odd["operations"]].index("warp")]["params"].append(
            {"id": "x", "label": "X", "type": "nonesuch"})
        provider.catalogue = odd
        try:
            with mock.patch.object(provider, "_warn") as warned:
                provider.refreshAlgorithms()
            names = {a.name() for a in provider.algorithms()}
            self.assertEqual(len(names), 47 + len(odd["operations"]) - 1)
            self.assertFalse({"ccdc", "warp"} & names)
            self.assertIn("landtrendr", names)
            said = " ".join(c[0][0] for c in warned.call_args_list)
            self.assertTrue("ccdc" in said and "warp" in said, said)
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
        # the legend writes a year as one: 2004, not 2,004 nor 2.004
        numbers = r.shader().rasterShaderFunction().legendSettings().numericFormat()
        self.assertEqual(numbers.formatDouble(2004, QgsNumericFormatContext()), "2004")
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
        layer, = project.mapLayers().values()
        # (QGIS 4.4 names every tool's layer by the output, its own tools' too; and any QGIS a file it takes for a
        # temporary one: on Linux all of /tmp, where these tests write)
        by_file = Qgis.versionInt() < 40400 and not layer.isTemporary()
        self.assertEqual(layer.name(), "my_map" if by_file else "Year of detection")
        self.assertEqual(layer.renderer().type(), "singlebandpseudocolor")

    def test_a_style_chosen_by_the_user_is_kept(self):
        layer = QgsRasterLayer(files(data("annual"))[0], "x")
        qml = str(self.dir / "grey.qml")
        layer.saveNamedStyle(qml)
        try:
            from processing.gui.RenderingStyles import RenderingStyles
            RenderingStyles.styles["janus:landtrendr"] = {"OUTPUT_YOD": qml}
            self.addCleanup(RenderingStyles.styles.pop, "janus:landtrendr")
        except ImportError:    # (QGIS 4.4)
            kept = QgsApplication.processingRegistry().defaultStyleRegistry()
            kept.setDefaultStyleForOutput("janus:landtrendr", "OUTPUT_YOD", qml)
            self.addCleanup(kept.setDefaultStyleForOutput, "janus:landtrendr", "OUTPUT_YOD", "")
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


class TestFolderResults(Case):
    """Tools whose maps go to one folder."""

    def metrics(self, folder, **more):
        return {"SERIES_FOLDER": data("seasonal"), "METRICS": ["median", "max"], "OUTPUT_FOLDER": str(folder), **more}

    def test_the_maps_in_the_folder_as_janus_alone(self):
        theirs = direct("temporal_metrics", data("seasonal"), self.dir / "direct", params={"metrics": ["median", "max"]})
        out = self.dir / "new" / "results"
        got = self.run_tool("temporal_metrics", self.metrics(out))
        self.assertEqual(got, {"OUTPUT_FOLDER": str(out)})
        for name in ("m_median", "m_max"):
            mine = out / f"temporal_metrics_{name}.tif"
            self.assertTrue(np.array_equal(read(mine), read(theirs[name]), equal_nan=True), name)
        self.assertEqual(QgsProject.instance().count(), 0)    # (a script that did not ask for them)

    def test_a_folder_with_files_gets_a_subfolder(self):
        out = self.dir / "mine"
        out.mkdir()
        (out / "temporal_metrics_m_max.tif").write_bytes(b"mine")
        got = self.run_tool("temporal_metrics", self.metrics(out))
        self.assertEqual(Path(got["OUTPUT_FOLDER"]), out / "temporal_metrics")
        got = self.run_tool("temporal_metrics", self.metrics(out))
        self.assertEqual(Path(got["OUTPUT_FOLDER"]), out / "temporal_metrics_2")
        self.assertEqual((out / "temporal_metrics_m_max.tif").read_bytes(), b"mine")
        self.assertEqual(sorted(p.name for p in out.iterdir()),
                         ["temporal_metrics", "temporal_metrics_2", "temporal_metrics_m_max.tif"])
        self.assertTrue((out / "temporal_metrics" / "temporal_metrics_m_max.tif").is_file())

    def test_a_failure_leaves_nothing(self):
        # Janus writes the VRTs of the series before it finds too few pixels that did not change
        series = data("multiband")
        new, empty, full = self.dir / "a" / "b", self.dir / "empty", self.dir / "full"
        empty.mkdir()
        full.mkdir()
        (full / "mine.txt").write_text("mine", encoding="utf-8")
        for out in (new, empty, full):
            said = self.raises("invariant pixels", "radcal", {"SERIES_FOLDER": series, "OUTPUT_FOLDER": str(out)})
            self.assertNotIn("Traceback", said)
        self.assertFalse((self.dir / "a").exists())
        self.assertEqual(list(empty.iterdir()), [])
        self.assertEqual([p.name for p in full.iterdir()], ["mine.txt"])
        (self.dir / "a.txt").write_text("x", encoding="utf-8")
        self.raises("is a file", "temporal_metrics", self.metrics(self.dir / "a.txt"))

    def test_cancel_removes_what_the_run_made(self):
        series = annual(self.dir / "big", 900, 900, 20, compress=False)
        out = self.dir / "out"
        out.mkdir()
        feedback = Feedback()
        feedback.progressChanged.connect(lambda _value: feedback.cancel())
        got = self.run_tool("temporal_metrics", self.metrics(out, SERIES_FOLDER=series), feedback)
        self.assertEqual(got, {})
        self.assertEqual(list(out.iterdir()), [])

    def test_a_temporary_folder(self):
        got = self.run_tool("temporal_metrics", self.metrics("TEMPORARY_OUTPUT"))
        out = Path(got["OUTPUT_FOLDER"])
        self.assertTrue(out.is_absolute() and (out / "temporal_metrics_m_max.tif").is_file(), out)

    def test_level2_without_a_scene(self):
        (self.dir / "none").mkdir()
        out = self.dir / "out"
        parameters = {"INPUT": str(self.dir / "none"), "OUTPUT_FOLDER": str(out), "TOPOGRAPHY": False}
        self.raises("no .SAFE folder", "level2", parameters)
        self.assertFalse(out.exists())
        self.raises("no such folder", "level2", parameters | {"INPUT": str(self.dir / "nope")})
        self.raises("Give the folder", "level2", {"OUTPUT_FOLDER": str(out)})

    def test_loaded_with_the_names_colours_and_group(self):
        out = self.dir / "out"
        project, got = self.load_results("temporal_metrics", self.metrics(out))
        group = project.layerTreeRoot().findGroup("Temporal metrics (FORCE STM): seasonal")
        self.assertIsNotNone(group, [c.name() for c in project.layerTreeRoot().children()])
        layers = [n.layer() for n in group.findLayers()]
        self.assertEqual([v.name() for v in layers], ["Median", "Maximum"])
        self.assertEqual({v.renderer().type() for v in layers}, {"singlebandpseudocolor"})
        self.assertEqual(project.count(), 2)

    def test_not_loaded_when_told_not_to(self):
        project, _ = self.load_results("temporal_metrics", self.metrics(self.dir / "out", LOAD=False))
        self.assertEqual(project.count(), 0)

    def test_a_multi_band_series_shows_its_first_band(self):
        project, _ = self.load_results("fold", {"SERIES_FOLDER": data("seasonal"), "OUTPUT_FOLDER": str(self.dir / "f")})
        layer = next(iter(project.mapLayers().values()))
        self.assertGreater(layer.bandCount(), 1)
        self.assertEqual(layer.renderer().type(), "singlebandpseudocolor")
        self.assertEqual(layer.renderer().band(), 1)

    def test_a_series_of_a_file_a_date_opens_two_and_its_arrows(self):
        out = self.dir / "out"
        feedback = Feedback()
        project, _ = self.load_results("coregister", {"SERIES_FOLDER": data("shifted"), "OUTPUT_FOLDER": str(out),
                                                      "WINDOW_SIZE": 64}, feedback)
        files_made = sorted((out / "series").iterdir())
        self.assertGreater(len(files_made), 6)
        rasters = [v for v in project.mapLayers().values() if isinstance(v, QgsRasterLayer)]
        vectors = [v for v in project.mapLayers().values() if isinstance(v, QgsVectorLayer)]
        self.assertEqual(sorted(v.name() for v in rasters), [files_made[0].stem, files_made[-1].stem])
        self.assertEqual({v.renderer().type() for v in rasters}, {"multibandcolor"})
        self.assertEqual([v.name() for v in vectors], ["Shifts (x100)"])
        self.assertTrue(any(f"{len(files_made)} files, one per date" in t for t in feedback.said), feedback.said)

    def test_no_more_than_twelve_maps(self):
        feedback = Feedback()
        project, _ = self.load_results("temporal_metrics", self.metrics(
            self.dir / "out", METRICS=["min", "p05", "p10", "p25", "median", "p75", "p90", "p95", "max", "range",
                                       "iqr", "mean", "std", "skew"]), feedback)
        self.assertEqual(project.count(), 12)
        self.assertTrue(any("Only the first 12" in t for t in feedback.said), feedback.said)

    def test_a_model_with_a_list_of_several(self):
        model = QgsProcessingModelAlgorithm("metrics", "test")
        child = QgsProcessingModelChildAlgorithm("janus:temporal_metrics")
        child.setChildId("m")
        out = str(self.dir / "model")
        for name, value in (("SERIES_FOLDER", data("seasonal")), ("THREADS", THREADS), ("METRICS", ["mean", "std"]),
                            ("LOAD", False), ("OUTPUT_FOLDER", out)):
            child.addParameterSources(name, [QgsProcessingModelChildParameterSource.fromStaticValue(value)])
        model.addChildAlgorithm(child)
        context = QgsProcessingContext()
        context.setProject(QgsProject.instance())
        processing.run(model, {}, context=context, feedback=Feedback())
        self.assertEqual(sorted(p.name for p in Path(out).glob("*.tif")),
                         ["temporal_metrics_m_mean.tif", "temporal_metrics_m_std.tif"])


class TestKinds(Case):
    """The inputs and parameters beyond a series and numbers."""

    def test_the_other_series(self):
        series, other = data("seasonal"), data("driver")
        theirs = direct("lagged_correlation", series, self.dir / "direct", coarse={"paths": [other]})
        outs = self.asked("best_r", "best_lag")
        got = self.run_tool("lagged_correlation", {"SERIES_FOLDER": series, "Y_FOLDER": other, **outs})
        self.same_as(got, theirs, ["best_r", "best_lag"])
        outs = self.asked("best_r")
        got = self.run_tool("lagged_correlation", {"SERIES_FOLDER": series, "Y": files(other), **outs})
        self.same_as(got, theirs, ["best_r"])
        self.raises("neither was given", "lagged_correlation", {"SERIES_FOLDER": series, **outs})
        self.raises("not both", "lagged_correlation",
                    {"SERIES_FOLDER": series, "Y": files(other), "Y_FOLDER": other, **outs})
        self.raises("CSV", "lagged_correlation", {"SERIES_FOLDER": series, "Y_MODE": "file", **outs})
        csv = self.dir / "index.csv"
        csv.write_text("date,value\n" + "".join(f"2018-{m:02}-01,{np.sin(m)}\n" for m in range(1, 13))
                       + "".join(f"2019-{m:02}-01,{np.cos(m)}\n" for m in range(1, 13)), encoding="utf-8")
        got = self.run_tool("lagged_correlation", {"SERIES_FOLDER": series, "Y_MODE": "file", "Y_FILE": str(csv),
                                                   **outs})
        self.opens(got["OUTPUT_BEST_R"])

    def test_improphe(self):
        series = multiband(self.dir / "fine", 8, 4)
        theirs = direct("improphe", series, self.dir / "direct", coarse={"paths": [series]},
                        params={"kernel_size": 90.0, "texture_size": 60.0})
        got = self.run_tool("improphe", {"SERIES_FOLDER": series, "COARSE_FOLDER": series, "KERNEL_SIZE": 90.0,
                                         "TEXTURE_SIZE": 60.0, **self.asked("improphe")})
        self.same_as(got, theirs, ["improphe"])

    def test_a_coregistration_to_a_layer(self):
        series = data("shifted")
        reference = files(series)[0]
        self.raises("neither was given", "coregister",
                    {"SERIES_FOLDER": series, "REFERENCE": "layer", "OUTPUT_FOLDER": str(self.dir / "o")})
        got = self.run_tool("coregister", {"SERIES_FOLDER": series, "REFERENCE": "layer", "REF_LAYER": [reference],
                                           "WINDOW_SIZE": 64, "OUTPUT_FOLDER": str(self.dir / "o")})
        self.assertTrue((Path(got["OUTPUT_FOLDER"]) / "shifts.csv").is_file())

    def test_places_of_a_memory_layer_make_twdtw_and_unmix(self):
        series = data("multiband")
        layer = places()
        QgsProject.instance().addMapLayer(layer)
        self.addCleanup(QgsProject.instance().removeAllMapLayers)
        vector = self.dir / "places.geojson"
        collection = {"type": "FeatureCollection", "crs": {"type": "name", "properties": {
            "name": f"urn:ogc:def:crs:EPSG::{EPSG}"}}, "features": [
            {"type": "Feature", "properties": {"kind": kind}, "geometry": {"type": "Point", "coordinates": [
                ORIGIN[0] + CELL * (c + 0.5), ORIGIN[1] - CELL * (r + 0.5)]}} for c, r, kind in PLACES if kind]}
        vector.write_text(json.dumps(collection), encoding="utf-8")

        twdtw = data("seasonal")
        theirs = direct("twdtw", twdtw, self.dir / "direct", vector=str(vector), field="kind")
        outs = self.asked("class", "distance")
        got = self.run_tool("twdtw", {"SERIES_FOLDER": twdtw, "SAMPLES": layer.id(), "SAMPLES_FIELD": "kind", **outs})
        self.same_as(got, theirs, ["class", "distance"])

        theirs = direct("unmix", series, self.dir / "unmix_direct", vector=str(vector), field="kind", date="2016-03-05")
        got = self.run_tool("unmix", {"SERIES_FOLDER": series, "SAMPLES": layer, "SAMPLES_FIELD": "kind",
                                      "DATE": "2016-03-05", "OUTPUT_FOLDER": str(self.dir / "unmix")})
        for name in ("rmse", "mean_1", "mean_3"):
            mine = Path(got["OUTPUT_FOLDER"]) / f"unmix_{name}.tif"
            self.assertTrue(np.array_equal(read(mine), read(theirs[name]), equal_nan=True), name)

        # the selected features only, of a layer with a number as the class
        layer.selectByExpression("\"kind\" in ('water', 'soil')")
        source = QgsProcessingFeatureSourceDefinition(layer.id(), True)
        got = self.run_tool("twdtw", {"SERIES_FOLDER": twdtw, "SAMPLES": source, "SAMPLES_FIELD": "kind", **outs})
        values = set(np.unique(read(got["OUTPUT_CLASS"])))
        self.assertTrue(values <= {1.0, 2.0, 0.0}, values)

        self.raises("field of the samples", "twdtw", {"SERIES_FOLDER": twdtw, "SAMPLES": layer.id(), **outs})
        self.raises("places with a class", "twdtw", {"SERIES_FOLDER": twdtw, **outs})
        layer.selectByExpression("\"kind\" is null")
        self.raises("No feature of the samples", "twdtw",
                    {"SERIES_FOLDER": twdtw, "SAMPLES": source, "SAMPLES_FIELD": "kind", **outs})

    def test_the_names_of_kmeans_clusters(self):
        layer = places()
        outs = self.asked("cluster")
        got = self.run_tool("kmeans", {"SERIES_FOLDER": data("seasonal"), **outs})
        self.opens(got["OUTPUT_CLUSTER"])
        project, _ = self.load_results("kmeans", {"SERIES_FOLDER": data("seasonal"), "SAMPLES": layer,
                                                  "SAMPLES_FIELD": "kind", "OUTPUT_CLUSTER": "TEMPORARY_OUTPUT"})
        renderer = next(iter(project.mapLayers().values())).renderer()
        self.assertTrue(any("water" in c.label for c in renderer.classes()), [c.label for c in renderer.classes()])

    def test_two_maps_agree(self):
        a = str(self.dir / "one.tif")
        self.run_tool("landtrendr", {"SERIES_FOLDER": data("annual"), "OUTPUT_YOD": a})
        b = str(self.dir / "other.tif")
        ds = gdal.Open(a)
        write(self.dir / "other.tif", ds.ReadAsArray() + 1)
        theirs = direct("agreement", None, self.dir / "direct", maps=[a, b], params={"tolerance": 1})
        got = self.run_tool("agreement", {"MAPS": [a, b], **self.asked("yod", "n_agree")})
        self.same_as(got, theirs, ["yod", "n_agree"])
        layers = [QgsRasterLayer(a, "one"), QgsRasterLayer(b, "two")]
        QgsProject.instance().addMapLayers(layers)
        self.addCleanup(QgsProject.instance().removeAllMapLayers)
        got = self.run_tool("agreement", {"MAPS": [v.id() for v in layers], **self.asked("yod")})
        self.same_as(got, theirs, ["yod"])
        self.raises("two maps or more", "agreement", {"MAPS": [a], **self.asked("yod")})
        self.raises("two maps or more", "agreement", self.asked("yod"))

    def test_segments_and_their_polygons(self):
        series = data("seasonal")
        project, got = self.load_results("snic", {"SERIES_FOLDER": series, "SPACING": 3,
                                                  "OUTPUT_LABELS": "TEMPORARY_OUTPUT",
                                                  "OUTPUT_POLYGONS": "TEMPORARY_OUTPUT"})
        self.assertTrue(got["OUTPUT_POLYGONS"].endswith(".gpkg"))
        layers = {v.name(): v for v in project.mapLayers().values()}
        self.assertEqual(sorted(layers), ["Segment", "Segments"], sorted(layers))
        renderer = layers["Segment"].renderer()
        self.assertEqual(renderer.type(), "singlebandpseudocolor")
        items = renderer.shader().rasterShaderFunction().colorRampItemList()
        labels = set(np.unique(read(got["OUTPUT_LABELS"])))
        self.assertTrue({i.value for i in items} >= labels)
        self.assertGreater(len({i.color.name() for i in items}), 5)
        # without the polygons asked for, they are not made
        with mock.patch.object(process, "run", wraps=process.run) as ran:
            seen = []

            def spy(program, args, folder, cancelled, hear):
                seen.append(json.loads(Path(args[1]).read_text(encoding="utf-8")))
                return process_run(program, args, folder, cancelled, hear)

            process_run = ran._mock_wraps
            ran.side_effect = spy
            self.run_tool("snic", {"SERIES_FOLDER": series, "SPACING": 3, **self.asked("labels")})
        self.assertIs(seen[0]["params"]["polygons"], False)

    def test_outputs_switch_their_parameter(self):
        series = data("multiband")
        got = self.run_tool("tmask", {"SERIES_FOLDER": series, **self.asked("n_flagged")})
        self.assertEqual(list(got), ["OUTPUT_N_FLAGGED"])
        got = self.run_tool("tmask", {"SERIES_FOLDER": series, **self.asked("series")})
        self.assertEqual(gdal.Open(got["OUTPUT_SERIES"]).RasterCount, len(files(series)))
        got = self.run_tool("ndfi", {"SERIES_FOLDER": series, **self.asked("gv")})
        self.assertEqual(gdal.Open(got["OUTPUT_GV"]).RasterCount, len(files(series)))
        self.raises("at least one output", "texture", {"SERIES_FOLDER": series})
        alg = QgsApplication.processingRegistry().createAlgorithmById("janus:temporal_metrics")
        context = QgsProcessingContext()
        none = {"SERIES_FOLDER": series, "METRICS": [], "THREADS": THREADS, "OUTPUT_FOLDER": str(self.dir / "o")}
        self.assertIn("Choose at least one", alg.checkParameterValues(none, context)[1])
        self.raises("Choose at least one", "temporal_metrics", none)    # (from a script too)
        self.raises("DEM file", "topocorr",
                    {"SERIES_FOLDER": series, "DEM_SOURCE": "file", "OUTPUT_FOLDER": str(self.dir / "o")})

    def test_a_date_of_the_synthetic_image(self):
        series = data("landsat")
        theirs = direct("ccdc_synthetic", series, self.dir / "direct", date="2015-03-01")
        got = self.run_tool("ccdc_synthetic", {"SERIES_FOLDER": series, "DATE": "2015-03-01", **self.asked("nir")})
        self.same_as(got, theirs, ["nir"])
        got = self.run_tool("ccdc_synthetic", {"SERIES_FOLDER": series, **self.asked("shown")})
        other = direct("ccdc_synthetic", series, self.dir / "last")
        self.same_as(got, other, ["shown"])

    def test_interpolate_then_bfast_lite_on_its_file(self):
        got = self.run_tool("interpolate", {"SERIES_FOLDER": data("seasonal"), **self.asked("series")})
        ds = gdal.Open(got["OUTPUT_SERIES"])
        self.assertEqual(ds.GetRasterBand(1).GetDescription(), "2018-01-01")
        got = self.run_tool("bfast_lite", {"SERIES": [got["OUTPUT_SERIES"]], **self.asked("n_breaks")})
        self.opens(got["OUTPUT_N_BREAKS"])


# a tool's data and what to add to its form's defaults
EVERY = {
    **{name: ("annual", {}) for name in ("landtrendr", "recovery", "mann_kendall", "ar_trend", "hotspots",
                                         "linear_trend", "cat")},
    **{name: ("seasonal", {}) for name in ("bfast", "bfast_lite", "bfast_monitor", "beast", "phenology", "ewmacd",
                                           "som", "kmeans", "snic", "texture", "temporal_metrics", "fold",
                                           "standardize", "interpolate", "clear_observations", "polar_metrics", "eof")},
    **{name: ("landsat", {}) for name in ("ccdc", "ccdc_synthetic", "sccd")},
    **{name: ("multiband", {}) for name in ("coded", "ndfi", "tmask", "tasseled_cap", "spectral_adjust", "cva", "imad")},
    "postproc": ("classes", {}),
    "twdtw": ("seasonal", {"places": True}),
    "unmix": ("multiband", {"places": True}),
    "unmix_spectrum": ("spectrum", {"places": True}),
    "omnibus": ("radar", {}),
    "nbar": ("angles", {}),
    "topocorr": ("multiband", {"DEM_SOURCE": "file", "SUN": "fixed", "DEM": True}),
    "coregister": ("shifted", {"WINDOW_SIZE": 64}),
    "mnf": ("gains", {"P_OUTPUT": "both", "K": 3}),
    "radcal": ("gains", {"THRESHOLD": 0.5}),
    "improphe": ("multiband", {"COARSE_FOLDER": True, "KERNEL_SIZE": 90.0, "TEXTURE_SIZE": 60.0}),
    "lagged_correlation": ("seasonal", {"Y_FOLDER": True}),
}
NOT_A_SERIES = ("agreement", "level2")    # (run in TestKinds and TestFolderResults)


class TestEveryTool(Case):
    def test_every_series_tool_runs_with_its_defaults(self):
        listed = {a.name() for a in QgsApplication.processingRegistry().providerById("janus").algorithms()}
        # (the operations: answers_operations.py)
        self.assertEqual(listed - {o["id"] for o in PLUGIN.provider.catalogue["operations"]},
                         set(EVERY) | set(NOT_A_SERIES))
        for name, (which, more) in EVERY.items():
            with self.subTest(name):
                self.run_one(name, which, dict(more))

    def run_one(self, name, which, more):
        series = data(which)
        alg = QgsApplication.processingRegistry().createAlgorithmById(f"janus:{name}")
        parameters = {"SERIES_FOLDER": series, **more}
        if which == "spectrum":
            parameters = {"SERIES": [series], **more}
        if parameters.pop("places", False):
            parameters |= {"SAMPLES": places(), "SAMPLES_FIELD": "kind"}
        if "DEM" in parameters:
            parameters["DEM"] = data("dem")
        if "COARSE_FOLDER" in parameters:
            parameters["COARSE_FOLDER"] = series
        if "Y_FOLDER" in parameters:
            parameters["Y_FOLDER"] = data("driver")
        outputs = [p.name() for p in alg.parameterDefinitions() if p.isDestination()]
        folder = "OUTPUT_FOLDER" in outputs
        parameters |= {o: str(self.dir / name / "folder") if folder else
                       str(self.dir / name / f"{o}{'.gpkg' if o == 'OUTPUT_POLYGONS' else '.tif'}") for o in outputs}
        context = QgsProcessingContext()
        context.setProject(self.clear())
        got = processing.run(f"janus:{name}", {"THREADS": THREADS, **parameters}, context=context,
                             feedback=Feedback())
        if folder:
            made = list(context.layersToLoadOnCompletion())
            self.assertTrue(made, name)
            for path in made:
                self.opens(path)
        else:
            # (CVA writes the sectors or the direction, by the bands it has)
            missing = {"OUTPUT_DIRECTION"} if name == "cva" else set()
            self.assertEqual(set(got), set(outputs) - missing, name)
            for path in got.values():
                self.opens(path)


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


class Iface:
    """What the plugin asks of QGIS's window, kept."""

    def __init__(self, selected=()):
        self.selected, self.said, self.menu, self.custom = list(selected), [], [], []

    def mainWindow(self):
        return None

    def layerTreeView(self):
        return mock.Mock(selectedLayersRecursive=lambda: self.selected)

    def activeLayer(self):
        return None

    def messageBar(self):
        return mock.Mock(pushMessage=lambda title, text, level: self.said.append(text))

    def addPluginToMenu(self, _menu, action):
        self.menu.append(action)

    def removePluginMenu(self, _menu, action):
        self.menu.remove(action)

    def addCustomActionForLayerType(self, action, _menu, kind, _all):
        self.custom.append((action, kind))

    def removeCustomActionForLayerType(self, action):
        self.custom = [c for c in self.custom if c[0] is not action]


class TestOpenIn(Case):
    """"Open in Janus": `janus open`, with an inbox of the test's own and no window opened."""

    def raster(self, path):
        layer = QgsRasterLayer(str(path), Path(path).stem, "gdal")
        self.assertTrue(layer.isValid())
        return layer

    def vector(self, path, layers=("a",)):
        srs = osr.SpatialReference()
        srs.ImportFromEPSG(EPSG)
        store = ogr.GetDriverByName("GPKG").CreateDataSource(str(path))
        for name in layers:
            made = store.CreateLayer(name, srs, ogr.wkbPoint)
            made.CreateField(ogr.FieldDefn("kind", ogr.OFTString))
            for x, kind in ((200015, "x"), (200045, "y")):
                f = ogr.Feature(made.GetLayerDefn())
                f.SetField("kind", kind)
                f.SetGeometry(ogr.CreateGeometryFromWkt(f"POINT ({x} 7499985)"))
                made.CreateFeature(f)
        del made, store
        return str(path)

    def test_what_is_asked(self):
        rasters = [self.raster(f) for f in files(data("annual"))[:3]]
        paths = [str(Path(r.source())) for r in rasters]
        same = [[os.path.normcase(p) for p in open_in.request(rasters[:n], False)[0]] for n in (1, 3)]
        self.assertEqual(same, [[os.path.normcase(p) for p in paths[:n]] for n in (1, 3)])
        # a raster alone: its folder's series; several: theirs, whatever the order they were selected in
        folder = open_in.request(rasters[:1], True)[0]
        self.assertEqual([os.path.normcase(f) for f in folder], [os.path.normcase(str(Path(paths[0]).parent))])
        series = open_in.request([rasters[2], rasters[0], rasters[0]], True)[0]
        self.assertEqual([[os.path.normcase(p) for p in s] for s in series],
                         [[os.path.normcase(p) for p in (paths[0], paths[2])]])
        with self.assertRaises(QgsProcessingException):
            open_in.request([], False)
        with self.assertRaises(QgsProcessingException):
            open_in.request([places()], True)

    def test_vectors(self):
        whole = QgsVectorLayer(self.vector(self.dir / "one.gpkg"), "one", "ogr")
        (path,), told = open_in.request([whole], False)
        self.assertEqual((os.path.normcase(path), told), (os.path.normcase(str(self.dir / "one.gpkg")), []))
        # what no file is whole: copied, and told
        filtered = QgsVectorLayer(self.vector(self.dir / "two.gpkg"), "a: filtered?", "ogr")
        self.assertTrue(filtered.setSubsetString("kind = 'x'"))
        of_many = QgsVectorLayer(self.vector(self.dir / "many.gpkg", ("a", "b")) + "|layername=b", "b", "ogr")
        for layer, count in ((filtered, 1), (of_many, 2), (places(), places().featureCount())):
            (path,), told = open_in.request([layer], False)
            store = ogr.Open(path)
            self.assertEqual((store.GetLayerCount(), store.GetLayer(0).GetFeatureCount(), len(told)), (1, count, 1))
            self.assertIn("kind", [f.GetName() for f in store.GetLayer(0).schema])

    def test_the_menus_and_a_request_taken_by_the_open_window(self):
        inbox = self.dir / "inbox"
        inbox.mkdir()
        (inbox / "alive-1").write_bytes(b"")    # (a window that watches: this test)
        layer = self.raster(files(data("annual"))[0])
        iface = Iface([layer])
        opener = open_in.OpenIn(iface, JANUS, "Janus")
        self.assertEqual([a.text() for a in iface.menu], [open_in.OPEN, open_in.SERIES])
        self.assertEqual(len(iface.custom), 3)
        with mock.patch.dict(os.environ, {"JANUS_INBOX": str(inbox)}):
            iface.menu[0].trigger()
        taken, until = None, time.monotonic() + 30
        while taken is None and time.monotonic() < until:
            for f in inbox.glob("*.json"):
                taken = json.loads(f.read_text("utf-8"))
                f.unlink()
            time.sleep(0.02)
        self.assertEqual([os.path.normcase(p) for p in taken["paths"]],
                         [os.path.normcase(str(Path(layer.source())))])
        self.end(opener)
        self.assertEqual(iface.said, ["Opening in Janus..."])
        opener.remove()
        self.assertEqual((iface.menu, iface.custom), ([], []))

    def end(self, opener):
        p, folder = opener.running[0]
        self.assertIsNotNone(p.wait(30))
        opener.look()
        self.assertFalse(opener.running or folder.exists())

    def test_a_failure_is_told(self):
        iface = Iface()
        opener = open_in.OpenIn(iface, JANUS, "Janus")
        iface.menu[0].trigger()
        self.assertIn("Select a layer first", iface.said[-1])
        opener.start([])    # (Janus refuses a request with nothing in it)
        self.end(opener)
        self.assertIn("paths", iface.said[-1])
        opener.remove()

    def test_the_plugin_puts_it_in_and_takes_it_out(self):
        iface = Iface()
        registry = QgsApplication.processingRegistry()
        # (the tools read anew, as in a QGIS of its own, those of the other tests put back after)
        with mock.patch.dict(sys.modules), mock.patch.object(registry, "addProvider"), \
                mock.patch.object(registry, "removeProvider"):
            for name in [n for n in sys.modules if n.split(".")[0] == locate.PACKAGE]:
                del sys.modules[name]
            whole = janus_qgis.classFactory(iface)
            whole.initGui()
            self.assertEqual((whole.problem, len(iface.menu), len(iface.custom)), ("", 4, 3))
            # loaded again, as Settings and Check installation do: still once
            whole._remove()
            self.assertEqual((len(iface.menu), len(iface.custom)), (2, 0))
            whole.initProcessing()
            self.assertEqual((whole.problem, len(iface.menu), len(iface.custom)), ("", 4, 3))
            whole.unload()
        self.assertEqual((iface.menu, iface.custom), ([], []))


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
        # (no Janus in the installers' places, which come before the PATH: the CI has one in /opt/janus)
        with mock.patch.object(locate, "_places", return_value=[]), \
                mock.patch.dict(os.environ, {"PATH": str(jn.parent), "JANUS_EXE": ""}):
            self.assertEqual(locate.find().program, janus.resolve())

    def test_no_janus(self):
        with mock.patch.object(locate, "_places", return_value=[]), mock.patch.object(locate, "_on_path",
                                                                                      return_value=None):
            with mock.patch.dict(os.environ, {"JANUS_EXE": ""}):
                self.assertIsNone(locate.find())


def main():
    """Runs the tests of the script called and ends at once with their result: QGIS 4.4 on Linux crashes when Python
    takes its objects down at the end, after every test has passed."""
    ended = unittest.main(verbosity=2, exit=False).result
    shutil.rmtree(TEMP, True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0 if ended.wasSuccessful() and ended.testsRun else 1)


if __name__ == "__main__":
    main()
