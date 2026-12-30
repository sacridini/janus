# SPDX-License-Identifier: GPL-3.0-or-later
"""Janus's own operations (data preparation, calculator, classifiers, vectors and tables, downloads) through the plugin,
against numpy, GDAL and the data's known answer. As answers.py; TestDownloads needs the internet.

    python-qgis-ltr.bat qgis\\tests\\answers_operations.py TestPreparation TestTables
"""

import csv
import datetime as dt
import unittest

import answers as known
import numpy as np
import run as base
from answers import COLS, DAYS, LEFT, ROWS, Answers, once
from osgeo import ogr, osr
from run import AFTER, BEFORE, THREADS, Feedback, gdal, processing, write

HLS = {"blue": (0.9778, -0.0040), "red": (0.9765, 0.0009), "nir": (0.9983, -0.0001)}    # (Claverie et al. 2018, S2A)
EXTENSIONS = {"OUTPUT_TABLE": ".csv", "OUTPUT_SCENES": ".csv", "OUTPUT_MODEL": ".janusmodel", "OUTPUT_LOG": ".log",
              "OUTPUT_VRT": ".vrt", "OUTPUT_POLYGONS": ".gpkg", "OUTPUT_FOOTPRINTS": ".gpkg",
              "OUTPUT_PARCELS": ".gpkg", "OUTPUT_SUMMARY": ".csv", "OUTPUT_CLASSES": ".csv", "OUTPUT_ALERTS": ".csv",
              "OUTPUT_LAGS": ".csv"}


def grid(folder):
    """The geotransform and the CRS of the data the tests write."""
    ds = gdal.Open(str(sorted(base.Path(folder).glob("*.tif"))[0]))
    return ds.GetGeoTransform(), ds.GetProjection()


def places(path, folder, features, field="kind", kind=ogr.OFTString):
    """A GeoPackage of [(columns and rows of a box, or of a point), value] on the grid of a folder's rasters."""
    g, wkt = grid(folder)
    srs = osr.SpatialReference(wkt=wkt)
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    path.parent.mkdir(parents=True, exist_ok=True)
    store = ogr.GetDriverByName("GPKG").CreateDataSource(str(path))
    layer = store.CreateLayer("places", srs, ogr.wkbUnknown)
    layer.CreateField(ogr.FieldDefn(field, kind))
    for where, value in features:
        f = ogr.Feature(layer.GetLayerDefn())
        if value is not None:
            f.SetField(field, value)
        xs, ys = [g[0] + g[1] * c for c in where[::2]], [g[3] + g[5] * r for r in where[1::2]]
        f.SetGeometry(ogr.CreateGeometryFromWkt(
            f"POINT ({xs[0]} {ys[0]})" if len(where) == 2 else
            f"POLYGON (({xs[0]} {ys[0]},{xs[1]} {ys[0]},{xs[1]} {ys[1]},{xs[0]} {ys[1]},{xs[0]} {ys[0]}))"))
        layer.CreateFeature(f)
    del layer, store
    return str(path)


class Operations(Answers):
    def run_op(self, name, folder=None, only=None, **parameters):
        """The operation run: its outputs' paths (its folder's files when it writes one)."""
        alg = base.QgsApplication.processingRegistry().createAlgorithmById(f"janus:{name}")
        out = self.dir / (folder or name)
        for p in alg.parameterDefinitions():
            if p.isDestination() and p.name() not in parameters and (only is None or p.name() in only):
                ext = EXTENSIONS.get(p.name(), ".tif")
                parameters[p.name()] = str(out if p.name() == "OUTPUT_FOLDER" else out / f"{p.name()}{ext}")
        self.log = Feedback()
        got = processing.run(f"janus:{name}", {"THREADS": THREADS, **parameters}, feedback=self.log)
        if "OUTPUT_FOLDER" in got:
            return sorted(p for p in base.Path(got["OUTPUT_FOLDER"]).iterdir() if p.suffix in (".tif", ".vrt"))
        return got

    def rows(self, path):
        with open(path, encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))


class TestPreparation(Operations):
    def test_regularize(self):
        series = once(known.sixteen_days)
        files = self.run_op("regularize", SERIES_FOLDER=series)
        self.assertEqual(len(files), 96)
        cube = {d: self.array(f"{series}/evi_{d}.tif") for d in DAYS}
        for k, file in enumerate(files):
            year, month = 2015 + k // 12, k % 12 + 1
            wanted = np.median([v for d, v in cube.items() if (d.year, d.month) == (year, month)], axis=0)
            self.near(self.array(file), wanted, 1e-4, np.ones_like(LEFT), what=file.name)

    def test_regularize_fills(self):
        """A step of 8 days between dates of 16: every other period is empty, then the mean of its neighbours."""
        series = once(known.sixteen_days)
        box = [str(p) for p in sorted(base.Path(series).glob("evi_2016-*.tif"))]
        empty = self.run_op("regularize", "empty", SERIES=box, STEP="days", STEP_DAYS=8)
        full = self.run_op("regularize", "full", SERIES=box, STEP="days", STEP_DAYS=8, FILL="linear")
        self.assertEqual(len(empty), len(full))
        a, b = (np.array([self.array(p) for p in f]) for f in (empty, full))
        self.assertTrue(np.isnan(a[1::2]).all())
        self.near(b[1:-1:2][3], (a[6] + a[8]) / 2, 1e-3, np.ones_like(LEFT))

    def test_speckle(self):
        files = self.run_op("speckle", SERIES_FOLDER=once(known.backscatter), BAND=1, SIZE=5)
        self.assertEqual(len(files), len(known.RADAR))
        raw = self.array(sorted(base.Path(once(known.backscatter)).glob("*.tif"))[3])
        raw = raw[0] if raw.ndim == 3 else raw
        done = self.array(files[3])
        done = done[0] if done.ndim == 3 else done
        right = ~LEFT
        self.assertLess(np.nanstd(done[right]), 0.5 * np.std(raw[right]))
        self.assertAlmostEqual(np.nanmean(done[right]), 0.1, delta=0.01)

    def test_harmonize(self):
        s2, l8 = self.dir / "s2", self.dir / "l8"
        for k in range(2):
            v = np.array([np.full(LEFT.shape, BEFORE[b]) for b in HLS])
            names = ["blue", "red", "NIR (narrow) (B8A)"]    # (HLS has no line for the broad NIR, B08)
            write(s2 / f"S2A_MSIL2A_2021070{k + 1}T100000.tif", v.astype("i2"), names, gdal.GDT_Int16)
            write(l8 / f"LC08_2021-08-0{k + 1}.tif", v.astype("i2"), [*HLS], gdal.GDT_Int16)
        files = self.run_op("harmonize", SERIES_FOLDER=str(s2), SENSOR="sentinel-2a", JOIN_FOLDER=str(l8),
                            JOIN_SENSOR="landsat-8")
        self.assertEqual(len(files), 4)
        for k, file in enumerate(files):
            for j, (band, (slope, offset)) in enumerate(HLS.items()):
                wanted = BEFORE[band] * slope + offset * 10000 if k < 2 else BEFORE[band]
                self.near(self.array(file)[j], np.full(LEFT.shape, wanted), 2, np.ones_like(LEFT), what=file.name)

    def test_warp(self):
        source = str(sorted(base.Path(once(known.yearly_loss)).glob("*.tif"))[-1])
        got = self.run_op("warp", SRC=source, T_SRS="EPSG:4326", RESAMPLING="near", FORMAT="gtiff")["OUTPUT_MAP"]
        wanted = gdal.Warp("", source, format="MEM", dstSRS="EPSG:4326", resampleAlg="near").ReadAsArray()
        mine = gdal.Open(got)
        self.assertIn('"EPSG","4326"', mine.GetProjection())
        self.assertEqual(wanted.shape, (mine.RasterYSize, mine.RasterXSize))
        v = mine.ReadAsArray()
        inside = np.isfinite(v) & (v > 0.1)
        self.assertGreater(inside.mean(), 0.9)
        self.assertGreater(np.isclose(v[inside], wanted[inside], atol=1e-6).mean(), 0.98)

    def test_warp_cuts_and_writes_a_vrt(self):
        folder = once(known.yearly_loss)
        source = str(sorted(base.Path(folder).glob("*.tif"))[-1])
        cut = places(self.dir / "cut.gpkg", folder, [((4, 4, 12, 14), "in")])
        out = str(self.dir / "cut.vrt")
        got = self.run_op("warp", SRC=source, CUTLINE=cut, OUTPUT_MAP=out)["OUTPUT_MAP"]
        self.assertEqual(got, out)
        v = self.array(out)
        whole = gdal.Open(source).ReadAsArray()[4:14, 4:12]
        seen = v[np.isfinite(v) & (v != 0)]
        self.assertEqual(seen.size, whole.size)
        self.assertAlmostEqual(seen.mean(), whole.mean(), places=5)

    def test_save_series(self):
        series = once(known.yearly_trend)
        files = sorted(base.Path(series).glob("*.tif"))
        cube = np.array([gdal.Open(str(p)).ReadAsArray() for p in files])
        for ext in (".tif", ".nc", ".zarr"):
            with self.subTest(ext):
                out = str(self.dir / f"all{ext}")
                self.run_op("save_series", SERIES_FOLDER=series, OUTPUT_FILE=out)
                if ext == ".zarr":
                    self.assertTrue(base.Path(out).is_dir())
                    self.assertTrue(any(base.Path(out).iterdir()))
                    continue
                if ext == ".nc" and not any(gdal.GetDriverByName(d) for d in ("netCDF", "HDF5")):
                    # (a QGIS without either driver cannot read it: NetCDF 4's signature)
                    self.assertEqual(base.Path(out).read_bytes()[:4], b"\x89HDF")
                    continue
                ds = gdal.Open(out)
                if ds.RasterCount == 0:
                    ds = gdal.Open(next(n for n, _ in ds.GetSubDatasets()))
                self.assertEqual(ds.RasterCount, 25)
                got = ds.ReadAsArray()
                self.assertTrue(np.allclose(got, cube, atol=1e-5))

    def loose(self):
        """Two dates of two bands, each in two tiles."""
        rng, folder, whole = np.random.default_rng(0), self.dir / "loose", {}
        for d in ("20210105", "20210121"):
            for band in ("B04", "B08"):
                v = rng.uniform(0, 1, (20, 30)).astype("f4")
                whole[d, band] = v
                write(folder / "whole.tif", v)
                for tile, x in (("T1", 0), ("T2", 15)):
                    gdal.Translate(str(folder / f"S2_{d}_{tile}_{band}.tif"), str(folder / "whole.tif"),
                                   srcWin=[x, 0, 15, 20])
        (folder / "whole.tif").unlink()
        return folder, whole

    def test_build_series(self):
        folder, whole = self.loose()
        for form in ("vrt", "cog"):
            files = self.run_op("build_series", form, FOLDER=str(folder), FORMAT=form)
            self.assertEqual(len(files), 2)
            for file, d in zip(files, ("20210105", "20210121")):
                ds = gdal.Open(str(file))
                self.assertEqual([ds.GetRasterBand(k).GetDescription() for k in (1, 2)], ["B04", "B08"])
                self.assertTrue(np.array_equal(ds.ReadAsArray(), [whole[d, "B04"], whole[d, "B08"]]))

    def test_build_vrt(self):
        folder, whole = self.loose()
        tiles = [str(p) for p in sorted(folder.glob("S2_20210105_*_B04.tif"))]
        got = self.run_op("build_vrt", "mosaic", FILES=tiles)["OUTPUT_VRT"]
        self.assertTrue(np.array_equal(gdal.Open(got).ReadAsArray(), whole["20210105", "B04"]))
        got = self.run_op("build_vrt", "stack", FOLDER=once(known.yearly_loss), MODE="stack")["OUTPUT_VRT"]
        self.assertEqual(gdal.Open(got).RasterCount, 25)


class TestCalculator(Operations):
    def cube(self, folder):
        return np.array([gdal.Open(str(p)).ReadAsArray() for p in sorted(base.Path(folder).glob("*.tif"))], "f8")

    def test_a_series_reduced_to_an_image(self):
        series = once(known.yearly_loss)
        cube = self.cube(series)
        for text, wanted in (("median(a)", np.median(cube, 0)), ("max(a) - min(a)", np.ptp(cube, 0)),
                             ("count(a < 0.5)", (cube < 0.5).sum(0)), ("at(a, 2012)", cube[12])):
            with self.subTest(text):
                files = self.run_op("calculate", EXPRESSION=text, A_FOLDER=series)
                self.assertEqual(len(files), 1)
                self.near(self.array(files[0]), wanted, 1e-4, np.ones_like(LEFT), what=text)

    def test_an_index_of_each_date_and_two_layers(self):
        series = once(known.mixtures)
        files = self.run_op("calculate", EXPRESSION="(a.nir - a.red) / (a.nir + a.red)", A_FOLDER=series)
        self.assertEqual(len(files), 3)
        one = gdal.Open(str(sorted(base.Path(series).glob("*.tif"))[0])).ReadAsArray().astype(float)
        red, nir = one[[*BEFORE].index("red")], one[[*BEFORE].index("nir")]
        self.near(self.array(files[0]), (nir - red) / (nir + red), 1e-4, np.ones_like(LEFT))
        image = str(sorted(base.Path(once(known.yearly_loss)).glob("*.tif"))[0])
        files = self.run_op("calculate", "two", EXPRESSION="where(b > 0.79, max(a), 0)", B=[image],
                            A_FOLDER=once(known.yearly_trend))
        b = gdal.Open(image).ReadAsArray()
        wanted = np.where(b > 0.79, self.cube(once(known.yearly_trend)).max(0), 0)
        self.near(self.array(files[0]), wanted, 1e-4, np.abs(b - 0.79) > 1e-5)

    def test_an_error_in_the_expression_is_told(self):
        with self.assertRaises(base.QgsProcessingException) as e:
            self.run_op("calculate", EXPRESSION="a +* 2", A_FOLDER=once(known.yearly_loss))
        self.assertGreater(len(str(e.exception)), 10)


class TestTables(Operations):
    def test_polygons_and_back(self):
        v = np.ones((ROWS, COLS), "u1")
        v[5:15, 6:16] = 2
        src = write(self.dir / "map" / "map.tif", v, kind=gdal.GDT_Byte)
        got = self.run_op("polygonize", SRC=src)["OUTPUT_POLYGONS"]
        store = ogr.Open(got)
        layer = store.GetLayer(0)
        self.assertEqual(layer.GetFeatureCount(), 2)
        size = abs(np.prod([grid(self.dir / "map")[0][k] for k in (1, 5)]))
        areas = sorted(f.GetGeometryRef().GetArea() / size for f in layer)
        self.assertTrue(np.allclose(areas, [100, ROWS * COLS - 100]))
        names = [layer.GetLayerDefn().GetFieldDefn(k).GetName() for k in range(layer.GetLayerDefn().GetFieldCount())]
        value = next(n for n in names if n.lower() in ("value", "class", "dn"))
        back = self.run_op("rasterize", VECTOR=got, LIKE=src, BURN="attribute", FIELD=value)["OUTPUT_MAP"]
        self.assertTrue(np.array_equal(gdal.Open(back).ReadAsArray(), v))
        inside = places(self.dir / "box.gpkg", self.dir / "map", [((2, 3, 9, 8), "x")])
        one = self.array(self.run_op("rasterize", "one", VECTOR=inside, LIKE=src)["OUTPUT_MAP"])
        self.assertEqual(np.nansum(one), 35)

    def test_zonal(self):
        folder = once(known.yearly_loss)
        image = str(sorted(base.Path(folder).glob("*.tif"))[14])
        zones = places(self.dir / "z.gpkg", folder, [((0, 0, 12, 20), "loss"), ((12, 0, 24, 20), "kept")])
        rows = self.rows(self.run_op("zonal", VECTOR=zones, ID_FIELD="kind", MAPS=[image])["OUTPUT_TABLE"])
        v = gdal.Open(image).ReadAsArray()
        text = {next(k for k in ("loss", "kept") if k in r.values()): r for r in rows}
        for name, wanted in (("loss", v[LEFT]), ("kept", v[~LEFT])):
            mean = next(float(x) for k, x in text[name].items() if "mean" in k.lower())
            self.assertAlmostEqual(mean, wanted.mean(), places=4)

    def test_areas(self):
        v = np.ones((ROWS, COLS), "u1")
        v[:, :6] = 2
        src = write(self.dir / "map" / "map.tif", v, kind=gdal.GDT_Byte)
        rows = self.rows(self.run_op("areas", MAPS=[src])["OUTPUT_TABLE"])
        self.assertEqual(len(rows), 2, rows)
        key = next(k for k in rows[0] if "ha" in k.lower())
        a, b = sorted(float(r[key]) for r in rows)
        self.assertAlmostEqual(b / a, 3, delta=0.01)

    def test_vector_series(self):
        folder = once(known.yearly_loss)
        points = places(self.dir / "p.gpkg", folder, [((3.5, 4.5), "left"), ((20.5, 10.5), "right")])
        rows = self.rows(self.run_op("vector_series", SERIES_FOLDER=folder, VECTOR=points, ID_FIELD="kind")
                         ["OUTPUT_TABLE"])
        self.assertGreaterEqual(len(rows), 25)
        text = "\n".join(",".join(str(x) for x in r.values()) for r in rows)
        v = gdal.Open(str(sorted(base.Path(folder).glob("*.tif"))[12])).ReadAsArray()
        for value in (v[4, 3], v[10, 20]):
            self.assertIn(f"{value:.4f}"[:6], text)


class TestLoaded(Operations):
    """What the toolbox opens in the project."""

    def test_a_table(self):
        folder = once(known.yearly_loss)
        points = places(self.dir / "p.gpkg", folder, [((3.5, 4.5), "left")])
        project, got = self.load_results("vector_series", {
            "SERIES_FOLDER": folder, "VECTOR": points, "ID_FIELD": "kind", "OUTPUT_TABLE": str(self.dir / "t.csv")})
        table = next(iter(project.mapLayers().values()))
        self.assertEqual(table.name(), "Series of each feature")
        self.assertEqual(table.featureCount(), 25)
        self.assertTrue(any(f.isNumeric() for f in table.fields()), [f.typeName() for f in table.fields()])
        self.assertEqual(len(project.layerTreeRoot().findGroups()), 1)

    def test_a_series_and_an_image(self):
        folder = once(known.yearly_loss)
        project, _ = self.load_results("calculate", {"EXPRESSION": "a * 2", "A_FOLDER": folder,
                                                     "OUTPUT_FOLDER": str(self.dir / "s")})
        self.assertEqual(project.count(), 2)    # (the first and the last date)
        project, _ = self.load_results("calculate", {"EXPRESSION": "max(a)", "A_FOLDER": folder,
                                                     "OUTPUT_FOLDER": str(self.dir / "i")})
        self.assertEqual(project.count(), 1)

    def test_a_layer_of_the_project_in_memory_with_a_filter(self):
        """Only the features the layer shows are used."""
        folder = once(known.yearly_loss)
        path = places(self.dir / "z.gpkg", folder, [((0, 0, 12, 20), "loss"), ((12, 0, 24, 20), "kept")])
        layer = base.QgsVectorLayer(path, "zones", "ogr")
        layer.setSubsetString("kind = 'kept'")
        image = str(sorted(base.Path(folder).glob("*.tif"))[14])
        got = self.run_op("zonal", VECTOR=layer, ID_FIELD="kind", MAPS=[image])
        rows = self.rows(got["OUTPUT_TABLE"])
        self.assertEqual(["kept" in r.values() for r in rows], [True])


class TestClassifier(Operations):
    def test_train_and_classify(self):
        folder = once(known.two_seasons)
        rng = np.random.default_rng(0)
        points = [((c + 0.5, r + 0.5), "early" if c >= COLS // 2 else "late")
                  for c, r in zip(rng.integers(0, COLS, 120), rng.integers(0, ROWS, 120))]
        samples = places(self.dir / "s.gpkg", folder, points)
        model = self.run_op("train_classifier", only=["OUTPUT_MODEL"], SERIES_FOLDER=folder, VECTOR=samples,
                            FIELD="kind", TREES=60)["OUTPUT_MODEL"]
        self.assertTrue(base.Path(model).is_file())
        got = self.run_op("classify", only=["OUTPUT_CLASS", "OUTPUT_PROBABILITY", "OUTPUT_DI"], MODEL=model,
                          SERIES_FOLDER=folder)
        v = self.array(got["OUTPUT_CLASS"])
        left, right = np.median(v[LEFT]), np.median(v[~LEFT])
        self.assertNotEqual(left, right)
        self.assertGreater((v == np.where(LEFT, left, right)).mean(), 0.99)
        self.assertGreater(np.nanmean(self.array(got["OUTPUT_PROBABILITY"])), 0.9)
        self.assertTrue(np.isfinite(self.array(got["OUTPUT_DI"])).all())


    def test_samples_left_out_are_told(self):
        """Half of the places have a value on one date of eight: Janus says so, and the plugin repeats it."""
        folder = self.dir / "gaps"
        for k in range(8):
            v = np.full((ROWS, COLS), 0.2 + 0.01 * k)
            v[:, 8:16] += 0.3
            v[:, 16:] = np.nan if k else 0.9
            write(folder / f"v_2020-{k + 1:02d}-01.tif", v.astype("f4"))
        points = [((c + 0.5, r + 0.5), "low" if c < 8 else "high" if c < 16 else "rare")
                  for c in range(COLS) for r in range(0, ROWS, 2)]
        self.run_op("train_classifier", only=["OUTPUT_MODEL"], SERIES_FOLDER=str(folder), FIELD="kind", TREES=20,
                    VECTOR=places(self.dir / "s.gpkg", folder, points))
        said = [w for w in self.log.warnings if "left out" in w]
        self.assertEqual(len(said), 1, self.log.warnings)
        self.assertIn("80 of the 240 samples", said[0])
        self.assertIn("rare", said[0])


class TestAlerts(Operations):
    def test_glad_with_a_map_of_change(self):
        """GLAD-S2's two files: alerts of 1 to 4, dated in days since 2018-12-31."""
        alert, day = np.zeros((ROWS, COLS), "f4"), np.zeros((ROWS, COLS), "f4")
        alert[LEFT], day[LEFT] = 4, 366 + 182    # 2020-07-01
        alert[0, -1], day[0, -1] = 1, 366
        write(self.dir / "t_alert.tif", alert)
        write(self.dir / "t_alertDate.tif", day)
        change = np.where(np.arange(ROWS)[:, None] < ROWS // 2, 2020.6, 0) * np.ones((ROWS, COLS))
        write(self.dir / "change.tif", change.astype("f4"))
        files = [str(self.dir / f) for f in ("t_alert.tif", "t_alertDate.tif")]
        got = self.run_op("official_alerts", SOURCE="glad-s2", FILES=files, MAP=str(self.dir / "change.tif"),
                          MIN_CONFIDENCE=2, only=["OUTPUT_DATE", "OUTPUT_CONFIDENCE", "OUTPUT_AGREEMENT",
                                                  "OUTPUT_SUMMARY"])
        date = self.array(got["OUTPUT_DATE"])
        self.assertTrue(np.allclose(date[LEFT], 2020 + 182 / 366, atol=1e-3))
        self.assertTrue(np.isnan(date[~LEFT]).all())    # (the one of confidence 1 too)
        both = self.array(got["OUTPUT_AGREEMENT"])
        half = ROWS // 2
        self.assertEqual(len({both[0, 0], both[0, -2], both[-1, 0]}), 3)
        self.assertTrue((both[:half, :COLS // 2] == both[0, 0]).all())
        self.assertTrue(self.rows(got["OUTPUT_SUMMARY"]))

    def test_dated_polygons_on_the_grid_of_a_layer(self):
        folder = once(known.yearly_loss)
        vector = places(self.dir / "a.gpkg", folder, [((2, 2, 8, 6), "2021-05-02"), ((10, 2, 14, 6), None)])
        got = self.run_op("official_alerts", SOURCE="vector", VECTOR=vector, DATE_FIELD="kind",
                          LIKE=str(sorted(base.Path(folder).glob("*.tif"))[0]), only=["OUTPUT_DATE"])
        date = self.array(got["OUTPUT_DATE"])
        inside = np.zeros_like(LEFT)
        inside[2:6, 2:8] = True
        self.assertTrue((np.isfinite(date) == inside).all())
        self.assertAlmostEqual(float(date[3, 4]), 2021 + 121 / 365, 3)
        self.assertTrue(any("without a date" in w for w in self.log.warnings), self.log.warnings)

    def test_what_is_missing_is_said(self):
        for text, parameters in [("Give the grid", {}), ("date field", {"SOURCE": "vector", "MAP": "x.tif"})]:
            with self.assertRaisesRegex(base.QgsProcessingException, text):
                self.run_op("official_alerts", only=["OUTPUT_DATE"], **parameters)


class TestChains(Operations):
    def files(self, name, **parameters):
        out = self.dir / "chain"
        self.log = Feedback()
        processing.run(f"janus:{name}", {"THREADS": THREADS, "OUTPUT_FOLDER": str(out), **parameters},
                       feedback=self.log)
        return {p.stem: p for p in out.rglob("*.tif")}

    def test_tsa(self):
        """The metrics of the chain are those of the tool; a step's parameters reach it, the others' do not."""
        folder = once(known.sixteen_days)
        made = self.files("tsa_chain", SERIES_FOLDER=folder, STEPS=["temporal_metrics", "fold"],
                          TEMPORAL_METRICS_METRICS=["max", "mean"], FOLD_BY="year", INTERPOLATE_STEP=3)
        self.assertEqual({p.parent.name for p in made.values()}, {"01_temporal_metrics", "02_fold"})
        v = np.stack([self.array(p) for p in sorted(base.Path(folder).glob("*.tif"))])
        self.assertTrue(np.allclose(self.array(made["temporal_metrics_m_max"]), v.max(0), atol=1e-4))
        self.assertTrue(np.allclose(self.array(made["temporal_metrics_m_mean"]), v.mean(0), atol=1e-4))
        ds = gdal.Open(str(made["fold_f_mean"]))
        self.assertEqual(ds.RasterCount, 8)    # (a band a year)
        self.assertTrue(np.allclose(ds.GetRasterBand(1).ReadAsArray(), v[:23].mean(0), atol=1e-4))

    def test_ard(self):
        """Tasseled Cap alone gives the tool's maps; ImproPhe without a coarse series is left out, and it is said."""
        folder = once(known.reflectance)
        made = self.files("ard_chain", SERIES_FOLDER=folder, STEPS=["tasseled_cap", "improphe"])
        said = self.log.warnings
        alone = self.run_op("tasseled_cap", SERIES_FOLDER=folder)
        self.assertEqual(len(made), 3)
        alone = [p for p in alone if p.stem.startswith("tasseled_cap_")]
        self.assertEqual(len(alone), 3)
        for path in alone:
            self.assertTrue(np.array_equal(self.array(made[path.stem]), self.array(path), equal_nan=True), path.stem)
        self.assertTrue(any("ImproPhe" in w and "left out" in w for w in said), said)


class TestTuning(Operations):
    def test_landtrendr(self):
        """The year of the loss is found by the best set at every reference point."""
        folder = once(known.yearly_loss)
        points = [((c + 0.5, r + 0.5), known.LOSS if c < COLS // 2 else None)
                  for c in range(1, COLS, 3) for r in range(2, ROWS, 5)]
        reference = places(self.dir / "r.gpkg", folder, points, "year", ogr.OFTInteger)
        out = self.dir / "tuned"
        self.log = Feedback()
        processing.run("janus:tune_tool", {
            "THREADS": THREADS, "SERIES_FOLDER": folder, "REFERENCE": reference, "FIELD": "year", "N_SETS": 20,
            "OUTPUT_FOLDER": str(out)}, feedback=self.log)
        rows = self.rows(out / "ranking.csv")
        self.assertGreaterEqual(len(rows), 20)
        self.assertEqual(rows[0]["rank"], "1")
        self.assertGreater(float(rows[0]["f1_dated"]), 0.95)
        self.assertTrue(list(out.glob("*.py")))
        self.assertTrue(list(out.glob("*.json")))


class TestDownloads(Operations):
    """The internet's: small areas and periods."""

    BOX = "-47.90,-47.88,-15.78,-15.76 [EPSG:4326]"

    def test_climate(self):
        files = self.run_op("climate_data", BBOX_LONLAT="-48,-47,-16,-15 [EPSG:4326]", START="2020-01-01",
                            END="2020-07-01")
        self.assertEqual(len(files), 7)
        months = [np.nanmean(self.array(f)) for f in files]
        # (Brasilia: rains in January, none in July)
        self.assertGreater(months[0], 100)
        self.assertLess(months[6], 10)

    def test_search(self):
        got = self.run_op("stac_search", COLLECTION="sentinel-2-c1-l2a", BBOX_LONLAT=self.BOX, START="2024-07-01",
                          END="2024-07-31")
        rows = self.rows(got["OUTPUT_SCENES"])
        self.assertGreaterEqual(len(rows), 4)
        self.assertTrue(all(r["date"].startswith("2024-07") for r in rows))
        store = ogr.Open(got["OUTPUT_FOOTPRINTS"])
        self.assertGreaterEqual(store.GetLayer(0).GetFeatureCount(), len(rows))

    def test_series(self):
        files = self.run_op("stac_series", BBOX_LONLAT=self.BOX, START="2024-07-01", END="2024-07-12",
                            BANDS="red,nir,scl")
        self.assertGreaterEqual(len(files), 1)
        ds = gdal.Open(str(files[0]))
        self.assertEqual(ds.RasterCount, 3)
        self.assertTrue(190 <= ds.RasterXSize <= 260, ds.RasterXSize)
        self.assertEqual(files[0].stem[-10:].replace("-", "")[-8:][:6], "202407")


if __name__ == "__main__":
    unittest.main(verbosity=2)
