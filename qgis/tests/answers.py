# SPDX-License-Identifier: GPL-3.0-or-later
"""Every tool of the plugin on data whose answer is known: a loss planted in a year, a shift in pixels, fractions of a
mixture. run.py checks that the tools run and what the plugin does with their maps; this, that the maps are right.

    python-qgis-ltr.bat qgis\\tests\\answers.py                     (all)
    python-qgis-ltr.bat qgis\\tests\\answers.py TestChange          (some classes: to run it in parts at a time)

The answers are written from what the data were made with, never from what a tool gave.
"""

import csv
import datetime as dt
import sys
import unittest

import numpy as np
import run as base
from run import AFTER, BEFORE, THREADS, Case, Feedback, gdal, processing, write

ROWS, COLS = 20, 24
LEFT = np.zeros((ROWS, COLS), bool)
LEFT[:, : COLS // 2] = True
# away from the border between the halves, for what looks at the neighbours
INNER = np.zeros_like(LEFT)
INNER[4:-4, 4:COLS // 2 - 4] = True
OUTER = INNER[:, ::-1]
_kept = {}


def once(make):
    """The folder of a data maker's files, made the first time it is asked for."""
    if make.__name__ not in _kept:
        folder = base.TEMP / "answers" / make.__name__
        make(folder)
        _kept[make.__name__] = str(folder)
    return _kept[make.__name__]


def decimal(date):
    return date.year + (date.timetuple().tm_yday - 1) / (366 if date.year % 4 == 0 else 365)


# -- the data ---------------------------------------------------------------------------------------------------------

LOSS, DROP, REGROWTH = 2012, 0.5, 0.03


def yearly_loss(folder):
    """0.80 every year; the left half falls by 0.5 in 2012 and gains 0.03 a year after."""
    rng = np.random.default_rng(1)
    for year in range(2000, 2025):
        v = np.full(LEFT.shape, 0.8)
        if year >= LOSS:
            v[LEFT] = 0.8 - DROP + REGROWTH * (year - LOSS)
        write(folder / f"ndvi_{year}-07-01.tif", (v + rng.normal(0, 0.004, v.shape)).astype("f4"))


SLOPE = 0.01


def yearly_trend(folder):
    """0.4 and 0.01 more a year on the left; 0.6 with no trend on the right."""
    rng = np.random.default_rng(2)
    for k in range(25):
        v = np.where(LEFT, 0.4 + SLOPE * k, 0.6) + rng.normal(0, 0.01, LEFT.shape)
        write(folder / f"ndvi_{2000 + k}-07-01.tif", v.astype("f4"))


BREAK = dt.date(2020, 6, 1)
# 23 dates a year from 1 January on, as MODIS's: the tools with a period take the k-th date of every year as one season's
DAYS = [dt.date(year, 1, 1) + dt.timedelta(16 * k) for year in range(2015, 2023) for k in range(23)]


def season(date, peak=196):
    return np.cos(2 * np.pi * (date.timetuple().tm_yday - peak) / 365.25)


def sixteen_days(folder):
    """A season of amplitude 0.2 around 0.6, every 16 days of 2015-2022; the left half 0.3 lower from June 2020 on."""
    rng = np.random.default_rng(3)
    for d in DAYS:
        v = 0.6 + 0.2 * season(d) - 0.3 * (LEFT & (d >= BREAK)) + rng.normal(0, 0.01, LEFT.shape)
        write(folder / f"evi_{d}.tif", v.astype("f4"))


def noisy_index(folder):
    """The same with the noise of a real index, 0.03: EWMACD takes what is over 20 times it for a cloud."""
    rng = np.random.default_rng(3)
    for d in DAYS:
        v = 0.6 + 0.2 * season(d) - 0.3 * (LEFT & (d >= BREAK)) + rng.normal(0, 0.03, LEFT.shape)
        write(folder / f"evi_{d}.tif", v.astype("f4"))


def two_seasons(folder):
    """Every 16 days of 2018-2020: a season that peaks on day 196 on the left and on day 60 on the right."""
    rng = np.random.default_rng(4)
    for d in [dt.date(2018, 1, 1) + dt.timedelta(16 * k) for k in range(23 * 3)]:
        v = np.where(LEFT, 0.5 + 0.3 * season(d), 0.5 + 0.3 * season(d, 60)) + rng.normal(0, 0.01, LEFT.shape)
        write(folder / f"evi_{d}.tif", v.astype("f4"))


CLEARED = dt.date(2017, 1, 1)
LANDSAT = [dt.date(2013, 1, 1) + dt.timedelta(16 * k) for k in range(23 * 8)]


def reflectance(folder):
    """Six bands and an Fmask: vegetation, bare soil on the left from 2017 on."""
    rng = np.random.default_rng(5)
    for d in LANDSAT:
        bands = [np.where(LEFT & (d >= CLEARED), AFTER[n], BEFORE[n]) * (1 + 0.05 * season(d))
                 + rng.normal(0, 20, LEFT.shape) for n in BEFORE]
        write(folder / f"LC08_{d}.tif", np.array([*bands, np.zeros(LEFT.shape)]).round().astype("i2"),
              [*BEFORE, "Fmask"], gdal.GDT_Int16)


CLOUDY = set(range(5, len(LANDSAT), 12))


def clouds(folder):
    """Vegetation with a bright cloud that no quality band tells, over every pixel at one date in twelve."""
    rng = np.random.default_rng(6)
    for k, d in enumerate(LANDSAT[:92]):
        bands = [np.full(LEFT.shape, v) * (1 + 0.05 * season(d)) + (4000 if k in CLOUDY else 0)
                 + rng.normal(0, 15, LEFT.shape) for v in BEFORE.values()]
        write(folder / f"LC08_{d}.tif", np.array(bands).round().astype("i2"), [*BEFORE], gdal.GDT_Int16)


# three covers' spectra and their shares: columns from the first to the second, the third 20% in the lower half
COVERS = np.array([[400, 600, 500, 3200, 1500, 700], [900, 1200, 1600, 2000, 2900, 2200], [600, 500, 300, 100, 60, 40]],
                  float)


def shares():
    first = np.linspace(1, 0, COLS)[None, :] * np.ones((ROWS, 1))
    third = np.zeros((ROWS, COLS))
    third[ROWS // 2:] = 0.2
    third[-1, :6] = 1    # (a place of the third alone, to take its spectrum from)
    return np.array([first * (1 - third), (1 - first) * (1 - third), third])


def mixtures(folder):
    cube = np.tensordot(COVERS, shares(), axes=(0, 0))
    for k in range(3):
        write(folder / f"LC08_{dt.date(2020, 1, 1) + dt.timedelta(16 * k)}.tif", cube.round().astype("i2"), [*BEFORE],
              gdal.GDT_Int16)


RADAR = [dt.date(2020, 1, 5) + dt.timedelta(12 * k) for k in range(20)]


def backscatter(folder):
    """Sentinel-1 of 4.4 looks: the left half six times brighter from the eleventh date on."""
    rng = np.random.default_rng(7)
    for k, d in enumerate(RADAR):
        up = np.where(LEFT & (k >= 10), 6.0, 1.0)
        write(folder / f"S1_{d}.tif", np.array([rng.gamma(4.4, v / 4.4, LEFT.shape) * up for v in (0.1, 0.02)])
              .astype("f4"), ["VV", "VH"])


class Answers(Case):
    def maps(self, tool, series, **parameters):
        """The tool run on the series; its outputs' arrays by id (without data: NaN)."""
        alg = base.QgsApplication.processingRegistry().createAlgorithmById(f"janus:{tool}")
        outputs = [p.name() for p in alg.parameterDefinitions() if p.isDestination()]
        out = self.dir / tool
        for o in outputs:
            parameters[o] = str(out if o == "OUTPUT_FOLDER" else out / (o + (".gpkg" if "POLYGONS" in o else ".tif")))
        if series is not None:
            parameters["SERIES_FOLDER"] = series
        self.log = Feedback()
        got = processing.run(f"janus:{tool}", {"THREADS": THREADS, **parameters}, feedback=self.log)
        if outputs == ["OUTPUT_FOLDER"]:
            self.folder = base.Path(got["OUTPUT_FOLDER"])    # (another one inside, when it held something)
            return {p.stem[len(tool) + 1:]: self.array(p) for p in self.folder.glob(f"{tool}_*.tif")}
        return {k[7:].lower(): self.array(p) for k, p in got.items() if p.endswith(".tif")}

    @staticmethod
    def array(path):
        ds = gdal.Open(str(path))
        bands = []
        for k in range(ds.RasterCount):
            b = ds.GetRasterBand(k + 1)
            v = b.ReadAsArray().astype("f8")
            if b.GetNoDataValue() is not None:
                v[v == b.GetNoDataValue()] = np.nan
            bands.append(v * (b.GetScale() or 1) + (b.GetOffset() or 0))
        return bands[0] if len(bands) == 1 else np.array(bands)

    def near(self, got, wanted, within, where=LEFT, share=1.0, what=""):
        """At least `share` of the pixels of `where` have the answer, give or take `within`."""
        v = got[..., where]
        w = np.broadcast_to(wanted, got.shape)[..., where]
        with np.errstate(invalid="ignore"):
            ok = np.mean(np.abs(v - w) <= within)
        self.assertGreaterEqual(ok, share, f"{what} wanted {np.round(np.ravel(w)[:3], 4)} +- {within}, got "
                                f"{np.round(np.nanpercentile(v, (5, 50, 95)) if np.isfinite(v).any() else np.nan, 4)}")

    def nothing(self, got, where=~LEFT, share=0.95, what=""):
        """No event in (nearly) every pixel of `where`: empty or 0."""
        v = got[..., where]
        self.assertGreaterEqual(np.mean(np.isnan(v) | (v == 0)), share, what)


class TestYears(Answers):
    """Annual series."""

    def test_landtrendr(self):
        m = self.maps("landtrendr", once(yearly_loss))
        self.near(m["yod"], LOSS, 1, what="year")
        self.near(m["magnitude"], DROP, 0.03, what="magnitude")
        self.near(m["pre_val"], 0.8, 0.02, what="value before")
        # with no smallest magnitude asked, the noise's own segments are events too: of the noise's size
        self.assertLess(np.nanmax(m["magnitude"][~LEFT]), 0.03)
        self.nothing(self.maps("landtrendr", once(yearly_loss), MIN_MAGNITUDE=0.1)["yod"], share=1)

    def test_recovery(self):
        m = self.maps("recovery", once(yearly_loss))
        self.near(m["yod"], LOSS, 1)
        # 80% of 0.8 is 0.64: (0.64 - 0.3) / 0.03 = 11.3 years; five years regain 0.15 of the 0.5 lost
        self.near(m["y2r"], 11.3, 1)
        self.near(m["ari"], 5 * REGROWTH, 0.02)
        self.near(m["rri"], 5 * REGROWTH / DROP, 0.05)

    def test_agreement(self):
        maps = []
        for k, (left, right) in enumerate(((2012, 2005), (2012, 2010), (2013, 2015))):
            maps.append(write(self.dir / f"map{k}.tif", np.where(LEFT, left, right).astype("f4")))
        m = self.maps("agreement", None, MAPS=maps, TOLERANCE=1)
        self.near(m["n_agree"], 3, 0)
        self.near(m["yod"], 2012, 0.5)
        self.near(m["n_detected"], 3, 0, ~LEFT)
        self.assertTrue((np.nan_to_num(m["n_agree"][~LEFT]) <= 1).all())

    def test_trends(self):
        for tool in ("mann_kendall", "ar_trend"):
            m = self.maps(tool, once(yearly_trend))
            self.near(m["slope"], SLOPE, 0.0015, what=tool)
            self.near(m["slope"], 0, 0.0015, ~LEFT, 0.95, tool)
            # (Hamed and Rao's variance is negative in 2% of these pixels: empty, as in pymannkendall)
            self.near(m["p"], 0, 0.001, share=0.97, what=tool)
            self.nothing(m["sig_slope"], share=0.85, what=tool)    # (5% of false alarms are the test's own)
        self.near(self.maps("mann_kendall", once(yearly_trend))["trend"], 1, 0, share=0.97)

    def test_linear_trend(self):
        m = self.maps("linear_trend", once(yearly_trend))
        self.near(m["t_slope"], SLOPE, 0.001)
        self.near(m["t_offset"], 0.4, 0.02)
        self.near(m["t_sig"], 1, 0)
        self.assertTrue((m["t_rsq"][LEFT] > 0.95).all())

    def test_cat(self):
        m = self.maps("cat", once(yearly_loss))
        self.near(m["c_change_time"], LOSS, 1)
        # the greatest loss between two years, and the regrowth from the change on
        self.near(m["c_change"], DROP, 0.03)
        self.near(m["c_after_slope"], REGROWTH, 0.004)

    def test_standardize(self):
        series = self.maps("standardize", once(yearly_trend))["series"]
        self.assertEqual(series.shape[0], 25)
        raw = np.array([base.read(f) for f in base.files(once(yearly_trend))], "f8")
        wanted = (raw - raw.mean(0)) / raw.std(0, ddof=1)
        self.near(series, wanted, 0.03, np.ones_like(LEFT))

    def test_hotspots(self):
        def hot(folder):
            rng = np.random.default_rng(8)
            for year in range(2005, 2020):
                v = rng.normal(0, 1, LEFT.shape)
                v[6:14, 4:12] += 6
                write(folder / f"loss_{year}-07-01.tif", v.astype("f4"))

        m = self.maps("hotspots", once(hot))
        core = np.zeros_like(LEFT)
        core[7:13, 5:11] = True
        self.near(m["n_hot"], 15, 0, core)
        self.assertTrue(np.isin(m["pattern"][core], [4, 5, 6]).all())    # persistent, intensifying or diminishing
        self.nothing(m["n_hot"], LEFT[:, ::-1] & ~core, 0.8)


class TestSeasons(Answers):
    """Dense series with a season."""

    def test_bfast(self):
        for tool, more in (("bfast", {}), ("bfast_lite", {}), ("bfast_monitor", {"MONITOR_START": 2019.0})):
            m = self.maps(tool, once(sixteen_days), **more)
            # (the monitor's test is at 5%: that many pixels may break before)
            self.near(m["break_date"], decimal(BREAK), 0.12, share=0.9 if tool == "bfast_monitor" else 0.98, what=tool)
            self.near(m["magnitude"], -0.3, 0.08, share=0.95, what=tool)
            none = m.get("n_trend_breaks", m.get("n_breaks", m.get("has_break")))
            # (R's bfastmonitor finds as many false breaks in this very data: 32%, the same pixels but 1 in 100)
            self.nothing(none, share=0.6 if tool == "bfast_monitor" else 0.9, what=tool)

    def test_beast(self):
        m = self.maps("beast", once(sixteen_days))
        self.near(m["cp_date"], decimal(BREAK), 0.1)
        self.near(m["cp_abrupt"], -0.3, 0.06, share=0.95)
        self.assertTrue((m["cp_prob"][LEFT] > 0.9).all())

    def test_ewmacd(self):
        m = self.maps("ewmacd", once(noisy_index), TRAIN_END=2018, PERSISTENCE=7)
        self.near(m["break_date"], decimal(BREAK), 0.15, share=0.95)
        self.assertTrue((m["severity"][LEFT] < 0).all())
        self.nothing(m["break_date"], share=0.95)

    def test_phenology(self):
        m = self.maps("phenology", once(two_seasons), METHOD="trs5")
        self.near(m["pos"], 196, 8, share=0.98)
        # half of a cosine's rise and fall: a quarter of a year either side of the peak
        self.near(m["sos"], 196 - 91, 10, share=0.98)
        self.near(m["eos"], 196 + 91, 10, share=0.98)
        self.near(m["peak"], 0.8, 0.03)
        self.near(m["amplitude"], 0.6, 0.05)

    def test_polar_metrics(self):
        def monthly(folder):
            # a regular step of 16 days over four years, one season a year
            for k in range(23 * 4):
                d = dt.date(2016, 1, 1) + dt.timedelta(16 * k)
                write(folder / f"evi_{d}.tif", np.full(LEFT.shape, 0.5 + 0.3 * season(d), "f4"))

        m = self.maps("polar_metrics", once(monthly), METRICS=["DPS", "VPS", "DSS", "DES"])
        middle = slice(1, 3)    # (the first and the last year may be cut)
        self.near(m["p_VPS"][middle], 0.8, 0.02)
        # days since 1 January, the peak on day 196 of the year
        self.near(m["p_DPS"][middle] % 365, 196, 17)
        self.assertTrue((m["p_DSS"][middle] < m["p_DES"][middle]).all())

    def test_statistics(self):
        folder = once(sixteen_days)
        raw = np.array([base.read(f) for f in base.files(folder)], "f8")
        m = self.maps("temporal_metrics", folder, METRICS=["min", "median", "p90", "mean", "std", "count"])
        every = np.ones_like(LEFT)
        for name, wanted in (("min", raw.min(0)), ("median", np.median(raw, 0)), ("p90", np.percentile(raw, 90, 0)),
                             ("mean", raw.mean(0)), ("std", raw.std(0, ddof=1)), ("count", len(raw))):
            self.near(m[f"m_{name}"], wanted, 0.002, every, what=name)
        m = self.maps("fold", folder, METRICS=["mean"], BY="year")
        years = np.array([d.year for d in DAYS])
        wanted = np.array([raw[years == y].mean(0) for y in sorted(set(years))])
        self.near(m["f_mean"], wanted, 1e-4, every)
        m = self.maps("clear_observations", folder, MONTHS=12, STATISTICS=["count", "max"])
        self.near(m["o_max"][1:7], 16, 0, every)
        self.near(m["o_count"][1:7], 23, 1, every)

    def test_interpolate(self):
        def gaps(folder):
            for k in range(69):
                d = DAYS[0] + dt.timedelta(16 * k)
                if k % 4 != 2:
                    write(folder / f"evi_{d}.tif", np.full(LEFT.shape, 0.6 + 0.2 * season(d), "f4"))

        for method, within in (("linear", 0.01), ("rbf", 0.02), ("harmonic", 0.01)):
            series = self.maps("interpolate", once(gaps), METHOD=method, STEP=16)["series"]
            wanted = np.array([0.6 + 0.2 * season(DAYS[0] + dt.timedelta(16 * k)) for k in range(len(series))])
            self.assertIn(len(series), (68, 69))    # (as FORCE's, the grid may stop short of the last date)
            self.near(series, wanted[:, None, None], within, np.ones_like(LEFT), what=method)

    def test_eof(self):
        m = self.maps("eof", once(sixteen_days), MAPS=2)
        first = m["eof_1"]
        # the break is the only signal beside the season, which is taken out: the first mode is the left half
        self.assertGreater(abs(first[LEFT].mean()), 20 * abs(first[~LEFT]).mean())

    def test_lagged_correlation(self):
        months = [dt.date(2010 + k // 12, k % 12 + 1, 15) for k in range(120)]
        rain = np.random.default_rng(9).normal(0, 1, 120)

        def answering(folder):
            rng = np.random.default_rng(10)
            for k, d in enumerate(months):
                late = rain[k - 2] if k >= 2 else 0
                v = np.where(LEFT, 0.8 * late, 0) + rng.normal(0, 0.2, LEFT.shape)
                write(folder / f"evi_{d}.tif", v.astype("f4"))

        def drivers(folder):
            for k, d in enumerate(months):
                write(folder / f"rain_{d}.tif", np.full(LEFT.shape, rain[k], "f4"))

        m = self.maps("lagged_correlation", once(answering), Y_FOLDER=once(drivers), LAGS=4)
        self.near(m["best_lag"], 2, 0)
        self.assertTrue((m["best_r"][LEFT] > 0.9).all())
        self.near(m["significant"], 1, 0) if np.nanmax(m["significant"]) == 1 else self.near(m["significant"], 2, 0)
        table = self.dir / "rain.csv"
        with open(table, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([("date", "rain"), *((d.isoformat(), v) for d, v in zip(months, rain))])
        m = self.maps("lagged_correlation", once(answering), Y_MODE="file", Y_FILE=str(table), LAGS=4)
        self.near(m["best_lag"], 2, 0, what="csv")

    def test_clusters(self):
        for tool, more in (("kmeans", {"K": 2}), ("som", {"X": 2, "Y": 1})):
            got = self.maps(tool, once(two_seasons), **more)["cluster"]
            left, right = set(got[LEFT]), set(got[~LEFT])
            self.assertEqual((len(left), len(right)), (1, 1), tool)
            self.assertNotEqual(left, right, tool)

    def test_twdtw(self):
        layer = places([(3, 3, "summer"), (5, 12, "summer"), (20, 4, "early"), (18, 15, "early")])
        m = self.maps("twdtw", once(two_seasons), SAMPLES=layer, SAMPLES_FIELD="kind")
        got = m["class"]
        self.assertEqual((set(got[LEFT]), set(got[~LEFT])), ({1.0}, {2.0}))
        self.assertTrue((m["margin"] > 0).all())


def places(points):
    """A memory layer of points at the centres of pixels, (column, row, class)."""
    saved, base.PLACES = base.PLACES, points
    try:
        return base.places()
    finally:
        base.PLACES = saved


class TestBands(Answers):
    """Several bands a date."""

    def test_ccdc(self):
        m = self.maps("ccdc", once(reflectance))
        self.near(m["first_break"], decimal(CLEARED), 0.06)
        self.near(m["n_breaks"], 1, 0)
        self.nothing(m["n_breaks"])

        def ndvi(v):
            return (v["nir"] - v["red"]) / (v["nir"] + v["red"])

        self.near(m["ndvi_change"], ndvi(AFTER) - ndvi(BEFORE), 0.04)

    def test_sccd(self):
        m = self.maps("sccd", once(reflectance))
        self.near(m["first_break"], decimal(CLEARED), 0.06)
        self.nothing(m["n_breaks"])

    def test_ccdc_synthetic(self):
        day = dt.date(2018, 7, 15)
        m = self.maps("ccdc_synthetic", once(reflectance), DATE=day.isoformat())
        for band in BEFORE:
            wanted = np.where(LEFT, AFTER[band], BEFORE[band]) * (1 + 0.05 * season(day))
            self.near(m[band], wanted, 40, np.ones_like(LEFT), 0.99, band)

    def test_coded(self):
        m = self.maps("coded", once(reflectance), MONITOR_START=2016.0)
        self.near(m["first_change"], decimal(CLEARED), 0.12)
        self.nothing(m["n_events"])

    def test_ndfi(self):
        m = self.maps("ndfi", once(reflectance))
        dates = np.array(LANDSAT)
        series = m["ndfi"]
        self.assertEqual(series.shape[0], len(dates))
        self.assertTrue((series[dates < CLEARED] > 0.5).all())
        self.assertTrue((series[dates >= CLEARED][:, LEFT] < 0).all())
        self.near(m["n_obs"], len(dates), 0, np.ones_like(LEFT))

    def test_tasseled_cap(self):
        m = self.maps("tasseled_cap", once(reflectance))
        # Crist (1985), reflectance factors: blue, green, red, NIR, SWIR1, SWIR2
        weights = {"brightness": (0.2043, 0.4158, 0.5524, 0.5741, 0.3124, 0.2303),
                   "greenness": (-0.1603, -0.2819, -0.4934, 0.7940, -0.0002, -0.1446),
                   "wetness": (0.0315, 0.2021, 0.3102, 0.1594, -0.6806, -0.6109)}
        raw = np.array([base.read(f)[:6] for f in base.files(once(reflectance))], "f8")
        for name, w in weights.items():
            self.near(m[f"tc_{name}"], np.tensordot(w, raw, axes=(0, 1)), 2, np.ones_like(LEFT), what=name)

    def test_tmask(self):
        m = self.maps("tmask", once(clouds))
        planted = sum(k in CLOUDY for k in range(92))
        self.near(m["n_flagged"], planted, 1, np.ones_like(LEFT), 0.95)
        self.assertTrue(np.isnan(m["series"][sorted(k for k in CLOUDY if k < 92)]).mean() > 0.98)

    def test_unmix(self):
        layer = places([(0, 1, "forest"), (0, 5, "forest"), (COLS - 1, 1, "soil"), (COLS - 1, 5, "soil"),
                        (1, ROWS - 1, "water"), (4, ROWS - 1, "water")])
        m = self.maps("unmix", once(mixtures), SAMPLES=layer, SAMPLES_FIELD="kind")
        for k, wanted in enumerate(shares()):
            self.near(m[f"mean_{k + 1}"], wanted, 0.01, np.ones_like(LEFT), what=k)
        self.assertLess(np.nanmax(m["rmse"]), 0.001)

    def test_unmix_spectrum(self):
        nm = list(range(450, 2450, 100))
        a, b = np.linspace(0.02, 0.3, len(nm)), 0.4 - 0.3 * np.linspace(0, 1, len(nm)) ** 2
        share = np.linspace(0, 1, COLS)[None, :] * np.ones((ROWS, 1))
        scene = write(self.dir / "scene" / "scene_2020-07-01.tif",
                      np.array([share * x + (1 - share) * y for x, y in zip(a, b)]).astype("f4"),
                      [f"b{n}" for n in nm], nm=nm)
        layer = places([(0, 1, "b"), (0, 9, "b"), (COLS - 1, 1, "a"), (COLS - 1, 9, "a")])
        m = self.maps("unmix_spectrum", None, SERIES=[scene], SAMPLES=layer, SAMPLES_FIELD="kind")
        self.near(m["fraction_1"], 1 - share, 0.01, np.ones_like(LEFT))
        self.near(m["fraction_2"], share, 0.01, np.ones_like(LEFT))

    def test_cva_says_when_no_pixel_is_clear_at_both_dates(self):
        for k, d in enumerate(("2020-07-01", "2021-07-01")):
            bands = [np.full(LEFT.shape, v) for v in BEFORE.values()]
            write(self.dir / "halves" / f"LC08_{d}.tif", np.array([*bands, np.where(LEFT == (k == 0), 4, 0)]).astype("i2"),
                  [*BEFORE, "Fmask"], gdal.GDT_Int16)
        with self.assertRaises(base.QgsProcessingException) as e:
            self.maps("cva", str(self.dir / "halves"))
        self.assertIn("0 of the pixels sampled are clear at both dates", str(e.exception))

    def test_cva_and_imad(self):
        m = self.maps("cva", once(reflectance), BEFORE="2016-07-01", AFTER="2018-07-01")
        wanted = np.linalg.norm([(AFTER[n] - BEFORE[n]) * 1.05 for n in BEFORE])
        self.near(m["magnitude"], wanted, 0.05 * wanted)
        self.assertEqual(len(set(m["change"][LEFT])), 1)
        self.assertFalse(set(m["change"][LEFT]) & set(m["change"][~LEFT]))
        self.assertGreater(m["magnitude"][LEFT].min(), 5 * m["magnitude"][~LEFT].max())

        # a change in a tenth of the scene, which the canonical variates take as the exception
        def scene(folder):
            rng = np.random.default_rng(11)
            texture = rng.normal(0, 1, (6, 60, 60)) * 200
            for k, year in enumerate((2019, 2020)):
                bands = np.array([*BEFORE.values()], float)[:, None, None] + texture + rng.normal(0, 10, (6, 60, 60))
                if k:
                    bands = bands * 1.2 + 100    # (another gain and offset, which iMAD does not take for a change)
                    bands[:, 5:20, 5:29] = np.array([*AFTER.values()], float)[:, None, None] + rng.normal(
                        0, 200, (6, 15, 24))
                write(folder / f"LC08_{year}-07-01.tif", bands.round().astype("i2"), [*BEFORE], gdal.GDT_Int16)

        m = self.maps("imad", once(scene))
        changed = np.zeros((60, 60), bool)
        changed[5:20, 5:29] = True
        self.assertGreater(np.median(m["chi2"][changed]), 20 * np.median(m["chi2"][~changed]))
        self.assertLess(np.median(m["p_nochange"][changed]), 1e-6)
        # (the variance weighted by the probability itself: nothing changed gives a median of 0.058, not of 0.5)
        self.assertGreater(np.median(m["p_nochange"][~changed]), 0.05)

    def test_radcal(self):
        def gains(folder):
            rng = np.random.default_rng(12)
            scene = [rng.uniform(v * 0.5, v * 1.5, (60, 60)) for v in BEFORE.values()]
            for k in range(3):
                bands = [b * (1 + 0.1 * k) + 80 * k + rng.normal(0, 3, (60, 60)) for b in scene]
                write(folder / f"LC08_{dt.date(2020, 1, 1) + dt.timedelta(32 * k)}.tif",
                      np.array(bands).round().astype("i2"), [*BEFORE], gdal.GDT_Int16)

        self.maps("radcal", once(gains), THRESHOLD=0.5)
        made = [self.array(f) for f in base.files(self.folder / "normalized")]
        first = base.read(base.files(once(gains))[0]).astype("f8")
        self.assertEqual(len(made), 3)
        for k, v in enumerate(made):    # every date in the first one's units
            self.near(v[:6], first, 25, np.ones((60, 60), bool), 0.98, k)

    def test_mnf(self):
        def noisy(folder):
            rng = np.random.default_rng(13)
            y, x = np.mgrid[0:64, 0:64] / 64
            smooth = np.sin(4 * x) * np.cos(3 * y)
            weights = np.array([1, 2, -1, 3, 0.5, -2])
            v = 2000 + 300 * weights[:, None, None] * smooth + rng.normal(0, 150, (6, 64, 64))
            write(folder / "LC08_2020-07-01.tif", v.round().astype("i2"), [*BEFORE], gdal.GDT_Int16)
            np.save(folder / "smooth.npy", smooth)

        folder = once(noisy)
        m = self.maps("mnf", folder, OUTPUT="components")
        smooth = np.load(f"{folder}/smooth.npy")
        first = abs(np.corrcoef(m["mnf_1"].ravel(), smooth.ravel())[0, 1])
        self.assertGreater(first, 0.95)
        self.assertLess(abs(np.corrcoef(m["mnf_2"].ravel(), smooth.ravel())[0, 1]), 0.2)

    def test_omnibus(self):
        m = self.maps("omnibus", once(backscatter))
        # between the tenth and the eleventh date
        first, last = decimal(RADAR[9]), decimal(RADAR[10])
        v = m["greatest_change"][LEFT]
        self.assertGreater(np.mean((v >= first - 0.01) & (v <= last + 0.01)), 0.9)
        self.nothing(m["n_changes"], share=0.9)


class TestSpace(Answers):
    """What reads the neighbours, the relief or the grid."""

    def test_snic(self):
        m = self.maps("snic", once(two_seasons), SPACING=6)
        left, right = set(m["labels"][LEFT]), set(m["labels"][~LEFT])
        self.assertFalse(left & right)    # no segment across the border of the two covers
        self.assertGreater(len(left), 1)
        self.assertEqual(m["mean"].shape[0], 69)

    def test_texture(self):
        def grain(folder):
            v = np.full(LEFT.shape, 0.5)
            v[LEFT] += 0.3 * ((np.add.outer(np.arange(ROWS), np.arange(COLS)) % 2) * 2 - 1)[LEFT]
            write(folder / "ndvi_2020-07-01.tif", v.astype("f4"))

        m = self.maps("texture", once(grain), WINDOW=3)
        self.near(m["std"], 0, 1e-6, OUTER)
        self.near(m["std"], 0.3, 0.03, INNER)
        self.near(m["homogeneity"], 1, 1e-6, OUTER)
        self.assertTrue((m["contrast"][INNER] > 100).all())
        self.near(m["contrast"], 0, 1e-6, OUTER)

    def test_postproc(self):
        def salted(folder):
            for k in range(6):
                v = np.where(LEFT, 1, 2).astype("i2")
                v[5, 5 + k] = 2    # a pixel alone, another each year
                v[10:12, 18] = 1 if k == 3 else 2
                write(folder / f"class_{2000 + k}-07-01.tif", v, ["class"], gdal.GDT_Int16)

        got = self.maps("postproc", once(salted))["classes"]
        self.near(got, np.where(LEFT, 1, 2), 0, np.ones_like(LEFT))

    def test_nbar(self):
        def sun(folder, view, name):
            for k in range(3):
                values = (*BEFORE.values(), 30, 135, view, 100)
                write(folder / f"LC08_{dt.date(2020, 1, 1) + dt.timedelta(16 * k)}.tif",
                      np.array([np.full(LEFT.shape, v) for v in values]).astype("i2"),
                      [*BEFORE, "sza", "saa", "vza", "vaa"], gdal.GDT_Int16)
            return str(folder)

        nadir = self.maps("nbar", sun(self.dir / "nadir", 0, "a"), CFACTOR=True)
        for name, v in nadir.items():    # seen from the nadir, under the scene's own sun: nothing to change
            if name.startswith("cfactor"):
                self.near(v, 1, 1e-4, np.ones_like(LEFT), what=name)
        oblique = self.maps("nbar", sun(self.dir / "oblique", 12, "b"), CFACTOR=True)
        factors = np.array([v for k, v in oblique.items() if k.startswith("cfactor")])
        self.assertTrue((abs(factors - 1) > 0.003).all() and (abs(factors - 1) < 0.15).all())

    def test_topocorr(self):
        rng = np.random.default_rng(14)
        n, cell = 80, base.CELL
        y, x = np.mgrid[0:n, 0:n]
        height = 800 + 150 * np.sin(x / 8) + 120 * np.cos(y / 9)
        dem = write(self.dir / "dem" / "dem.tif", height.astype("f4"))
        gy, gx = np.gradient(height, cell)
        slope = np.arctan(np.hypot(gx, gy))
        aspect = np.arctan2(-gx, gy)    # (from the north, clockwise; the rows go south)
        zenith, azimuth = np.radians(40), np.radians(60)
        light = np.cos(zenith) * np.cos(slope) + np.sin(zenith) * np.sin(slope) * np.cos(azimuth - aspect)
        folder = self.dir / "relief"
        for k in range(2):
            bands = [v * (0.3 + 0.7 * light / np.cos(zenith)) + rng.normal(0, 5, (n, n)) for v in BEFORE.values()]
            write(folder / f"LC08_{dt.date(2020, 1, 1) + dt.timedelta(16 * k)}.tif", np.array(bands).round().astype("i2"),
                  [*BEFORE], gdal.GDT_Int16)
        self.maps("topocorr", str(folder), DEM_SOURCE="file", DEM=dem, SUN="fixed", SUN_ZENITH=40.0, SUN_AZIMUTH=60.0,
                  METHOD="c")
        made = self.array(base.files(self.folder / "series")[0])
        raw = base.read(base.files(folder)[0])
        inside = (slice(3, -3), slice(3, -3))
        for k in range(6):
            before = np.corrcoef(raw[k][inside].ravel(), light[inside].ravel())[0, 1]
            after = np.corrcoef(made[k][inside].ravel(), light[inside].ravel())[0, 1]
            self.assertGreater(before, 0.9)
            self.assertLess(abs(after), 0.15, f"band {k + 1}")

    def test_coregister(self):
        # a scene of all scales (1/f), made four times finer: moved there, then averaged as a sensor does
        rng = np.random.default_rng(15)
        n, fine = 160, 640
        fy, fx = np.meshgrid(np.fft.fftfreq(fine), np.fft.fftfreq(fine), indexing="ij")
        f = np.hypot(fy, fx)
        f[0, 0] = 1
        scene = np.real(np.fft.ifft2(np.fft.fft2(rng.normal(0, 1, (fine, fine))) / f ** 1.2))
        scene /= scene.std()
        planted = [(0, 0), (1.5, 0), (0, -2.0), (-1.0, 0.75)]    # pixels to the east and to the south
        folder = self.dir / "moved"
        for k, (dx, dy) in enumerate(planted):
            v = np.roll(scene, (int(dy * 4), int(dx * 4)), (0, 1)).reshape(n, 4, n, 4).mean((1, 3))
            bands = [b * (1 + 0.15 * v) + rng.normal(0, 5, (n, n)) for b in BEFORE.values()]
            write(folder / f"LC08_{dt.date(2020, 1, 1) + dt.timedelta(16 * k)}.tif", np.array(bands).round().astype("i2"),
                  [*BEFORE], gdal.GDT_Int16)
        self.maps("coregister", str(folder), REF_DATE=1, WINDOW_SIZE=128)
        made = [self.array(f)[3] for f in sorted(str(p) for p in (self.folder / "series").iterdir())]
        self.assertEqual(len(made), 4)
        with open(self.folder / "shifts.csv", encoding="utf-8") as table:
            found = [(float(row["x_shift_px"]), float(row["y_shift_px"])) for row in csv.DictReader(table)]
        for (dx, dy), (x, y) in zip(planted, found):    # (what brings the date back)
            self.assertLess(abs(x + dx) + abs(y + dy), 0.3, (planted, found))
        inside = (slice(10, -10), slice(10, -10))
        for k in range(1, 4):
            moved = base.read(base.files(folder)[k])[3].astype("f8")
            before = np.corrcoef(moved[inside].ravel(), made[0][inside].ravel())[0, 1]
            after = np.corrcoef(made[k][inside].ravel(), made[0][inside].ravel())[0, 1]
            self.assertLess(before, 0.97)
            self.assertGreater(after, 0.98, f"date {k + 1}: moved by {planted[k]}")

    def test_improphe(self):
        n = 80
        rng = np.random.default_rng(16)
        # fields of 20 pixels across the coarse ones of 8: some of these are of one cover, those at the edges mixed
        cover = np.add.outer((np.arange(n) + 4) // 20, (np.arange(n) + 4) // 20) % 2 == 1
        fine, coarse = self.dir / "fine", self.dir / "coarse"
        for k in range(4):
            d = dt.date(2020, 2, 1) + dt.timedelta(90 * k)
            bands = [np.where(cover, AFTER[b], BEFORE[b]) + rng.normal(0, 20, (n, n)) for b in BEFORE]
            write(fine / f"S2_{d}.tif", np.array(bands).round().astype("i2"), [*BEFORE], gdal.GDT_Int16)
        truth = np.where(cover, 200.0, 100.0)
        blocks = truth.reshape(n // 8, 8, n // 8, 8).mean((1, 3))    # (pixels of 240 m of a field of 30 m)
        write(coarse / "field_2020-07-01.tif", np.kron(blocks, np.ones((8, 8))).astype("f4"))
        got = self.maps("improphe", str(fine), COARSE_FOLDER=str(coarse), KERNEL_SIZE=600.0, TEXTURE_SIZE=240.0,
                        BY="year")
        sharp = got["improphe"]
        ds = np.kron(blocks, np.ones((8, 8)))
        inside = (slice(8, -8), slice(8, -8))
        error = np.sqrt(np.nanmean((sharp - truth)[inside] ** 2)), np.sqrt(np.mean((ds - truth)[inside] ** 2))
        self.assertLess(error[0], 0.8 * error[1])
        self.assertGreater(np.corrcoef(sharp[inside].ravel(), truth[inside].ravel())[0, 1], 0.9)
        base.Path(coarse / "field_2020-07-01.tif").rename(coarse / "field_2009-07-01.tif")
        self.raises("2009", "improphe", {"SERIES_FOLDER": str(fine), "COARSE_FOLDER": str(coarse), "BY": "year",
                                         "OUTPUT_IMPROPHE": str(self.dir / "none.tif")})

    def test_spectral_adjust(self):
        m = self.maps("spectral_adjust", once(reflectance))
        # Landsat's bands moved to Sentinel-2A's, a few per cent away: every band near its own value
        for name, band in (("green", "green"), ("red", "red"), ("swir16", "swir1"), ("swir22", "swir2")):
            v = m[name][:4]
            self.near(v, BEFORE[band] * 1.05, 0.15 * BEFORE[band] + 60, np.ones_like(LEFT), 0.95, name)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0], *sys.argv[1:]], verbosity=2)
