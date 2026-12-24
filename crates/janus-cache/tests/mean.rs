//! The overview of a radar series: each pixel the mean of its cell on the linear power, checked against that
//! definition computed here in f64, by each way of building it (the first date read by every worker, one worker, one
//! read for both caches), from its cache file, and from files with GDAL overviews (a few samples a cell).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use gdal::raster::{Buffer, RasterCreationOptions};
use gdal::{DriverManager, Metadata};
use janus_cache::{FullResCache, JobPool, Overview, OverviewOptions};
use janus_cube::{BandSelection, CubeInfo, CubeReader, open_cube};

// sizes that the overview does not divide
const W: usize = 700;
const H: usize = 650;
const DATES: usize = 3;
const NODATA: f32 = -9999.0;

/// GDAL's drivers registered once: the tests run at once and their plugins do not take a race.
fn register() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(DriverManager::register_all);
}

/// The stored value of a band's pixel: speckle-like powers with some no data and zeros, a block with no data at all;
/// `db`: the same in decibels (the zeros: 0 dB).
fn value(i: usize, d: usize, b: usize, db: bool) -> f32 {
    let (x, y) = (i % W, i / W);
    if (x < 40 && y < 40) || i % 131 == d {
        return NODATA;
    }
    if i % 97 == d {
        return 0.0;
    }
    let r = ((i * 7919 + d * 104729 + b * 31) % 10007) as f32 / 10007.0;
    let v = -(1.0 - r).ln() * 0.05 * (b + 1) as f32 + 1e-4;
    if db { 10.0 * v.log10() } else { v }
}

/// A series of two radar bands, linear or in decibels, in strips of one row (or with GDAL overviews).
fn series(dir: &Path, db: bool, overviews: bool) -> Vec<String> {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    let opts = RasterCreationOptions::from_iter(["BLOCKYSIZE=1", "COMPRESS=LZW"]);
    let drv = DriverManager::get_driver_by_name("GTiff").unwrap();
    (0..DATES)
        .map(|d| {
            let f = dir.join(format!("s1_{}0101.tif", 2000 + d));
            let mut ds = drv.create_with_band_type_with_options::<f32, _>(&f, W, H, 2, &opts).unwrap();
            ds.set_geo_transform(&[500000.0, 30.0, 0.0, 8900000.0, 0.0, -30.0]).unwrap();
            for (b, name) in ["VV", "VH"].iter().enumerate() {
                let v: Vec<f32> = (0..W * H).map(|i| value(i, d, b, db)).collect();
                let mut rb = ds.rasterband(b + 1).unwrap();
                rb.set_description(name).unwrap();
                rb.set_no_data_value(Some(f64::from(NODATA))).unwrap();
                rb.write((0, 0), (W, H), &mut Buffer::new((W, H), v)).unwrap();
            }
            if overviews {
                ds.build_overviews("NEAREST", &[2, 4], &[]).unwrap();
            }
            f.to_string_lossy().to_string()
        })
        .collect()
}

fn open(files: &[String]) -> Arc<CubeInfo> {
    let info = Arc::new(open_cube(files, &BandSelection::default()).unwrap());
    assert!(info.power_db(), "seen as a radar power in decibels");
    info
}

/// An overview of about 1/`side` of the source a side.
fn options(dir: &Path, side: usize, full_res: Option<Arc<FullResCache>>) -> OverviewOptions {
    let budget = (W * H / (side * side) * 4 * (DATES + 8)) as i64;
    OverviewOptions { budget_bytes: budget, max_texture: 16384, cache_dir: dir.into(), cache_budget: 0, full_res }
}

fn wait(what: &str, done: impl Fn() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(start.elapsed() < Duration::from_secs(60), "{what} never done");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// The definition: 10 log10(mean(10^(v / 10))) over the finite values, NaN without any.
fn power_mean(values: impl Iterator<Item = f64>) -> f64 {
    let (mut s, mut n) = (0.0, 0);
    for v in values.filter(|v| v.is_finite()) {
        s += 10f64.powf(v / 10.0);
        n += 1;
    }
    if n == 0 { f64::NAN } else { 10.0 * (s / f64::from(n)).log10() }
}

/// Date d of the shown band (VV) in decibels, from the file through GDAL alone.
fn source_db(file: &str, db: bool) -> Vec<f64> {
    let ds = gdal::Dataset::open(file).unwrap();
    let v = ds.rasterband(1).unwrap().read_as::<f32>((0, 0), (W, H), (W, H), None).unwrap();
    v.data()
        .iter()
        .map(|&v| {
            if v == NODATA {
                f64::NAN
            } else if db {
                f64::from(v)
            } else {
                10.0 * f64::from(v).log10()
            }
        })
        .collect()
}

fn close(got: f32, want: f64) -> bool {
    if want.is_nan() { got.is_nan() } else { (f64::from(got) - want).abs() < 1e-4 }
}

fn check(ov: &Overview, files: &[String], db: bool) {
    assert!(ov.averaged());
    assert_eq!(ov.failed(), 0);
    assert!(!W.is_multiple_of(ov.w) && !H.is_multiple_of(ov.h), "uneven cells: {} x {}", ov.w, ov.h);
    let cell = |j: usize, n: usize, s: usize| j * s / n..(j + 1) * s / n;
    for (t, file) in files.iter().enumerate() {
        let src = source_db(file, db);
        let got = ov.layer(t).unwrap();
        let mut empty = 0;
        for j in 0..ov.h {
            for i in 0..ov.w {
                let want = power_mean(
                    cell(j, ov.h, H).flat_map(|y| cell(i, ov.w, W).map(move |x| (x, y))).map(|(x, y)| src[y * W + x]),
                );
                empty += usize::from(want.is_nan());
                let g = got[j * ov.w + i];
                assert!(close(g, want), "date {t}, pixel {i}, {j}: {g} instead of {want}");
            }
        }
        assert!(empty > 0, "cells without any value");
    }
}

fn dir(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("{name}_{}", std::process::id()))
}

#[test]
fn cell_means_by_every_way_of_building() {
    register();
    for db in [false, true] {
        let d = dir(if db { "janus_mean_db" } else { "janus_mean_linear" });
        let files = series(&d.join("in"), db, false);
        let info = open(&files);

        // the first date read by every worker, the others by one each
        let cache = d.join("cache");
        let pool = JobPool::new(3, "test", None);
        let ov = Overview::start(info.clone(), &options(&cache, 3, None), &pool, || {});
        wait("the overview", || ov.complete());
        check(&ov, &files, db);
        // its cache file, read back
        let path = ov.cache_path().to_path_buf();
        drop(ov);
        let ov = Overview::start(info.clone(), &options(&cache, 3, None), &pool, || {});
        wait("the overview from its cache", || ov.complete());
        assert!(ov.from_cache() && ov.cache_path() == path);
        check(&ov, &files, db);
        drop(ov);

        // one worker: every date in one read
        let one = JobPool::new(1, "test", None);
        let ov = Overview::start(info.clone(), &options(&d.join("one"), 3, None), &one, || {});
        wait("the overview of one worker", || ov.complete());
        check(&ov, &files, db);
        drop(ov);

        // one read for both caches (HDD): cells straddle the bands the threads read
        let cache = d.join("both");
        let full = FullResCache::new(info.clone(), cache.clone());
        assert!(full.start(3, 0));
        assert!(full.integrates());
        let ov = Overview::start(info.clone(), &options(&cache, 3, Some(full.clone())), &one, || {});
        wait("the overview", || ov.complete());
        wait("the full-resolution cache", || full.complete());
        assert_eq!(full.dates_with_overview(), DATES);
        check(&ov, &files, db);
        drop((ov, one, full, pool));
        let _ = std::fs::remove_dir_all(&d);
    }
}

/// A cache of sampled pixels, made before the series was averaged, is not taken for it.
#[test]
fn a_cache_of_sampled_pixels_is_not_reused() {
    register();
    let d = dir("janus_mean_key");
    let files = series(&d.join("in"), false, false);
    let info = open(&files);
    let pool = JobPool::new(2, "test", None);
    // the same files and size opened as they are (the band chosen): the same key but for the averaging
    let sel = BandSelection { chosen: true, ..Default::default() };
    let plain = Arc::new(open_cube(&files, &sel).unwrap());
    assert!(!plain.power_db());
    let cache = d.join("cache");
    let sampled = Overview::start(plain, &options(&cache, 3, None), &pool, || {});
    wait("the sampled overview", || sampled.complete());
    assert!(!sampled.averaged());
    let ov = Overview::start(info, &options(&cache, 3, None), &pool, || {});
    wait("the overview", || ov.complete());
    assert!(!ov.from_cache() && ov.cache_path() != sampled.cache_path());
    check(&ov, &files, false);
    drop((ov, sampled, pool));
    let _ = std::fs::remove_dir_all(&d);
}

/// Files with GDAL overviews: 4 samples a cell side, as GDAL reads them, rather than every pixel.
#[test]
fn files_with_overviews_are_sampled_within_each_cell() {
    register();
    const K: usize = 4;
    let d = dir("janus_mean_overviews");
    let files = series(&d.join("in"), false, true);
    let info = open(&files);
    let pool = JobPool::new(3, "test", None);
    let ov = Overview::start(info.clone(), &options(&d.join("cache"), 6, None), &pool, || {});
    wait("the overview", || ov.complete());
    assert!(ov.averaged() && ov.factor > 4.0 && ov.w * K < W);
    let mut r = CubeReader::new(info);
    let mut samples = vec![0f32; ov.w * K * ov.h * K];
    for t in 0..DATES {
        assert!(r.read_window(t, (0, 0, W, H), &mut samples, (ov.w * K, ov.h * K)));
        let got = ov.layer(t).unwrap();
        for j in 0..ov.h {
            for i in 0..ov.w {
                let want = power_mean(
                    (j * K..(j + 1) * K)
                        .flat_map(|y| (i * K..(i + 1) * K).map(move |x| (x, y)))
                        .map(|(x, y)| f64::from(samples[y * ov.w * K + x])),
                );
                let g = got[j * ov.w + i];
                assert!(close(g, want), "date {t}, pixel {i}, {j}: {g} instead of {want}");
            }
        }
    }
    drop((ov, pool));
    let _ = std::fs::remove_dir_all(&d);
}

/// Quantities computed from the same band keep caches of their own: neither the overview nor the full-resolution
/// cache of one is taken for another's.
#[test]
fn each_expression_has_its_own_caches() {
    register();
    let d = dir("janus_expression_key");
    let files = series(&d.join("in"), false, false);
    let cache = d.join("cache");
    let pool = JobPool::new(2, "test", None);
    let expr = |text: &str| BandSelection {
        expr: janus_cube::calc::ExprId::intern(text, text),
        chosen: true,
        ..Default::default()
    };
    let linear = BandSelection { chosen: true, ..Default::default() };
    let mut seen = std::collections::HashSet::new();
    // at full size (nothing averaged): the band, its decibels, two other expressions of it
    for sel in [linear, BandSelection::default(), expr("VV * 2"), expr("VV * 3")] {
        let info = Arc::new(open_cube(&files, &sel).unwrap());
        let what = info.selection_text();
        let full = FullResCache::new(info.clone(), cache.clone());
        assert!(full.start(2, 0));
        let opts = OverviewOptions { budget_bytes: 1 << 30, ..options(&cache, 1, Some(full.clone())) };
        let ov = Overview::start(info.clone(), &opts, &pool, || {});
        wait("the overview", || ov.complete());
        wait("the full-resolution cache", || full.complete());
        assert!((ov.w, ov.h) == (W, H) && !ov.averaged());
        assert!(!ov.from_cache(), "{what}: the overview of another quantity");
        assert!(
            seen.insert(ov.cache_path().to_path_buf()) && seen.insert(full.path().unwrap().to_path_buf()),
            "{what}"
        );
        let mut r = CubeReader::new(info.clone());
        let (mut want, mut got) = (vec![0f32; W * H], vec![0f32; W * H]);
        for t in 0..DATES {
            assert!(r.read_window(t, (0, 0, W, H), &mut want, (W, H)));
            assert!(full.read_window(t, (0, 0, W, H), &mut got, (W, H)));
            let same = |v: &[f32]| v.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(same(ov.layer(t).unwrap()) && same(&got), "{what}, date {t}");
        }
    }
    drop(pool);
    let _ = std::fs::remove_dir_all(&d);
}
