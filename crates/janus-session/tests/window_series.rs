//! A series that is the mean of a pixel's neighbourhood (window 3, 5, 7): equal to the mean computed here, clipped at
//! the image's edges, pixels without a value left out, decibels of a power averaged as linear power; read from the
//! files (one by one, or 12 at once over the network), from the full-resolution cache, or block by block from a
//! pixel-interleaved stack. A window of 1 is the pixel alone, as before.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use gdal::DriverManager;
use gdal::raster::{Buffer, RasterCreationOptions};
use janus_cube::{BandSelection, CubeInfo, open_cube};
use janus_session::{FullResMode, Session, SessionSettings, window_mean, window_rect};

const W: usize = 70;
const H: usize = 40;
const DATES: usize = 20;

/// Date `t`'s value at (x, y): decibels of a backscatter, with holes (NaN) scattered and one whole 3 x 3 hole.
fn value(t: usize, x: usize, y: usize) -> f32 {
    if (30..33).contains(&x) && (20..23).contains(&y) {
        return f32::NAN;
    }
    if (x * 7 + y * 13 + t * 3).is_multiple_of(17) {
        return f32::NAN;
    }
    -25.0 + ((x * 7919 + y * 104729 + t * 31) % 2000) as f32 * 0.01
}

fn scratch(name: &str) -> PathBuf {
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = std::env::temp_dir().join(format!("janus-window-{name}-{}-{stamp}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write(path: &Path, bands: &[Vec<f32>], options: &[&str]) {
    let opts = RasterCreationOptions::from_iter(options.iter().copied());
    let drv = DriverManager::get_driver_by_name("GTiff").unwrap();
    let mut ds = drv.create_with_band_type_with_options::<f32, _>(path, W, H, bands.len(), &opts).unwrap();
    ds.set_geo_transform(&[500000.0, 10.0, 0.0, 9000000.0, 0.0, -10.0]).unwrap();
    for (b, v) in bands.iter().enumerate() {
        let mut rb = ds.rasterband(b + 1).unwrap();
        rb.set_no_data_value(Some(-9999.0)).unwrap();
        let v: Vec<f32> = v.iter().map(|&v| if v.is_nan() { -9999.0 } else { v }).collect();
        rb.write((0, 0), (W, H), &mut Buffer::new((W, H), v)).unwrap();
    }
}

fn date(t: usize) -> Vec<f32> {
    (0..W * H).map(|i| value(t, i % W, i / W)).collect()
}

/// A file a date.
fn files(dir: &Path) -> CubeInfo {
    for t in 0..DATES {
        write(&dir.join(format!("2020-01-{:02}.tif", t + 1)), &[date(t)], &[]);
    }
    open_cube(&[dir.to_string_lossy().into_owned()], &BandSelection::default()).unwrap()
}

/// One pixel-interleaved, compressed file of the dates, in 32 x 32 blocks: a window can cross them.
fn stack(dir: &Path) -> CubeInfo {
    let f = dir.join("stack.tif");
    let bands: Vec<Vec<f32>> = (0..DATES).map(date).collect();
    write(&f, &bands, &["TILED=YES", "BLOCKXSIZE=32", "BLOCKYSIZE=32", "COMPRESS=DEFLATE", "INTERLEAVE=PIXEL"]);
    open_cube(&[f.to_string_lossy().into_owned()], &BandSelection::default()).unwrap()
}

fn expected(x: usize, y: usize, window: usize, power_db: bool) -> Vec<f32> {
    let (x0, y0, w, h) = window_rect(x, y, window, W, H);
    (0..DATES)
        .map(|t| {
            let mut sum = 0.0f64;
            let mut n = 0;
            for py in y0..y0 + h {
                for px in x0..x0 + w {
                    let v = f64::from(value(t, px, py));
                    if !v.is_nan() {
                        sum += if power_db { 10f64.powf(v / 10.0) } else { v };
                        n += 1;
                    }
                }
            }
            if n == 0 {
                return f32::NAN;
            }
            let mean = sum / f64::from(n);
            (if power_db { 10.0 * mean.log10() } else { mean }) as f32
        })
        .collect()
}

fn read(s: &Session, x: usize, y: usize, window: usize) -> Vec<f32> {
    let id = s.request_series(x, y, window, false);
    let start = Instant::now();
    loop {
        if let Some(r) = s.take_series().into_iter().find(|r| r.id == id) {
            assert_eq!((r.x, r.y, r.window), (x, y, window));
            return r.values;
        }
        assert!(start.elapsed() < Duration::from_secs(60), "the series never read");
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn same(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (t, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g.is_nan() && w.is_nan()) || (g - w).abs() < 1e-5, "{what}, date {t}: {g} vs {w}");
    }
}

fn session(info: CubeInfo, dir: &Path, full_res: FullResMode) -> Session {
    let settings = SessionSettings { cache_dir: dir.join("cache"), full_res, threads: 4, ..Default::default() };
    let s = Session::new(Arc::new(info), &settings, Arc::new(|| {}));
    let start = Instant::now();
    while full_res == FullResMode::All && !s.full_res.complete() {
        assert!(start.elapsed() < Duration::from_secs(60), "the cache never built");
        std::thread::sleep(Duration::from_millis(5));
    }
    s
}

/// (in the middle, at two corners, at an edge, on the whole hole, across the blocks of the stack)
const PLACES: [(usize, usize); 6] = [(10, 10), (0, 0), (W - 1, H - 1), (0, 17), (31, 21), (32, 32)];

fn check(s: &Session, what: &str) {
    let power_db = s.info.power_db();
    for (x, y) in PLACES {
        for window in [3, 5, 7] {
            let what = format!("{what}: ({x}, {y}) window {window}");
            same(&read(s, x, y, window), &expected(x, y, window, power_db), &what);
        }
        // the pixel alone, its holes NaN
        let alone: Vec<f32> = (0..DATES).map(|t| value(t, x, y)).collect();
        same(&read(s, x, y, 1), &alone, &format!("{what}: ({x}, {y}) alone"));
    }
}

#[test]
fn a_window_is_clipped_at_the_edges() {
    assert_eq!(window_rect(10, 10, 5, 70, 40), (8, 8, 5, 5));
    assert_eq!(window_rect(0, 0, 3, 70, 40), (0, 0, 2, 2));
    assert_eq!(window_rect(69, 39, 7, 70, 40), (66, 36, 4, 4));
    assert_eq!(window_rect(5, 5, 1, 70, 40), (5, 5, 1, 1));
}

#[test]
fn the_mean_leaves_nan_out_and_takes_decibels_of_a_power_on_the_power() {
    assert_eq!(window_mean(&[1.0, f32::NAN, 3.0], false), 2.0);
    assert!(window_mean(&[f32::NAN, f32::NAN], false).is_nan());
    assert!(window_mean(&[f32::NAN], true).is_nan());
    // -10 dB and -20 dB: (0.1 + 0.01) / 2 = 0.055, -12.6 dB, not the decibels' -15
    assert!((window_mean(&[-10.0, -20.0], true) - (10.0 * 0.055f32.log10())).abs() < 1e-5);
}

#[test]
fn a_series_of_files() {
    let dir = scratch("files");
    let info = files(&dir);
    check(&session(info.clone(), &dir, FullResMode::Off), "files");
    // decibels of a power
    let mut db = info.clone();
    db.band_db = true;
    check(&session(db, &dir, FullResMode::Off), "files, decibels");
    // over the network the dates are read at once
    let mut net = info;
    net.network_sources = true;
    net.band_db = true;
    check(&session(net, &dir, FullResMode::Off), "network");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_series_from_the_full_resolution_cache() {
    let dir = scratch("cache");
    let mut info = files(&dir);
    info.band_db = true;
    check(&session(info, &dir, FullResMode::All), "cache");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_series_of_a_pixel_interleaved_stack() {
    let dir = scratch("stack");
    let mut info = stack(&dir);
    assert!(janus_cube::interleaved_blocks(&info).is_some());
    check(&session(info.clone(), &dir, FullResMode::Off), "stack");
    info.band_db = true;
    check(&session(info, &dir, FullResMode::Off), "stack, decibels");
    let _ = std::fs::remove_dir_all(&dir);
}
