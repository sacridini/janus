//! A window of the series read at full resolution, every date (Session::start_window): the values the reader
//! gives, nodata as NaN, from a file a date, from the bands of one file, from a pixel-interleaved stack (block by
//! block) and from the full-resolution cache; cancelled, nothing more is read.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::channel;
use std::time::{Duration, Instant};

use gdal::DriverManager;
use gdal::raster::{Buffer, RasterCreationOptions};
use janus_cube::{BandSelection, CubeInfo, CubeReader, open_cube};
use janus_session::{FullResMode, Session, SessionSettings};

const W: usize = 70;
const H: usize = 40;
const DATES: usize = 20;
/// across the 32 x 32 blocks of the stacks
const RECT: (usize, usize, usize, usize) = (20, 5, 45, 33);

fn value(t: usize, x: usize, y: usize) -> f32 {
    if (x * 7 + y * 13 + t * 3).is_multiple_of(17) {
        return f32::NAN;
    }
    ((x * 7919 + y * 104729 + t * 31) % 2000) as f32 * 0.01
}

fn scratch(name: &str) -> PathBuf {
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let d = std::env::temp_dir().join(format!("janus-window-data-{name}-{}-{stamp}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write(path: &Path, dates: std::ops::Range<usize>, options: &[&str]) {
    let opts = RasterCreationOptions::from_iter(options.iter().copied());
    let drv = DriverManager::get_driver_by_name("GTiff").unwrap();
    let mut ds = drv.create_with_band_type_with_options::<f32, _>(path, W, H, dates.len(), &opts).unwrap();
    ds.set_geo_transform(&[500000.0, 10.0, 0.0, 9000000.0, 0.0, -10.0]).unwrap();
    for (b, t) in dates.enumerate() {
        let mut rb = ds.rasterband(b + 1).unwrap();
        rb.set_no_data_value(Some(-9999.0)).unwrap();
        let v: Vec<f32> = (0..W * H).map(|i| value(t, i % W, i / W)).collect();
        let v: Vec<f32> = v.iter().map(|&v| if v.is_nan() { -9999.0 } else { v }).collect();
        rb.write((0, 0), (W, H), &mut Buffer::new((W, H), v)).unwrap();
    }
}

fn open(path: &Path) -> CubeInfo {
    open_cube(&[path.to_string_lossy().into_owned()], &BandSelection::default()).unwrap()
}

/// A file a date.
fn files(dir: &Path) -> CubeInfo {
    for t in 0..DATES {
        write(&dir.join(format!("2020-01-{:02}.tif", t + 1)), t..t + 1, &[]);
    }
    open(dir)
}

/// One file with a band a date, `interleave` PIXEL (compressed, in blocks) or BAND.
fn stack(dir: &Path, interleave: &str) -> CubeInfo {
    let f = dir.join("stack.tif");
    let i = format!("INTERLEAVE={interleave}");
    write(&f, 0..DATES, &["TILED=YES", "BLOCKXSIZE=32", "BLOCKYSIZE=32", "COMPRESS=DEFLATE", &i]);
    open(&f)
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

fn wait(s: &Session) {
    let start = Instant::now();
    while s.fg().pending() > 0 {
        assert!(start.elapsed() < Duration::from_secs(60), "the window never read");
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn check(s: &Session, what: &str) {
    let data = s.start_window(RECT);
    wait(s);
    assert!(data.complete(), "{what}");
    let ov = &data.overview;
    assert_eq!((ov.w, ov.h, ov.t, ov.failed(), ov.factor), (RECT.2, RECT.3, DATES, 0, 1.0), "{what}");
    assert_eq!(data.progress(), (DATES, DATES), "{what}");
    assert!(data.ms().is_some(), "{what}");
    let mut reader = CubeReader::new(s.info.clone());
    let (x0, y0, w, h) = RECT;
    for t in 0..DATES {
        let mut direct = vec![0f32; w * h];
        assert!(reader.read_window(t, RECT, &mut direct, (w, h)), "{what}");
        let got = ov.layer(t).unwrap();
        for i in 0..w * h {
            let want = value(t, x0 + i % w, y0 + i / w);
            for (v, who) in [(got[i], "window"), (direct[i], "read_window")] {
                assert!((v.is_nan() && want.is_nan()) || v == want, "{what}, {who}, date {t}, {i}: {v} vs {want}");
            }
        }
    }
}

#[test]
fn a_window_of_files() {
    let dir = scratch("files");
    let info = files(&dir);
    check(&session(info.clone(), &dir, FullResMode::Off), "files");
    check(&session(info, &dir, FullResMode::All), "cache");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_window_of_the_bands_of_a_file() {
    let dir = scratch("bands");
    let info = stack(&dir, "BAND");
    assert!(janus_cube::interleaved_blocks(&info).is_none());
    check(&session(info, &dir, FullResMode::Off), "bands");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_window_of_a_pixel_interleaved_stack() {
    let dir = scratch("stack");
    let info = stack(&dir, "PIXEL");
    assert!(janus_cube::interleaved_blocks(&info).is_some());
    check(&session(info, &dir, FullResMode::Off), "stack");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The readers held until the window is cancelled: no date is read after that.
#[test]
fn a_cancelled_window_reads_nothing_more() {
    let dir = scratch("cancel");
    let mut infos = vec![(files(&dir), "files")];
    std::fs::create_dir_all(dir.join("s")).unwrap();
    infos.push((stack(&dir.join("s"), "PIXEL"), "stack"));
    for (info, what) in infos {
        let s = session(info, &dir, FullResMode::Off);
        wait(&s);
        let mut release = Vec::new();
        for _ in 0..s.fg().threads() {
            let (tx, rx) = channel::<()>();
            s.fg().submit(-1, move || {
                let _ = rx.recv();
            });
            release.push(tx);
        }
        let data = s.start_window(RECT);
        data.cancel();
        drop(release);
        wait(&s);
        assert!((0..DATES).all(|t| data.overview.layer(t).is_none()), "{what}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
