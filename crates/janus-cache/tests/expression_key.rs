//! Quantities computed from the same band keep caches of their own: neither the overview nor the full-resolution
//! cache of one is taken for another's.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use gdal::raster::Buffer;
use gdal::{DriverManager, Metadata};
use janus_cache::{FullResCache, JobPool, Overview, OverviewOptions};
use janus_cube::{BandSelection, CubeReader, open_cube};

const W: usize = 150;
const H: usize = 130;
const DATES: usize = 3;

/// A series of two radar bands, linear.
fn series(dir: &Path) -> Vec<String> {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    DriverManager::register_all();
    let drv = DriverManager::get_driver_by_name("GTiff").unwrap();
    (0..DATES)
        .map(|d| {
            let f = dir.join(format!("s1_{}0101.tif", 2000 + d));
            let mut ds = drv.create_with_band_type::<f32, _>(&f, W, H, 2).unwrap();
            ds.set_geo_transform(&[500000.0, 30.0, 0.0, 8900000.0, 0.0, -30.0]).unwrap();
            for (b, name) in ["VV", "VH"].iter().enumerate() {
                let v = (0..W * H).map(|i| ((i * 7919 + d * 101 + b) % 997 + 1) as f32 / 5000.0).collect();
                let mut rb = ds.rasterband(b + 1).unwrap();
                rb.set_description(name).unwrap();
                rb.write((0, 0), (W, H), &mut Buffer::new((W, H), v)).unwrap();
            }
            f.to_string_lossy().to_string()
        })
        .collect()
}

fn wait(what: &str, done: impl Fn() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(start.elapsed() < Duration::from_secs(60), "{what} never done");
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn each_expression_has_its_own_caches() {
    let d: PathBuf = std::env::temp_dir().join(format!("janus_expression_key_{}", std::process::id()));
    let files = series(&d.join("in"));
    let cache = d.join("cache");
    let pool = JobPool::new(2, "test", None);
    let expr = |text: &str| BandSelection {
        expr: janus_cube::calc::ExprId::intern(text, text),
        chosen: true,
        ..Default::default()
    };
    let linear = BandSelection { chosen: true, ..Default::default() };
    // the band, the decibels a radar series opens in, two other expressions of the same band
    for sel in [linear, BandSelection::default(), expr("VV * 2"), expr("VV * 3")] {
        let info = Arc::new(open_cube(&files, &sel).unwrap());
        let what = info.selection_text();
        let full = FullResCache::new(info.clone(), cache.clone());
        assert!(full.start(2, 0));
        let opts = OverviewOptions {
            budget_bytes: 1 << 30,
            max_texture: 16384,
            cache_dir: cache.clone(),
            cache_budget: 0,
            full_res: Some(full.clone()),
        };
        let ov = Overview::start(info.clone(), &opts, &pool, || {});
        wait("the overview", || ov.complete());
        wait("the full-resolution cache", || full.complete());
        assert!(!ov.from_cache(), "{what}: the overview of another quantity");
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
