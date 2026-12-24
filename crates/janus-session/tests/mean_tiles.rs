//! The detail tiles of a radar series: at levels above 0 each texel is the mean of its cell on the linear power, read
//! from the source and from the full-resolution cache; at level 0 the source's pixels.

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use gdal::raster::Buffer;
use gdal::{DriverManager, Metadata};
use janus_cache::{FullResCache, JobPool};
use janus_cube::{BandSelection, CubeInfo, CubeReader, open_cube};
use janus_session::{TileManager, ViewRect};

const W: usize = 1100;
const H: usize = 700;

/// Two dates of linear VV and VH with some zeros.
fn series(dir: &Path) -> Vec<String> {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    let drv = DriverManager::get_driver_by_name("GTiff").unwrap();
    (0..2)
        .map(|d| {
            let f = dir.join(format!("s1_{}0101.tif", 2000 + d));
            let ds = drv.create_with_band_type::<f32, _>(&f, W, H, 2).unwrap();
            for (b, name) in ["VV", "VH"].iter().enumerate() {
                let v: Vec<f32> = (0..W * H)
                    .map(|i| if i % 97 == d { 0.0 } else { ((i * 7919 + d + b) % 10007) as f32 * 1e-5 + 1e-3 })
                    .collect();
                let mut rb = ds.rasterband(b + 1).unwrap();
                rb.set_description(name).unwrap();
                rb.write((0, 0), (W, H), &mut Buffer::new((W, H), v)).unwrap();
            }
            f.to_string_lossy().to_string()
        })
        .collect()
}

/// Date 1's tiles of the view (the textures: their values): place, size in source pixels and values.
type Read = Vec<((usize, usize, usize, usize), (usize, usize), Vec<f32>)>;

fn tiles(mut tiles: TileManager<Vec<f32>>, pool: &JobPool, v: &ViewRect, level: u32) -> Read {
    let start = Instant::now();
    loop {
        tiles.tick();
        assert_eq!(tiles.update(pool, 1, v, None), Some(level));
        tiles.upload_ready(64, |d| d.data.clone());
        if tiles.missing(1, v) == 0 {
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(60), "tiles never read");
        std::thread::sleep(Duration::from_millis(2));
    }
    tiles
        .visible(1, v)
        .iter()
        .map(|t| ((t.x as usize, t.y as usize, t.sw as usize, t.sh as usize), (t.w, t.h), t.tex.clone()))
        .collect()
}

/// Against the definition computed in f64 from the source's values in decibels.
fn check(read: &Read, source: &[f32]) {
    assert!(!read.is_empty());
    let cell = |j: usize, n: usize, s: usize| j * s / n..(j + 1) * s / n;
    for &((x, y, sw, sh), (tw, th), ref data) in read {
        for j in 0..th {
            for i in 0..tw {
                let (mut sum, mut n) = (0.0f64, 0);
                for row in cell(j, th, sh) {
                    for col in cell(i, tw, sw) {
                        let v = f64::from(source[(y + row) * W + x + col]);
                        if v.is_finite() {
                            sum += 10f64.powf(v / 10.0);
                            n += 1;
                        }
                    }
                }
                let want = 10.0 * (sum / f64::from(n)).log10();
                let got = f64::from(data[j * tw + i]);
                assert!((got - want).abs() < 1e-4, "tile {x}, {y}: texel {i}, {j}: {got} instead of {want}");
            }
        }
    }
}

#[test]
fn tiles_above_level_0_are_cell_means() {
    DriverManager::register_all();
    let d = std::env::temp_dir().join(format!("janus_mean_tiles_{}", std::process::id()));
    let files = series(&d.join("in"));
    let info: Arc<CubeInfo> = Arc::new(open_cube(&files, &BandSelection::default()).unwrap());
    assert!(info.power_db());
    let mut source = vec![0f32; W * H];
    assert!(CubeReader::new(info.clone()).read_window(1, (0, 0, W, H), &mut source, (W, H)));
    let pool = JobPool::new(2, "test", None);
    // an overview of an eighth a side: tiles of levels 0 to 2
    let manager = |full| TileManager::<Vec<f32>>::new(info.clone(), 8.0, 1 << 30, full);
    let view = |scale| ViewRect { x0: 0.0, y0: 0.0, x1: W as f64, y1: H as f64, scale };
    for (level, scale) in [(1u32, 0.4), (2, 0.2)] {
        check(&tiles(manager(None), &pool, &view(scale), level), &source);
    }

    // level 0: the source's pixels, bit for bit
    for ((x, y, sw, _), (tw, th), data) in tiles(manager(None), &pool, &view(1.0), 0) {
        assert_eq!(tw, sw);
        for j in 0..th {
            let want = &source[(y + j) * W + x..][..tw];
            assert!(want.iter().zip(&data[j * tw..]).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    // from the full-resolution cache, the files gone
    let full = FullResCache::new(info.clone(), d.join("cache"));
    assert!(full.start(1, 0));
    while !full.complete() {
        full.build_next();
        assert_eq!(full.error(), "");
    }
    let cached = manager(Some(full));
    // the readers of the pool's threads hold the files open
    drop(pool);
    let pool = JobPool::new(2, "cached", None);
    for f in &files {
        std::fs::rename(f, format!("{f}.gone")).unwrap();
    }
    check(&tiles(cached, &pool, &view(0.4), 1), &source);
    drop(pool);
    let _ = std::fs::remove_dir_all(&d);
}
