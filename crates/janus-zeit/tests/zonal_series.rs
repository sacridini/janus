//! Zonal statistics of a series' shown quantity (ZonalMaps::Series): an expression or a normalized difference, the
//! quality mask, scale and offset and decibels, as the map reads them; a plain band the same as its files.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use gdal::Metadata;
use gdal::raster::{Buffer, GdalType};
use gdal::spatial_ref::SpatialRef;
use janus_cube::calc::ExprId;
use janus_cube::{BandSelection, CubeInfo, QaRule, open_cube};
use janus_zeit::warp::Grid;
use janus_zeit::zonal::{ZonalKind, ZonalMaps, ZonalOptions, ZonalTable, plain_files, zonal, zonal_maps};

const W: usize = 10;
const GT: [f64; 6] = [600000.0, 30.0, 0.0, 7500000.0, 0.0, -30.0];
/// The zone: columns 0-5 of rows 2-8.
const ZONE: (std::ops::Range<usize>, std::ops::Range<usize>) = (2..9, 0..6);

fn zone_pixels() -> impl Iterator<Item = usize> {
    ZONE.0.flat_map(|r| ZONE.1.map(move |c| r * W + c))
}

fn folder(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("janus_zonal_series_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(
        d.join("v.geojson"),
        r#"{"type":"FeatureCollection","crs":{"type":"name","properties":{"name":"urn:ogc:def:crs:EPSG::32723"}},
"features":[{"type":"Feature","properties":{},"geometry":{"type":"Polygon","coordinates":
[[[600000,7499730],[600180,7499730],[600180,7499940],[600000,7499940],[600000,7499730]]]}}]}"#,
    )
    .unwrap();
    d
}

/// A date's file of named bands, each with its values; `scale`: of every band (scale, offset).
fn date<T: GdalType + Copy>(dir: &Path, day: &str, bands: &[(&str, Vec<T>)], scale: Option<(f64, f64)>) -> String {
    let f = dir.join(format!("s_{day}.tif"));
    let drv = gdal::DriverManager::get_driver_by_name("GTiff").unwrap();
    let mut ds = drv.create_with_band_type::<T, _>(&f, W, W, bands.len()).unwrap();
    ds.set_geo_transform(&GT).unwrap();
    ds.set_projection(&SpatialRef::from_epsg(32723).unwrap().to_wkt().unwrap()).unwrap();
    for (b, (name, v)) in bands.iter().enumerate() {
        let mut rb = ds.rasterband(b + 1).unwrap();
        rb.set_description(name).unwrap();
        if let Some((s, o)) = scale {
            rb.set_scale(s).unwrap();
            rb.set_offset(o).unwrap();
        }
        rb.write((0, 0), (W, W), &mut Buffer::new((W, W), v.clone())).unwrap();
    }
    f.to_string_lossy().into_owned()
}

fn series(files: &[String], sel: BandSelection) -> ZonalMaps {
    let info = Arc::new(open_cube(files, &sel).unwrap());
    let dates = (0..info.t()).collect();
    ZonalMaps::Series { info, dates }
}

fn info_of(m: &ZonalMaps) -> &CubeInfo {
    match m {
        ZonalMaps::Series { info, .. } => info,
        ZonalMaps::Files(_) => panic!("files"),
    }
}

fn run(dir: &Path, maps: &ZonalMaps, opts: ZonalOptions) -> ZonalTable {
    let grid = Grid { wkt: SpatialRef::from_epsg(32723).unwrap().to_wkt().unwrap(), gt: GT, w: W, h: W };
    let v = dir.join("v.geojson").to_string_lossy().into_owned();
    zonal_maps(&v, &grid, maps, &opts, &|_, _| {}, &AtomicBool::new(false)).unwrap()
}

/// Red, NIR and Fmask of two dates, some pixels cloudy.
fn optical(dir: &Path) -> Vec<String> {
    (0..2)
        .map(|t| {
            let red: Vec<f32> = (0..W * W).map(|i| 100.0 + (i + t) as f32).collect();
            let nir: Vec<f32> = (0..W * W).map(|i| 400.0 + (3 * i + 7 * t) as f32 % 211.0).collect();
            let qa: Vec<f32> = (0..W * W).map(|i| if i % (5 + t) == 0 { 4.0 } else { 0.0 }).collect();
            let day = ["20230101", "20230201"][t];
            date(dir, day, &[("Red", red), ("NIR", nir), ("Fmask", qa)], None)
        })
        .collect()
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

#[test]
fn an_index_and_a_normalized_difference_with_the_quality_mask() {
    let dir = folder("index");
    let files = optical(&dir);
    let masked = BandSelection { qa_band: 3, qa_rule: QaRule::Fmask, chosen: true, ..Default::default() };
    let nd = series(&files, BandSelection { band: 2, nd_band: 1, ..masked });
    let expr = ExprId::intern("NDVI", "(NIR - Red) / (NIR + Red)");
    let ndvi = series(&files, BandSelection { expr, ..masked });
    assert!(info_of(&ndvi).expr.is_some() && plain_files(info_of(&ndvi), &[0, 1]).is_none());
    assert!(plain_files(info_of(&nd), &[0, 1]).is_none());
    for maps in [nd, ndvi] {
        let t = run(&dir, &maps, ZonalOptions { threads: 2, ..Default::default() });
        for (d, file) in files.iter().enumerate() {
            let ds = gdal::Dataset::open(file).unwrap();
            let band = |b: usize| {
                ds.rasterband(b).unwrap().read_as::<f32>((0, 0), (W, W), (W, W), None).unwrap().data().to_vec()
            };
            let (red, nir, qa) = (band(1), band(2), band(3));
            let want: Vec<f64> = zone_pixels()
                .filter(|&i| qa[i] == 0.0)
                .map(|i| f64::from((nir[i] - red[i]) / (nir[i] + red[i])))
                .collect();
            assert!(want.len() < 42);
            assert_eq!(t.stats[d][0][0], want.len() as f64);
            assert!((t.stats[d][0][1] - mean(&want)).abs() < 1e-6, "{} {}", t.stats[d][0][1], mean(&want));
        }
        assert_eq!(t.labels.len(), 2);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A plain band without mask or scale: the series and its files give the same table, whatever the kind.
#[test]
fn a_plain_band_as_its_files() {
    let dir = folder("plain");
    let files = optical(&dir);
    let maps = series(&files, BandSelection { band: 2, chosen: true, ..Default::default() });
    let stored = plain_files(info_of(&maps), &[0, 1]).unwrap();
    let grid = Grid { wkt: SpatialRef::from_epsg(32723).unwrap().to_wkt().unwrap(), gt: GT, w: W, h: W };
    let v = dir.join("v.geojson").to_string_lossy().into_owned();
    for kind in [ZonalKind::Continuous, ZonalKind::Classes] {
        let opts = ZonalOptions { kind, transitions: Some((0, 1)), threads: 2, ..Default::default() };
        let a = run(&dir, &maps, opts.clone());
        let b = zonal(&v, &grid, &stored, &opts, &|_, _| {}, &AtomicBool::new(false)).unwrap();
        assert_eq!(a.long_csv(&|v| v.to_string()), b.long_csv(&|v| v.to_string()));
        assert_eq!(a.transitions, b.transitions);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn scale_and_offset_applied_and_wide_codes_kept() {
    let dir = folder("scale");
    let dn: Vec<i16> = (0..(W * W) as i16).collect();
    let files = [
        date(&dir, "20230101", &[("Red", dn.clone())], Some((0.01, -1.0))),
        date(&dir, "20230201", &[("Red", dn.clone())], Some((0.01, -1.0))),
    ];
    let maps = series(&files, BandSelection::default());
    assert!(plain_files(info_of(&maps), &[0, 1]).is_none());
    let t = run(&dir, &maps, ZonalOptions { threads: 1, ..Default::default() });
    let want: Vec<f64> = zone_pixels().map(|i| f64::from(i as f32 * 0.01 - 1.0)).collect();
    assert!((t.stats[0][0][1] - mean(&want)).abs() < 1e-6, "{}", t.stats[0][0][1]);
    // Int32 classes above 2^24: read from the files, no code rounded
    let dir2 = folder("wide");
    let codes: Vec<i32> = (0..(W * W) as i32).map(|i| 16_777_217 + 2 * (i % 2)).collect();
    let files = [
        date(&dir2, "20230101", &[("class", codes.clone())], None),
        date(&dir2, "20230201", &[("class", codes)], None),
    ];
    let maps = series(&files, BandSelection::default());
    let t = run(&dir2, &maps, ZonalOptions { kind: ZonalKind::Classes, threads: 1, ..Default::default() });
    assert_eq!(t.values, vec![16_777_217, 16_777_219]);
    assert_eq!(t.counts[0].iter().map(|c| c.2).sum::<u64>(), 42);
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&dir2);
}

#[test]
fn backscatter_in_decibels_averaged_on_the_linear_power() {
    let dir = folder("radar");
    let vv = |t: usize| -> Vec<f32> { (0..W * W).map(|i| 0.01 + 0.003 * ((i * 7 + t) % 40) as f32).collect() };
    let vh: Vec<f32> = vec![0.01; W * W];
    let files = [
        date(&dir, "20230101", &[("VV", vv(0)), ("VH", vh.clone())], None),
        date(&dir, "20230113", &[("VV", vv(1)), ("VH", vh)], None),
    ];
    let maps = series(&files, BandSelection::default());
    let info = info_of(&maps);
    assert!(info.expr.is_some() && info.power_db(), "{}", info.selection_text());
    let t = run(&dir, &maps, ZonalOptions { power_db: info.power_db(), threads: 2, ..Default::default() });
    assert_eq!(t.stats.len(), 2);
    for (d, stats) in t.stats.iter().enumerate() {
        let v = vv(d);
        let want: Vec<f64> = zone_pixels().map(|i| f64::from(v[i])).collect();
        let want = 10.0 * mean(&want).log10();
        assert!((stats[0][1] - want).abs() < 1e-5, "{} {want}", stats[0][1]);
        // the median is of the decibels
        assert!(stats[0][6] < -10.0);
    }
    let _ = std::fs::remove_dir_all(&dir);
}
