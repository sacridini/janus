//! Areas and Polygonize of a series' shown quantity (ZonalMaps::Series): an expression with the quality mask, as
//! the map reads it; a plain band the same as its files.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use gdal::Metadata;
use gdal::raster::Buffer;
use gdal::spatial_ref::SpatialRef;
use gdal::vector::LayerAccess;
use janus_cube::calc::ExprId;
use janus_cube::{BandSelection, CubeInfo, QaRule, open_cube};
use janus_zeit::areas::{AreaOptions, AreaTable, areas, areas_maps};
use janus_zeit::polygonize::{PolyOptions, polygonize, polygonize_map};
use janus_zeit::zonal::{ZonalMaps, plain_files};

const W: usize = 10;
const GT: [f64; 6] = [600000.0, 30.0, 0.0, 7500000.0, 0.0, -30.0];

/// Red (a 3 x 3 square of 10 at columns and rows 1-3 in a field of 1), NIR and Fmask (the square's centre and the
/// first column cloudy) of two dates.
fn series_files(dir: &Path) -> Vec<String> {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    ["20230101", "20230201"]
        .iter()
        .enumerate()
        .map(|(t, day)| {
            let at = |i: usize| (i / W, i % W);
            let red: Vec<f32> = (0..W * W)
                .map(|i| {
                    let (r, c) = at(i);
                    if (1..4).contains(&r) && (1..4).contains(&c) { 10.0 } else { 1.0 }
                })
                .collect();
            let nir: Vec<f32> = (0..W * W).map(|i| 400.0 + (3 * i + 7 * t) as f32 % 211.0).collect();
            let qa: Vec<f32> = (0..W * W).map(|i| if at(i) == (2, 2) || at(i).1 == 0 { 4.0 } else { 0.0 }).collect();
            let f = dir.join(format!("s_{day}.tif"));
            let drv = gdal::DriverManager::get_driver_by_name("GTiff").unwrap();
            let mut ds = drv.create_with_band_type::<f32, _>(&f, W, W, 3).unwrap();
            ds.set_geo_transform(&GT).unwrap();
            ds.set_projection(&SpatialRef::from_epsg(32723).unwrap().to_wkt().unwrap()).unwrap();
            for (b, (name, v)) in [("Red", red), ("NIR", nir), ("Fmask", qa)].into_iter().enumerate() {
                let mut rb = ds.rasterband(b + 1).unwrap();
                rb.set_description(name).unwrap();
                rb.write((0, 0), (W, W), &mut Buffer::new((W, W), v)).unwrap();
            }
            f.to_string_lossy().into_owned()
        })
        .collect()
}

fn folder(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("janus_shown_maps_{name}_{}", std::process::id()))
}

fn info(files: &[String], sel: BandSelection) -> Arc<CubeInfo> {
    Arc::new(open_cube(files, &sel).unwrap())
}

fn condition(files: &[String], text: &str, masked: bool) -> Arc<CubeInfo> {
    let expr = ExprId::intern(text, text);
    let mut sel = BandSelection { expr, chosen: true, ..Default::default() };
    if masked {
        (sel.qa_band, sel.qa_rule) = (3, QaRule::Fmask);
    }
    let info = info(files, sel);
    assert!(info.expr.is_some() && plain_files(&info, &[0, 1]).is_none());
    info
}

fn count(maps: &ZonalMaps) -> AreaTable {
    let opts = AreaOptions { threads: 2, ..Default::default() };
    areas_maps(maps, &opts, &|_, _| {}, &AtomicBool::new(false)).unwrap()
}

#[test]
fn areas_of_a_condition_with_the_quality_mask() {
    let dir = folder("areas");
    let files = series_files(&dir);
    for masked in [false, true] {
        let t = count(&ZonalMaps::Series { info: condition(&files, "NIR > 500", masked), dates: vec![0, 1] });
        assert_eq!(t.values, vec![0, 1]);
        assert_eq!(t.labels.len(), 2);
        for (d, file) in files.iter().enumerate() {
            let ds = gdal::Dataset::open(file).unwrap();
            let band = |b: usize| {
                ds.rasterband(b).unwrap().read_as::<f32>((0, 0), (W, W), (W, W), None).unwrap().data().to_vec()
            };
            let (nir, qa) = (band(2), band(3));
            let usable: Vec<usize> = (0..W * W).filter(|&i| !masked || qa[i] == 0.0).collect();
            let high = usable.iter().filter(|&&i| nir[i] > 500.0).count() as u64;
            assert!(high > 0);
            assert_eq!(t.pixels[d], vec![usable.len() as u64 - high, high], "date {d}, masked {masked}");
            assert!((t.total(d) / (usable.len() as f64 * 900.0) - 1.0).abs() < 0.01);
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn areas_of_a_plain_band_as_its_files() {
    let dir = folder("areas_plain");
    let files = series_files(&dir);
    let info = info(&files, BandSelection { band: 1, chosen: true, ..Default::default() });
    let stored = plain_files(&info, &[0, 1]).unwrap();
    let a = count(&ZonalMaps::Series { info, dates: vec![0, 1] });
    let b = areas(&stored, &AreaOptions::default(), &|_, _| {}, &AtomicBool::new(false)).unwrap();
    assert_eq!(a.values, vec![1, 10]);
    assert_eq!(a.csv(&|v| v.to_string()), b.csv(&|v| v.to_string()));
    let _ = std::fs::remove_dir_all(&dir);
}

/// (value, pixels, area_ha) of each polygon, sorted.
fn patches(path: &Path) -> Vec<(i64, i64, f64)> {
    let ds = gdal::Dataset::open(path).unwrap();
    let mut layer = ds.layer(0).unwrap();
    let defn = layer.defn();
    let [v, p, a] = ["value", "pixels", "area_ha"].map(|n| defn.field_index(n).unwrap());
    let mut out: Vec<(i64, i64, f64)> = layer
        .features()
        .map(|f| {
            (
                f.field_as_double(v).unwrap().unwrap() as i64,
                f.field_as_integer64(p).unwrap().unwrap(),
                f.field_as_double(a).unwrap().unwrap(),
            )
        })
        .collect();
    out.sort_by(|x, y| x.partial_cmp(y).unwrap());
    out
}

#[test]
fn polygons_of_a_condition_leave_the_masked_pixels_out() {
    let dir = folder("polygons");
    let files = series_files(&dir);
    let opts = PolyOptions { band: 1, ..Default::default() };
    let none = AtomicBool::new(false);
    for (masked, want) in [(false, vec![(0, 91), (1, 9)]), (true, vec![(0, 81), (1, 8)])] {
        let out = dir.join(format!("c{masked}.gpkg"));
        let map = ZonalMaps::Series { info: condition(&files, "Red > 5", masked), dates: vec![0] };
        let r = polygonize_map(&map, &opts, &out, &|_, _| {}, &none).unwrap();
        let got = patches(&out);
        assert_eq!(got.iter().map(|g| (g.0, g.1)).collect::<Vec<_>>(), want);
        assert_eq!(r.polygons, 2);
        let pixels: i64 = want.iter().map(|w| w.1).sum();
        assert!((r.area_ha / (pixels as f64 * 0.09) - 1.0).abs() < 0.01, "{}", r.area_ha);
    }
    // one map only
    let two = ZonalMaps::Series { info: condition(&files, "Red > 5", false), dates: vec![0, 1] };
    assert!(polygonize_map(&two, &opts, &dir.join("two.gpkg"), &|_, _| {}, &none).is_err());
    // a plain band: the same as its file
    let info = info(&files, BandSelection { band: 1, chosen: true, ..Default::default() });
    let (a, b) = (dir.join("a.gpkg"), dir.join("b.gpkg"));
    polygonize_map(&ZonalMaps::Series { info, dates: vec![1] }, &opts, &a, &|_, _| {}, &none).unwrap();
    polygonize(&files[1], &opts, &b, &|_, _| {}, &none).unwrap();
    assert_eq!(patches(&a), patches(&b));
    assert_eq!(patches(&a).len(), 2);
    let _ = std::fs::remove_dir_all(&dir);
}
