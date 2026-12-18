//! The composite's quality mask under the QA-mask convention: by default cloud, shadow, cirrus and snow mask (not
//! water); the classes are the user's. Landsat C2's QA_PIXEL bits and HLS's Fmask bits, through the median.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use gdal::DriverManager;
use gdal::Metadata;
use gdal::raster::Buffer;
use janus_cube::{BandSelection, QaMask, QaRule, open_cube};
use janus_zeit::composite::{CompOptions, Method, composite};

const W: usize = 6;
const H: usize = 2;

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("janus-composite-qa-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

/// Three dates of Red (1, 2, 3) with the quality codes `codes[date][column]` (the same on both rows).
fn series(dir: &std::path::Path, codes: [[f32; W]; 3]) -> Vec<String> {
    std::fs::create_dir_all(dir).unwrap();
    let drv = DriverManager::get_driver_by_name("GTiff").unwrap();
    let mut files = Vec::new();
    for (t, day) in ["20230602", "20230618", "20230705"].iter().enumerate() {
        let f = dir.join(format!("s_{day}.tif"));
        let mut ds = drv.create_with_band_type::<f32, _>(&f, W, H, 2).unwrap();
        ds.set_geo_transform(&[500000.0, 10.0, 0.0, 8_900_000.0, 0.0, -10.0]).unwrap();
        ds.set_projection(&gdal::spatial_ref::SpatialRef::from_epsg(32720).unwrap().to_wkt().unwrap()).unwrap();
        let red = vec![(t + 1) as f32; W * H];
        let q: Vec<f32> = (0..W * H).map(|i| codes[t][i % W]).collect();
        for (b, (v, name)) in [(red, "Red"), (q, "QA")].into_iter().enumerate() {
            let mut rb = ds.rasterband(b + 1).unwrap();
            rb.set_no_data_value(Some(f64::NAN)).unwrap();
            rb.set_description(name).unwrap();
            rb.write((0, 0), (W, H), &mut Buffer::new((W, H), v)).unwrap();
        }
        files.push(f.to_string_lossy().into_owned());
    }
    files
}

/// The median of Red of each column, under the rule and the classes.
fn medians(name: &str, rule: QaRule, mask: QaMask, codes: [[f32; W]; 3]) -> Vec<f32> {
    let dir = tmp(name);
    let files = series(&dir.join("in"), codes);
    let info = Arc::new(open_cube(&files, &BandSelection::default()).unwrap());
    let opts = CompOptions {
        method: Method::Median,
        bands: vec![1],
        names: vec!["Red".into()],
        qa_band: 2,
        qa_rule: rule,
        qa_mask: mask,
        info: false,
        block: 16,
        threads: 2,
        stem: "c".into(),
        ..Default::default()
    };
    let out = composite(&info, &opts, &dir.join("out"), &|_, _| {}, &AtomicBool::new(false)).unwrap();
    let ds = gdal::Dataset::open(&out.files[0]).unwrap();
    let v = ds.rasterband(1).unwrap().read_as::<f32>((0, 0), (W, H), (W, H), None).unwrap().data()[..W].to_vec();
    let _ = std::fs::remove_dir_all(&dir);
    v
}

fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x == y || (x.is_nan() && y.is_nan()))
}

#[test]
fn landsat_masks_snow_and_cirrus_by_default_and_keeps_water() {
    const CLEAR: f32 = 64.0;
    let (cloud, cirrus, snow, water) = (64.0 + 8.0, 64.0 + 4.0, 64.0 + 32.0, 64.0 + 128.0);
    // columns: 0 clear, snow, cirrus; 1 clear, water, cloud; 2 snow all dates; 3 water all dates; 4 not clear (bit 6
    // unset); 5 fill
    let codes = [
        [CLEAR, CLEAR, snow, water, 0.0, 1.0],
        [snow, water, snow, water, 0.0, 1.0],
        [cirrus, cloud, snow, water, 0.0, 1.0],
    ];
    let nan = f32::NAN;
    let got = medians("l-default", QaRule::LandsatC2, QaMask::DEFAULT, codes);
    assert!(same(&got, &[1.0, 1.5, nan, 2.0, nan, nan]), "{got:?}");
    // water too: the water dates go
    let water_too = QaMask::from_names(&["cloud", "shadow", "cirrus", "snow", "water"]).unwrap();
    let got = medians("l-water", QaRule::LandsatC2, water_too, codes);
    assert!(same(&got, &[1.0, 1.0, nan, nan, nan, nan]), "{got:?}");
    // only the cloud: snow and cirrus stay; a pixel not clear is cloud; the fill still goes
    let got = medians("l-cloud", QaRule::LandsatC2, QaMask::from_names(&["cloud"]).unwrap(), codes);
    assert!(same(&got, &[2.0, 1.5, 2.0, 2.0, nan, nan]), "{got:?}");
    // none: only the fill
    let got = medians("l-none", QaRule::LandsatC2, QaMask::NONE, codes);
    assert!(same(&got, &[2.0, 2.0, 2.0, 2.0, 2.0, nan]), "{got:?}");
}

#[test]
fn hls_masks_snow_and_cirrus_by_default_and_keeps_water() {
    let (cirrus, cloud, snow, water) = (1.0, 2.0, 16.0, 32.0);
    // columns: 0 clear, snow, cirrus; 1 clear, water, cloud; 2 snow all dates; 3 water all dates; 4 clear all dates;
    // 5 fill
    let codes = [
        [0.0, 0.0, snow, water, 0.0, 255.0],
        [snow, water, snow, water, 0.0, 255.0],
        [cirrus, cloud, snow, water, 0.0, 255.0],
    ];
    let nan = f32::NAN;
    let got = medians("h-default", QaRule::HlsFmask, QaMask::DEFAULT, codes);
    assert!(same(&got, &[1.0, 1.5, nan, 2.0, 2.0, nan]), "{got:?}");
    let got = medians("h-snow", QaRule::HlsFmask, QaMask::from_names(&["snow"]).unwrap(), codes);
    assert!(same(&got, &[2.0, 2.0, nan, 2.0, 2.0, nan]), "{got:?}");
}
