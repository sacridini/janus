//! A radar's passes kept by a series of files: from the metadata a catalog's series writes (JANUS_ORBIT), else from
//! a Sentinel-1 product's name.

use std::path::{Path, PathBuf};

use gdal::Metadata;
use janus_cube::{BandSelection, CubeInfo, open_cube};

/// Files of one band with the given names, each with its pass metadata when it has one.
fn series(tag: &str, files: &[(&str, Option<&str>)]) -> (PathBuf, CubeInfo) {
    let dir = std::env::temp_dir().join(format!("janus-cube-passes-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let drv = gdal::DriverManager::get_driver_by_name("GTiff").unwrap();
    for (name, pass) in files {
        let mut d = drv.create(dir.join(name), 4, 4, 1).unwrap();
        if let Some(p) = pass {
            d.set_metadata_item("JANUS_ORBIT", p, "").unwrap();
        }
    }
    let info = open(&dir);
    (dir, info)
}

fn open(dir: &Path) -> CubeInfo {
    open_cube(&[dir.to_string_lossy().into_owned()], &BandSelection::default()).unwrap()
}

fn passes(info: &CubeInfo) -> Vec<&str> {
    info.layers.iter().map(|l| l.pass.as_str()).collect()
}

#[test]
fn from_the_metadata() {
    let (d, a) = ("descending 83", "ascending 90");
    let (dir, info) = series(
        "metadata",
        &[
            ("s1_20220101.tif", Some(a)),
            ("s1_20220113.tif", Some(d)),
            ("s1_20220125.tif", None),
            ("s1_20220206.tif", Some(d)),
        ],
    );
    assert_eq!(passes(&info), [a, d, "", d]);
    // the most dates first; the date of unknown pass in none
    assert_eq!(info.passes(), [(d.to_string(), vec![1, 3]), (a.to_string(), vec![0])]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn one_pass_or_none_gives_no_passes() {
    let (dir, info) = series("one", &[("s1_20220101.tif", Some("descending 83")), ("s1_20220113.tif", None)]);
    assert!(info.passes().is_empty());
    let _ = std::fs::remove_dir_all(&dir);
    // a series that is not a radar's
    let (dir, info) = series("optical", &[("ndvi_20220101.tif", None), ("ndvi_20220113.tif", None)]);
    assert_eq!(passes(&info), ["", ""]);
    assert!(info.passes().is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn from_a_products_name() {
    // S1A: (41280 - 73) mod 175 + 1 = 83, (41805 - 73) mod 175 + 1 = 83; S1B: (30000 - 27) mod 175 + 1 = 49; S1C
    // left unknown; the metadata goes before the name
    let (dir, info) = series(
        "names",
        &[
            ("S1A_IW_GRDH_1SDV_20220102T094955_20220102T095020_041280_04E80F_rtc.tif", None),
            ("S1B_IW_GRDH_1SDV_20220114T094900_20220114T094925_030000_039420_ABCD.tif", None),
            ("s1a-iw-grd-vv-20220207t094954-20220207t095019-041805-04f9d4-001.tif", None),
            ("S1C_IW_GRDH_1SDV_20250301T094955_20250301T095020_001280_002A0F_1234.tif", None),
            ("S1A_IW_GRDH_1SDV_20250313T094955_20250313T095020_041280_04E80F_80DB.tif", Some("descending 83")),
        ],
    );
    assert_eq!(passes(&info), ["orbit 83", "orbit 49", "orbit 83", "", "descending 83"]);
    let _ = std::fs::remove_dir_all(&dir);
}
