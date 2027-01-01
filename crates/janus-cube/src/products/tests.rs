//! Small files of the products' layout, written here by GDAL's multidimensional netCDF driver.

use std::ffi::{CString, c_char};

use gdal_sys::{GDALDataType, GDALDimensionH, GDALExtendedDataTypeH, GDALGroupH, GDALMDArrayH};

use super::*;
use crate::{BandSelection, open_cube, open_raster};

fn c(s: &str) -> CString {
    CString::new(s).unwrap()
}

/// A netCDF-4 file with groups being written; every handle of it released at the end (netCDF writes the file only
/// once the last one is).
struct File {
    ds: gdal_sys::GDALDatasetH,
    root: GDALGroupH,
    groups: Vec<GDALGroupH>,
    dims: Vec<GDALDimensionH>,
    arrays: Vec<GDALMDArrayH>,
}

impl File {
    fn create(path: &Path) -> File {
        // (registers the drivers once, as the crate's other uses of GDAL do)
        let drv = gdal::DriverManager::get_driver_by_name("netCDF").expect("the netCDF driver (GDAL_DRIVER_PATH)");
        // SAFETY: a registered driver, C strings; released by `drop`.
        unsafe {
            let p = c(path.to_str().unwrap());
            let ds = gdal_sys::GDALCreateMultiDimensional(
                drv.c_driver(),
                p.as_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            );
            assert!(!ds.is_null());
            let root = gdal_sys::GDALDatasetGetRootGroup(ds);
            File { ds, root, groups: Vec::new(), dims: Vec::new(), arrays: Vec::new() }
        }
    }
}

impl Drop for File {
    fn drop(&mut self) {
        // SAFETY: handles of this file.
        unsafe {
            self.arrays.iter().for_each(|&a| gdal_sys::GDALMDArrayRelease(a));
            self.dims.iter().for_each(|&d| gdal_sys::GDALDimensionRelease(d));
            self.groups.iter().rev().for_each(|&g| gdal_sys::GDALGroupRelease(g));
            gdal_sys::GDALGroupRelease(self.root);
            gdal_sys::GDALClose(self.ds);
        }
    }
}

fn group(f: &mut File, parent: GDALGroupH, name: &str) -> GDALGroupH {
    // SAFETY: a live group.
    let g = unsafe { gdal_sys::GDALGroupCreateGroup(parent, c(name).as_ptr(), std::ptr::null_mut()) };
    assert!(!g.is_null(), "group {name}");
    f.groups.push(g);
    g
}

fn dim(f: &mut File, g: GDALGroupH, name: &str, n: usize) -> GDALDimensionH {
    let none = c("");
    // SAFETY: a live group.
    let d = unsafe {
        gdal_sys::GDALGroupCreateDimension(
            g,
            c(name).as_ptr(),
            none.as_ptr(),
            none.as_ptr(),
            n as u64,
            std::ptr::null_mut(),
        )
    };
    assert!(!d.is_null(), "dimension {name}");
    f.dims.push(d);
    d
}

fn number(t: GDALDataType::Type) -> GDALExtendedDataTypeH {
    // SAFETY: a numeric type.
    unsafe { gdal_sys::GDALExtendedDataTypeCreate(t) }
}

/// An array of `values` (converted by GDAL from float64 to `t`), with a no-data value if given.
fn array(
    f: &mut File,
    g: GDALGroupH,
    name: &str,
    dims: &[GDALDimensionH],
    t: GDALDataType::Type,
    values: &[f64],
    no_data: Option<f64>,
) -> GDALMDArrayH {
    let mut dims = dims.to_vec();
    // SAFETY: a live group and dimensions; the buffer holds the array's values.
    unsafe {
        let a = gdal_sys::GDALGroupCreateMDArray(
            g,
            c(name).as_ptr(),
            dims.len(),
            dims.as_mut_ptr(),
            number(t),
            std::ptr::null_mut(),
        );
        assert!(!a.is_null(), "array {name}");
        f.arrays.push(a);
        if let Some(v) = no_data {
            gdal_sys::GDALMDArraySetNoDataValueAsDouble(a, v);
        }
        let start = vec![0u64; dims.len()];
        let count: Vec<usize> = dims.iter().map(|&d| gdal_sys::GDALDimensionGetSize(d) as usize).collect();
        assert_eq!(count.iter().product::<usize>(), values.len(), "{name}");
        let ok = gdal_sys::GDALMDArrayWrite(
            a,
            start.as_ptr(),
            count.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            number(GDALDataType::GDT_Float64),
            values.as_ptr().cast(),
            std::ptr::null(),
            0,
        );
        assert_ne!(ok, 0, "write {name}");
        a
    }
}

fn numbers(a: GDALMDArrayH, name: &str, values: &[f64], t: GDALDataType::Type) {
    let n = [values.len() as u64];
    // SAFETY: a live array; the buffer holds n values.
    unsafe {
        let at =
            gdal_sys::GDALMDArrayCreateAttribute(a, c(name).as_ptr(), 1, n.as_ptr(), number(t), std::ptr::null_mut());
        assert!(!at.is_null(), "attribute {name}");
        assert_ne!(gdal_sys::GDALAttributeWriteDoubleArray(at, values.as_ptr(), values.len()), 0);
        gdal_sys::GDALAttributeRelease(at);
    }
}

fn text(s: &str) -> *const c_char {
    c(s).into_raw()
}

fn dir(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("janus_products_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

const W: usize = 5;
const H: usize = 4;
const NM: [f64; 6] = [450.0, 550.0, 650.0, 1350.0, 1450.0, 1650.0];

/// An EMIT-like file: a cube of (downtrack `lines`, crosstrack 4, 6 bands), the 4th band bad, and a GLT of 4 x 5 cells
/// with zeros (no pixel there). The raw value of band b at (line, sample) is 100 line + 10 sample + b.
fn emit(path: &Path, lines: usize) -> (Vec<i32>, Vec<i32>) {
    let mut f = File::create(path);
    let root = f.root;
    let (samples, bands) = (4, NM.len());
    let (dl, ds) = (dim(&mut f, root, "downtrack", lines), dim(&mut f, root, "crosstrack", samples));
    let db = dim(&mut f, root, "bands", bands);
    let values: Vec<f64> = (0..lines * samples * bands)
        .map(|i| {
            let (l, s, b) = (i / bands / samples, i / bands % samples, i % bands);
            (100 * l + 10 * s + b) as f64
        })
        .collect();
    array(&mut f, root, "reflectance", &[dl, ds, db], GDALDataType::GDT_Float32, &values, Some(-9999.0));
    let location = group(&mut f, root, "location");
    let (oy, ox) = (dim(&mut f, location, "ortho_y", H), dim(&mut f, location, "ortho_x", W));
    // 1-based sample and line of each cell, 0: none
    let gx: Vec<i32> = vec![0, 1, 2, 3, 4, 1, 2, 3, 4, 0, 4, 3, 2, 1, 1, 0, 0, 2, 2, 3];
    let gy: Vec<i32> = vec![0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 3, 3, 3, 3, 1, 0, 0, 2, 3, 1];
    for (name, v) in [("glt_x", &gx), ("glt_y", &gy)] {
        let v: Vec<f64> = v.iter().map(|&x| f64::from(x)).collect();
        array(&mut f, location, name, &[oy, ox], GDALDataType::GDT_Int32, &v, Some(0.0));
    }
    let params = group(&mut f, root, "sensor_band_parameters");
    array(&mut f, params, "wavelengths", &[db], GDALDataType::GDT_Float32, &NM, None);
    array(&mut f, params, "good_wavelengths", &[db], GDALDataType::GDT_Byte, &[1.0, 1.0, 1.0, 0.0, 1.0, 1.0], None);
    let gt = [-50.0, 0.001, 0.0, -10.0, 0.0, -0.001];
    let wkt = gdal::spatial_ref::SpatialRef::from_epsg(4326).unwrap().to_wkt().unwrap();
    // SAFETY: a live group.
    unsafe {
        let n = [6u64];
        let at = gdal_sys::GDALGroupCreateAttribute(
            f.root,
            c("geotransform").as_ptr(),
            1,
            n.as_ptr(),
            number(GDALDataType::GDT_Float64),
            std::ptr::null_mut(),
        );
        assert_ne!(gdal_sys::GDALAttributeWriteDoubleArray(at, gt.as_ptr(), 6), 0);
        gdal_sys::GDALAttributeRelease(at);
        let at = gdal_sys::GDALGroupCreateAttribute(
            f.root,
            c("spatial_ref").as_ptr(),
            0,
            std::ptr::null(),
            gdal_sys::GDALExtendedDataTypeCreateString(0),
            std::ptr::null_mut(),
        );
        assert_ne!(gdal_sys::GDALAttributeWriteString(at, text(&wkt)), 0);
        gdal_sys::GDALAttributeRelease(at);
    }
    (gx, gy)
}

#[test]
fn emit_opens_as_a_georeferenced_spectrum() {
    let d = dir("emit");
    let path = d.join("EMIT_L2A_RFL_001_20240404T161230_2409511_009.nc");
    let (gx, gy) = emit(&path, 5);
    let file = path.to_str().unwrap().to_string();
    let name = product_path(&file).expect("an EMIT file");
    assert_eq!(name, format!("SPECTRUM:\"{file}\":/reflectance"));
    assert_eq!(product_path(&name), Some(name.clone()));
    assert_eq!(product_path(&format!("NETCDF:\"{file}\":reflectance")), Some(name.clone()));
    assert_eq!(product_path(&format!("NETCDF:\"{file}\":/location/glt_x")), None);
    assert_eq!(crate::display_name(&name), "EMIT_L2A_RFL_001_20240404T161230_2409511_009");
    assert_eq!(crate::inputs::expand_inputs(std::slice::from_ref(&name)), [name.as_str()]);

    let info = open_cube(std::slice::from_ref(&file), &BandSelection::default()).unwrap();
    assert!(info.spectral);
    assert_eq!((info.width, info.height, info.t()), (W, H, 6));
    assert_eq!(info.md_variable, "reflectance");
    assert_eq!(info.crs_authority, "EPSG:4326");
    let gt = info.geo_transform.unwrap();
    assert!(gt.iter().zip([-50.0, 0.001, 0.0, -10.0, 0.0, -0.001]).all(|(a, b)| (a - b).abs() < 1e-9), "{gt:?}");
    assert_eq!(info.layers.iter().map(|l| l.time).collect::<Vec<_>>(), NM);

    // every cell through the GLT against the raw array, the bad band and the empty cells as no data
    let ds = open_raster(&name).unwrap();
    for b in 0..6 {
        let band = ds.rasterband(b + 1).unwrap();
        assert_eq!(band.no_data_value(), Some(-9999.0));
        let got = band.read_as::<f32>((0, 0), (W, H), (W, H), None).unwrap();
        for (i, &v) in got.data().iter().enumerate() {
            let want =
                if gx[i] == 0 || b == 3 { -9999.0 } else { (100 * (gy[i] - 1) + 10 * (gx[i] - 1) + b as i32) as f32 };
            assert_eq!(v, want, "band {b}, cell {i}");
        }
    }
    let mut reader = crate::CubeReader::new(std::sync::Arc::new(info.clone()));
    for (t, l) in info.layers.iter().enumerate() {
        let v = reader.read_pixel(t, 2, 1).unwrap();
        // cell (2, 1) is sample 3, line 2
        if l.band == 4 {
            assert!(v.is_nan(), "{v}");
        } else {
            assert_eq!(v, (100 + 20 + l.band - 1) as f32);
        }
    }
    every_band_together(&info, &name, &[(0, 0, W, H), (1, 1, 3, 2), (W - 1, H - 1, 1, 1), (0, 0, 1, H)]);
    // an index of the scene: one map, dated by the file's name
    let sel = BandSelection { band: 5, nd_band: 3, chosen: true, ..Default::default() };
    let index = open_cube(std::slice::from_ref(&file), &sel).unwrap();
    assert!(!index.spectral && index.time_is_date);
    assert_eq!(index.layers[0].label, "2024-04-04");

    // a VRT on disk cannot name the spectrum: a run takes the name itself, and other uses say why not
    assert_eq!(series_file(&info, 0), Some(name.as_str()));
    assert_eq!(series_file(&index, 0), None);
    let vrt = d.join("series.vrt").to_str().unwrap().to_string();
    assert!(crate::vrt::write_cube_vrt(&info, &vrt, 0, false).unwrap_err().contains("only Janus reads it"));

    // the calculator's VRTs would name it too
    use crate::calc::plan::{CalcLayer, Options, plan};
    let ls = [CalcLayer { name: "sp".into(), alias: "sp".into(), info: std::sync::Arc::new(info.clone()) }];
    let p = plan("sp * 2", &ls, &Options::default()).unwrap();
    let stop = std::sync::atomic::AtomicBool::new(false);
    let written = p.write("sp * 2", &ls, &Options::default(), &d.join("calc"), &|_, _| {}, &stop);
    assert!(written.err().is_some_and(|e| e.contains("only Janus reads it")));
    let _ = std::fs::remove_dir_all(&d);
}

/// Fewer lines than samples: GDAL 3.11 would drop the samples past the number of lines, so the file opens by its
/// variables, not as a spectrum with holes.
#[test]
fn a_short_emit_granule_is_not_taken() {
    let d = dir("short");
    let path = d.join("EMIT_L2A_RFL_001_20240404T161230_2409511_010.nc");
    emit(&path, 3);
    assert_eq!(product_path(path.to_str().unwrap()), None);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn an_ordinary_netcdf_is_not_a_product() {
    let d = dir("plain");
    let path = d.join("climate.nc");
    {
        let mut f = File::create(&path);
        let root = f.root;
        let (t, y, x) = (dim(&mut f, root, "time", 2), dim(&mut f, root, "y", 2), dim(&mut f, root, "x", 3));
        array(&mut f, root, "reflectance", &[t, y, x], GDALDataType::GDT_Float32, &[1.0; 12], None);
    }
    let file = path.to_str().unwrap();
    assert_eq!(product_path(file), None);
    assert_eq!(product_path(&format!("NETCDF:\"{file}\":reflectance")), None);
    // refused by the extension, before anything is opened or asked for
    assert_eq!(product_path("https://example.invalid/a.tif"), None);
    let _ = std::fs::remove_dir_all(&d);
}

/// A Tanager-like file: the grid's array of (6 bands, 3, 4) with wavelengths, the 4th band bad. (GDAL takes the
/// georeference from HDF-EOS's metadata, a fixed-length string this writer cannot make: the real file has it.)
#[test]
fn tanager_opens_as_a_spectrum() {
    let d = dir("tanager");
    let path = d.join("20250311_061550_53_4001_ortho_sr_hdf5.h5");
    {
        let mut f = File::create(&path);
        let mut g = f.root;
        for name in ["HDFEOS", "GRIDS", "HYP", "Data Fields"] {
            g = group(&mut f, g, name);
        }
        let (b, y, x) = (dim(&mut f, g, "Band", 6), dim(&mut f, g, "YDim", 3), dim(&mut f, g, "XDim", 4));
        let values: Vec<f64> = (0..72).map(f64::from).collect();
        let a = array(&mut f, g, "surface_reflectance", &[b, y, x], GDALDataType::GDT_Float32, &values, Some(-9999.0));
        numbers(a, "wavelengths", &NM, GDALDataType::GDT_Float64);
        numbers(a, "good_wavelength", &[1.0, 1.0, 1.0, 0.0, 1.0, 1.0], GDALDataType::GDT_Int32);
    }
    let file = path.to_str().unwrap().to_string();
    let name = product_path(&file).expect("a Tanager file");
    assert!(name.ends_with(":/HDFEOS/GRIDS/HYP/Data_Fields/surface_reflectance"), "{name}");
    assert_eq!(
        product_path(&format!("HDF5:\"{file}\"://HDFEOS/GRIDS/HYP/Data_Fields/surface_reflectance")),
        Some(name.clone())
    );

    let info = open_cube(std::slice::from_ref(&file), &BandSelection::default()).unwrap();
    assert!(info.spectral);
    assert_eq!((info.width, info.height, info.t()), (4, 3, 6));
    assert_eq!(info.driver, "HDF5");
    assert_eq!(info.layers[0].time, 450.0);
    assert_eq!(info.layers[5].time, 1650.0);
    let mut reader = crate::CubeReader::new(std::sync::Arc::new(info.clone()));
    for (t, l) in info.layers.iter().enumerate() {
        let v = reader.read_pixel(t, 1, 2).unwrap();
        if l.band == 4 {
            assert!(v.is_nan(), "{v}");
        } else {
            assert_eq!(v, ((l.band - 1) * 12 + 2 * 4 + 1) as f32);
        }
    }
    every_band_together(&info, &name, &[(0, 0, 4, 3), (1, 1, 2, 2), (3, 2, 1, 1), (0, 0, 1, 3)]);
    let _ = std::fs::remove_dir_all(&d);
}

/// The bands read together (ProductCube, and the reader's sample_pixels) against each band read by itself, bit for
/// bit, over windows of the map.
fn every_band_together(info: &crate::CubeInfo, name: &str, windows: &[(usize, usize, usize, usize)]) {
    assert!(crate::interleaved_blocks(info).is_some(), "read together");
    let ds = open_raster(name).unwrap();
    let mut cube = ProductCube::open(name).expect("read together");
    let nb = ds.raster_count();
    assert_eq!(cube.bands(), nb);
    let mut reader = crate::CubeReader::new(std::sync::Arc::new(info.clone()));
    let mut one = crate::CubeReader::new(std::sync::Arc::new(info.clone()));
    for &(x, y, w, h) in windows {
        let n = w * h;
        for bands in [0..nb, 1..nb.min(4), nb - 1..nb] {
            let mut got = vec![0f32; bands.len() * n];
            assert!(cube.read_window(bands.clone(), (x, y, w, h), &mut got));
            for (k, b) in bands.clone().enumerate() {
                let want = ds.rasterband(b + 1).unwrap().read_as::<f32>((x as isize, y as isize), (w, h), (w, h), None);
                let want: Vec<u32> = want.unwrap().data().iter().map(|v| v.to_bits()).collect();
                let got: Vec<u32> = got[k * n..(k + 1) * n].iter().map(|v| v.to_bits()).collect();
                assert_eq!(got, want, "band {b} of window {x} {y} {w} {h}");
            }
        }
        // scattered pixels, out of order, through the reader: the quantity of every layer
        let pixels: Vec<(usize, usize)> = (0..n).rev().step_by(2).map(|i| (x + i % w, y + i / w)).collect();
        assert!(reader.sample_pixels(&pixels));
        let mut got = vec![0f32; pixels.len()];
        for t in 0..info.t() {
            assert!(reader.sampled_values(t, &mut got));
            for (&(px, py), v) in pixels.iter().zip(&got) {
                let want = one.read_pixel(t, px, py).unwrap();
                assert_eq!(v.to_bits(), want.to_bits(), "layer {t} at {px} {py}");
            }
        }
    }
    let mut out = vec![0f32; nb];
    assert!(!cube.read_window(0..nb, (info.width, 0, 1, 1), &mut out), "outside the map");
}

/// The real files, given in JANUS_EMIT_FILE and JANUS_TANAGER_FILE (a path or a URL): how they open and how long a
/// pixel's spectrum takes. `cargo test -p janus-cube real_products -- --ignored --nocapture`.
#[test]
#[ignore = "needs the products' files"]
fn real_products() {
    crate::remote::configure_remote_access();
    for var in ["JANUS_EMIT_FILE", "JANUS_TANAGER_FILE"] {
        let Ok(file) = std::env::var(var) else { continue };
        let t0 = std::time::Instant::now();
        let info = std::sync::Arc::new(open_cube(&[file], &BandSelection::default()).unwrap());
        println!("{var}: opened in {:?}", t0.elapsed());
        println!("  {} | {} | {}", info.description, info.crs_authority, info.driver);
        println!("  {} x {}, {} layers, {:?}", info.width, info.height, info.t(), info.geo_transform);
        println!("  spectral {}, {} to {}", info.spectral, info.layers[0].label, info.layers[info.t() - 1].label);
        let ds = open_raster(&info.layers[0].path).unwrap();
        println!("  block {:?}", ds.rasterband(1).unwrap().block_size());
        println!("  read by a Zeit run under its name: {}", series_file(&info, 0).is_some());
        let names = crate::multidim::list_variables(&crate::multidim::container_of(&info.first_path));
        println!("  variables: {:?}; shown: {}", names.iter().map(|v| &v.name).collect::<Vec<_>>(), info.md_variable);
        drop(ds);
        let mut reader = crate::CubeReader::new(info.clone());
        let (px, py) = (info.width / 2, info.height / 2);
        for run in ["first", "again"] {
            let t0 = std::time::Instant::now();
            let v: Vec<f32> = (0..info.t()).map(|t| reader.read_pixel(t, px, py).unwrap_or(f32::NAN)).collect();
            let valid = v.iter().filter(|x| x.is_finite()).count();
            println!("  pixel ({px}, {py}) {run}: {:?}, {valid} values, {:?}...", t0.elapsed(), &v[..5]);
        }
        let t0 = std::time::Instant::now();
        let mut buf = vec![0f32; 256 * 256];
        let t = info.t() / 8;
        assert!(reader.read_window(t, (px - 128, py - 128, 256, 256), &mut buf, (256, 256)));
        println!("  256 x 256 of {}: {:?}", info.layers[t].label, t0.elapsed());
        let t0 = std::time::Instant::now();
        let mut buf = vec![0f32; (info.width / 4) * (info.height / 4)];
        let size = (info.width / 4, info.height / 4);
        assert!(reader.read_window(t, (0, 0, info.width, info.height), &mut buf, size));
        println!("  whole band at 1/4: {:?}", t0.elapsed());
        // every band read together as band by band: the map's corners and edges, the middle, some bands, the bad
        // ones among them
        let name = info.layers[0].path.clone();
        let ds = open_raster(&name).unwrap();
        let mut cube = ProductCube::open(&name).expect("read together");
        let nb = cube.bands();
        let (w, h) = (info.width, info.height);
        let windows = [
            (0, 0, 64, 64),
            (w - 64, h - 64, 64, 64),
            (w / 2 - 100, h / 2 - 60, 200, 120),
            (0, h / 2, w, 3),
            (w / 3, 0, 5, h),
            (px, py, 1, 1),
        ];
        let mut bad = 0;
        let (mut empty, mut values) = (0, 0);
        for (x, y, ww, wh) in windows {
            let n = ww * wh;
            let mut got = vec![0f32; nb * n];
            let t0 = std::time::Instant::now();
            assert!(cube.read_window(0..nb, (x, y, ww, wh), &mut got));
            println!("  {ww} x {wh} at ({x}, {y}), every band: {:?}", t0.elapsed());
            for b in (0..nb).step_by(11).chain([nb - 1, nb / 2 - 1, 127, 130, 190, 200]) {
                let band = ds.rasterband(b + 1).unwrap();
                let want = band.read_as::<f32>((x as isize, y as isize), (ww, wh), (ww, wh), None).unwrap();
                let nd = band.no_data_value().unwrap() as f32;
                for (p, (a, b_)) in got[b * n..(b + 1) * n].iter().zip(want.data()).enumerate() {
                    assert_eq!(a.to_bits(), b_.to_bits(), "band {b}, pixel {p} of {x} {y} {ww} {wh}");
                }
                let none = got[b * n..(b + 1) * n].iter().filter(|&&v| v == nd).count();
                empty += none;
                values += n - none;
                bad += usize::from(none == n);
            }
        }
        println!("  identical: {values} values, {empty} no data, {bad} windows of a band without any");
        for run in ["first", "again"] {
            let t0 = std::time::Instant::now();
            assert!(reader.sample_pixels(&[(px, py)]));
            let mut v = [0f32];
            let got: Vec<f32> = (0..info.t())
                .map(|t| {
                    assert!(reader.sampled_values(t, &mut v));
                    v[0]
                })
                .collect();
            println!("  pixel together {run}: {:?}", t0.elapsed());
            for (t, v) in got.iter().enumerate() {
                assert_eq!(v.to_bits(), reader.read_pixel(t, px, py).unwrap().to_bits(), "layer {t}");
            }
        }
    }
}
