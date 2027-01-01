//! Hyperspectral products whose file does not open as a georeferenced spectrum by itself: NASA EMIT L1B / L2A
//! NetCDF (the cube in the sensor's geometry, with a geometry lookup table, GLT) and Planet Tanager's ortho HDF5
//! (HDF-EOS grids, the wavelengths under names of their own). Janus opens them by a dataset name of its own,
//! `SPECTRUM:"<file or /vsicurl/...>":/<array>`, which only `open_raster` understands (GDAL and other programs do
//! not), and which `product_path` makes from the file or from the array's subdataset name.
//!
//! EMIT: the array orthorectified exactly by its GLT (GDAL's resampled view of a multidimensional array, seen as a
//! classic dataset; its bands at the water absorptions come out as no data). Tanager: an in-memory VRT over the
//! HDF5 subdataset, each band with its wavelength, the bad ones (`good_wavelength=0`, their values junk) without a
//! source, so they read as no data. Nothing is written to disk.

use std::ffi::{CStr, c_char};
use std::path::Path;

use gdal::errors::{GdalError, Result};
use gdal::{Dataset, DatasetOptions, GdalOpenFlags, Metadata};

pub(crate) mod bulk;

pub use bulk::ProductCube;

use crate::multidim::Multidim;
use crate::remote::{dataset_file, gdal_path, is_remote_path};

const PREFIX: &str = "SPECTRUM:\"";

/// EMIT's arrays of (downtrack, crosstrack, bands), the first one a file has being the one opened.
const EMIT_ARRAYS: [&str; 3] = ["reflectance", "radiance", "reflectance_uncertainty"];
const EMIT_WAVELENGTHS: &str = "sensor_band_parameters/wavelengths";
/// Tanager's ortho grid: surface reflectance, or radiance in the radiance product.
const TANAGER_ARRAYS: [&str; 2] =
    ["HDFEOS/GRIDS/HYP/Data_Fields/surface_reflectance", "HDFEOS/GRIDS/HYP/Data_Fields/toa_radiance"];
const TANAGER_NODATA: f64 = -9999.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Product {
    Emit,
    Tanager,
}

/// Whether the path is a spectrum of a product under Janus's own name.
pub fn is_product(path: &str) -> bool {
    path.starts_with(PREFIX)
}

/// Whether a band of the product's spectrum costs a small part of reading them all (Tanager's chunks, of 14 bands
/// each): a tile of one date is then read by itself rather than every date's with it.
pub fn reads_bands_apart(name: &str) -> bool {
    split(name).is_some_and(|(_, a)| TANAGER_ARRAYS.contains(&a))
}

/// A refusal for what cannot read such a name, naming `tool`.
pub fn refusal(tool: &str) -> String {
    format!(
        "{tool} does not read the spectrum of an EMIT or Tanager file as it is (only Janus reads it); export the \
         bands you need to a GeoTIFF first"
    )
}

/// The file and the array (without its leading slash) of a product's name.
fn split(name: &str) -> Option<(&str, &str)> {
    let rest = name.strip_prefix(PREFIX)?;
    let end = rest.find('"')?;
    Some((&rest[..end], rest[end + 1..].trim_start_matches([':', '/'])))
}

/// The array of a product's name ("reflectance"), as the container's list of variables names it.
pub fn product_array(name: &str) -> Option<&str> {
    split(name).map(|s| s.1)
}

/// The GDAL driver of the file behind a product's name (its dataset may be a view without one).
pub fn driver_name(name: &str) -> &'static str {
    if split(name).is_some_and(|(_, a)| TANAGER_ARRAYS.contains(&a)) { "HDF5" } else { "netCDF" }
}

/// The product's name for an input that is an EMIT NetCDF or a Tanager ortho HDF5 (a local file or a URL), or the
/// subdataset name of one of their spectra (NETCDF:"f.nc":reflectance); None for everything else. Files of other
/// extensions are refused without being opened.
pub fn product_path(input: &str) -> Option<String> {
    let path = gdal_path(input);
    if is_product(&path) {
        return Some(path);
    }
    let file = dataset_file(&path);
    let wanted = if file == path {
        None
    } else if path.starts_with("NETCDF:\"") || path.starts_with("HDF5:\"") {
        Some(path[path.find('"')? + file.len() + 2..].trim_start_matches([':', '/']))
    } else {
        return None;
    };
    let lower = file.split('?').next().unwrap_or("").to_ascii_lowercase();
    if ![".nc", ".h5", ".he5"].iter().any(|e| lower.ends_with(e)) {
        return None;
    }
    if !is_remote_path(file) && !Path::new(file).is_file() {
        return None;
    }
    let md = Multidim::open(file)?;
    let array = match wanted {
        Some(a) => product_of(&md, a).map(|_| a.to_string())?,
        None => EMIT_ARRAYS.iter().chain(&TANAGER_ARRAYS).find(|a| product_of(&md, a).is_some())?.to_string(),
    };
    Some(format!("{PREFIX}{file}\":/{array}"))
}

/// Which product's spectrum the array is, if any.
fn product_of(md: &Multidim, array: &str) -> Option<Product> {
    // a file without these groups is not an error to report
    // SAFETY: GDAL's handler stack of this thread, popped below.
    unsafe { gdal_sys::CPLPushErrorHandler(Some(gdal_sys::CPLQuietErrorHandler)) };
    let product = arrays_product(md, array);
    unsafe { gdal_sys::CPLPopErrorHandler() };
    product
}

fn arrays_product(md: &Multidim, array: &str) -> Option<Product> {
    if EMIT_ARRAYS.contains(&array) {
        let bands = shape(md, EMIT_WAVELENGTHS)?;
        let cube = shape(md, array)?;
        let glt = shape(md, "location/glt_x").is_some() && shape(md, "location/glt_y").is_some();
        // GDAL 3.11 drops, without a word, the pixels whose glt_x is over the number of rows: a granule with fewer
        // rows than columns opens by its variables instead, as any NetCDF
        let whole = cube.len() == 3 && cube[0] >= cube[1];
        (glt && whole && bands.len() == 1 && cube[2] == bands[0]).then_some(Product::Emit)
    } else if TANAGER_ARRAYS.contains(&array) {
        let dims = shape(md, array)?;
        (dims.len() == 3).then_some(Product::Tanager)
    } else {
        None
    }
}

/// The dimensions' sizes of an array; None without the array.
fn shape(md: &Multidim, array: &str) -> Option<Vec<u64>> {
    md.with_array(array, |arr| {
        // SAFETY: the dimensions are GDAL's, released here.
        unsafe {
            let mut n = 0usize;
            let dims = gdal_sys::GDALMDArrayGetDimensions(arr, &mut n);
            if dims.is_null() {
                return Vec::new();
            }
            let out = (0..n).map(|i| gdal_sys::GDALDimensionGetSize(*dims.add(i))).collect();
            gdal_sys::GDALReleaseDimensions(dims, n);
            out
        }
    })
}

/// A 1-D array's values as float64.
fn values(md: &Multidim, array: &str) -> Option<Vec<f64>> {
    let n = usize::try_from(*shape(md, array)?.first()?).ok()?;
    md.with_array(array, |arr| {
        let (start, count) = ([0u64], [n]);
        let mut out = vec![0f64; n];
        // SAFETY: the buffer holds the n values read, of the type given (released after).
        unsafe {
            let kind = gdal_sys::GDALExtendedDataTypeCreate(gdal_sys::GDALDataType::GDT_Float64);
            let ok = gdal_sys::GDALMDArrayRead(
                arr,
                start.as_ptr(),
                count.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                kind,
                out.as_mut_ptr().cast(),
                std::ptr::null(),
                0,
            );
            gdal_sys::GDALExtendedDataTypeRelease(kind);
            (ok != 0).then_some(out)
        }
    })
    .flatten()
}

/// The wavelengths (nm) of a product whose dataset's bands do not carry them (EMIT); None for other names.
pub(crate) fn wavelengths(name: &str) -> Option<Vec<f64>> {
    let (file, array) = split(name)?;
    if !EMIT_ARRAYS.contains(&array) {
        return None;
    }
    values(&Multidim::open(file)?, EMIT_WAVELENGTHS)
}

fn failed(method_name: &'static str, what: &str) -> GdalError {
    // SAFETY: GDAL's own message buffer.
    let last = unsafe { CStr::from_ptr(gdal_sys::CPLGetLastErrorMsg()) }.to_string_lossy().into_owned();
    GdalError::NullPointer { method_name, msg: if last.is_empty() { what.into() } else { format!("{what}: {last}") } }
}

/// The names of the bands of a product's layers, for `write_cube_vrt` and the like: when the layers are the
/// spectrum's bands as they are, all of them in order, the name itself stands for the series (a VRT on disk could
/// not name it).
pub fn series_file(info: &crate::CubeInfo, source_band: i32) -> Option<&str> {
    let path = &info.layers.first()?.path;
    let plain = info
        .layers
        .iter()
        .enumerate()
        .all(|(i, l)| &l.path == path && l.band == i as i32 + 1 && l.meta.scale == 1.0 && l.meta.offset == 0.0);
    (is_product(path) && source_band <= 0 && info.expr.is_none() && plain).then_some(path.as_str())
}

/// The dataset of a product's name (see the module).
pub(crate) fn open(name: &str) -> Result<Dataset> {
    let Some((file, array)) = split(name) else { return Err(failed("SPECTRUM", "not a spectrum's name")) };
    let product = Multidim::open(file).and_then(|md| product_of(&md, array).map(|p| (md, p)));
    match product {
        Some((md, Product::Emit)) => orthorectified(&md, array),
        Some((_, Product::Tanager)) => tanager(file, array),
        None => Err(failed("SPECTRUM", "not an EMIT or Tanager spectrum")),
    }
}

/// EMIT's array on its WGS 84 grid, by its GLT: rows the latitudes, columns the longitudes, a band each wavelength.
/// The classic dataset keeps the arrays it reads alive, so every handle of ours is released.
fn orthorectified(md: &Multidim, array: &str) -> Result<Dataset> {
    let h = md.with_array(array, |arr| {
        // no new dimensions: a null for each of the three
        let keep = [std::ptr::null_mut(); 3];
        // SAFETY: the view and the classic dataset are made from a live array; the view is released once the
        // dataset holds it.
        unsafe {
            let view = gdal_sys::GDALMDArrayGetResampled(
                arr,
                keep.len(),
                keep.as_ptr(),
                gdal_sys::GDALRIOResampleAlg::GRIORA_NearestNeighbour,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            );
            if view.is_null() {
                return std::ptr::null_mut();
            }
            // the view's dimensions are (lat, lon, bands): x is the second, y the first
            let ds = gdal_sys::GDALMDArrayAsClassicDataset(view, 1, 0);
            gdal_sys::GDALMDArrayRelease(view);
            ds
        }
    });
    match h {
        // SAFETY: a new dataset, owned by the caller.
        Some(h) if !h.is_null() => Ok(unsafe { Dataset::from_c_dataset(h) }),
        _ => Err(failed("GDALMDArrayAsClassicDataset", "the GLT could not be applied")),
    }
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// Tanager's grid as an in-memory VRT over the HDF5 subdataset.
fn tanager(file: &str, array: &str) -> Result<Dataset> {
    let source = format!("HDF5:\"{file}\"://{array}");
    let opts = || DatasetOptions {
        open_flags: GdalOpenFlags::GDAL_OF_RASTER | GdalOpenFlags::GDAL_OF_READONLY,
        ..Default::default()
    };
    let src = Dataset::open_ex(&source, opts())?;
    let (w, h) = src.raster_size();
    let mut x = format!("<VRTDataset rasterXSize=\"{w}\" rasterYSize=\"{h}\">\n");
    let wkt = src.projection();
    if !wkt.is_empty() {
        x += &format!("  <SRS>{}</SRS>\n", xml_escape(&wkt));
    }
    if let Ok(gt) = src.geo_transform() {
        let gt: Vec<String> = gt.iter().map(|v| crate::multidim::format_g(*v, 17)).collect();
        x += &format!("  <GeoTransform>{}</GeoTransform>\n", gt.join(", "));
    }
    for b in 1..=src.raster_count() {
        let band = src.rasterband(b)?;
        let (bx, by) = band.block_size();
        // SAFETY: a static name of a type.
        let kind = unsafe { gdal_name(gdal_sys::GDALGetDataTypeName(band.band_type() as _)) };
        x += &format!("  <VRTRasterBand dataType=\"{kind}\" band=\"{b}\" blockXSize=\"{bx}\" blockYSize=\"{by}\">\n");
        x += &format!("    <NoDataValue>{TANAGER_NODATA}</NoDataValue>\n");
        if let Some(nm) = band.metadata_item("wavelengths", "") {
            let units = band.metadata_item("wavelengths_units", "").unwrap_or_else(|| "nm".into());
            x += &format!(
                "    <Metadata>\n      <MDI key=\"wavelength\">{}</MDI>\n      <MDI key=\"wavelength_units\">{}</MDI>\n\
                 \x20   </Metadata>\n",
                xml_escape(&nm),
                xml_escape(&units)
            );
        }
        let good = band.metadata_item("good_wavelength", "").is_none_or(|g| g.trim() != "0");
        if good {
            x += &format!(
                "    <SimpleSource>\n      <SourceFilename relativeToVRT=\"0\">{}</SourceFilename>\n      \
                 <SourceBand>{b}</SourceBand>\n    </SimpleSource>\n",
                xml_escape(&source)
            );
        }
        x += "  </VRTRasterBand>\n";
    }
    x += "</VRTDataset>\n";
    Dataset::open_ex(&x, opts())
}

/// # Safety
/// `s` is null or a C string.
unsafe fn gdal_name(s: *const c_char) -> String {
    if s.is_null() {
        return "Float32".into();
    }
    // SAFETY: as the caller says.
    unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
}

#[cfg(test)]
mod tests;
