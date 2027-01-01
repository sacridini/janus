//! Every band of a product's pixels in one read (crate::interleaved_blocks): a band read by itself costs a large
//! part of reading them all (Tanager's chunks hold 14 bands each; EMIT's array is pixel-interleaved, seen through
//! its GLT band by band), so a window's bands are read together from the array, and EMIT's pixels are placed by its
//! GLT here. The values are those each band of `open_raster` gives: no data where the GLT has no pixel and in the
//! bad bands.

use std::ops::Range;
use std::sync::{Arc, Mutex, Weak};

use super::*;
use crate::BandMeta;
use crate::raw_blocks::SysBuf;

/// Tanager's blocks are as wide as this (a whole number of chunks), EMIT's are squares of this side.
const TANAGER_BLOCK_WIDTH: usize = 800;
const EMIT_BLOCK: usize = 256;

/// One read of EMIT's array holds this many bytes at most.
const EMIT_READ_BYTES: usize = 16 << 20;

/// What does not change between readers of a file: the bands and their no data, the good ones, EMIT's GLT.
struct Geometry {
    product: Product,
    bands: usize,
    width: usize,
    height: usize,
    good: Vec<bool>,
    metas: Vec<BandMeta>,
    /// EMIT's GLT: the sample and line (from 1, 0: none) of each cell, row by row, and the array's lines and samples
    glt: Option<(Vec<i32>, Vec<i32>, usize, usize)>,
}

/// The geometry of the files read last (shared by the readers of a series, dropped with them).
static GEOMETRIES: Mutex<Vec<(String, Weak<Geometry>)>> = Mutex::new(Vec::new());

/// A product's spectrum open to read several bands of some pixels, or of a window, in one read of the file.
pub struct ProductCube {
    /// holds the array's file open (closed after the array: Drop)
    _md: Multidim,
    array: gdal_sys::GDALMDArrayH,
    geometry: Arc<Geometry>,
    /// the rows of a chunk of the array (Tanager)
    chunk_rows: usize,
    data: SysBuf,
}

// SAFETY: as a GDAL dataset, the handles may move between threads but are not shared by them (&mut reads).
unsafe impl Send for ProductCube {}

impl Drop for ProductCube {
    fn drop(&mut self) {
        // SAFETY: opened by open_array, released before `_md` closes its dataset.
        unsafe { gdal_sys::GDALMDArrayRelease(self.array) };
    }
}

/// The array of a product's name, and which product it is.
fn open_array(name: &str) -> Option<(Multidim, Product, &str)> {
    let (file, array) = split(name)?;
    let md = Multidim::open(file)?;
    let product = product_of(&md, array)?;
    Some((md, product, array))
}

/// A block (w, h) and its bytes as every band in float32.
type Block = ((usize, usize), u64);

/// The blocks of the files asked about last: asked on every series read, where opening a remote file again would cost
/// requests.
static BLOCKS: Mutex<Vec<(String, Block)>> = Mutex::new(Vec::new());

/// The block of a product's spectrum read together (w, h) and its bytes as every band in float32; None if its values
/// are not exact in float32 (then band by band).
pub(crate) fn block(name: &str) -> Option<Block> {
    if let Some((_, b)) = BLOCKS.lock().unwrap().iter().find(|(n, _)| n == name) {
        return Some(*b);
    }
    let b = file_block(name)?;
    let mut all = BLOCKS.lock().unwrap();
    if all.len() >= 8 {
        all.remove(0);
    }
    all.push((name.to_string(), b));
    Some(b)
}

fn file_block(name: &str) -> Option<Block> {
    let (md, product, array) = open_array(name)?;
    let dims = shape(&md, array)?;
    let chunk = md.with_array(array, |arr| exact_in_f32(arr).then(|| chunk(arr)))??;
    let dims: Vec<usize> = dims.iter().map(|&d| d as usize).collect();
    let (block, bands) = match product {
        Product::Emit => {
            // the map is the GLT's grid
            let grid = shape(&md, "location/glt_x")?;
            let [h, w] = grid[..] else { return None };
            ((EMIT_BLOCK.min(w as usize), EMIT_BLOCK.min(h as usize)), dims[2])
        }
        Product::Tanager => {
            let (w, h) = (dims[2], dims[1]);
            // chunks of rows and columns; without them, 50 rows
            let (cy, cx) = match chunk[..] {
                [_, cy, cx] if cy > 0 && cx > 0 => (cy, cx),
                _ => (50, w),
            };
            ((((TANAGER_BLOCK_WIDTH / cx).max(1) * cx).min(w), cy.min(h)), dims[0])
        }
    };
    Some((block, (block.0 * block.1 * bands * 4) as u64))
}

/// The sizes of the array's chunks (a dimension without them is 0 or absent).
fn chunk(arr: gdal_sys::GDALMDArrayH) -> Vec<usize> {
    let mut n = 0usize;
    // SAFETY: a live array; GDAL's list of n sizes, freed here.
    unsafe {
        let p = gdal_sys::GDALMDArrayGetBlockSize(arr, &mut n);
        let sizes = if p.is_null() {
            Vec::new()
        } else {
            std::slice::from_raw_parts(p, n).iter().map(|&s| s as usize).collect()
        };
        gdal_sys::VSIFree(p.cast());
        sizes
    }
}

/// Whether every value of the array is the same in float32.
fn exact_in_f32(arr: gdal_sys::GDALMDArrayH) -> bool {
    use gdal_sys::GDALDataType as T;
    // SAFETY: a live array; its type released here.
    let kind = unsafe {
        let t = gdal_sys::GDALMDArrayGetDataType(arr);
        let kind = gdal_sys::GDALExtendedDataTypeGetNumericDataType(t);
        gdal_sys::GDALExtendedDataTypeRelease(t);
        kind
    };
    matches!(kind, T::GDT_Byte | T::GDT_Int8 | T::GDT_UInt16 | T::GDT_Int16 | T::GDT_Float32)
}

/// A numeric attribute's values; None without it.
fn attribute_values(arr: gdal_sys::GDALMDArrayH, name: &std::ffi::CStr) -> Option<Vec<f64>> {
    // SAFETY: a live array; the attribute and its values released here.
    unsafe {
        let at = gdal_sys::GDALMDArrayGetAttribute(arr, name.as_ptr());
        if at.is_null() {
            return None;
        }
        let mut n = 0usize;
        let p = gdal_sys::GDALAttributeReadAsDoubleArray(at, &mut n);
        let out = (!p.is_null()).then(|| std::slice::from_raw_parts(p, n).to_vec());
        gdal_sys::VSIFree(p.cast());
        gdal_sys::GDALAttributeRelease(at);
        out
    }
}

/// A hyperslab of an array into `out`, as `kind`, the last dimension varying fastest.
fn read_slab<T>(
    array: gdal_sys::GDALMDArrayH,
    start: &[u64],
    count: &[usize],
    kind: gdal_sys::GDALDataType::Type,
    out: &mut [T],
) -> bool {
    assert!(out.len() >= count.iter().product::<usize>() && start.len() == count.len());
    // SAFETY: the buffer holds the hyperslab's values of the type given (asserted above).
    unsafe {
        let t = gdal_sys::GDALExtendedDataTypeCreate(kind);
        let ok = gdal_sys::GDALMDArrayRead(
            array,
            start.as_ptr(),
            count.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            t,
            out.as_mut_ptr().cast(),
            std::ptr::null(),
            0,
        );
        gdal_sys::GDALExtendedDataTypeRelease(t);
        ok != 0
    }
}

fn geometry(name: &str, md: &Multidim, product: Product, array: &str) -> Option<Geometry> {
    // the bands' no data, scale and offset, as the dataset Janus opens gives them
    let ds = crate::open_raster(name).ok()?;
    let (width, height) = ds.raster_size();
    let bands = ds.raster_count();
    let metas: Vec<BandMeta> =
        (1..=bands).map(|b| ds.rasterband(b).map(|rb| crate::band_meta(&rb))).collect::<Result<_>>().ok()?;
    if metas.iter().any(|m| m.no_data.is_none()) {
        return None;
    }
    let dims: Vec<usize> = shape(md, array)?.iter().map(|&d| d as usize).collect();
    let (good, glt) = match product {
        Product::Emit => {
            let good = values(md, "sensor_band_parameters/good_wavelengths");
            let (lines, samples) = (dims[0], dims[1]);
            if dims[2] != bands {
                return None;
            }
            let grid = |which: &str| -> Option<Vec<i32>> {
                let s = shape(md, which)?;
                if s[..] != [height as u64, width as u64] {
                    return None;
                }
                let mut out = vec![0i32; width * height];
                let ok = md.with_array(which, |a| {
                    read_slab(a, &[0, 0], &[height, width], gdal_sys::GDALDataType::GDT_Int32, &mut out)
                })?;
                ok.then_some(out)
            };
            (good, Some((grid("location/glt_x")?, grid("location/glt_y")?, lines, samples)))
        }
        Product::Tanager => {
            if dims[..] != [bands, height, width] {
                return None;
            }
            // (the file's "good_wavelengths", which GDAL hands to each band as "good_wavelength")
            let good = md.with_array(array, |a| {
                [c"good_wavelengths", c"good_wavelength"].iter().find_map(|name| attribute_values(a, name))
            })?;
            (good, None)
        }
    };
    let good = (0..bands).map(|b| good.as_ref().and_then(|g| g.get(b)).is_none_or(|&g| g != 0.0)).collect();
    Some(Geometry { product, bands, width, height, good, metas, glt })
}

impl ProductCube {
    /// The spectrum of a product's name; None if it cannot be read so (its bands one by one then).
    pub fn open(name: &str) -> Option<ProductCube> {
        let (md, product, array) = open_array(name)?;
        let known = GEOMETRIES.lock().unwrap().iter().find(|(n, _)| n == name).and_then(|(_, g)| g.upgrade());
        let geometry = match known {
            Some(g) => g,
            None => {
                let g = Arc::new(geometry(name, &md, product, array)?);
                let mut all = GEOMETRIES.lock().unwrap();
                all.retain(|(n, g)| n != name && g.strong_count() > 0);
                all.push((name.to_string(), Arc::downgrade(&g)));
                g
            }
        };
        let handle = md.open_array(array)?;
        let chunk_rows = chunk(handle).get(1).copied().filter(|&c| c > 0).unwrap_or(50);
        let cube = ProductCube { _md: md, array: handle, geometry, chunk_rows, data: SysBuf::new() };
        exact_in_f32(cube.array).then_some(cube)
    }

    pub fn bands(&self) -> usize {
        self.geometry.bands
    }

    /// Whether each band is good (a bad one is no data everywhere).
    pub fn good(&self) -> &[bool] {
        &self.geometry.good
    }

    /// Each band's no data, scale and offset.
    pub(crate) fn metas(&self) -> &[BandMeta] {
        &self.geometry.metas
    }

    /// The rows of a window `w` wide to read at once with read_window, each read in pieces ending at a multiple of
    /// them: Tanager's chunks' rows, else as many as 64 MB hold.
    pub fn rows_at_once(&self, w: usize) -> usize {
        let g = &self.geometry;
        match g.product {
            Product::Tanager => self.chunk_rows.max(1),
            Product::Emit => ((64 << 20) / (w.max(1) * g.bands.max(1) * 4)).max(1),
        }
    }

    /// The bands `bands` (from 0) of the window (x, y, w, h), `out[(b * h + row) * w + col]`, as `read` gives them.
    /// False if it fails or the window is not inside the map.
    pub fn read_window(
        &mut self,
        bands: Range<usize>,
        (x, y, w, h): (usize, usize, usize, usize),
        out: &mut [f32],
    ) -> bool {
        let pixels: Vec<(usize, usize)> = (y..y + h).flat_map(|r| (x..x + w).map(move |c| (c, r))).collect();
        self.read(bands, &pixels, out)
    }

    /// The bands `bands` (from 0) of the pixels (x, y) of the map: `out[b * n + p]` band b of pixel p, as the band
    /// read by itself gives it, in one read of the file (its chunks or lines around the pixels). False if it fails.
    pub(crate) fn read(&mut self, bands: Range<usize>, pixels: &[(usize, usize)], out: &mut [f32]) -> bool {
        let g = &self.geometry;
        let (n, nb) = (pixels.len(), bands.len());
        if bands.end > g.bands || out.len() < nb * n || pixels.iter().any(|&(x, y)| x >= g.width || y >= g.height) {
            return false;
        }
        if n == 0 || nb == 0 {
            return true;
        }
        match g.product {
            Product::Emit => self.read_emit(bands, pixels, out),
            Product::Tanager => self.read_tanager(bands, pixels, out),
        }
    }

    /// Tanager's array is (band, y, x): the rectangle around the pixels, every band of it at once.
    fn read_tanager(&mut self, bands: Range<usize>, pixels: &[(usize, usize)], out: &mut [f32]) -> bool {
        let g = self.geometry.clone();
        let (n, nb) = (pixels.len(), bands.len());
        let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
        for &(x, y) in pixels {
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
        }
        let (w, h) = (x1 - x0, y1 - y0);
        let data = self.data.floats(nb * h * w);
        let start = [bands.start as u64, y0 as u64, x0 as u64];
        if !read_slab(self.array, &start, &[nb, h, w], gdal_sys::GDALDataType::GDT_Float32, data) {
            return false;
        }
        let at: Vec<usize> = pixels.iter().map(|&(x, y)| (y - y0) * w + x - x0).collect();
        for (k, b) in bands.enumerate() {
            let row = &mut out[k * n..(k + 1) * n];
            if g.good[b] {
                let plane = &data[k * h * w..(k + 1) * h * w];
                for (v, &i) in row.iter_mut().zip(&at) {
                    *v = plane[i];
                }
            } else {
                row.fill(g.metas[b].no_data.unwrap_or(f64::NAN) as f32);
            }
        }
        true
    }

    /// EMIT's array is (line, sample, band): the samples the pixels fall on by the GLT, some lines at a time.
    fn read_emit(&mut self, bands: Range<usize>, pixels: &[(usize, usize)], out: &mut [f32]) -> bool {
        let g = self.geometry.clone();
        let Some((gx, gy, lines, samples)) = &g.glt else { return false };
        let (n, nb) = (pixels.len(), bands.len());
        for (k, b) in bands.clone().enumerate() {
            out[k * n..(k + 1) * n].fill(g.metas[b].no_data.unwrap_or(f64::NAN) as f32);
        }
        // (line, sample, pixel) of the pixels with a source, in the array's order
        let mut source: Vec<(u32, u32, u32)> = Vec::with_capacity(n);
        for (p, &(x, y)) in pixels.iter().enumerate() {
            let i = y * g.width + x;
            let (s, l) = (gx[i], gy[i]);
            if s > 0 && l > 0 && s as usize <= *samples && l as usize <= *lines {
                source.push((l as u32 - 1, s as u32 - 1, p as u32));
            }
        }
        source.sort_unstable();
        let mut i = 0;
        while i < source.len() {
            // the lines read at once: while their samples' rectangle holds little but the pixels' runs
            let l0 = source[i].0;
            let (mut smin, mut smax, mut used, mut l1, mut j) = (u32::MAX, 0, 0usize, l0, i);
            while j < source.len() {
                let line = source[j].0;
                let end = j + source[j..].partition_point(|s| s.0 == line);
                let (a, b) = (source[j].1, source[end - 1].1);
                let (lo, hi) = (smin.min(a), smax.max(b));
                let area = (hi - lo + 1) as usize * (line - l0 + 1) as usize;
                let runs = used + (b - a + 1) as usize;
                if j > i && (area > runs + runs / 4 + 64 || area * nb * 4 > EMIT_READ_BYTES) {
                    break;
                }
                (smin, smax, used, l1, j) = (lo, hi, runs, line, end);
            }
            let (sw, nl) = ((smax - smin + 1) as usize, (l1 - l0 + 1) as usize);
            let data = self.data.floats(nl * sw * nb);
            let start = [u64::from(l0), u64::from(smin), bands.start as u64];
            if !read_slab(self.array, &start, &[nl, sw, nb], gdal_sys::GDALDataType::GDT_Float32, data) {
                return false;
            }
            // 16 pixels at a time, band by band: each band's values written side by side
            for chunk in source[i..j].chunks(16) {
                for (k, b) in bands.clone().enumerate() {
                    if !g.good[b] {
                        continue;
                    }
                    let row = &mut out[k * n..(k + 1) * n];
                    for &(l, s, p) in chunk {
                        row[p as usize] = data[((l - l0) as usize * sw + (s - smin) as usize) * nb + k];
                    }
                }
            }
            i = j;
        }
        true
    }
}
