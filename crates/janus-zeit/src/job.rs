//! A tool over a window of the series (the bridge's `job` mode: run_raster, Inputs, Outputs): the shown series
//! (with its normalized difference and quality band applied) and the mapped bands read in full-width row bands,
//! the next band read while the tool computes this one, and the maps written as GeoTIFFs as the bridge wrote
//! them (float32 with NaN, or int16 with a scale; series outputs one band per date, an output with its own bands
//! one per label the tool gave). The spec is the bridge's.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use gdal::raster::{Buffer, RasterCreationOptions};
use gdal::{Dataset, DriverManager, Metadata};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use janus_cube::products::ProductCube;
use janus_cube::{QaMask, QaRule};

use crate::manifest::{Output, Tool, manifest};
use crate::pixel::{Params, PixelInput, Shown};

/// What Janus sends for a run (the bridge's job spec; job.json in the run's folder).
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct JobSpec {
    pub tool: String,
    #[serde(default)]
    pub params: BTreeMap<String, Value>,
    /// the shown band of each date (a VRT of T bands)
    #[serde(default)]
    pub input: String,
    /// the normalized difference's other band, and the quality band (raw codes)
    #[serde(default)]
    pub nd_input: Option<String>,
    #[serde(default)]
    pub qa_input: Option<String>,
    #[serde(default)]
    pub qa_rule: Option<String>,
    /// the quality band's classes that mask: "default" (cloud, shadow, cirrus, snow), "none" or names joined by
    /// commas; absent = the default
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qa_mask: Option<String>,
    /// multiband tools: each mapped role's band
    #[serde(default)]
    pub bands: BTreeMap<String, String>,
    /// a tool on every band of the series (SNIC): the name of each role's band
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub band_names: BTreeMap<String, String>,
    #[serde(default)]
    pub nodata: Option<f64>,
    #[serde(default)]
    pub years: Vec<f64>,
    #[serde(default)]
    pub days: Option<Vec<i64>>,
    /// Janus's date labels: the band descriptions of series outputs
    #[serde(default)]
    pub labels: Option<Vec<String>>,
    #[serde(default)]
    pub shown: Option<Shown>,
    #[serde(default)]
    pub map_year: Option<f64>,
    /// x0, y0, x1, y1 in the input's pixels
    #[serde(default)]
    pub window: Option<[usize; 4]>,
    #[serde(default)]
    pub output_dir: String,
    /// CPU threads (Settings); none or <= 0: not limited
    #[serde(default)]
    pub threads: Option<i64>,
    /// each date's sensor in FORCE's names ("" where none is known), for the tools that depend on it (Tasseled Cap,
    /// spectral adjustment)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sensors: Vec<String>,
    /// each date's Sentinel-2 granule metadata (MTD_TL.xml: hrefs or paths; several for a date of several tiles, none
    /// where a date has no metadata), for NBAR with its angles from them (`granules::of_series`)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub granules: Vec<Vec<String>>,
    /// each date's sun as its files say it (STAC, Landsat MTL, acquisition time), for the topographic correction
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub suns: Vec<crate::sun::SunHint>,
    /// a categorical layer's classes: the names and colours of its class series outputs ("uint16")
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub classes: Vec<ClassDef>,
    /// a map on the input's grid (band 1; a rasterized vector layer): its pixels 0 or without a value left out,
    /// missing at every date
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask: Option<String>,
    /// pixels whose class is known (the Classification window's samples): a clustering (SOM, k-means) names its
    /// clusters by the samples in them
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub samples: Vec<SamplePixel>,
    /// a second series a tool reads besides the active one (ImproPhe's coarse series), on its own grid and dates
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub other: Option<OtherSeries>,
    /// a scene of one band per wavelength (a hyperspectral image), for a tool that reads its bands as those of one
    /// date (MNF): `input` holds them, and the series' dates are empty
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spectrum: Option<Spectrum>,
}

/// The bands of a spectrum, in the order of their wavelengths.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct Spectrum {
    /// each one's band of `input` (from 1)
    pub bands: Vec<usize>,
    /// nm
    pub wavelengths: Vec<f64>,
    /// "641.3 nm"
    pub names: Vec<String>,
    /// the scene's date, when its name has one
    #[serde(default)]
    pub date: Option<String>,
}

/// A series besides the run's own (ImproPhe's coarse one): every band of each date as a VRT of its dates, and its
/// dates. It keeps its own grid (same CRS as the run's series) and axis: the tool puts it on the run's grid.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct OtherSeries {
    /// the series' name (its layer's)
    #[serde(default)]
    pub name: String,
    /// one VRT of the dates for each band of a date, in the band order
    pub inputs: Vec<String>,
    /// the name of each band of a date ("" where none is known), one per input
    #[serde(default)]
    pub band_names: Vec<String>,
    /// decimal year of each date
    pub years: Vec<f64>,
    /// days since 1970-01-01 of each date, when the series has real dates
    #[serde(default)]
    pub days: Option<Vec<i64>>,
    /// Janus's label of each date: the band descriptions of the output
    #[serde(default)]
    pub labels: Option<Vec<String>>,
}

/// A pixel of a sample: its column and row in the input, its class and its place (the pixels of a place count as
/// one sample together).
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct SamplePixel {
    pub x: usize,
    pub y: usize,
    pub class: String,
    pub place: usize,
}

/// A class of a categorical layer: its value, name and colour.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
pub struct ClassDef {
    pub value: i32,
    pub name: String,
    pub color: [u8; 3],
}

/// The classes' names and colours on a band of classes: an attribute table (value, name, red, green, blue; what
/// Janus and QGIS read on any file, GDAL then gives no category names), and a colour table on a single band
/// (GeoTIFF keeps none on several).
fn describe_classes(band: &mut gdal::raster::RasterBand, classes: &[ClassDef], single: bool) {
    use gdal::raster::{ColorEntry, ColorTable};
    use gdal_sys::GDALRATFieldType::{GFT_Integer, GFT_String};
    use gdal_sys::GDALRATFieldUsage::{GFU_Blue, GFU_Green, GFU_MinMax, GFU_Name, GFU_Red};
    use std::ffi::CString;
    let classes: Vec<&ClassDef> = classes.iter().filter(|c| (0..65535).contains(&c.value)).collect();
    if classes.is_empty() {
        return;
    }
    if single {
        let mut ct = ColorTable::default();
        for c in &classes {
            let [r, g, b] = c.color.map(i16::from);
            ct.set_color_entry(c.value as u16, &ColorEntry::rgba(r, g, b, 255));
        }
        band.set_color_table(&ct);
    }
    // SAFETY: the table lives until the call returns; GDAL copies it.
    unsafe {
        let rat = gdal_sys::GDALCreateRasterAttributeTable();
        for (name, kind, usage) in [
            (c"Value", GFT_Integer, GFU_MinMax),
            (c"Class", GFT_String, GFU_Name),
            (c"Red", GFT_Integer, GFU_Red),
            (c"Green", GFT_Integer, GFU_Green),
            (c"Blue", GFT_Integer, GFU_Blue),
        ] {
            gdal_sys::GDALRATCreateColumn(rat, name.as_ptr(), kind, usage);
        }
        gdal_sys::GDALRATSetRowCount(rat, classes.len() as i32);
        for (row, c) in classes.iter().enumerate() {
            let row = row as i32;
            let name = CString::new(c.name.clone()).unwrap_or_default();
            gdal_sys::GDALRATSetValueAsInt(rat, row, 0, c.value);
            gdal_sys::GDALRATSetValueAsString(rat, row, 1, name.as_ptr());
            for (k, &v) in c.color.iter().enumerate() {
                gdal_sys::GDALRATSetValueAsInt(rat, row, 2 + k as i32, i32::from(v));
            }
        }
        gdal_sys::GDALSetDefaultRAT(band.c_rasterband(), rat);
        gdal_sys::GDALDestroyRasterAttributeTable(rat);
    }
}

impl JobSpec {
    /// The classes of the quality band that mask (the default when the spec names none or names them wrongly).
    pub fn qa_mask(&self) -> QaMask {
        self.qa_mask.as_deref().and_then(|t| QaMask::parse(t).ok()).unwrap_or_default()
    }

    /// Zeit's n_jobs.
    pub fn n_jobs(&self) -> i32 {
        match self.threads {
            Some(n) if n > 0 => n as i32,
            _ => -1,
        }
    }

    /// The series' context (dates, what is shown) as a pixel input without values.
    pub fn context(&self) -> PixelInput {
        PixelInput {
            years: self.years.clone(),
            days: self.days.clone(),
            shown: self.shown.clone(),
            map_year: self.map_year,
            qa_rule: self.qa_rule.clone(),
            sensors: self.sensors.clone(),
            granules: self.granules.clone(),
            ..Default::default()
        }
    }
}

/// A window of rows: the shown series and, for multiband tools, the mapped bands and the quality codes; each
/// [T][pixels] (pixels row by row), NaN = missing.
#[derive(Clone, Debug, Default)]
pub struct Chunk {
    pub t: usize,
    pub h: usize,
    pub w: usize,
    pub stack: Vec<f64>,
    pub bands: BTreeMap<String, Vec<f64>>,
    pub qa: Option<Vec<f64>>,
}

impl Chunk {
    pub fn pixels(&self) -> usize {
        self.h * self.w
    }

    /// [T][P] -> [P][T] (Zeit's batches take the pixels' series one after the other).
    pub fn by_pixel(&self, a: &[f64]) -> Vec<f64> {
        let (t, n) = (self.t, self.pixels());
        let mut out = vec![0.0; a.len()];
        for i in 0..t {
            for p in 0..n {
                out[p * t + i] = a[i * n + p];
            }
        }
        out
    }

    /// One pixel's series and bands, as a pixel run gets them.
    pub fn pixel_input(&self, ctx: &PixelInput, p: usize) -> PixelInput {
        let n = self.pixels();
        let col = |a: &[f64]| (0..self.t).map(|i| a[i * n + p]).collect::<Vec<f64>>();
        PixelInput {
            values: col(&self.stack),
            bands: self.bands.iter().map(|(r, a)| (r.clone(), col(a))).collect(),
            qa: self.qa.as_deref().map(col),
            ..ctx.clone()
        }
    }
}

/// What a run shares between its chunks: the series' context and what a tool decides once per job (the
/// reflectance units), and the model a tool fits first (a SOM's).
#[derive(Default)]
pub struct JobCtx {
    pub input: PixelInput,
    pub n_jobs: i32,
    pub cache: Mutex<BTreeMap<String, String>>,
    pub model: Option<Value>,
}

impl JobCtx {
    /// A value decided once per job (zeit_common's ctx["cache"]).
    pub fn once(&self, key: &str, f: impl FnOnce() -> String) -> String {
        let mut c = self.cache.lock().unwrap();
        c.entry(key.to_string()).or_insert_with(f).clone()
    }
}

/// A tool's maps of a chunk by output id: [pixels] for a map, [T][pixels] for a series.
pub type ChunkOut = BTreeMap<String, Vec<f64>>;

/// The observations the quality rule keeps, under the classes of `mask` (NaN codes unusable; the bridge's
/// qa_usable). A rule the quality rules do not name keeps everything finite.
pub fn qa_usable(rule: Option<&str>, mask: QaMask, qa: f64) -> bool {
    let ok = qa.is_finite() && qa >= 0.0;
    let code = if ok { qa as u32 } else { 0 };
    let keep = match rule.and_then(QaRule::from_id) {
        Some(r) => r.usable_with(code, mask),
        None => true,
    };
    ok && keep
}

// ---------------------------------------------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------------------------------------------

pub(crate) struct Inputs {
    spec: JobSpec,
    pub(crate) input: Source,
    nd: Option<Source>,
    qa: Option<Source>,
    bands: Vec<(String, Source)>,
    mask: Option<Dataset>,
    /// NBAR with Sentinel-2's angles: the metadata of each date, the angles made for any window
    s2: Option<crate::granules::Angles>,
}

fn open(path: &str) -> Result<Dataset, String> {
    // (a series' file may be an EMIT or Tanager spectrum, which GDAL alone does not open)
    janus_cube::open_raster(path).map_err(|e| format!("{path}: {e}"))
}

/// A dataset opened once per reading thread: its bands (a file per date, most often compressed) read on several
/// cores at once.
pub(crate) struct Source {
    handles: Vec<Dataset>,
    /// an EMIT or Tanager spectrum: its bands read together rather than one by one
    spectrum: Option<ProductCube>,
}

impl Source {
    fn open(path: &str, threads: usize) -> Result<Source, String> {
        let first = open(path)?;
        let spectrum = janus_cube::products::is_product(path).then(|| ProductCube::open(path)).flatten();
        // (a spectrum's bands are read together, by one thread)
        let k = if spectrum.is_some() { 1 } else { threads.clamp(1, first.raster_count().max(1)) };
        let mut handles = vec![first];
        for _ in 1..k {
            handles.push(open(path)?);
        }
        Ok(Source { handles, spectrum })
    }

    pub(crate) fn ds(&self) -> &Dataset {
        &self.handles[0]
    }

    /// Every band of a window as float64, [band][pixels]; unless `raw`, the dataset's NoData and non-finite values
    /// NaN (the bridge's `_read`).
    fn read(&mut self, x0: usize, y0: usize, w: usize, h: usize, raw: bool) -> Result<Vec<f64>, String> {
        let n = self.ds().raster_count();
        if let Some(out) = self.spectrum_planes(1..n + 1, x0, y0, w, h, raw) {
            return Ok(out);
        }
        if self.handles.len() == 1 {
            return read(self.ds(), 1..=n, x0, y0, w, h, raw);
        }
        let per = n.div_ceil(self.handles.len());
        let parts: Vec<Result<Vec<f64>, String>> = janus_gdal::thread::scope(|s| {
            let running: Vec<_> = self
                .handles
                .iter_mut()
                .enumerate()
                .filter(|(i, _)| i * per < n)
                .map(|(i, ds)| {
                    let ds: &mut Dataset = ds;
                    s.spawn(move || read(ds, i * per + 1..=((i + 1) * per).min(n), x0, y0, w, h, raw))
                })
                .collect();
            running.into_iter().map(|r| r.join().unwrap_or_else(|_| Err("reading failed".into()))).collect()
        });
        let mut out = Vec::with_capacity(n * w * h);
        for part in parts {
            out.extend(part?);
        }
        Ok(out)
    }

    /// The bands of some dates (from 0) over a window, a date's [pixels] each, NaN as `read` without `raw` gives
    /// them: a spectrum's consecutive dates in one read, else date by date.
    fn dates(&mut self, dates: &[usize], x0: usize, y0: usize, w: usize, h: usize) -> Result<Vec<Vec<f64>>, String> {
        let mut out = Vec::with_capacity(dates.len());
        let mut i = 0;
        while i < dates.len() {
            let mut j = i + 1;
            while j < dates.len() && dates[j] == dates[j - 1] + 1 {
                j += 1;
            }
            match self.spectrum_planes(dates[i] + 1..dates[j - 1] + 2, x0, y0, w, h, false) {
                Some(all) => out.extend(all.chunks(w * h).map(<[f64]>::to_vec)),
                None => {
                    for &d in &dates[i..j] {
                        out.push(read(self.ds(), d + 1..=d + 1, x0, y0, w, h, false)?);
                    }
                }
            }
            i = j;
        }
        Ok(out)
    }

    /// The bands `bands` (from 1) of a spectrum over a window as float64, [band][pixels], as `read` gives them band
    /// by band, read together some rows at a time; None if this is not a spectrum, or it fails (then band by band).
    fn spectrum_planes(
        &mut self,
        bands: std::ops::Range<usize>,
        x0: usize,
        y0: usize,
        w: usize,
        h: usize,
        raw: bool,
    ) -> Option<Vec<f64>> {
        let cube = self.spectrum.as_mut()?;
        if bands.start < 1 || bands.end - 1 > cube.bands() || w * h == 0 {
            return None;
        }
        let nodata = self.handles[0]
            .rasterbands()
            .skip(bands.start - 1)
            .take(bands.len())
            .map(|b| Some(b.ok()?.no_data_value().filter(|v| v.is_finite())))
            .collect::<Option<Vec<_>>>()?;
        let (nb, n, rows) = (bands.len(), w * h, cube.rows_at_once(w));
        let mut out = vec![0f64; nb * n];
        let mut piece = Vec::new();
        let mut y = y0;
        while y < y0 + h {
            let end = ((y / rows + 1) * rows).min(y0 + h);
            let len = (end - y) * w;
            piece.resize(nb * len, 0f32);
            if !cube.read_window(bands.start - 1..bands.end - 1, (x0, y, w, end - y), &mut piece) {
                return None;
            }
            for (k, part) in piece.chunks(len).enumerate() {
                let nd = if raw { None } else { nodata[k] };
                let at = k * n + (y - y0) * w;
                for (o, &v) in out[at..at + len].iter_mut().zip(part) {
                    let v = f64::from(v);
                    *o = if !raw && (nd == Some(v) || !v.is_finite()) { f64::NAN } else { v };
                }
            }
            y = end;
        }
        Some(out)
    }
}

/// The bytes of a strip of rows a spectrum's reader keeps.
const SPECTRUM_STRIP_BYTES: usize = 256 << 20;

/// Every band of a spectrum over windows that follow each other downwards, read a strip of rows at a time: a few rows
/// at a time would read a product's chunks, or a file's blocks, again and again. NaN as `read_dates` gives it.
pub(crate) struct SpectrumReader {
    source: Source,
    mask: Option<Dataset>,
    /// the bands of the file (from 0) a window gives, in this order
    picked: Vec<usize>,
    strip: Option<Strip>,
}

/// The rows a spectrum's reader keeps.
struct Strip {
    /// its first row, its rows, and its columns (first and number)
    first: usize,
    len: usize,
    columns: (usize, usize),
    /// every band of the file, [band][pixels]
    values: Vec<f64>,
}

impl SpectrumReader {
    /// A reader of the bands `picked` (from 0, places in the spectrum) of the spec's spectrum.
    pub(crate) fn new(spec: &JobSpec, picked: &[usize]) -> Result<SpectrumReader, String> {
        let spectrum = spec.spectrum.as_ref().ok_or("no spectrum")?;
        let threads = match spec.n_jobs() {
            n if n > 0 => n as usize,
            _ => std::thread::available_parallelism().map_or(4, |n| n.get()),
        };
        let source = Source::open(&spec.input, threads.min(8))?;
        let count = source.ds().raster_count();
        let picked: Vec<usize> = picked
            .iter()
            .map(|&k| spectrum.bands.get(k).filter(|&&b| b >= 1 && b <= count).map(|&b| b - 1))
            .collect::<Option<_>>()
            .ok_or_else(|| format!("ValueError: the spectrum's bands are not those of {}", spec.input))?;
        let (w, h) = source.ds().raster_size();
        let mask = match spec.mask.as_deref() {
            Some(p) => {
                let m = open(p)?;
                if m.raster_size() != (w, h) {
                    let (mw, mh) = m.raster_size();
                    return Err(format!("ValueError: the mask {p} is {mw} x {mh}, the input {w} x {h}"));
                }
                Some(m)
            }
            None => None,
        };
        Ok(SpectrumReader { source, mask, picked, strip: None })
    }

    pub(crate) fn ds(&self) -> &Dataset {
        self.source.ds()
    }

    /// The bands a product's file marks as bad (no data everywhere), by place in the window's bands.
    pub(crate) fn bad_bands(&self) -> Option<Vec<bool>> {
        let good = self.source.spectrum.as_ref()?.good();
        Some(self.picked.iter().map(|&b| !good.get(b).copied().unwrap_or(true)).collect())
    }

    /// The bands of a window as float64, [band][pixels].
    pub(crate) fn read(&mut self, x0: usize, y0: usize, w: usize, h: usize) -> Result<Vec<f64>, String> {
        let (count, height) = (self.source.ds().raster_count(), self.source.ds().raster_size().1);
        let align = self.source.spectrum.as_ref().map_or(1, |c| c.rows_at_once(w));
        let rows = (SPECTRUM_STRIP_BYTES / (count * w * 8).max(1) / align).max(1) * align;
        let n = w * h;
        let mut out = vec![0.0; self.picked.len() * n];
        let mut y = y0;
        while y < y0 + h {
            let kept =
                self.strip.as_ref().is_some_and(|s| s.columns == (x0, w) && (s.first..s.first + s.len).contains(&y));
            if !kept {
                let first = y / rows * rows;
                let len = rows.min(height.saturating_sub(first)).max(y + 1 - first);
                self.strip = None;
                let values = self.source.read(x0, first, w, len, false)?;
                self.strip = Some(Strip { first, len, columns: (x0, w), values });
            }
            let Some(Strip { first, len, values, .. }) = &self.strip else { break };
            let end = (first + len).min(y0 + h);
            let part = (end - y) * w;
            for (k, &b) in self.picked.iter().enumerate() {
                let from = (b * len + (y - first)) * w;
                let to = k * n + (y - y0) * w;
                out[to..to + part].copy_from_slice(&values[from..from + part]);
            }
            y = end;
        }
        if let Some(m) = &self.mask {
            let keep = read(m, 1..=1, x0, y0, w, h, false)?;
            for (p, k) in keep.iter().enumerate() {
                if k.is_nan() || *k == 0.0 {
                    out.iter_mut().skip(p).step_by(n).for_each(|v| *v = f64::NAN);
                }
            }
        }
        Ok(out)
    }
}

/// The bands `bands` (1-based) of a window as float64, [band][pixels] (see `Source::read`).
pub(crate) fn read(
    ds: &Dataset,
    bands: std::ops::RangeInclusive<usize>,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    raw: bool,
) -> Result<Vec<f64>, String> {
    let mut out = Vec::with_capacity(bands.clone().count() * w * h);
    for b in bands {
        let band = ds.rasterband(b).map_err(|e| e.to_string())?;
        let buf: Buffer<f64> =
            band.read_as((x0 as isize, y0 as isize), (w, h), (w, h), None).map_err(|e| e.to_string())?;
        let nodata = if raw { None } else { band.no_data_value().filter(|v| v.is_finite()) };
        out.extend(buf.data().iter().map(|&v| {
            if raw {
                v
            } else if nodata == Some(v) || !v.is_finite() {
                f64::NAN
            } else {
                v
            }
        }));
    }
    Ok(out)
}

impl Inputs {
    pub(crate) fn new(spec: &JobSpec) -> Result<Inputs, String> {
        let threads = match spec.n_jobs() {
            n if n > 0 => n as usize,
            _ => std::thread::available_parallelism().map_or(4, |n| n.get()),
        };
        let open = |path: &str| Source::open(path, threads);
        let input = open(&spec.input)?;
        let input_ds = input.ds();
        let t = spec.years.len();
        if input_ds.raster_count() != t {
            return Err(format!("ValueError: input has {} bands but {t} dates were given", input_ds.raster_count()));
        }
        let (w, h) = input_ds.raster_size();
        let matching = |name: &str, src: Source| -> Result<Source, String> {
            let ds = src.ds();
            let (sw, sh) = ds.raster_size();
            if ds.raster_count() != t || sw != w || sh != h {
                return Err(format!(
                    "ValueError: {name} does not match the input ({} bands, {sw} x {sh})",
                    ds.raster_count()
                ));
            }
            Ok(src)
        };
        let nd = spec.nd_input.as_deref().map(|p| open(p).and_then(|d| matching("nd_input", d))).transpose()?;
        let qa = spec.qa_input.as_deref().map(|p| open(p).and_then(|d| matching("qa_input", d))).transpose()?;
        let bands = spec
            .bands
            .iter()
            .map(|(r, p)| open(p).and_then(|d| matching(&format!("band:{r}"), d)).map(|d| (r.clone(), d)))
            .collect::<Result<_, _>>()?;
        let mask = match spec.mask.as_deref() {
            Some(p) => {
                let m = self::open(p)?;
                if m.raster_size() != (w, h) {
                    let (mw, mh) = m.raster_size();
                    return Err(format!("ValueError: the mask {p} is {mw} x {mh}, the input {w} x {h}"));
                }
                Some(m)
            }
            None => None,
        };
        // NBAR's angles from each date's granule metadata, on the input's grid
        let mut s2 = None;
        if spec.tool == "nbar" {
            let p = Params::with_defaults("nbar", &spec.params).unwrap_or_default();
            if crate::nbar::sentinel2(&p) {
                let gt = input
                    .ds()
                    .geo_transform()
                    .map_err(|e| format!("ValueError: NBAR: the input has no geotransform ({e})"))?;
                s2 = Some(
                    crate::granules::Angles::new(
                        &spec.granules,
                        spec.days.as_deref(),
                        t,
                        p.str("view_band"),
                        &input.ds().projection(),
                        gt,
                    )
                    .map_err(|e| format!("ValueError: NBAR: {e}"))?,
                );
            }
        }
        Ok(Inputs { spec: spec.clone(), input, nd, qa, bands, mask, s2 })
    }

    /// The shown series of a window (normalized difference, quality mask) and its bands and codes.
    pub(crate) fn read(&mut self, x0: usize, y0: usize, w: usize, h: usize) -> Result<Chunk, String> {
        let mut stack = self.input.read(x0, y0, w, h, true)?;
        let nodata = self.spec.nodata;
        for v in stack.iter_mut() {
            if nodata == Some(*v) || !v.is_finite() {
                *v = f64::NAN;
            }
        }
        let qa = self.qa.as_mut().map(|d| d.read(x0, y0, w, h, true)).transpose()?;
        if let Some(nd) = &mut self.nd {
            let b = nd.read(x0, y0, w, h, false)?;
            for (a, b) in stack.iter_mut().zip(&b) {
                let s = *a + b;
                *a = if s != 0.0 { (*a - b) / s } else { f64::NAN };
            }
        }
        if let Some(q) = &qa {
            let rule = self.spec.qa_rule.as_deref();
            for (v, &code) in stack.iter_mut().zip(q) {
                if !qa_usable(rule, self.spec.qa_mask(), code) {
                    *v = f64::NAN;
                }
            }
        }
        let mut bands: BTreeMap<String, Vec<f64>> = self
            .bands
            .iter_mut()
            .map(|(r, d)| d.read(x0, y0, w, h, false).map(|a| (r.clone(), a)))
            .collect::<Result<_, _>>()?;
        if let Some(s2) = &self.s2 {
            bands.extend(s2.planes([x0, y0, w, h])?.into_iter().map(|(r, v)| (r.to_string(), v)));
        }
        let mut masked: Vec<&mut Vec<f64>> = std::iter::once(&mut stack).chain(bands.values_mut()).collect();
        self.mask_out(x0, y0, w, h, &mut masked)?;
        Ok(Chunk { t: self.spec.years.len(), h, w, stack, bands, qa })
    }

    /// The number of dates.
    pub(crate) fn dates(&self) -> usize {
        self.spec.years.len()
    }

    /// The mask's pixels 0 or without a value: missing at every date of each array ([T][pixels]).
    fn mask_out(&self, x0: usize, y0: usize, w: usize, h: usize, arrays: &mut [&mut Vec<f64>]) -> Result<(), String> {
        if let Some(m) = &self.mask {
            let keep = read(m, 1..=1, x0, y0, w, h, false)?;
            let n = w * h;
            for (p, k) in keep.iter().enumerate() {
                if k.is_nan() || *k == 0.0 {
                    for a in arrays.iter_mut() {
                        a.iter_mut().skip(p).step_by(n).for_each(|v| *v = f64::NAN);
                    }
                }
            }
        }
        Ok(())
    }

    /// The mapped bands of some roles only, over a window, as `read` gives them (a tool's first pass over the
    /// window, such as NBAR's scene means, does not need the others).
    pub(crate) fn read_roles(
        &mut self,
        roles: &[&str],
        x0: usize,
        y0: usize,
        w: usize,
        h: usize,
    ) -> Result<BTreeMap<String, Vec<f64>>, String> {
        let mut bands: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        // the angles made from Sentinel-2's metadata are not bands of the series
        let made = self.s2.is_some();
        if let Some(s2) = self.s2.as_ref().filter(|_| roles.iter().any(|r| crate::nbar::ANGLES.contains(r))) {
            bands.extend(s2.planes([x0, y0, w, h])?.into_iter().map(|(r, v)| (r.to_string(), v)));
            bands.retain(|r, _| roles.contains(&r.as_str()));
        }
        for role in roles.iter().filter(|r| !(made && crate::nbar::ANGLES.contains(r))) {
            let (_, d) = self
                .bands
                .iter_mut()
                .find(|(r, _)| r == role)
                .ok_or_else(|| format!("ValueError: the band of '{role}' is not mapped"))?;
            bands.insert((*role).to_string(), d.read(x0, y0, w, h, false)?);
        }
        let mut masked: Vec<&mut Vec<f64>> = bands.values_mut().collect();
        self.mask_out(x0, y0, w, h, &mut masked)?;
        Ok(bands)
    }
}

/// The planes of one band of some dates, with the band's place in the list asked for.
type BandPlanes = Result<(usize, Vec<Vec<f64>>), String>;

impl Inputs {
    /// The bands `roles` of some dates over a window: for each date, [band][pixels] (the bands in the order of `roles`,
    /// the pixels row by row), NaN where a band has no value, where the quality band refuses the date or where the
    /// mask is 0. Reads only those dates (the bands are read on one thread each, a few at a time).
    pub(crate) fn read_dates(
        &mut self,
        roles: &[String],
        dates: &[usize],
        x0: usize,
        y0: usize,
        w: usize,
        h: usize,
    ) -> Result<Vec<Vec<f64>>, String> {
        self.read_dates_with(roles, dates, x0, y0, w, h, true)
    }

    /// `read_dates` with the quality band's refusals left in the values (`apply_qa` false: the pixels it refuses keep
    /// what the bands hold; `qa_codes` gives the codes). The mask's outside pixels are NaN either way.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn read_dates_with(
        &mut self,
        roles: &[String],
        dates: &[usize],
        x0: usize,
        y0: usize,
        w: usize,
        h: usize,
        apply_qa: bool,
    ) -> Result<Vec<Vec<f64>>, String> {
        let n = w * h;
        let t = self.spec.years.len();
        if let Some(&d) = dates.iter().find(|&&d| d >= t) {
            return Err(format!("the date {d} is not in the series of {t} dates"));
        }
        let limit = match self.spec.n_jobs() {
            k if k > 0 => k as usize,
            _ => std::thread::available_parallelism().map_or(4, |k| k.get()),
        }
        .clamp(1, 8);
        let mut slots: Vec<Option<&mut (String, Source)>> = self.bands.iter_mut().map(Some).collect();
        let mut picked: Vec<(usize, &mut (String, Source))> = vec![];
        for (i, role) in roles.iter().enumerate() {
            let at = slots
                .iter()
                .position(|s| s.as_ref().is_some_and(|s| &s.0 == role))
                .ok_or_else(|| format!("ValueError: the band of '{role}' is not mapped"))?;
            picked.push((i, slots[at].take().ok_or("a band is asked for twice")?));
        }
        let mut out = vec![vec![f64::NAN; roles.len() * n]; dates.len()];
        for group in picked.chunks_mut(limit) {
            let parts: Vec<BandPlanes> = janus_gdal::thread::scope(|s| {
                let running: Vec<_> = group
                    .iter_mut()
                    .map(|(i, entry)| {
                        let i = *i;
                        let source: &mut Source = &mut entry.1;
                        s.spawn(move || Ok((i, source.dates(dates, x0, y0, w, h)?)))
                    })
                    .collect();
                running.into_iter().map(|r| r.join().unwrap_or_else(|_| Err("reading failed".into()))).collect()
            });
            for part in parts {
                let (i, planes) = part?;
                for (di, plane) in planes.into_iter().enumerate() {
                    out[di][i * n..(i + 1) * n].copy_from_slice(&plane);
                }
            }
        }
        // the quality band's refusals, and the mask's pixels outside
        let rule = self.spec.qa_rule.clone();
        let mask = self.spec.qa_mask();
        if let Some(qa) = self.qa.as_mut().filter(|_| apply_qa) {
            for (di, &d) in dates.iter().enumerate() {
                let codes = read(qa.ds(), d + 1..=d + 1, x0, y0, w, h, true)?;
                for (p, &code) in codes.iter().enumerate() {
                    if !qa_usable(rule.as_deref(), mask, code) {
                        for b in 0..roles.len() {
                            out[di][b * n + p] = f64::NAN;
                        }
                    }
                }
            }
        }
        if let Some(m) = &self.mask {
            let keep = read(m, 1..=1, x0, y0, w, h, false)?;
            for (p, k) in keep.iter().enumerate() {
                if k.is_nan() || *k == 0.0 {
                    for plane in out.iter_mut() {
                        for b in 0..roles.len() {
                            plane[b * n + p] = f64::NAN;
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}

impl Inputs {
    /// The quality band's codes of some dates over a window, as they are (one `[pixels]` array a date); None when the
    /// series has no quality band.
    pub(crate) fn qa_codes(
        &mut self,
        dates: &[usize],
        x0: usize,
        y0: usize,
        w: usize,
        h: usize,
    ) -> Result<Option<Vec<Vec<f64>>>, String> {
        let Some(qa) = &mut self.qa else { return Ok(None) };
        dates.iter().map(|&d| read(qa.ds(), d + 1..=d + 1, x0, y0, w, h, true)).collect::<Result<Vec<_>, _>>().map(Some)
    }

    /// The classes of the quality band that mask (the default without any).
    pub(crate) fn qa_mask(&self) -> QaMask {
        self.spec.qa_mask()
    }

    /// The quality rule of the series (None without one).
    pub(crate) fn qa_rule(&self) -> Option<&str> {
        self.spec.qa_rule.as_deref().filter(|_| self.qa.is_some())
    }
}

/// The window read in strips of `rows` rows, the next strip read on a thread while `each(row, rows, chunk)` computes
/// this one (the disk and the CPU at once, as a run does).
pub(crate) fn for_strips(
    inputs: &mut Inputs,
    window: [usize; 4],
    rows: usize,
    cancel: &AtomicBool,
    mut each: impl FnMut(usize, usize, Chunk) -> Result<(), String>,
) -> Result<(), String> {
    let [x0, y0, x1, y1] = window;
    let (w, h) = (x1 - x0, y1 - y0);
    let strips: Vec<(usize, usize)> = (0..h).step_by(rows.max(1)).map(|r| (r, rows.max(1).min(h - r))).collect();
    janus_gdal::thread::scope(|s| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Result<Chunk, String>>(1);
        let list = &strips;
        s.spawn(move || {
            for &(r, hh) in list {
                if tx.send(inputs.read(x0, y0 + r, w, hh)).is_err() {
                    break;
                }
            }
        });
        for &(r, hh) in &strips {
            if cancel.load(Ordering::Relaxed) {
                return Err("cancelled".into());
            }
            let chunk = rx.recv().map_err(|e| e.to_string())??;
            each(r, hh, chunk)?;
        }
        Ok(())
    })
}

// ---------------------------------------------------------------------------------------------------------------
// Outputs
// ---------------------------------------------------------------------------------------------------------------

/// The outputs a run writes (one with "when" only if that bool parameter is on; one with "each" once per entry
/// of its list: an object's name, or a "multi" parameter's chosen option).
pub fn active_outputs(tool: &Tool, p: &Params) -> Vec<Output> {
    let mut out = vec![];
    for o in tool.outputs.iter().filter(|o| o.when.as_deref().is_none_or(|w| p.bool(w))) {
        let Some(list) = &o.each else {
            out.push(o.clone());
            continue;
        };
        let param = tool.params.iter().find(|q| &q.id == list);
        // an int parameter: one output per k = 1..n (the n first modes of an EOF)
        if param.is_some_and(|q| q.kind == "int") {
            for k in 1..=p.int(list).max(0) {
                let name = if o.name.contains("{}") {
                    o.name.replace("{}", &k.to_string())
                } else {
                    format!("{k} {}", o.name)
                };
                out.push(Output { id: format!("{}_{k}", o.id), name, each: None, ..o.clone() });
            }
            continue;
        }
        let entries = p.0.get(list).and_then(Value::as_array).cloned().unwrap_or_default();
        let named = |name: &str| {
            if o.name.contains("{}") { o.name.replace("{}", name) } else { format!("{name} {}", o.name) }
        };
        for (k, e) in entries.iter().enumerate() {
            if let Some(option) = e.as_str() {
                // a "multi" parameter: the option's own id, the option's label as its name
                let label = param
                    .and_then(|q| Some((q.options.as_ref()?, q.labels.as_ref()?)))
                    .and_then(|(options, labels)| labels.get(options.iter().position(|x| x == option)?))
                    .map_or(option, String::as_str);
                out.push(Output { id: format!("{}_{option}", o.id), name: named(label), each: None, ..o.clone() });
                continue;
            }
            let name = e.get("name").and_then(Value::as_str).map_or_else(|| format!("{}", k + 1), str::to_string);
            out.push(Output { id: format!("{}_{}", o.id, k + 1), name: named(&name), each: None, ..o.clone() });
        }
    }
    out
}

/// The band labels of an output the tool gives its own bands (`bands: true`), decided once per job from the
/// parameters and the run's dates.
pub(crate) fn output_bands(tool: &str, o: &Output, p: &Params, input: &PixelInput) -> Result<Vec<String>, String> {
    match tool {
        "interpolate" => crate::interpolate::bands(o, p, input),
        "fold" => crate::temporal_metrics::fold_bands(o, p, input),
        "clear_observations" => crate::clear_observations::bands(o, p, input),
        "polar_metrics" => crate::polar_metrics::bands(o, p, input),
        "lagged_correlation" => crate::correlation::bands(o, p, input),
        _ => Err(format!("{tool}: the output '{}' has no bands", o.id)),
    }
}

/// One label per date for a series output's band descriptions: Janus's, else ISO dates, else decimal years.
pub(crate) fn date_labels(spec: &JobSpec) -> Vec<String> {
    if let Some(l) = spec.labels.as_ref().filter(|l| l.len() == spec.years.len()) {
        return l.clone();
    }
    if let Some(days) = &spec.days {
        return days
            .iter()
            .map(|&d| {
                let (y, m, dd) = crate::numeric::civil(d);
                format!("{y:04}-{m:02}-{dd:02}")
            })
            .collect();
    }
    spec.years.iter().map(|y| format!("{y:.4}")).collect()
}

pub(crate) struct Outputs {
    w: usize,
    outs: Vec<(Output, PathBuf, Dataset)>,
}

impl Outputs {
    pub(crate) fn new(
        tool: &Tool,
        outputs: &[Output],
        dir: &Path,
        src: &Dataset,
        window: [usize; 4],
        spec: &JobSpec,
    ) -> Result<Outputs, String> {
        let (w, h) = (window[2] - window[0], window[3] - window[1]);
        let gt = src.geo_transform().ok();
        let wkt = src.projection();
        let threads = match spec.threads {
            Some(n) if n > 0 => n.to_string(),
            _ => "ALL_CPUS".into(),
        };
        let date_labels = date_labels(spec);
        let params = Params::with_defaults(&tool.id, &spec.params).unwrap_or_default();
        let context = spec.context();
        let driver = DriverManager::get_driver_by_name("GTiff").map_err(|e| e.to_string())?;
        let mut outs = vec![];
        for o in outputs {
            let path = dir.join(format!("{}_{}.tif", tool.id, o.id));
            // the tool's own bands (once per job), else the run's dates for a series, else one band
            let labels = if o.bands == Some(true) && tool.id == "improphe" {
                crate::improphe::bands(spec, &params)?
            } else if o.bands == Some(true) {
                output_bands(&tool.id, o, &params, &context)?
            } else {
                date_labels.clone()
            };
            let count = if o.bands == Some(true) || o.series == Some(true) { labels.len() } else { 1 };
            if count == 0 {
                return Err(format!("{}: the output '{}' has no bands", tool.id, o.id));
            }
            let int16 = o.dtype.as_deref() == Some("int16");
            let int32 = o.dtype.as_deref() == Some("int32");
            let uint16 = o.dtype.as_deref() == Some("uint16");
            let mut opts = vec![
                "COMPRESS=DEFLATE".to_string(),
                "TILED=YES".into(),
                "BLOCKXSIZE=256".into(),
                "BLOCKYSIZE=256".into(),
                "BIGTIFF=IF_SAFER".into(),
                format!("NUM_THREADS={threads}"),
            ];
            if count > 1 {
                opts.push("INTERLEAVE=BAND".into());
            }
            if int16 || int32 || uint16 {
                opts.push("PREDICTOR=2".into());
            }
            let options = RasterCreationOptions::from_iter(opts);
            let mut ds = if int16 {
                driver.create_with_band_type_with_options::<i16, _>(&path, w, h, count, &options)
            } else if int32 {
                driver.create_with_band_type_with_options::<i32, _>(&path, w, h, count, &options)
            } else if uint16 {
                driver.create_with_band_type_with_options::<u16, _>(&path, w, h, count, &options)
            } else {
                driver.create_with_band_type_with_options::<f32, _>(&path, w, h, count, &options)
            }
            .map_err(|e| format!("{}: {e}", path.display()))?;
            if let Some(g) = gt {
                let x = g[0] + window[0] as f64 * g[1] + window[1] as f64 * g[2];
                let y = g[3] + window[0] as f64 * g[4] + window[1] as f64 * g[5];
                ds.set_geo_transform(&[x, g[1], g[2], y, g[4], g[5]]).map_err(|e| e.to_string())?;
            }
            if !wkt.is_empty() {
                ds.set_projection(&wkt).map_err(|e| e.to_string())?;
            }
            for b in 1..=count {
                let mut band = ds.rasterband(b).map_err(|e| e.to_string())?;
                let nodata = if int16 {
                    -32768.0
                } else if int32 {
                    -1.0
                } else if uint16 {
                    65535.0
                } else {
                    f64::NAN
                };
                band.set_no_data_value(Some(nodata)).map_err(|e| e.to_string())?;
                if o.bands == Some(true) || o.series == Some(true) {
                    band.set_description(&labels[b - 1]).map_err(|e| e.to_string())?;
                }
                if int16 {
                    band.set_scale(o.scale.unwrap_or(1.0)).map_err(|e| e.to_string())?;
                    band.set_offset(0.0).map_err(|e| e.to_string())?;
                }
                if uint16 {
                    describe_classes(&mut band, &spec.classes, count == 1);
                }
            }
            outs.push((o.clone(), path, ds));
        }
        Ok(Outputs { w, outs })
    }

    pub(crate) fn write(&mut self, res: &ChunkOut, r: usize, h: usize) -> Result<(), String> {
        let w = self.w;
        for (o, path, ds) in &mut self.outs {
            let a = res.get(&o.id).ok_or_else(|| format!("KeyError: '{}'", o.id))?;
            let count = ds.raster_count();
            if a.len() != count * w * h {
                return Err(format!(
                    "the output '{}' has {} values for {count} band(s) of {w} x {h} pixels ({} expected)",
                    o.id,
                    a.len(),
                    count * w * h
                ));
            }
            for b in 0..count {
                let part = &a[b * w * h..(b + 1) * w * h];
                let mut band = ds.rasterband(b + 1).map_err(|e| e.to_string())?;
                let result = if o.dtype.as_deref() == Some("int16") {
                    let scale = o.scale.unwrap_or(1.0);
                    let data: Vec<i16> = part
                        .iter()
                        .map(|&v| {
                            let q = (v / scale).round_ties_even();
                            if q.is_finite() { q.clamp(-32767.0, 32767.0) as i16 } else { -32768 }
                        })
                        .collect();
                    band.write((0, r as isize), (w, h), &mut Buffer::new((w, h), data))
                } else if o.dtype.as_deref() == Some("uint16") {
                    // classes: 65535 without one
                    let data: Vec<u16> = part
                        .iter()
                        .map(|&v| if v.is_finite() && (0.0..65535.0).contains(&v) { v as u16 } else { 65535 })
                        .collect();
                    band.write((0, r as isize), (w, h), &mut Buffer::new((w, h), data))
                } else if o.dtype.as_deref() == Some("int32") {
                    // labels: -1 without one
                    let data: Vec<i32> =
                        part.iter().map(|&v| if v.is_finite() && v >= 0.0 { v as i32 } else { -1 }).collect();
                    band.write((0, r as isize), (w, h), &mut Buffer::new((w, h), data))
                } else {
                    let data: Vec<f32> = part.iter().map(|&v| v as f32).collect();
                    band.write((0, r as isize), (w, h), &mut Buffer::new((w, h), data))
                };
                result.map_err(|e| format!("{}: {e}", path.display()))?;
            }
        }
        Ok(())
    }

    /// The result's outputs: the manifest's, with their path, a class map's class names and what the tool's fit
    /// adds (the bridge's `describe`).
    pub(crate) fn describe(&self, p: &Params, model: Option<&Value>) -> Vec<Value> {
        self.outs
            .iter()
            .map(|(o, path, _)| {
                let mut d = serde_json::to_value(o).unwrap_or_default();
                d["path"] = json!(path.to_string_lossy());
                // a trend per year of the dates (AR(1) trend's time parameter)
                if o.unit.as_deref() == Some("value/step") && p.str("time") == "year" {
                    d["unit"] = json!("value/year");
                }
                if let Some(param) = &o.classes_param {
                    let names: Vec<String> =
                        p.0.get(param)
                            .and_then(Value::as_array)
                            .map(|a| {
                                a.iter()
                                    .enumerate()
                                    .map(|(k, c)| {
                                        c.get("name")
                                            .and_then(Value::as_str)
                                            .map_or_else(|| format!("Class {}", k + 1), str::to_string)
                                    })
                                    .collect()
                            })
                            .unwrap_or_default();
                    d["classes"] = json!(names);
                }
                if let Some(extra) =
                    model.and_then(|m| m.get("outputs")).and_then(|e| e.get(&o.id)).and_then(Value::as_object)
                {
                    for (k, v) in extra {
                        d[k] = v.clone();
                    }
                }
                d
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The run
// ---------------------------------------------------------------------------------------------------------------

/// Rows of each full-width band a run computes at once.
pub fn rows_per_chunk(tool: &Tool, w: usize) -> usize {
    let cells = tool.chunk_cells.unwrap_or(4_000_000).max(0) as usize;
    (cells / w.max(1)).clamp(8, 512)
}

/// A tool's computation of a chunk.
pub fn run_chunk(tool: &str, p: &Params, chunk: &Chunk, ctx: &JobCtx) -> Result<ChunkOut, String> {
    match tool {
        "landtrendr" => crate::landtrendr::chunk(p, chunk, ctx),
        "mann_kendall" => crate::mann_kendall::chunk(p, chunk, ctx),
        "interpolate" => crate::interpolate::chunk(p, chunk, ctx),
        "temporal_metrics" => crate::temporal_metrics::chunk(p, chunk, ctx),
        "fold" => crate::temporal_metrics::fold_chunk(p, chunk, ctx),
        "linear_trend" => crate::fold_trend::chunk_trend(p, chunk, ctx),
        "cat" => crate::fold_trend::chunk_cat(p, chunk, ctx),
        "clear_observations" => crate::clear_observations::chunk(p, chunk, ctx),
        "polar_metrics" => crate::polar_metrics::chunk(p, chunk, ctx),
        "nbar" => crate::nbar::chunk(p, chunk, ctx),
        "tasseled_cap" => crate::tasseled::chunk(p, chunk, ctx),
        "spectral_adjust" => crate::spectral_adjust::chunk(p, chunk, ctx),
        "standardize" => crate::standardize::chunk(p, chunk, ctx),
        "ar_trend" => crate::ar_trend::chunk(p, chunk, ctx),
        "recovery" => crate::recovery::chunk(p, chunk, ctx),
        "ewmacd" => crate::ewmacd::chunk(p, chunk, ctx),
        "omnibus" => crate::omnibus::chunk(p, chunk, ctx),
        "unmix" => crate::unmix::chunk(p, chunk, ctx),
        "unmix_spectrum" => crate::unmix::spectrum_chunk(p, chunk, ctx),
        "bfast" => crate::bfast::bfast_chunk(p, chunk, ctx),
        "tmask" => crate::tmask::chunk(p, chunk, ctx),
        "ndfi" => crate::ndfi::chunk(p, chunk, ctx),
        "coded" => crate::coded::chunk(p, chunk, ctx),
        "ccdc" => crate::ccdc::chunk(p, chunk, ctx),
        "sccd" => crate::sccd::chunk(p, chunk, ctx),
        "beast" => crate::beast::chunk(p, chunk, ctx),
        "phenology" => crate::phenology::chunk(p, chunk, ctx),
        "twdtw" => crate::twdtw::chunk(p, chunk, ctx),
        "som" | "kmeans" => crate::som::chunk(p, chunk, ctx),
        "ccdc_synthetic" => crate::ccdc::synthetic_chunk(p, chunk, ctx),
        "bfast_lite" => crate::bfast::lite_chunk(p, chunk, ctx),
        "bfast_monitor" => crate::bfast::monitor_chunk(p, chunk, ctx),
        _ => Err(format!("{tool}: raster runs not available in this version")),
    }
}

/// Rows of the window a tool's fit samples (spread over it).
const FIT_ROWS: usize = 64;

/// Every pixel of `n_rows` full-width rows spread over the window, as one chunk of 1 x N (the bridge's
/// `sample_rows`): what a tool fits its model on before the chunks.
fn sample_rows(
    inputs: &mut Inputs,
    window: [usize; 4],
    n_rows: usize,
    progress: &dyn Fn(f64),
) -> Result<Chunk, String> {
    let [x0, y0, x1, y1] = window;
    let (w, h) = (x1 - x0, y1 - y0);
    let k = n_rows.min(h).max(1);
    let mut rows: Vec<usize> = crate::numeric::linspace(y0 as f64, (y1 - 1) as f64, k)
        .into_iter()
        .map(|r| r.round_ties_even() as usize)
        .collect();
    rows.sort_unstable();
    rows.dedup();
    let chunks: Vec<Chunk> = rows
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            let c = inputs.read(x0, r, w, 1);
            progress((i + 1) as f64 / rows.len() as f64);
            c
        })
        .collect::<Result<_, _>>()?;
    // [T][pixels] of each row, side by side
    let t = inputs.spec.years.len();
    let n = w * chunks.len();
    let join = |get: &dyn Fn(&Chunk) -> &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; t * n];
        for (ci, c) in chunks.iter().enumerate() {
            let a = get(c);
            for i in 0..t {
                out[i * n + ci * w..i * n + (ci + 1) * w].copy_from_slice(&a[i * w..(i + 1) * w]);
            }
        }
        out
    };
    let stack = join(&|c: &Chunk| &c.stack);
    let bands = chunks[0].bands.keys().map(|r| (r.clone(), join(&|c: &Chunk| &c.bands[r]))).collect();
    let qa = chunks[0].qa.as_ref().map(|_| join(&|c: &Chunk| c.qa.as_deref().unwrap()));
    Ok(Chunk { t, h: 1, w: n, stack, bands, qa })
}

/// The pixels of the samples inside the window as one chunk of 1 x N, read as the run reads its rows (each row
/// of samples once, from its first sample to its last), and the class and weight of each.
fn sample_pixels<'a>(
    inputs: &mut Inputs,
    window: [usize; 4],
    samples: &'a [SamplePixel],
) -> Result<(Chunk, Vec<crate::som::Named<'a>>), String> {
    let [x0, y0, x1, y1] = window;
    let inside: Vec<&SamplePixel> =
        samples.iter().filter(|s| (x0..x1).contains(&s.x) && (y0..y1).contains(&s.y)).collect();
    let mut per_place: BTreeMap<usize, usize> = BTreeMap::new();
    for s in &inside {
        *per_place.entry(s.place).or_default() += 1;
    }
    let mut rows: BTreeMap<usize, Vec<&SamplePixel>> = BTreeMap::new();
    for s in inside {
        rows.entry(s.y).or_default().push(s);
    }
    let t = inputs.spec.years.len();
    let mut named = vec![];
    let mut values: Vec<Vec<f64>> = vec![]; // [pixel][T]
    for (&r, list) in &rows {
        let (a, b) = (list.iter().map(|s| s.x).min().unwrap(), list.iter().map(|s| s.x).max().unwrap());
        let c = inputs.read(a, r, b - a + 1, 1)?;
        let w = c.w;
        for s in list {
            values.push((0..t).map(|i| c.stack[i * w + s.x - a]).collect());
            named.push(crate::som::Named { class: &s.class, weight: 1.0 / per_place[&s.place] as f64 });
        }
    }
    let n = values.len();
    let mut stack = vec![f64::NAN; t * n];
    for (px, v) in values.iter().enumerate() {
        for i in 0..t {
            stack[i * n + px] = v[i];
        }
    }
    Ok((Chunk { t, h: 1, w: n, stack, ..Default::default() }, named))
}

/// A clustering's fit (SOM, k-means) on a sample of the window.
fn fit_clusters(tool: &str, p: &Params, sample: &Chunk, ctx: &JobCtx) -> Result<Value, String> {
    if tool == "kmeans" { crate::kmeans::fit(p, sample, ctx) } else { crate::som::fit(p, sample, ctx) }
}

/// A run's result: the outputs written (paths and descriptions) and the window.
pub struct JobResult {
    pub outputs: Vec<Value>,
    pub window: [usize; 4],
}

/// Runs a job: `progress(fraction, message)`; `cancel` stops it between chunks (an error "cancelled").
pub fn run_job(
    spec: &JobSpec,
    progress: &(dyn Fn(f64, &str) + Sync),
    cancel: &AtomicBool,
) -> Result<JobResult, String> {
    let tool = manifest().tool(&spec.tool).ok_or_else(|| format!("KeyError: '{}'", spec.tool))?;
    let mut p = Params::with_defaults(&spec.tool, &spec.params).unwrap_or_default();
    if tool.input.as_deref() == Some("layers") {
        return run_layers(spec, tool, &p, progress, cancel);
    }
    if spec.tool == "level2" {
        return crate::level2_tool::run(spec, tool, &p, progress, cancel);
    }
    if spec.tool == "snic" {
        return crate::snic::run(spec, tool, &p, progress, cancel);
    }
    if spec.tool == "postproc" {
        return crate::postproc::run(spec, tool, &p, progress, cancel);
    }
    if spec.tool == "hotspots" {
        return crate::hotspots::run(spec, tool, &p, progress, cancel);
    }
    if spec.tool == "texture" {
        return crate::texture::run(spec, tool, &p, progress, cancel);
    }
    if spec.tool == "improphe" {
        return crate::improphe::run(spec, tool, &p, progress, cancel);
    }
    if spec.tool == "eof" {
        return crate::eof::run(spec, tool, &p, progress, cancel);
    }
    if spec.tool == "lagged_correlation" {
        return crate::correlation::run(spec, tool, &p, progress, cancel);
    }
    if spec.tool == "mnf" {
        return crate::mnf::run(spec, tool, &p, progress, cancel);
    }
    if matches!(spec.tool.as_str(), "cva" | "imad" | "radcal") {
        return crate::change::run(spec, tool, &p, progress, cancel);
    }
    if spec.tool == "topocorr" {
        return crate::topocorr::run(spec, tool, &p, progress, cancel);
    }
    if spec.tool == "coregister" {
        return crate::coregister::run(spec, tool, &p, progress, cancel);
    }
    let mut inputs = Inputs::new(spec)?;
    let (iw, ih) = inputs.input.ds().raster_size();
    let window = spec.window.unwrap_or([0, 0, iw, ih]);
    let [x0, y0, x1, y1] = window;
    let (w, h) = (x1 - x0, y1 - y0);
    let dir = PathBuf::from(&spec.output_dir);
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut ctx = JobCtx { input: spec.context(), n_jobs: spec.n_jobs(), ..Default::default() };
    // a tool with a model of the whole window (a SOM, k-means) fits it first, on rows spread over it; the
    // samples, if any, name its clusters
    let base = if spec.tool == "som" || spec.tool == "kmeans" {
        let sample = sample_rows(&mut inputs, [x0, y0, x1, y1], FIT_ROWS, &|f| {
            progress(0.05 * f, "reading a sample of the image")
        })?;
        progress(0.05, &format!("fitting on a sample of {} pixels", sample.pixels()));
        let mut model = fit_clusters(&spec.tool, &p, &sample, &ctx)?;
        if !spec.samples.is_empty() {
            progress(0.08, &format!("naming the clusters by {} sample pixels", spec.samples.len()));
            let (chunk, named) = sample_pixels(&mut inputs, window, &spec.samples)?;
            crate::som::name_by_samples(&mut model, &p, &chunk, &named, &ctx);
        }
        ctx.model = Some(model);
        0.1
    } else {
        0.0
    };
    let rows = rows_per_chunk(tool, w);
    let bands: Vec<(usize, usize)> = (0..h).step_by(rows).map(|r| (r, rows.min(h - r))).collect();
    let mut base = base;
    if spec.tool == "nbar" {
        // the bands it normalizes are the mapped ones (its outputs follow them); a scene's solar zenith is the mean
        // of the whole window, so the angles are read once ahead of the strips
        let roles = crate::nbar::prepare(&p, spec)?;
        p.0.insert("bands".into(), json!(roles));
        if p.str("sza") == "scene" {
            progress(0.0, "reading the solar zenith of each date");
            let read = |f: f64| progress(0.1 * f, "reading the solar zenith of each date");
            let means = crate::nbar::scene_means(&mut inputs, &p, window, rows, &read)?;
            ctx.model = Some(json!({ "nbar_sza": means }));
            base = 0.1;
        }
    }
    let mut outs = Outputs::new(tool, &active_outputs(tool, &p), &dir, inputs.input.ds(), window, spec)?;
    let t0 = std::time::Instant::now();
    // the next band read on a thread while this one is computed (the disk and the CPU at once)
    janus_gdal::thread::scope(|s| -> Result<(), String> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Result<Chunk, String>>(1);
        let bands_r = &bands;
        s.spawn(move || {
            for &(r, hh) in bands_r {
                if tx.send(inputs.read(x0, y0 + r, w, hh)).is_err() {
                    break;
                }
            }
        });
        let mut done = 0;
        for &(r, hh) in &bands {
            if cancel.load(Ordering::Relaxed) {
                return Err("cancelled".into());
            }
            let chunk = rx.recv().map_err(|e| e.to_string())??;
            let res = run_chunk(&spec.tool, &p, &chunk, &ctx)?;
            drop(chunk);
            outs.write(&res, r, hh)?;
            done += hh;
            let el = t0.elapsed().as_secs_f64();
            progress(
                base + (1.0 - base) * done as f64 / h as f64,
                &format!("rows {done}/{h}, {el:.0} s elapsed, ~{:.0} s left", el / done as f64 * (h - done) as f64),
            );
        }
        Ok(())
    })?;
    let outputs = outs.describe(&p, ctx.model.as_ref());
    drop(outs);
    if spec.tool == "omnibus" {
        crate::omnibus::write_record(&dir, &p, &spec.years, &ctx, spec.bands.contains_key(crate::omnibus::VH))?;
    }
    Ok(JobResult { outputs, window })
}

impl PixelInput {
    /// The pixel as a 1 x 1 chunk (the bridge's pixel_stack): a pixel run computes as a raster run does.
    pub fn as_chunk(&self) -> Chunk {
        Chunk {
            t: self.values.len(),
            h: 1,
            w: 1,
            stack: self.values.clone(),
            bands: self.bands.clone(),
            qa: self.qa.clone(),
        }
    }
}

impl JobCtx {
    /// A pixel run's context: one thread, nothing shared.
    pub fn for_pixel(input: &PixelInput) -> JobCtx {
        let input = PixelInput { values: vec![], bands: BTreeMap::new(), qa: None, ..input.clone() };
        JobCtx { input, n_jobs: 1, ..Default::default() }
    }
}

/// A run's computing time as the bridge's `estimate` measured it: a fixed cost per chunk plus a cost per pixel,
/// fitted on growing samples from the middle of the window (after a warm-up); the reading not included.
#[derive(Clone, Copy, Debug, Default)]
pub struct Estimate {
    pub sec_per_px: f64,
    pub sec_per_chunk: f64,
    pub chunk_cells: f64,
    /// a tool's fit (sampling the window and fitting its model: a SOM)
    pub sec_fixed: f64,
}

impl Estimate {
    /// Seconds for a window of `w` x `h` pixels (the C++'s estimateJobSeconds).
    pub fn seconds(&self, w: usize, h: usize) -> f64 {
        let rows = ((self.chunk_cells / w.max(1) as f64) as usize).clamp(8, 512);
        let chunks = h.div_ceil(rows);
        self.sec_fixed + chunks as f64 * self.sec_per_chunk + w as f64 * h as f64 * self.sec_per_px
    }
}

pub fn estimate(spec: &JobSpec) -> Result<Estimate, String> {
    let tool = manifest().tool(&spec.tool).ok_or_else(|| format!("KeyError: '{}'", spec.tool))?;
    let cells = tool.chunk_cells.unwrap_or(4_000_000) as f64;
    if tool.input.as_deref() == Some("layers") {
        return Ok(Estimate { sec_per_px: 5e-8, sec_per_chunk: 0.0, chunk_cells: cells, sec_fixed: 0.0 });
    }
    let p = Params::with_defaults(&spec.tool, &spec.params).unwrap_or_default();
    if spec.tool == "level2" {
        return crate::level2_tool::estimate(spec, &p);
    }
    if spec.tool == "snic" {
        return crate::snic::estimate(spec, &p, cells);
    }
    if spec.tool == "postproc" {
        // the window held whole: its filters measured at about 0.1 us a pixel and date
        let t = spec.years.len().max(1) as f64;
        return Ok(Estimate { sec_per_px: 1e-7 * t, sec_per_chunk: 0.0, chunk_cells: cells, sec_fixed: 0.0 });
    }
    if spec.tool == "hotspots" {
        // the window held whole: Gi* and the trend test measured at about 0.05 us a pixel and date
        let t = spec.years.len().max(1) as f64;
        return Ok(Estimate { sec_per_px: 5e-8 * t, sec_per_chunk: 0.0, chunk_cells: cells, sec_fixed: 0.0 });
    }
    if spec.tool == "texture" {
        // the window held whole: the summary (0.05 us a pixel and date), then the windows' co-occurrences
        let (t, side) = (spec.years.len().max(1) as f64, p.int("window").max(3) as f64);
        return Ok(Estimate {
            sec_per_px: 5e-8 * t + 2e-8 * side * side,
            sec_per_chunk: 0.0,
            chunk_cells: cells,
            sec_fixed: 0.0,
        });
    }
    if spec.tool == "improphe" {
        return crate::improphe::estimate(spec, &p, cells);
    }
    if spec.tool == "eof" {
        return crate::eof::estimate(spec, &p, cells);
    }
    if spec.tool == "lagged_correlation" {
        return crate::correlation::estimate(spec, &p, cells);
    }
    if spec.tool == "mnf" {
        return crate::mnf::estimate(spec, &p, cells);
    }
    if matches!(spec.tool.as_str(), "cva" | "imad" | "radcal") {
        return crate::change::estimate(spec, &p, cells);
    }
    if spec.tool == "topocorr" {
        return crate::topocorr::estimate(spec, &p, cells);
    }
    if spec.tool == "coregister" {
        return crate::coregister::estimate(spec, &p, cells);
    }
    let mut inputs = Inputs::new(spec)?;
    let (iw, ih) = inputs.input.ds().raster_size();
    let [x0, y0, x1, y1] = spec.window.unwrap_or([0, 0, iw, ih]);
    let (w, h) = (x1 - x0, y1 - y0);
    let mut ctx = JobCtx { input: spec.context(), n_jobs: spec.n_jobs(), ..Default::default() };
    let mut fixed = 0.0;
    if spec.tool == "som" || spec.tool == "kmeans" {
        // fewer rows than a run reads
        let t = std::time::Instant::now();
        let sample = sample_rows(&mut inputs, [x0, y0, x1, y1], 16, &|_| {})?;
        ctx.model = Some(fit_clusters(&spec.tool, &p, &sample, &ctx)?);
        fixed = t.elapsed().as_secs_f64();
    }
    let ctx = ctx;
    let mut sample = |n: usize| -> Result<(f64, f64), String> {
        let (sw, sh) = (n.min(w), n.min(h));
        let chunk = inputs.read(x0 + (w - sw) / 2, y0 + (h - sh) / 2, sw, sh)?;
        let t = std::time::Instant::now();
        run_chunk(&spec.tool, &p, &chunk, &ctx)?;
        Ok((t.elapsed().as_secs_f64(), (sw * sh) as f64))
    };
    sample(2)?; // warm-up
    let mut points = vec![sample(8)?];
    if points[0].0 < 1.5 {
        points.push(sample(16)?);
    }
    for side in [64, 128] {
        if points.len() < 2 || side > w.max(h) * 2 {
            break;
        }
        let ((t0, _), (t1, n1)) = (points[points.len() - 2], points[points.len() - 1]);
        let spent: f64 = points.iter().map(|p| p.0).sum();
        let flat = t1 < 1.5 * t0 && t1 < 1.5;
        let cheap = t1 * (side * side) as f64 / n1 < 1.0;
        if spent > 4.0 || !(flat || cheap) {
            break;
        }
        points.push(sample(side)?);
    }
    // least squares t = a + b n (b >= 0)
    let (per_chunk, per_px) = if points.len() == 1 {
        (0.0, points[0].0 / points[0].1.max(1.0))
    } else {
        let k = points.len() as f64;
        let (mn, mt) = (points.iter().map(|p| p.1).sum::<f64>() / k, points.iter().map(|p| p.0).sum::<f64>() / k);
        let sxx: f64 = points.iter().map(|p| (p.1 - mn).powi(2)).sum();
        let b =
            if sxx > 0.0 { (points.iter().map(|p| (p.1 - mn) * (p.0 - mt)).sum::<f64>() / sxx).max(0.0) } else { 0.0 };
        ((mt - b * mn).max(0.0), b)
    };
    Ok(Estimate { sec_per_px: per_px, sec_per_chunk: per_chunk, chunk_cells: cells, sec_fixed: fixed })
}

/// A map on the grid of `reference` (nearest neighbour, NaN where it has no value): a WarpedVRT's work.
fn warped_to(src: &Dataset, reference: &Dataset) -> Result<Dataset, String> {
    let (w, h) = reference.raster_size();
    let driver = DriverManager::get_driver_by_name("MEM").map_err(|e| e.to_string())?;
    let mut dst = driver.create_with_band_type::<f32, _>("", w, h, 1).map_err(|e| e.to_string())?;
    if let Ok(g) = reference.geo_transform() {
        dst.set_geo_transform(&g).map_err(|e| e.to_string())?;
    }
    dst.set_projection(&reference.projection()).map_err(|e| e.to_string())?;
    {
        let mut b = dst.rasterband(1).map_err(|e| e.to_string())?;
        b.set_no_data_value(Some(f64::NAN)).map_err(|e| e.to_string())?;
        b.fill(f64::NAN, None).map_err(|e| e.to_string())?;
    }
    let rv = unsafe {
        gdal_sys::GDALReprojectImage(
            src.c_dataset(),
            std::ptr::null(),
            dst.c_dataset(),
            std::ptr::null(),
            gdal_sys::GDALResampleAlg::GRA_NearestNeighbour,
            0.0,
            0.0,
            None,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    if rv != gdal_sys::CPLErr::CE_None {
        return Err("could not put a map on the grid of the first one".into());
    }
    Ok(dst)
}

/// A tool over maps Janus shows (its "layers" parameter) instead of the series (the bridge's `run_layers`): the
/// outputs on the first map's grid, the others put on it.
fn run_layers(
    spec: &JobSpec,
    tool: &Tool,
    p: &Params,
    progress: &(dyn Fn(f64, &str) + Sync),
    cancel: &AtomicBool,
) -> Result<JobResult, String> {
    let lp = tool.params.iter().find(|q| q.kind == "layers").ok_or("no layers parameter")?;
    let paths: Vec<String> = p
        .0
        .get(&lp.id)
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|m| m["path"].as_str().filter(|s| !s.is_empty()).map(str::to_string)).collect())
        .unwrap_or_default();
    if paths.len() < 2 {
        return Err(format!("ValueError: choose at least two maps in '{}'", lp.label));
    }
    let dir = PathBuf::from(&spec.output_dir);
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let reference = open(&paths[0])?;
    let others: Vec<Dataset> =
        paths[1..].iter().map(|q| open(q).and_then(|d| warped_to(&d, &reference))).collect::<Result<_, _>>()?;
    let (w, h) = reference.raster_size();
    let mut outs = Outputs::new(tool, &active_outputs(tool, p), &dir, &reference, [0, 0, w, h], spec)?;
    let rows = rows_per_chunk(tool, w);
    let mut r = 0;
    while r < h {
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        let hh = rows.min(h - r);
        let first = |d: &Dataset| -> Result<Vec<f64>, String> {
            let band = d.rasterband(1).map_err(|e| e.to_string())?;
            let buf: Buffer<f64> = band.read_as((0, r as isize), (w, hh), (w, hh), None).map_err(|e| e.to_string())?;
            let nd = band.no_data_value();
            Ok(buf.data().iter().map(|&v| if !v.is_finite() || nd == Some(v) { f64::NAN } else { v }).collect())
        };
        let mut maps = vec![first(&reference)?];
        for o in &others {
            maps.push(first(o)?);
        }
        outs.write(&crate::agreement::chunk(p, &maps), r, hh)?;
        r += hh;
        progress(r as f64 / h as f64, &format!("rows {r}/{h}"));
    }
    let outputs = outs.describe(p, None);
    drop(outs);
    Ok(JobResult { outputs, window: spec.window.unwrap_or([0, 0, w, h]) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::Param;

    #[test]
    fn the_quality_rule_keeps_what_its_classes_leave() {
        let (cloud, snow, water) = (64.0 + 8.0, 64.0 + 32.0, 64.0 + 128.0);
        let default = QaMask::DEFAULT;
        // cloud, shadow, cirrus and snow masked, water kept, NaN never usable
        assert!(!qa_usable(Some("landsat_c2"), default, cloud) && !qa_usable(Some("landsat_c2"), default, snow));
        assert!(qa_usable(Some("landsat_c2"), default, water) && !qa_usable(Some("landsat_c2"), default, f64::NAN));
        assert!(!qa_usable(Some("scl"), default, 11.0) && qa_usable(Some("scl"), default, 6.0));
        assert!(qa_usable(Some("scl"), default, 7.0) && !qa_usable(Some("scl"), default, 0.0));
        assert!(!qa_usable(Some("hls_fmask"), default, 16.0) && qa_usable(Some("hls_fmask"), default, 32.0));
        assert!(!qa_usable(Some("fmask"), default, 3.0) && qa_usable(Some("fmask"), default, 1.0));
        // the classes chosen
        let water_too = QaMask::from_names(&["cloud", "shadow", "cirrus", "snow", "water"]).unwrap();
        assert!(!qa_usable(Some("scl"), water_too, 6.0));
        assert!(qa_usable(Some("scl"), QaMask::NONE, 9.0) && !qa_usable(Some("scl"), QaMask::NONE, 1.0));
        // a rule without classes, and no rule
        assert!(qa_usable(Some("nonzero"), QaMask::DEFAULT, 5.0) && !qa_usable(Some("nonzero"), QaMask::NONE, 0.0));
        assert!(qa_usable(None, default, 9.0));
        // the spec's classes: absent is the default, a bad text too
        let mut spec = JobSpec::default();
        assert_eq!(spec.qa_mask(), QaMask::DEFAULT);
        spec.qa_mask = Some("none".into());
        assert_eq!(spec.qa_mask(), QaMask::NONE);
        spec.qa_mask = Some("cloud,snow".into());
        assert_eq!(spec.qa_mask().names(), ["cloud", "snow"]);
        spec.qa_mask = Some("lava".into());
        assert_eq!(spec.qa_mask(), QaMask::DEFAULT);
    }

    fn multi_tool() -> Tool {
        Tool {
            id: "t".into(),
            params: vec![
                Param {
                    id: "metrics".into(),
                    kind: "multi".into(),
                    default: json!(["a"]),
                    options: Some(vec!["a".into(), "b".into(), "c".into()]),
                    labels: Some(vec!["Alpha".into(), "Beta".into(), "Gamma".into()]),
                    ..Default::default()
                },
                Param {
                    id: "bare".into(),
                    kind: "multi".into(),
                    default: json!([]),
                    options: Some(vec!["x".into()]),
                    ..Default::default()
                },
            ],
            outputs: vec![
                Output {
                    id: "m".into(),
                    name: "{} of the series".into(),
                    each: Some("metrics".into()),
                    ..Default::default()
                },
                Output { id: "x".into(), name: "map".into(), each: Some("bare".into()), ..Default::default() },
                Output { id: "z".into(), name: "fixed".into(), ..Default::default() },
            ],
            ..Default::default()
        }
    }

    fn params(v: Value) -> Params {
        Params(serde_json::from_value(v).unwrap())
    }

    #[test]
    fn each_over_a_multi_parameter_gives_the_chosen_options() {
        let tool = multi_tool();
        let out = active_outputs(&tool, &params(json!({ "metrics": ["a", "c"], "bare": ["x"] })));
        let ids: Vec<&str> = out.iter().map(|o| o.id.as_str()).collect();
        assert_eq!(ids, ["m_a", "m_c", "x_x", "z"]);
        // the label replaces `{}`; without labels, the option; without `{}`, the name follows it
        let names: Vec<&str> = out.iter().map(|o| o.name.as_str()).collect();
        assert_eq!(names, ["Alpha of the series", "Gamma of the series", "x map", "fixed"]);
        assert!(out.iter().all(|o| o.each.is_none()));
        // nothing chosen: those outputs are not written
        let none = active_outputs(&tool, &params(json!({ "metrics": [] })));
        assert_eq!(none.iter().map(|o| o.id.as_str()).collect::<Vec<_>>(), ["z"]);
    }

    #[test]
    fn each_over_objects_is_as_before() {
        let tool = Tool {
            id: "t".into(),
            outputs: vec![Output {
                id: "f".into(),
                name: "{} fraction".into(),
                each: Some("em".into()),
                ..Default::default()
            }],
            ..Default::default()
        };
        let out = active_outputs(&tool, &params(json!({ "em": [{ "name": "GV" }, {}] })));
        assert_eq!(
            out.iter().map(|o| (o.id.as_str(), o.name.as_str())).collect::<Vec<_>>(),
            [("f_1", "GV fraction"), ("f_2", "2 fraction")]
        );
    }

    #[test]
    fn a_short_chunk_is_an_error_naming_the_output() {
        let dir = std::env::temp_dir().join("janus-zeit-job-short-chunk");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src =
            DriverManager::get_driver_by_name("MEM").unwrap().create_with_band_type::<f32, _>("", 4, 3, 1).unwrap();
        let tool = Tool {
            id: "t".into(),
            outputs: vec![Output { id: "s".into(), name: "series".into(), series: Some(true), ..Default::default() }],
            ..Default::default()
        };
        let spec =
            JobSpec { years: vec![2020.0, 2021.0], labels: Some(vec!["a".into(), "b".into()]), ..Default::default() };
        let mut outs = Outputs::new(&tool, &tool.outputs, &dir, &src, [0, 0, 4, 3], &spec).unwrap();
        // two bands of 4 x 3 expected: one band's worth given
        let short: ChunkOut = BTreeMap::from([("s".to_string(), vec![0.0; 12])]);
        let e = outs.write(&short, 0, 3).unwrap_err();
        assert!(e.contains("'s'") && e.contains("12") && e.contains("24"), "{e}");
        let whole: ChunkOut = BTreeMap::from([("s".to_string(), vec![0.0; 24])]);
        outs.write(&whole, 0, 3).unwrap();
    }

    #[test]
    fn an_output_with_its_own_bands_asks_its_tool() {
        let dir = std::env::temp_dir().join("janus-zeit-job-own-bands");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src =
            DriverManager::get_driver_by_name("MEM").unwrap().create_with_band_type::<f32, _>("", 2, 2, 1).unwrap();
        // no tool decides the bands of this one
        let tool = Tool {
            id: "t".into(),
            outputs: vec![Output {
                id: "s".into(),
                name: "s".into(),
                series: Some(true),
                bands: Some(true),
                ..Default::default()
            }],
            ..Default::default()
        };
        let e = Outputs::new(&tool, &tool.outputs, &dir, &src, [0, 0, 2, 2], &JobSpec::default()).err().unwrap();
        assert!(e.contains("no bands"), "{e}");
    }
}

#[cfg(test)]
mod spectrum_tests {
    use super::*;

    /// The real files' strips read together as band by band (JANUS_EMIT_FILE, JANUS_TANAGER_FILE).
    /// `cargo test -p janus-zeit spectrum_strips -- --ignored --nocapture`.
    #[test]
    #[ignore = "needs the products' files"]
    fn spectrum_strips_as_band_by_band() {
        for var in ["JANUS_EMIT_FILE", "JANUS_TANAGER_FILE"] {
            let Ok(file) = std::env::var(var) else { continue };
            let name = janus_cube::products::product_path(&file).unwrap();
            let mut source = Source::open(&name, 8).unwrap();
            assert!(source.spectrum.is_some());
            let (w, h) = source.ds().raster_size();
            let n = source.ds().raster_count();
            // a strip across the map's middle, over a boundary of chunks' rows
            let (x0, y0, ww, wh) = (w / 4, h / 2 / 50 * 50 - 3, w / 2, 7);
            for raw in [true, false] {
                let t0 = std::time::Instant::now();
                let got = source.read(x0, y0, ww, wh, raw).unwrap();
                println!("{var}: {ww} x {wh} x {n} together {:?}", t0.elapsed());
                let t0 = std::time::Instant::now();
                let want = read(source.ds(), 1..=n, x0, y0, ww, wh, raw).unwrap();
                println!("{var}: band by band {:?}", t0.elapsed());
                assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()) && got.len() == want.len());
            }
            let dates = [3, 4, 5, 20, n - 1];
            let got = source.dates(&dates, x0, y0, ww, wh).unwrap();
            for (planes, &d) in got.iter().zip(&dates) {
                let want = read(source.ds(), d + 1..=d + 1, x0, y0, ww, wh, false).unwrap();
                assert!(planes.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "date {d}");
            }
        }
    }
}
