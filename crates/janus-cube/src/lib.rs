//! A series of rasters as a cube (src/cube.cpp): its layers (one per date, or per wavelength of a spectrum),
//! their dates, the band each shows (or the normalized difference of two, with a quality band masking clouds),
//! and how to read them through GDAL. Opens what the C++ opens: a folder, a pattern or a list of files (one date
//! each), a single multiband file (one band per date or per wavelength), a file of embeddings, a variable of a
//! NetCDF / Zarr / HDF file, and the same over the network.

pub mod calc;
pub mod compact;
pub mod dates;
mod grouped;
pub mod inputs;
pub mod multidim;
pub mod products;
pub mod radar;
mod raw_blocks;
mod reader;
pub mod remote;
pub mod roles;
pub mod spectral;
pub mod stac;
pub mod stac_vrt;
pub mod stats;
pub mod vrt;

use std::collections::BTreeMap;
use std::ffi::{CStr, CString};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gdal::{Dataset, DatasetOptions, GdalOpenFlags, Metadata};

pub use compact::Encoding;
pub use dates::TimeGranularity;
pub use reader::{CubeReader, drop_thread_reader, with_thread_reader};
pub use remote::{dataset_file, display_name, gdal_path, is_remote_path};

/// Nodata and scale/offset of one source band.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BandMeta {
    pub no_data: Option<f64>,
    pub scale: f64,
    pub offset: f64,
}

impl Default for BandMeta {
    fn default() -> Self {
        BandMeta { no_data: None, scale: 1.0, offset: 0.0 }
    }
}

/// The classes of a quality band that mask observations (the convention of Zeit 3.13): cloud, shadow, cirrus, snow
/// and water. A fill or no-data code is always masked, whatever the classes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QaMask(pub u8);

impl QaMask {
    pub const CLOUD: u8 = 1;
    pub const SHADOW: u8 = 2;
    pub const CIRRUS: u8 = 4;
    pub const SNOW: u8 = 8;
    pub const WATER: u8 = 16;
    /// The class names, in the order of the bits.
    pub const NAMES: [&'static str; 5] = ["cloud", "shadow", "cirrus", "snow", "water"];
    /// Cloud, shadow, cirrus and snow (not water).
    pub const DEFAULT: QaMask = QaMask(Self::CLOUD | Self::SHADOW | Self::CIRRUS | Self::SNOW);
    /// Only the fill is masked.
    pub const NONE: QaMask = QaMask(0);

    pub fn has(self, bit: u8) -> bool {
        self.0 & bit != 0
    }

    pub fn is_default(self) -> bool {
        self == Self::DEFAULT
    }

    /// The names of the classes, in the order of `NAMES`.
    pub fn names(self) -> Vec<&'static str> {
        Self::NAMES.iter().enumerate().filter(|(i, _)| self.0 >> i & 1 != 0).map(|(_, n)| *n).collect()
    }

    /// From class names ("cloud", "shadow", "cirrus", "snow", "water"; an empty list masks no class); unknown names
    /// are an error.
    pub fn from_names<S: AsRef<str>>(names: &[S]) -> Result<QaMask, String> {
        let mut m = 0u8;
        for n in names {
            let n = n.as_ref().trim().to_ascii_lowercase();
            match Self::NAMES.iter().position(|k| *k == n) {
                Some(i) => m |= 1 << i,
                None => {
                    return Err(format!(
                        "unknown quality class \"{n}\" (use cloud, shadow, cirrus, snow, water, or \"none\" / \"default\")"
                    ));
                }
            }
        }
        Ok(QaMask(m))
    }

    /// "default" (or empty): cloud, shadow, cirrus and snow; "none": no class (only the fill); else names separated
    /// by commas, semicolons, spaces or "+" ("cloud,shadow,snow").
    pub fn parse(text: &str) -> Result<QaMask, String> {
        let t = text.trim().to_ascii_lowercase();
        match t.as_str() {
            "" | "default" => Ok(Self::DEFAULT),
            "none" => Ok(Self::NONE),
            _ => {
                let names: Vec<&str> = t
                    .split(|c: char| c == ',' || c == ';' || c == '+' || c.is_whitespace())
                    .filter(|n| !n.is_empty())
                    .collect();
                Self::from_names(&names)
            }
        }
    }

    /// Text that `parse` reads back: "default", "none" or the names joined by commas.
    pub fn to_text(self) -> String {
        if self.is_default() {
            "default".into()
        } else if self.0 == 0 {
            "none".into()
        } else {
            self.names().join(",")
        }
    }
}

impl Default for QaMask {
    fn default() -> Self {
        QaMask::DEFAULT
    }
}

/// How the quality band marks usable observations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QaRule {
    #[default]
    None,
    /// Fmask codes: 0 clear land, 1 water, 2 shadow, 3 snow, 4 cloud, 255 fill
    Fmask,
    /// Landsat Collection 2 QA_PIXEL bits: 0 fill, 1 dilated cloud, 2 cirrus, 3 cloud, 4 shadow, 5 snow, 6 clear,
    /// 7 water
    LandsatC2,
    /// a generic mask: 0 = masked, anything else usable
    NonZero,
    /// Sentinel-2's scene classification (SCL): 3 shadow, 6 water, 8 and 9 cloud, 10 cirrus, 11 snow; 0, 1, 2 (no
    /// data, saturated, dark area) always masked, 4, 5 and 7 clear
    Scl,
    /// HLS's Fmask bits (Harmonized Landsat Sentinel-2 v2.0): 0 cirrus, 1 cloud, 2 adjacent to a cloud or shadow, 3
    /// cloud shadow, 4 snow or ice, 5 water; 255 fill
    HlsFmask,
}

impl QaRule {
    /// The C++'s numbers (they enter the caches' keys).
    pub fn code(self) -> i32 {
        self as i32
    }

    pub fn id(self) -> &'static str {
        match self {
            QaRule::Fmask => "fmask",
            QaRule::LandsatC2 => "landsat_c2",
            QaRule::NonZero => "nonzero",
            QaRule::Scl => "scl",
            QaRule::HlsFmask => "hls_fmask",
            QaRule::None => "none",
        }
    }

    /// The rule `id` names (a run's output says which rule its quality band keeps), if it names one.
    pub fn from_id(id: &str) -> Option<QaRule> {
        [QaRule::Fmask, QaRule::LandsatC2, QaRule::NonZero, QaRule::Scl, QaRule::HlsFmask, QaRule::None]
            .into_iter()
            .find(|r| r.id() == id)
    }

    pub fn label(self) -> &'static str {
        match self {
            QaRule::Fmask => "Fmask codes (0 clear, 1 water)",
            QaRule::LandsatC2 => "Landsat C2 QA_PIXEL bits",
            QaRule::NonZero => "Mask (0 = invalid)",
            QaRule::Scl => "Sentinel-2 SCL classes",
            QaRule::HlsFmask => "HLS Fmask bits",
            QaRule::None => "None",
        }
    }

    /// Whether the classes of the mask apply to the rule (the generic mask and no rule have none).
    pub fn has_classes(self) -> bool {
        !matches!(self, QaRule::None | QaRule::NonZero)
    }

    /// What a code is: None for a code that is always masked (fill, no data), else the classes it belongs to (a
    /// set of `QaMask` bits; 0 for a clear pixel).
    fn classes(self, code: u32) -> Option<u8> {
        const CLOUD: u8 = QaMask::CLOUD;
        const SHADOW: u8 = QaMask::SHADOW;
        const CIRRUS: u8 = QaMask::CIRRUS;
        const SNOW: u8 = QaMask::SNOW;
        const WATER: u8 = QaMask::WATER;
        let bit = |b: u32| code >> b & 1 != 0;
        match self {
            QaRule::None => Some(0),
            QaRule::NonZero => (code != 0).then_some(0),
            QaRule::Fmask => match code {
                0 => Some(0),
                1 => Some(WATER),
                2 => Some(SHADOW),
                3 => Some(SNOW),
                4 => Some(CLOUD),
                _ => None,
            },
            QaRule::LandsatC2 => {
                if bit(0) {
                    return None;
                }
                let mut c = 0;
                // the clear bit (6) must be set for the pixel to be free of cloud
                if bit(1) || bit(3) || !bit(6) {
                    c |= CLOUD;
                }
                if bit(4) {
                    c |= SHADOW;
                }
                if bit(2) {
                    c |= CIRRUS;
                }
                if bit(5) {
                    c |= SNOW;
                }
                if bit(7) {
                    c |= WATER;
                }
                Some(c)
            }
            QaRule::Scl => match code {
                0..=2 => None,
                3 => Some(SHADOW),
                4 | 5 | 7 => Some(0),
                6 => Some(WATER),
                8 | 9 => Some(CLOUD),
                10 => Some(CIRRUS),
                11 => Some(SNOW),
                _ => None,
            },
            QaRule::HlsFmask => {
                if code == 255 {
                    return None;
                }
                let mut c = 0;
                if bit(1) || bit(2) {
                    c |= CLOUD;
                }
                if bit(3) {
                    c |= SHADOW;
                }
                if bit(0) {
                    c |= CIRRUS;
                }
                if bit(4) {
                    c |= SNOW;
                }
                if bit(5) {
                    c |= WATER;
                }
                Some(c)
            }
        }
    }

    /// Whether the observation stays: not a fill, and in none of the classes of `mask`.
    pub fn usable_with(self, code: u32, mask: QaMask) -> bool {
        self.classes(code).is_some_and(|c| c & mask.0 == 0)
    }

    /// `usable_with` the default classes (cloud, shadow, cirrus and snow).
    pub fn usable(self, code: u32) -> bool {
        self.usable_with(code, QaMask::DEFAULT)
    }

    /// A cloud, a cloud's shadow or cirrus (what a best available pixel's score keeps its distance from), not
    /// merely a pixel without data, snow or water.
    pub fn is_cloud(self, code: u32) -> bool {
        self.classes(code).is_some_and(|c| c & (QaMask::CLOUD | QaMask::SHADOW | QaMask::CIRRUS) != 0)
    }
}

/// When every date is a file with several bands (e.g. Landsat surface reflectance + QA): what the series shows.
/// Ignored for a single multiband file, where each band is a date.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BandSelection {
    /// the shown band (1-based)
    pub band: i32,
    /// > 0: show the normalized difference (band - nd_band) / (band + nd_band)
    pub nd_band: i32,
    /// > 0: the quality band; unusable observations become no-data
    pub qa_band: i32,
    pub qa_rule: QaRule,
    /// the classes of the quality band that mask (default: cloud, shadow, cirrus and snow)
    pub qa_mask: QaMask,
    /// set by the user: no automatic quality band or index
    pub chosen: bool,
    /// an expression over the date's bands (an index of the library, one typed): shown instead of the band or
    /// normalized difference, before the quality mask
    pub expr: calc::ExprId,
    /// a single file of several bands without dates: Some(true) a stack of variables, Some(false) a series, None
    /// as its bands' names say (each named: a stack)
    pub stack: Option<bool>,
    /// a single file's bands are those of one date (one image), unless the bands carry different dates
    pub one_date: bool,
}

impl Default for BandSelection {
    fn default() -> Self {
        BandSelection {
            band: 1,
            nd_band: 0,
            qa_band: 0,
            qa_rule: QaRule::None,
            qa_mask: QaMask::DEFAULT,
            chosen: false,
            expr: calc::ExprId::NONE,
            stack: None,
            one_date: false,
        }
    }
}

/// One layer of the cube, one date: a file, or a band of a multiband file.
#[derive(Clone, Debug, Default)]
pub struct Layer {
    pub path: String,
    /// the shown band of the file (absolute, 1-based)
    pub band: i32,
    /// the date's bands are band_base + 1 ..= band_base + bands_per_date of the file (0, except embeddings of
    /// several years in one file)
    pub band_base: i32,
    /// a compact file's scale band of this date (absolute, 1-based; 0: none, see CubeInfo::encoding)
    pub scale_band: i32,
    /// Unix seconds (time_is_date), nm (spectral) or the index
    pub time: f64,
    /// the date's text (or the band's or file's name)
    pub label: String,
    pub meta: BandMeta,
    /// of the normalized difference's second band, if any
    pub nd_meta: BandMeta,
    /// a radar's pass of the date ("descending 83", or "orbit 83" from a product's name); empty: unknown
    pub pass: String,
}

#[derive(Clone, Debug, Default)]
pub struct CubeInfo {
    /// unique per open (a thread's reader is made again for another cube)
    pub id: u64,
    pub layers: Vec<Layer>,
    pub width: usize,
    pub height: usize,
    pub data_type: String,
    /// GDAL driver of the first layer (e.g. GTiff)
    pub driver: String,
    pub crs_name: String,
    pub crs_authority: String,
    /// WKT2 of the CRS ("" = none), for reprojection
    pub crs_wkt: String,
    pub geo_transform: Option<[f64; 6]>,
    pub time_is_date: bool,
    /// one file whose bands are wavelengths (hyperspectral): the axis is the spectrum, layers' time in nm
    pub spectral: bool,
    /// one file whose bands are different variables (each named, none a date): a stack, not a series; each band is
    /// a map of its own (its own stretch, its own classes) and the axis is the bands', not time
    pub stack: bool,
    /// each band's wavelength (nm), in the file's band order, when the bands carry one
    pub band_nm: Vec<f64>,
    pub granularity: TimeGranularity,
    /// e.g. "41 files (band 1 of each)"
    pub description: String,
    pub first_path: String,
    /// one file per date: the bands of each file and what the series shows
    pub bands_per_date: usize,
    pub band_names: Vec<String>,
    pub sel: BandSelection,
    /// categorical data declared by the file (a colour table, category names or an attribute table)
    pub file_categorical: bool,
    pub class_colors: BTreeMap<i32, [u8; 4]>,
    pub class_names: BTreeMap<i32, String>,
    /// Zeit's ZEIT_EMBEDDING tag of the first file: a layer of foundation-model embeddings
    pub embedding_tag: String,
    /// Zeit's compact (int8) copy of embeddings: the file's codes, read as the float32 cube they stand for (the
    /// reader and the embeddings' store decode them). A scaled one has a scale band after each date's dimensions
    /// (Layer::scale_band): not a band of the cube, band_base counts it.
    pub encoding: Option<Encoding>,
    /// a variable of a NetCDF / Zarr / HDF file, its bands placed by their coordinates; with more dimensions than
    /// time each combination of the others is a level, sel.band picks the one shown
    pub multidim: bool,
    pub md_variable: String,
    pub md_levels: Vec<String>,
    /// read over the network
    pub remote: bool,
    /// local files whose data are read over the network (a STAC series' VRTs, `remote` false): a pixel of a date
    /// is a few round trips, so a pixel's dates are read several at once
    pub network_sources: bool,
    /// sel.expr compiled over the bands (the reader evaluates it)
    pub expr: Option<Arc<calc::LayerExpr>>,
    /// the shown plain band (no expression, no normalized difference) is a radar band already in decibels, as told
    /// from a sample of its values (radar.rs): its means are taken on the linear power
    pub band_db: bool,
}

impl CubeInfo {
    pub fn t(&self) -> usize {
        self.layers.len()
    }

    /// For what reads the layers' files itself, band by band (a VRT, a script, a zonal statistic), which would see
    /// Zeit's compact embeddings as raw int8 codes: an error naming `tool` for those (CubeReader and the
    /// embeddings' store decode them).
    pub fn require_float_bands(&self, tool: &str) -> Result<(), String> {
        match self.encoding {
            None => Ok(()),
            Some(e) => Err(format!(
                "{tool} does not read Zeit's compact embeddings ({e}, int8); save them as float32 in Zeit \
                 (save_raster without compact=True)"
            )),
        }
    }

    /// The axis is bands (a spectrum, a stack of variables) rather than dates: "bands", else "dates".
    pub fn steps_noun(&self) -> &'static str {
        if self.spectral || self.stack { "bands" } else { "dates" }
    }

    /// The text of a time on the cube's axis: a date at the series' granularity, a wavelength, or the index from 1.
    pub fn format_time(&self, t: f64) -> String {
        if self.spectral {
            format!("{t:.1} nm")
        } else if self.time_is_date {
            dates::format_date(t, self.granularity)
        } else {
            format!("{}", t.round() as i64 + 1)
        }
    }

    /// The passes of a radar series (Layer::pass), each with its dates, the most dates first; empty with fewer than
    /// two different ones known.
    pub fn passes(&self) -> Vec<(String, Vec<usize>)> {
        let mut by: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for (t, l) in self.layers.iter().enumerate().filter(|(_, l)| !l.pass.is_empty()) {
            by.entry(&l.pass).or_default().push(t);
        }
        if by.len() < 2 {
            return Vec::new();
        }
        let mut v: Vec<(String, Vec<usize>)> = by.into_iter().map(|(p, t)| (p.to_string(), t)).collect();
        v.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));
        v
    }

    /// Decimal year of layer t (e.g. 2003.5); the index when there are no dates.
    pub fn decimal_year(&self, t: usize) -> f64 {
        if self.time_is_date { dates::decimal_year(self.layers[t].time) } else { t as f64 }
    }

    /// Inverse of decimal_year, in the chart's x units (Unix seconds or index).
    pub fn x_from_decimal_year(&self, y: f64) -> f64 {
        if !self.time_is_date {
            return y;
        }
        let yi = y.floor() as i32;
        let days = if dates::is_leap(yi) { 366.0 } else { 365.0 };
        (dates::days_from_civil(yi, 1, 1) as f64 + (y - f64::from(yi)) * days) * 86400.0
    }

    /// Time of layer t in decimal years from the first layer (for trends).
    pub fn years_from_start(&self, t: usize) -> f64 {
        if self.time_is_date { (self.layers[t].time - self.layers[0].time) / (365.2425 * 86400.0) } else { t as f64 }
    }

    /// Days since 1970-01-01 of layer t (dates only).
    pub fn unix_day(&self, t: usize) -> i64 {
        (self.layers[t].time / 86400.0).floor() as i64
    }

    /// The layer whose time (date or wavelength) is nearest to `time`.
    pub fn nearest_layer(&self, time: f64) -> usize {
        let mut best = 0;
        for i in 1..self.t() {
            if (self.layers[i].time - time).abs() < (self.layers[best].time - time).abs() {
                best = i;
            }
        }
        best
    }

    pub fn pixel_to_geo(&self, px: f64, py: f64) -> Option<(f64, f64)> {
        let g = self.geo_transform?;
        Some((g[0] + px * g[1] + py * g[2], g[3] + px * g[4] + py * g[5]))
    }

    pub fn geo_to_pixel(&self, gx: f64, gy: f64) -> Option<(f64, f64)> {
        let g = self.geo_transform?;
        let det = g[1] * g[5] - g[2] * g[4];
        if det == 0.0 {
            return None;
        }
        let (dx, dy) = (gx - g[0], gy - g[3]);
        Some(((dx * g[5] - dy * g[2]) / det, (dy * g[1] - dx * g[4]) / det))
    }

    /// The shown quantity is a power in decibels (`calc::is_decibel_power`): a mean shown as a level is then taken on
    /// the linear power and converted back (`stats::power_mean_db`).
    pub fn power_db(&self) -> bool {
        self.expr.as_ref().map_or(self.band_db, |e| e.power_db)
    }

    /// A short text for the shown quantity, e.g. "Band 4" or "ND(nir, red), QA fmask".
    pub fn selection_text(&self) -> String {
        if self.bands_per_date <= 1 {
            return String::new();
        }
        let name = |b: i32| {
            if b >= 1 && (b as usize) <= self.band_names.len() {
                self.band_names[b as usize - 1].clone()
            } else {
                format!("band {b}")
            }
        };
        let mut s = if self.expr.is_some() {
            let l = self.sel.expr.label();
            if l.chars().count() > 40 { format!("{}...", l.chars().take(37).collect::<String>()) } else { l }
        } else if self.sel.nd_band > 0 {
            format!("ND({}, {})", name(self.sel.band), name(self.sel.nd_band))
        } else {
            name(self.sel.band)
        };
        if self.sel.qa_band > 0 && self.sel.qa_rule != QaRule::None {
            s += &format!(", QA {}", name(self.sel.qa_band));
            if self.sel.qa_rule.has_classes() && !self.sel.qa_mask.is_default() {
                s += &format!(" (masks {})", self.sel.qa_mask.to_text());
            }
        }
        s
    }
}

/// The same kind of axis (dates, wavelengths or indices): a chart can share it.
pub fn same_axis(a: &CubeInfo, b: &CubeInfo) -> bool {
    a.time_is_date == b.time_is_date && a.spectral == b.spectral
}

/// Both dated or both spectral: the same time or wavelength can be matched.
pub fn matchable_axis(a: &CubeInfo, b: &CubeInfo) -> bool {
    (a.time_is_date && b.time_is_date) || (a.spectral && b.spectral)
}

/// A series in one local GeoTIFF whose every block holds all its bands (pixel-interleaved), compressed, of many
/// bands: a band read anywhere decompresses all of them, so a date read whole decompresses the whole file (875
/// Landsat bands of a CCDC stack: 20 GB for each date). GDAL keeps the block last decompressed, so a block's
/// other bands cost nothing after its first: read block by block, every date of a block before the next, the file
/// is decompressed once. The block's size and the bytes one decompressed takes, if so. Also an EMIT or Tanager
/// spectrum, whose bands are read together (products::bulk).
pub fn interleaved_blocks(info: &CubeInfo) -> Option<((usize, usize), u64)> {
    use gdal::Metadata;
    let path = &info.layers.first()?.path;
    // (a compact file's codes are decoded by the reader, not read raw)
    if info.network_sources || info.encoding.is_some() || info.t() < 2 || info.layers.iter().any(|l| &l.path != path) {
        return None;
    }
    // an EMIT or Tanager spectrum: every band of a window read at once (products::bulk)
    if products::is_product(path) {
        return products::bulk::block(path);
    }
    let ds = open_raster(path).ok()?;
    let n = ds.raster_count();
    let pixel = ds.metadata_item("INTERLEAVE", "IMAGE_STRUCTURE").is_some_and(|v| v.eq_ignore_ascii_case("PIXEL"));
    let compressed =
        ds.metadata_item("COMPRESSION", "IMAGE_STRUCTURE").is_some_and(|v| !v.eq_ignore_ascii_case("NONE"));
    if ds.driver().short_name() != "GTiff" || !pixel || !compressed || n < 16 {
        return None;
    }
    let rb = ds.rasterband(1).ok()?;
    let (bw, bh) = rb.block_size();
    let bytes =
        (bw * bh * n) as u64 * u64::from(unsafe { gdal_sys::GDALGetDataTypeSizeBytes(rb.band_type() as _) } as u32);
    Some(((bw, bh), bytes))
}

/// Opens a raster read-only. Remote paths are opened without listing their "folder" (one request less per
/// file; side-car files are not looked for).
pub fn open_raster(path: &str) -> gdal::errors::Result<Dataset> {
    // an EMIT or Tanager spectrum, under Janus's own name
    if products::is_product(path) {
        return products::open(path);
    }
    let opts = DatasetOptions {
        open_flags: GdalOpenFlags::GDAL_OF_RASTER | GdalOpenFlags::GDAL_OF_READONLY,
        ..Default::default()
    };
    if !is_remote_path(path) {
        return Dataset::open_ex(path, opts);
    }
    // thread-local: local files keep finding their side-cars (.ovr, .aux.xml, .hdr)
    let key = "GDAL_DISABLE_READDIR_ON_OPEN";
    let old = gdal::config::get_thread_local_config_option(key, "").unwrap_or_default();
    let _ = gdal::config::set_thread_local_config_option(key, "EMPTY_DIR");
    let ds = Dataset::open_ex(path, opts);
    let _ = if old.is_empty() {
        gdal::config::clear_thread_local_config_option(key)
    } else {
        gdal::config::set_thread_local_config_option(key, &old)
    };
    ds
}

pub(crate) fn band_meta(b: &gdal::raster::RasterBand) -> BandMeta {
    BandMeta { no_data: b.no_data_value(), scale: b.scale().unwrap_or(1.0), offset: b.offset().unwrap_or(0.0) }
}

/// The CRS of a dataset: its name, authority and WKT2.
fn read_crs(ds: &Dataset, info: &mut CubeInfo) {
    let Ok(srs) = ds.spatial_ref() else { return };
    info.crs_name = srs.name().unwrap_or_default();
    if let (Some(a), Ok(c)) = (srs.auth_name(), srs.auth_code()) {
        info.crs_authority = format!("{a}:{c}");
    }
    // SAFETY: the handle belongs to `srs`, alive for the call.
    info.crs_wkt = unsafe { wkt2(srs.to_c_hsrs()) };
}

/// # Safety
/// `srs` must be a valid spatial reference handle.
unsafe fn wkt2(srs: gdal_sys::OGRSpatialReferenceH) -> String {
    let opt = CString::new("FORMAT=WKT2_2019").unwrap();
    let opts = [opt.as_ptr(), std::ptr::null()];
    let mut out: *mut std::ffi::c_char = std::ptr::null_mut();
    // SAFETY: GDAL allocates the string, freed with VSIFree.
    unsafe {
        if gdal_sys::OSRExportToWktEx(srs, &mut out, opts.as_ptr()) != 0 || out.is_null() {
            return String::new();
        }
        let s = CStr::from_ptr(out).to_string_lossy().into_owned();
        gdal_sys::VSIFree(out as *mut std::ffi::c_void);
        s
    }
}

/// Classes declared on a band: a colour table, category names, an attribute table.
fn read_class_info(b: &gdal::raster::RasterBand, info: &mut CubeInfo) {
    if let Some(ct) = b.color_table() {
        info.file_categorical = true;
        for i in 0..ct.entry_count().min(65536) {
            if let Some(e) = ct.entry_as_rgb(i) {
                let a = if e.a != 0 { e.a } else { 255 };
                info.class_colors.insert(i as i32, [e.r as u8, e.g as u8, e.b as u8, a as u8]);
            }
        }
    }
    // SAFETY: GDAL's lists and tables belong to the band, read only while it lives.
    unsafe {
        let h = b.c_rasterband();
        let names = gdal_sys::GDALGetRasterCategoryNames(h);
        if !names.is_null() {
            let mut i = 0;
            while !(*names.add(i)).is_null() {
                let s = CStr::from_ptr(*names.add(i)).to_string_lossy().into_owned();
                if !s.is_empty() {
                    info.class_names.insert(i as i32, s);
                }
                i += 1;
            }
            if !info.class_names.is_empty() {
                info.file_categorical = true;
            }
        }
        let rat = gdal_sys::GDALGetDefaultRAT(h);
        if !rat.is_null() {
            use gdal_sys::GDALRATFieldUsage::*;
            let col = |u| gdal_sys::GDALRATGetColOfUsage(rat, u);
            let value = if col(GFU_MinMax) >= 0 { col(GFU_MinMax) } else { col(GFU_Min) };
            let (name, r, g, bl) = (col(GFU_Name), col(GFU_Red), col(GFU_Green), col(GFU_Blue));
            for row in 0..gdal_sys::GDALRATGetRowCount(rat).min(65536) {
                let v = if value >= 0 { gdal_sys::GDALRATGetValueAsInt(rat, row, value) } else { row };
                if name >= 0 {
                    let s = gdal_sys::GDALRATGetValueAsString(rat, row, name);
                    if !s.is_null() && *s != 0 {
                        info.class_names.insert(v, CStr::from_ptr(s).to_string_lossy().into_owned());
                    }
                }
                if r >= 0 && g >= 0 && bl >= 0 {
                    let c = |k| gdal_sys::GDALRATGetValueAsInt(rat, row, k) as u8;
                    info.class_colors.insert(v, [c(r), c(g), c(bl), 255]);
                }
            }
            if name >= 0 || r >= 0 {
                info.file_categorical = true;
            }
        }
    }
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// An embedding dimension's band name: "A00", "A63"...
fn is_dim(s: &str) -> bool {
    s.len() >= 2 && s.starts_with('A') && s[1..].bytes().all(|c| c.is_ascii_digit())
}

/// A file of a series of one file a date: compact like the first (the same encoding, the same bands, the scale band
/// of the scaled encoding last), or neither compact.
fn check_compact_file(ds: &Dataset, f: &str, want: Option<Encoding>, n: usize) -> Result<(), String> {
    let got = ds
        .metadata_item(compact::ENCODING_TAG, "")
        .map(|t| Encoding::parse(&t))
        .transpose()
        .map_err(|e| format!("{f}: {e}"))?;
    let name = |e: Option<Encoding>| e.map_or("float", Encoding::name);
    if got != want {
        return Err(format!(
            "{f}: a series of embeddings does not mix compact (int8) files with others or two encodings ({} here, {}              in the first file)",
            name(got),
            name(want)
        ));
    }
    if let Some(e) = got {
        let count = ds.raster_count();
        let scale_last = count > 0
            && ds
                .rasterband(count)
                .ok()
                .and_then(|b| b.description().ok())
                .is_some_and(|d| compact::is_scale_label(&d));
        if count != n || scale_last != (e == Encoding::Scaled) || count <= e.extra_bands() {
            return Err(format!("{f}: not a compact embeddings file of Zeit like the first ({e}, {n} bands)"));
        }
    }
    Ok(())
}

/// Interprets the inputs: a folder, a wildcard pattern (*, ?), a list of files or a single file (multiband = 1
/// band per date). `sel` chooses the band(s) used when each file is one date.
pub fn open_cube(inputs: &[String], sel: &BandSelection) -> Result<CubeInfo, String> {
    // the calculator's VRTs compute with a pixel function of ours
    calc::vrt::register();
    // EMIT and Tanager files open as their spectrum (products.rs)
    let files: Vec<String> =
        inputs::expand_inputs(inputs).into_iter().map(|f| products::product_path(&f).unwrap_or(f)).collect();
    if files.is_empty() {
        return Err("No raster files found.".into());
    }
    // a STAC series from Planetary Computer: its containers signed before anything is read
    stac::sign_vrt_inputs(&files);
    let open = |f: &str| {
        open_raster(f).map_err(|e| {
            let mut m = format!("{f}: {e}");
            if is_remote_path(f) {
                m += "\n(remote: check the address and the connection; private buckets need credentials, \
                      e.g. AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY or a signed URL)";
            }
            m
        })
    };
    let first = open(&files[0])?;
    let (width, height) = first.raster_size();
    let mut info = CubeInfo {
        id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
        width,
        height,
        first_path: files[0].clone(),
        remote: is_remote_path(&files[0]),
        network_sources: is_remote_path(&files[0]) || remote::vrt_reads_network(&files[0]),
        bands_per_date: 1,
        ..Default::default()
    };
    if first.raster_count() == 0 {
        // a container of variables (NetCDF, Zarr, HDF): the interface asks which one; a lone one opens by itself
        let vars = if files.len() == 1 { multidim::list_variables(&files[0]) } else { Vec::new() };
        drop(first);
        if vars.len() == 1 {
            return open_cube(&[vars[0].dataset.clone()], sel);
        }
        if vars.is_empty() {
            return Err(format!("{}: no raster bands.", files[0]));
        }
        let mut e = format!("{} holds {} variables; open one of them:", files[0], vars.len());
        for v in &vars {
            e += &format!("\n  {}", v.dataset);
        }
        return Err(e);
    }
    info.data_type = first.rasterband(1).map(|b| b.band_type().name()).unwrap_or_default();
    if let Some(array) = products::product_array(&files[0]) {
        // (the Display panel's list of the file's variables shows which one this is)
        info.md_variable = array.to_string();
        info.driver = products::driver_name(&files[0]).to_string();
    } else {
        info.driver = first.driver().short_name();
    }
    info.geo_transform = first.geo_transform().ok();
    read_crs(&first, &mut info);

    // where each layer's date is looked for
    let mut time_texts: Vec<String> = Vec::new();
    // one file whose every band has a name of its own: a stack, unless the names are dates (or the user said
    // otherwise)
    let (mut may_stack, mut named_bands) = (false, false);
    let n = first.raster_count();
    // one file of embeddings: a year with D bands, or zeit.save_raster's every year in one file (bands
    // "<date>_<dimension>", date after date)
    let (mut packed_dates, mut packed_dims) = (0usize, 0usize);
    let (mut packed_prefix, mut packed_names) = (Vec::new(), Vec::new());
    // Zeit's compact (int8) copy of embeddings: decoded when read (compact.rs)
    let encoding = first
        .metadata_item(compact::ENCODING_TAG, "")
        .map(|t| Encoding::parse(&t))
        .transpose()
        .map_err(|e| format!("{}: {e}", files[0]))?;
    let mut scale_at: Vec<usize> = Vec::new();
    if files.len() == 1 && n >= 16 {
        let tag = first.metadata_item("ZEIT_EMBEDDING", "");
        let mut descs: Vec<String> = (1..=n)
            .map(|b| first.rasterband(b).ok().and_then(|rb| rb.description().ok()).unwrap_or_default())
            .collect();
        // the scaled encoding's scale bands are not dimensions: set aside, the rest as a float32 file's bands
        if encoding == Some(Encoding::Scaled) {
            scale_at = (0..n).filter(|&b| compact::is_scale_label(&descs[b])).collect();
            let mut b = 0;
            descs.retain(|_| {
                b += 1;
                !scale_at.contains(&(b - 1))
            });
        }
        let nd = descs.len();
        let split: Vec<(String, String)> = descs
            .iter()
            .map(|d| match d.rfind('_') {
                Some(u) => (d[..u].to_string(), d[u + 1..].to_string()),
                None => (String::new(), d.clone()),
            })
            .collect();
        let dims = descs.iter().all(|d| is_dim(d));
        let prefixed = descs.iter().zip(&split).all(|(d, (_, name))| d.contains('_') && is_dim(name));
        if prefixed {
            // dates in blocks of D bands with the same dimension names
            let mut d = 1;
            while d < nd && split[d].0 == split[0].0 {
                d += 1;
            }
            let ok = nd.is_multiple_of(d)
                && (0..nd).all(|b| split[b].0 == split[b / d * d].0 && split[b].1 == split[b % d].1);
            if ok && d >= 16 {
                packed_dates = nd / d;
                packed_dims = d;
                packed_prefix = (0..packed_dates).map(|g| split[g * d].0.clone()).collect();
                packed_names = split[..d].iter().map(|s| s.1.clone()).collect();
            }
        } else if dims || tag.is_some() {
            // one year
            packed_dates = 1;
            packed_dims = nd;
            packed_names = descs
                .iter()
                .enumerate()
                .map(|(b, d)| if d.is_empty() { format!("Band {}", b + 1) } else { d.clone() })
                .collect();
            packed_prefix.push(display_name(&files[0]));
        }
        if packed_dates > 0
            && let Some(t) = tag
        {
            info.embedding_tag = t;
        }
    }

    if let Some(e) = encoding {
        let want = e.extra_bands();
        // the file's bands: each date's dimensions, then (scaled) its scale band
        let layout = files.len() > 1 // (a file a date: each file's layout is checked as it is read)
            || packed_dates > 0
            && n == packed_dates * (packed_dims + want)
            && scale_at.iter().copied().eq((0..packed_dates * want).map(|g| (g + 1) * (packed_dims + 1) - 1));
        if !layout {
            return Err(format!(
                "{}: not a compact embeddings file of Zeit ({e}: every date's bands A00... of 16 or more dimensions{})",
                files[0],
                if want > 0 { ", then its scale band" } else { "" }
            ));
        }
        info.encoding = Some(e);
    }

    // several bands a date, date after date, dated by the bands' names, Zeit's tag or a file of dates next to it
    // (or a band a date, dated so)
    let groups = if files.len() == 1 && packed_dates == 0 && n >= 2 && !info.remote {
        grouped::date_groups(&first, &files[0], n)
    } else {
        None
    };
    let dated = groups.as_ref().is_some_and(|g| g.bands >= 2);
    if let Some(g) = groups.as_ref().filter(|_| dated) {
        packed_dates = g.dates.len();
        packed_dims = g.bands;
        packed_prefix = g.dates.clone();
        packed_names = g.names.clone();
    }
    let from = |g: &grouped::DateGroups| {
        if g.source.is_empty() { String::new() } else { format!(", dates from {}", g.source) }
    };
    // compressed with every band in each block: each band read decompresses all of them (~70x slower on a
    // 224-band EnMAP scene)
    let slow = {
        let il = first.metadata_item("INTERLEAVE", "IMAGE_STRUCTURE");
        let comp = first.metadata_item("COMPRESSION", "IMAGE_STRUCTURE");
        let slow = il.is_some_and(|v| v.eq_ignore_ascii_case("PIXEL")) && comp.is_some() && n >= 16;
        if slow { ", every band in each block (pixel-interleaved): read block by block" } else { "" }
    };

    if packed_dates > 0 {
        info.bands_per_date = packed_dims;
        info.band_names = packed_names;
        info.sel = *sel;
        info.sel.nd_band = info.sel.nd_band.min(packed_dims as i32);
        if dated {
            info.sel.qa_band = info.sel.qa_band.min(packed_dims as i32);
            quality_by_name(&mut info, sel);
        } else {
            info.sel.qa_band = 0;
            info.sel.qa_rule = QaRule::None;
        }
        info.sel.band = info.sel.band.clamp(1, packed_dims as i32);
        // radar: its linear backscatter in decibels
        let date_bands = packed_dims + info.encoding.map_or(0, Encoding::extra_bands);
        let dates: Vec<(&str, usize)> = (0..packed_dates).map(|g| (files[0].as_str(), g * date_bands)).collect();
        let shown = BandSelection { expr: radar::default_display(&mut info, sel, &dates).unwrap_or(sel.expr), ..*sel };
        if shown.expr.is_some() {
            let e = compile_expr(&info, &shown)?;
            info.sel.expr = resolved_expr(&info, shown.expr);
            info.sel.band = e.bands.first().copied().unwrap_or(1).clamp(1, packed_dims as i32);
            info.sel.nd_band = 0;
            info.expr = Some(Arc::new(e));
        }
        // a compact file's date has its scale band too; its codes are decoded to NaN and floats on reading, so no
        // nodata (-128) or scale of the file's own applies
        let per_date = packed_dims + info.encoding.map_or(0, Encoding::extra_bands);
        for (g, prefix) in packed_prefix.iter().enumerate() {
            let base = (g * per_date) as i32;
            let band = base + info.sel.band;
            let rb = first.rasterband(band as usize).map_err(|e| e.to_string())?;
            let nd_meta = if info.sel.nd_band > 0 {
                first.rasterband((base + info.sel.nd_band) as usize).map(|b| band_meta(&b)).unwrap_or_default()
            } else {
                BandMeta::default()
            };
            let (meta, nd_meta) = if info.encoding.is_some() {
                (BandMeta::default(), BandMeta::default())
            } else {
                (band_meta(&rb), nd_meta)
            };
            time_texts.push(prefix.clone());
            info.layers.push(Layer {
                path: files[0].clone(),
                band,
                band_base: base,
                scale_band: if info.encoding == Some(Encoding::Scaled) { base + packed_dims as i32 + 1 } else { 0 },
                label: prefix.clone(),
                meta,
                nd_meta,
                ..Default::default()
            });
        }
        info.description = match groups.as_ref().filter(|_| dated) {
            Some(g) => format!("1 file, {packed_dates} dates x {packed_dims} bands{}{slow}", from(g)),
            None => format!(
                "1 file, {packed_dates} date{} x {packed_dims} bands (embeddings)",
                if packed_dates > 1 { "s" } else { "" }
            ),
        };
    } else if files.len() == 1 {
        // one file: each band is one date, or one wavelength of a spectrum
        let nm = spectral::band_wavelengths(&first, &files[0]);
        info.band_nm = nm.clone();
        info.spectral = !nm.is_empty();
        // the bands of one image (asked for), not a date or a wavelength each; a stack of different dates stays one
        let one_date = sel.one_date
            && n >= 2
            && groups.is_none()
            && !bands_dated(&first, n)
            && multidim::read_md_bands(&first, &files[0]).is_none();
        // an index of a spectrum (picked in the Display panel): one map, the normalized difference of two of its
        // bands, dated by the file's name
        if one_date || info.spectral && (sel.chosen && sel.nd_band > 0 || sel.expr.is_some()) {
            info.spectral = false;
            info.bands_per_date = n;
            info.band_names = spectral::band_names_with_nm(&first, &nm);
            info.sel = BandSelection {
                band: sel.band.clamp(1, n as i32),
                nd_band: if sel.expr.is_some() || sel.nd_band <= 0 { 0 } else { sel.nd_band.min(n as i32) },
                qa_band: if one_date { sel.qa_band.clamp(0, n as i32) } else { 0 },
                qa_rule: if one_date { sel.qa_rule } else { QaRule::None },
                qa_mask: if one_date { sel.qa_mask } else { QaMask::DEFAULT },
                chosen: !one_date || sel.chosen,
                expr: sel.expr,
                stack: None,
                one_date,
            };
            if one_date {
                quality_by_name(&mut info, sel);
            }
            if sel.expr.is_some() {
                let e = compile_expr(&info, sel)?;
                info.sel.expr = resolved_expr(&info, sel.expr);
                info.sel.band = e.bands.first().copied().unwrap_or(1);
                info.expr = Some(Arc::new(e));
            }
            let rb = first.rasterband(info.sel.band as usize).map_err(|e| e.to_string())?;
            let nd_meta = if info.sel.nd_band > 0 {
                band_meta(&first.rasterband(info.sel.nd_band as usize).map_err(|e| e.to_string())?)
            } else {
                BandMeta::default()
            };
            let label = display_name(&files[0]);
            info.layers.push(Layer {
                path: files[0].clone(),
                band: info.sel.band,
                label: label.clone(),
                meta: band_meta(&rb),
                nd_meta,
                ..Default::default()
            });
            let of = if one_date { "one date of" } else { "of a spectrum of" };
            info.description = format!("1 file, {} {of} {n} bands", info.selection_text());
            // the scene's date, if its name has one (else the one its bands all carry)
            let banded = || one_date.then(|| dates::parse_date(&band_text(&first.rasterband(1).ok()?))).flatten();
            if let Some((t, g)) = dates::parse_date(&label).or_else(banded) {
                info.layers[0].time = t;
                info.time_is_date = true;
                info.granularity = g;
                info.layers[0].label = info.format_time(t);
            }
            return Ok(info);
        }
        // a NetCDF / Zarr variable: bands placed by their coordinates (CF time), one level of the others at a time
        if !info.spectral
            && let Some(md) = multidim::read_md_bands(&first, &files[0])
        {
            return open_multidim(info, first, &files[0], md, sel);
        }
        let mut names = std::collections::HashSet::new();
        may_stack = n > 1 && !info.spectral;
        named_bands = may_stack;
        for b in 1..=n {
            let rb = first.rasterband(b).map_err(|e| e.to_string())?;
            if b == 1 && !info.spectral {
                read_class_info(&rb, &mut info);
            }
            let desc = rb.description().unwrap_or_default();
            named_bands &= !desc.trim().is_empty() && names.insert(desc.trim().to_lowercase());
            time_texts.push(band_text(&rb));
            info.layers.push(Layer {
                path: files[0].clone(),
                band: b as i32,
                label: if desc.is_empty() { format!("band {b}") } else { desc },
                time: if info.spectral { nm[b - 1] } else { 0.0 },
                meta: band_meta(&rb),
                ..Default::default()
            });
        }
        if info.spectral {
            info.layers.sort_by(|a, b| a.time.total_cmp(&b.time));
            for i in 0..info.t() {
                info.layers[i].label = info.format_time(info.layers[i].time);
            }
            info.description = format!(
                "1 file, {n} bands, {:.0} to {:.0} nm (spectrum){}",
                info.layers[0].time,
                info.layers[info.t() - 1].time,
                slow
            );
            return Ok(info);
        }
        // a lone band says its date as a file of many does: by its name
        if n == 1 && dates::parse_date(&time_texts[0]).is_none() {
            time_texts[0] = display_name(&files[0]);
        }
        // a band a date, its dates in a file next to it or Zeit's tag
        let mut dates_from = String::new();
        if let Some(g) = &groups {
            time_texts = g.dates.clone();
            dates_from = from(g);
        }
        info.description = format!("1 file, {n} bands (1 band = 1 date){dates_from}{slow}");
    } else {
        // a file a date of compact embeddings: the dimensions, and (scaled) the scale band last, not a band of the cube
        let dims = n - encoding.map_or(0, Encoding::extra_bands);
        check_compact_file(&first, &files[0], encoding, n)?;
        info.encoding = encoding;
        info.bands_per_date = dims;
        info.band_nm = spectral::series_band_wavelengths(&first, &files[0]);
        info.band_names = spectral::band_names_with_nm(&first, &info.band_nm);
        if encoding.is_some() {
            info.band_nm.truncate(dims);
            info.band_names.truncate(dims);
        }
        info.sel = *sel;
        // bands with wavelengths (e.g. a series of EnMAP scenes): NDVI rather than the first band (418 nm on
        // EnMAP), unless a band was asked for
        if !sel.chosen
            && sel.band == 1
            && sel.nd_band == 0
            && let Some((a, b)) = spectral::index_bands(&info.band_nm, &spectral::INDICES[0])
        {
            info.sel.band = a;
            info.sel.nd_band = b;
        }
        quality_by_name(&mut info, sel);
        // radar: its linear backscatter in decibels
        let dates: Vec<(&str, usize)> = files.iter().map(|f| (f.as_str(), 0)).collect();
        let shown = BandSelection { expr: radar::default_display(&mut info, sel, &dates).unwrap_or(sel.expr), ..*sel };
        // an expression: compiled over the bands' names, the first band it reads stands for the shown one
        if shown.expr.is_some() {
            let e = compile_expr(&info, &shown)?;
            info.sel.expr = resolved_expr(&info, shown.expr);
            info.sel.band = e.bands.first().copied().unwrap_or(1);
            info.sel.nd_band = 0;
            info.expr = Some(Arc::new(e));
        }
        if let Some(t) = first.metadata_item("ZEIT_EMBEDDING", "") {
            info.embedding_tag = t;
        }
        drop(first);
        // remote files: each open is a few round trips (~1 s), so they are opened 16 at a time
        let mut pre: Vec<Option<Dataset>> = (0..files.len()).map(|_| None).collect();
        if info.remote && files.len() > 1 {
            for chunk in (0..files.len()).collect::<Vec<_>>().chunks(16) {
                let opened: Vec<(usize, Result<Dataset, String>)> = janus_gdal::thread::scope(|s| {
                    let hs: Vec<_> = chunk
                        .iter()
                        .map(|&i| {
                            let f = files[i].as_str();
                            (i, s.spawn(move || open_raster(f).map_err(|e| e.to_string())))
                        })
                        .collect();
                    hs.into_iter().map(|(i, h)| (i, h.join().unwrap_or_else(|_| Err("panicked".into())))).collect()
                });
                for (i, r) in opened {
                    pre[i] = Some(r.map_err(|e| format!("{}: {e}", files[i]))?);
                }
            }
        }
        let s = info.sel;
        for (fi, f) in files.iter().enumerate() {
            let ds = match pre[fi].take() {
                Some(d) => d,
                None => open(f)?,
            };
            check_compact_file(&ds, f, encoding, n)?;
            if ds.raster_size() != (width, height) {
                let (w, h) = ds.raster_size();
                return Err(format!(
                    "{}: size {w}x{h} differs from the 1st file ({width}x{height}).",
                    inputs::display_name(f)
                ));
            }
            let need = s.band.max(s.nd_band).max(s.qa_band).max(info.expr.as_ref().map_or(0, |e| e.max_band()));
            if need as usize > ds.raster_count() {
                return Err(format!("{f}: has no band {need}."));
            }
            let rb = ds.rasterband(s.band as usize).map_err(|e| format!("{f}: {e}"))?;
            let nd_meta = if s.nd_band > 0 {
                ds.rasterband(s.nd_band as usize).map(|b| band_meta(&b)).unwrap_or_default()
            } else {
                if info.layers.is_empty() {
                    read_class_info(&rb, &mut info);
                }
                BandMeta::default()
            };
            let label = display_name(f);
            time_texts.push(label.clone());
            // what a catalog's series wrote in the date's file, else what a radar product's name tells. (Not of a
            // remote file: its metadata may look for a side-car, a request more.)
            let pass = (!is_remote_path(f))
                .then(|| ds.metadata_item(stac::ORBIT_METADATA, ""))
                .flatten()
                .filter(|p| !p.is_empty())
                .or_else(|| stac::orbit_from_name(f))
                .unwrap_or_default();
            // a compact file's codes are decoded when read: no nodata or scale of the file's own
            let (meta, nd_meta) =
                if encoding.is_some() { (BandMeta::default(), BandMeta::default()) } else { (band_meta(&rb), nd_meta) };
            info.layers.push(Layer {
                path: f.clone(),
                band: s.band,
                scale_band: if encoding == Some(Encoding::Scaled) { dims as i32 + 1 } else { 0 },
                label,
                meta,
                nd_meta,
                pass,
                ..Default::default()
            });
        }
        info.description = format!(
            "{} files ({} of each)",
            files.len(),
            if info.bands_per_date > 1 { info.selection_text() } else { "band 1".into() }
        );
    }

    // Dates: only used if every layer has one. Files in a folder each, with the date on the folder (Sentinel-2
    // COGs on AWS: .../S2B_23KPQ_20230811_0_L2A/B04.tif), take their folder's.
    let folders: Vec<String> = info
        .layers
        .iter()
        .map(|l| {
            let f = dataset_file(&l.path).split('?').next().unwrap_or("");
            let parts: Vec<&str> = f.split(['/', '\\']).collect();
            if parts.len() >= 2 { parts[parts.len() - 2].to_string() } else { String::new() }
        })
        .collect();
    let mut distinct = folders.clone();
    distinct.sort();
    distinct.dedup();
    let folder_per_file = files.len() > 1 && distinct.len() == folders.len();
    let mut found = Vec::with_capacity(info.t());
    for (i, text) in time_texts.iter().enumerate() {
        match dates::parse_date(text).or_else(|| folder_per_file.then(|| dates::parse_date(&folders[i])).flatten()) {
            Some(d) => found.push(d),
            None => break,
        }
    }
    if found.len() == info.t() {
        for (l, (t, _)) in info.layers.iter_mut().zip(&found) {
            l.time = *t;
        }
        info.layers.sort_by(|a, b| a.time.total_cmp(&b.time));
        info.time_is_date = true;
        info.granularity = found.iter().map(|d| d.1).fold(TimeGranularity::Year, Ord::max);
        for i in 0..info.t() {
            info.layers[i].label = info.format_time(info.layers[i].time);
        }
    } else {
        for (i, l) in info.layers.iter_mut().enumerate() {
            l.time = i as f64;
        }
        if may_stack && sel.stack.unwrap_or(named_bands) {
            info.stack = true;
            info.sel.stack = Some(true);
            info.description = format!("1 file, a stack of {} bands", info.t());
        }
    }
    Ok(info)
}

/// Where a band's date is looked for: its description and its metadata.
fn band_text(rb: &gdal::raster::RasterBand) -> String {
    let mut text = rb.description().unwrap_or_default();
    for item in rb.metadata_domain("").unwrap_or_default() {
        text.push(' ');
        text.push_str(&item);
    }
    text
}

/// Whether every band has a date of its own: at least two different ones.
fn bands_dated(ds: &Dataset, n: usize) -> bool {
    let dates: Option<Vec<f64>> =
        (1..=n).map(|b| Some(dates::parse_date(&band_text(&ds.rasterband(b).ok()?))?.0)).collect();
    dates.is_some_and(|d| d.iter().any(|t| *t != d[0]))
}

/// The quality rule a band's name suggests (Fmask, QA_PIXEL, SCL), None if it names none.
pub fn quality_rule_of_name(name: &str) -> QaRule {
    let l = name.to_lowercase();
    if l.contains("fmask") {
        QaRule::Fmask
    } else if l.contains("qa_pixel") {
        QaRule::LandsatC2
    } else if l == "scl" || l.starts_with("scl ") || l.starts_with("scl_") {
        QaRule::Scl
    } else {
        QaRule::None
    }
}

/// A quality band recognised by name masks clouds from the start (the Display panel can turn it off).
fn quality_by_name(info: &mut CubeInfo, sel: &BandSelection) {
    if !sel.chosen && sel.qa_band == 0 {
        for (b, name) in info.band_names.iter().enumerate() {
            let rule = quality_rule_of_name(name);
            if rule != QaRule::None {
                info.sel.qa_band = b as i32 + 1;
                info.sel.qa_rule = rule;
                break;
            }
        }
    } else if sel.qa_band > 0 && sel.qa_rule == QaRule::None {
        // a quality band given without its rule (the MCP's, a script's): the rule its name says
        if let Some(name) = info.band_names.get(sel.qa_band as usize - 1) {
            info.sel.qa_rule = quality_rule_of_name(name);
        }
    }
    if info.sel.qa_band <= 0 {
        info.sel.qa_rule = QaRule::None;
    }
    if info.sel.qa_rule == QaRule::None {
        info.sel.qa_band = 0;
    }
}

/// An index of the library given by its name (--expr EVI) as its formula over the cube's bands, under its name:
/// what the Display panel shows and edits.
fn resolved_expr(info: &CubeInfo, expr: calc::ExprId) -> calc::ExprId {
    let text = expr.text();
    let Some(ix) = calc::indices::find(text.trim()) else { return expr };
    match ix.formula_for(&calc::BandNames::of(info), &info.band_nm) {
        Some(f) => calc::ExprId::intern(&ix.name, &f),
        None => expr,
    }
}

/// The selection's expression compiled over the cube's bands (an error says where).
fn compile_expr(info: &CubeInfo, sel: &BandSelection) -> Result<calc::LayerExpr, String> {
    let names = calc::BandNames::of(info);
    let mut text = sel.expr.text();
    // an index of the library by its name (--expr EVI): its formula over these bands
    if let Some(ix) = calc::indices::find(text.trim()) {
        if !ix.usable(&names) {
            return Err(format!("{} needs bands this series lacks: {}", ix.title(), ix.missing(&names).join(", ")));
        }
        text =
            ix.formula_for(&names, &info.band_nm).ok_or_else(|| format!("{} needs a value no band gives", ix.name))?;
    }
    calc::LayerExpr::compile(&text, &names).map_err(|e| {
        let (line, col) = e.line_col(&text);
        format!("the expression {text:?}: {} (line {line}, column {col})", e.message)
    })
}

/// A NetCDF / Zarr variable: one level's bands, by their time coordinate.
fn open_multidim(
    mut info: CubeInfo,
    ds: Dataset,
    path: &str,
    md: multidim::MdBands,
    sel: &BandSelection,
) -> Result<CubeInfo, String> {
    info.multidim = true;
    let (var, file) = (display_name(path), display_name(dataset_file(path)));
    info.md_variable = if var.len() > file.len() + 1 { var[file.len() + 1..].to_string() } else { String::new() };
    if info.md_variable.is_empty()
        && let Some(v) = ds.rasterband(1).ok().and_then(|b| b.metadata_item("NETCDF_VARNAME", ""))
    {
        info.md_variable = v; // a file of one variable, opened by its name
    }
    if md.levels.len() > 1 {
        info.md_levels = md.levels.clone();
    }
    info.sel = BandSelection {
        band: sel.band.clamp(1, md.levels.len().max(1) as i32),
        chosen: sel.chosen,
        ..Default::default()
    };
    for b in 1..=ds.raster_count() {
        if md.level[b - 1] != info.sel.band as usize - 1 {
            continue;
        }
        let Ok(rb) = ds.rasterband(b) else { continue };
        if info.layers.is_empty() {
            read_class_info(&rb, &mut info);
        }
        info.layers.push(Layer {
            path: path.to_string(),
            band: b as i32,
            time: md.time[b - 1],
            meta: band_meta(&rb),
            ..Default::default()
        });
    }
    if info.layers.is_empty() {
        return Err(format!("{path}: no bands for the chosen level."));
    }
    info.layers.sort_by(|a, b| a.time.total_cmp(&b.time));
    if md.time_is_date {
        info.time_is_date = true;
        info.granularity = dates::granularity_of(info.layers.iter().map(|l| l.time));
        for i in 0..info.t() {
            info.layers[i].label = info.format_time(info.layers[i].time);
        }
    } else {
        // the axis' coordinate, as an index
        for (i, l) in info.layers.iter_mut().enumerate() {
            l.label = format!("{} {}", md.time_dim, multidim::format_g6(l.time));
            l.time = i as f64;
        }
    }
    // lon/lat grids without a grid mapping (most climate files): WGS 84, so basemaps, vectors and other layers
    // line up
    if let Some(g) = info.geo_transform
        && info.crs_wkt.is_empty()
    {
        let (x1, y1) = (g[0] + g[1] * info.width as f64, g[3] + g[5] * info.height as f64);
        if g[0].min(x1) >= -180.5
            && g[0].max(x1) <= 360.5
            && g[3].min(y1) >= -90.5
            && g[3].max(y1) <= 90.5
            && let Ok(wgs) = gdal::spatial_ref::SpatialRef::from_epsg(4326)
        {
            // SAFETY: the handle belongs to `wgs`, alive for the call.
            info.crs_wkt = unsafe { wkt2(wgs.to_c_hsrs()) };
            info.crs_name = "WGS 84 (assumed: lon/lat grid without a grid mapping)".into();
            info.crs_authority = "EPSG:4326".into();
        }
    }
    let mut d = format!(
        "{} variable{}, {}{}",
        info.driver,
        if info.md_variable.is_empty() { String::new() } else { format!(" {}", info.md_variable) },
        info.t(),
        if md.time_is_date { " dates".to_string() } else { format!(" steps of {}", md.time_dim) }
    );
    if !info.md_levels.is_empty() {
        d += &format!(", {}", info.md_levels[info.sel.band as usize - 1]);
    }
    let cal = md.calendar.to_lowercase();
    if !md.calendar.is_empty() && cal != "standard" && cal != "gregorian" && cal != "proleptic_gregorian" {
        d += &format!(" ({} calendar)", md.calendar);
    }
    info.description = d;
    Ok(info)
}

/// What files would open as, from their names alone (dates as open_cube reads them): "41 rasters, 1985 to 2025,
/// yearly"; empty without files.
pub fn describe_series_files(names: &[String]) -> String {
    if names.is_empty() {
        return String::new();
    }
    let stem =
        |n: &str| std::path::Path::new(n).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    if let Some(n) = names.iter().find(|n| remote::is_enmap_spectral_image(std::path::Path::new(n))) {
        let d = dates::parse_date(&stem(n)).map(|(t, _)| format!(", {}", dates::format_date(t, TimeGranularity::Day)));
        return format!("EnMAP scene{} (opens its spectrum)", d.unwrap_or_default());
    }
    let parsed: Vec<(f64, TimeGranularity)> = names.iter().filter_map(|n| dates::parse_date(&stem(n))).collect();
    let n = names.len();
    if parsed.len() < n {
        return if parsed.is_empty() {
            format!("{n} rasters, no dates in the names (ordered by name)")
        } else {
            format!("{n} rasters, dates in {} of the names (ordered by name)", parsed.len())
        };
    }
    let gran = parsed.iter().map(|p| p.1).fold(TimeGranularity::Year, Ord::max);
    let mut times: Vec<f64> = parsed.iter().map(|p| p.0).collect();
    times.sort_by(f64::total_cmp);
    if n == 1 {
        return format!("1 raster, {}", dates::format_date(times[0], gran));
    }
    let mut gaps: Vec<f64> = times.windows(2).map(|w| (w[1] - w[0]) / 86400.0).collect();
    let m = gaps.len() / 2;
    let gap = *gaps.select_nth_unstable_by(m, f64::total_cmp).1;
    let every = if (360.0..=370.0).contains(&gap) {
        "yearly".to_string()
    } else if (28.0..=31.0).contains(&gap) {
        "monthly".into()
    } else if (0.5..=1.5).contains(&gap) {
        "daily".into()
    } else if gap > 0.0 {
        format!("every ~{} days", gap.round() as i64)
    } else {
        "several files share a date".into()
    };
    format!(
        "{n} rasters, {} to {}, {every}",
        dates::format_date(times[0], gran),
        dates::format_date(times[n - 1], gran)
    )
}

/// The version of the GDAL in use.
pub fn gdal_version() -> String {
    gdal::version::version_info("RELEASE_NAME")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shown quantity of an index given by its name (--expr VVdB) is its formula: in decibels of a power; a
    /// ratio's and a plain band's are not.
    #[test]
    fn power_in_decibels() {
        let dir = std::env::temp_dir().join(format!("janus_power_db_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // two dates of a file each, its bands VV and VH
        let inputs = ["s1_20200101.tif", "s1_20200113.tif"].map(|name| {
            use gdal::Metadata;
            let p = dir.join(name);
            let drv = gdal::DriverManager::get_driver_by_name("GTiff").unwrap();
            let d = drv.create_with_band_type::<f32, _>(&p, 4, 4, 2).unwrap();
            for (b, name) in ["VV", "VH"].iter().enumerate() {
                d.rasterband(b + 1).unwrap().set_description(name).unwrap();
            }
            p.to_string_lossy().into_owned()
        });
        let open = |expr: &str| {
            let sel = BandSelection {
                expr: if expr.is_empty() { calc::ExprId::NONE } else { calc::ExprId::intern(expr, expr) },
                ..Default::default()
            };
            open_cube(&inputs, &sel).unwrap()
        };
        for (expr, want) in
            [("VVdB", true), ("VHdB", true), ("VHVVdB", false), ("10 * log10(VH)", true), ("VV", false), ("", false)]
        {
            assert_eq!(open(expr).power_db(), want, "{expr}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn quality_rules() {
        // the default classes: cloud, shadow, cirrus and snow masked, water kept
        assert!(QaRule::Fmask.usable(1) && !QaRule::Fmask.usable(4) && !QaRule::Fmask.usable(3));
        // HLS: cirrus (bit 0), cloud (1), adjacent (2), shadow (3) and snow (4) masked; water (5) and aerosol (6, 7)
        // kept; 255 fill
        assert!(QaRule::HlsFmask.usable(0) && QaRule::HlsFmask.usable(32 | 64) && !QaRule::HlsFmask.usable(255));
        assert!(!QaRule::HlsFmask.usable(2) && !QaRule::HlsFmask.usable(16) && !QaRule::HlsFmask.usable(1));
        assert!(QaRule::HlsFmask.is_cloud(8) && !QaRule::HlsFmask.is_cloud(16) && !QaRule::HlsFmask.is_cloud(255));
        assert!(QaRule::HlsFmask.is_cloud(1), "cirrus counts as cloud for the distance");
        assert!(QaRule::Scl.is_cloud(9) && !QaRule::Scl.is_cloud(0) && QaRule::LandsatC2.is_cloud(1 << 3));
        assert!(!QaRule::LandsatC2.is_cloud(1 | 1 << 3), "a fill is no cloud");
        // Landsat C2: the clear bit (6) must be set; cloud, cirrus, shadow and snow masked, water kept
        assert!(!QaRule::LandsatC2.usable(1 << 3) && QaRule::LandsatC2.usable(1 << 6));
        assert!(!QaRule::LandsatC2.usable(1 << 6 | 1 << 2), "cirrus");
        assert!(!QaRule::LandsatC2.usable(1 << 6 | 1 << 5), "snow");
        assert!(QaRule::LandsatC2.usable(1 << 6 | 1 << 7), "water");
        assert!(QaRule::NonZero.usable(7) && !QaRule::NonZero.usable(0));
        // SCL: vegetation, soil, water and unclassified kept; shadow (3), clouds (8, 9), cirrus (10), snow (11) masked
        assert!([4, 5, 6, 7].iter().all(|&c| QaRule::Scl.usable(c)));
        assert!([0, 1, 2, 3, 8, 9, 10, 11, 12].iter().all(|&c| !QaRule::Scl.usable(c)));
        // the classes are the user's: water too, or none (only the fill)
        let water = QaMask::from_names(&["cloud", "shadow", "cirrus", "snow", "water"]).unwrap();
        assert!(
            !QaRule::Scl.usable_with(6, water) && QaRule::Scl.usable_with(11, QaMask::from_names(&["cloud"]).unwrap())
        );
        assert!(QaRule::Scl.usable_with(9, QaMask::NONE) && !QaRule::Scl.usable_with(0, QaMask::NONE));
    }

    #[test]
    fn qa_mask_text() {
        assert_eq!(QaMask::parse("default").unwrap(), QaMask::DEFAULT);
        assert_eq!(QaMask::parse("").unwrap(), QaMask::DEFAULT);
        assert_eq!(QaMask::parse("none").unwrap(), QaMask::NONE);
        assert_eq!(QaMask::parse("Cloud, shadow;snow").unwrap().names(), ["cloud", "shadow", "snow"]);
        assert!(QaMask::parse("clouds").unwrap_err().contains("unknown quality class"));
        assert!(QaMask::from_names::<&str>(&[]).unwrap() == QaMask::NONE);
        for m in [QaMask::DEFAULT, QaMask::NONE, QaMask(31), QaMask(5)] {
            assert_eq!(QaMask::parse(&m.to_text()).unwrap(), m);
        }
    }

    #[test]
    fn describe_names() {
        let names: Vec<String> = (1985..=2025).map(|y| format!("landsat_medoid_{y}.tif")).collect();
        assert_eq!(describe_series_files(&names), "41 rasters, 1985 to 2025, yearly");
        assert_eq!(
            describe_series_files(&["a.tif".into(), "b.tif".into()]),
            "2 rasters, no dates in the names (ordered by name)"
        );
    }
}
