//! A layer's properties, as `gdalinfo` and `ogrinfo` give them: Properties... in a layer's menu in the Layers panel
//! (a series, a map a run made, a vector layer) and Layer properties in the palette (the active layer). A window with
//! a Summary (the file, the grid, the CRS, the extent, the bands, the storage, the metadata; a vector layer's
//! fields) and the gdalinfo text. GDAL's own utilities read it (`GDALInfo`, `GDALVectorInfo`, no statistics) on a
//! thread, as a file on a network or on a slow disk may take a while; the window says "reading..." until it is there.
//! The text GDAL returns is copied and freed with GDAL's own `VSIFree` (the process allocator is not GDAL's).

use std::collections::BTreeSet;
use std::ffi::{CStr, CString, c_char};
use std::path::Path;
use std::sync::{Arc, Mutex};

use egui::{RichText, Ui};
use serde_json::Value;

use crate::app::State;

/// The most rows of the bands' table and of a metadata list drawn.
const MAX_ROWS: usize = 200;

/// A band as the Summary lists it.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct BandRow {
    pub n: i64,
    pub description: String,
    pub kind: String,
    pub nodata: String,
    pub color: String,
    /// only when not 1 and 0
    pub scale_offset: Option<(f64, f64)>,
    pub overviews: usize,
    pub block: Option<[i64; 2]>,
}

/// A vector layer's field.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct FieldRow {
    pub name: String,
    pub kind: String,
    pub width: i64,
}

/// What `gdalinfo -json` (or `ogrinfo -json -so`) says, as the Summary shows it.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Summary {
    pub driver: String,
    pub files: Vec<String>,
    /// columns, rows
    pub size: Option<[i64; 2]>,
    /// the pixel's width and height in the CRS's units
    pub pixel: Option<[f64; 2]>,
    /// degrees, when the grid is rotated
    pub rotation: Option<f64>,
    pub origin: Option<[f64; 2]>,
    pub crs_wkt: String,
    /// xmin, ymin, xmax, ymax in the CRS
    pub extent: Option<[f64; 4]>,
    /// west, south, east, north
    pub lonlat: Option<[f64; 4]>,
    pub bands: Vec<BandRow>,
    /// the IMAGE_STRUCTURE domain (compression, interleave, layout)
    pub structure: Vec<(String, String)>,
    pub metadata: Vec<(String, String)>,
    pub subdatasets: Vec<(String, String)>,
    /// a vector layer: its name, geometry type, features and fields
    pub layer: String,
    pub geometry: String,
    pub features: Option<i64>,
    pub fields: Vec<FieldRow>,
}

/// What PROJ knows of a CRS.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct CrsFacts {
    pub name: String,
    pub epsg: String,
    pub units: String,
    pub area: String,
}

/// A series' own facts, for its section.
#[derive(Clone, Debug, Default)]
pub(crate) struct SeriesFacts {
    pub dates: usize,
    pub first: String,
    pub last: String,
    pub folder: String,
    pub files: usize,
}

/// Where the properties come from.
#[derive(Clone)]
pub(crate) enum Source {
    /// a raster (a file, a `NETCDF:"f.nc":var`, a URL)
    Raster(String),
    Vector {
        path: String,
        layer: String,
    },
    /// nothing on disk: what the layer's own description says
    Memory(Box<Summary>),
}

/// What the thread is asked.
#[derive(Clone)]
pub(crate) struct Request {
    pub name: String,
    pub source: Source,
    pub series: Option<SeriesFacts>,
}

/// What the window shows once read.
#[derive(Clone, Debug, Default)]
pub(crate) struct Info {
    pub vector: bool,
    pub in_memory: bool,
    pub file: String,
    pub disk_size: Option<u64>,
    pub series: Option<SeriesFacts>,
    pub summary: Summary,
    pub crs: CrsFacts,
    /// gdalinfo's text
    pub text: String,
}

/// Where the thread leaves its answer.
type Slot = Arc<Mutex<Option<Result<Info, String>>>>;

/// The window's state.
#[derive(Default)]
pub struct PropsUi {
    pub show: bool,
    name: String,
    tab: usize,
    /// the thread's answer, when it is there
    slot: Option<Slot>,
    done: Option<Result<Info, String>>,
}

impl PropsUi {
    /// What was read (tests), if it is there and not an error.
    pub(crate) fn info(&self) -> Option<&Info> {
        self.done.as_ref().and_then(|r| r.as_ref().ok())
    }

    /// The error of the reading (tests).
    pub(crate) fn error(&self) -> Option<&str> {
        self.done.as_ref().and_then(|r| r.as_ref().err()).map(String::as_str)
    }

    /// Whether the reading is still under way.
    pub(crate) fn reading(&self) -> bool {
        self.slot.is_some()
    }
}

// ---- reading ------------------------------------------------------------------------------------------------

/// A JSON number, or GDAL's "NaN" / "Infinity" as text, as text.
fn number_text(v: &Value) -> String {
    match v {
        Value::Number(n) => match n.as_f64() {
            Some(f) => janus_cube::multidim::format_g(f, 10),
            None => n.to_string(),
        },
        Value::String(s) => s.clone(),
        _ => String::new(),
    }
}

fn text_of(v: &Value) -> String {
    v.as_str().map(str::to_string).unwrap_or_default()
}

/// The key = value pairs of a JSON object (a metadata domain), in the order GDAL gave them.
fn pairs(v: Option<&Value>) -> Vec<(String, String)> {
    v.and_then(Value::as_object)
        .map(|o| {
            o.iter()
                .map(|(k, v)| (k.clone(), if let Some(s) = v.as_str() { s.to_string() } else { v.to_string() }))
                .collect()
        })
        .unwrap_or_default()
}

/// The domain `name` of a metadata object (""): the default one is under "" and, in a flat object, the strings of
/// the object itself.
fn domain(meta: Option<&Value>, name: &str) -> Vec<(String, String)> {
    let Some(m) = meta.and_then(Value::as_object) else { return Vec::new() };
    if let Some(d) = m.get(name) {
        return pairs(Some(d));
    }
    if name.is_empty() {
        let flat: serde_json::Map<String, Value> =
            m.iter().filter(|(_, v)| v.is_string()).map(|(k, v)| (k.clone(), v.clone())).collect();
        return pairs(Some(&Value::Object(flat)));
    }
    Vec::new()
}

/// The pairs of a SUBDATASETS domain as (name, description): SUBDATASET_1_NAME with SUBDATASET_1_DESC.
fn subdatasets(meta: Option<&Value>) -> Vec<(String, String)> {
    let d = domain(meta, "SUBDATASETS");
    d.iter()
        .filter_map(|(k, v)| {
            let n = k.strip_prefix("SUBDATASET_")?.strip_suffix("_NAME")?;
            let desc = d.iter().find(|(k2, _)| *k2 == format!("SUBDATASET_{n}_DESC")).map(|(_, v)| v.clone());
            Some((v.clone(), desc.unwrap_or_default()))
        })
        .collect()
}

/// The box of a list of [x, y] points.
fn bounds(points: impl Iterator<Item = [f64; 2]>) -> Option<[f64; 4]> {
    let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    let mut n = 0;
    for p in points.filter(|p| p[0].is_finite() && p[1].is_finite()) {
        b = [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])];
        n += 1;
    }
    (n > 0).then_some(b)
}

fn point(v: &Value) -> Option<[f64; 2]> {
    let a = v.as_array()?;
    Some([a.first()?.as_f64()?, a.get(1)?.as_f64()?])
}

/// The Summary of `gdalinfo -json`'s output.
pub(crate) fn summary_from_info_json(j: &Value) -> Summary {
    let mut s = Summary {
        driver: text_of(&j["driverShortName"]),
        files: j["files"].as_array().map(|a| a.iter().map(text_of).collect()).unwrap_or_default(),
        crs_wkt: text_of(&j["coordinateSystem"]["wkt"]),
        ..Default::default()
    };
    if let Some(a) = j["size"].as_array()
        && let (Some(w), Some(h)) = (a.first().and_then(Value::as_i64), a.get(1).and_then(Value::as_i64))
    {
        s.size = Some([w, h]);
    }
    if let Some(g) =
        j["geoTransform"].as_array().map(|a| a.iter().map(|v| v.as_f64().unwrap_or(0.0)).collect::<Vec<_>>())
        && g.len() == 6
    {
        s.origin = Some([g[0], g[3]]);
        s.pixel = Some([g[1].hypot(g[4]), g[2].hypot(g[5])]);
        if g[2] != 0.0 || g[4] != 0.0 {
            s.rotation = Some(g[4].atan2(g[1]).to_degrees());
        }
    }
    let c = &j["cornerCoordinates"];
    s.extent = bounds(["upperLeft", "lowerLeft", "lowerRight", "upperRight"].iter().filter_map(|k| point(&c[*k])));
    if let Some(ring) = j["wgs84Extent"]["coordinates"].as_array().and_then(|a| a.first()).and_then(Value::as_array) {
        s.lonlat = bounds(ring.iter().filter_map(point));
    }
    let meta = j.get("metadata");
    s.metadata = domain(meta, "");
    s.structure = domain(meta, "IMAGE_STRUCTURE");
    s.subdatasets = subdatasets(meta);
    for b in j["bands"].as_array().map(Vec::as_slice).unwrap_or_default() {
        let (scale, offset) = (b["scale"].as_f64().unwrap_or(1.0), b["offset"].as_f64().unwrap_or(0.0));
        s.bands.push(BandRow {
            n: b["band"].as_i64().unwrap_or(s.bands.len() as i64 + 1),
            description: text_of(&b["description"]),
            kind: text_of(&b["type"]),
            nodata: number_text(&b["noDataValue"]),
            color: text_of(&b["colorInterpretation"]),
            scale_offset: (scale != 1.0 || offset != 0.0).then_some((scale, offset)),
            overviews: b["overviews"].as_array().map_or(0, Vec::len),
            block: point(&b["block"]).map(|p| [p[0] as i64, p[1] as i64]),
        });
    }
    s
}

/// The Summary of `ogrinfo -json -so -al`'s output for the layer `layer` (the first one when none has that name).
pub(crate) fn summary_from_ogr_json(j: &Value, layer: &str) -> Summary {
    let mut s = Summary { driver: text_of(&j["driverShortName"]), ..Default::default() };
    let layers = j["layers"].as_array().map(Vec::as_slice).unwrap_or_default();
    let Some(l) = layers.iter().find(|l| l["name"].as_str() == Some(layer)).or(layers.first()) else { return s };
    s.layer = text_of(&l["name"]);
    let g = l["geometryFields"].as_array().and_then(|a| a.first());
    s.geometry =
        g.map(|g| text_of(&g["type"])).filter(|t| !t.is_empty()).unwrap_or_else(|| text_of(&l["geometryType"]));
    s.features = l["featureCount"].as_i64();
    s.crs_wkt = g.map(|g| text_of(&g["coordinateSystem"]["wkt"])).unwrap_or_default();
    if let Some(e) = g.and_then(|g| g["extent"].as_array()).filter(|e| e.len() == 4) {
        let v: Vec<f64> = e.iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect();
        s.extent = Some([v[0], v[1], v[2], v[3]]).filter(|e| e.iter().all(|x| x.is_finite()));
    }
    s.metadata = domain(l.get("metadata"), "");
    for f in l["fields"].as_array().map(Vec::as_slice).unwrap_or_default() {
        s.fields.push(FieldRow {
            name: text_of(&f["name"]),
            kind: text_of(&f["type"]),
            width: f["width"].as_i64().unwrap_or(0),
        });
    }
    s
}

/// The name, EPSG code, units and area of use of a CRS (WKT); empty for none.
pub(crate) fn crs_facts(wkt: &str) -> CrsFacts {
    use gdal::spatial_ref::SpatialRef;
    let Ok(srs) = SpatialRef::from_wkt(wkt) else { return CrsFacts::default() };
    let epsg = match (srs.auth_name(), srs.auth_code()) {
        (Some(a), Ok(c)) if c > 0 => format!("{a}:{c}"),
        _ => String::new(),
    };
    let units =
        if srs.is_geographic() { srs.angular_units_name() } else { srs.linear_units_name() }.unwrap_or_default();
    let area = srs.area_of_use().map(|a| a.name).unwrap_or_default();
    CrsFacts { name: srs.name().unwrap_or_default(), epsg, units, area }
}

/// An extent in a CRS (WKT) as west, south, east, north: its edges and corners transformed to longitudes and
/// latitudes.
fn lonlat_of(wkt: &str, e: [f64; 4]) -> Option<[f64; 4]> {
    use gdal::spatial_ref::{AxisMappingStrategy, CoordTransform, SpatialRef};
    let mut src = SpatialRef::from_wkt(wkt).ok()?;
    let mut wgs = SpatialRef::from_epsg(4326).ok()?;
    src.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);
    wgs.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);
    let ct = CoordTransform::new(&src, &wgs).ok()?;
    let (xm, ym) = ((e[0] + e[2]) / 2.0, (e[1] + e[3]) / 2.0);
    let mut x = [e[0], xm, e[2], e[0], e[2], e[0], xm, e[2]];
    let mut y = [e[1], e[1], e[1], ym, ym, e[3], e[3], e[3]];
    let mut z = [0.0; 8];
    ct.transform_coords(&mut x, &mut y, &mut z).ok()?;
    bounds(x.iter().zip(&y).map(|(&a, &b)| [a, b]))
}

/// A string GDAL allocated, copied and freed with GDAL's own `VSIFree`.
///
/// # Safety
/// `p` is null or a NUL-terminated string from one of GDAL's utilities that the caller owns.
unsafe fn take_gdal_string(p: *mut c_char) -> Option<String> {
    if p.is_null() {
        return None;
    }
    // SAFETY: by the contract above; the copy is made before the free.
    let s = unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned();
    unsafe { gdal_sys::VSIFree(p.cast()) };
    Some(s)
}

/// The arguments of a GDAL utility (GDAL copies them in its options).
struct Args {
    _owned: Vec<CString>,
    p: Vec<*mut c_char>,
}

impl Args {
    fn new(a: &[&str]) -> Args {
        let owned: Vec<CString> = a.iter().map(|s| CString::new(*s).unwrap_or_default()).collect();
        let mut p: Vec<*mut c_char> = owned.iter().map(|c| c.as_ptr() as *mut c_char).collect();
        p.push(std::ptr::null_mut());
        Args { _owned: owned, p }
    }
}

fn last_error(what: &str) -> String {
    // SAFETY: GDAL's thread-local last error message.
    let m = unsafe { CStr::from_ptr(gdal_sys::CPLGetLastErrorMsg()) }.to_string_lossy().into_owned();
    if m.is_empty() { what.to_string() } else { format!("{what}: {m}") }
}

/// `gdalinfo` of a raster dataset: the JSON and the text (no statistics, no histogram).
pub(crate) fn gdalinfo(ds: &gdal::Dataset) -> Result<(Value, String), String> {
    let run = |args: &[&str]| -> Result<String, String> {
        let a = Args::new(args);
        // SAFETY: GDAL's utility on a live dataset; the options are freed after, the text by `take_gdal_string`.
        unsafe {
            gdal_sys::CPLErrorReset();
            let o = gdal_sys::GDALInfoOptionsNew(a.p.as_ptr() as *mut *mut c_char, std::ptr::null_mut());
            if o.is_null() {
                return Err(last_error("gdalinfo's options"));
            }
            let t = gdal_sys::GDALInfo(ds.c_dataset(), o);
            gdal_sys::GDALInfoOptionsFree(o);
            take_gdal_string(t).ok_or_else(|| last_error("gdalinfo gave nothing"))
        }
    };
    let json = run(&["-json"])?;
    let text = run(&[])?;
    let v = serde_json::from_str(&json).map_err(|e| format!("gdalinfo's JSON: {e}"))?;
    Ok((v, text))
}

/// `ogrinfo -so` of a vector dataset (a layer of it): the JSON and the text.
pub(crate) fn ogrinfo(ds: &gdal::Dataset) -> Result<(Value, String), String> {
    let run = |json: bool| -> Result<String, String> {
        // every layer: this GDAL does not take a layer name here, the summary picks the layer asked for
        let mut args = vec!["-so", "-al"];
        if json {
            args.push("-json");
        }
        let a = Args::new(&args);
        // SAFETY: as in `gdalinfo`.
        unsafe {
            gdal_sys::CPLErrorReset();
            let o = gdal_sys::GDALVectorInfoOptionsNew(a.p.as_ptr() as *mut *mut c_char, std::ptr::null_mut());
            if o.is_null() {
                return Err(last_error("ogrinfo's options"));
            }
            let t = gdal_sys::GDALVectorInfo(ds.c_dataset(), o);
            gdal_sys::GDALVectorInfoOptionsFree(o);
            take_gdal_string(t).ok_or_else(|| last_error("ogrinfo gave nothing"))
        }
    };
    let json = run(true)?;
    let text = run(false)?;
    let v = serde_json::from_str(&json).map_err(|e| format!("ogrinfo's JSON: {e}"))?;
    Ok((v, text))
}

/// The size of the file on disk (the file alone; a URL has none).
fn disk_size(path: &str) -> Option<u64> {
    std::fs::metadata(janus_cube::dataset_file(path)).ok().filter(|m| m.is_file()).map(|m| m.len())
}

/// Reads what the window shows (on the thread).
pub(crate) fn read_info(req: &Request) -> Result<Info, String> {
    let mut info = Info { series: req.series.clone(), ..Default::default() };
    match &req.source {
        Source::Raster(path) => {
            let ds = janus_cube::open_raster(path).map_err(|e| format!("{path}: {e}"))?;
            let (j, text) = gdalinfo(&ds)?;
            info.summary = summary_from_info_json(&j);
            if info.summary.driver.is_empty() {
                // (an EMIT spectrum is a dataset without a driver)
                info.summary.driver = if janus_cube::products::is_product(path) {
                    janus_cube::products::driver_name(path).to_string()
                } else {
                    ds.driver().short_name()
                };
            }
            info.text = text;
            info.file = janus_cube::dataset_file(path).to_string();
            info.disk_size = disk_size(path);
            if info.summary.lonlat.is_none()
                && let Some(e) = info.summary.extent
            {
                info.summary.lonlat = lonlat_of(&info.summary.crs_wkt, e);
            }
        }
        Source::Vector { path, layer } => {
            use gdal::{DatasetOptions, GdalOpenFlags};
            let opts = DatasetOptions {
                open_flags: GdalOpenFlags::GDAL_OF_VECTOR | GdalOpenFlags::GDAL_OF_READONLY,
                ..Default::default()
            };
            let ds = gdal::Dataset::open_ex(path, opts).map_err(|e| format!("{path}: {e}"))?;
            let (j, text) = ogrinfo(&ds)?;
            info.vector = true;
            info.summary = summary_from_ogr_json(&j, layer);
            if info.summary.driver.is_empty() {
                info.summary.driver = ds.driver().short_name();
            }
            info.text = format!("Driver: {}\nFile: {path}\n{text}", info.summary.driver);
            info.file = path.clone();
            info.disk_size = disk_size(path);
            if let Some(e) = info.summary.extent {
                info.summary.lonlat = lonlat_of(&info.summary.crs_wkt, e);
            }
        }
        Source::Memory(s) => {
            let s = s.as_ref();
            info.in_memory = true;
            info.summary = s.clone();
            if let Some(e) = s.extent {
                info.summary.lonlat = lonlat_of(&s.crs_wkt, e);
            }
            info.text = "In memory (not saved): there is no file to read with gdalinfo.\n".to_string();
        }
    }
    if !info.summary.crs_wkt.is_empty() {
        info.crs = crs_facts(&info.summary.crs_wkt);
    }
    Ok(info)
}

/// What a layer with no file says of itself (a map a run made and not saved, a calculator's): its grid.
pub(crate) fn summary_from_cube(info: &janus_cube::CubeInfo, size: [usize; 2], offset: [usize; 2]) -> Summary {
    let mut s = Summary {
        size: Some([size[0] as i64, size[1] as i64]),
        crs_wkt: info.crs_wkt.clone(),
        bands: vec![BandRow { n: 1, kind: info.data_type.clone(), ..Default::default() }],
        ..Default::default()
    };
    if let Some(g) = info.geo_transform {
        let (x, y) = (offset[0] as f64, offset[1] as f64);
        let o = [g[0] + x * g[1] + y * g[2], g[3] + x * g[4] + y * g[5]];
        let (w, h) = (size[0] as f64, size[1] as f64);
        s.origin = Some(o);
        s.pixel = Some([g[1].hypot(g[4]), g[2].hypot(g[5])]);
        if g[2] != 0.0 || g[4] != 0.0 {
            s.rotation = Some(g[4].atan2(g[1]).to_degrees());
        }
        let at = |c: f64, r: f64| [o[0] + c * g[1] + r * g[2], o[1] + c * g[4] + r * g[5]];
        s.extent = bounds([at(0.0, 0.0), at(w, 0.0), at(0.0, h), at(w, h)].into_iter());
    }
    s
}

// ---- opening ------------------------------------------------------------------------------------------------

impl State {
    /// Starts the reading of `req` (what an earlier one still reading gives is dropped) and shows the window.
    fn open_properties(&mut self, req: Request, ctx: &egui::Context) {
        let slot: Slot = Arc::new(Mutex::new(None));
        let (out, ctx2, name) = (slot.clone(), ctx.clone(), req.name.clone());
        let spawned = janus_gdal::thread::Builder::new().name("properties".into()).spawn(move || {
            let r = read_info(&req);
            *out.lock().unwrap() = Some(r);
            ctx2.request_repaint();
        });
        let p = &mut self.props;
        p.name = name;
        p.show = true;
        p.done = None;
        match spawned {
            Ok(_) => p.slot = Some(slot),
            Err(e) => {
                p.slot = None;
                p.done = Some(Err(format!("the reading could not start: {e}")));
            }
        }
    }

    /// The Properties of the series at `layers[i]`.
    pub(crate) fn open_properties_series(&mut self, i: usize, ctx: &egui::Context) {
        let Some(s) = self.layer_session(i) else { return };
        let info = s.info.clone();
        let name = self.layers[i].name.clone();
        let first = info.layers.first().map_or_else(|| info.first_path.clone(), |l| l.path.clone());
        let files: BTreeSet<&str> = info.layers.iter().map(|l| l.path.as_str()).collect();
        let series = (info.t() > 1 || files.len() > 1).then(|| SeriesFacts {
            dates: info.t(),
            first: info.layers.first().map(|l| l.label.clone()).unwrap_or_default(),
            last: info.layers.last().map(|l| l.label.clone()).unwrap_or_default(),
            folder: Path::new(janus_cube::dataset_file(&first))
                .parent()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default(),
            files: files.len(),
        });
        let on_disk = janus_cube::is_remote_path(&first) || Path::new(janus_cube::dataset_file(&first)).exists();
        let source = if on_disk {
            Source::Raster(first)
        } else {
            Source::Memory(Box::new(summary_from_cube(&info, [info.width, info.height], [0, 0])))
        };
        self.open_properties(Request { name, source, series }, ctx);
    }

    /// The Properties of the map of a run (`zeit.results[k]`): its file when it was saved, else its grid.
    pub(crate) fn open_properties_result(&mut self, k: usize, ctx: &egui::Context) {
        let Some(r) = self.zeit.results.get(k) else { return };
        let source = if Path::new(&r.path).is_file() {
            Source::Raster(r.path.clone())
        } else {
            match &r.grid {
                Some(g) => Source::Memory(Box::new(summary_from_cube(g, [r.w, r.h], [r.x0, r.y0]))),
                None => Source::Memory(Box::default()),
            }
        };
        let req = Request { name: r.name.clone(), source, series: None };
        self.open_properties(req, ctx);
    }

    /// The Properties of the vector layer `vectors[li]`.
    pub(crate) fn open_properties_vector(&mut self, li: usize, ctx: &egui::Context) {
        let Some(v) = self.vectors.get(li) else { return };
        let source = Source::Vector { path: v.data.path.clone(), layer: v.data.layer.clone() };
        self.open_properties(Request { name: v.name.clone(), source, series: None }, ctx);
    }

    /// The Properties of the active layer (the palette).
    pub(crate) fn open_properties_active(&mut self, ctx: &egui::Context) {
        if self.session.is_some() && !self.layers.get(self.active).is_some_and(|l| l.canvas) {
            self.open_properties_series(self.active, ctx);
        }
    }

    /// Whether the palette's Layer properties can run, and why not.
    pub(crate) fn properties_blocked(&self) -> Option<String> {
        (self.session.is_none() || self.layers.get(self.active).is_none_or(|l| l.canvas))
            .then(|| "open a series first".to_string())
    }
}

// ---- the window ---------------------------------------------------------------------------------------------

/// "1.5 MB" for a size in bytes.
fn human_size(b: u64) -> String {
    const U: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let (mut v, mut u) = (b as f64, 0);
    while v >= 1024.0 && u < U.len() - 1 {
        v /= 1024.0;
        u += 1;
    }
    if u == 0 { format!("{b} B") } else { format!("{v:.1} {} ({b} bytes)", U[u]) }
}

fn g(v: f64) -> String {
    janus_cube::multidim::format_g(v, 10)
}

/// A selectable value.
fn value(ui: &mut Ui, text: impl Into<String>) {
    ui.add(egui::Label::new(text.into()).selectable(true).wrap());
}

/// A row of a two-column grid: a weak name, a value.
fn kv(ui: &mut Ui, k: &str, v: impl Into<String>) {
    ui.weak(k);
    value(ui, v);
    ui.end_row();
}

fn grid(ui: &mut Ui, id: &str, add: impl FnOnce(&mut Ui)) {
    egui::Grid::new(("properties", id)).num_columns(2).spacing([12.0, 3.0]).striped(true).show(ui, add);
}

fn section(ui: &mut Ui, title: &str) {
    ui.add_space(6.0);
    ui.label(RichText::new(title).weak().strong());
}

impl State {
    /// The window of the layer's properties.
    pub(crate) fn properties_window(&mut self, ctx: &egui::Context) {
        let ready = self.props.slot.as_ref().and_then(|s| s.lock().unwrap().take());
        if let Some(r) = ready {
            self.props.done = Some(r);
            self.props.slot = None;
        }
        if !self.props.show {
            return;
        }
        let mut open = true;
        let title = format!("Properties: {}", self.props.name);
        crate::panels::fitted_window(title, ctx, 520.0)
            .id(egui::Id::new("layer properties window"))
            .shrinkable()
            // the gdalinfo tab has long lines
            .max_width(1040.0)
            .open(&mut open)
            .show(ctx, |ui| crate::panels::fitted_body(ui, |ui| self.properties_ui(ui)));
        self.props.show = open;
        if !open {
            self.props.done = None;
            self.props.slot = None;
        }
    }

    fn properties_ui(&mut self, ui: &mut Ui) {
        let p = &mut self.props;
        if p.slot.is_some() {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("reading...");
            });
            return;
        }
        let info = match &p.done {
            Some(Ok(i)) => i,
            Some(Err(e)) => {
                ui.colored_label(crate::theme::warning(), e);
                return;
            }
            None => return,
        };
        ui.horizontal(|ui| {
            ui.selectable_value(&mut p.tab, 0, "Summary");
            ui.selectable_value(&mut p.tab, 1, "gdalinfo");
        });
        ui.separator();
        if p.tab == 0 {
            summary_ui(ui, info);
        } else {
            ui.horizontal(|ui| {
                if ui.button("Copy all").clicked() {
                    ui.ctx().copy_text(info.text.clone());
                }
            });
            let mut text = info.text.as_str();
            egui::ScrollArea::horizontal().auto_shrink([false, true]).show(ui, |ui| {
                ui.add(
                    egui::TextEdit::multiline(&mut text).font(egui::TextStyle::Monospace).desired_width(f32::INFINITY),
                );
            });
        }
    }
}

fn extent_text(e: [f64; 4]) -> String {
    format!("{} {} {} {}", g(e[0]), g(e[1]), g(e[2]), g(e[3]))
}

fn summary_ui(ui: &mut Ui, info: &Info) {
    let s = &info.summary;
    if let Some(sr) = &info.series {
        section(ui, "Series");
        grid(ui, "series", |ui| {
            kv(ui, "Dates", sr.dates.to_string());
            kv(ui, "First", sr.first.clone());
            kv(ui, "Last", sr.last.clone());
            if !sr.folder.is_empty() {
                kv(ui, "Folder", sr.folder.clone());
            }
            kv(ui, "Files", sr.files.to_string());
        });
    }
    let first_of = info.series.as_ref().filter(|s| s.files > 1).map(|s| format!(" (first of {} files)", s.files));
    section(ui, &format!("File{}", first_of.unwrap_or_default()));
    if info.in_memory {
        ui.label("in memory (not saved)");
    } else {
        grid(ui, "file", |ui| {
            kv(ui, "Path", info.file.clone());
            if !s.driver.is_empty() {
                kv(ui, "Driver", s.driver.clone());
            }
            if let Some(b) = info.disk_size {
                kv(ui, "Size on disk", human_size(b));
            }
        });
        ui.horizontal(|ui| {
            if ui.button("Copy path").clicked() {
                ui.ctx().copy_text(info.file.clone());
            }
            let local = Path::new(&info.file).exists();
            if ui.add_enabled(local, egui::Button::new("Show in folder")).clicked() {
                let dir = Path::new(&info.file).parent().map(|p| p.to_string_lossy().into_owned());
                crate::platform::open_in_explorer(&dir.unwrap_or_else(|| info.file.clone()));
            }
        });
    }
    if info.vector {
        section(ui, "Layer");
        grid(ui, "layer", |ui| {
            kv(ui, "Name", s.layer.clone());
            kv(ui, "Geometry", s.geometry.clone());
            if let Some(n) = s.features {
                kv(ui, "Features", n.to_string());
            }
        });
    } else if s.size.is_some() {
        section(ui, "Grid");
        let units = if info.crs.units.is_empty() { String::new() } else { format!(" {}", info.crs.units) };
        grid(ui, "grid", |ui| {
            if let Some([w, h]) = s.size {
                kv(ui, "Size", format!("{w} columns x {h} rows"));
            }
            kv(ui, "Bands", s.bands.len().to_string());
            if let Some(p) = s.pixel {
                kv(ui, "Pixel size", format!("{} x {}{units}", g(p[0]), g(p[1])));
            }
            if let Some(r) = s.rotation {
                kv(ui, "Rotation", format!("{} degrees", g(r)));
            }
            if let Some(o) = s.origin {
                kv(ui, "Origin", format!("{} {}", g(o[0]), g(o[1])));
            }
        });
    }
    section(ui, "CRS");
    if s.crs_wkt.is_empty() {
        ui.label("none");
    } else {
        grid(ui, "crs", |ui| {
            kv(ui, "Name", info.crs.name.clone());
            if !info.crs.epsg.is_empty() {
                kv(ui, "Code", info.crs.epsg.clone());
            }
            if !info.crs.units.is_empty() {
                kv(ui, "Units", info.crs.units.clone());
            }
            if !info.crs.area.is_empty() {
                kv(ui, "Area of use", info.crs.area.clone());
            }
        });
        egui::CollapsingHeader::new("WKT").id_salt("properties wkt").show(ui, |ui| {
            if ui.button("Copy").clicked() {
                ui.ctx().copy_text(s.crs_wkt.clone());
            }
            value(ui, s.crs_wkt.clone());
        });
    }
    if s.extent.is_some() || s.lonlat.is_some() {
        section(ui, "Extent");
        grid(ui, "extent", |ui| {
            if let Some(e) = s.extent {
                kv(ui, "In the CRS (xmin ymin xmax ymax)", extent_text(e));
            }
            if let Some(e) = s.lonlat {
                kv(ui, "Lon/lat (west south east north)", extent_text(e));
            }
        });
    }
    if info.vector {
        section(ui, &format!("Fields ({})", s.fields.len()));
        if s.fields.is_empty() {
            ui.label("none");
        } else {
            egui::Grid::new(("properties", "fields")).striped(true).spacing([12.0, 3.0]).show(ui, |ui| {
                for h in ["Name", "Type", "Width"] {
                    ui.weak(h);
                }
                ui.end_row();
                for f in s.fields.iter().take(MAX_ROWS) {
                    value(ui, f.name.clone());
                    value(ui, f.kind.clone());
                    value(ui, if f.width > 0 { f.width.to_string() } else { String::new() });
                    ui.end_row();
                }
            });
        }
    } else {
        bands_ui(ui, info);
        storage_ui(ui, info);
    }
    metadata_ui(ui, "Metadata", "metadata", &s.metadata);
    if !s.subdatasets.is_empty() {
        section(ui, &format!("Subdatasets ({})", s.subdatasets.len()));
        grid(ui, "subdatasets", |ui| {
            for (n, d) in s.subdatasets.iter().take(MAX_ROWS) {
                kv(ui, d, n.clone());
            }
        });
    }
}

fn bands_ui(ui: &mut Ui, info: &Info) {
    let s = &info.summary;
    if s.bands.is_empty() {
        return;
    }
    section(ui, &format!("Bands ({})", s.bands.len()));
    egui::Grid::new(("properties", "bands")).striped(true).spacing([12.0, 3.0]).show(ui, |ui| {
        for h in ["#", "Description", "Type", "NoData", "Color", "Scale / offset", "Overviews", "Block"] {
            ui.weak(h);
        }
        ui.end_row();
        for b in s.bands.iter().take(MAX_ROWS) {
            value(ui, b.n.to_string());
            value(ui, b.description.clone());
            value(ui, b.kind.clone());
            value(ui, b.nodata.clone());
            value(ui, b.color.clone());
            value(ui, b.scale_offset.map(|(a, o)| format!("{} / {}", g(a), g(o))).unwrap_or_default());
            value(ui, b.overviews.to_string());
            value(ui, b.block.map(|b| format!("{} x {}", b[0], b[1])).unwrap_or_default());
            ui.end_row();
        }
    });
    if s.bands.len() > MAX_ROWS {
        ui.weak(format!("... and {} more", s.bands.len() - MAX_ROWS));
    }
}

fn storage_ui(ui: &mut Ui, info: &Info) {
    let s = &info.summary;
    let block = s.bands.first().and_then(|b| b.block);
    if s.structure.is_empty() && block.is_none() {
        return;
    }
    section(ui, "Storage");
    grid(ui, "storage", |ui| {
        for (k, v) in &s.structure {
            let name = match k.as_str() {
                "COMPRESSION" => "Compression",
                "INTERLEAVE" => "Interleave",
                "LAYOUT" => "Layout",
                other => other,
            };
            kv(ui, name, v.clone());
        }
        if let (Some(b), Some([w, _])) = (block, s.size) {
            kv(
                ui,
                "Blocks",
                if b[0] < w { format!("tiled, {} x {}", b[0], b[1]) } else { format!("strips of {} rows", b[1]) },
            );
        }
    });
}

fn metadata_ui(ui: &mut Ui, title: &str, id: &str, items: &[(String, String)]) {
    if items.is_empty() {
        return;
    }
    ui.add_space(6.0);
    egui::CollapsingHeader::new(RichText::new(format!("{title} ({})", items.len())).weak().strong())
        .id_salt(("properties", id))
        .default_open(false)
        .show(ui, |ui| {
            grid(ui, id, |ui| {
                for (k, v) in items.iter().take(MAX_ROWS) {
                    kv(ui, k, v.clone());
                }
            });
            if items.len() > MAX_ROWS {
                ui.weak(format!("... and {} more", items.len() - MAX_ROWS));
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_raster() -> Value {
        json!({
            "description": "scene.tif",
            "driverShortName": "GTiff",
            "driverLongName": "GeoTIFF",
            "files": ["scene.tif"],
            "size": [100, 50],
            "coordinateSystem": {"wkt": "PROJCRS[\"WGS 84 / UTM zone 22S\"]", "dataAxisToSRSAxisMapping": [1, 2]},
            "geoTransform": [500000.0, 30.0, 0.0, 7000000.0, 0.0, -30.0],
            "metadata": {"": {"AREA_OR_POINT": "Area"}, "IMAGE_STRUCTURE": {"COMPRESSION": "DEFLATE", "INTERLEAVE": "BAND"}},
            "cornerCoordinates": {
                "upperLeft": [500000.0, 7000000.0], "lowerLeft": [500000.0, 6998500.0],
                "lowerRight": [503000.0, 6998500.0], "upperRight": [503000.0, 7000000.0], "center": [501500.0, 6999250.0]
            },
            "wgs84Extent": {"type": "Polygon", "coordinates": [[[-50.0, -20.0], [-50.0, -20.1], [-49.9, -20.1], [-49.9, -20.0], [-50.0, -20.0]]]},
            "bands": [
                {"band": 1, "block": [100, 1], "type": "Int16", "description": "red", "colorInterpretation": "Gray",
                 "noDataValue": -9999, "overviews": [{"size": [50, 25]}], "metadata": {}},
                {"band": 2, "block": [100, 1], "type": "Int16", "colorInterpretation": "Undefined",
                 "noDataValue": "NaN", "scale": 0.0001, "offset": 0.5, "metadata": {}}
            ]
        })
    }

    #[test]
    fn a_gdalinfo_json_gives_the_summary() {
        let s = summary_from_info_json(&sample_raster());
        assert_eq!(s.driver, "GTiff");
        assert_eq!(s.size, Some([100, 50]));
        assert_eq!(s.pixel, Some([30.0, 30.0]));
        assert_eq!(s.rotation, None);
        assert_eq!(s.origin, Some([500000.0, 7000000.0]));
        assert_eq!(s.extent, Some([500000.0, 6998500.0, 503000.0, 7000000.0]));
        assert_eq!(s.lonlat, Some([-50.0, -20.1, -49.9, -20.0]));
        assert!(s.crs_wkt.starts_with("PROJCRS"));
        assert_eq!(s.bands.len(), 2);
        let (a, b) = (&s.bands[0], &s.bands[1]);
        assert_eq!((a.n, a.kind.as_str(), a.nodata.as_str(), a.color.as_str()), (1, "Int16", "-9999", "Gray"));
        assert_eq!((a.description.as_str(), a.overviews, a.block, a.scale_offset), ("red", 1, Some([100, 1]), None));
        assert_eq!((b.nodata.as_str(), b.overviews, b.scale_offset), ("NaN", 0, Some((0.0001, 0.5))));
        assert!(s.structure.contains(&("COMPRESSION".to_string(), "DEFLATE".to_string())));
        assert_eq!(s.metadata, vec![("AREA_OR_POINT".to_string(), "Area".to_string())]);
        assert!(s.subdatasets.is_empty());
    }

    #[test]
    fn a_rotated_grid_and_subdatasets_are_read() {
        let j = json!({
            "size": [10, 10],
            "geoTransform": [0.0, 1.0, 1.0, 0.0, 1.0, -1.0],
            "metadata": {"SUBDATASETS": {
                "SUBDATASET_1_NAME": "NETCDF:\"f.nc\":a", "SUBDATASET_1_DESC": "[1x2] a",
                "SUBDATASET_2_NAME": "NETCDF:\"f.nc\":b", "SUBDATASET_2_DESC": "[1x2] b"}}
        });
        let s = summary_from_info_json(&j);
        assert!(s.rotation.is_some_and(|r| (r - 45.0).abs() < 1e-9), "{:?}", s.rotation);
        assert_eq!(s.subdatasets.len(), 2);
        assert_eq!(s.subdatasets[1], ("NETCDF:\"f.nc\":b".to_string(), "[1x2] b".to_string()));
        assert!(s.metadata.is_empty());
    }

    #[test]
    fn an_ogrinfo_json_gives_the_layer_and_its_fields() {
        let j = json!({
            "description": "areas.gpkg", "driverShortName": "GPKG",
            "layers": [{
                "name": "areas", "metadata": {},
                "geometryFields": [{
                    "name": "geom", "type": "Polygon", "nullable": true, "extent": [-50.0, -20.1, -49.9, -20.0],
                    "coordinateSystem": {"wkt": "GEOGCRS[\"WGS 84\"]"}
                }],
                "featureCount": 3,
                "fields": [
                    {"name": "id", "type": "Integer", "width": 0, "precision": 0},
                    {"name": "name", "type": "String", "width": 40, "precision": 0}
                ]
            }]
        });
        let s = summary_from_ogr_json(&j, "areas");
        assert_eq!((s.driver.as_str(), s.layer.as_str(), s.geometry.as_str()), ("GPKG", "areas", "Polygon"));
        assert_eq!(s.features, Some(3));
        assert_eq!(s.extent, Some([-50.0, -20.1, -49.9, -20.0]));
        assert!(s.crs_wkt.starts_with("GEOGCRS"));
        assert_eq!(
            s.fields,
            vec![
                FieldRow { name: "id".into(), kind: "Integer".into(), width: 0 },
                FieldRow { name: "name".into(), kind: "String".into(), width: 40 },
            ]
        );
    }

    #[test]
    fn a_grid_with_no_file_says_its_size_and_extent() {
        let info = janus_cube::CubeInfo {
            data_type: "Float32".into(),
            geo_transform: Some([100.0, 10.0, 0.0, 200.0, 0.0, -10.0]),
            ..Default::default()
        };
        let s = summary_from_cube(&info, [4, 3], [2, 1]);
        assert_eq!(s.size, Some([4, 3]));
        assert_eq!(s.origin, Some([120.0, 190.0]));
        assert_eq!(s.extent, Some([120.0, 160.0, 160.0, 190.0]));
        assert_eq!(s.bands[0].kind, "Float32");
    }

    #[test]
    fn gdal_reads_a_tiff_and_a_geopackage() {
        use gdal::Metadata;
        use gdal::raster::RasterCreationOptions;
        use gdal::vector::{FieldDefn, Geometry, LayerAccess, LayerOptions, OGRFieldType, OGRwkbGeometryType};
        let dir = std::env::temp_dir().join(format!("janus-properties-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let srs = gdal::spatial_ref::SpatialRef::from_epsg(32722).unwrap();
        // the raster: 2 bands of Int16 with a nodata, EPSG:32722, DEFLATE
        let tif = dir.join("scene.tif");
        {
            let drv = gdal::DriverManager::get_driver_by_name("GTiff").unwrap();
            let opts = RasterCreationOptions::from_iter(["COMPRESS=DEFLATE"]);
            let mut ds = drv.create_with_band_type_with_options::<i16, _>(&tif, 40, 30, 2, &opts).unwrap();
            ds.set_geo_transform(&[500000.0, 30.0, 0.0, 7000000.0, 0.0, -30.0]).unwrap();
            ds.set_spatial_ref(&srs).unwrap();
            ds.rasterband(1).unwrap().set_no_data_value(Some(-9999.0)).unwrap();
            ds.rasterband(2).unwrap().set_description("second").unwrap();
        }
        let req =
            Request { name: "scene".into(), source: Source::Raster(tif.to_string_lossy().into_owned()), series: None };
        let i = read_info(&req).unwrap();
        assert!(i.text.contains("Driver: GTiff"), "{}", i.text);
        assert_eq!(i.summary.driver, "GTiff");
        assert_eq!(i.summary.size, Some([40, 30]));
        assert_eq!(i.summary.bands.len(), 2);
        assert_eq!(i.summary.bands[0].kind, "Int16");
        assert_eq!(i.summary.bands[0].nodata, "-9999");
        assert_eq!(i.summary.bands[1].description, "second");
        assert!(
            i.summary.structure.contains(&("COMPRESSION".to_string(), "DEFLATE".to_string())),
            "{:?}",
            i.summary.structure
        );
        assert_eq!(i.crs.epsg, "EPSG:32722");
        assert!(i.crs.name.contains("UTM zone 22S"), "{}", i.crs.name);
        assert_eq!(i.crs.units, "metre");
        assert!(i.disk_size.is_some_and(|b| b > 0));
        let ll = i.summary.lonlat.expect("lon/lat extent");
        assert!(ll[0] < ll[2] && ll[1] < ll[3] && ll[0] > -60.0 && ll[2] < -40.0, "{ll:?}");
        // the vector: 2 fields, 2 points
        let gpkg = dir.join("points.gpkg");
        {
            let drv = gdal::DriverManager::get_driver_by_name("GPKG").unwrap();
            let mut ds = drv.create_vector_only(&gpkg).unwrap();
            let l = ds
                .create_layer(LayerOptions {
                    name: "pts",
                    srs: Some(&srs),
                    ty: OGRwkbGeometryType::wkbPoint,
                    options: None,
                })
                .unwrap();
            FieldDefn::new("id", OGRFieldType::OFTInteger).and_then(|d| d.add_to_layer(&l)).unwrap();
            FieldDefn::new("name", OGRFieldType::OFTString).and_then(|d| d.add_to_layer(&l)).unwrap();
            for k in 0..2 {
                let mut f = gdal::vector::Feature::new(l.defn()).unwrap();
                f.set_geometry(Geometry::from_wkt(&format!("POINT ({} 7000000)", 500000 + k * 100)).unwrap()).unwrap();
                f.set_field_integer(0, k).unwrap();
                f.set_field_string(1, "x").unwrap();
                f.create(&l).unwrap();
            }
        }
        let req = Request {
            name: "points".into(),
            source: Source::Vector { path: gpkg.to_string_lossy().into_owned(), layer: "pts".into() },
            series: None,
        };
        let v = read_info(&req).unwrap();
        assert!(v.vector);
        assert_eq!(v.summary.layer, "pts");
        assert_eq!(v.summary.features, Some(2));
        assert_eq!(v.summary.fields.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(), ["id", "name"]);
        assert!(v.summary.geometry.contains("Point"), "{}", v.summary.geometry);
        assert_eq!(v.crs.epsg, "EPSG:32722");
        assert!(v.summary.extent.is_some() && v.summary.lonlat.is_some());
        assert!(v.text.contains("Driver: GPKG") && v.text.contains("Feature Count"), "{}", v.text);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_file_that_is_not_there_is_an_error() {
        let req = Request { name: "x".into(), source: Source::Raster("C:/no/such/file.tif".into()), series: None };
        assert!(read_info(&req).is_err());
    }
}
