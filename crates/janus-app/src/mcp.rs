//! `janus mcp`: Janus as a server of the Model Context Protocol (MCP), on the standard input and output. An
//! assistant (Claude Desktop, Claude Code, any client of MCP) opens series, reads their values at points and over
//! areas, writes and runs the raster calculator's expressions, runs Zeit's tools (on a series or on maps) and the
//! series' and maps' tools (regularize, speckle, sensor harmonization, reproject, zonal statistics, areas, polygonize, rasterize), trains
//! a Random Forest, TempCNN or L-TAE on samples and classifies a series: the engines the interface runs, without
//! it. Results are files (GeoTIFFs, VRTs, GeoPackages, CSVs, models), in the folder the call names or under Janus's
//! results folder (`mcp/`), shown to the user in the window already open (inbox.rs) or a new one. A long call
//! tells the client how it goes (progress notifications, when it gave a token) and stops when the client cancels
//! it.

use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use gdal::spatial_ref::{AxisMappingStrategy, CoordTransform, SpatialRef};
use janus_cube::calc::plan::{self, CalcLayer, DateMatch, Options};
use janus_cube::{BandSelection, CubeInfo};
use janus_ml::forest::ForestHyper;
use janus_ml::{Calendar, InputBand, TrainConfig};
use janus_zeit::manifest;
use serde_json::{Value, json};

use crate::ml::Site;

#[path = "mcp_more.rs"]
mod more;
#[path = "operations.rs"]
pub(crate) mod operations;
#[path = "mcp_tune.rs"]
mod tune;

/// The versions of the protocol spoken (the newest first): the client's, when it is one of them.
const VERSIONS: [&str; 4] = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];

const INSTRUCTIONS: &str = "Janus explores and analyses raster time series (a folder of GeoTIFFs, one per date, or \
a multiband file; NetCDF, Zarr, STAC VRTs). A series is given as a path (a folder, a file, a wildcard pattern) or \
as {\"paths\": [...], \"band\": N, \"expression\": \"NDVI\" or a formula over the bands, \"qa_band\": N}. Start with \
describe_series. Places are {\"col\", \"row\"} (pixels of the series), {\"x\", \"y\"} (its CRS) or {\"lon\", \"lat\"}; \
areas a \"window\" [col0, row0, col1, row1] or a \"bbox\" [xmin, ymin, xmax, ymax] in the CRS, or \"bbox_lonlat\". \
The raster calculator (check_expression, then calculate) takes Janus's language over layers named by alias: \
the alias alone is the quantity the layer shows (its expression), `s2.nir` a band by name or role; lines such as \
`ndvi = (s2.nir - s2.red) / (s2.nir + s2.red)`, then `ndvi - mean(ndvi)`, `at(ndvi, 2020)`, rules \
`ndvi < 0.2 = 0`, `max(ndvi) by year`. list_indices gives the spectral indices' formulas. Zeit's tools \
(list_tools, describe_tool, run_tool) write maps of change, trends, phenology, classes. A series from a STAC catalog \
(stac_catalogs, stac_search, stac_series: Sentinel-2, Landsat, HLS, Sentinel-1 over an area and dates, read in \
place, downloaded or composited) is a folder like any other. climate_data downloads CHIRPS rainfall for a box as a series of GeoTIFFs. describe_vector and vector_series read vector files. \
Every result is files on disk, their paths in the answer; open_in_janus shows them to the user in Janus.";

/// The server's output, shared by the calls that answer from their threads: a message per line.
type Out = Arc<Mutex<std::io::Stdout>>;

fn send(out: &Out, v: &Value) {
    let mut o = out.lock().unwrap_or_else(|e| e.into_inner());
    let _ = writeln!(o, "{v}");
    let _ = o.flush();
}

/// What a tool's call fails with: the client sees it as the tool's error (isError), not the protocol's.
type R<T> = Result<T, String>;

/// The series opened, by their description (opening a folder of hundreds of files takes a moment).
#[derive(Default)]
pub(crate) struct Server {
    series: Mutex<HashMap<String, Arc<CubeInfo>>>,
    threads: usize,
    /// `janus run`: a series may be one image (`one_date`)
    command_line: bool,
}

/// Serves until the input ends; the exit code.
pub fn serve(threads: usize) -> i32 {
    let threads = threads.max(1);
    let _ = janus_gdal::thread::pool().num_threads(threads).build_global();
    janus_cube::calc::eval::set_threads(threads.min(8));
    let server = Arc::new(Server { threads, ..Default::default() });
    let out: Out = Arc::new(Mutex::new(std::io::stdout()));
    let calls: Arc<Mutex<HashMap<String, Arc<AtomicBool>>>> = Arc::default();
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let m: Value = match serde_json::from_str(&line) {
            Ok(m) => m,
            Err(e) => {
                send(&out, &failure(Value::Null, -32700, &format!("not JSON: {e}")));
                continue;
            }
        };
        let all = match m {
            Value::Array(a) => a,
            m => vec![m],
        };
        for m in all {
            if m["method"] == "notifications/cancelled" {
                if let Some(stop) = calls.lock().unwrap().get(&m["params"]["requestId"].to_string()) {
                    stop.store(true, Ordering::Relaxed);
                }
                continue;
            }
            if m["method"] == "tools/call" && !m["id"].is_null() {
                // each call on a thread of its own: the others answered meanwhile, this one cancelled
                let (server, out, calls) = (server.clone(), out.clone(), calls.clone());
                let key = m["id"].to_string();
                let stop = Arc::new(AtomicBool::new(false));
                calls.lock().unwrap().insert(key.clone(), stop.clone());
                janus_gdal::thread::spawn(move || {
                    let token = m["params"]["_meta"]["progressToken"].clone();
                    let ctx = Call::new(Told::Client { out: out.clone(), token }, stop);
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| server.call(&m["params"], &ctx)))
                        .unwrap_or_else(|_| Err("the tool failed (a panic): please report it".into()));
                    calls.lock().unwrap().remove(&key);
                    send(&out, &json!({ "jsonrpc": "2.0", "id": m["id"], "result": tool_result(r) }));
                });
                continue;
            }
            if let Some(r) = server.answer(&m) {
                send(&out, &r);
            }
        }
    }
    0
}

/// A progress told as a share of 0 to 1 and a text.
type Progress = Box<dyn Fn(f64, &str) + Send + Sync>;

/// Who hears how a call goes: nobody, the MCP client (which gave a progress token) or the lines of `janus run`
/// (cli.rs).
enum Told {
    Nobody,
    Client { out: Out, token: Value },
    Events(Progress),
}

/// A call under way: its progress told (at most every 0.25 s), its stop.
pub(crate) struct Call {
    to: Told,
    sent: Mutex<(u64, Instant)>,
    stop: Arc<AtomicBool>,
}

impl Call {
    fn new(to: Told, stop: Arc<AtomicBool>) -> Call {
        let to = match to {
            Told::Client { token: Value::Null, .. } => Told::Nobody,
            to => to,
        };
        Call { to, sent: Mutex::new((0, Instant::now())), stop }
    }

    /// A call whose progress goes to `told`, as a share of 0 to 1 and a text.
    pub(crate) fn events(told: impl Fn(f64, &str) + Send + Sync + 'static) -> Call {
        Call::new(Told::Events(Box::new(told)), Arc::default())
    }

    fn progress(&self, fraction: f64, message: &str) {
        if matches!(self.to, Told::Nobody) {
            return;
        }
        let mut s = self.sent.lock().unwrap();
        if s.0 > 0 && s.1.elapsed().as_secs_f64() < 0.25 && fraction < 1.0 {
            return;
        }
        *s = (s.0 + 1, Instant::now());
        match &self.to {
            Told::Nobody => {}
            Told::Client { out, token } => send(
                out,
                &json!({
                    "jsonrpc": "2.0",
                    "method": "notifications/progress",
                    "params": { "progressToken": token, "progress": (fraction.clamp(0.0, 1.0) * 1000.0).round(), "total": 1000, "message": message },
                }),
            ),
            Told::Events(told) => told(fraction.clamp(0.0, 1.0), message),
        }
    }
}

fn failure(id: Value, code: i64, message: &str) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } })
}

/// A tool's answer: its JSON as text (and as structured content), or its error.
fn tool_result(r: R<Value>) -> Value {
    match r {
        Ok(v) => json!({
            "content": [{ "type": "text", "text": serde_json::to_string_pretty(&v).unwrap_or_default() }],
            "structuredContent": v,
        }),
        Err(e) => json!({ "content": [{ "type": "text", "text": e }], "isError": true }),
    }
}

impl Server {
    /// The answer to a request other than a tool's call; none to a notification.
    fn answer(&self, m: &Value) -> Option<Value> {
        let id = m.get("id").cloned()?;
        let method = m.get("method").and_then(Value::as_str)?;
        let params = m.get("params").cloned().unwrap_or_else(|| json!({}));
        let result = match method {
            "initialize" => {
                let asked = params["protocolVersion"].as_str().unwrap_or("");
                let version = VERSIONS.iter().find(|v| **v == asked).copied().unwrap_or(VERSIONS[0]);
                Ok(json!({
                    "protocolVersion": version,
                    "capabilities": { "tools": { "listChanged": false } },
                    "serverInfo": { "name": "janus", "title": "Janus", "version": env!("CARGO_PKG_VERSION") },
                    "instructions": INSTRUCTIONS,
                }))
            }
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({ "tools": catalogue() })),
            "resources/list" => Ok(json!({ "resources": [] })),
            "prompts/list" => Ok(json!({ "prompts": [] })),
            _ => Err((-32601, format!("no method {method:?}"))),
        };
        Some(match result {
            Ok(r) => json!({ "jsonrpc": "2.0", "id": id, "result": r }),
            Err((code, message)) => failure(id, code, &message),
        })
    }

    fn call(&self, params: &Value, c: &Call) -> R<Value> {
        let name = params["name"].as_str().unwrap_or_default();
        let a = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
        match name {
            "describe_series" => self.describe_series(&a),
            "list_indices" => Ok(list_indices(&a)),
            "pixel_series" => self.pixel_series(&a),
            "region_series" => self.region_series(&a),
            "check_expression" => self.check_expression(&a),
            "calculate" => self.calculate(&a, c),
            "list_tools" => Ok(list_tools()),
            "describe_tool" => describe_tool(&a),
            "run_tool" => self.run_tool(&a, c),
            "tune_tool" => self.tune_tool(&a, c),
            "regularize" => self.regularize(&a, c),
            "warp" => self.warp(&a, c),
            "zonal" => self.zonal(&a, c),
            "train_classifier" => self.train_classifier(&a, c),
            "classify" => self.classify(&a, c),
            "open_in_janus" => open_in_janus(&a),
            "polygonize" => self.polygonize(&a, c),
            "rasterize" => self.rasterize(&a, c),
            "speckle" => self.speckle(&a, c),
            "harmonize" => self.harmonize(&a, c),
            "areas" => self.areas(&a, c),
            "stac_catalogs" => self.stac_catalogs(&a),
            "stac_search" => self.stac_search(&a, c),
            "stac_series" => self.stac_series(&a, c),
            "climate_data" => self.climate_data(&a, c),
            "describe_vector" => self.describe_vector(&a),
            "vector_series" => self.vector_series(&a, c),
            _ => Err(format!("no tool {name:?}")),
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The catalogue
// ---------------------------------------------------------------------------------------------------------------

fn series_schema() -> Value {
    json!({
        "description": "A series: a path (folder, file, wildcard) or {paths, band, expression, nd_band, qa_band, qa_rule, qa_mask}",
        "anyOf": [
            { "type": "string" },
            { "type": "object", "properties": {
                "paths": { "type": "array", "items": { "type": "string" } },
                "path": { "type": "string" },
                "band": { "type": "integer", "description": "the band shown, of each date's file (1-based)" },
                "expression": { "type": "string", "description": "an index of the library by name (NDVI, EVI, NBR...) or a formula over the bands (b4, nir...)" },
                "nd_band": { "type": "integer", "description": "the normalized difference (band - nd_band) / (band + nd_band)" },
                "qa_band": { "type": "integer", "description": "a quality band (Fmask, QA_PIXEL, SCL, HLS Fmask codes): by default it masks clouds, shadows, cirrus and snow (not water)" },
                "qa_rule": { "type": "string", "enum": ["fmask", "landsat_c2", "scl", "hls_fmask", "nonzero"], "description": "how qa_band's codes are read; omitted: from the band's name (QA_PIXEL, SCL, Fmask), else an error" },
                "qa_mask": { "description": "the classes of qa_band that mask: an array of cloud, shadow, cirrus, snow, water, or \"none\" (only the fill/no data); default [cloud, shadow, cirrus, snow]", "anyOf": [ { "type": "string" }, { "type": "array", "items": { "type": "string" } } ] }
            } }
        ]
    })
}

fn place_schema() -> Value {
    json!({
        "type": "object",
        "description": "{col, row} (pixels), {x, y} (the series' CRS) or {lon, lat}",
        "properties": {
            "col": { "type": "number" }, "row": { "type": "number" },
            "x": { "type": "number" }, "y": { "type": "number" },
            "lon": { "type": "number" }, "lat": { "type": "number" },
            "class": { "type": "string" }
        }
    })
}

fn area_props() -> Value {
    json!({
        "window": { "type": "array", "items": { "type": "integer" }, "description": "[col0, row0, col1, row1] in the series' pixels (col1, row1 excluded)" },
        "bbox": { "type": "array", "items": { "type": "number" }, "description": "[xmin, ymin, xmax, ymax] in the series' CRS" },
        "bbox_lonlat": { "type": "array", "items": { "type": "number" }, "description": "[lon_min, lat_min, lon_max, lat_max]" }
    })
}

fn with(mut base: Value, extra: Value) -> Value {
    if let (Some(b), Some(e)) = (base.as_object_mut(), extra.as_object()) {
        for (k, v) in e {
            b.insert(k.clone(), v.clone());
        }
    }
    base
}

fn tool(name: &str, title: &str, description: &str, props: Value, required: &[&str], read_only: bool) -> Value {
    json!({
        "name": name,
        "title": title,
        "description": description,
        "inputSchema": { "type": "object", "properties": props, "required": required },
        "annotations": { "readOnlyHint": read_only, "openWorldHint": false },
    })
}

/// A STAC search's arguments, with others.
fn stac_props(extra: Value) -> Value {
    with(
        json!({
            "catalog": { "type": "string", "description": "earth-search (default), planetary-computer, bdc, cdse or a STAC API's URL" },
            "collection": { "type": "string", "description": "e.g. sentinel-2-c1-l2a, sentinel-2-l2a, landsat-c2-l2, hls2-s30, sentinel-1-rtc (stac_catalogs)" },
            "bbox_lonlat": { "type": "array", "items": { "type": "number" }, "description": "[lon_min, lat_min, lon_max, lat_max]" },
            "start": { "type": "string", "description": "YYYY-MM-DD" },
            "end": { "type": "string", "description": "YYYY-MM-DD (included)" },
            "max_cloud": { "type": "number", "description": "at most this % of clouds per scene" },
            "max_items": { "type": "integer", "description": "items at most (default and limit 2000)" }
        }),
        extra,
    )
}

fn catalogue() -> Vec<Value> {
    let out_dir = json!({ "type": "string", "description": "the folder of the results (default: Janus's results folder, mcp/<tool>_<time>)" });
    vec![
        tool(
            "describe_series",
            "Describe a series",
            "Opens a series and tells its size, CRS, pixel size, extent (also in longitude and latitude), bands, dates and what is shown (band, index, quality mask).",
            json!({ "series": series_schema() }),
            &["series"],
            true,
        ),
        tool(
            "list_indices",
            "List spectral indices",
            "The spectral indices Janus knows by name (Awesome Spectral Indices and radar ones): name, long name, formula, bands it needs. Filter by a text or a domain (vegetation, water, burn, soil, urban, snow, radar).",
            json!({ "filter": { "type": "string" }, "domain": { "type": "string" } }),
            &[],
            true,
        ),
        tool(
            "pixel_series",
            "Values of places through time",
            "The series' values at places (pixels, coordinates or longitude and latitude): one value a date each, with the dates.",
            json!({ "series": series_schema(), "places": { "type": "array", "items": place_schema() }, "bands": { "type": "array", "items": { "type": "integer" }, "description": "also these bands of each date (raw)" }, "window": { "type": "integer", "enum": [1, 3, 5, 7], "description": "each value the mean of the window x window pixels around the place (default 1: the pixel alone), clipped at the image's edges, pixels without a value left out; decibels of a power are averaged as linear power. Radar speckle falls with it; detail smaller than the window is lost." } }),
            &["series", "places"],
            true,
        ),
        tool(
            "region_series",
            "Statistics of an area through time",
            "Each date's statistics of an area of the series (valid pixels, mean, std, min, p10, median, p90, max); a large area is sampled on a regular grid.",
            with(
                json!({ "series": series_schema(), "max_pixels": { "type": "integer", "description": "pixels read at most (default 200000)" } }),
                area_props(),
            ),
            &["series"],
            true,
        ),
        tool(
            "check_expression",
            "Check a calculator expression",
            "Plans a raster calculator text over named layers without computing it: the result's dates (or an image), grid and size, the layers and bands it reads; or the error with its line and column. Use before calculate.",
            json!({
                "text": { "type": "string", "description": "the calculator's text: lines `name = expression`, rules `condition = value`, layers by alias (`s2.nir`, `ndvi`)" },
                "layers": { "type": "object", "additionalProperties": series_schema(), "description": "the layers by alias, e.g. {\"s2\": \"D:/s2\", \"dem\": \"D:/dem.tif\"}" },
                "options": { "type": "object", "description": "dates_from, grid_from (aliases), matching (\"same\", \"nearest:8\", \"month\", \"year\"), resampling, apply_qa" }
            }),
            &["text", "layers"],
            true,
        ),
        tool(
            "calculate",
            "Run a calculator expression",
            "Computes a raster calculator text over named layers: a GeoTIFF per date of the result (cloud-optimized), or VRTs computed when read (format \"vrt\").",
            json!({
                "text": { "type": "string" },
                "layers": { "type": "object", "additionalProperties": series_schema() },
                "options": { "type": "object" },
                "format": { "type": "string", "enum": ["cog", "vrt"] },
                "output_dir": out_dir
            }),
            &["text", "layers"],
            false,
        ),
        tool(
            "list_tools",
            "List Zeit's tools",
            "Zeit's tools Janus runs on a series (change detection: BFAST, CCDC, LandTrendr, EWMACD, CODED...; trends, phenology, TWDTW classification, SOM and k-means clustering, segmentation...): id, name, category, what it needs.",
            json!({}),
            &[],
            true,
        ),
        tool(
            "describe_tool",
            "Describe a Zeit tool",
            "A tool's description, parameters (type, default, range, options, help), outputs and needs.",
            json!({ "tool": { "type": "string" } }),
            &["tool"],
            true,
        ),
        tool(
            "run_tool",
            "Run a Zeit tool on a series",
            "Runs one of Zeit's tools on the series (or an area of it): its maps as GeoTIFFs. Level 1C to surface reflectance (`level2`, FORCE's force-l2ps) takes no series: `params.input` is a Sentinel-2 .SAFE folder (or a folder of them, run one at a time; a scene needs 13-18 GiB of memory) and `params.dem` the elevation raster; it writes boa.tif, qai.tif and the other products under `output_dir/<product>/`. ImproPhe takes the series to sharpen as `coarse` (another series in the same CRS; `series` is the fine one, every band of each date). The lagged correlation takes its driver as `coarse` (another series on any grid and in any CRS, e.g. the `series` of climate_data), unless `params.y_mode` is 'file' (a CSV of dates and values in `params.y_file`; its column is `params.y_column`: a header name or a number counted after the date column, empty for the first one that is not named year or filled, so the EOF tool's pcs.csv gives pc1) or 'window_mean'. The tools of two dates take them in `params`, as decimal years (the nearest date of the series; 0: the default): CVA and iMAD `before` (the first date) and `after` (the last), the radiometric normalization `reference` (the first date; the others are normalized to it) and `target` (only that date); MNF takes `date` (0: the job's `date`, else the last) or `scope` 'all_dates'; on a spectrum (a hyperspectral scene, one band a wavelength: EnMAP, EMIT, Tanager, DESIS...) it takes neither, transforms the wavelengths together, writes 20 components unless `params.n_components` says otherwise (0: all), and its denoised bands are one GeoTIFF with their wavelengths, a spectrum again. They read every band of each date (`params.bands`: names or numbers separated by commas, to choose), and CVA's sign sectors the roles red, nir and swir1 (`roles`). TWDTW takes `samples` (places with a class) or a `vector` and its class `field` instead of `params.patterns`: each class's mean series becomes its pattern. `unmix` and `unmix_spectrum` take the same instead of `params.endmembers`, one endmember a class: `unmix` the bands of each date (with `date`, the mean of the class's pixels at it, else their median over the pixels and all the dates, clouds masked), `unmix_spectrum` the mean spectrum of its pixels. `date` is also the map's date (MNF's and the CCDC synthetic image's default). SOM and k-means (clusters without samples) name each cluster by the class of most of the `samples` (or a vector's) in it, when given. The omnibus change test of Sentinel-1 (`omnibus`) takes the bands `vv` (and `vh`) in `roles`, `enl`, `alpha`, `approximation`, `scale` ('auto' converts dB by 10^(x/10) when the median is negative) and `per_date`; it writes the dates of the first, last and strongest change as decimal years. The topographic correction (`topocorr`) reads every band of each date (`params.bands` to choose) and writes the corrected series (a file a date in `series/`, the quality band kept last) with topo_c.csv and validation.csv: the elevation model is `params.dem_source` 'file' with the raster in `params.dem`, or the Copernicus DEM GLO-30 or GLO-90 downloaded for the series' extent (it needs the network); `params.sun` 'auto' finds each date's sun from its angle bands (`roles` sza, saa), Sentinel-2 granule metadata, STAC item, Landsat MTL or acquisition time, and a date without one stops the run unless `params.missing_sun` is 'fixed' (then `params.sun_zenith` and `params.sun_azimuth`). The co-registration of dates (`coregister`) moves every date to a reference: `params.mode` 'global' (one shift a date) or 'local' (a grid of tie points), `params.reference` 'date' (`params.ref_date`: its number, 0 the date with the most clear pixels), 'composite' (the median of the dates of one sensor, or `params.ref_dates` 'all') or 'layer' (another series as `coarse`, put on this one's grid); it matches `params.band` (automatic: the NIR, else the red, else the first band; the roles must be mapped), leaves the quality band's refusals and a margin (`params.mask_buffer`) out of the windows, and writes the series with each date moved (warped VRTs in `series/`, COGs above 4000 x 4000 pixels or with `params.format` 'cog', the quality band kept last) with shifts.csv, tie_points.csv (local), shifts.gpkg (arrows) and report.txt.",
            with(
                json!({
                    "tool": { "type": "string" },
                    "series": series_schema(),
                    "params": { "type": "object", "description": "the tool's parameters by id (describe_tool); the rest at their defaults" },
                    "roles": { "type": "object", "description": "multiband tools: the band of each role, e.g. {\"red\": 3, \"nir\": 4}" },
                    "samples": { "type": "array", "items": place_schema(), "description": "TWDTW, unmixing: places with a class (its patterns, its endmembers); SOM, k-means: places with a class naming the clusters" },
                    "vector": { "type": "string", "description": "instead of samples: a vector file of samples (points or polygons)" },
                    "field": { "type": "string", "description": "its class field" },
                    "date": { "type": "string", "description": "the map's date, \"YYYY-MM-DD\" or a year: the series' nearest (the last by default)" },
                    "maps": { "type": "array", "items": { "type": "string" }, "description": "tools on maps (agreement...): two or more rasters, the first's grid" },
                    "coarse": series_schema(),
                    "input": { "type": "string", "description": "tools on a folder (level2): the Level 1C .SAFE folder, or a folder of them (same as params.input)" },
                    "output_dir": out_dir
                }),
                area_props(),
            ),
            &["tool"],
            false,
        ),
        tool(
            "tune_tool",
            "Tune a change tool's parameters on reference points",
            "Searches a change tool's parameters (LandTrendr, CCDC, S-CCD, BFAST, BFAST Lite, BFAST Monitor, CODED, EWMACD, BEAST: list_tools) on reference points that have the date of the change (or none): Latin hypercube sets (200 by default, besides the tool's defaults and `params`) each run on every point's series, scored by omission, commission, F1, F1 with the date (the table's order), the share of dates within `tolerance` years and the mean date error. The reference is `reference`: a validation project (.gpkg: only its calibration split, which the project must have, so the accuracy points do not calibrate; a project without one is refused) or a vector file of points with a date field (`field`; a year or a date, empty = no change). Answers the sets sorted (parameters and scores), the Pareto front of omission x commission, the partial rank correlation of each parameter with the dated F1 (which ones matter), the k-fold optimism of the best set (chosen on k-1 folds, scored on the rest) and a warning with few changes (under 30). Writes tune.json and tune.py (the same search in Python with zeit-cdts) in the folder.",
            with(
                json!({
                    "tool": { "type": "string", "description": "the tool to tune (describe_tool); not every tool has a change date" },
                    "series": series_schema(),
                    "reference": { "type": "string", "description": "a validation project (.gpkg) or a vector file of points" },
                    "field": { "type": "string", "description": "a vector file's date field (a year, a date or a decimal year; empty = no change)" },
                    "layer": { "type": "string", "description": "the vector file's layer (the first by default)" },
                    "labels": { "type": "object", "description": "a project's labels as \"change\", \"no change\" or \"\" (left out); by default read from the names of its labels" },
                    "use_accuracy": { "type": "boolean", "description": "true asks for the project's accuracy points as the reference: refused, they estimate the accuracy" },
                    "years": { "type": "array", "items": { "type": "integer" }, "description": "[first, last] year a change counts in, in the reference and in the map (default: the series' years)" },
                    "tolerance": { "type": "integer", "description": "years within which a found change's date agrees (default 1)" },
                    "k": { "type": "integer", "description": "folds of the optimism check (default 5)" },
                    "n_sets": { "type": "integer", "description": "sets of the Latin hypercube (default 200, at most 5000)" },
                    "vary": { "type": "array", "items": { "type": "string" }, "description": "the parameters that vary (default: the tool's three or four most influential; describe_tool for their ids)" },
                    "ranges": { "type": "object", "description": "{param: {min, max}} or {param: {choices: [...]}} to search other ranges than the default" },
                    "params": { "type": "object", "description": "the tool's parameters held at these values (the rest at their defaults); the `current` set" },
                    "roles": { "type": "object", "description": "multiband tools: the band of each role" },
                    "weighted": { "type": "boolean", "description": "a project: each point counts its stratum's area over the points drawn in it" },
                    "seed": { "type": "integer", "description": "the search's seed (default 1): the same seed gives the same sets" },
                    "threads": { "type": "integer", "description": "threads of the search, at most the server's" },
                    "output_dir": out_dir
                }),
                json!({}),
            ),
            &["tool", "series", "reference"],
            false,
        ),
        tool(
            "regularize",
            "Regularize a series",
            "The series at a fixed step: each period's median, medoid or clearest date, empty periods filled (linearly or by a Whittaker curve); a COG per regular date.",
            with(
                json!({
                    "series": series_schema(),
                    "step": { "type": "string", "description": "\"16d\", \"8d\", \"month\", \"year\" or a number of days" },
                    "composite": { "type": "string", "enum": ["median", "medoid", "clearest"] },
                    "fill": { "type": "string", "description": "\"none\", \"linear\" or \"whittaker:LAMBDA\"" },
                    "max_gap_days": { "type": "number" },
                    "all_bands": { "type": "boolean" },
                    "output_dir": out_dir
                }),
                area_props(),
            ),
            &["series", "step"],
            false,
        ),
        tool(
            "warp",
            "Reproject, resample, clip a raster",
            "A raster (a map, a date) through gdalwarp: another CRS, pixel size, extent, a vector's polygons as cutline; a COG.",
            json!({
                "src": { "type": "string" },
                "dst": { "type": "string" },
                "t_srs": { "type": "string", "description": "EPSG:4326, a WKT, a PROJ string" },
                "pixel": { "type": "number" },
                "extent": { "type": "array", "items": { "type": "number" }, "description": "[xmin, ymin, xmax, ymax] in t_srs (or extent_srs)" },
                "extent_srs": { "type": "string" },
                "cutline": { "type": "string", "description": "a vector file whose polygons cut the result" },
                "resampling": { "type": "string", "enum": ["near", "bilinear", "cubic", "average", "mode", "max", "min", "med"] },
                "format": { "type": "string", "enum": ["cog", "gtiff", "vrt"] }
            }),
            &["src"],
            false,
        ),
        tool(
            "zonal",
            "Zonal statistics",
            "Each polygon's statistics (n, mean, std, min, percentiles, max) of every map given, or its area of each class (kind \"classes\") or of each change year (kind \"years\"); a CSV beside the answer.",
            json!({
                "vector": { "type": "string" },
                "layer": { "type": "string" },
                "id_field": { "type": "string" },
                "maps": { "type": "array", "items": { "type": "string" }, "description": "rasters on one grid (band 1 of each, or every band of one file: a band per date)" },
                "kind": { "type": "string", "enum": ["continuous", "classes", "years"] },
                "all_touched": { "type": "boolean" },
                "output_dir": out_dir
            }),
            &["vector", "maps"],
            false,
        ),
        tool(
            "train_classifier",
            "Train a classifier",
            "Trains a Random Forest (Breiman 2001), TempCNN, L-TAE, Presto or U-TAE on samples of the series: places with a class, or a vector file's points or polygons and its class field. Validated on whole places held out, out of bag too; a .janusmodel file for classify (and the interface).",
            json!({
                "series": series_schema(),
                "samples": { "type": "array", "items": place_schema(), "description": "places with a \"class\"" },
                "vector": { "type": "string", "description": "a vector file of samples (points, or polygons: their pixels up to max_pixels)" },
                "field": { "type": "string", "description": "its class field" },
                "max_pixels": { "type": "integer" },
                "bands": { "type": "array", "items": { "type": "integer" }, "description": "also these bands of each date (besides the series shown)" },
                "method": { "type": "string", "enum": ["random_forest", "tempcnn", "ltae", "presto", "utae"], "description": "the Random Forest (default: quick, on the CPU), a network as the authors built it (TempCNN, Pelletier et al. 2019; L-TAE, Garnot & Landrieu 2020; on the GPU when there is one), Presto (Tseng et al. 2023: pretrained on Sentinel-1 and -2 worldwide, fine-tuned on the samples; its weights downloaded once) or U-TAE (Garnot & Landrieu 2021: patches segmented, a pixel's class from its neighbourhood too)" },
                "presto_year": { "description": "Presto: the year of its monthly composites (default the series' last), or \"dates\" for the series' own dates", "anyOf": [{ "type": "integer" }, { "type": "string" }] },
                "patch": { "type": "integer", "description": "U-TAE: the patches' side in pixels (default 64)" },
                "pastis": { "type": "boolean", "description": "U-TAE: start from the weights trained on PASTIS (Sentinel-2's ten bands needed)" },
                "window": { "type": "array", "items": { "type": "integer" }, "description": "U-TAE: the area its patches are cut from (default around the samples)" },
                "trees": { "type": "integer" },
                "permutation_importance": { "type": "boolean", "description": "the forest: each value's importance by permutation too (the out-of-bag accuracy lost when shuffled; slower)" },
                "epochs": { "type": "integer", "description": "a network's epochs at most (the default of the network otherwise)" },
                "gpu": { "type": "boolean" },
                "validation_share": { "type": "number" },
                "min_valid": { "type": "number", "description": "% of the dates a sample needs a value on (default 50)" },
                "seed": { "type": "integer" },
                "output": { "type": "string", "description": "the model's file (.janusmodel)" }
            }),
            &["series"],
            false,
        ),
        tool(
            "classify",
            "Classify a series with a model",
            "Applies a .janusmodel (a Random Forest or a network trained in Janus) to the series or an area: the class map, its probability and, when the model kept its samples, the area of applicability.",
            with(
                json!({
                    "model": { "type": "string" },
                    "series": series_schema(),
                    "aoa": { "type": "boolean" },
                    "output_dir": out_dir
                }),
                area_props(),
            ),
            &["model", "series"],
            false,
        ),
        tool(
            "polygonize",
            "Polygonize a map",
            "A map of classes or dates into polygons (a GeoPackage): each patch of one value a polygon with its area; small patches merged into a neighbour, the polygons simplified.",
            json!({
                "src": { "type": "string" },
                "band": { "type": "integer" },
                "eight": { "type": "boolean", "description": "patches joined by their corners too" },
                "min_area_ha": { "type": "number" },
                "simplify_m": { "type": "number" },
                "years": { "type": "boolean", "description": "the values are decimal years (a date column)" },
                "dst": { "type": "string", "description": "the GeoPackage (default: in the results folder)" }
            }),
            &["src"],
            false,
        ),
        tool(
            "rasterize",
            "Rasterize a vector layer",
            "A vector layer burned on a raster's grid (a series', a map's): 1 inside, each feature's number, or an attribute (a number as it is, a text as classes); a GeoTIFF.",
            json!({
                "vector": { "type": "string" },
                "layer": { "type": "string" },
                "like": { "description": "a raster or a series whose grid it takes", "anyOf": [{ "type": "string" }, { "type": "object" }] },
                "burn": { "type": "string", "description": "one (default), index or an attribute's name" },
                "all_touched": { "type": "boolean" },
                "dst": { "type": "string" }
            }),
            &["vector", "like"],
            false,
        ),
        tool(
            "speckle",
            "Filter a radar series' speckle",
            "A radar series (Sentinel-1 VV, VH) through Quegan's multitemporal filter or Lee's: less speckle, a COG a date with every band.",
            with(
                json!({
                    "series": series_schema(),
                    "filter": { "type": "string", "description": "quegan (default), lee or lee:LOOKS" },
                    "size": { "type": "integer", "description": "the window's side in pixels (odd, default 7)" },
                    "output_dir": out_dir
                }),
                area_props(),
            ),
            &["series"],
            false,
        ),
        tool(
            "harmonize",
            "Harmonize Landsat and Sentinel-2",
            "Sentinel-2 dates taken to Landsat 8's OLI by HLS's bandpass adjustment (Claverie et al. 2018), Landsat 7 and 4-5 by Roy et al. 2016's lines if asked: no step where the sensor changes. With join, a second series on the same grid adjusted and joined in time, the bands they share named by role. Each date's sensor from its STAC item or file name, or given. A COG a date.",
            with(
                json!({
                    "series": series_schema(),
                    "join": { "description": "another series on the same grid, joined in time", "anyOf": [{ "type": "string" }, { "type": "object" }] },
                    "sensor": { "type": "string", "description": "every date's sensor of series when the scenes do not say it: sentinel-2a, sentinel-2b, sentinel-2c, sentinel-2, landsat-8, landsat-7, landsat-5" },
                    "join_sensor": { "type": "string", "description": "the same for join" },
                    "etm": { "type": "string", "description": "Landsat 7 and 4-5: none (default, as they are), rma or ols (Roy et al. 2016)" },
                    "output_dir": out_dir
                }),
                area_props(),
            ),
            &["series"],
            false,
        ),
        tool(
            "areas",
            "Areas of each value",
            "The area of each class (or each change year, with floor) of maps on one grid, each pixel's own area (geodesic): pixels, hectares, share; a CSV.",
            json!({
                "maps": { "type": "array", "items": { "type": "string" }, "description": "rasters on one grid (band 1 each, or every band of one file)" },
                "window": { "type": "array", "items": { "type": "integer" } },
                "floor": { "type": "boolean", "description": "the values' whole part (decimal years by year), else rounded" },
                "output_dir": out_dir
            }),
            &["maps"],
            false,
        ),
        tool(
            "stac_catalogs",
            "STAC catalogs and collections",
            "The STAC catalogs Janus knows (Earth Search, Planetary Computer, Brazil Data Cube) with their collections and the bands each starts with; with catalog (an id or any STAC API's URL), all its collections.",
            json!({
                "catalog": { "type": "string", "description": "earth-search, planetary-computer, bdc or a STAC API's URL" },
                "filter": { "type": "string", "description": "only the collections whose id or title has this text" }
            }),
            &[],
            true,
        ),
        tool(
            "stac_search",
            "Search a STAC catalog",
            "The items of a collection over an area and dates: how many, by date (with their clouds), the bands they have (those a series starts with marked), the platforms and the radar passes. Nothing is downloaded.",
            stac_props(
                json!({ "footprints": { "type": "boolean", "description": "also write the items' footprints as a GeoJSON" }, "output_dir": out_dir.clone() }),
            ),
            &["collection", "bbox_lonlat", "start", "end"],
            true,
        ),
        tool(
            "climate_data",
            "Download rainfall (CHIRPS v3) for an area",
            "CHIRPS v3 rainfall (Climate Hazards Center, 0.05 degrees, 60S-60N, from 1981; public domain, cite Funk et al., Scientific Data, doi:10.1038/s41597-026-07096-4, data doi:10.15780/G2JQ0P): only the box is read from each remote file, one GeoTIFF a date (mm per month, pentad or day) with the date in its name. The folder is a series for the other tools (pixel_series, calculate: its coarse grid is matched to another series by date). A file already there is kept, so calling again retries the dates that failed.",
            json!({
                "source": { "type": "string", "enum": ["monthly", "pentad", "daily"], "description": "default monthly (pentad: six a month; daily: the pentads spread by ERA5)" },
                "bbox_lonlat": { "type": "array", "items": { "type": "number" }, "description": "[lon_min, lat_min, lon_max, lat_max]" },
                "start": { "type": "string", "description": "YYYY-MM (from 1981-01)" },
                "end": { "type": "string", "description": "YYYY-MM (included; up to the month before today's)" },
                "output_dir": out_dir.clone()
            }),
            &["bbox_lonlat", "start", "end"],
            false,
        ),
        tool(
            "stac_series",
            "Build a series from a STAC catalog",
            "A series of a search's items on one grid over the area (the items of a day mosaicked into a date; Sentinel-1: one pass): VRTs reading the catalog in place (mode open), downloaded as cloud-optimized GeoTIFFs (download), or composited (composite: the best available pixel after Griffiths et al. 2013 and White et al. 2014, the greenest, the medoid or the median; of all the dates or one a year). Its folder is a series for the other tools.",
            stac_props(json!({
                "bands": { "type": "array", "items": { "type": "string" }, "description": "asset keys or labels in order (stac_search); default the collection's, its quality band last" },
                "orbit": { "type": "string", "description": "Sentinel-1: the pass kept (\"descending 83\"); default the one with the most scenes" },
                "resolution": { "type": "number", "description": "the pixel size in metres (default the finest of the bands)" },
                "mode": { "type": "string", "enum": ["open", "download", "composite"] },
                "composite": { "type": "object", "description": "mode composite: {method: bap|greenest|medoid|median, yearly: bool, target: \"MM-DD\" (bap's day; default the middle of the dates), doy_sigma: days, info: bool, mask: classes of the quality band that mask: an array of cloud, shadow, cirrus, snow, water, or \"none\"; default [cloud, shadow, cirrus, snow]}" },
                "output_dir": out_dir.clone()
            })),
            &["collection", "bbox_lonlat", "start", "end"],
            false,
        ),
        tool(
            "describe_vector",
            "Describe a vector file",
            "A vector file's layers: geometry, number of features, CRS, extent (also in longitude and latitude), fields and their types, the first features' attributes.",
            json!({
                "path": { "type": "string" },
                "features": { "type": "integer", "description": "how many features' attributes to show (default 3)" }
            }),
            &["path"],
            true,
        ),
        tool(
            "vector_series",
            "Series at a vector file's features",
            "The series at each feature of a vector file: a point's pixel, a polygon's mean of its pixels inside (up to max_pixels spread over it); a CSV (feature, id, date, value, pixels read) and the first features' summary.",
            json!({
                "series": series_schema(),
                "vector": { "type": "string" },
                "layer": { "type": "string" },
                "id_field": { "type": "string", "description": "the field naming each feature (default its id)" },
                "max_pixels": { "type": "integer", "description": "a polygon's pixels read at most (default 500)" },
                "output_dir": out_dir.clone()
            }),
            &["series", "vector"],
            false,
        ),
        tool(
            "open_in_janus",
            "Open in Janus",
            "Shows files (a series' folder, result maps, vector layers) to the user in Janus: as layers of the window already open (it comes to the front), else in a new window; places with col and row become pins (with their class).",
            json!({
                "window": { "type": "string", "enum": ["auto", "open", "new"], "description": "auto (default): the open window if there is one" },
                "paths": { "type": "array", "items": { "type": "string" } },
                "expression": { "type": "string", "description": "the index or formula shown (NDVI...)" },
                "places": { "type": "array", "items": place_schema() }
            }),
            &["paths"],
            false,
        ),
    ]
}

// ---------------------------------------------------------------------------------------------------------------
// Series, places, areas
// ---------------------------------------------------------------------------------------------------------------

impl Server {
    /// The series a value names (opened once).
    fn series(&self, v: &Value) -> R<Arc<CubeInfo>> {
        let key = v.to_string();
        if let Some(s) = self.series.lock().unwrap().get(&key) {
            return Ok(s.clone());
        }
        let (paths, o): (Vec<String>, Value) = match v {
            Value::String(p) => (vec![p.clone()], json!({})),
            Value::Object(o) => {
                let mut p: Vec<String> = o
                    .get("paths")
                    .and_then(Value::as_array)
                    .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
                    .unwrap_or_default();
                p.extend(o.get("path").and_then(Value::as_str).map(String::from));
                (p, v.clone())
            }
            _ => return Err("a series is a path or an object {paths, band, expression...}".into()),
        };
        if paths.is_empty() {
            return Err("the series names no file".into());
        }
        let int = |k: &str| o.get(k).and_then(Value::as_i64).map(|n| n as i32);
        let mut sel = BandSelection { band: int("band").unwrap_or(1).max(1), ..Default::default() };
        if let Some(b) = int("nd_band") {
            sel.nd_band = b;
            sel.chosen = true;
        }
        if let Some(b) = int("qa_band") {
            sel.qa_band = b;
            sel.chosen = true;
            if let Some(r) = o.get("qa_rule").and_then(Value::as_str) {
                sel.qa_rule = janus_cube::QaRule::from_id(r)
                    .filter(|r| *r != janus_cube::QaRule::None)
                    .ok_or(format!("qa_rule: fmask, landsat_c2, scl, hls_fmask or nonzero, not {r:?}"))?;
            }
        }
        sel.qa_mask = qa_mask_arg(o.get("qa_mask"), "qa_mask")?;
        sel.one_date = self.command_line && o.get("one_date").and_then(Value::as_bool) == Some(true);
        if let Some(e) = o.get("expression").and_then(Value::as_str).filter(|e| !e.trim().is_empty()) {
            let name = janus_cube::calc::indices::find(e.trim()).map_or(String::new(), |i| i.name.clone());
            sel.expr = janus_cube::calc::ExprId::intern(&name, e.trim());
        }
        let info = janus_cube::open_cube(&paths, &sel)?;
        if sel.qa_band > 0 && info.sel.qa_band == 0 {
            return Err(format!(
                "qa_band {}: the rule cannot be told from the band's name or the band does not exist: give qa_rule \
                 (fmask, landsat_c2, scl, hls_fmask or nonzero)",
                sel.qa_band
            ));
        }
        let info = Arc::new(info);
        self.series.lock().unwrap().insert(key, info.clone());
        Ok(info)
    }
}

/// The classes of a quality band that mask, from an MCP argument: an array of names, "none", "default" or names in a
/// string; absent: the default (cloud, shadow, cirrus and snow).
pub(crate) fn qa_mask_arg(v: Option<&Value>, what: &str) -> R<janus_cube::QaMask> {
    match v {
        None | Some(Value::Null) => Ok(janus_cube::QaMask::DEFAULT),
        Some(Value::String(t)) => janus_cube::QaMask::parse(t).map_err(|e| format!("{what}: {e}")),
        Some(Value::Array(a)) => {
            let names: Vec<&str> = a.iter().filter_map(Value::as_str).collect();
            if names.len() != a.len() {
                return Err(format!("{what}: an array of class names (cloud, shadow, cirrus, snow, water)"));
            }
            janus_cube::QaMask::from_names(&names).map_err(|e| format!("{what}: {e}"))
        }
        Some(_) => Err(format!("{what}: an array of class names, or \"none\"")),
    }
}

/// Longitude and latitude to the series' CRS, or back.
fn lonlat(info: &CubeInfo, pts: &mut [(f64, f64)], to_lonlat: bool) -> R<()> {
    let mut crs =
        SpatialRef::from_wkt(&info.crs_wkt).map_err(|e| format!("the series' CRS is not understood ({e})"))?;
    let mut ll = SpatialRef::from_epsg(4326).map_err(|e| e.to_string())?;
    crs.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);
    ll.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);
    let ct = if to_lonlat { CoordTransform::new(&crs, &ll) } else { CoordTransform::new(&ll, &crs) }
        .map_err(|e| format!("no transformation between the series' CRS and longitude and latitude: {e}"))?;
    let (mut xs, mut ys): (Vec<f64>, Vec<f64>) = pts.iter().copied().unzip();
    let mut zs = vec![0.0; pts.len()];
    ct.transform_coords(&mut xs, &mut ys, &mut zs).map_err(|e| e.to_string())?;
    for (p, (x, y)) in pts.iter_mut().zip(xs.into_iter().zip(ys)) {
        *p = (x, y);
    }
    Ok(())
}

fn gt_of(info: &CubeInfo) -> [f64; 6] {
    info.geo_transform.unwrap_or([0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
}

/// A place's pixel (col, row) as fractions.
fn place_xy(info: &CubeInfo, p: &Value) -> R<(f64, f64)> {
    let f = |k: &str| p.get(k).and_then(Value::as_f64);
    if let (Some(c), Some(r)) = (f("col"), f("row")) {
        return Ok((c, r));
    }
    let (x, y) = if let (Some(x), Some(y)) = (f("x"), f("y")) {
        (x, y)
    } else if let (Some(lon), Some(lat)) = (f("lon"), f("lat")) {
        let mut v = [(lon, lat)];
        lonlat(info, &mut v, false)?;
        v[0]
    } else {
        return Err(format!("a place is {{col, row}}, {{x, y}} or {{lon, lat}}: {p}"));
    };
    let g = gt_of(info);
    let det = g[1] * g[5] - g[2] * g[4];
    if det == 0.0 {
        return Err("the series has no georeference".into());
    }
    let (dx, dy) = (x - g[0], y - g[3]);
    Ok(((dx * g[5] - dy * g[2]) / det, (dy * g[1] - dx * g[4]) / det))
}

/// A place's pixel, inside the series.
fn place_pixel(info: &CubeInfo, p: &Value) -> R<(usize, usize)> {
    let (c, r) = place_xy(info, p)?;
    if c < 0.0 || r < 0.0 || c >= info.width as f64 || r >= info.height as f64 {
        return Err(format!("{p} is outside the series ({} x {} pixels)", info.width, info.height));
    }
    Ok((c as usize, r as usize))
}

/// The area a call names (window, bbox, bbox_lonlat), else the whole series: [col0, row0, col1, row1].
fn window_of(info: &CubeInfo, a: &Value) -> R<[usize; 4]> {
    let nums = |k: &str| -> Option<Vec<f64>> {
        a.get(k)?.as_array().map(|v| v.iter().filter_map(Value::as_f64).collect()).filter(|v: &Vec<f64>| v.len() == 4)
    };
    let (w, h) = (info.width as f64, info.height as f64);
    let clip = |c0: f64, r0: f64, c1: f64, r1: f64| -> R<[usize; 4]> {
        let (c0, c1) = (c0.min(c1).floor().clamp(0.0, w), c0.max(c1).ceil().clamp(0.0, w));
        let (r0, r1) = (r0.min(r1).floor().clamp(0.0, h), r0.max(r1).ceil().clamp(0.0, h));
        if c1 <= c0 || r1 <= r0 {
            return Err("the area is outside the series".into());
        }
        Ok([c0 as usize, r0 as usize, c1 as usize, r1 as usize])
    };
    if let Some(v) = nums("window") {
        return clip(v[0], v[1], v[2], v[3]);
    }
    let corners = if let Some(v) = nums("bbox") {
        Some([(v[0], v[1]), (v[2], v[3]), (v[0], v[3]), (v[2], v[1])])
    } else if let Some(v) = nums("bbox_lonlat") {
        let mut c = [(v[0], v[1]), (v[2], v[3]), (v[0], v[3]), (v[2], v[1])];
        lonlat(info, &mut c, false)?;
        Some(c)
    } else {
        None
    };
    match corners {
        Some(c) => {
            let px: Vec<(f64, f64)> =
                c.iter().map(|&(x, y)| place_xy(info, &json!({ "x": x, "y": y }))).collect::<R<_>>()?;
            let (c0, c1) = px.iter().fold((f64::MAX, f64::MIN), |(a, b), p| (a.min(p.0), b.max(p.0)));
            let (r0, r1) = px.iter().fold((f64::MAX, f64::MIN), |(a, b), p| (a.min(p.1), b.max(p.1)));
            clip(c0, r0, c1, r1)
        }
        None => Ok([0, 0, info.width, info.height]),
    }
}

/// The folder of a call's results: the one named, else Janus's results folder's mcp/<tool>_<time>.
fn out_dir(a: &Value, tool: &str) -> R<PathBuf> {
    let d = match a.get("output_dir").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        Some(d) => PathBuf::from(d),
        None => crate::settings::app_data_dir()
            .join("results")
            .join("mcp")
            .join(format!("{tool}_{}", crate::zeit::timestamp())),
    };
    std::fs::create_dir_all(&d).map_err(|e| format!("{}: {e}", d.display()))?;
    Ok(d)
}

fn num(v: f32) -> Value {
    if v.is_finite() { json!((f64::from(v) * 1e6).round() / 1e6) } else { Value::Null }
}

fn files_of(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .map(|r| r.flatten().map(|e| e.path().to_string_lossy().into_owned()).collect())
        .unwrap_or_default();
    v.sort();
    v
}

// ---------------------------------------------------------------------------------------------------------------
// The tools
// ---------------------------------------------------------------------------------------------------------------

fn list_indices(a: &Value) -> Value {
    let filter = a["filter"].as_str().unwrap_or("").to_lowercase();
    let domain = a["domain"].as_str().unwrap_or("").to_lowercase();
    let list: Vec<Value> = janus_cube::calc::indices::all()
        .iter()
        .filter(|i| domain.is_empty() || i.domain.to_lowercase() == domain)
        .filter(|i| {
            filter.is_empty()
                || i.name.to_lowercase().contains(&filter)
                || i.long_name.to_lowercase().contains(&filter)
        })
        .map(|i| json!({ "name": i.name, "long_name": i.long_name, "domain": i.domain, "formula": i.formula, "bands": i.roles }))
        .collect();
    json!({ "count": list.len(), "indices": list })
}

impl Server {
    fn describe_series(&self, a: &Value) -> R<Value> {
        let info = self.series(&a["series"])?;
        let g = gt_of(&info);
        let (w, h) = (info.width as f64, info.height as f64);
        let extent = [g[0], g[3] + h * g[5], g[0] + w * g[1], g[3]];
        let mut corners = [(extent[0], extent[1]), (extent[2], extent[3])];
        let ll =
            lonlat(&info, &mut corners, true).ok().map(|_| [corners[0].0, corners[0].1, corners[1].0, corners[1].1]);
        let t = info.t();
        let labels: Vec<&str> = info.layers.iter().map(|l| l.label.as_str()).collect();
        let shown = InputBand::shown(&info);
        Ok(json!({
            "name": info.description,
            "files": info.layers.len(),
            "first_file": info.first_path,
            "driver": info.driver,
            "width": info.width,
            "height": info.height,
            "crs": info.crs_name,
            "crs_authority": info.crs_authority,
            "geo_transform": info.geo_transform,
            "pixel_size": [g[1], -g[5]],
            "extent": extent,
            "extent_lonlat": ll,
            "data_type": info.data_type,
            "bands_per_date": info.bands_per_date,
            "band_names": info.band_names,
            "shown": shown.name,
            "quality_band": (info.sel.qa_band > 0).then(|| info.band_names.get(info.sel.qa_band as usize - 1).cloned()),
            "dates": t,
            "time_is_date": info.time_is_date,
            "first_date": labels.first(),
            "last_date": labels.last(),
            "date_labels": if t <= 500 { json!(labels) } else { json!(format!("{t} dates (first and last above)")) },
            "categorical": info.file_categorical,
            "classes": info.class_names,
        }))
    }

    fn pixel_series(&self, a: &Value) -> R<Value> {
        let info = self.series(&a["series"])?;
        let places = a["places"].as_array().ok_or("places: a list of places")?;
        if places.is_empty() || places.len() > 10_000 {
            return Err("from 1 to 10000 places".into());
        }
        let px: Vec<(usize, usize)> = places.iter().map(|p| place_pixel(&info, p)).collect::<R<_>>()?;
        let mut inputs = vec![InputBand::shown(&info)];
        for b in a["bands"].as_array().into_iter().flatten().filter_map(Value::as_i64) {
            if b >= 1 && b as usize <= info.bands_per_date.max(1) {
                inputs.push(InputBand::source(&info, b as i32));
            }
        }
        let window = match &a["window"] {
            Value::Null => 1,
            v => v
                .as_u64()
                .map(|w| w as usize)
                .filter(|w| crate::series::WINDOWS.contains(w))
                .ok_or("window: 1, 3, 5 or 7")?,
        };
        if window > 1 && (info.file_categorical || info.stack) {
            return Err("window: class codes and stacks of different variables have no mean; use 1".into());
        }
        // each place's pixels (the place's alone, or its neighbourhood's), all read in one go
        let mut all = Vec::new();
        let spans: Vec<std::ops::Range<usize>> = px
            .iter()
            .map(|&(c, r)| {
                let from = all.len();
                let (x0, y0, w, h) = janus_session::window_rect(c, r, window, info.width, info.height);
                all.extend((y0..y0 + h).flat_map(|y| (x0..x0 + w).map(move |x| (x, y))));
                from..all.len()
            })
            .collect();
        let s = janus_ml::data::read_points(&info, &inputs, &all);
        let (t, b) = (s.t, s.b);
        // decibels of a power are averaged as linear power: the shown quantity's, and a radar band's of the series
        let power_db: Vec<bool> = inputs
            .iter()
            .map(|i| match i.band {
                0 => info.power_db(),
                _ => info.band_db && janus_cube::radar::polarization(&i.name).is_some(),
            })
            .collect();
        let out: Vec<Value> = px
            .iter()
            .zip(spans)
            .map(|(&(c, r), span)| {
                let mut o = json!({ "col": c, "row": r });
                for (k, inp) in inputs.iter().enumerate() {
                    let value = |d: usize| match span.len() {
                        1 => s.pixel(span.start)[d * b + k],
                        _ => {
                            let v: Vec<f32> = span.clone().map(|i| s.pixel(i)[d * b + k]).collect();
                            janus_session::window_mean(&v, power_db[k])
                        }
                    };
                    o[&inp.name] = json!((0..t).map(|d| num(value(d))).collect::<Vec<_>>());
                }
                o
            })
            .collect();
        Ok(json!({
            "window": window,
            "values": inputs.iter().map(|i| i.name.clone()).collect::<Vec<_>>(),
            "dates": info.layers.iter().map(|l| l.label.clone()).collect::<Vec<_>>(),
            "decimal_years": (0..t).map(|d| (info.decimal_year(d) * 1e4).round() / 1e4).collect::<Vec<_>>(),
            "places": out,
        }))
    }

    fn region_series(&self, a: &Value) -> R<Value> {
        let info = self.series(&a["series"])?;
        let win = window_of(&info, a)?;
        let max = a["max_pixels"].as_u64().unwrap_or(200_000).clamp(100, 5_000_000) as usize;
        let (w, h) = (win[2] - win[0], win[3] - win[1]);
        let stride = ((w * h) as f64 / max as f64).sqrt().ceil().max(1.0) as usize;
        let inputs = [InputBand::shown(&info)];
        let s = if stride == 1 {
            janus_ml::data::read_window(&info, &inputs, (win[0], win[1], w, h))
        } else {
            let px: Vec<(usize, usize)> = (win[1]..win[3])
                .step_by(stride)
                .flat_map(|r| (win[0]..win[2]).step_by(stride).map(move |c| (c, r)))
                .collect();
            janus_ml::data::read_points(&info, &inputs, &px)
        };
        let t = s.t;
        let power_db = info.power_db();
        let rows: Vec<Value> = (0..t)
            .map(|d| {
                let mut v: Vec<f32> = (0..s.n).map(|i| s.values[i * t + d]).filter(|x| x.is_finite()).collect();
                v.sort_by(f32::total_cmp);
                let n = v.len();
                let q = |p: f64| if n == 0 { f32::NAN } else { v[((n - 1) as f64 * p).round() as usize] };
                let mean = if n == 0 { f64::NAN } else { v.iter().map(|&x| f64::from(x)).sum::<f64>() / n as f64 };
                let sd = if n < 2 {
                    f64::NAN
                } else {
                    (v.iter().map(|&x| (f64::from(x) - mean).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt()
                };
                // decibels of a power: the level on the linear power (std stays the decibels' spread)
                let mean = if power_db { janus_cube::stats::power_mean_db(v.iter().map(|&x| f64::from(x))) } else { mean };
                json!({
                    "date": info.layers[d].label,
                    "valid": n,
                    "valid_share": (n as f64 / s.n.max(1) as f64 * 1e4).round() / 1e4,
                    "mean": num(mean as f32), "std": num(sd as f32),
                    "min": num(q(0.0)), "p10": num(q(0.1)), "median": num(q(0.5)), "p90": num(q(0.9)), "max": num(q(1.0)),
                })
            })
            .collect();
        Ok(json!({
            "value": inputs[0].name,
            "window": win,
            "pixels_read": s.n,
            "sampled_every": stride,
            "dates": rows,
        }))
    }

    /// The calculator's layers (aliases given) and options.
    fn calc_layers(&self, a: &Value) -> R<(Vec<CalcLayer>, Options)> {
        let o = a["layers"].as_object().ok_or("layers: an object of series by alias")?;
        if o.is_empty() {
            return Err("name at least one layer".into());
        }
        let mut layers = vec![];
        for (alias, v) in o {
            let info = self.series(v)?;
            let name = match v {
                Value::String(p) => janus_cube::inputs::display_name(p),
                _ => alias.clone(),
            };
            layers.push(CalcLayer { name, alias: alias.clone(), info });
        }
        let opt = &a["options"];
        let index = |k: &str| -> R<Option<usize>> {
            match opt.get(k).and_then(Value::as_str) {
                None => Ok(None),
                Some(al) => layers.iter().position(|l| l.alias == al).map(Some).ok_or(format!("{k}: no layer {al:?}")),
            }
        };
        let mut opts =
            Options { dates_from: index("dates_from")?, grid_from: index("grid_from")?, ..Default::default() };
        if let Some(m) = opt.get("matching").and_then(Value::as_str) {
            opts.matching = match m.split_once(':') {
                Some(("nearest", d)) => DateMatch::Nearest(d.parse().map_err(|_| format!("matching: {m}"))?),
                _ => match m {
                    "nearest" => DateMatch::Nearest(8.0),
                    "same" | "same_day" | "exact" => DateMatch::Exact,
                    "month" => DateMatch::SameMonth,
                    "year" => DateMatch::SameYear,
                    _ => return Err(format!("matching: same, nearest[:days], month or year, not {m:?}")),
                },
            };
        }
        if let Some(r) = opt.get("resampling").and_then(Value::as_str) {
            opts.resampling = r.into();
        }
        if let Some(q) = opt.get("apply_qa").and_then(Value::as_bool) {
            opts.apply_qa = q;
        }
        Ok((layers, opts))
    }

    fn check_expression(&self, a: &Value) -> R<Value> {
        let text = a["text"].as_str().ok_or("text: the calculator's text")?;
        let (layers, opts) = self.calc_layers(a)?;
        let bands: Value = layers
            .iter()
            .map(|l| (l.alias.clone(), json!(l.info.band_names)))
            .collect::<serde_json::Map<_, _>>()
            .into();
        match plan::plan(text, &layers, &opts) {
            Ok(p) => {
                let dates = p.series.map(|_| p.dates(&layers)).unwrap_or_default();
                let g = &layers[p.grid].info;
                Ok(json!({
                    "ok": true,
                    "name": p.name,
                    "result": if p.series.is_some() { format!("a series of {} dates", dates.len()) } else { "an image".into() },
                    "first_date": dates.first().map(|d| &d.1),
                    "last_date": dates.last().map(|d| &d.1),
                    "grid": { "layer": layers[p.grid].alias, "width": g.width, "height": g.height, "crs": g.crs_name },
                    "reads": p.used.iter().map(|&l| layers[l].alias.clone()).collect::<Vec<_>>(),
                    "stages": p.stages.len(),
                    "bands": bands,
                }))
            }
            Err(e) => {
                let (line, col) = e.line_col(text);
                Ok(json!({ "ok": false, "error": e.message, "line": line, "column": col, "bands": bands }))
            }
        }
    }

    fn calculate(&self, a: &Value, c: &Call) -> R<Value> {
        let t0 = Instant::now();
        let text = a["text"].as_str().ok_or("text: the calculator's text")?;
        let (layers, opts) = self.calc_layers(a)?;
        let vrt = a["format"].as_str() == Some("vrt");
        let opts = Options { materialize: !vrt, ..opts };
        let p = plan::plan(text, &layers, &opts).map_err(|e| {
            let (l, col) = e.line_col(text);
            format!("line {l}, column {col}: {}", e.message)
        })?;
        let dir = out_dir(a, "calc")?;
        let split = if vrt { 1.0 } else { 0.05 };
        let vrt_dir = if vrt { dir.clone() } else { dir.join("vrt") };
        let w = p.write(text, &layers, &opts, &vrt_dir, &|f, m| c.progress(f * split, m), &c.stop)?;
        let files = if vrt {
            w.files
        } else {
            janus_cube::stac_vrt::download(&w.files, &dir, &|f, m| c.progress(split + (1.0 - split) * f, m), &c.stop)?
        };
        Ok(json!({
            "files": files,
            "folder": dir,
            "format": if vrt { "VRT (computed when read)" } else { "cloud-optimized GeoTIFF" },
            "reprojected_layers": w.warped,
            "seconds": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
            "note": "the folder opens in Janus as a series",
        }))
    }
}

fn list_tools() -> Value {
    let tools: Vec<Value> = manifest()
        .tools
        .iter()
        .map(|t| {
            json!({
                "id": t.id,
                "name": t.name,
                "category": t.category,
                "summary": t.description.split(". ").next().unwrap_or(""),
                "on": match t.input.as_deref() {
                    Some("layers") => "maps (run_tool's maps)",
                    Some("folder") => "a folder (run_tool's params.input)",
                    _ => "a series",
                },
                "needs": { "time": t.requires.time, "min_dates": t.requires.min_dates, "bands": t.requires.bands },
            })
        })
        .collect();
    json!({ "count": tools.len(), "tools": tools })
}

fn describe_tool(a: &Value) -> R<Value> {
    let id = a["tool"].as_str().unwrap_or("");
    let t = manifest().tool(id).ok_or_else(|| format!("no tool {id:?} (list_tools)"))?;
    Ok(json!({
        "id": t.id,
        "name": t.name,
        "category": t.category,
        "description": t.description,
        "needs": { "time": t.requires.time, "min_dates": t.requires.min_dates, "min_per_year": t.requires.min_per_year, "bands": t.requires.bands },
        "params": t.params.iter().map(|p| json!({
            "id": p.id, "label": p.label, "type": p.kind, "default": p.default, "min": p.min, "max": p.max,
            "options": p.options, "labels": p.labels, "unit": p.unit, "help": p.help,
        })).collect::<Vec<_>>(),
        "outputs": t.outputs.iter().map(|o| json!({ "id": o.id, "name": o.name, "unit": o.unit })).collect::<Vec<_>>(),
    }))
}

/// Samples as the classification's sites: places with a class, or a vector file's features and its class field;
/// their classes in order of appearance.
fn sites_of(info: &Arc<CubeInfo>, a: &Value) -> R<(Vec<Site>, Vec<String>)> {
    let mut sites = vec![];
    let mut classes: Vec<String> = vec![];
    let mut class_of = |c: String| {
        if !classes.contains(&c) {
            classes.push(c.clone());
        }
        c
    };
    for (i, p) in a["samples"].as_array().into_iter().flatten().enumerate() {
        let class = match &p["class"] {
            Value::String(s) => s.clone(),
            Value::Number(n) => n.to_string(),
            _ => return Err(format!("sample {}: no \"class\"", i + 1)),
        };
        let px = place_pixel(info, p)?;
        sites.push(Site {
            class: class_of(class),
            label: format!("Sample {}", i + 1),
            pixels: vec![px],
            mean: false,
            pin: None,
        });
    }
    if let Some(vector) = a["vector"].as_str() {
        let field = a["field"].as_str().ok_or("field: the vector's class field")?;
        let max = a["max_pixels"].as_u64().unwrap_or(50).max(1) as usize;
        for (k, (class, pixels)) in
            vector_features(info, vector, a["layer"].as_str(), Some(field), max)?.into_iter().enumerate()
        {
            sites.push(Site {
                class: class_of(class),
                label: format!("Feature {}", k + 1),
                pixels,
                mean: false,
                pin: None,
            });
        }
    }
    if sites.is_empty() {
        return Err("give samples (places with a class) or a vector file and its class field".into());
    }
    Ok((sites, classes))
}

/// A feature's label (its class, its id) and its pixels.
type Labelled = (String, Vec<(usize, usize)>);

/// A vector file's features on the series (of its layer named, else the first): each point's pixel, each polygon's
/// pixels inside it (up to `max`, spread evenly), with the field's value (those without one left out), else the
/// feature's id; the features off the series left out.
fn vector_features(
    info: &CubeInfo,
    path: &str,
    layer: Option<&str>,
    field: Option<&str>,
    max: usize,
) -> R<Vec<Labelled>> {
    use gdal::vector::LayerAccess;
    let ds = gdal::Dataset::open(path).map_err(|e| format!("{path}: {e}"))?;
    let mut layer = match layer {
        Some(l) => ds.layer_by_name(l),
        None => ds.layer(0),
    }
    .map_err(|e| format!("{path}: {e}"))?;
    let fi = field
        .map(|field| layer.defn().field_index(field).map_err(|e| format!("{path}: field {field:?}: {e}")))
        .transpose()?;
    let mut crs = SpatialRef::from_wkt(&info.crs_wkt).map_err(|e| e.to_string())?;
    crs.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);
    let ct = match layer.spatial_ref() {
        Some(mut s) => {
            s.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);
            Some(CoordTransform::new(&s, &crs).map_err(|e| e.to_string())?)
        }
        None => None,
    };
    let g = gt_of(info);
    let mut out = vec![];
    for f in layer.features() {
        let class = match fi {
            Some(fi) => match f.field_as_string(fi).ok().flatten().filter(|s| !s.is_empty()) {
                Some(c) => c,
                None => continue,
            },
            None => f.fid().map_or(String::new(), |i| i.to_string()),
        };
        let Some(geom) = f.geometry().filter(|g| !g.is_empty()) else { continue };
        let geom = match &ct {
            Some(ct) => geom.transform(ct).map_err(|e| e.to_string())?,
            None => geom.clone(),
        };
        let env = geom.envelope();
        let to_px = |x: f64, y: f64| ((x - g[0]) / g[1], (y - g[3]) / g[5]);
        let (c0, r0) = to_px(env.MinX, env.MaxY);
        let (c1, r1) = to_px(env.MaxX, env.MinY);
        let inside = |c: f64, r: f64| c >= 0.0 && r >= 0.0 && c < info.width as f64 && r < info.height as f64;
        let mut px = vec![];
        if geom.geometry_type() == gdal_sys::OGRwkbGeometryType::wkbPoint || (c1 - c0) < 1.0 && (r1 - r0) < 1.0 {
            let (c, r) = to_px((env.MinX + env.MaxX) / 2.0, (env.MinY + env.MaxY) / 2.0);
            if inside(c, r) {
                px.push((c as usize, r as usize));
            }
        } else {
            let (c0, c1) = (c0.min(c1).floor().max(0.0) as usize, c0.max(c1).ceil().min(info.width as f64) as usize);
            let (r0, r1) = (r0.min(r1).floor().max(0.0) as usize, r0.max(r1).ceil().min(info.height as f64) as usize);
            let cells = (c1.saturating_sub(c0)) * (r1.saturating_sub(r0));
            let step = ((cells as f64 / (max * 2) as f64).sqrt().floor() as usize).max(1);
            'rows: for r in (r0..r1).step_by(step) {
                for c in (c0..c1).step_by(step) {
                    let (x, y) = (g[0] + (c as f64 + 0.5) * g[1], g[3] + (r as f64 + 0.5) * g[5]);
                    let mut p = gdal::vector::Geometry::empty(gdal_sys::OGRwkbGeometryType::wkbPoint)
                        .map_err(|e| e.to_string())?;
                    p.add_point_2d((x, y));
                    if geom.contains(&p) {
                        px.push((c, r));
                        if px.len() >= max {
                            break 'rows;
                        }
                    }
                }
            }
        }
        if !px.is_empty() {
            out.push((class, px));
        }
    }
    Ok(out)
}

/// A Zeit tool's run, before it is told: the tool, what its job answered (the outputs as job.rs describes them) and
/// the folder of its files.
pub(crate) struct ToolRun {
    pub(crate) tool: &'static janus_zeit::Tool,
    pub(crate) result: janus_zeit::job::JobResult,
    pub(crate) folder: PathBuf,
}

impl Server {
    pub(crate) fn new(threads: usize) -> Server {
        Server { threads, command_line: true, ..Default::default() }
    }

    /// `janus run`: a lone file of several bands without dates read as one image when a tool that reads bands cannot
    /// run on it as a series (a band a date, or a spectrum) and can on the image.
    fn as_one_image(&self, tool: &janus_zeit::Tool, v: &Value, info: Arc<CubeInfo>) -> Arc<CubeInfo> {
        let needs =
            tool.requires.all_bands == Some(true) || tool.requires.bands.as_ref().is_some_and(|b| !b.is_empty());
        if !self.command_line || !needs || crate::zeit::applicability(tool, &info).is_none() {
            return info;
        }
        let mut v = match v {
            Value::String(p) => json!({ "path": p }),
            v => v.clone(),
        };
        if !v["one_date"].is_null() {
            return info;
        }
        v["one_date"] = json!(true);
        match self.series(&v) {
            Ok(one) if crate::zeit::applicability(tool, &one).is_none() => one,
            _ => info,
        }
    }

    fn run_tool(&self, a: &Value, c: &Call) -> R<Value> {
        let t0 = Instant::now();
        let ToolRun { tool, result: r, folder } = self.run_zeit(a, c)?;
        let name = |o: &Value| o["name"].as_str().or(o["id"].as_str()).map(String::from);
        let seconds = (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0;
        Ok(match tool.input.as_deref() {
            Some("layers") => json!({
                "tool": tool.name,
                "outputs": r.outputs.iter().map(|o| json!({ "name": name(o), "path": o["path"] })).collect::<Vec<_>>(),
                "folder": folder,
                "seconds": seconds,
            }),
            Some("folder") => json!({
                "tool": tool.name,
                "outputs": r.outputs.iter().map(|o| json!({ "name": name(o), "path": o["path"], "unit": o["unit"] })).collect::<Vec<_>>(),
                "folder": folder,
                "seconds": seconds,
            }),
            _ => json!({
                "tool": tool.name,
                "window": r.window,
                "outputs": r.outputs.iter().map(|o| json!({
                    "name": name(o),
                    "path": o["path"],
                    "unit": o["unit"],
                    "classes": o.get("classes"),
                    "class_samples": o.get("class_samples"),
                })).collect::<Vec<_>>(),
                "folder": folder,
                "seconds": seconds,
            }),
        })
    }

    /// `run_tool`'s job, for the MCP's answer and `janus run`'s events.
    pub(crate) fn run_zeit(&self, a: &Value, c: &Call) -> R<ToolRun> {
        let id = a["tool"].as_str().unwrap_or("");
        let tool = manifest().tool(id).ok_or_else(|| format!("no tool {id:?} (list_tools)"))?;
        if tool.input.as_deref() == Some("layers") {
            return self.run_on_maps(tool, a, c);
        }
        if tool.input.as_deref() == Some("folder") {
            return self.run_on_folder(tool, a, c);
        }
        let info = self.as_one_image(tool, &a["series"], self.series(&a["series"])?);
        if let Some(why) = crate::zeit::applicability(tool, &info) {
            return Err(format!("{} cannot run on this series: {why}", tool.name));
        }
        let date = match &a["date"] {
            Value::Null => None,
            v => Some(date_index(&info, v)?),
        };
        let mut params: BTreeMap<String, Value> = a["params"]
            .as_object()
            .map(|o| o.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
            .unwrap_or_default();
        if let Some(bad) = params.keys().find(|k| !tool.params.iter().any(|p| &p.id == *k)) {
            return Err(format!("{} has no parameter {bad:?} (describe_tool)", tool.name));
        }
        if id == "twdtw" && !params.contains_key("patterns") {
            params.insert("patterns".into(), twdtw_patterns(&info, a)?);
        }
        if matches!(id, "unmix" | "unmix_spectrum") && !params.contains_key("endmembers") {
            params.insert("endmembers".into(), sampled_endmembers(&info, id, a, date)?);
        }
        let mut roles = crate::zeit::guess_roles(&info);
        for (k, v) in a["roles"].as_object().into_iter().flatten() {
            roles.insert(k.clone(), v.as_i64().ok_or(format!("roles: {k} is a band number"))? as i32);
        }
        let roles = crate::zeit::roles_for_tool(tool, &info, &roles);
        let dir = out_dir(a, id)?;
        let map_date = date.unwrap_or(info.t().saturating_sub(1));
        let mut spec = crate::zeit::base_spec(&info, tool, &params, map_date, self.threads);
        crate::zeit::series_inputs(&info, tool, &roles, &dir.join("series"), &mut spec)?;
        // a lagged correlation whose driver is a CSV file needs no other series
        let by_file = !crate::coregister_ui::needs_other_series(id, &params);
        if tool.params.iter().any(|p| p.kind == "series") && !by_file {
            // ImproPhe: the series to sharpen; the lagged correlation: its driver (a path, or an object as `series`)
            let coarse = a.get("coarse").filter(|v| !v.is_null()).ok_or_else(|| {
                format!(
                    "{} needs `coarse`: the other series (ImproPhe's series to sharpen, the lagged correlation's driver), a path, or {{paths, band...}} as `series`",
                    tool.name
                )
            })?;
            let other = self.series(coarse)?;
            crate::zeit::other_series(&other, "coarse", &dir.join("coarse"), &mut spec)?;
        }
        spec.window = Some(window_of(&info, a)?);
        spec.output_dir = dir.to_string_lossy().into_owned();
        if crate::methods::Kind::of_tool(id).is_some_and(|k| k.clusters())
            && (a["samples"].is_array() || a["vector"].is_string())
        {
            // the samples name the clusters
            let (sites, _) = sites_of(&info, a)?;
            spec.samples = crate::methods::sample_pixels(&sites, &info);
        }
        let _ = std::fs::write(dir.join("job.json"), serde_json::to_string_pretty(&spec).unwrap_or_default());
        let result = janus_zeit::job::run_job(&spec, &|f, m| c.progress(f, m), &c.stop)?;
        Ok(ToolRun { tool, result, folder: dir })
    }

    fn regularize(&self, a: &Value, c: &Call) -> R<Value> {
        use janus_zeit::regularize::{Composite, Fill, RegOptions, Step};
        let t0 = Instant::now();
        let info = self.series(&a["series"])?;
        let step = match &a["step"] {
            Value::Number(n) => Step::Days(n.as_u64().ok_or("step: a number of days")? as u32),
            Value::String(s) => match s.trim().to_lowercase().as_str() {
                "month" | "monthly" | "ms" => Step::Month,
                "year" | "yearly" | "ys" => Step::Year,
                d => Step::Days(d.trim_end_matches('d').parse().map_err(|_| format!("step: {s:?}"))?),
            },
            _ => return Err("step: \"16d\", \"month\", \"year\" or a number of days".into()),
        };
        let composite = match a["composite"].as_str().unwrap_or("median") {
            "median" => Composite::Median,
            "medoid" => Composite::Medoid,
            "clearest" => Composite::Clearest,
            o => return Err(format!("composite: median, medoid or clearest, not {o:?}")),
        };
        let fill = match a["fill"].as_str().unwrap_or("none") {
            "none" => Fill::None,
            "linear" => Fill::Linear,
            f => match f.split_once(':') {
                Some(("whittaker", l)) => Fill::Whittaker(l.parse().map_err(|_| format!("fill: {f}"))?),
                _ if f == "whittaker" => Fill::Whittaker(10.0),
                _ => return Err(format!("fill: none, linear or whittaker:LAMBDA, not {f:?}")),
            },
        };
        let dir = out_dir(a, "regularize")?;
        let opts = RegOptions {
            step,
            composite,
            fill,
            max_gap_days: a["max_gap_days"].as_f64().unwrap_or(0.0),
            all_bands: a["all_bands"].as_bool().unwrap_or(false),
            window: Some(window_of(&info, a)?),
            stem: janus_cube::stac_vrt::sanitize(&series_stem(&info)),
            threads: self.threads,
        };
        let r = janus_zeit::regularize::regularize(&info, &opts, &dir, &|f, m| c.progress(f, m), &c.stop)?;
        Ok(json!({
            "files": r.files,
            "periods": r.periods.len(),
            "empty_periods": r.empty,
            "folder": dir,
            "seconds": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
            "note": "the folder opens in Janus (describe_series) as the regular series",
        }))
    }

    fn warp(&self, a: &Value, c: &Call) -> R<Value> {
        use janus_zeit::warp::{Format, WarpOptions, warp};
        let src = a["src"].as_str().ok_or("src: a raster")?;
        let format = match a["format"].as_str().unwrap_or("cog") {
            "cog" => Format::Cog,
            "gtiff" => Format::GTiff,
            "vrt" => Format::Vrt,
            f => return Err(format!("format: cog, gtiff or vrt, not {f:?}")),
        };
        let dst = match a["dst"].as_str() {
            Some(d) => PathBuf::from(d),
            None => out_dir(a, "warp")?.join(format!(
                "{}.{}",
                Path::new(src).file_stem().map_or("warped".into(), |s| s.to_string_lossy()),
                format.extension()
            )),
        };
        if let Some(p) = dst.parent() {
            std::fs::create_dir_all(p).map_err(|e| format!("{}: {e}", p.display()))?;
        }
        let t_srs = a["t_srs"].as_str().map(String::from);
        let extent = a["extent"]
            .as_array()
            .map(|v| v.iter().filter_map(Value::as_f64).collect::<Vec<_>>())
            .filter(|v| v.len() == 4)
            .map(|v| {
                let srs = a["extent_srs"].as_str().map(String::from).or(t_srs.clone()).unwrap_or_default();
                ([v[0], v[1], v[2], v[3]], srs)
            });
        let opts = WarpOptions {
            t_srs,
            pixel: a["pixel"].as_f64().map(|p| (p, p)),
            extent,
            cutline: a["cutline"].as_str().map(|v| (v.to_string(), String::new())),
            resampling: a["resampling"].as_str().unwrap_or("near").into(),
            format,
            threads: self.threads,
            ..Default::default()
        };
        warp(src, &dst.to_string_lossy(), &opts, &|f| {
            c.progress(f, "warping");
            !c.stop.load(Ordering::Relaxed)
        })?;
        Ok(json!({ "file": dst }))
    }

    fn zonal(&self, a: &Value, c: &Call) -> R<Value> {
        use janus_zeit::zonal::{STATS, ZonalKind, ZonalOptions, zonal};
        let vector = a["vector"].as_str().ok_or("vector: a vector file")?;
        let maps: Vec<String> = a["maps"]
            .as_array()
            .map(|v| v.iter().filter_map(|x| x.as_str().map(String::from)).collect())
            .unwrap_or_default();
        if maps.is_empty() {
            return Err("maps: one raster or more".into());
        }
        let first = gdal::Dataset::open(&maps[0]).map_err(|e| format!("{}: {e}", maps[0]))?;
        let (w, h) = first.raster_size();
        let grid = janus_zeit::warp::Grid {
            wkt: first.projection(),
            gt: first.geo_transform().map_err(|e| format!("{}: {e}", maps[0]))?,
            w,
            h,
        };
        let sources = map_sources(&maps)?;
        let kind = match a["kind"].as_str().unwrap_or("continuous") {
            "continuous" => ZonalKind::Continuous,
            "classes" => ZonalKind::Classes,
            "years" => ZonalKind::Years,
            k => return Err(format!("kind: continuous, classes or years, not {k:?}")),
        };
        let opts = ZonalOptions {
            layer: a["layer"].as_str().unwrap_or("").into(),
            id_field: a["id_field"].as_str().unwrap_or("").into(),
            all_touched: a["all_touched"].as_bool().unwrap_or(false),
            kind,
            threads: self.threads,
            ..Default::default()
        };
        let t = zonal(vector, &grid, &sources, &opts, &|f, m| c.progress(f, m), &c.stop)?;
        let names = |v: i64| v.to_string();
        let dir = out_dir(a, "zonal")?;
        let csv = dir.join("zonal.csv");
        std::fs::write(&csv, t.long_csv(&names)).map_err(|e| format!("{}: {e}", csv.display()))?;
        // the answer: the first map's table (at most 200 zones)
        let rows: Vec<Value> = match kind {
            ZonalKind::Continuous => (0..t.ids.len().min(200))
                .map(|z| {
                    let s = &t.stats[0][z];
                    let mut o = json!({ "zone": t.ids[z], "pixels": t.pixels[z] });
                    for (k, name) in STATS.iter().enumerate() {
                        o[*name] = num(s[k] as f32);
                    }
                    o
                })
                .collect(),
            _ => t.counts[0]
                .iter()
                .take(2000)
                .map(|&(z, v, px, m2)| json!({ "zone": t.ids[z as usize], "value": v, "pixels": px, "hectares": (m2 / 1e4 * 1e4).round() / 1e4 }))
                .collect(),
        };
        Ok(json!({
            "zones": t.ids.len(),
            "maps": t.labels,
            "csv": csv,
            "first_map": rows,
            "note": t.note,
        }))
    }

    fn train_classifier(&self, a: &Value, c: &Call) -> R<Value> {
        let t0 = Instant::now();
        let info = self.series(&a["series"])?;
        let (sites, classes) = sites_of(&info, a)?;
        if classes.len() < 2 {
            return Err(format!("two classes at least (got {classes:?})"));
        }
        let mut inputs = vec![InputBand::shown(&info)];
        for b in a["bands"].as_array().into_iter().flatten().filter_map(Value::as_i64) {
            if b >= 1 && b as usize <= info.bands_per_date.max(1) {
                inputs.push(InputBand::source(&info, b as i32));
            }
        }
        let min_valid = a["min_valid"].as_f64().unwrap_or(50.0).clamp(1.0, 100.0);
        c.progress(0.01, "reading the samples");
        let samples = crate::ml::sample_series(&info, &inputs, &sites, &classes, min_valid);
        let method = a["method"].as_str().unwrap_or("random_forest");
        // Presto and U-TAE read their samples their own way: nothing to say of min_valid
        let given: usize = sites.iter().map(|s| if s.mean { 1 } else { s.pixels.len() }).sum();
        let left_out = match method {
            "presto" | "utae" | "u-tae" => 0,
            _ => given.saturating_sub(samples.0.n),
        };
        let warning = left_out_warning(left_out, given, min_valid, &classes, &samples.3);
        if let Some(w) = &warning
            && samples.3.iter().filter(|&&n| n > 0).count() < 2
        {
            return Err(format!("two classes at least need samples to train: {w}"));
        }
        if samples.0.n < 10 {
            let why = warning.map_or(String::new(), |w| format!(" ({w})"));
            return Err(format!("{} samples with enough dates: ten at least{why}", samples.0.n));
        }
        let per_class = samples.3.clone();
        let arch = match method {
            "random_forest" | "forest" | "rf" => janus_ml::Arch::RandomForest(ForestHyper {
                trees: a["trees"].as_u64().unwrap_or(500).clamp(1, 5000) as usize,
                permutation: a["permutation_importance"].as_bool().unwrap_or(false),
                ..Default::default()
            }),
            "tempcnn" => janus_ml::Arch::TempCnn(Default::default()),
            "ltae" | "l-tae" | "lighttae" => janus_ml::Arch::LTae(Default::default()),
            "presto" => {
                // a year's monthly composites (the series' last year by default), or the series' own dates
                let mut h = janus_ml::presto::PrestoHyper::default();
                h.inputs.year = match &a["presto_year"] {
                    Value::String(s) if s == "dates" => None,
                    Value::Number(n) => Some(n.as_i64().ok_or("presto_year: a year")? as i32),
                    _ => Some(info.decimal_year(info.t().saturating_sub(1)).floor() as i32),
                };
                janus_ml::Arch::Presto(h)
            }
            "utae" | "u-tae" => {
                let patch = a["patch"].as_u64().unwrap_or(64).clamp(16, 512) as usize;
                janus_ml::Arch::Utae(janus_ml::utae::UtaeHyper {
                    patch,
                    overlap: patch / 4,
                    pastis: a["pastis"].as_bool().unwrap_or(false),
                    ..Default::default()
                })
            }
            m => return Err(format!("method: random_forest, tempcnn, ltae, presto or utae, not {m:?}")),
        };
        let mut cfg = TrainConfig {
            validation_split: a["validation_share"].as_f64().unwrap_or(0.25).clamp(0.0, 0.9),
            seed: a["seed"].as_u64().unwrap_or(42),
            ..TrainConfig::for_arch(&arch)
        };
        if let Some(e) = a["epochs"].as_u64() {
            cfg.epochs = (e as usize).clamp(1, 2000);
        }
        let stem = janus_cube::stac_vrt::sanitize(&arch.name().to_lowercase());
        let model_path = match a["output"].as_str() {
            Some(p) => PathBuf::from(p),
            None => out_dir(a, &stem)?.join(format!("{stem}.janusmodel")),
        };
        if let Some(p) = model_path.parent() {
            std::fs::create_dir_all(p).map_err(|e| format!("{}: {e}", p.display()))?;
        }
        let log = crate::zeit::JobLog { path: model_path.with_extension("log"), t0: Instant::now() };
        let run = Arc::new(Mutex::new(crate::ml::TrainRun::default()));
        let header = match &arch {
            janus_ml::Arch::Utae(h) => {
                let colors: Vec<[u8; 3]> = (0..classes.len()).map(crate::ml::class_color).collect();
                let roi = (a.get("window").is_some() || a.get("bbox").is_some() || a.get("bbox_lonlat").is_some())
                    .then(|| window_of(&info, a))
                    .transpose()?;
                crate::ml::utae_job(
                    &info,
                    &inputs,
                    &sites,
                    None,
                    roi,
                    &classes,
                    &colors,
                    h,
                    &cfg,
                    a["gpu"].as_bool().unwrap_or(true),
                    &model_path.to_string_lossy(),
                    &log,
                    &run,
                    &|f, m| c.progress(f, m),
                    &c.stop,
                )?
            }
            janus_ml::Arch::RandomForest(h) => crate::ml::forest_job(
                &info,
                inputs,
                &classes,
                &[],
                h,
                &cfg,
                min_valid,
                samples,
                Calendar::of(&info),
                None,
                self.threads,
                &model_path.to_string_lossy(),
                &log,
                &run,
                &|f, m| c.progress(f, m),
                &c.stop,
            )?,
            _ => crate::ml::train_job(
                &info,
                &inputs,
                &sites,
                &classes,
                &[],
                &arch,
                &cfg,
                min_valid,
                a["gpu"].as_bool().unwrap_or(true),
                self.threads,
                &model_path.to_string_lossy(),
                &log,
                &run,
                &|f, m| c.progress(f, m),
                &c.stop,
            )?,
        };
        let tr = &header.training;
        let v = &tr["validation"];
        let b = header.inputs.len().max(1);
        // a forest's dates by an importance, the most important first
        let ranked = |key: &str| -> Vec<Value> {
            let imp: Vec<f64> =
                tr[key].as_array().map(|a| a.iter().filter_map(Value::as_f64).collect()).unwrap_or_default();
            let mut by_date: Vec<(usize, f64)> = (0..header.calendar.len())
                .map(|t| (t, imp.get(t * b..(t + 1) * b).map_or(0.0, |s| s.iter().sum())))
                .collect();
            by_date.sort_by(|x, y| y.1.total_cmp(&x.1));
            if imp.is_empty() {
                return vec![];
            }
            by_date
                .iter()
                .take(8)
                .map(|&(t, w)| json!({ "date": header.calendar.labels[t], "importance": (w * 1e4).round() / 1e4 }))
                .collect()
        };
        Ok(json!({
            "model": model_path,
            "classes": classes.iter().zip(&per_class).map(|(c, n)| json!({ "class": c, "samples": n })).collect::<Vec<_>>(),
            "validation": {
                "overall_accuracy": v["overall_accuracy"],
                "samples": tr["samples"]["validation"],
                "held_out": tr["samples"]["split"],
                "confusion": v["confusion"],
                "producers_accuracy": v["producers_accuracy"],
                "users_accuracy": v["users_accuracy"],
            },
            "method": header.arch.name(),
            "out_of_bag_accuracy": tr["oob"]["overall_accuracy"],
            "best_epoch": tr.get("best_epoch"),
            "note": if v["overall_accuracy"].as_f64().is_some_and(f64::is_finite) {
                "validated on samples the model never saw (whole places for the forest)"
            } else {
                "too few places to hold some out: the out-of-bag accuracy is the guide (give more places per class)"
            },
            "most_important_dates": ranked("importance"),
            "most_important_dates_by_permutation": ranked("permutation_importance"),
            "area_of_applicability": header.applicability.is_some(),
            "log": log.path,
            "seconds": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
            "samples_given": given,
            "samples_left_out": left_out,
            "warnings": warning.into_iter().collect::<Vec<_>>(),
        }))
    }

    /// A model applied to a series: the maps written, the model and their folder.
    fn apply_model(&self, a: &Value, c: &Call) -> R<(janus_ml::apply::Applied, janus_ml::Model, PathBuf)> {
        let path = a["model"].as_str().ok_or("model: a .janusmodel file")?;
        let info = self.series(&a["series"])?;
        let device = janus_ml::model::shared_device(false);
        let model = janus_ml::Model::load(path, &device.0)?;
        let dir = out_dir(a, "classify")?;
        let spec = janus_ml::apply::ApplySpec {
            window: window_of(&info, a)?,
            output_dir: dir.to_string_lossy().into_owned(),
            stem: janus_cube::stac_vrt::sanitize(&model.header.arch.name().to_lowercase()),
            aoa: a["aoa"].as_bool().unwrap_or(true) && model.header.applicability.is_some(),
            ..Default::default()
        };
        let r = janus_ml::apply::apply(&spec, &info, &model, &|f, m| c.progress(f, m), &c.stop)?;
        Ok((r, model, dir))
    }

    fn classify(&self, a: &Value, c: &Call) -> R<Value> {
        let t0 = Instant::now();
        let (r, model, dir) = self.apply_model(a, c)?;
        Ok(json!({
            "classes": model.header.classes.iter().enumerate().map(|(k, c)| json!({ "value": k + 1, "class": c.name })).collect::<Vec<_>>(),
            "outputs": r.outputs.iter().map(|o| json!({ "name": o["name"], "path": o["path"] })).collect::<Vec<_>>(),
            "window": r.window,
            "pixels_classified": r.classified,
            "warnings": classified_warning(&r, &model).into_iter().collect::<Vec<_>>(),
            "folder": dir,
            "files": files_of(&dir),
            "seconds": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
        }))
    }
}

/// What to say when samples were left out for having too few dates with a value, and the classes left with none.
fn left_out_warning(
    left_out: usize,
    given: usize,
    min_valid: f64,
    classes: &[String],
    per_class: &[usize],
) -> Option<String> {
    if left_out == 0 {
        return None;
    }
    let mut text = format!(
        "{left_out} of the {given} samples were left out: they have a value on fewer than {min_valid:.0}% of the \
         dates (min_valid)"
    );
    let empty: Vec<&str> = classes.iter().zip(per_class).filter(|(_, n)| **n == 0).map(|(c, _)| c.as_str()).collect();
    if !empty.is_empty() {
        text += &format!("; no sample left of {}", empty.join(", "));
    }
    Some(text)
}

/// What to say when a model classified almost none of the window's pixels.
pub(crate) fn classified_warning(r: &janus_ml::apply::Applied, model: &janus_ml::Model) -> Option<String> {
    let [x0, y0, x1, y1] = r.window;
    let pixels = (x1 - x0) * (y1 - y0);
    if pixels == 0 || r.classified * 100 >= pixels {
        return None;
    }
    let share = r.classified as f64 * 100.0 / pixels as f64;
    let what = match r.classified {
        0 => "no pixel of the area was classified".to_string(),
        n => format!("only {n} of the area's {pixels} pixels ({share:.2}%) were classified"),
    };
    Some(format!("{what}: the model needs a value on {:.0}% of the dates", model.header.min_valid))
}

/// A series' name for its files: its folder's (a file a date), else its file's.
fn series_stem(info: &CubeInfo) -> String {
    let p = Path::new(janus_cube::dataset_file(&info.first_path));
    let of = |q: Option<&std::ffi::OsStr>| q.map(|s| s.to_string_lossy().into_owned());
    (if info.layers.len() > 1 { of(p.parent().and_then(Path::file_name)) } else { of(p.file_stem()) })
        .unwrap_or_else(|| "series".into())
}

/// Opens files (series, maps, vector layers) in a window of Janus's of its own.
fn open_in_janus(a: &Value) -> R<Value> {
    let paths: Vec<String> = a["paths"]
        .as_array()
        .map(|v| v.iter().filter_map(|x| x.as_str().map(String::from)).collect())
        .unwrap_or_default();
    if paths.is_empty() {
        return Err("paths: the files or folders to open".into());
    }
    let want = a["window"].as_str().unwrap_or("auto");
    if want == "open" || want == "auto" && crate::inbox::watched() {
        if !crate::inbox::watched() {
            return Err("no window of Janus is open (window new opens one)".into());
        }
        crate::inbox::post(&json!({ "paths": paths, "expression": a["expression"], "places": a["places"] }))?;
        return Ok(json!({ "opened": paths, "in": "the window already open, as layers" }));
    }
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut cmd = std::process::Command::new(&exe);
    if let Some(e) = a["expression"].as_str() {
        cmd.args(["--expr", e]);
    }
    for p in a["places"].as_array().into_iter().flatten() {
        let (Some(c), Some(r)) = (p["col"].as_f64(), p["row"].as_f64()) else { continue };
        let class = p["class"].as_str().map_or(String::new(), |c| format!(",{c}"));
        cmd.args(["--pin", &format!("{},{}{class}", c as usize, r as usize)]);
    }
    cmd.args(&paths);
    cmd.stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null());
    cmd.spawn().map_err(|e| format!("could not start {}: {e}", exe.display()))?;
    Ok(json!({ "opened": paths, "in": "a new window" }))
}

/// TWDTW's patterns from samples: each class's mean series of the shown value at its places.
fn twdtw_patterns(info: &Arc<CubeInfo>, a: &Value) -> R<Value> {
    if a["samples"].as_array().is_none_or(Vec::is_empty) && !a["vector"].is_string() {
        return Err(
            "TWDTW needs samples (places with a class), a vector file and its class field, or params.patterns".into()
        );
    }
    let (sites, classes) = sites_of(info, a)?;
    let shown = [InputBand::shown(info)];
    let pixels: Vec<(usize, usize)> = sites.iter().flat_map(|s| s.pixels.iter().copied()).collect();
    let raw = janus_ml::data::read_points(info, &shown, &pixels);
    let t = raw.t;
    // each pixel's class
    let of: Vec<&str> = sites.iter().flat_map(|s| std::iter::repeat_n(s.class.as_str(), s.pixels.len())).collect();
    let mut out = vec![];
    for cl in &classes {
        let idx: Vec<usize> = (0..of.len()).filter(|&i| of[i] == cl).collect();
        let values: Vec<Value> = (0..t)
            .map(|d| {
                let v: Vec<f64> =
                    idx.iter().map(|&i| f64::from(raw.values[i * t + d])).filter(|x| x.is_finite()).collect();
                if v.is_empty() { Value::Null } else { json!(v.iter().sum::<f64>() / v.len() as f64) }
            })
            .collect();
        out.push(json!({
            "name": cl,
            "from": format!("mean of {} samples", idx.len()),
            "years": (0..t).map(|d| info.decimal_year(d)).collect::<Vec<_>>(),
            "days": if info.time_is_date { json!((0..t).map(|d| info.unix_day(d)).collect::<Vec<_>>()) } else { Value::Null },
            "values": values,
        }));
    }
    Ok(Value::Array(out))
}

/// Unmixing's endmembers from samples, one a class: on a series, the bands of a date (with `date`, the mean of the
/// class's pixels at it; without, their median over the pixels and the dates), the quality band's none; on a
/// spectrum, the mean of the class's pixels at each wavelength. The quality band's mask applies.
fn sampled_endmembers(info: &Arc<CubeInfo>, tool: &str, a: &Value, date: Option<usize>) -> R<Value> {
    if a["samples"].as_array().is_none_or(Vec::is_empty) && !a["vector"].is_string() {
        return Err(format!(
            "{tool} needs samples (places with a class), a vector file and its class field, or params.endmembers"
        ));
    }
    let (sites, classes) = sites_of(info, a)?;
    if classes.len() < 2 {
        return Err(format!("two classes at least (got {classes:?})"));
    }
    let spectrum = tool == "unmix_spectrum";
    // the values of an endmember: a spectrum's one (its wavelengths are the dates), a series' every band of a date
    let inputs: Vec<InputBand> = if spectrum {
        vec![InputBand::shown(info)]
    } else {
        (1..=info.bands_per_date as i32).map(|b| InputBand::source(info, b)).collect()
    };
    let dates: Vec<usize> = match date {
        Some(d) => vec![d],
        None => (0..info.t()).collect(),
    };
    let pixels: Vec<(usize, usize)> = sites.iter().flat_map(|s| s.pixels.iter().copied()).collect();
    let raw = janus_ml::data::read_points_on(info, &inputs, &pixels, &dates);
    let (t, b) = (raw.t, raw.b);
    // each pixel's class
    let of: Vec<&str> = sites.iter().flat_map(|s| std::iter::repeat_n(s.class.as_str(), s.pixels.len())).collect();
    let mut out = vec![];
    for cl in &classes {
        let idx: Vec<usize> = (0..of.len()).filter(|&i| of[i] == cl).collect();
        let valid = |dates: std::ops::Range<usize>, k: usize| -> Vec<f64> {
            idx.iter()
                .flat_map(|&i| dates.clone().map(move |d| (i * t + d) * b + k))
                .map(|j| f64::from(raw.values[j]))
                .filter(|x| x.is_finite())
                .collect()
        };
        let mean = |v: Vec<f64>| (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64);
        let median = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            (!v.is_empty()).then(|| (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.0)
        };
        let values: Vec<Option<f64>> = if spectrum {
            (0..t).map(|d| mean(valid(d..d + 1, 0))).collect()
        } else {
            (0..b)
                .map(|k| match (k as i32 + 1 == info.sel.qa_band, date) {
                    (true, _) => None,
                    (false, Some(_)) => mean(valid(0..t, k)),
                    (false, None) => median(valid(0..t, k)),
                })
                .collect()
        };
        if values.iter().all(Option::is_none) {
            return Err(format!("the class {cl:?} has no valid value at its places (no data or masked as clouds)"));
        }
        let how = match date {
            Some(d) => format!("mean of {} samples, {}", idx.len(), info.layers[d].label),
            None if spectrum => format!("mean of {} samples", idx.len()),
            None => format!("median of {} samples", idx.len()),
        };
        out.push(json!({ "name": cl, "from": how, "values": values }));
    }
    Ok(Value::Array(out))
}

/// A job's "date" ("YYYY-MM-DD", or a year: the date nearest its middle, one of that year if any) as the series'
/// nearest date.
fn date_index(info: &CubeInfo, v: &Value) -> R<usize> {
    use janus_cube::dates::{civil_from_days, days_from_civil, decimal_year};
    let bad = || format!("date: \"YYYY-MM-DD\" or a year, not {v}");
    let text = match v {
        Value::String(s) => s.trim().to_string(),
        Value::Number(n) => n.to_string(),
        _ => return Err(bad()),
    };
    let number = |s: &str, len: usize| {
        (s.len() == len && s.bytes().all(|c| c.is_ascii_digit())).then(|| s.parse::<u32>().ok()).flatten()
    };
    let parts: Vec<&str> = text.split('-').collect();
    let year = number(parts[0], 4).ok_or_else(bad)? as i32;
    let day = match parts[1..] {
        [] => None,
        [m, d] => {
            let month = number(m, 2).filter(|m| (1..=12).contains(m)).ok_or_else(bad)?;
            let day = number(d, 2).filter(|d| (1..=31).contains(d)).ok_or_else(bad)?;
            let days = days_from_civil(year, month, day);
            if civil_from_days(days) != (year, month, day) {
                return Err(bad());
            }
            Some(days)
        }
        _ => return Err(bad()),
    };
    if !info.time_is_date {
        return Err("date: this layer's bands are not dates".into());
    }
    let target = day.map_or(f64::from(year) + 0.5, |d| decimal_year(d as f64 * 86400.0));
    // how far a date is: an annual series' by its year alone; a year asked, its own dates first
    let far = |t: usize| {
        let y = info.decimal_year(t);
        let other_year = (y.floor() as i32 - year).abs();
        if info.granularity == janus_cube::TimeGranularity::Year {
            (other_year, 0.0)
        } else {
            (i32::from(day.is_none() && other_year > 0), (y - target).abs())
        }
    };
    let nearest = (0..info.t()).min_by(|&i, &j| far(i).0.cmp(&far(j).0).then(far(i).1.total_cmp(&far(j).1)));
    nearest.ok_or_else(|| "date: the series has no dates".into())
}

/// Rasters as maps to count: band 1 of each, or every band of one file (a band a date).
fn map_sources(maps: &[String]) -> R<Vec<janus_zeit::areas::AreaSource>> {
    use gdal::Metadata;
    use janus_zeit::areas::AreaSource;
    let first = gdal::Dataset::open(&maps[0]).map_err(|e| format!("{}: {e}", maps[0]))?;
    Ok(if maps.len() == 1 && first.raster_count() > 1 {
        (1..=first.raster_count())
            .map(|b| {
                let label = first
                    .rasterband(b)
                    .map(|r| r.description().unwrap_or_default())
                    .ok()
                    .filter(|d| !d.is_empty())
                    .unwrap_or_else(|| format!("band {b}"));
                AreaSource { path: maps[0].clone(), band: b, label }
            })
            .collect()
    } else {
        maps.iter()
            .map(|m| AreaSource { path: m.clone(), band: 1, label: janus_cube::inputs::display_name(m) })
            .collect()
    })
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default()
}

/// A file in the call's results folder unless `dst` names one.
fn dst_of(a: &Value, tool: &str, name: &str) -> R<PathBuf> {
    let p = match a["dst"].as_str() {
        Some(d) => PathBuf::from(d),
        None => out_dir(a, tool)?.join(name),
    };
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    Ok(p)
}

impl Server {
    /// A Zeit tool on maps (agreement...): the maps as its layers parameter, on the first's grid.
    fn run_on_maps(&self, tool: &'static janus_zeit::Tool, a: &Value, c: &Call) -> R<ToolRun> {
        let maps = strings(&a["maps"]);
        if maps.len() < 2 {
            return Err(format!("{} runs on two maps or more: give them as maps", tool.name));
        }
        let lp = tool.params.iter().find(|p| p.kind == "layers").ok_or("no maps parameter")?;
        let mut params: BTreeMap<String, Value> = a["params"]
            .as_object()
            .map(|o| o.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
            .unwrap_or_default();
        params.insert(
            lp.id.clone(),
            json!(
                maps.iter()
                    .map(|m| json!({ "path": m, "name": janus_cube::inputs::display_name(m) }))
                    .collect::<Vec<_>>()
            ),
        );
        let dir = out_dir(a, &tool.id)?;
        let spec = janus_zeit::job::JobSpec {
            tool: tool.id.clone(),
            params,
            output_dir: dir.to_string_lossy().into_owned(),
            threads: Some(self.threads as i64),
            ..Default::default()
        };
        let result = janus_zeit::job::run_job(&spec, &|f, m| c.progress(f, m), &c.stop)?;
        Ok(ToolRun { tool, result, folder: dir })
    }

    /// A tool on a folder (Level 1C to surface reflectance): `params.input` is the folder (a .SAFE, or one of them), the
    /// scenes go one at a time to `output_dir/<product>/`.
    fn run_on_folder(&self, tool: &'static janus_zeit::Tool, a: &Value, c: &Call) -> R<ToolRun> {
        let mut params: BTreeMap<String, Value> = a["params"]
            .as_object()
            .map(|o| o.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
            .unwrap_or_default();
        if let Some(bad) = params.keys().find(|k| !tool.params.iter().any(|p| &p.id == *k)) {
            return Err(format!("{} has no parameter {bad:?} (describe_tool)", tool.name));
        }
        if let Some(input) = a["input"].as_str() {
            params.entry("input".into()).or_insert_with(|| json!(input));
        }
        let dir = out_dir(a, &tool.id)?;
        let spec = janus_zeit::job::JobSpec {
            tool: tool.id.clone(),
            params,
            output_dir: dir.to_string_lossy().into_owned(),
            threads: Some(self.threads as i64),
            ..Default::default()
        };
        let _ = std::fs::write(dir.join("job.json"), serde_json::to_string_pretty(&spec).unwrap_or_default());
        let result = janus_zeit::job::run_job(&spec, &|f, m| c.progress(f, m), &c.stop)?;
        Ok(ToolRun { tool, result, folder: dir })
    }

    fn polygonize(&self, a: &Value, c: &Call) -> R<Value> {
        let src = a["src"].as_str().ok_or("src: a raster")?;
        let stem = Path::new(src).file_stem().map_or("polygons".into(), |s| s.to_string_lossy().into_owned());
        let dst = dst_of(a, "polygonize", &format!("{stem}.gpkg"))?;
        let opts = janus_zeit::polygonize::PolyOptions {
            band: a["band"].as_u64().unwrap_or(1).max(1) as usize,
            eight: a["eight"].as_bool().unwrap_or(false),
            min_area_ha: a["min_area_ha"].as_f64().unwrap_or(0.0),
            simplify_m: a["simplify_m"].as_f64().unwrap_or(0.0),
            years: a["years"].as_bool().unwrap_or(false),
            layer: janus_cube::stac_vrt::sanitize(&stem),
            ..Default::default()
        };
        let r = janus_zeit::polygonize::polygonize(src, &opts, &dst, &|f, m| c.progress(f, m), &c.stop)?;
        Ok(json!({
            "file": dst,
            "polygons": r.polygons,
            "area_ha": (r.area_ha * 100.0).round() / 100.0,
            "patches_dropped": r.dropped,
        }))
    }

    fn rasterize(&self, a: &Value, c: &Call) -> R<Value> {
        use janus_zeit::rasterize::{Burn, RasterizeOptions, rasterize};
        let vector = a["vector"].as_str().ok_or("vector: a vector file")?;
        // the grid: a raster's, else a series'
        let grid = match a["like"].as_str().map(gdal::Dataset::open) {
            Some(Ok(ds)) if ds.raster_count() > 0 => {
                let (w, h) = ds.raster_size();
                janus_zeit::warp::Grid {
                    wkt: ds.projection(),
                    gt: ds.geo_transform().map_err(|e| e.to_string())?,
                    w,
                    h,
                }
            }
            _ => {
                let info = self.series(&a["like"])?;
                janus_zeit::warp::Grid { wkt: info.crs_wkt.clone(), gt: gt_of(&info), w: info.width, h: info.height }
            }
        };
        let burn = match a["burn"].as_str().unwrap_or("one") {
            "one" => Burn::One,
            "index" => Burn::Index,
            f => Burn::Attribute(f.to_string()),
        };
        let stem = Path::new(vector).file_stem().map_or("rasterized".into(), |s| s.to_string_lossy().into_owned());
        let dst = dst_of(a, "rasterize", &format!("{stem}.tif"))?;
        let opts = RasterizeOptions {
            layer: a["layer"].as_str().unwrap_or("").into(),
            burn,
            all_touched: a["all_touched"].as_bool().unwrap_or(false),
            grid,
        };
        let r = rasterize(vector, &opts, &dst, &|f, m| c.progress(f, m), &c.stop)?;
        Ok(json!({
            "file": dst,
            "kind": r.kind,
            "burned": r.burned,
            "features": r.features,
            "classes": r.classes.iter().map(|(v, t)| json!({ "value": v, "class": t })).collect::<Vec<_>>(),
        }))
    }

    fn speckle(&self, a: &Value, c: &Call) -> R<Value> {
        use janus_zeit::speckle::{Filter, SpeckleOptions, speckle};
        let t0 = Instant::now();
        let info = self.series(&a["series"])?;
        let f = a["filter"].as_str().unwrap_or("quegan").to_lowercase();
        let filter = match f.split_once(':') {
            Some(("lee", l)) => Filter::Lee { looks: l.parse().map_err(|_| format!("filter: {f}"))? },
            _ if f == "lee" => Filter::Lee { looks: 4.4 },
            _ if f == "quegan" => Filter::Quegan,
            _ => return Err(format!("filter: quegan, lee or lee:LOOKS, not {f:?}")),
        };
        let dir = out_dir(a, "speckle")?;
        let opts = SpeckleOptions {
            filter,
            size: a["size"].as_u64().unwrap_or(7).clamp(3, 51) as usize,
            window: Some(window_of(&info, a)?),
            stem: janus_cube::stac_vrt::sanitize(&series_stem(&info)),
            threads: self.threads,
        };
        let files = speckle(&info, &opts, &dir, &|f, m| c.progress(f, m), &c.stop)?;
        Ok(json!({
            "files": files,
            "folder": dir,
            "seconds": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
            "note": "the folder opens in Janus (describe_series) as the filtered series",
        }))
    }

    fn harmonize(&self, a: &Value, c: &Call) -> R<Value> {
        use janus_zeit::harmonize::{EtmLines, HarmonizeOptions, harmonize, sensor_of, source};
        let t0 = Instant::now();
        let sensor = |k: &str| -> R<Option<janus_zeit::harmonize::Sensor>> {
            match a[k].as_str().filter(|s| !s.is_empty()) {
                None => Ok(None),
                Some(s) => sensor_of(s).map(Some).ok_or_else(|| format!("{k}: no sensor known as {s:?}")),
            }
        };
        let info = self.series(&a["series"])?;
        let mut sources = vec![source(&info, sensor("sensor")?)?];
        if !a["join"].is_null() {
            sources.push(source(&self.series(&a["join"])?, sensor("join_sensor")?)?);
        }
        let etm = match a["etm"].as_str().unwrap_or("none").to_lowercase().as_str() {
            "none" | "" => None,
            "rma" => Some(EtmLines::Rma),
            "ols" => Some(EtmLines::Ols),
            e => return Err(format!("etm: none, rma or ols, not {e:?}")),
        };
        let dir = out_dir(a, "harmonize")?;
        let opts = HarmonizeOptions {
            etm,
            window: Some(window_of(&info, a)?),
            stem: janus_cube::stac_vrt::sanitize(&series_stem(&info)),
            threads: self.threads,
        };
        let h = harmonize(&sources, &opts, &dir, &|f, m| c.progress(f, m), &c.stop)?;
        Ok(json!({
            "files": h.files,
            "bands": h.bands,
            "notes": h.notes,
            "folder": dir,
            "seconds": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
            "note": "the folder opens in Janus (describe_series) as the harmonized series",
        }))
    }

    fn areas(&self, a: &Value, c: &Call) -> R<Value> {
        use janus_zeit::areas::{AreaOptions, areas};
        let maps = strings(&a["maps"]);
        if maps.is_empty() {
            return Err("maps: one raster or more".into());
        }
        let sources = map_sources(&maps)?;
        let window = a["window"]
            .as_array()
            .map(|v| v.iter().filter_map(Value::as_u64).map(|x| x as usize).collect::<Vec<_>>())
            .filter(|v| v.len() == 4)
            .map(|v| [v[0], v[1], v[2], v[3]]);
        let opts = AreaOptions { window, floor: a["floor"].as_bool().unwrap_or(false), threads: self.threads };
        let t = areas(&sources, &opts, &|f, m| c.progress(f, m), &c.stop)?;
        let dir = out_dir(a, "areas")?;
        let csv = dir.join("areas.csv");
        std::fs::write(&csv, t.csv(&|v| v.to_string())).map_err(|e| format!("{}: {e}", csv.display()))?;
        let maps: Vec<Value> = t
            .labels
            .iter()
            .enumerate()
            .take(200)
            .map(|(s, label)| {
                let total = t.total(s);
                let values: Vec<Value> = t
                    .values
                    .iter()
                    .enumerate()
                    .filter(|(k, _)| t.pixels[s][*k] > 0)
                    .map(|(k, v)| {
                        json!({
                            "value": v,
                            "pixels": t.pixels[s][k],
                            "hectares": (t.m2[s][k] / 1e4 * 100.0).round() / 100.0,
                            "percent": if total > 0.0 { (1e4 * t.m2[s][k] / total).round() / 100.0 } else { 0.0 },
                        })
                    })
                    .collect();
                json!({ "map": label, "values": values })
            })
            .collect();
        Ok(json!({ "csv": csv, "maps": maps, "note": t.note }))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A series of 3 dates of 4 x 3 pixels (value = date * 10 + col), UTM 20S.
    fn series(dir: &Path) -> String {
        let drv = gdal::DriverManager::get_driver_by_name("GTiff").unwrap();
        let mut srs = SpatialRef::from_epsg(32720).unwrap();
        srs.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);
        for (k, day) in ["2020-01-15", "2020-02-15", "2020-03-15"].iter().enumerate() {
            let p = dir.join(format!("{day}.tif"));
            let mut d = drv.create_with_band_type::<f32, _>(&p, 4, 3, 1).unwrap();
            d.set_geo_transform(&[500000.0, 10.0, 0.0, 9000000.0, 0.0, -10.0]).unwrap();
            d.set_spatial_ref(&srs).unwrap();
            let v: Vec<f32> = (0..12).map(|i| (k * 10 + i % 4) as f32).collect();
            let mut b = d.rasterband(1).unwrap();
            b.write((0, 0), (4, 3), &mut gdal::raster::Buffer::new((4, 3), v)).unwrap();
        }
        dir.to_string_lossy().into_owned()
    }

    /// GDAL's data, plugins and drivers set once: the tests run on threads at once, and two setting them
    /// together crashed (STATUS_ACCESS_VIOLATION)
    pub(crate) fn setup() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            crate::configure_data();
            gdal::DriverManager::register_all();
        });
    }

    fn quiet() -> Call {
        Call::new(Told::Nobody, Arc::default())
    }

    #[test]
    fn speaks_the_protocol() {
        let s = Server { threads: 2, ..Default::default() };
        let init = s
            .answer(&json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": { "protocolVersion": "2025-06-18" } }))
            .unwrap();
        assert_eq!(init["result"]["protocolVersion"], "2025-06-18");
        assert_eq!(init["result"]["serverInfo"]["name"], "janus");
        // a notification is not answered; an unknown method is an error
        assert!(s.answer(&json!({ "jsonrpc": "2.0", "method": "notifications/initialized" })).is_none());
        assert_eq!(s.answer(&json!({ "jsonrpc": "2.0", "id": 2, "method": "nope" })).unwrap()["error"]["code"], -32601);
        let tools = catalogue();
        let mut names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), tools.len());
        for t in &tools {
            assert_eq!(t["inputSchema"]["type"], "object", "{}", t["name"]);
            for r in t["inputSchema"]["required"].as_array().unwrap() {
                assert!(t["inputSchema"]["properties"].get(r.as_str().unwrap()).is_some(), "{}: {r}", t["name"]);
            }
        }
        // every tool answers (an error for missing arguments, not a panic)
        let c = quiet();
        for n in names {
            let _ = s.call(&json!({ "name": n, "arguments": {} }), &c);
        }
    }

    #[test]
    fn reads_and_computes_a_series() {
        // PROJ's data, as Janus finds it
        setup();
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("janus-mcp-test-{stamp}"));
        std::fs::create_dir_all(&dir).unwrap();
        let path = series(&dir);
        let s = Server { threads: 2, ..Default::default() };
        let c = quiet();
        let d = s.describe_series(&json!({ "series": path })).unwrap();
        assert_eq!((d["width"].as_u64(), d["height"].as_u64(), d["dates"].as_u64()), (Some(4), Some(3), Some(3)));
        assert_eq!(d["first_date"], "2020-01-15");
        // a pixel by its col and row, and by its coordinates (col 2, row 1's centre)
        let p = s
            .pixel_series(
                &json!({ "series": path, "places": [{ "col": 3, "row": 0 }, { "x": 500025.0, "y": 8999985.0 }] }),
            )
            .unwrap();
        let v = |i: usize| {
            p["places"][i].as_object().unwrap().iter().find(|(k, _)| *k != "col" && *k != "row").unwrap().1.clone()
        };
        assert_eq!(v(0), json!([3.0, 13.0, 23.0]));
        assert_eq!(v(1), json!([2.0, 12.0, 22.0]));
        assert!(s.pixel_series(&json!({ "series": path, "places": [{ "col": 9, "row": 0 }] })).is_err());
        // the mean of a neighbourhood (date * 10 + col): 3 x 3 around col 1, row 1 is cols 0 to 2; at the corner
        // (col 3, row 0) cols 2 and 3, rows 0 and 1
        let m = s
            .pixel_series(
                &json!({ "series": path, "window": 3, "places": [{ "col": 1, "row": 1 }, { "col": 3, "row": 0 }] }),
            )
            .unwrap();
        let w = |i: usize| {
            m["places"][i].as_object().unwrap().iter().find(|(k, _)| *k != "col" && *k != "row").unwrap().1.clone()
        };
        assert_eq!(m["window"], 3);
        assert_eq!(w(0), json!([1.0, 11.0, 21.0]));
        assert_eq!(w(1), json!([2.5, 12.5, 22.5]));
        assert!(s.pixel_series(&json!({ "series": path, "window": 4, "places": [{ "col": 1, "row": 1 }] })).is_err());
        let r = s.region_series(&json!({ "series": path, "window": [0, 0, 2, 3] })).unwrap();
        assert_eq!(r["dates"][1]["mean"], json!(10.5));
        assert_eq!(r["dates"][1]["valid"], 6);
        // the calculator: checked (an error's place), then written
        let bad = s.check_expression(&json!({ "text": "m = max(a", "layers": { "a": path } })).unwrap();
        assert_eq!((bad["ok"].as_bool(), bad["line"].as_u64()), (Some(false), Some(1)));
        let ok = s.check_expression(&json!({ "text": "m = max(a) - min(a)", "layers": { "a": path } })).unwrap();
        assert_eq!(ok["result"], "an image");
        let out = dir.join("calc");
        let w = s
            .calculate(&json!({ "text": "m = max(a) - min(a)", "layers": { "a": path }, "output_dir": out }), &c)
            .unwrap();
        let f = w["files"][0].as_str().unwrap();
        let ds = gdal::Dataset::open(f).unwrap();
        let px = ds.rasterband(1).unwrap().read_as::<f32>((0, 0), (4, 3), (4, 3), None).unwrap();
        assert!(px.data().iter().all(|&x| (x - 20.0).abs() < 1e-6), "{:?}", px.data());
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn temp(name: &str) -> PathBuf {
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("janus-mcp-{name}-{stamp}"));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn reads_vectors_and_their_series() {
        setup();
        let dir = temp("vectors");
        let path = series(&dir);
        // a point on col 3, row 0 and a polygon over cols 0 and 1 (every row), in the series' CRS (UTM 20S)
        let gj = dir.join("places.geojson");
        std::fs::write(
            &gj,
            r#"{"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::32720"}},
            "features": [
              {"type": "Feature", "properties": {"name": "east", "kind": "pin"}, "geometry": {"type": "Point", "coordinates": [500035.0, 8999995.0]}},
              {"type": "Feature", "properties": {"name": "west", "kind": "field"}, "geometry": {"type": "Polygon", "coordinates": [[[500000.0, 9000000.0], [500020.0, 9000000.0], [500020.0, 8999970.0], [500000.0, 8999970.0], [500000.0, 9000000.0]]]}}
            ]}"#,
        )
        .unwrap();
        let s = Server { threads: 2, ..Default::default() };
        let d = s.describe_vector(&json!({ "path": gj })).unwrap();
        let l = &d["layers"][0];
        assert_eq!(l["features"], 2);
        assert_eq!(l["epsg"], 32720);
        let fields: Vec<&str> = l["fields"].as_array().unwrap().iter().map(|f| f["name"].as_str().unwrap()).collect();
        assert_eq!(fields, ["name", "kind"]);
        assert_eq!(l["first_features"][1]["attributes"]["name"], "west");
        let ll = l["extent_lonlat"].as_array().unwrap();
        assert!((ll[0].as_f64().unwrap() + 63.0).abs() < 0.01, "{ll:?}");
        let c = quiet();
        let r = s
            .vector_series(
                &json!({ "series": path, "vector": gj, "id_field": "name", "output_dir": dir.join("out") }),
                &c,
            )
            .unwrap();
        assert_eq!(r["features"], 2);
        let csv = std::fs::read_to_string(r["csv"].as_str().unwrap()).unwrap();
        let rows: Vec<&str> = csv.lines().collect();
        assert_eq!(rows[0], "feature,id,date,value,pixels");
        assert_eq!(rows[1], "1,\"east\",2020-01-15,3,1");
        assert_eq!(rows[3], "1,\"east\",2020-03-15,23,1");
        // the polygon's mean of its 6 pixels (cols 0 and 1)
        assert_eq!(rows[5], "2,\"west\",2020-02-15,10.5,6");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn kmeans_named_by_the_samples() {
        setup();
        let dir = temp("kmeans");
        let path = series(&dir);
        let s = Server { threads: 2, ..Default::default() };
        let r = s
            .run_tool(
                &json!({
                    "tool": "kmeans", "series": path, "params": { "k": 2 },
                    "samples": [{ "col": 0, "row": 0, "class": "low" }, { "col": 0, "row": 2, "class": "low" }, { "col": 3, "row": 1, "class": "high" }],
                    "output_dir": dir.join("out"),
                }),
                &quiet(),
            )
            .unwrap();
        let cluster = r["outputs"].as_array().unwrap().iter().find(|o| o["unit"] == "class").unwrap();
        assert_eq!(cluster["classes"], json!(["low (cluster 1, 50%)", "high (cluster 2, 50%)"]));
        assert_eq!(cluster["class_samples"][0], json!({ "low": 2 }));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// ImproPhe over MCP: the series is the fine one (a file of three bands a date), `coarse` the series to sharpen.
    #[test]
    fn improphe_takes_the_coarse_series() {
        setup();
        let dir = temp("improphe");
        let drv = gdal::DriverManager::get_driver_by_name("GTiff").unwrap();
        let mut srs = SpatialRef::from_epsg(32720).unwrap();
        srs.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);
        let make = |sub: &str, days: &[&str], w: usize, res: f64, bands: usize| {
            let d = dir.join(sub);
            std::fs::create_dir_all(&d).unwrap();
            for (k, day) in days.iter().enumerate() {
                let mut ds = drv.create_with_band_type::<f32, _>(d.join(format!("{day}.tif")), w, w, bands).unwrap();
                ds.set_geo_transform(&[500000.0, res, 0.0, 9000000.0, 0.0, -res]).unwrap();
                ds.set_spatial_ref(&srs).unwrap();
                for b in 0..bands {
                    let v: Vec<f32> = (0..w * w)
                        .map(|i| 100.0 + 10.0 * ((i % w) / (w / 2)) as f32 + 3.0 * (b + k) as f32 + (i % 7) as f32)
                        .collect();
                    ds.rasterband(b + 1)
                        .unwrap()
                        .write((0, 0), (w, w), &mut gdal::raster::Buffer::new((w, w), v))
                        .unwrap();
                }
            }
            d.to_string_lossy().into_owned()
        };
        let fine = make("fine", &["2020-01-15", "2020-04-15", "2020-07-15", "2020-10-15"], 24, 10.0, 3);
        let coarse = make("coarse", &["2020-03-01", "2020-09-01"], 8, 30.0, 1);
        let s = Server { threads: 2, ..Default::default() };
        let args = |coarse: Value| {
            json!({
                "tool": "improphe", "series": fine, "coarse": coarse,
                "params": { "kernel_size": 40.0, "texture_size": 20.0 }, "output_dir": dir.join("out"),
            })
        };
        let e = s.run_tool(&args(Value::Null), &quiet()).unwrap_err();
        assert!(e.contains("needs `coarse`"), "{e}");
        let r = s.run_tool(&args(json!(coarse)), &quiet()).unwrap();
        let o = &r["outputs"][0];
        let ds = gdal::Dataset::open(o["path"].as_str().unwrap()).unwrap();
        // on the fine grid, a band for each of the coarse series' dates
        assert_eq!((ds.raster_size(), ds.raster_count()), ((24, 24), 2));
        assert_eq!(gdal::Metadata::description(&ds.rasterband(2).unwrap()).unwrap(), "2020-09-01");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Level 1C to surface reflectance over MCP, the checks that need no scene: the folder, the DEM and the parameters.
    #[test]
    fn level2_checks_its_input_before_running() {
        setup();
        let dir = temp("level2");
        let s = Server { threads: 2, ..Default::default() };
        let run = |mut a: Value| {
            a["output_dir"] = json!(dir.join("out"));
            s.run_tool(&a, &quiet()).unwrap_err()
        };
        assert!(run(json!({ "tool": "level2" })).contains("choose the folder"));
        assert!(run(json!({ "tool": "level2", "params": { "bogus": 1 } })).contains("no parameter"));
        let e = run(json!({ "tool": "level2", "input": dir, "params": {} }));
        assert!(e.contains("no .SAFE folder"), "{e}");
        // a folder named .SAFE that is not a product: said before anything runs
        let safe = dir.join("S2B_MSIL1C_20230728T132239_N0509_R038_T23LKC_20230728T150149.SAFE");
        std::fs::create_dir_all(&safe).unwrap();
        let e = run(json!({ "tool": "level2", "params": { "input": safe, "topography": false } }));
        assert!(e.contains("not a Sentinel-2 L1C .SAFE"), "{e}");
        // the topography needs a DEM
        let e = run(json!({ "tool": "level2", "params": { "input": safe } }));
        assert!(e.contains("digital elevation model"), "{e}");
        let listed = list_tools();
        let l2 = listed["tools"].as_array().unwrap().iter().find(|t| t["id"] == "level2").unwrap();
        assert!(l2["on"].as_str().unwrap().contains("folder"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The tool on the real scene of tile 23LKC (the JPEG 2000 product), ImproPhe merge, through run_tool: every GeoTIFF equal
    /// in every pixel to Zeit's own (`janus_ref/<scene>/level2_improphe`, made by tools/level2_run_fixtures.py). The data are
    /// outside the repositories (`JANUS_L2_DATA`, default `C:\Users\eduar\Documents\dev\data_force_l2_real`) and the run takes
    /// 18 GiB and minutes: by hand, with GDAL_DRIVER_PATH naming the JPEG 2000 plugin.
    ///
    /// ```text
    /// cargo test -j 8 --release -p janus-app level2_real_scene -- --ignored --nocapture --test-threads=1
    /// ```
    #[test]
    #[ignore]
    fn level2_real_scene_equals_zeit() {
        setup();
        let data = PathBuf::from(
            std::env::var("JANUS_L2_DATA")
                .unwrap_or_else(|_| r"C:\Users\eduar\Documents\dev\data_force_l2_real".into()),
        );
        let product = "S2B_MSIL1C_20230728T132239_N0509_R038_T23LKC_20230728T150149";
        let out = data.join("janus_out").join("tool");
        let _ = std::fs::remove_dir_all(&out);
        let s = Server { threads: 8, ..Default::default() };
        let t0 = Instant::now();
        let r = s
            .run_tool(
                &json!({
                    "tool": "level2",
                    "params": {
                        "input": data.join(format!("{product}.SAFE")),
                        "dem": data.join("cop_glo30_23LKC.tif"),
                        "merge": "improphe",
                    },
                    "output_dir": out,
                }),
                &quiet(),
            )
            .unwrap();
        println!("run_tool: {:.0} s: {}", t0.elapsed().as_secs_f64(), r["outputs"]);
        assert_eq!(r["outputs"].as_array().unwrap().len(), 2, "the surface reflectance and the QAI of one scene");
        let reference = data.join("janus_ref").join(format!("{product}.SAFE")).join("level2_improphe");
        let mut total = 0usize;
        for name in ["boa", "qai", "dst", "vzn", "hot", "aod", "wvp"] {
            let (got, want) = (out.join(product).join(format!("{name}.tif")), reference.join(format!("{name}.tif")));
            let (a, b) = (gdal::Dataset::open(&got).unwrap(), gdal::Dataset::open(&want).unwrap());
            assert_eq!((a.raster_size(), a.raster_count()), (b.raster_size(), b.raster_count()), "{name}");
            assert_eq!(a.geo_transform().unwrap(), b.geo_transform().unwrap(), "{name}");
            assert_eq!(
                a.spatial_ref().unwrap().to_wkt().unwrap(),
                b.spatial_ref().unwrap().to_wkt().unwrap(),
                "{name}"
            );
            let (mut differ, mut n) = (0usize, 0usize);
            for k in 1..=a.raster_count() {
                let (x, y) = (a.rasterband(k).unwrap(), b.rasterband(k).unwrap());
                assert_eq!(x.no_data_value(), y.no_data_value(), "{name} band {k}");
                assert_eq!(gdal::Metadata::description(&x).unwrap(), gdal::Metadata::description(&y).unwrap());
                let (p, q) = (x.read_band_as::<i16>().unwrap(), y.read_band_as::<i16>().unwrap());
                differ += p.data().iter().zip(q.data()).filter(|(u, v)| u != v).count();
                n += p.data().len();
            }
            println!("{name}: {n} values, {differ} differ");
            assert_eq!(differ, 0, "{name}");
            total += n;
        }
        println!("{total} values equal to Zeit's");
        let attrs = std::fs::read_to_string(out.join(product).join("attrs.json")).unwrap();
        let attrs: Value = serde_json::from_str(&attrs).unwrap();
        assert_eq!(attrs["merge"], "improphe");
        assert_eq!(attrs["sensor"], "SEN2B");
        assert!(attrs["provenance"].as_str().unwrap().contains("force-l2ps"));
    }

    /// A search and a series of Earth Search's Sentinel-2 over a small area (needs the network).
    #[test]
    #[ignore]
    fn stac_search_and_series() {
        setup();
        let s = Server { threads: 2, ..Default::default() };
        let c = quiet();
        let k = s.stac_catalogs(&json!({})).unwrap();
        assert!(k["catalogs"].as_array().unwrap().len() >= 3);
        let search = json!({
            "catalog": "earth-search", "collection": "sentinel-2-c1-l2a",
            "bbox_lonlat": [-62.9, -9.92, -62.89, -9.91], "start": "2024-07-01", "end": "2024-08-31", "max_cloud": 20,
        });
        let r = s.stac_search(&search, &c).unwrap();
        println!("{}", serde_json::to_string_pretty(&r["by_date"]).unwrap());
        assert!(r["items"].as_u64().unwrap() > 0);
        assert!(r["bands"].as_array().unwrap().iter().any(|b| b["key"] == "nir" && b["default"] == true));
        let dir = temp("stac");
        // in place: a VRT a date, the dates the search found
        let mut a = search.clone();
        a["bands"] = json!(["red", "nir", "scl"]);
        a["output_dir"] = json!(dir.join("open"));
        let r = s.stac_series(&a, &c).unwrap();
        let d = s.describe_series(&json!({ "series": r["series"] })).unwrap();
        assert_eq!(d["dates"], r["dates"]);
        assert_eq!(r["dates"].as_u64(), s.stac_search(&search, &c).unwrap()["dates"].as_u64());
        // a median of the dates: one file of the two reflectances (the quality band masks them)
        a["mode"] = json!("composite");
        a["composite"] = json!({ "method": "median" });
        a["output_dir"] = json!(dir.join("composite"));
        let r = s.stac_series(&a, &c).unwrap();
        println!("{}", serde_json::to_string_pretty(&r).unwrap());
        assert_eq!(r["dates"], 1);
        assert!(r["composite"]["one_period"].is_string());
        let f = gdal::Dataset::open(r["first_file"].as_str().unwrap()).unwrap();
        assert_eq!(f.raster_count(), 2);
        // the pattern names the composite alone (not its info/ and vrt/ beside it)
        let d = s.describe_series(&json!({ "series": r["series"] })).unwrap();
        println!("{}", serde_json::to_string_pretty(&d).unwrap());
        assert!(r["series"].as_str().unwrap().ends_with("composite_*.tif"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// 3 dates of 4 x 3 pixels with two bands: "Red" (value = date * 10 + col) and a quality band (named `qa_name`)
    /// of SCL codes: clear on the first date, then (clear, water, snow, cloud) by column.
    fn series_with_scl(dir: &Path, qa_name: &str) -> String {
        let drv = gdal::DriverManager::get_driver_by_name("GTiff").unwrap();
        let mut srs = SpatialRef::from_epsg(32720).unwrap();
        srs.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);
        for (k, day) in ["2020-01-15", "2020-02-15", "2020-03-15"].iter().enumerate() {
            let p = dir.join(format!("{day}.tif"));
            let mut d = drv.create_with_band_type::<f32, _>(&p, 4, 3, 2).unwrap();
            d.set_geo_transform(&[500000.0, 10.0, 0.0, 9000000.0, 0.0, -10.0]).unwrap();
            d.set_spatial_ref(&srs).unwrap();
            let v: Vec<f32> = (0..12).map(|i| (k * 10 + i % 4) as f32).collect();
            let q: Vec<f32> = (0..12).map(|i| if k == 0 { 4.0 } else { [4.0, 6.0, 11.0, 9.0][i % 4] }).collect();
            for (b, (name, data)) in [("Red", v), (qa_name, q)].into_iter().enumerate() {
                use gdal::Metadata;
                let mut rb = d.rasterband(b + 1).unwrap();
                rb.set_description(name).unwrap();
                rb.write((0, 0), (4, 3), &mut gdal::raster::Buffer::new((4, 3), data)).unwrap();
            }
        }
        dir.to_string_lossy().into_owned()
    }

    #[test]
    fn a_quality_band_masks_by_default_with_the_rule_from_its_name_or_given() {
        setup();
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("janus-mcp-qa-{stamp}"));
        let (named, plain) = (root.join("named"), root.join("plain"));
        std::fs::create_dir_all(&named).unwrap();
        std::fs::create_dir_all(&plain).unwrap();
        let (named, plain) = (series_with_scl(&named, "SCL"), series_with_scl(&plain, "Quality"));
        let s = Server { threads: 2, ..Default::default() };
        let at = |series: Value, col: i64| {
            let p = s.pixel_series(&json!({ "series": series, "places": [{ "col": col, "row": 0 }] })).unwrap();
            let v =
                p["places"][0].as_object().unwrap().iter().find(|(k, _)| *k != "col" && *k != "row").unwrap().1.clone();
            v.as_array().unwrap().iter().map(|x| x.as_f64()).collect::<Vec<_>>()
        };
        // the rule from the band's name: snow (col 2) and cloud (col 3) masked from the second date, water (col 1) kept
        let by_name = json!({ "path": named, "band": 1, "qa_band": 2 });
        assert_eq!(at(by_name.clone(), 1), [Some(1.0), Some(11.0), Some(21.0)]);
        assert_eq!(at(by_name.clone(), 2), [Some(2.0), None, None]);
        assert_eq!(at(by_name, 3), [Some(3.0), None, None]);
        // the classes chosen: only the cloud masks, or the water too, or nothing
        let cloud = json!({ "path": named, "band": 1, "qa_band": 2, "qa_mask": ["cloud"] });
        assert_eq!(
            (at(cloud.clone(), 2), at(cloud, 3)),
            (vec![Some(2.0), Some(12.0), Some(22.0)], vec![Some(3.0), None, None])
        );
        let water = json!({ "path": named, "band": 1, "qa_band": 2, "qa_mask": "cloud,shadow,cirrus,snow,water" });
        assert_eq!(at(water, 1), [Some(1.0), None, None]);
        let none = json!({ "path": named, "band": 1, "qa_band": 2, "qa_mask": "none" });
        assert_eq!(at(none, 3), [Some(3.0), Some(13.0), Some(23.0)]);
        assert!(s.pixel_series(&json!({ "series": { "path": named, "qa_band": 2, "qa_mask": ["fog"] }, "places": [{ "col": 0, "row": 0 }] })).is_err());
        // a band that says nothing about its rule: an error asking for qa_rule, or the rule given
        let e = s.describe_series(&json!({ "series": { "path": plain, "band": 1, "qa_band": 2 } })).unwrap_err();
        assert!(e.contains("qa_rule"), "{e}");
        let given = json!({ "path": plain, "band": 1, "qa_band": 2, "qa_rule": "scl" });
        assert_eq!(at(given, 2), [Some(2.0), None, None]);
        let e =
            s.describe_series(&json!({ "series": { "path": plain, "qa_band": 2, "qa_rule": "magic" } })).unwrap_err();
        assert!(e.contains("qa_rule"), "{e}");
        let _ = std::fs::remove_dir_all(&root);
    }
}
