//! `janus tools`, `janus run <job.json>` and `janus open <request.json>`: Zeit's tools and Janus's own operations
//! without a window, for another program (a QGIS plugin, a script). `tools --json` is the catalogue, one JSON object;
//! `run` takes a job (the
//! arguments of the MCP server's `run_tool`, mcp.rs, which runs it, or an operation's parameters, operations.rs) and
//! tells how it goes as JSON lines: start, progress, an output each, an operation's answer, then done, or error (and
//! the exit code 1). `janus open` shows a request's files in the window of Janus already open, else in a new one
//! (inbox.rs), and ends with done, saying which, or error. `janus qgis` puts the QGIS plugin into the user's profiles,
//! takes it out or checks it (qgis_plugin.rs), in plain sentences.

use std::collections::BTreeMap;
use std::io::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use janus_zeit::{CATEGORIES, manifest};
use serde_json::{Value, json};

use crate::mcp::{Call, Server, operations};
use crate::qgis_plugin::{self, Place, Removed, State};

/// The version of what `tools` and `run` say: raised when a program reading them would have to change.
const PROTOCOL: u32 = 1;

/// The colours of each continuous colormap in the catalogue.
const COLOURS: usize = 33;

const RUN_USAGE: &str = "janus run job.json [--threads N]";
const OPEN_USAGE: &str = "janus open request.json";
/// How long `open` waits for the window already open to take its request.
const OPEN_WAIT: Duration = Duration::from_secs(8);
const QGIS_USAGE: &str = "usage: janus qgis [status | install | remove [--of-this-janus]]";

/// Where the answers go: the standard output, or a test's buffer.
type Sink = Arc<Mutex<Box<dyn Write + Send>>>;

/// A line of the answer, flushed at once.
fn emit(to: &Sink, line: &str) {
    let mut o = to.lock().unwrap_or_else(|e| e.into_inner());
    let _ = writeln!(o, "{line}");
    let _ = o.flush();
}

fn fail(to: &Sink, message: &str) -> i32 {
    emit(to, &json!({ "event": "error", "message": message }).to_string());
    1
}

/// The command `args` name ("tools", "run", "open" or "qgis" first: cli_command.rs); the exit code.
pub fn main(args: &[String]) -> i32 {
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let out: Sink = Arc::new(Mutex::new(Box::new(std::io::stdout())));
    match args.split_first() {
        Some((c, rest)) if c == "tools" => tools(rest, cores, &out),
        Some((c, rest)) if c == "qgis" => qgis(rest, &Place::here(), &out),
        Some((c, rest)) if c == "open" => open(rest, &out),
        Some((_, rest)) => run(rest, cores, &out, &limit_threads),
        None => 1,
    }
}

/// Three quarters of the cores, one at least.
fn default_threads(cores: usize) -> usize {
    (cores * 3 / 4).max(1)
}

/// A run's threads: `--threads`, else the job's "threads", else the default; from 1 to the cores.
fn threads_of(flag: Option<i64>, job: Option<i64>, cores: usize) -> usize {
    flag.or(job).unwrap_or(default_threads(cores) as i64).clamp(1, cores as i64) as usize
}

/// The process held to `threads`, as `mcp::serve`: the global pool and the calculator's reads. GDAL's own threads
/// (a VRT's sources, a JPEG 2000 decoder: every core unless said) are one a reader, as the job's readers are many.
fn limit_threads(threads: usize) {
    let _ = janus_gdal::thread::pool().num_threads(threads).build_global();
    janus_cube::calc::eval::set_threads(threads.min(8));
    let _ = gdal::config::set_config_option("GDAL_NUM_THREADS", "1");
    crate::crash::set_threads(threads);
}

/// Zeit's tools as the manifest has them, and every colormap of Janus: its kind, and its colours (a continuous one's
/// COLOURS equally spaced, a qualitative one's own).
fn catalogue(cores: usize) -> Value {
    let colormaps: BTreeMap<&str, Value> = janus_gpu::colormaps::all()
        .iter()
        .map(|cm| {
            let hex = |[r, g, b, _]: [u8; 4]| format!("#{r:02x}{g:02x}{b:02x}");
            let colours: Vec<String> = if cm.qualitative {
                cm.keys().map(hex).collect()
            } else {
                let lut = cm.lut();
                // equally spaced over the 256, the first and the last included
                (0..COLOURS).map(|k| hex(lut[(k * 255 + (COLOURS - 1) / 2) / (COLOURS - 1)])).collect()
            };
            (cm.name, json!({ "kind": cm.kind().name(), "colours": colours }))
        })
        .collect();
    json!({
        "janus": env!("CARGO_PKG_VERSION"),
        "protocol": PROTOCOL,
        "cores": cores,
        "default_threads": default_threads(cores),
        "categories": CATEGORIES,
        "tools": manifest().tools,
        "operations": operations::all(),
        "colormaps": colormaps,
    })
}

fn tools(args: &[String], cores: usize, out: &Sink) -> i32 {
    match args {
        [] => {
            for t in &manifest().tools {
                emit(out, &format!("{:<24} {:<40} {}", t.id, t.name, t.category));
            }
            for o in operations::all() {
                let [id, name, category] = ["id", "name", "category"].map(|k| o[k].as_str().unwrap_or_default());
                emit(out, &format!("{id:<24} {name:<40} {category}"));
            }
            0
        }
        [a] if a == "--json" => {
            emit(out, &catalogue(cores).to_string());
            0
        }
        _ => fail(out, "janus tools takes only --json"),
    }
}

/// `open`: the request's files shown in Janus, the window already open or a new one.
fn open(args: &[String], out: &Sink) -> i32 {
    let shown = request_of(args).and_then(|req| {
        crate::platform::allow_foreground();
        crate::inbox::hand_over(&crate::inbox::dir(), &req, OPEN_WAIT, &|| {
            let exe = std::env::current_exe().map_err(|e| e.to_string())?;
            crate::platform::start_window(&exe).map_err(|e| format!("could not start {}: {e}", exe.display()))
        })
    });
    match shown {
        Ok(which) => {
            emit(out, &json!({ "event": "done", "in": which }).to_string());
            0
        }
        Err(e) => fail(out, &e),
    }
}

/// The request of `open`'s file, checked, its local files by their absolute paths (the window that opens them may
/// have another current folder).
fn request_of(args: &[String]) -> Result<Value, String> {
    let [file] = args else { return Err(format!("open takes the request's file ({OPEN_USAGE})")) };
    let text = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
    let mut req: Value =
        serde_json::from_str(text.trim_start_matches('\u{feff}')).map_err(|e| format!("{file}: not JSON: {e}"))?;
    let wrong = || format!("{file}: paths is a list of files or folders, or of lists of the files of one series");
    let paths = req.get_mut("paths").and_then(Value::as_array_mut).filter(|p| !p.is_empty()).ok_or_else(wrong)?;
    for entry in paths {
        let files = match entry {
            Value::Array(a) if !a.is_empty() => a.as_mut_slice(),
            Value::Array(_) => return Err(wrong()),
            one => std::slice::from_mut(one),
        };
        for f in files {
            let path = f.as_str().filter(|p| !p.is_empty()).ok_or_else(wrong)?;
            // what is no file here stays as given: /vsi..., NETCDF:"...", URLs, wildcards
            if Path::new(path).exists() {
                let full = std::path::absolute(path).map_err(|e| format!("{path}: {e}"))?;
                *f = json!(full.to_string_lossy());
            }
        }
    }
    Ok(req)
}

/// `qgis`: the plugin in the profiles of `place`, a sentence each; the exit code.
fn qgis(args: &[String], place: &Place, out: &Sink) -> i32 {
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args[..] {
        [] | ["status"] => {
            let checks = qgis_plugin::status(place);
            for c in &checks {
                emit(out, &format!("{}: {}", c.what, c.why));
            }
            if checks.iter().any(|c| c.repair) {
                emit(out, "\"jn qgis install\" puts this right.");
            }
            i32::from(checks.iter().any(|c| c.state == State::Wrong))
        }
        ["install"] => qgis_install(place, out),
        ["remove"] => qgis_remove(place, None, out),
        ["remove", "--of-this-janus"] => qgis_remove(place, Some(&place.program), out),
        _ => {
            emit(out, QGIS_USAGE);
            1
        }
    }
}

fn qgis_install(place: &Place, out: &Sink) -> i32 {
    if let Some(why) = qgis_plugin::cannot_install(place) {
        emit(out, &why);
        return 1;
    }
    let profiles = place.profiles();
    if profiles.is_empty() {
        emit(out, "No profile of QGIS 3 or 4 was found: open QGIS once, then run this again.");
        return 1;
    }
    let mut failed = 0;
    for p in &profiles {
        match p.install(&place.program) {
            Ok(()) => emit(out, &format!("{}: the plugin is in.", p.title())),
            Err(e) => {
                failed += 1;
                emit(out, &format!("{}: {e}", p.title()));
            }
        }
    }
    if failed < profiles.len() {
        emit(out, qgis_plugin::ENABLE);
    }
    i32::from(failed > 0)
}

fn qgis_remove(place: &Place, of: Option<&std::path::Path>, out: &Sink) -> i32 {
    let profiles = place.profiles();
    if profiles.is_empty() {
        emit(out, "No profile of QGIS 3 or 4 was found: nothing to remove.");
    }
    let mut code = 0;
    for p in &profiles {
        let said = match p.uninstall(of) {
            Ok(Removed::Taken) => "the plugin was taken out.".into(),
            Ok(Removed::Absent) => "there was no plugin.".into(),
            Ok(Removed::Left(why)) => why,
            Err(e) => {
                code = 1;
                e
            }
        };
        emit(out, &format!("{}: {said}", p.title()));
    }
    code
}

/// `run`: the job's events on `out`; `prepare` holds the process to the run's threads.
fn run(args: &[String], cores: usize, out: &Sink, prepare: &dyn Fn(usize)) -> i32 {
    let r = catch_unwind(AssertUnwindSafe(|| run_job(args, cores, out, prepare))).unwrap_or_else(|p| {
        let why = p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned());
        Err(format!("the tool failed (a panic: {}): please report it", why.unwrap_or_default()))
    });
    match r {
        Ok(()) => 0,
        Err(e) => fail(out, &e),
    }
}

fn run_job(args: &[String], cores: usize, out: &Sink, prepare: &dyn Fn(usize)) -> Result<(), String> {
    let t0 = Instant::now();
    let (mut file, mut flag) = (None, None);
    let mut args = args.iter();
    while let Some(a) = args.next() {
        if a == "--threads" {
            let n = args.next().and_then(|v| v.parse::<i64>().ok());
            flag = Some(n.ok_or("--threads needs a number")?);
        } else if a.starts_with("--") || file.is_some() {
            return Err(format!("unknown argument {a:?} ({RUN_USAGE})"));
        } else {
            file = Some(a);
        }
    }
    let file = file.ok_or(format!("the job's file is missing ({RUN_USAGE})"))?;
    let text = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
    // a byte order mark, as Windows' editors write
    let mut job: Value =
        serde_json::from_str(text.trim_start_matches('\u{feff}')).map_err(|e| format!("{file}: not JSON: {e}"))?;
    if !job.is_object() {
        return Err(format!("{file}: the job is a JSON object"));
    }
    let id = job["tool"].as_str().ok_or("the job needs tool: a tool's id (janus tools)")?.to_string();
    let id = id.as_str();
    let (tool, operation) = (manifest().tool(id), operations::find(id));
    let name = tool
        .map(|t| t.name.as_str())
        .or_else(|| operation.and_then(|o| o["name"].as_str()))
        .ok_or_else(|| format!("no tool {id:?} (janus tools)"))?;
    let dir = job["output_dir"]
        .as_str()
        .filter(|d| !d.is_empty())
        .ok_or("the job needs output_dir: the folder of the results")?;
    // the outputs' paths absolute, whatever the job says
    let dir = std::path::absolute(dir).map_err(|e| format!("{dir}: {e}"))?;
    job["output_dir"] = json!(dir.to_string_lossy());
    let asked = match &job["threads"] {
        Value::Null => None,
        v => Some(v.as_i64().ok_or("threads: a number")?),
    };
    let threads = threads_of(flag, asked, cores);
    prepare(threads);
    emit(out, &json!({ "event": "start", "tool": id, "name": name, "threads": threads, "cores": cores }).to_string());
    let told = out.clone();
    let call = Call::events(move |share, text| {
        let share = (share * 1000.0).round() / 1000.0;
        emit(&told, &json!({ "event": "progress", "share": share, "text": text }).to_string());
    });
    let server = Server::new(threads);
    let seconds = || (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0;
    if let Some(op) = operation {
        let (outputs, mut result) = server.run_operation(op, &job, &call)?;
        for mut event in outputs {
            event["event"] = json!("output");
            emit(out, &event.to_string());
        }
        // what went badly without failing, told on its own
        let warnings = result.as_object_mut().and_then(|r| r.remove("warnings"));
        for message in warnings.iter().filter_map(Value::as_array).flatten() {
            emit(out, &json!({ "event": "warning", "message": message }).to_string());
        }
        emit(out, &json!({ "event": "result", "value": result }).to_string());
        let done = json!({ "event": "done", "folder": dir, "window": result["window"], "seconds": seconds() });
        emit(out, &done.to_string());
        return Ok(());
    }
    let done = server.run_zeit(&job, &call)?;
    for o in &done.result.outputs {
        let mut event = json!({
            "event": "output",
            "id": o["id"],
            "name": o["name"].as_str().or(o["id"].as_str()),
            "path": o["path"],
        });
        for key in ["unit", "colormap", "classes", "range", "series", "vector", "hidden"] {
            if let Some(v) = o.get(key).filter(|v| !v.is_null()) {
                event[key] = v.clone();
            }
        }
        emit(out, &event.to_string());
        if let Some(w) = o["warning"].as_str() {
            emit(out, &json!({ "event": "warning", "message": w }).to_string());
        }
    }
    emit(
        out,
        &json!({ "event": "done", "folder": done.folder, "window": done.result.window, "seconds": seconds() })
            .to_string(),
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::*;
    use crate::cli_command::is_command;
    use crate::mcp::tests::setup;

    struct Buffer(Arc<Mutex<Vec<u8>>>);

    impl Write for Buffer {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(b);
            Ok(b.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// The exit code and the lines of a command run on 8 cores, the process's threads left alone.
    fn answer(command: &str, args: &[&str]) -> (i32, Vec<String>) {
        let bytes = Arc::new(Mutex::new(Vec::new()));
        let out: Sink = Arc::new(Mutex::new(Box::new(Buffer(bytes.clone()))));
        let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
        let code = match command {
            "tools" => tools(&args, 8, &out),
            _ => run(&args, 8, &out, &|_| {}),
        };
        let text = String::from_utf8(bytes.lock().unwrap().clone()).unwrap();
        (code, text.lines().map(String::from).collect())
    }

    fn events(lines: &[String]) -> Vec<Value> {
        lines.iter().map(|l| serde_json::from_str(l).unwrap()).collect()
    }

    fn temp(name: &str) -> PathBuf {
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("janus-cli-{name}-{stamp}"));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// An annual series of 12 years of 4 x 3 pixels: an index near 0.8, down to 0.3 from 2016 on, recovering.
    fn annual(dir: &Path) -> String {
        let series = dir.join("series");
        std::fs::create_dir_all(&series).unwrap();
        let drv = gdal::DriverManager::get_driver_by_name("GTiff").unwrap();
        let mut srs = gdal::spatial_ref::SpatialRef::from_epsg(32720).unwrap();
        srs.set_axis_mapping_strategy(gdal::spatial_ref::AxisMappingStrategy::TraditionalGisOrder);
        for k in 0..12 {
            let p = series.join(format!("{}-07-01.tif", 2010 + k));
            let mut d = drv.create_with_band_type::<f32, _>(&p, 4, 3, 1).unwrap();
            d.set_geo_transform(&[500000.0, 30.0, 0.0, 9000000.0, 0.0, -30.0]).unwrap();
            d.set_spatial_ref(&srs).unwrap();
            let base = if k < 6 { 0.8 } else { 0.3 + 0.03 * (k - 6) as f32 };
            let v: Vec<f32> = (0..12).map(|i| base + 0.002 * ((i + k) % 3) as f32).collect();
            let mut b = d.rasterband(1).unwrap();
            b.write((0, 0), (4, 3), &mut gdal::raster::Buffer::new((4, 3), v)).unwrap();
        }
        series.to_string_lossy().into_owned()
    }

    fn job_file(dir: &Path, name: &str, job: &Value) -> String {
        let p = dir.join(name);
        std::fs::write(&p, job.to_string()).unwrap();
        p.to_string_lossy().into_owned()
    }

    #[test]
    fn the_catalogue_has_every_tool_and_colormap() {
        let (code, lines) = answer("tools", &["--json"]);
        assert_eq!((code, lines.len()), (0, 1));
        let c: Value = serde_json::from_str(&lines[0]).unwrap();
        assert_eq!((c["protocol"].as_u64(), c["cores"].as_u64()), (Some(1), Some(8)));
        assert_eq!(c["default_threads"], 6);
        assert_eq!(c["categories"], json!(CATEGORIES));
        assert_eq!(c["tools"], serde_json::to_value(&manifest().tools).unwrap());
        for t in &manifest().tools {
            for o in &t.outputs {
                let Some(name) = o.colormap.as_deref() else { continue };
                assert!(c["colormaps"][name].is_object(), "{}: Janus has no colormap {name}", t.id);
            }
        }
        let maps = c["colormaps"].as_object().unwrap();
        assert_eq!(maps.len(), janus_gpu::colormaps::all().len());
        for (name, m) in maps {
            let n = m["colours"].as_array().unwrap().len();
            match m["kind"].as_str().unwrap() {
                "sequential" | "diverging" | "cyclic" => assert_eq!(n, COLOURS, "{name}"),
                "qualitative" | "classes" => assert!(n >= 2, "{name}"),
                kind => panic!("{name}: {kind}"),
            }
        }
        let ends = |name: &str, kind: &str| {
            let colours = &maps[name]["colours"];
            assert_eq!(maps[name]["kind"], kind, "{name}");
            (colours[0].clone(), colours[colours.as_array().unwrap().len() - 1].clone())
        };
        assert_eq!(ends("Viridis", "sequential"), (json!("#440154"), json!("#fde725")));
        assert_eq!(ends("Inferno", "sequential"), (json!("#000004"), json!("#fcffa4")));
        assert_eq!(ends("RdBu", "diverging"), (json!("#67001f"), json!("#053061")));
        assert_eq!(ends("Tab10", "qualitative"), (json!("#1f77b4"), json!("#17becf")));
        assert_eq!(maps["Tab10"]["colours"].as_array().unwrap().len(), 10);
        assert_eq!(ends("Alerts", "classes"), (json!("#9ea399"), json!("#e6e6e0")));
        let (code, lines) = answer("tools", &[]);
        assert_eq!((code, lines.len()), (0, manifest().tools.len() + operations::all().len()));
        assert!(lines.iter().any(|l| l.starts_with("landtrendr ") && l.ends_with("Change detection")));
    }

    #[test]
    fn a_job_tells_its_events_and_writes_its_files() {
        setup();
        let dir = temp("run");
        let series = annual(&dir);
        let out = dir.join("out");
        let job = job_file(
            &dir,
            "job.json",
            &json!({ "tool": "landtrendr", "series": series, "output_dir": out, "threads": 2 }),
        );
        let (code, lines) = answer("run", &[&job]);
        assert_eq!(code, 0, "{lines:?}");
        let e = events(&lines);
        assert_eq!((e[0]["event"].as_str(), e[0]["tool"].as_str()), (Some("start"), Some("landtrendr")));
        assert_eq!((e[0]["threads"].as_u64(), e[0]["cores"].as_u64()), (Some(2), Some(8)));
        let last = e.last().unwrap();
        assert_eq!((last["event"].as_str(), &last["window"]), (Some("done"), &json!([0, 0, 4, 3])));
        assert!(Path::new(last["folder"].as_str().unwrap()).is_absolute());
        let progress: Vec<&Value> = e.iter().filter(|e| e["event"] == "progress").collect();
        assert!(!progress.is_empty());
        assert!(progress.iter().all(|p| (0.0..=1.0).contains(&p["share"].as_f64().unwrap()) && p["text"].is_string()));
        let outputs: Vec<&Value> = e.iter().filter(|e| e["event"] == "output").collect();
        assert!(!outputs.is_empty());
        for o in &outputs {
            let path = Path::new(o["path"].as_str().unwrap());
            assert!(path.is_absolute() && path.is_file(), "{o}");
            assert!(o["id"].is_string() && o["name"].is_string(), "{o}");
        }
        let yod = outputs.iter().find(|o| o["id"] == "yod").unwrap();
        assert!(yod["colormap"].is_string(), "{yod}");
        let ds = gdal::Dataset::open(yod["path"].as_str().unwrap()).unwrap();
        let px = ds.rasterband(1).unwrap().read_as::<f32>((0, 0), (4, 3), (4, 3), None).unwrap();
        assert!(px.data().iter().all(|&y| (2015.0..=2016.0).contains(&y)), "{:?}", px.data());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A GeoTIFF of 4 x 3 pixels of 30 m in UTM 20S, a band a slice of `bands`, each with its name and, given, its
    /// wavelength (nm).
    fn image(path: &Path, bands: &[(&str, Option<f64>, Vec<f32>)]) {
        use gdal::Metadata;
        let drv = gdal::DriverManager::get_driver_by_name("GTiff").unwrap();
        let mut srs = gdal::spatial_ref::SpatialRef::from_epsg(32720).unwrap();
        srs.set_axis_mapping_strategy(gdal::spatial_ref::AxisMappingStrategy::TraditionalGisOrder);
        let mut d = drv.create_with_band_type::<f32, _>(path, 4, 3, bands.len()).unwrap();
        d.set_geo_transform(&[500000.0, 30.0, 0.0, 9000000.0, 0.0, -30.0]).unwrap();
        d.set_spatial_ref(&srs).unwrap();
        for (k, (name, nm, v)) in bands.iter().enumerate() {
            let mut b = d.rasterband(k + 1).unwrap();
            b.set_description(name).unwrap();
            if let Some(nm) = nm {
                b.set_metadata_item("wavelength", &nm.to_string(), "").unwrap();
            }
            b.write((0, 0), (4, 3), &mut gdal::raster::Buffer::new((4, 3), v.clone())).unwrap();
        }
    }

    /// A GeoJSON of points at pixels' centres of [`image`]'s grid, each with its class in "kind".
    fn points(dir: &Path, name: &str, places: &[(usize, usize, &str)]) -> String {
        let features: Vec<Value> = places
            .iter()
            .map(|&(c, r, kind)| {
                let at = [500000.0 + 30.0 * (c as f64 + 0.5), 9000000.0 - 30.0 * (r as f64 + 0.5)];
                json!({ "type": "Feature", "properties": { "kind": kind },
                    "geometry": { "type": "Point", "coordinates": at } })
            })
            .collect();
        let crs = json!({ "type": "name", "properties": { "name": "urn:ogc:def:crs:EPSG::32720" } });
        let p = dir.join(name);
        std::fs::write(&p, json!({ "type": "FeatureCollection", "crs": crs, "features": features }).to_string())
            .unwrap();
        p.to_string_lossy().into_owned()
    }

    /// Classes of the columns: 0 the first class, 3 the second (the two between are mixtures).
    const PLACES: [(usize, usize, &str); 6] =
        [(0, 0, "veg"), (0, 1, "veg"), (0, 2, "veg"), (3, 0, "soil"), (3, 1, "soil"), (3, 2, "soil")];

    /// The value of each column of a spectrum that is `veg` in column 0, `soil` in column 3 and their mixtures.
    fn mixed(veg: f32, soil: f32) -> Vec<f32> {
        (0..12).map(|i| veg + (soil - veg) * (i % 4) as f32 / 3.0).collect()
    }

    /// The first output of an `id`: its band `band` as fractions, row by row.
    fn fractions(events: &[Value], id: &str, band: usize) -> Vec<f64> {
        let o = events.iter().find(|e| e["event"] == "output" && e["id"] == id).unwrap_or_else(|| panic!("{id}"));
        let ds = gdal::Dataset::open(o["path"].as_str().unwrap()).unwrap();
        let b = ds.rasterband(band).unwrap();
        let scale = b.scale().unwrap_or(1.0);
        let px = b.read_as::<f64>((0, 0), (4, 3), (4, 3), None).unwrap();
        px.data().iter().map(|v| v * scale).collect()
    }

    /// Three dates of three bands and an SCL quality band, the values of each date 100 above the last's; the pixel
    /// of column 0, row 0 a cloud of garbage on the first date.
    fn multiband(dir: &Path) -> Value {
        let series = dir.join("multiband");
        std::fs::create_dir_all(&series).unwrap();
        for (k, day) in ["2020-01-15", "2020-02-15", "2020-03-15"].iter().enumerate() {
            let up = 100.0 * k as f32;
            let mut bands = [(500.0, 2000.0), (3000.0, 2200.0), (1500.0, 3500.0)]
                .map(|(veg, soil)| ("", None, mixed(veg + up, soil + up)));
            let mut scl = vec![4.0; 12];
            if k == 0 {
                scl[0] = 9.0;
                for b in &mut bands {
                    b.2[0] = 9000.0;
                }
            }
            for (b, name) in bands.iter_mut().zip(["B1", "B2", "B3"]) {
                b.0 = name;
            }
            let mut all = bands.to_vec();
            all.push(("SCL", None, scl));
            image(&series.join(format!("{day}.tif")), &all);
        }
        json!({ "path": series, "qa_band": 4 })
    }

    /// A hyperspectral scene in little: 30 bands of 1200 x 80 pixels (several blocks of the statistics), a smooth
    /// pattern under noise, some pixels without data and one band wholly without it.
    fn spectrum_scene(path: &Path) {
        use gdal::Metadata;
        let (w, h, n) = (1200usize, 80usize, 30usize);
        let drv = gdal::DriverManager::get_driver_by_name("GTiff").unwrap();
        let mut d = drv.create_with_band_type::<f32, _>(path, w, h, n).unwrap();
        d.set_geo_transform(&[500000.0, 30.0, 0.0, 9000000.0, 0.0, -30.0]).unwrap();
        for b in 0..n {
            let mut band = d.rasterband(b + 1).unwrap();
            band.set_metadata_item("wavelength", &(400 + 20 * b).to_string(), "").unwrap();
            band.set_no_data_value(Some(-9999.0)).unwrap();
            let v: Vec<f32> = (0..w * h)
                .map(|i| {
                    let (x, y) = ((i % w) as f32, (i / w) as f32);
                    // a fixed jumble of the pixel and the band for noise
                    let noise = (((i * 2654435761 + b * 40503) >> 7) % 1000) as f32 / 1000.0;
                    let signal = (x / 90.0).sin() * (b as f32 / 7.0).cos() + (y / 11.0).cos() * (b as f32 / 5.0).sin();
                    if b == 12 || (i % 97 == 0 && b == 3) || (y < 3.0 && x < 50.0) { -9999.0 } else { signal + noise }
                })
                .collect();
            band.write((0, 0), (w, h), &mut gdal::raster::Buffer::new((w, h), v)).unwrap();
        }
    }

    /// Every band of a raster as bits.
    fn bits(path: &str) -> Vec<Vec<u32>> {
        let ds = gdal::Dataset::open(path).unwrap();
        let (w, h) = ds.raster_size();
        (1..=ds.raster_count())
            .map(|b| {
                let v = ds.rasterband(b).unwrap().read_as::<f32>((0, 0), (w, h), (w, h), None).unwrap();
                v.data().iter().map(|x| if x.is_nan() { u32::MAX } else { x.to_bits() }).collect()
            })
            .collect()
    }

    #[test]
    fn mnf_of_a_spectrum_is_mnf_of_one_date() {
        setup();
        let dir = temp("mnf-spectrum");
        let scene = dir.join("scene_20240404.tif");
        spectrum_scene(&scene);
        let run = |name: &str, series: Value, params: Value| {
            let out = dir.join(name);
            let job = json!({ "tool": "mnf", "series": series, "params": params, "output_dir": out });
            let (code, lines) = answer("run", &[&job_file(&dir, &format!("{name}.json"), &job)]);
            assert_eq!(code, 0, "{name}: {lines:?}");
            (out, events(&lines))
        };
        let both = json!({ "output": "both", "n_components": 0 });
        let (date, _) = run("date", json!({ "path": scene, "one_date": true }), both.clone());
        let (spectrum, _) = run("spectrum", json!(scene), both);
        let path = |dir: &Path, name: &str| dir.join(name).to_string_lossy().into_owned();
        let text = |dir: &Path, name: &str| std::fs::read_to_string(dir.join(name)).unwrap();
        assert_eq!(text(&date, "mnf_eigenvalues.csv"), text(&spectrum, "mnf_eigenvalues.csv"));
        let components = bits(&path(&spectrum, "mnf_components.tif"));
        assert_eq!(components.len(), 29);
        assert_eq!(bits(&path(&date, "mnf_components.tif")), components);
        // the denoised bands: one file, a spectrum again, with the same values
        let denoised = path(&spectrum, "mnf_denoised.tif");
        let of_date = std::fs::read_dir(date.join("denoised")).unwrap().next().unwrap().unwrap().path();
        let values = bits(&denoised);
        assert_eq!(bits(&of_date.to_string_lossy()), values);
        assert!(values[12].iter().all(|&v| v == u32::MAX) && values[11].iter().any(|&v| v != u32::MAX));
        let info = janus_cube::open_cube(std::slice::from_ref(&denoised), &Default::default()).unwrap();
        assert!(info.spectral);
        assert_eq!((info.t(), info.layers[0].time, info.layers[29].time), (30, 400.0, 980.0));
        let transform: Value = serde_json::from_str(&text(&spectrum, "mnf_transform.json")).unwrap();
        assert_eq!(transform["date"], "2024-04-04");
        assert_eq!(transform["bands"][0], "400.0 nm");
        // without a number of components: 20 of a spectrum, and the bands asked for
        let (twenty, _) = run("twenty", json!(scene), json!({}));
        assert_eq!(bits(&path(&twenty, "mnf_components.tif")).len(), 20);
        let (some, _) = run("some", json!(scene), json!({ "bands": "400.0 nm,2,3,4", "output": "denoised" }));
        let info = janus_cube::open_cube(&[path(&some, "mnf_denoised.tif")], &Default::default()).unwrap();
        assert_eq!((info.t(), info.layers[3].time), (4, 460.0));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn twdtw_takes_its_patterns_from_a_vector() {
        setup();
        let dir = temp("twdtw");
        let series = dir.join("series");
        std::fs::create_dir_all(&series).unwrap();
        // a crop's cycle in columns 0 and 1, a forest's near constant in 2 and 3
        for (k, crop) in [0.2, 0.3, 0.6, 0.9, 0.8, 0.5, 0.3, 0.2].into_iter().enumerate() {
            let v = (0..12).map(|i| if i % 4 < 2 { crop + 0.01 * (i % 2) as f32 } else { 0.8 }).collect();
            image(&series.join(format!("2020-{:02}-01.tif", k + 1)), &[("ndvi", None, v)]);
        }
        let vector = points(&dir, "places.geojson", &[(0, 0, "crop"), (0, 2, "crop"), (3, 0, "forest")]);
        let job = json!({ "tool": "twdtw", "series": series, "vector": vector, "field": "kind", "output_dir": dir.join("out") });
        let (code, lines) = answer("run", &[&job_file(&dir, "job.json", &job)]);
        assert_eq!(code, 0, "{lines:?}");
        let e = events(&lines);
        let class = e.iter().find(|e| e["event"] == "output" && e["id"] == "class").unwrap();
        assert_eq!(class["classes"], json!(["crop", "forest"]), "{class}");
        assert_eq!(fractions(&e, "class", 1), [1.0, 1.0, 2.0, 2.0].repeat(3));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unmix_takes_its_endmembers_from_a_vector() {
        setup();
        let dir = temp("unmix");
        let series = multiband(&dir);
        let vector = points(&dir, "places.geojson", &PLACES);
        let run = |out: &str, date: Value| {
            let job = json!({ "tool": "unmix", "series": series, "vector": vector, "field": "kind", "date": date,
                "output_dir": dir.join(out) });
            let (code, lines) = answer("run", &[&job_file(&dir, "job.json", &job)]);
            assert_eq!(code, 0, "{lines:?}");
            events(&lines)
        };
        // the fraction of veg (the first class) at a date: 1 where the pixel is its spectrum, 0 where it is soil's
        let is_pure = |e: &[Value], band: usize, pixels: &[usize]| {
            let veg = fractions(e, "fraction_1", band);
            for &row in pixels {
                assert!((veg[4 * row] - 1.0).abs() < 2e-3, "band {band}: {veg:?}");
                assert!(veg[4 * row + 3].abs() < 2e-3, "band {band}: {veg:?}");
            }
        };
        // without a date the medians, the second date's values (the cloud left out)
        is_pure(&run("median", Value::Null), 2, &[0, 1, 2]);
        // a date: the nearest one's values; the first date without its cloud
        is_pure(&run("day", json!("2020-03-01")), 3, &[0, 1, 2]);
        is_pure(&run("first", json!("2020-01-01")), 1, &[1, 2]);
        is_pure(&run("year", json!(2020)), 3, &[0, 1, 2]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unmix_spectrum_takes_its_endmembers_from_a_vector() {
        setup();
        let dir = temp("spectrum");
        let scene = dir.join("scene.tif");
        let bands: Vec<(&str, Option<f64>, Vec<f32>)> = [
            (450.0, 500.0, 2000.0),
            (550.0, 900.0, 2200.0),
            (650.0, 600.0, 2700.0),
            (850.0, 3500.0, 3000.0),
            (1650.0, 1500.0, 3500.0),
        ]
        .into_iter()
        .map(|(nm, veg, soil)| ("", Some(nm), mixed(veg, soil)))
        .collect();
        image(&scene, &bands);
        let vector = points(&dir, "places.geojson", &PLACES);
        let job = json!({ "tool": "unmix_spectrum", "series": scene, "vector": vector, "field": "kind",
            "output_dir": dir.join("out") });
        let (code, lines) = answer("run", &[&job_file(&dir, "job.json", &job)]);
        assert_eq!(code, 0, "{lines:?}");
        let e = events(&lines);
        let veg = fractions(&e, "fraction_1", 1);
        for (got, want) in veg.iter().zip([1.0, 2.0 / 3.0, 1.0 / 3.0, 0.0].repeat(3)) {
            assert!((got - want).abs() < 1e-3, "{veg:?}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn samples_and_dates_that_cannot_be_read_are_errors() {
        setup();
        let dir = temp("unmix-errors");
        let series = multiband(&dir);
        let one = points(&dir, "one.geojson", &PLACES[..3]);
        let two = points(&dir, "two.geojson", &PLACES);
        // the second class only at the cloud of the first date
        let cloud = points(&dir, "cloud.geojson", &[(3, 1, "soil"), (0, 0, "veg")]);
        let fails = |mut job: Value, what: &str| {
            job["tool"] = json!("unmix");
            job["series"] = series.clone();
            job["output_dir"] = json!(dir.join("out"));
            let (code, lines) = answer("run", &[&job_file(&dir, "bad.json", &job)]);
            let last: Value = serde_json::from_str(lines.last().unwrap()).unwrap();
            assert_eq!(code, 1, "{what}: {lines:?}");
            assert!(last["message"].as_str().unwrap().contains(what), "{what}: {last}");
        };
        fails(json!({ "vector": one, "field": "kind" }), "two classes");
        fails(
            json!({ "vector": cloud, "field": "kind", "date": "2020-01-15" }),
            "the class \"veg\" has no valid value",
        );
        fails(json!({}), "params.endmembers");
        fails(json!({ "vector": two }), "field");
        for bad in
            [json!("soon"), json!("2020-13-01"), json!("2021-02-29"), json!("2020-01"), json!(2020.5), json!(true)]
        {
            fails(json!({ "vector": two, "field": "kind", "date": bad }), "date:");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn errors_are_an_event_and_the_exit_code() {
        setup();
        let dir = temp("errors");
        let series = annual(&dir);
        let out = dir.join("out");
        let is_error = |args: &[&str], what: &str| {
            let (code, lines) = answer("run", args);
            let last: Value = serde_json::from_str(lines.last().unwrap()).unwrap();
            assert_eq!((code, last["event"].as_str()), (1, Some("error")), "{what}: {lines:?}");
            assert!(last["message"].as_str().unwrap().contains(what), "{what}: {last}");
        };
        let fails = |job: Value, what: &str| is_error(&[&job_file(&dir, "bad.json", &job)], what);
        fails(json!({ "tool": "landtrendr", "series": series }), "output_dir");
        fails(json!({ "tool": "nope", "series": series, "output_dir": out }), "no tool \"nope\"");
        fails(json!({ "tool": "landtrendr", "series": dir.join("missing.tif"), "output_dir": out }), "missing.tif");
        fails(
            json!({ "tool": "landtrendr", "series": series, "output_dir": out, "params": { "nope": 1 } }),
            "no parameter \"nope\"",
        );
        fails(json!({ "tool": "landtrendr", "output_dir": out }), "a series is a path");
        fails(json!({ "tool": "landtrendr", "series": series, "output_dir": out, "threads": "all" }), "threads");
        is_error(&[], "missing");
        is_error(&["--threads"], "--threads");
        is_error(&["nowhere.json"], "nowhere.json");
        let bad = dir.join("broken.json");
        std::fs::write(&bad, "{ not json").unwrap();
        is_error(&[&bad.to_string_lossy()], "not JSON");
        // a panic too
        let job = job_file(&dir, "panic.json", &json!({ "tool": "landtrendr", "series": series, "output_dir": out }));
        let bytes = Arc::new(Mutex::new(Vec::new()));
        let sink: Sink = Arc::new(Mutex::new(Box::new(Buffer(bytes.clone()))));
        assert_eq!(run(&[job], 8, &sink, &|_| panic!("on purpose")), 1);
        let text = String::from_utf8(bytes.lock().unwrap().clone()).unwrap();
        assert!(text.contains("\"event\":\"error\"") && text.contains("on purpose"), "{text}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn threads_from_the_flag_the_job_or_the_cores() {
        assert_eq!((default_threads(20), default_threads(8), default_threads(1)), (15, 6, 1));
        assert_eq!(threads_of(None, None, 20), 15);
        assert_eq!(threads_of(None, Some(4), 20), 4);
        assert_eq!(threads_of(Some(2), Some(4), 20), 2);
        assert_eq!(threads_of(Some(64), None, 20), 20);
        assert_eq!(threads_of(Some(0), None, 20), 1);
        assert_eq!(threads_of(None, Some(-3), 20), 1);
    }

    #[test]
    fn open_checks_its_request() {
        let dir = temp("open");
        let file = dir.join("request.json");
        let of = |text: &str| {
            std::fs::write(&file, text).unwrap();
            request_of(&[file.to_string_lossy().into_owned()])
        };
        // a file that is here (the crate's folder is the tests' current one), others kept as given, a BOM
        let req =
            of("\u{feff}{\"paths\": [\"Cargo.toml\", [\"/vsicurl/x.tif\", \"n_*.tif\"]], \"expression\": \"b1\"}")
                .unwrap();
        let first = req["paths"][0].as_str().unwrap();
        assert!(Path::new(first).is_absolute() && first.ends_with("Cargo.toml"), "{first}");
        assert_eq!(req["paths"][1], json!(["/vsicurl/x.tif", "n_*.tif"]));
        assert_eq!(req["expression"], "b1");
        for bad in ["[]", "{}", "{\"paths\": []}", "{\"paths\": \"a.tif\"}", "{\"paths\": [\"\"]}"] {
            assert!(of(bad).unwrap_err().contains("paths is a list"), "{bad}");
        }
        assert!(of("{\"paths\": [[]]}").is_err() && of("{\"paths\": [[1]]}").is_err());
        assert!(of("{\"paths\": [[[\"a\"]]]}").is_err() && of("paths").unwrap_err().contains("not JSON"));
        assert!(request_of(&[]).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_command_or_a_path() {
        let is = |args: &[&str]| is_command(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>());
        // "tools", "run" and "qgis" are no paths where the tests run
        assert!(is(&["tools"]) && is(&["tools", "--json"]) && is(&["run", "job.json"]) && is(&["run"]));
        assert!(is(&["run", "--threads", "4", "JOB.JSON"]));
        assert!(is(&["qgis"]) && is(&["qgis", "status"]) && is(&["qgis", "install"]) && is(&["qgis", "nonsense"]));
        assert!(is(&["qgis", "remove", "--of-this-janus"]));
        assert!(is(&["open", "request.json"]) && is(&["open"]));
        assert!(!is(&[]) && !is(&["series.tif"]) && !is(&["mcp"]) && !is(&["--version"]));
    }

    #[test]
    fn qgis_says_what_it_does() {
        let (_home, place) = crate::qgis_plugin::tests::home("cli");
        let answer = |place: &Place, args: &[&str]| {
            let bytes = Arc::new(Mutex::new(Vec::new()));
            let out: Sink = Arc::new(Mutex::new(Box::new(Buffer(bytes.clone()))));
            let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
            let code = qgis(&args, place, &out);
            (code, String::from_utf8(bytes.lock().unwrap().clone()).unwrap())
        };
        let (code, text) = answer(&place, &[]);
        assert!(code == 1 && text.contains("not in this profile") && text.contains("jn qgis install"), "{text}");
        let (code, text) = answer(&place, &["install"]);
        assert_eq!((code, text.matches("the plugin is in.").count()), (0, 3), "{text}");
        assert!(text.trim_end().ends_with(qgis_plugin::ENABLE), "{text}");
        let (code, text) = answer(&place, &["status"]);
        assert!(code == 0 && text.contains("not on yet"), "{text}");
        let (code, text) = answer(&place, &["remove", "--of-this-janus"]);
        assert_eq!((code, text.matches("taken out").count()), (0, 3), "{text}");
        let (code, text) = answer(&place, &["remove"]);
        assert_eq!((code, text.matches("there was no plugin").count()), (0, 3), "{text}");
        for args in [&["update"][..], &["install", "--now"], &["remove", "--all"]] {
            let (code, text) = answer(&place, args);
            assert_eq!((code, text.trim_end()), (1, QGIS_USAGE));
        }
        // no QGIS: nothing to install into, nothing to remove
        let none = Place { roots: vec![], ..place.clone() };
        let (code, text) = answer(&none, &["install"]);
        assert!(code == 1 && text.contains("open QGIS once"), "{text}");
        assert_eq!(answer(&none, &["remove"]).0, 0);
        // a profile that cannot be changed: the others done, and 1
        let folder = place.profiles()[0].dir.join("python").join("plugins").join("janus_qgis");
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join("main.py"), "x = 1").unwrap();
        let (code, text) = answer(&place, &["install"]);
        assert!(code == 1 && text.contains("not Janus's plugin"), "{text}");
        assert_eq!(text.matches("the plugin is in.").count(), 2, "{text}");
    }

    /// An operation run to its end: its events.
    fn operation(dir: &Path, mut job: Value) -> Vec<Value> {
        if job["output_dir"].is_null() {
            job["output_dir"] = json!(dir.join(format!("out_{}", job["tool"].as_str().unwrap())));
        }
        let (code, lines) = answer("run", &[&job_file(dir, "job.json", &job)]);
        assert_eq!(code, 0, "{lines:?}");
        let e = events(&lines);
        assert_eq!((e[0]["event"].as_str(), &e[0]["tool"]), (Some("start"), &job["tool"]));
        assert_eq!(e[e.len() - 2]["event"], "result", "{lines:?}");
        assert_eq!(e[e.len() - 1]["event"], "done", "{lines:?}");
        e
    }

    fn out_of<'a>(events: &'a [Value], id: &str) -> &'a Value {
        events.iter().find(|e| e["event"] == "output" && e["id"] == id).unwrap_or_else(|| panic!("{id}: {events:?}"))
    }

    fn path_of(events: &[Value], id: &str) -> String {
        out_of(events, id)["path"].as_str().unwrap().to_string()
    }

    fn result_of(events: &[Value]) -> &Value {
        &events[events.len() - 2]["value"]
    }

    /// A raster's band, row by row.
    fn band_of(path: &str, band: usize) -> Vec<f64> {
        let ds = gdal::Dataset::open(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let (w, h) = ds.raster_size();
        ds.rasterband(band).unwrap().read_as::<f64>((0, 0), (w, h), (w, h), None).unwrap().data().to_vec()
    }

    /// The shown value of a series at its first pixel, date by date.
    fn first_pixel(path: &str) -> Vec<f32> {
        let info = Arc::new(janus_cube::open_cube(&[path.to_string()], &Default::default()).unwrap());
        let shown = [janus_ml::InputBand::shown(&info)];
        janus_ml::data::read_points(&info, &shown, &[(0, 0)]).values
    }

    /// Dates of one band, each date's value everywhere plus `slope` a column.
    fn dated(dir: &Path, name: &str, dates: &[(&str, f32)], slope: f32) -> String {
        let series = dir.join(name);
        std::fs::create_dir_all(&series).unwrap();
        for (day, v) in dates {
            let values = (0..12).map(|i| v + slope * (i % 4) as f32).collect();
            image(&series.join(format!("{day}.tif")), &[("v", None, values)]);
        }
        series.to_string_lossy().into_owned()
    }

    /// A GeoJSON of two rectangles over [`image`]'s grid: its left half ("a") and its right half ("b").
    fn halves(dir: &Path) -> String {
        let features: Vec<Value> = [(0.0, "a"), (60.0, "b")]
            .iter()
            .map(|&(x, kind)| {
                let (x0, x1, y0, y1) = (500000.0 + x, 500060.0 + x, 9000000.0 - 90.0, 9000000.0);
                let ring = [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]];
                json!({ "type": "Feature", "properties": { "kind": kind },
                    "geometry": { "type": "Polygon", "coordinates": [ring] } })
            })
            .collect();
        let crs = json!({ "type": "name", "properties": { "name": "urn:ogc:def:crs:EPSG::32720" } });
        let p = dir.join("halves.geojson");
        std::fs::write(&p, json!({ "type": "FeatureCollection", "crs": crs, "features": features }).to_string())
            .unwrap();
        p.to_string_lossy().into_owned()
    }

    #[test]
    fn the_operations_are_well_described() {
        let (code, lines) = answer("tools", &["--json"]);
        assert_eq!(code, 0);
        let c: Value = serde_json::from_str(&lines[0]).unwrap();
        let ops = c["operations"].as_array().unwrap();
        assert_eq!(ops, operations::all());
        let kinds = ["raster", "vector", "table", "model", "series", "file"];
        let types = [
            "int",
            "float",
            "bool",
            "enum",
            "multi",
            "text",
            "series",
            "raster",
            "rasters",
            "vector",
            "field",
            "extent",
            "extent_lonlat",
            "crs",
            "date",
            "month",
            "file",
            "ints",
            "folder",
            "formula",
            "layers",
        ];
        let mut seen: Vec<&str> = manifest().tools.iter().map(|t| t.id.as_str()).collect();
        for op in ops {
            let id = op["id"].as_str().unwrap();
            assert!(!seen.contains(&id), "{id}: twice");
            seen.push(id);
            let params = op["params"].as_array().unwrap();
            let param = |p: &str| params.iter().find(|x| x["id"] == p);
            let mut ids: Vec<&str> = params.iter().map(|p| p["id"].as_str().unwrap()).collect();
            ids.sort_unstable();
            ids.dedup();
            assert_eq!(ids.len(), params.len(), "{id}: a parameter twice");
            let mut said = vec![op["name"].clone(), op["description"].clone()];
            for p in params {
                let at = format!("{id}.{}", p["id"]);
                let kind = p["type"].as_str().unwrap();
                assert!(types.contains(&kind), "{at}: {kind}");
                said.extend([p["label"].clone(), p["help"].clone(), p["labels"].clone()]);
                if kind == "field" {
                    let of = param(p["of"].as_str().unwrap()).unwrap_or_else(|| panic!("{at}: of"));
                    assert_eq!(of["type"], "vector", "{at}");
                }
                if let Some(options) = p["options"].as_array() {
                    if let Some(labels) = p["labels"].as_array() {
                        assert_eq!(labels.len(), options.len(), "{at}");
                    }
                    let defaults = match &p["default"] {
                        Value::Array(a) => a.clone(),
                        Value::Null => vec![],
                        v => vec![v.clone()],
                    };
                    assert!(defaults.iter().all(|d| options.contains(d)), "{at}: default");
                } else {
                    assert!(!matches!(kind, "enum" | "multi"), "{at}: no options");
                }
                for (other, values) in p["when"].as_object().into_iter().flatten() {
                    let o = param(other).unwrap_or_else(|| panic!("{at}: when {other}"));
                    for v in values.as_array().unwrap() {
                        assert!(o["type"] == "bool" || o["options"].as_array().unwrap().contains(v), "{at}: {v}");
                    }
                }
            }
            for o in op["outputs"].as_array().unwrap() {
                assert!(kinds.contains(&o["kind"].as_str().unwrap()), "{id}: {o}");
                said.push(o["name"].clone());
                if let Some(dst) = o["dst"].as_str() {
                    assert!(matches!(dst, "dst" | "output") && param(dst).is_none(), "{id}: {o}");
                }
                if let Some(name) = o["colormap"].as_str() {
                    assert!(c["colormaps"][name].is_object(), "{id}: no colormap {name}");
                }
            }
            let said = json!(said).to_string().to_lowercase();
            let words: Vec<&str> = said.split(|c: char| !c.is_alphanumeric()).collect();
            for bad in ["pin", "pins", "hover", "chart"] {
                assert!(!words.contains(&bad), "{id}: {bad}");
            }
            assert!(!said.contains("active layer"), "{id}");
        }
        let tune = operations::find("tune_tool").unwrap();
        let mut tunable: Vec<&str> =
            tune["params"][0]["options"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
        tunable.sort_unstable();
        let mut want = janus_zeit::tune::tunable_tools();
        want.sort_unstable();
        assert_eq!(tunable, want);
        let (_, lines) = answer("tools", &[]);
        assert!(lines.iter().any(|l| l.starts_with("regularize ") && l.ends_with("Data preparation")));
    }

    #[test]
    fn regularize_fills_a_month_and_speckle_keeps_a_flat_image() {
        setup();
        let dir = temp("ops-series");
        let series = dated(&dir, "monthly", &[("2020-01-15", 1.0), ("2020-02-15", 2.0), ("2020-04-15", 4.0)], 0.0);
        let e = operation(&dir, json!({ "tool": "regularize", "series": series, "step": "month", "fill": "linear" }));
        let o = out_of(&e, "series");
        assert_eq!(
            (o["files"].as_u64(), o["series"].as_bool(), o["kind"].as_str()),
            (Some(4), Some(true), Some("series"))
        );
        let v = first_pixel(o["path"].as_str().unwrap());
        assert_eq!((v[0], v[1], v[3]), (1.0, 2.0, 4.0), "{v:?}");
        assert!(v[2] > 2.5 && v[2] < 3.5, "{v:?}");
        // a folder with other rasters: a pattern that takes the series' files only
        let other = dir.join("shared");
        std::fs::create_dir_all(&other).unwrap();
        image(&other.join("other.tif"), &[("v", None, vec![0.0; 12])]);
        let e = operation(
            &dir,
            json!({ "tool": "regularize", "series": series, "step": "days", "step_days": 30, "output_dir": other }),
        );
        let o = out_of(&e, "series");
        assert!(o["path"].as_str().unwrap().contains('*'), "{o}");
        assert_eq!(first_pixel(o["path"].as_str().unwrap()).len() as u64, o["files"].as_u64().unwrap());
        for filter in [json!({}), json!({ "filter": "lee", "looks": 4.0 })] {
            let flat = dated(&dir, "flat", &[("2020-01-01", 0.5), ("2020-01-13", 0.25), ("2020-01-25", 0.5)], 0.0);
            let mut job = json!({ "tool": "speckle", "series": flat, "size": 3, "output_dir": dir.join(format!("speckle{filter}").replace(['{', '}', '"', ':', ','], "_")) });
            job.as_object_mut().unwrap().extend(filter.as_object().unwrap().clone());
            let e = operation(&dir, job);
            let v = first_pixel(&path_of(&e, "series"));
            assert!(v.iter().zip([0.5, 0.25, 0.5]).all(|(a, b)| (a - b).abs() < 1e-6), "{v:?}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn harmonize_takes_sentinel_2_to_oli() {
        setup();
        let dir = temp("ops-harmonize");
        let series = dir.join("s2");
        std::fs::create_dir_all(&series).unwrap();
        for day in ["2020-01-01", "2020-02-01"] {
            image(&series.join(format!("{day}.tif")), &[("Red", None, vec![0.2; 12]), ("NIR", None, vec![0.5; 12])]);
        }
        let e = operation(
            &dir,
            json!({ "tool": "harmonize", "series": series, "sensor": "sentinel-2a", "join_sensor": "" }),
        );
        let o = out_of(&e, "series");
        assert_eq!(o["files"], 2);
        // HLS's line of Sentinel-2A's red
        let red = band_of(o["first"].as_str().unwrap(), 1);
        assert!((red[0] - (0.9765 * 0.2 + 0.0009)).abs() < 1e-6, "{red:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn warp_save_and_build() {
        setup();
        let dir = temp("ops-files");
        let ramp: Vec<f32> = (0..12).map(|i| (i % 4) as f32).collect();
        let src = dir.join("ramp.tif");
        image(&src, &[("v", None, ramp.clone())]);
        // pixels of 60 m, each the mean of two columns
        let e = operation(
            &dir,
            json!({ "tool": "warp", "src": src, "pixel": 60.0, "resampling": "average", "format": "gtiff", "dst": dir.join("coarse.tif") }),
        );
        let v = band_of(&path_of(&e, "map"), 1);
        assert_eq!((v[0], v[1]), (0.5, 2.5), "{v:?}");

        let series = dated(&dir, "monthly", &[("2020-01-01", 1.0), ("2020-02-01", 2.0)], 0.0);
        for format in ["cog", "netcdf", "zarr"] {
            let e = operation(
                &dir,
                json!({ "tool": "save_series", "series": series, "format": format, "name": "v", "output_dir": dir.join(format) }),
            );
            let o = out_of(&e, "file");
            assert_eq!(o["kind"], if format == "cog" { "raster" } else { "file" });
            let path = o["path"].as_str().unwrap();
            match format {
                "cog" => assert_eq!(band_of(path, 2)[0], 2.0),
                _ => assert_eq!(first_pixel(path), [1.0, 2.0], "{format}"),
            }
        }

        // two dates of two bands, a file each
        let loose = dir.join("loose");
        std::fs::create_dir_all(&loose).unwrap();
        for (name, v) in [("20200101_nir", 2.0), ("20200101_red", 1.0), ("20200201_nir", 4.0), ("20200201_red", 3.0)] {
            image(&loose.join(format!("s_{name}.tif")), &[("", None, vec![v; 12])]);
        }
        for format in ["vrt", "cog"] {
            let e = operation(
                &dir,
                json!({ "tool": "build_series", "folder": loose, "format": format, "output_dir": dir.join(format!("built_{format}")) }),
            );
            let o = out_of(&e, "series");
            assert_eq!(o["files"], 2);
            assert_eq!(result_of(&e)["bands"], json!(["nir", "red"]));
            assert_eq!(band_of(o["first"].as_str().unwrap(), 2)[0], 1.0);
        }

        let tiles = dir.join("tiles");
        std::fs::create_dir_all(&tiles).unwrap();
        image(&tiles.join("a.tif"), &[("v", None, vec![7.0; 12])]);
        image(&tiles.join("b.tif"), &[("v", None, ramp)]);
        let files = json!([tiles.join("a.tif"), tiles.join("b.tif")]);
        let e = operation(&dir, json!({ "tool": "build_vrt", "files": files, "mode": "stack" }));
        let path = path_of(&e, "vrt");
        assert_eq!((band_of(&path, 1)[1], band_of(&path, 2)[1]), (7.0, 1.0));
        let e = operation(&dir, json!({ "tool": "build_vrt", "folder": tiles, "dst": dir.join("mosaic.vrt") }));
        // the last file on top
        assert_eq!(band_of(&path_of(&e, "vrt"), 1)[..4], [0.0, 1.0, 2.0, 3.0]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_calculator_takes_bands_and_layers() {
        setup();
        let dir = temp("ops-calc");
        let series = multiband(&dir);
        let e = operation(
            &dir,
            json!({ "tool": "calculate", "text": "(s.b2 - s.b1) / (s.b2 + s.b1)", "layers": { "s": series },
            "options": { "matching": "nearest", "match_days": 3 } }),
        );
        let o = out_of(&e, "series");
        assert_eq!(o["files"], 3);
        // row 1, column 0: vegetation, B1 500 and B2 3000
        let v = band_of(o["first"].as_str().unwrap(), 1);
        assert!((v[4] - 2500.0 / 3500.0).abs() < 1e-5, "{v:?}");
        let (a, b) = (dir.join("a.tif"), dir.join("b.tif"));
        image(&a, &[("v", None, vec![9.0; 12])]);
        image(&b, &[("v", None, vec![4.0; 12])]);
        let e = operation(
            &dir,
            json!({ "tool": "calculate", "text": "a - b", "layers": { "a": a, "b": b }, "output_dir": dir.join("diff") }),
        );
        assert_eq!(out_of(&e, "result")["kind"], "raster");
        assert_eq!(band_of(&path_of(&e, "result"), 1), [5.0; 12]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_forest_is_trained_and_classifies() {
        setup();
        let dir = temp("ops-forest");
        let series = multiband(&dir);
        let places: Vec<(usize, usize, &str)> =
            (0..12).map(|i| (i % 4, i / 4, if i % 4 < 2 { "veg" } else { "soil" })).collect();
        let vector = points(&dir, "places.geojson", &places);
        let model = dir.join("forest.janusmodel");
        let e = operation(
            &dir,
            json!({ "tool": "train_classifier", "series": series, "vector": vector, "field": "kind",
            "method": "random_forest", "trees": 20, "output": model }),
        );
        assert_eq!(path_of(&e, "model"), model.to_string_lossy());
        assert_eq!(result_of(&e)["classes"][0]["class"], "veg");
        let e = operation(&dir, json!({ "tool": "classify", "model": model, "series": series }));
        let class = out_of(&e, "class");
        assert_eq!(class["classes"], json!(["veg", "soil"]));
        let v = band_of(class["path"].as_str().unwrap(), 1);
        assert_eq!((v[0], v[3], v[8], v[11]), (1.0, 2.0, 1.0, 2.0), "{v:?}");
        assert!(Path::new(&path_of(&e, "probability")).is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn vectors_and_tables() {
        setup();
        let dir = temp("ops-vector");
        let map = dir.join("map.tif");
        image(&map, &[("v", None, (0..12).map(|i| if i % 4 < 2 { 1.0 } else { 2.0 }).collect())]);
        let halves = halves(&dir);
        let e = operation(&dir, json!({ "tool": "polygonize", "src": map }));
        assert_eq!(out_of(&e, "polygons")["vector"], true);
        assert_eq!(result_of(&e)["polygons"], 2);
        assert_eq!(result_of(&e)["area_ha"], 1.08);

        let e = operation(
            &dir,
            json!({ "tool": "rasterize", "vector": halves, "like": map, "burn": "attribute", "field": "kind" }),
        );
        let o = out_of(&e, "map");
        assert_eq!(o["classes"], json!(["a", "b"]));
        assert_eq!(band_of(o["path"].as_str().unwrap(), 1)[..4], [1.0, 1.0, 2.0, 2.0]);

        let e = operation(&dir, json!({ "tool": "zonal", "vector": halves, "id_field": "kind", "maps": [map] }));
        assert!(Path::new(&path_of(&e, "table")).is_file());
        let zones = &result_of(&e)["first_map"];
        assert_eq!((zones[0]["mean"].as_f64(), zones[1]["mean"].as_f64()), (Some(1.0), Some(2.0)), "{zones}");

        let e = operation(&dir, json!({ "tool": "areas", "maps": [map] }));
        let values = &result_of(&e)["maps"][0]["values"];
        assert_eq!((values[0]["pixels"].as_u64(), values[0]["percent"].as_f64()), (Some(6), Some(50.0)), "{values}");
        assert!(std::fs::read_to_string(path_of(&e, "table")).unwrap().contains("0.54"));

        let series = dated(&dir, "monthly", &[("2020-01-01", 1.0), ("2020-02-01", 2.0)], 10.0);
        let vector = points(&dir, "places.geojson", &[(1, 0, "x")]);
        let e =
            operation(&dir, json!({ "tool": "vector_series", "series": series, "vector": vector, "id_field": "kind" }));
        let csv = std::fs::read_to_string(path_of(&e, "table")).unwrap();
        assert!(csv.contains("1,\"x\",2020-02-01,12,1"), "{csv}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_change_tool_is_tuned() {
        setup();
        let dir = temp("ops-tune");
        let series = annual(&dir);
        // every pixel drops in 2016
        let places: Vec<(usize, usize, &str)> = (0..12).map(|i| (i % 4, i / 4, "2016")).collect();
        let reference = points(&dir, "reference.geojson", &places);
        let e = operation(
            &dir,
            json!({ "tool": "tune_tool", "change_tool": "landtrendr", "series": series,
            "reference": reference, "field": "kind", "n_sets": 3, "k": 2 }),
        );
        let r = result_of(&e);
        assert_eq!((r["points"].as_u64(), r["changes_in_window"].as_u64()), (Some(12), Some(12)), "{r}");
        assert_eq!(r["sets"][0]["scores"]["f1_dated"], 1.0, "{}", r["sets"][0]);
        let report: Value = serde_json::from_str(&std::fs::read_to_string(path_of(&e, "report")).unwrap()).unwrap();
        assert_eq!(report["sets_run"], r["sets_run"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_lone_band_takes_its_date_from_its_name() {
        setup();
        let dir = temp("lone");
        let p = dir.join("field_2020-07-01.tif");
        image(&p, &[("ndvi", None, vec![0.5; 12])]);
        let info = janus_cube::open_cube(&[p.to_string_lossy().into_owned()], &Default::default()).unwrap();
        assert!(info.time_is_date);
        assert_eq!(info.layers[0].label, "2020-07-01");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn one_image_of_six_bands_runs_the_tools_of_bands() {
        setup();
        let dir = temp("image");
        let noisy = |b: usize| {
            (0..12).map(|i| ((i % 4) * (b + 1)) as f32 + ((i * (b + 3) * 7) % 11) as f32 * 0.1).collect::<Vec<f32>>()
        };
        for (name, nm) in [("plain.tif", false), ("waves.tif", true)] {
            let wave = |b: usize| nm.then(|| [480.0, 560.0, 660.0, 840.0, 1650.0, 2200.0][b]);
            let bands: Vec<(&str, Option<f64>, Vec<f32>)> =
                ["", "", "", "", "", ""].iter().enumerate().map(|(b, n)| (*n, wave(b), noisy(b))).collect();
            let p = dir.join(name);
            image(&p, &bands);
            let job = json!({ "tool": "mnf", "series": p, "output_dir": dir.join(format!("out_{name}")) });
            let (code, lines) = answer("run", &[&job_file(&dir, "job.json", &job)]);
            assert_eq!(code, 0, "{name}: {lines:?}");
            let e = events(&lines);
            let components = e.iter().filter(|e| e["id"].as_str().is_some_and(|id| id.starts_with("mnf_"))).count();
            assert_eq!(components, 6, "{name}");
        }
        // the series object says so too, and a stack of dates stays a series
        let open = |p: &Path| {
            let sel = janus_cube::BandSelection { one_date: true, ..Default::default() };
            janus_cube::open_cube(&[p.to_string_lossy().into_owned()], &sel).unwrap()
        };
        let one = open(&dir.join("plain.tif"));
        assert_eq!((one.t(), one.bands_per_date), (1, 6));
        let stack = dir.join("stack.tif");
        image(&stack, &[("2020-01-01", None, vec![1.0; 12]), ("2020-02-01", None, vec![2.0; 12])]);
        let dated = open(&stack);
        assert_eq!((dated.t(), dated.bands_per_date), (2, 1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn improphe_without_fine_scenes_of_a_layers_year_says_so() {
        setup();
        let dir = temp("improphe-years");
        let make = |name: &str, days: &[&str]| {
            let series = dir.join(name);
            std::fs::create_dir_all(&series).unwrap();
            for (k, day) in days.iter().enumerate() {
                let v: Vec<f32> = (0..12).map(|i| (10 * (i % 4) + 3 * k + i % 3) as f32).collect();
                let w: Vec<f32> = (0..12).map(|i| (7 * (i / 4) + k + i % 5) as f32).collect();
                image(&series.join(format!("{day}.tif")), &[("v", None, v), ("w", None, w)]);
            }
            series
        };
        let fine = make("fine", &["2020-01-15", "2020-04-15", "2020-07-15", "2020-10-15"]);
        let run = |coarse: PathBuf| {
            let job = json!({ "tool": "improphe", "series": fine, "coarse": coarse, "output_dir": dir.join("out"),
                "params": { "by": "year", "kernel_size": 60.0, "texture_size": 30.0 } });
            answer("run", &[&job_file(&dir, "job.json", &job)])
        };
        let (code, lines) = run(make("none", &["2018-07-01", "2019-07-01"]));
        assert_eq!(code, 1, "{lines:?}");
        let last = lines.last().unwrap();
        assert!(last.contains("no scene of the fine series is of the years") && last.contains("2018, 2019"), "{last}");
        let (code, lines) = run(make("some", &["2019-07-01", "2020-07-01"]));
        assert_eq!(code, 0, "{lines:?}");
        let e = events(&lines);
        let warning = e.iter().find(|e| e["event"] == "warning").unwrap_or_else(|| panic!("{lines:?}"));
        assert!(warning["message"].as_str().unwrap().contains("2019"), "{warning}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_key_an_operation_does_not_have_is_an_error() {
        setup();
        let dir = temp("ops-errors");
        let out = dir.join("out");
        let fails = |mut job: Value, what: &str| {
            job["output_dir"] = json!(out);
            let (code, lines) = answer("run", &[&job_file(&dir, "bad.json", &job)]);
            let last: Value = serde_json::from_str(lines.last().unwrap()).unwrap();
            assert_eq!((code, last["event"].as_str()), (1, Some("error")), "{what}: {lines:?}");
            assert!(last["message"].as_str().unwrap().contains(what), "{what}: {last}");
        };
        fails(json!({ "tool": "regularize", "series": "x.tif", "stpe": "month" }), "\"stpe\"");
        fails(json!({ "tool": "calculate", "options": { "matchin": "same" } }), "\"options.matchin\"");
        fails(json!({ "tool": "polygonize", "src": "x.tif", "area": [0, 0, 1, 1] }), "\"area\"");
        // what needs the network, refused before it
        fails(json!({ "tool": "climate_data", "start": "2020-01", "end": "2020-01" }), "bbox_lonlat");
        fails(json!({ "tool": "stac_search", "bbox_lonlat": [0, 0, 1, 1] }), "collection");
        fails(json!({ "tool": "stac_series", "catalog": "nowhere" }), "catalog:");
        fails(json!({ "tool": "rasterize", "vector": "x.geojson", "like": "x.tif", "burn": "attribute" }), "field");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore]
    fn climate_data_downloads_a_month() {
        setup();
        let dir = temp("ops-climate");
        let e = operation(
            &dir,
            json!({ "tool": "climate_data", "bbox_lonlat": [-48.0, -16.0, -47.0, -15.0],
            "start": "2020-01", "end": "2020-01" }),
        );
        let o = out_of(&e, "series");
        assert_eq!(o["files"], 1, "{o}");
        let v = band_of(o["first"].as_str().unwrap(), 1);
        assert!(v.len() == 400 && v.iter().all(|&mm| (0.0..2000.0).contains(&mm)), "{v:?}");
        println!("{o} {} mm", v.iter().sum::<f64>() / v.len() as f64);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore]
    fn stac_search_writes_footprints_and_dates() {
        setup();
        let dir = temp("ops-stac");
        let e = operation(
            &dir,
            json!({ "tool": "stac_search", "collection": "sentinel-2-c1-l2a",
            "bbox_lonlat": [-47.9, -15.8, -47.85, -15.75], "start": "2024-07-01", "end": "2024-07-31" }),
        );
        let csv = std::fs::read_to_string(path_of(&e, "scenes")).unwrap();
        assert!(csv.starts_with("date,items,cloud\n2024-07-"), "{csv}");
        assert!(gdal::Dataset::open(path_of(&e, "footprints")).is_ok());
        println!("{csv}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn warnings(events: &[Value]) -> Vec<String> {
        events.iter().filter(|e| e["event"] == "warning").map(|e| e["message"].as_str().unwrap().into()).collect()
    }

    /// Four dates of one band over [`image`]'s grid: the pixels `gaps` have a value on the first only.
    fn gappy(dir: &Path, name: &str, gaps: &[usize]) -> String {
        let series = dir.join(name);
        std::fs::create_dir_all(&series).unwrap();
        for (k, day) in ["2020-01-01", "2020-02-01", "2020-03-01", "2020-04-01"].iter().enumerate() {
            let v = (0..12)
                .map(|i| if k > 0 && gaps.contains(&i) { f32::NAN } else { (i % 4) as f32 + 0.01 * (i + k) as f32 })
                .collect();
            image(&series.join(format!("{day}.tif")), &[("v", None, v)]);
        }
        series.to_string_lossy().into_owned()
    }

    #[test]
    fn samples_with_few_dates_and_an_unclassified_area_are_warnings() {
        setup();
        let dir = temp("ops-warnings");
        // the last pixel, alone of its class, has one date of four
        let series = gappy(&dir, "series", &[11]);
        let places: Vec<(usize, usize, &str)> = (0..12)
            .map(|i| {
                (
                    i % 4,
                    i / 4,
                    if i == 11 {
                        "water"
                    } else if i % 4 < 2 {
                        "veg"
                    } else {
                        "soil"
                    },
                )
            })
            .collect();
        let vector = points(&dir, "places.geojson", &places);
        let model = dir.join("forest.janusmodel");
        let train = |series: &str| {
            json!({ "tool": "train_classifier", "series": series, "vector": vector, "field": "kind", "trees": 10,
                "output": model })
        };
        let e = operation(&dir, train(&series));
        assert_eq!(
            warnings(&e),
            ["1 of the 12 samples were left out: they have a value on fewer than 50% of the dates (min_valid); no \
              sample left of water"]
        );
        let r = result_of(&e);
        assert_eq!((r["samples_given"].as_u64(), r["samples_left_out"].as_u64()), (Some(12), Some(1)), "{r}");
        assert!(r.get("warnings").is_none(), "{r}");
        // one class left: an error that says why
        let none = gappy(&dir, "soilless", &[2, 3, 6, 7, 10, 11]);
        let mut job = train(&none);
        job["output_dir"] = json!(dir.join("out"));
        let (code, lines) = answer("run", &[&job_file(&dir, "bad.json", &job)]);
        let last = lines.last().unwrap();
        assert!(
            code == 1 && last.contains("two classes at least") && last.contains("no sample left of soil"),
            "{last}"
        );
        // a series without values enough anywhere: nothing classified, said
        let empty = gappy(&dir, "empty", &(0..12).collect::<Vec<_>>());
        let e = operation(&dir, json!({ "tool": "classify", "model": model, "series": empty }));
        assert_eq!(result_of(&e)["pixels_classified"], 0);
        assert_eq!(warnings(&e), ["no pixel of the area was classified: the model needs a value on 50% of the dates"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn alerts_are_dated_and_compared() {
        setup();
        let dir = temp("ops-alerts");
        // GLAD-S2: alert 1 to 4, alertDate the days since 2018-12-31: 366 is 2020-01-01, 548 is 2020-07-01
        let (mut alert, mut date) = (vec![0.0f32; 12], vec![0.0f32; 12]);
        (alert[0], date[0], alert[5], date[5]) = (4.0, 366.0, 2.0, 548.0);
        let (a, d) = (dir.join("t_alert.tif"), dir.join("t_alertDate.tif"));
        image(&a, &[("", None, alert)]);
        image(&d, &[("", None, date)]);
        let job = |out: &str| {
            json!({ "tool": "official_alerts", "source": "glad-s2", "files": [a, d], "like": a,
                "output_dir": dir.join(out) })
        };
        let e = operation(&dir, job("all"));
        let years = band_of(&path_of(&e, "date"), 1);
        assert_eq!(years[0], 2020.0);
        assert!((years[5] - (2020.0 + 182.0 / 366.0)).abs() < 1e-3, "{years:?}");
        assert_eq!(years.iter().filter(|v| v.is_finite()).count(), 2);
        let confidence = band_of(&path_of(&e, "confidence"), 1);
        assert_eq!((confidence[0], confidence[5], confidence[1]), (4.0, 2.0, 0.0), "{confidence:?}");
        assert_eq!(result_of(&e)["pixels_with_alert"], 2);
        assert!(warnings(&e).is_empty());
        // a lowest confidence, a window of dates
        for (key, value) in [("min_confidence", json!(3)), ("end", json!("2020-03-01"))] {
            let mut j = job(key);
            j[key] = value;
            let e = operation(&dir, j);
            assert_eq!(result_of(&e)["pixels_with_alert"], 1, "{key}");
        }
        // against a map of change: one pixel in both
        let mut change = vec![0.0f32; 12];
        (change[0], change[1]) = (2020.1, 2020.1);
        let map = dir.join("change.tif");
        image(&map, &[("", None, change)]);
        let mut j = job("compared");
        j["map"] = json!(map);
        j.as_object_mut().unwrap().remove("like");
        let e = operation(&dir, j);
        let agreement = band_of(&path_of(&e, "agreement"), 1);
        assert!(agreement[0] != agreement[1] && agreement[1] != agreement[5], "{agreement:?}");
        assert!(std::fs::read_to_string(path_of(&e, "summary")).unwrap().lines().count() > 1);
        assert_eq!(result_of(&e)["comparison"]["map_dates"], "decimal years (2019.5, 2019)");
        // polygons with a date
        let features = dir.join("polygons.geojson");
        std::fs::write(
            &features,
            std::fs::read_to_string(halves(&dir))
                .unwrap()
                .replace("\"kind\":\"a\"", "\"kind\":\"2021-05-02\"")
                .replace("\"kind\":\"b\"", "\"kind\":\"\""),
        )
        .unwrap();
        let e = operation(
            &dir,
            json!({ "tool": "official_alerts", "source": "vector", "vector": features, "date_field": "kind",
                "like": a, "output_dir": dir.join("vector") }),
        );
        let years = band_of(&path_of(&e, "date"), 1);
        assert!(years[0] > 2021.3 && years[0] < 2021.4 && years[3].is_nan(), "{years:?}");
        assert_eq!(warnings(&e), ["1 features without a date or a geometry were left out"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Two dates of Sentinel-2's red, green, blue and NIR (reflectance).
    fn rgbn(dir: &Path) -> String {
        let series = dir.join("s2");
        std::fs::create_dir_all(&series).unwrap();
        for (k, day) in ["2020-01-15", "2020-02-15", "2020-03-15", "2020-04-15"].iter().enumerate() {
            let bands: Vec<(&str, Option<f64>, Vec<f32>)> = ["red", "green", "blue", "nir"]
                .iter()
                .enumerate()
                .map(|(b, n)| (*n, None, vec![0.05 * (b + 1) as f32 + 0.01 * k as f32; 12]))
                .collect();
            image(&series.join(format!("{day}.tif")), &bands);
        }
        series.to_string_lossy().into_owned()
    }

    #[test]
    fn fields_without_weights_say_what_to_download() {
        setup();
        let dir = temp("ops-fields");
        let series = rgbn(&dir);
        // (a machine that has the checkpoint runs it instead: nothing to check)
        let cache = crate::settings::app_data_dir().join("weights");
        if janus_ml::fieldnet::cached(&cache, janus_ml::fieldnet::checkpoint("trazo1").unwrap()).is_none() {
            let job = json!({ "tool": "delineate_fields", "series": series, "model": "trazo1",
                "output_dir": dir.join("out") });
            let (code, lines) = answer("run", &[&job_file(&dir, "job.json", &job)]);
            let last = lines.last().unwrap();
            assert!(code == 1 && last.contains("download to true") && last.contains("204 MB"), "{last}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A real run with the checkpoint of this machine (`cargo test -- --ignored`, JANUS_FIELDS_SERIES a
    /// Sentinel-2 series): parcels and maps.
    #[test]
    #[ignore]
    fn fields_are_delineated_with_the_checkpoint() {
        setup();
        let dir = temp("ops-fields-real");
        let series = std::env::var("JANUS_FIELDS_SERIES").expect("JANUS_FIELDS_SERIES");
        let e = operation(
            &dir,
            json!({ "tool": "delineate_fields", "series": series, "model": "trazo3", "gpu": false, "patch": 128,
                "season": "chosen", "a_start": "2000-01-01", "a_end": "2030-01-01", "b_start": "2000-01-01",
                "b_end": "2030-01-01", "window": [0, 0, 256, 256] }),
        );
        let r = result_of(&e);
        println!("{r}");
        assert!(Path::new(&path_of(&e, "parcels")).is_file() && Path::new(&path_of(&e, "class")).is_file());
        println!("{:?}", e.iter().filter(|e| e["event"] == "output").collect::<Vec<_>>());
    }

    #[test]
    fn a_tsa_chain_writes_what_its_tools_write_alone() {
        setup();
        let dir = temp("ops-tsa");
        let series = dated(&dir, "monthly", &[("2020-01-01", 1.0), ("2020-02-01", 2.0), ("2020-04-01", 4.0)], 1.0);
        let e = operation(
            &dir,
            json!({ "tool": "tsa_chain", "series": series, "steps": ["temporal_metrics", "polar_metrics"],
                "temporal_metrics": { "metrics": ["mean", "max"] } }),
        );
        let w = warnings(&e);
        assert!(w.len() == 1 && w[0].starts_with("Polar phenology"), "{w:?}");
        assert_eq!(result_of(&e)["steps"], json!(["temporal_metrics"]));
        let job = json!({ "tool": "temporal_metrics", "series": series, "output_dir": dir.join("alone"),
            "params": { "metrics": ["mean", "max"] } });
        let (code, lines) = answer("run", &[&job_file(&dir, "job.json", &job)]);
        assert_eq!(code, 0, "{lines:?}");
        let alone = events(&lines);
        let mut compared = 0;
        for o in alone.iter().filter(|e| e["event"] == "output") {
            let id = format!("temporal_metrics.{}", o["id"].as_str().unwrap());
            let mine = out_of(&e, &id);
            assert_eq!(band_of(mine["path"].as_str().unwrap(), 1), band_of(o["path"].as_str().unwrap(), 1), "{id}");
            compared += 1;
        }
        assert!(compared >= 2);
        assert_eq!(band_of(&path_of(&e, "temporal_metrics.m_max"), 1)[0], 4.0);
        assert!(std::fs::read_to_string(path_of(&e, "script")).unwrap().contains("temporal_metrics"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_ard_chain_writes_what_its_tools_write_alone() {
        setup();
        let dir = temp("ops-ard");
        let series = dir.join("six");
        std::fs::create_dir_all(&series).unwrap();
        for (k, day) in ["2020-01-01", "2020-02-01"].iter().enumerate() {
            let bands: Vec<(&str, Option<f64>, Vec<f32>)> = ["blue", "green", "red", "nir", "swir1", "swir2"]
                .iter()
                .enumerate()
                .map(|(b, n)| (*n, None, vec![0.04 * (b + 1) as f32 + 0.01 * k as f32; 12]))
                .collect();
            image(&series.join(format!("{day}.tif")), &bands);
        }
        let e =
            operation(&dir, json!({ "tool": "ard_chain", "series": series, "steps": ["tasseled_cap", "improphe"] }));
        let w = warnings(&e);
        assert!(w.len() == 1 && w[0].contains("choose the coarse series"), "{w:?}");
        let job = json!({ "tool": "tasseled_cap", "series": series, "output_dir": dir.join("alone") });
        let (code, lines) = answer("run", &[&job_file(&dir, "job.json", &job)]);
        assert_eq!(code, 0, "{lines:?}");
        let mut compared = 0;
        for o in events(&lines).iter().filter(|e| e["event"] == "output") {
            let id = format!("tasseled_cap.{}", o["id"].as_str().unwrap());
            let mine = out_of(&e, &id);
            assert_eq!(mine["kind"], "series");
            assert_eq!(band_of(mine["path"].as_str().unwrap(), 2), band_of(o["path"].as_str().unwrap(), 2), "{id}");
            compared += 1;
        }
        assert_eq!(compared, 3);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
