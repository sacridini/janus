//! `janus tools` and `janus run <job.json>`: Zeit's tools without a window, for another program (a QGIS plugin, a
//! script). `tools --json` is the catalogue, one JSON object; `run` takes a job (the arguments of the MCP server's
//! `run_tool`, mcp.rs, which runs it) and tells how it goes as JSON lines: start, progress, an output each, then
//! done, or error (and the exit code 1).

use std::collections::BTreeMap;
use std::io::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use janus_zeit::{CATEGORIES, manifest};
use serde_json::{Value, json};

use crate::mcp::{Call, Server};

/// The version of what `tools` and `run` say: raised when a program reading them would have to change.
const PROTOCOL: u32 = 1;

/// The colours of each continuous colormap in the catalogue.
const COLOURS: usize = 33;

const RUN_USAGE: &str = "janus run job.json [--threads N]";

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

/// The command `args` name ("tools" or "run" first: cli_command.rs); the exit code.
pub fn main(args: &[String]) -> i32 {
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let out: Sink = Arc::new(Mutex::new(Box::new(std::io::stdout())));
    match args.split_first() {
        Some((c, rest)) if c == "tools" => tools(rest, cores, &out),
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
        "colormaps": colormaps,
    })
}

fn tools(args: &[String], cores: usize, out: &Sink) -> i32 {
    match args {
        [] => {
            for t in &manifest().tools {
                emit(out, &format!("{:<24} {:<40} {}", t.id, t.name, t.category));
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
    let id = job["tool"].as_str().ok_or("the job needs tool: a tool's id (janus tools)")?;
    let tool = manifest().tool(id).ok_or_else(|| format!("no tool {id:?} (janus tools)"))?;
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
    emit(
        out,
        &json!({ "event": "start", "tool": tool.id, "name": tool.name, "threads": threads, "cores": cores })
            .to_string(),
    );
    let told = out.clone();
    let call = Call::events(move |share, text| {
        let share = (share * 1000.0).round() / 1000.0;
        emit(&told, &json!({ "event": "progress", "share": share, "text": text }).to_string());
    });
    let done = Server::new(threads).run_zeit(&job, &call)?;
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
    }
    let seconds = (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0;
    emit(
        out,
        &json!({ "event": "done", "folder": done.folder, "window": done.result.window, "seconds": seconds })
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
        assert_eq!((code, lines.len()), (0, manifest().tools.len()));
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
    fn a_command_or_a_path() {
        let is = |args: &[&str]| is_command(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>());
        // "tools" and "run" are no paths where the tests run
        assert!(is(&["tools"]) && is(&["tools", "--json"]) && is(&["run", "job.json"]) && is(&["run"]));
        assert!(is(&["run", "--threads", "4", "JOB.JSON"]));
        assert!(!is(&[]) && !is(&["series.tif"]) && !is(&["mcp"]) && !is(&["--version"]));
    }
}
