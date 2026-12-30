//! Janus's own operations for `janus run` (cli.rs): their descriptors (operations.json, the catalogue's
//! `operations`), the check of a job's keys, and the job turned into the arguments of the MCP server's handlers,
//! whose answer is told as output events. Saving a series, building one and building a VRT have their handlers here:
//! the MCP server has none. A child of mcp.rs: its helpers and its Server.

use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use janus_cube::inputs::{expand_inputs, is_raster_path};
use janus_cube::stac_vrt::sanitize;
use janus_ml::InputBand;
use serde_json::{Map, Value, json};

use super::{Call, R, Server, classified_warning, dst_of, out_dir, series_stem, strings, window_of};

#[path = "operations_more.rs"]
mod more;

static OPERATIONS: LazyLock<Vec<Value>> = LazyLock::new(|| {
    let mut ops: Vec<Value> = serde_json::from_str(include_str!("operations.json")).expect("operations.json");
    ops.iter_mut().for_each(more::complete);
    ops
});

/// Entries a list of an answer keeps in the `result` event.
const MAX_LIST: usize = 200;

/// The descriptors, in the catalogue's order.
pub(crate) fn all() -> &'static [Value] {
    &OPERATIONS
}

pub(crate) fn find(id: &str) -> Option<&'static Value> {
    all().iter().find(|o| o["id"] == id)
}

fn list<'a>(v: &'a Value, key: &str) -> &'a [Value] {
    v[key].as_array().map_or(&[], Vec::as_slice)
}

fn text(v: &Value) -> &str {
    v.as_str().unwrap_or_default()
}

/// An error naming a key of the job that the descriptor does not have.
fn check_keys(op: &Value, job: &Value) -> R<()> {
    let mut known = vec!["tool".to_string(), "output_dir".into(), "threads".into()];
    for p in list(op, "params") {
        match text(&p["type"]) {
            "extent" => known.extend(["window", "bbox", "bbox_lonlat"].map(String::from)),
            _ => known.push(text(&p["id"]).into()),
        }
    }
    known.extend(list(op, "outputs").iter().filter_map(|o| o["dst"].as_str().map(String::from)));
    let unknown = |key: &str| Err(format!("{} has no parameter {key:?} (janus tools --json)", text(&op["id"])));
    for (key, v) in job.as_object().into_iter().flatten() {
        if known.iter().any(|k| k == key) {
            continue;
        }
        // a nested one: "composite.method" is {"composite": {"method": ...}}
        let prefix = format!("{key}.");
        let Some(nested) = v.as_object().filter(|_| known.iter().any(|k| k.starts_with(&prefix))) else {
            return unknown(key);
        };
        for sub in nested.keys() {
            let full = format!("{prefix}{sub}");
            if !known.contains(&full) {
                return unknown(&full);
            }
        }
    }
    Ok(())
}

/// The job without what a form leaves empty (null, ""), so that the handlers take their defaults.
fn without_empty(v: &Value) -> Value {
    match v {
        Value::Object(o) => Value::Object(
            o.iter()
                .filter(|(_, v)| !v.is_null() && v.as_str() != Some(""))
                .map(|(k, v)| (k.clone(), without_empty(v)))
                .collect(),
        ),
        v => v.clone(),
    }
}

/// A list typed as text: its parts between commas.
fn split_list(a: &mut Value, key: &str) {
    if let Some(t) = a[key].as_str() {
        a[key] = json!(t.split(',').map(str::trim).filter(|s| !s.is_empty()).collect::<Vec<_>>());
    }
}

fn object(a: &mut Value) -> &mut Map<String, Value> {
    a.as_object_mut().expect("a job is an object")
}

/// The job's keys as the handler takes them.
fn arguments(id: &str, a: &mut Value) -> R<()> {
    match id {
        "stac_search" | "stac_series" => {
            if let Some(url) = object(a).remove("catalog_url") {
                a["catalog"] = url;
            }
            if id == "stac_search" {
                a["footprints"] = json!(true);
            } else {
                split_list(a, "bands");
                if a["mode"].is_null() {
                    a["mode"] = json!("download");
                }
            }
        }
        "regularize" => {
            let days = object(a).remove("step_days");
            match a["step"].as_str() {
                None if a["step"].is_null() => a["step"] = json!("month"),
                Some("days") => a["step"] = days.unwrap_or(json!(16)),
                _ => {}
            }
            let lambda = object(a).remove("lambda");
            if a["fill"] == "whittaker" {
                a["fill"] = json!(format!("whittaker:{}", lambda.and_then(|l| l.as_f64()).unwrap_or(10.0)));
            }
        }
        "speckle" => {
            let looks = object(a).remove("looks").and_then(|l| l.as_f64());
            if let (true, Some(looks)) = (a["filter"] == "lee", looks) {
                a["filter"] = json!(format!("lee:{looks}"));
            }
        }
        "warp" => {
            if let Some(e) = object(a).remove("extent_lonlat") {
                a["extent"] = e;
                a["extent_srs"] = json!("EPSG:4326");
            }
        }
        "calculate" => {
            if let Some(o) = a.get_mut("options").and_then(Value::as_object_mut) {
                let days = o.remove("match_days").and_then(|d| d.as_f64());
                if let (Some("nearest"), Some(days)) = (o.get("matching").and_then(Value::as_str), days) {
                    o.insert("matching".into(), json!(format!("nearest:{days}")));
                }
            }
        }
        "tsa_chain" | "ard_chain" => split_list(a, "steps"),
        "train_classifier" => {
            if let Some(year) = a["presto_year"].as_str().and_then(|y| y.trim().parse::<i64>().ok()) {
                a["presto_year"] = json!(year);
            }
        }
        "rasterize" => {
            let field = object(a).remove("field");
            if a["burn"] == "attribute" {
                a["burn"] = field.ok_or("field: the vector's field to burn")?;
            }
        }
        "tune_tool" => {
            split_list(a, "vary");
            a["tool"] = object(a).remove("change_tool").unwrap_or(json!("landtrendr"));
        }
        _ => {}
    }
    Ok(())
}

/// A list of an answer cut to MAX_LIST entries, at any depth.
fn cut(v: &mut Value) {
    match v {
        Value::Array(a) => {
            a.truncate(MAX_LIST);
            a.iter_mut().for_each(cut);
        }
        Value::Object(o) => o.values_mut().for_each(cut),
        _ => {}
    }
}

/// An output's event (without "event"): the descriptor's name, kind, unit and colormap.
fn output(op: &Value, id: &str, path: impl Into<Value>) -> Value {
    let d = list(op, "outputs").iter().find(|o| o["id"] == id).expect("an output of the descriptor");
    let mut e = json!({ "id": id, "name": d["name"], "path": path.into(), "kind": d["kind"] });
    for key in ["unit", "colormap"] {
        if let Some(v) = d.get(key) {
            e[key] = v.clone();
        }
    }
    if d["kind"] == "vector" {
        e["vector"] = json!(true);
    }
    e
}

/// The event of a series: its folder when every raster in it is one of `files`, else `wildcard` (or one made of the
/// names' common beginning and their extension).
fn series_output(op: &Value, id: &str, files: &[String], wildcard: Option<&str>) -> R<Value> {
    let first = files.first().ok_or("no file was written")?;
    let dir = Path::new(first).parent().unwrap_or(Path::new("."));
    let names: Vec<String> =
        files.iter().filter_map(|f| Some(Path::new(f).file_name()?.to_string_lossy().into_owned())).collect();
    let others = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?.flatten().any(|f| {
        let p = f.path();
        p.is_file() && is_raster_path(&p) && !names.contains(&f.file_name().to_string_lossy().into_owned())
    });
    let path = match (others, wildcard) {
        (false, _) => dir.to_path_buf(),
        (true, Some(w)) => PathBuf::from(w),
        (true, None) => {
            let common = names.iter().skip(1).fold(names[0].clone(), |c, n| {
                c.chars().zip(n.chars()).take_while(|(a, b)| a == b).map(|(a, _)| a).collect()
            });
            // up to the last "_", not into the dates
            let stem = common.rfind('_').map_or("", |i| &common[..=i]);
            let ext = Path::new(first).extension().map_or("tif".into(), |e| e.to_string_lossy().into_owned());
            dir.join(format!("{stem}*.{ext}"))
        }
    };
    let mut e = output(op, id, path.to_string_lossy().into_owned());
    e["series"] = json!(true);
    e["files"] = json!(files.len());
    e["first"] = json!(first);
    Ok(e)
}

/// The rasters of "files" and "folder".
fn input_files(a: &Value) -> R<Vec<String>> {
    let mut v = strings(&a["files"]);
    v.extend(a["folder"].as_str().map(String::from));
    let files = expand_inputs(&v);
    if files.is_empty() {
        return Err("files or folder: the rasters to join".into());
    }
    Ok(files)
}

/// The name of what is built of loose files: the folder's, else `otherwise`.
fn built_name(a: &Value, otherwise: &str) -> String {
    let folder = a["folder"].as_str().and_then(|f| Path::new(f).file_name()).map(|n| n.to_string_lossy().into_owned());
    sanitize(a["name"].as_str().map(String::from).or(folder).as_deref().unwrap_or(otherwise))
}

/// The footprints of a search as a table by date: the scenes, their mean cloud.
fn scenes_csv(footprints: &str) -> R<String> {
    let data = std::fs::read_to_string(footprints).map_err(|e| format!("{footprints}: {e}"))?;
    let data: Value = serde_json::from_str(&data).map_err(|e| format!("{footprints}: {e}"))?;
    let mut days: std::collections::BTreeMap<&str, (usize, Vec<f64>)> = Default::default();
    for f in list(&data, "features") {
        let p = &f["properties"];
        let day = days.entry(text(&p["date"])).or_default();
        day.0 += 1;
        day.1.extend(p["cloud_cover"].as_f64());
    }
    let mut csv = String::from("date,items,cloud\n");
    for (date, (items, clouds)) in days {
        let cloud = if clouds.is_empty() {
            String::new()
        } else {
            format!("{:.1}", clouds.iter().sum::<f64>() / clouds.len() as f64)
        };
        csv += &format!("{date},{items},{cloud}\n");
    }
    Ok(csv)
}

impl Server {
    /// Runs the operation `op` on a job: its output events (without "event") and the handler's answer.
    pub(crate) fn run_operation(&self, op: &'static Value, job: &Value, c: &Call) -> R<(Vec<Value>, Value)> {
        let id = text(&op["id"]);
        check_keys(op, job)?;
        let mut a = without_empty(job);
        object(&mut a).remove("tool");
        object(&mut a).remove("threads");
        // the outputs' paths absolute, whatever the job says
        for o in list(op, "outputs") {
            let Some(key) = o["dst"].as_str() else { continue };
            if let Some(d) = a[key].as_str() {
                a[key] = json!(std::path::absolute(d).map_err(|e| format!("{d}: {e}"))?.to_string_lossy());
            }
        }
        arguments(id, &mut a)?;
        let mut outputs = vec![];
        let mut result = match id {
            "climate_data" | "stac_series" => {
                let r = if id == "climate_data" { self.climate_data(&a, c)? } else { self.stac_series(&a, c)? };
                let series = text(&r["series"]);
                let files = expand_inputs(&[series.to_string()]);
                // every date failed: the first one's reason
                if let (Some(why), true) = (r["failed"][0]["why"].as_str(), r["dates"] == 0) {
                    return Err(why.to_string());
                }
                let wildcard = series.contains('*').then_some(series);
                outputs.push(series_output(op, "series", &files, wildcard)?);
                r
            }
            "stac_search" => {
                let mut r = self.stac_search(&a, c)?;
                let footprints = text(&r["footprints"]).to_string();
                let csv = out_dir(&a, id)?.join("scenes.csv");
                std::fs::write(&csv, scenes_csv(&footprints)?).map_err(|e| format!("{}: {e}", csv.display()))?;
                r["csv"] = json!(csv);
                outputs.push(output(op, "footprints", footprints));
                outputs.push(output(op, "scenes", csv.to_string_lossy().into_owned()));
                r
            }
            "regularize" | "speckle" | "harmonize" | "build_series" => {
                let r = match id {
                    "regularize" => self.regularize(&a, c)?,
                    "speckle" => self.speckle(&a, c)?,
                    "harmonize" => self.harmonize(&a, c)?,
                    _ => self.build_series(&a, c)?,
                };
                outputs.push(series_output(op, "series", &strings(&r["files"]), None)?);
                r
            }
            "calculate" => {
                let r = self.calculate(&a, c)?;
                let files = strings(&r["files"]);
                match &files[..] {
                    [one] => outputs.push(output(op, "result", one.as_str())),
                    _ => outputs.push(series_output(op, "series", &files, None)?),
                }
                r
            }
            "warp" | "save_series" | "build_vrt" | "polygonize" | "rasterize" => {
                let r = match id {
                    "warp" => self.warp(&a, c)?,
                    "save_series" => self.save_series(&a, c)?,
                    "build_vrt" => self.build_vrt_file(&a, c)?,
                    "polygonize" => self.polygonize(&a, c)?,
                    _ => self.rasterize(&a, c)?,
                };
                let mut e = output(op, text(&list(op, "outputs")[0]["id"]), r["file"].clone());
                if id == "save_series" && a["format"].as_str().is_some_and(|f| f != "cog") {
                    e["kind"] = json!("file");
                }
                // class names only when the values are 1 to n: else they are in the result
                let classes = list(&r, "classes");
                if !classes.is_empty()
                    && classes.iter().enumerate().all(|(k, c)| c["value"].as_f64() == Some((k + 1) as f64))
                {
                    e["classes"] = classes.iter().map(|c| c["class"].clone()).collect();
                }
                outputs.push(e);
                r
            }
            "zonal" | "areas" | "vector_series" => {
                let r = match id {
                    "zonal" => self.zonal(&a, c)?,
                    "areas" => self.areas(&a, c)?,
                    _ => self.vector_series(&a, c)?,
                };
                outputs.push(output(op, "table", r["csv"].clone()));
                r
            }
            "train_classifier" => {
                let r = self.train_classifier(&a, c)?;
                outputs.push(output(op, "model", r["model"].clone()));
                if Path::new(text(&r["log"])).is_file() {
                    outputs.push(output(op, "log", r["log"].clone()));
                }
                r
            }
            "classify" => {
                let (applied, model, dir) = self.apply_model(&a, c)?;
                for o in &applied.outputs {
                    let mut e = output(op, text(&o["id"]), o["path"].clone());
                    for key in ["name", "unit", "colormap", "classes"] {
                        if let Some(v) = o.get(key) {
                            e[key] = v.clone();
                        }
                    }
                    outputs.push(e);
                }
                json!({
                    "warnings": classified_warning(&applied, &model).into_iter().collect::<Vec<_>>(),
                    "classes": model.header.classes.iter().map(|c| c.name.clone()).collect::<Vec<_>>(),
                    "window": applied.window,
                    "pixels_classified": applied.classified,
                    "folder": dir,
                })
            }
            "tune_tool" => {
                let r = self.tune_tool(&a, c)?;
                outputs.push(output(op, "report", r["file"].clone()));
                // a text instead of a path: why no script was written
                if Path::new(text(&r["python"])).is_file() {
                    outputs.push(output(op, "script", r["python"].clone()));
                }
                r
            }
            "official_alerts" => {
                let r = self.official_alerts(&a, c)?;
                outputs = r.0;
                r.1
            }
            "delineate_fields" => {
                let r = self.delineate_fields(&a, c)?;
                outputs = r.0;
                r.1
            }
            "tsa_chain" | "ard_chain" => {
                let r = if id == "tsa_chain" { self.tsa_chain(&a, c)? } else { self.ard_chain(&a, c)? };
                outputs = r.0;
                r.1
            }
            _ => return Err(format!("no operation {id:?}")),
        };
        cut(&mut result);
        Ok((outputs, result))
    }

    /// File > Save series as: one COG (a band a date), NetCDF or Zarr.
    fn save_series(&self, a: &Value, c: &Call) -> R<Value> {
        use janus_zeit::series_io::{SaveFormat, SaveOptions, save_series};
        let info = self.series(&a["series"])?;
        let (format, ext) = match a["format"].as_str().unwrap_or("cog") {
            "cog" => (SaveFormat::Cog, "tif"),
            "netcdf" => (SaveFormat::NetCdf, "nc"),
            "zarr" => (SaveFormat::Zarr, "zarr"),
            f => return Err(format!("format: cog, netcdf or zarr, not {f:?}")),
        };
        let dst = dst_of(a, "save_series", &format!("{}.{ext}", sanitize(&series_stem(&info))))?;
        // what is there is removed first: never one of the series' files, nor a folder that is not a Zarr
        let same = |p: &str| std::fs::canonicalize(p).ok().is_some_and(|p| std::fs::canonicalize(&dst).ok() == Some(p));
        let paths = match &a["series"] {
            Value::String(p) => vec![p.clone()],
            s => strings(&s["paths"]).into_iter().chain(s["path"].as_str().map(String::from)).collect(),
        };
        if paths.iter().chain(&expand_inputs(&paths)).any(|p| same(p)) {
            return Err(format!("{}: the series cannot be saved over itself", dst.display()));
        }
        if dst.is_dir() && !dst.join(".zgroup").is_file() && !dst.join("zarr.json").is_file() {
            return Err(format!("{}: a folder that is not a Zarr is there", dst.display()));
        }
        let opts = SaveOptions {
            format,
            window: Some(window_of(&info, a)?),
            all_bands: a["all_bands"].as_bool().unwrap_or(false),
            name: a["name"].as_str().map_or_else(|| InputBand::shown(&info).name, String::from),
            threads: self.threads,
        };
        let s = save_series(&info, &opts, &dst, &|f, m| c.progress(f, m), &c.stop)?;
        Ok(json!({ "file": dst, "dates": s.dates, "variables": s.variables }))
    }

    /// File > Build series: loose files into a file a date.
    fn build_series(&self, a: &Value, c: &Call) -> R<Value> {
        use janus_zeit::series_io::{BuildFormat, build, plan};
        let format = match a["format"].as_str().unwrap_or("vrt") {
            "vrt" => BuildFormat::Vrt,
            "cog" => BuildFormat::Cog,
            f => return Err(format!("format: vrt or cog, not {f:?}")),
        };
        let files = input_files(a)?;
        let p = plan(&files)?;
        if p.dates.is_empty() {
            let why = p.skipped.first().map_or(String::new(), |(f, w)| format!(" ({f}: {w})"));
            return Err(format!("no date to build from these files{why}"));
        }
        let dir = out_dir(a, "build_series")?;
        // the files built could take the names of those read
        let real = |p: &Path| std::fs::canonicalize(p).ok();
        if files.iter().any(|f| Path::new(f).parent().and_then(real) == real(&dir)) {
            return Err("output_dir: another folder than the files'".into());
        }
        let made = build(&p, &dir, &built_name(a, "series"), format, self.threads, &|f, m| c.progress(f, m), &c.stop)?;
        Ok(json!({
            "files": made,
            "folder": dir,
            "dates": p.dates.len(),
            "bands": p.bands,
            "skipped": p.skipped.iter().map(|(f, w)| json!({ "file": f, "why": w })).collect::<Vec<_>>(),
        }))
    }

    /// File > Build VRT: rasters into one VRT, a mosaic or a stack.
    fn build_vrt_file(&self, a: &Value, c: &Call) -> R<Value> {
        use janus_zeit::vrt_file::{VrtMode, plan, read_inputs, write};
        let mode = match a["mode"].as_str().unwrap_or("mosaic") {
            "mosaic" => VrtMode::Mosaic,
            "stack" => VrtMode::Stack,
            m => return Err(format!("mode: mosaic or stack, not {m:?}")),
        };
        let files = input_files(a)?;
        let (inputs, mut skipped) = read_inputs(&files, &|f, m| c.progress(f * 0.9, m), &c.stop);
        let p = plan(&inputs, mode);
        skipped.extend(p.skipped.clone());
        let dst = dst_of(a, "build_vrt", &format!("{}.vrt", built_name(a, "mosaic")))?;
        write(&p, &dst)?;
        Ok(json!({
            "file": dst,
            "files": p.files.len(),
            "bands": p.bands,
            "skipped": skipped.iter().map(|(f, w)| json!({ "file": f, "why": w })).collect::<Vec<_>>(),
        }))
    }
}
