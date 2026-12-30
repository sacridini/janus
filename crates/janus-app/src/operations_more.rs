//! The operations that run what a window of Janus runs (official alerts, field delineation, the FORCE chains),
//! through the same functions; a child of operations.rs.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use gdal::spatial_ref::SpatialRef;
use janus_cube::CubeInfo;
use janus_geo::ogc::{FeatureRequest, Service};
use janus_ml::fieldnet;
use janus_ml::fields::{self, FieldBands, Parcels, Season};
use janus_ml::fields_train::FieldModel;
use janus_validation::alerts::{
    self, AGREEMENT_CLASSES, AlertsOnGrid, CompareOptions, DateCode, NO_DAY, Product, parse_day, ymd,
};
use janus_validation::{Grid, read_grid};
use janus_zeit::manifest;
use serde_json::{Map, Value, json};

use super::{Call, R, Server, dst_of, out_dir, output, strings, window_of};
use crate::ard::{self, ArdInput};
use crate::chain::{Chain, ChainInput, ChainStep};
use crate::tsa;
use crate::zeit::JobLog;

type Answer = R<(Vec<Value>, Value)>;

/// Completes a descriptor of operations.json with what comes from the code: a chain's steps (the window's ids,
/// names and defaults) and their tools' parameters (the manifest's).
pub(super) fn complete(op: &mut Value) {
    match op["id"].as_str() {
        Some("tsa_chain") => {
            let steps: Vec<(&str, &str)> = tsa::STEPS.iter().map(|s| (s.0, s.1)).collect();
            chain_params(op, &steps, &tsa::TsaUi::default().on);
        }
        Some("ard_chain") => {
            let steps: Vec<(&str, &str)> = ard::STEPS.iter().map(|s| (s.0, s.1)).collect();
            chain_params(op, &steps, &ard::ArdUi::default().on);
            // the bands NBAR, the adjustment and Tasseled Cap read, when their names do not say
            let roles = ard::NBAR_ROLES.iter().chain(&ard::ANGLES).map(|r| {
                json!({ "id": format!("roles.{r}"), "label": format!("Band number of {r}"), "type": "int", "min": 1,
                    "optional": true, "advanced": true, "help": "Empty: found by the bands' names." })
            });
            op["params"].as_array_mut().expect("params").extend(roles);
        }
        _ => {}
    }
}

/// `steps` after the series, then each step's parameters as "<tool>.<param>" (the first two shown, the rest under
/// advanced), shown when the step is chosen. A series parameter (ImproPhe's coarse one) is the operation's own.
fn chain_params(op: &mut Value, steps: &[(&str, &str)], on: &[bool]) {
    let ids: Vec<&str> = steps.iter().map(|s| s.0).collect();
    let mut params = vec![json!({
        "id": "steps", "label": "Steps", "type": "multi", "options": ids,
        "labels": steps.iter().map(|s| s.1).collect::<Vec<_>>(),
        "default": ids.iter().zip(on).filter(|(_, on)| **on).map(|(id, _)| *id).collect::<Vec<_>>(),
        "optional": true, "help": "Run in this order.",
    })];
    for (id, name) in steps {
        let Some(tool) = manifest().tool(id) else { continue };
        for (k, p) in tool.params.iter().filter(|p| p.kind != "series").enumerate() {
            let mut v = serde_json::to_value(p).expect("a parameter");
            let o = v.as_object_mut().expect("an object");
            o.remove("any_crs");
            // what the manifest says of the window's chart is left out
            let help: Vec<&str> = p.help.split_inclusive(". ").filter(|s| !s.contains("chart")).collect();
            o.insert("help".into(), json!(help.concat().trim()));
            if p.default.is_null() {
                o.remove("default");
            }
            o.insert("id".into(), json!(format!("{id}.{}", p.id)));
            o.insert("label".into(), json!(format!("{name}: {}", p.label)));
            o.insert("optional".into(), json!(true));
            if k >= 2 {
                o.insert("advanced".into(), json!(true));
            }
            o.insert("when".into(), json!({ "steps": [id] }));
            params.push(v);
        }
    }
    let list = op["params"].as_array_mut().expect("params");
    list.splice(1..1, params);
}

/// A day given as YYYY-MM-DD, in days since 1970.
fn day_of(a: &Value, key: &str) -> R<Option<i32>> {
    a[key].as_str().map(|s| parse_day(s).ok_or(format!("{key}: a day as YYYY-MM-DD, not {s:?}"))).transpose()
}

/// The alerts' own pixel: GLAD-S2's, RADD's and the integrated ones about 10 m, the others about 30 m.
fn pixel_of(product: Option<Product>) -> f64 {
    match product {
        Some(Product::GladS2 | Product::Radd | Product::Integrated) => 0.0001,
        _ => 0.00025,
    }
}

/// A grid in longitude and latitude over a box.
fn box_grid(b: &[f64], pixel: f64) -> R<Grid> {
    let [w, s, e, n] = <[f64; 4]>::try_from(b.to_vec()).map_err(|_| "bbox_lonlat: west, south, east, north")?;
    if !(w < e && s < n) {
        return Err("bbox_lonlat: west, south, east, north, in that order".into());
    }
    let (cols, rows) = (((e - w) / pixel).ceil().max(1.0), ((n - s) / pixel).ceil().max(1.0));
    if cols * rows > 4e8 {
        return Err(format!("bbox_lonlat: {cols} x {rows} pixels are too many: a smaller area, or a larger pixel_deg"));
    }
    let wkt = SpatialRef::from_epsg(4326).and_then(|s| s.to_wkt()).map_err(|e| e.to_string())?;
    Ok(Grid { w: cols as usize, h: rows as usize, gt: [w, pixel, 0.0, n, 0.0, -pixel], has_gt: true, wkt })
}

impl Server {
    /// Validation > Alerts without a window: the alerts on a grid, their first date and class, and, given a map of
    /// change, the comparison.
    pub(super) fn official_alerts(&self, a: &Value, c: &Call) -> Answer {
        let op = super::find("official_alerts").expect("its descriptor");
        let source = a["source"].as_str().unwrap_or("deter-amz");
        let product = Product::from_id(source);
        if product.is_none() && !["deter-amz", "deter-cerrado", "vector"].contains(&source) {
            return Err(format!(
                "source: deter-amz, deter-cerrado, vector, glad-l, glad-s2, radd or integrated, not {source:?}"
            ));
        }
        let (start, end) = (day_of(a, "start")?, day_of(a, "end")?);
        let (from, to) = (start.unwrap_or(i32::MIN + 1), end.unwrap_or(i32::MAX));
        if to < from {
            return Err("end is before start".into());
        }
        let map = a["map"].as_str();
        let code = match a["map_dates"].as_str().unwrap_or("auto") {
            "auto" => DateCode::Auto,
            "decimal" => DateCode::DecimalYear,
            "yearday" => DateCode::YearDay,
            "ymd" => DateCode::Ymd,
            "days" => DateCode::Days1970,
            d => return Err(format!("map_dates: auto, decimal, yearday, ymd or days, not {d:?}")),
        };
        let bbox: Vec<f64> = a["bbox_lonlat"].as_array().into_iter().flatten().filter_map(Value::as_f64).collect();
        let grid = match map.or_else(|| a["like"].as_str()) {
            Some(p) => read_grid(p)?,
            None if !bbox.is_empty() => box_grid(&bbox, a["pixel_deg"].as_f64().unwrap_or_else(|| pixel_of(product)))?,
            None => return Err("like, map or bbox_lonlat: the grid of the alerts' maps".into()),
        };
        let mut warnings: Vec<String> = vec![];
        if map.is_some() && a["like"].as_str().is_some() {
            warnings.push("like was not used: the alerts are on the grid of the map of change".into());
        }
        let dir = out_dir(a, "official_alerts")?;
        let mut outputs = vec![];
        let mut on_grid: AlertsOnGrid = match (source, product) {
            (_, Some(product)) => {
                let mut files = strings(&a["files"]);
                files.retain(|f| !f.is_empty());
                let files = if files.is_empty() {
                    alerts::remote_supported(product)?;
                    alerts::remote_files(product, alerts::lonlat_bounds(&grid)?, from, to)?
                } else {
                    crate::alerts_ui::pair_files(product, &files)
                };
                if product.two_files() && files.iter().any(|f| f.date.is_empty()) {
                    return Err(format!("{}: each alert file needs its file of dates", product.name()));
                }
                let n = files.len();
                alerts::alerts_from_rasters(product, &files, &grid, self.threads, &|k| {
                    c.progress(0.05 + 0.7 * k as f64 / n.max(1) as f64, &format!("reading file {} of {n}", k + 1));
                })?
            }
            ("vector", None) => {
                let path = a["vector"].as_str().ok_or("vector: the alerts' polygons")?;
                let date = a["date_field"].as_str().ok_or("date_field: the field of the alerts' date")?;
                c.progress(0.2, "placing the alerts on the grid");
                alerts::alerts_from_vector(
                    path,
                    a["layer"].as_str().unwrap_or(""),
                    date,
                    a["class_field"].as_str().unwrap_or(""),
                    &grid,
                )?
            }
            (deter, None) => {
                let preset = &crate::alerts_ui::deter_presets()[usize::from(deter == "deter-cerrado")];
                let req = FeatureRequest {
                    service: Service::Wfs,
                    url: preset.url.clone(),
                    layer: preset.layer.clone(),
                    bbox: Some(alerts::lonlat_bounds(&grid)?),
                    date_field: preset.date_field.clone(),
                    from: start.map_or(String::new(), ymd),
                    to: end.map_or(String::new(), ymd),
                    filter: String::new(),
                    max_features: 0,
                    capabilities: None,
                };
                let got = janus_geo::ogc::fetch_cached(
                    &req,
                    &crate::web_layers::cache_dir(),
                    crate::web_layers::CACHE_AGE_S,
                    &|f, m| c.progress(0.6 * f, m),
                    &c.stop,
                )?;
                if got.capped {
                    warnings.push(format!("only the first {} polygons were fetched", got.features));
                }
                let path = got.path.to_string_lossy().into_owned();
                // (a copy: the file fetched stays in Janus's cache)
                let copy = dir.join("alert_polygons.gpkg");
                std::fs::copy(&got.path, &copy).map_err(|e| format!("{}: {e}", copy.display()))?;
                outputs.push(output(op, "polygons", copy.to_string_lossy().into_owned()));
                alerts::alerts_from_vector(&path, &got.layer, &preset.date_field, &preset.class_field, &grid)?
            }
        };
        if on_grid.skipped > 0 {
            warnings.push(format!("{} features without a date or a geometry were left out", on_grid.skipped));
        }
        if product.is_some() {
            let lowest = a["min_confidence"].as_u64().unwrap_or(1).max(1) as usize;
            if lowest > on_grid.classes.len() {
                return Err(format!("min_confidence: 1 to {} for this product", on_grid.classes.len()));
            }
            for (day, class) in on_grid.day.iter_mut().zip(&on_grid.class) {
                if (*class as usize) + 1 < lowest {
                    *day = NO_DAY;
                }
            }
        }
        // the first alert of each pixel, where its date is in the window
        let kept = |d: i32| d != NO_DAY && d >= from && d <= to;
        let n = grid.w * grid.h;
        let mut years = vec![f32::NAN; n];
        let mut classes = vec![0u8; n];
        let mut counts = vec![0usize; on_grid.classes.len()];
        let (mut first, mut last) = (i32::MAX, i32::MIN);
        for i in 0..n {
            let d = on_grid.day[i];
            if kept(d) {
                years[i] = alerts::decimal_year(d) as f32;
                let k = (on_grid.class[i] as usize).min(253);
                classes[i] = k as u8 + 1;
                if let Some(count) = counts.get_mut(k) {
                    *count += 1;
                }
                (first, last) = (first.min(d), last.max(d));
            }
        }
        let pixels: usize = counts.iter().sum();
        if pixels == 0 {
            warnings.push("no alert in the area and dates".into());
        }
        c.progress(0.8, "writing the maps");
        let path = |name: &str| dir.join(name).to_string_lossy().into_owned();
        let date = path("alert_date.tif");
        alerts::write_f32(&date, &grid, &years)?;
        outputs.push(output(op, "date", date));
        let names: Vec<&str> = on_grid.classes.iter().map(String::as_str).collect();
        let confidence = path("alert_class.tif");
        alerts::write_u8(&confidence, &grid, &classes, &names)?;
        let mut e = output(op, "confidence", confidence);
        e["classes"] = json!(on_grid.classes);
        outputs.push(e);
        let mut comparison = Value::Null;
        if let Some(map) = map {
            c.progress(0.85, "comparing with the map of change");
            let (map_grid, change, used) = alerts::read_change_map_as(map, code, self.threads)?;
            if !change.iter().any(|v| v.is_finite()) {
                return Err(format!("no dates in the map read as {}", used.name()));
            }
            on_grid.grid = map_grid;
            let options = CompareOptions { from, to, bin_days: a["bin_days"].as_i64().unwrap_or(30).max(1) as i32 };
            let cmp = alerts::compare(&change, &on_grid, &options);
            // the summary, the classes, every alert, the lags, then the agreement map
            let files = cmp.export(&dir, "alerts", map, &on_grid)?;
            for (id, file) in ["summary", "classes", "alerts", "lags", "agreement"].into_iter().zip(&files) {
                let mut e = output(op, id, file.clone());
                if id == "agreement" {
                    e["classes"] = json!(AGREEMENT_CLASSES);
                }
                outputs.push(e);
            }
            let summary: Map<String, Value> =
                cmp.summary().into_iter().map(|(k, v)| (k.to_string(), json!(v))).collect();
            comparison = json!({ "map_dates": used.name(), "summary": summary });
        }
        let day = |d: i32| if pixels == 0 { Value::Null } else { json!(ymd(d)) };
        let result = json!({
            "source": on_grid.source,
            "pixels_with_alert": pixels,
            "by_class": on_grid.classes.iter().zip(&counts).map(|(c, n)| json!({ "class": c, "pixels": n }))
                .collect::<Vec<_>>(),
            "first": day(first),
            "last": day(last),
            "comparison": comparison,
            "folder": dir,
            "warnings": warnings,
        });
        Ok((outputs, result))
    }

    /// Tools > Classification > Field delineation without a window: its network on the series, the parcels.
    pub(super) fn delineate_fields(&self, a: &Value, c: &Call) -> Answer {
        use crate::fields_ui::{Choice, Spec};
        let op = super::find("delineate_fields").expect("its descriptor");
        let info = self.series(&a["series"])?;
        FieldBands::of(&info)?;
        let model = a["model"].as_str().unwrap_or("trazo3");
        let choice = if model == "file" {
            let p = a["model_file"].as_str().ok_or("model_file: a .janusfields file")?;
            Choice::File(PathBuf::from(p), FieldModel::read_header(Path::new(p))?)
        } else {
            let ck = fieldnet::checkpoint(model)
                .ok_or(format!("model: trazo3, trazosa, trazo2, trazo1, ftw-b3 or file, not {model:?}"))?;
            let cache = crate::settings::app_data_dir().join("weights");
            if !a["download"].as_bool().unwrap_or(false) && fieldnet::cached(&cache, ck).is_none() {
                return Err(format!(
                    "the weights of {} are not on this machine: set download to true to download them once ({} MB, \
                     CC-BY-4.0, {}), or set JANUS_WEIGHTS to a folder with fields_{}.ckpt",
                    ck.title, ck.mb, ck.url, ck.id
                ));
            }
            Choice::Checkpoint(ck)
        };
        let season = match a["season"].as_str().unwrap_or("found") {
            "found" => None,
            "chosen" => {
                let window = |w: &str| -> R<Vec<usize>> {
                    let (from, to) = (day_of(a, &format!("{w}_start"))?, day_of(a, &format!("{w}_end"))?);
                    let (Some(from), Some(to)) = (from, to) else {
                        return Err(format!("{w}_start and {w}_end: the window's first and last day"));
                    };
                    let dates = fields::dates_between(&info, i64::from(from), i64::from(to));
                    if dates.is_empty() {
                        return Err(format!("{w}_start to {w}_end: the series has no date there"));
                    }
                    Ok(dates)
                };
                Some(Season { a: window("a")?, b: window("b")? })
            }
            s => return Err(format!("season: found or chosen, not {s:?}")),
        };
        let method = match a["parcels"].as_str().unwrap_or("watershed") {
            "watershed" => Parcels::Watershed,
            "interiors" => Parcels::Interiors,
            p => return Err(format!("parcels: watershed or interiors, not {p:?}")),
        };
        let patch = a["patch"].as_u64().or_else(|| a["patch"].as_str()?.parse().ok()).unwrap_or(256) as usize;
        let year = a["year"].as_i64().map_or_else(|| crate::fields_ui::best_year(&info, &choice), |y| y as i32);
        let window = window_of(&info, a)?;
        let dir = out_dir(a, "delineate_fields")?;
        let gpkg = dst_of(a, "delineate_fields", "fields_parcels.gpkg")?;
        let spec = Spec {
            info,
            window,
            model: choice,
            year,
            season,
            half: a["half_days"].as_i64().unwrap_or(21).clamp(5, 90),
            method,
            core: a["seed_percent"].as_u64().unwrap_or(50).clamp(10, 95) as u8,
            min_area_ha: a["min_area_ha"].as_f64().unwrap_or(0.05),
            simplify_m: a["simplify_m"].as_f64().unwrap_or(15.0),
            gpu: a["gpu"].as_bool().unwrap_or(true),
            patch,
            dir: dir.clone(),
            stem: "fields".into(),
        };
        let log = JobLog { path: dir.join("job.log"), t0: Instant::now() };
        log.write(&format!("=== Field delineation\nwindow: {window:?}\n"));
        let (maps, window) = crate::fields_ui::run(&spec, &gpkg, &log, &|f, m| c.progress(f, m), &c.stop)?;
        let parcels = {
            use gdal::vector::LayerAccess;
            let ds = gdal::Dataset::open(&gpkg).map_err(|e| format!("{}: {e}", gpkg.display()))?;
            ds.layer(0).map_or(0, |l| l.feature_count())
        };
        let mut outputs = vec![output(op, "parcels", gpkg.to_string_lossy().into_owned())];
        for m in &maps {
            let mut e = output(op, m["id"].as_str().unwrap_or(""), m["path"].clone());
            for key in ["classes", "class_colors", "hidden"] {
                if let Some(v) = m.get(key) {
                    e[key] = v.clone();
                }
            }
            outputs.push(e);
        }
        outputs.push(output(op, "parcel_ids", dir.join("fields_parcels.tif").to_string_lossy().into_owned()));
        let warnings: Vec<&str> = if parcels == 0 { vec!["no parcel was found in the area"] } else { vec![] };
        let result =
            json!({ "parcels": parcels, "model": model, "window": window, "folder": dir, "warnings": warnings });
        Ok((outputs, result))
    }

    /// What a chain starts from: the series, its roles (the job's `roles` over the names'), the window, the steps
    /// chosen (in the chain's order) with their parameters.
    fn chain_start(&self, a: &Value, id: &str, order: &[&'static str]) -> R<(Vec<ChainStep>, ChainInput)> {
        let info = self.series(&a["series"])?;
        let inputs: Vec<String> = match &a["series"] {
            Value::String(p) => vec![p.clone()],
            s => strings(&s["paths"]).into_iter().chain(s["path"].as_str().map(String::from)).collect(),
        };
        let chosen = match &a["steps"] {
            Value::Null => {
                let op = super::find(id).expect("its descriptor");
                let steps = super::list(op, "params").iter().find(|p| p["id"] == "steps").expect("steps");
                strings(&steps["default"])
            }
            v => strings(v),
        };
        if let Some(bad) = chosen.iter().find(|s| !order.contains(&s.as_str())) {
            return Err(format!("steps: {}, not {bad:?}", order.join(", ")));
        }
        let steps: Vec<ChainStep> = order
            .iter()
            .filter(|s| chosen.iter().any(|c| c == *s))
            .filter_map(|s| {
                let params: BTreeMap<String, Value> =
                    a[*s].as_object().into_iter().flatten().map(|(k, v)| (k.clone(), v.clone())).collect();
                manifest().tool(s).map(|tool| ChainStep { tool, params })
            })
            .collect();
        if steps.is_empty() {
            return Err("steps: choose one at least".into());
        }
        let mut roles = crate::zeit::guess_roles(&info);
        for (k, v) in a["roles"].as_object().into_iter().flatten() {
            roles.insert(k.clone(), v.as_i64().ok_or(format!("roles: {k} is a band number"))? as i32);
        }
        let window = window_of(&info, a)?;
        let whole = window == [0, 0, info.width, info.height];
        let input = ChainInput {
            name: crate::zeit::series_name(&info, &inputs),
            inputs,
            roles,
            window,
            scope: if whole { "Whole image" } else { "Area" }.into(),
            scope_index: if whole { 0 } else { 1 },
            map_t: info.t().saturating_sub(1),
            threads: self.threads,
            info,
        };
        Ok((steps, input))
    }

    /// Time series analysis (tsa.rs) without its window.
    pub(super) fn tsa_chain(&self, a: &Value, c: &Call) -> Answer {
        let order: Vec<&'static str> = tsa::STEPS.iter().map(|s| s.0).collect();
        let (steps, input) = self.chain_start(a, "tsa_chain", &order)?;
        let root = out_dir(a, "tsa_chain")?;
        let chain = tsa::run_chain(&steps, &input, &root, &|f, m| c.progress(f, m), &c.stop)?;
        let code = tsa::chain_code(&steps, &chain.skipped, &input, &root.join("python").to_string_lossy());
        chain_answer("tsa_chain", &root, chain, code)
    }

    /// Analysis-ready data (ard.rs) without its window.
    pub(super) fn ard_chain(&self, a: &Value, c: &Call) -> Answer {
        let order: Vec<&'static str> = ard::STEPS.iter().map(|s| s.0).collect();
        let (steps, chain_input) = self.chain_start(a, "ard_chain", &order)?;
        let coarse: Option<(String, Arc<CubeInfo>)> = match a.get("coarse") {
            None => None,
            Some(v) => {
                let info = self.series(v)?;
                let inputs: Vec<String> = v.as_str().map(String::from).into_iter().collect();
                Some((crate::zeit::series_name(&info, &inputs), info))
            }
        };
        let input = ArdInput { chain: chain_input, coarse };
        let root = out_dir(a, "ard_chain")?;
        let chain = ard::run_chain(&steps, &input, &root, &|f, m| c.progress(f, m), &c.stop)?;
        let code = ard::chain_code(&steps, &chain.skipped, &input, &root.join("python").to_string_lossy());
        chain_answer("ard_chain", &root, chain, code)
    }
}

/// A chain's answer: an output event for every file or series the steps wrote ("<tool>.<output>", from the step's
/// folder NN_tool), the chain's Python, the steps left out as warnings.
fn chain_answer(id: &str, root: &Path, chain: Chain, code: R<String>) -> Answer {
    let op = super::find(id).expect("its descriptor");
    let mut outputs = vec![];
    let mut ran: Vec<String> = vec![];
    for o in &chain.result.outputs {
        let path = o["path"].as_str().unwrap_or("");
        let tool = Path::new(path)
            .strip_prefix(root)
            .ok()
            .and_then(|p| p.components().next())
            .and_then(|d| Some(d.as_os_str().to_string_lossy().split_once('_')?.1.to_string()))
            .unwrap_or_default();
        if !ran.contains(&tool) {
            ran.push(tool.clone());
        }
        let series = o["series"].as_bool() == Some(true);
        let raster = [".tif", ".vrt"].iter().any(|x| path.ends_with(x));
        let kind = if series {
            "series"
        } else if raster {
            "raster"
        } else {
            "file"
        };
        let mut e = json!({
            "id": format!("{tool}.{}", o["id"].as_str().unwrap_or("")),
            "name": o["name"].as_str().or(o["id"].as_str()),
            "path": path,
            "kind": kind,
        });
        for key in ["unit", "colormap", "classes", "range", "series"] {
            if let Some(v) = o.get(key).filter(|v| !v.is_null()) {
                e[key] = v.clone();
            }
        }
        // what the window keeps from the layers
        if o["no_layer"].as_bool() == Some(true) {
            e["hidden"] = json!(true);
        }
        outputs.push(e);
    }
    let warnings: Vec<String> = chain
        .skipped
        .iter()
        .map(|(t, why)| format!("{} left out: {why}", manifest().tool(t).map_or(t.as_str(), |t| t.name.as_str())))
        .collect();
    if let Ok(code) = code {
        let p = root.join(crate::provenance::SCRIPT);
        if std::fs::write(&p, code).is_ok() {
            outputs.push(output(op, "script", p.to_string_lossy().into_owned()));
        }
    }
    let result = json!({
        "steps": ran,
        "window": chain.result.window,
        "folder": root,
        "warnings": warnings,
    });
    Ok((outputs, result))
}
