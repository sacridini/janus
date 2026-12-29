//! The Time series analysis guide's screenshots (`--shots tsa SERIES OUT`; site/tsa.html), on real data: SERIES is a
//! multi-date EVI GeoTIFF (the guide's: 25 years of EVI every 16 days over 170 km of western France, EPSG:3035, whose
//! dates restart each January and so are irregular). The tour looks at the series and a pixel, goes through the window's
//! tabs, runs the chain (Interpolate, Temporal metrics, Fold by period, Linear trend, CAT and Polar phenology) on the
//! whole image, takes the maps and uses the yearly fold in the Classification. What the page quotes is printed. Whole
//! window pictures are PNG (the guide keeps them as JPEG), windows are cropped PNG.
//!
//! JANUS_SHOTS_CACHE keeps the run's folder (else one in the temporary files; its `results` is used, and shown by the
//! window, so a relative path is kind to the pictures). JANUS_TSA_RUN=<a run's folder> opens the products of an earlier
//! run instead of running the chain again (the run keeps the list of its products in `tsa_shots.json`), so that the
//! pictures can be redone in seconds. JANUS_TSA_PIN=x,y picks another pixel.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use egui::{Context, Event};
use janus_zeit::job::JobResult;
use serde_json::{Value, json};

use crate::app::{State, Tab};
use crate::shots::{Shots, Target};
use crate::zeit::{Job, JobState, JobStatus};

/// The pixel of the chart: a clear season every year (x to the right, y down).
const PIN: (usize, usize) = (270, 351);
/// The steps of the guide's chain, as `TsaUi::on`: Interpolate, Temporal metrics, Fold, Linear trend, CAT and Polar
/// phenology.
const ON: [bool; 8] = [false, true, false, true, true, true, true, true];

/// How far over the foot of the window the list of series to classify is (points).
const USE_LIST_UP: f32 = 51.0;

/// What the tour keeps between its stages.
#[derive(Default)]
pub struct TsaShots {
    cache: PathBuf,
    /// the series studied (its layer)
    series: usize,
    pin: (usize, usize),
    /// the chain's folder
    run: String,
    /// the series the chain wrote (name, file)
    written: Vec<(String, String)>,
    /// the layers before the chain
    layers: usize,
    /// the year of the polar phenology's map
    year: usize,
}

/// A raster's bands (NoData as NaN), its width.
fn bands(path: &str) -> Option<(Vec<Vec<f32>>, usize, Vec<String>)> {
    use gdal::Metadata;
    let ds = gdal::Dataset::open(path).ok()?;
    let (w, h) = ds.raster_size();
    let mut out = vec![];
    let mut names = vec![];
    for b in 1..=ds.raster_count() {
        let band = ds.rasterband(b).ok()?;
        names.push(band.description().unwrap_or_default());
        let nodata = band.no_data_value();
        let v = band.read_as::<f32>((0, 0), (w, h), (w, h), None).ok()?;
        out.push(
            v.data().iter().map(|&x| if nodata.is_some_and(|n| n == f64::from(x)) { f32::NAN } else { x }).collect(),
        );
    }
    Some((out, w, names))
}

fn quantiles(v: &[f32]) -> [f64; 3] {
    let mut s: Vec<f64> = v.iter().filter(|x| x.is_finite()).map(|&x| f64::from(x)).collect();
    s.sort_by(f64::total_cmp);
    let q = |p: f64| if s.is_empty() { f64::NAN } else { s[((s.len() - 1) as f64 * p).round() as usize] };
    [q(0.05), q(0.5), q(0.95)]
}

/// What the page says of the series: its dates and its gaps.
fn print_series(s: &State) {
    let Some(sess) = &s.session else { return };
    let info = &sess.info;
    let days: Vec<i64> = (0..info.t()).map(|t| info.unix_day(t)).collect();
    let gaps: std::collections::BTreeMap<i64, usize> =
        days.windows(2).map(|w| w[1] - w[0]).fold(Default::default(), |mut m, g| {
            *m.entry(g).or_insert(0) += 1;
            m
        });
    println!(
        "    series: {} x {} px, {} dates, {} to {}, gaps between dates (days: how many) {gaps:?}",
        info.width,
        info.height,
        info.t(),
        info.layers[0].label,
        info.layers[info.t() - 1].label
    );
    let Some(path) = s.layers.get(s.active).and_then(|l| l.inputs.first()).cloned() else { return };
    let Ok(ds) = gdal::Dataset::open(&path) else { return };
    let (w, h) = ds.raster_size();
    let mut valid = vec![0u32; w * h];
    for b in 1..=ds.raster_count() {
        let Ok(v) = ds.rasterband(b).and_then(|band| band.read_as::<f32>((0, 0), (w, h), (w, h), None)) else {
            return;
        };
        for (n, x) in valid.iter_mut().zip(v.data()) {
            *n += u32::from(x.is_finite());
        }
    }
    let total = (w * h * ds.raster_count()) as f64;
    let have: f64 = valid.iter().map(|&n| f64::from(n)).sum();
    let never = valid.iter().filter(|&&n| n == 0).count();
    let some: Vec<f32> = valid.iter().filter(|&&n| n > 0).map(|&n| n as f32).collect();
    let q = quantiles(&some);
    println!(
        "    observations: {:.1} % of the values are missing; pixels with none: {never} of {}; dates with a value per \
         pixel that has any (5 %, median, 95 %): {:.0}, {:.0}, {:.0}",
        100.0 * (1.0 - have / total),
        w * h,
        q[0],
        q[1],
        q[2]
    );
}

/// The advice of the window as it stands.
fn print_advice(s: &mut State) {
    let Some(info) = s.session.as_ref().map(|s| s.info.clone()) else { return };
    let mut held = std::collections::BTreeMap::new();
    for (i, (id, _, _)) in crate::tsa::STEPS.into_iter().enumerate() {
        if let Some(tool) = janus_zeit::manifest().tool(id).filter(|_| s.tsa.on[i]) {
            held.insert(id.to_string(), s.zeit.params(tool).clone());
        }
    }
    let a = crate::tsa::advice(&info, &s.tsa.on, &|id| held.get(id).cloned().unwrap_or_default());
    for x in a {
        println!("    to look at (level {}): {}", x.level, x.text);
    }
}

/// The result map of the chain whose name ends with `suffix`.
fn result_path(s: &State, run: &str, suffix: &str) -> Option<String> {
    s.zeit.results.iter().find(|r| r.run == run && r.name.ends_with(suffix)).map(|r| r.path.clone())
}

/// What the page quotes of the maps.
fn print_maps(s: &State, run: &str) {
    for r in s.zeit.results.iter().filter(|r| r.run == run) {
        let Some((b, _, _)) = bands(&r.path) else { continue };
        let v = &b[0];
        let n = v.iter().filter(|x| x.is_finite()).count();
        let q = quantiles(v);
        println!(
            "    map '{}': {n} pixels with a value of {}; 5 %, median, 95 %: {:.5}, {:.5}, {:.5}",
            r.name,
            v.len(),
            q[0],
            q[1],
            q[2]
        );
    }
    // the trend: how much of it is significant
    let (Some(sl), Some(sig)) =
        (result_path(s, run, ": Slope (per period)"), result_path(s, run, "Significance (-1, 0, 1)"))
    else {
        println!("    (no slope or significance map by those names)");
        return;
    };
    let (Some((sl, _, _)), Some((sig, _, _))) = (bands(&sl), bands(&sig)) else { return };
    let (sl, sig) = (&sl[0], &sig[0]);
    let valid = sig.iter().filter(|x| x.is_finite()).count();
    let up: Vec<f32> = sl.iter().zip(sig).filter(|(_, g)| **g > 0.5).map(|(&v, _)| v).collect();
    let down: Vec<f32> = sl.iter().zip(sig).filter(|(_, g)| **g < -0.5).map(|(&v, _)| v).collect();
    let km2 = |n: usize| n as f64 * 0.0625;
    println!(
        "    trend: significant {} of {valid} pixels ({:.1} %); up {} ({:.1} %, {:.0} km2, median slope {:.5}), down \
         {} ({:.1} %, {:.0} km2, median slope {:.5})",
        up.len() + down.len(),
        100.0 * (up.len() + down.len()) as f64 / valid as f64,
        up.len(),
        100.0 * up.len() as f64 / valid as f64,
        km2(up.len()),
        quantiles(&up)[1],
        down.len(),
        100.0 * down.len() as f64 / valid as f64,
        km2(down.len()),
        quantiles(&down)[1]
    );
    if let Some((t, _, _)) =
        result_path(s, run, "Time of the change (the year, or the period's number)").and_then(|p| bands(&p))
    {
        let mut hist = std::collections::BTreeMap::new();
        for &x in t[0].iter().filter(|x| x.is_finite()) {
            *hist.entry(x as i32).or_insert(0usize) += 1;
        }
        println!("    CAT, year of the greatest drop (year: pixels): {hist:?}");
    }
}

/// What the page quotes of the polar phenology's series; the year whose map the page shows.
fn print_polar(path: &str) -> Option<usize> {
    let (b, _, names) = bands(path)?;
    let mut best = (0, 0);
    for (k, band) in b.iter().enumerate() {
        let n = band.iter().filter(|x| x.is_finite()).count();
        let q = quantiles(band);
        println!(
            "    polar '{}' {}: {n} pixels; 5 %, median, 95 %: {:.0}, {:.0}, {:.0}",
            Path::new(path).file_stem().unwrap_or_default().to_string_lossy(),
            names[k],
            q[0],
            q[1],
            q[2]
        );
        if names[k] == "2022" {
            best = (k, n);
        }
    }
    Some(best.0)
}

/// The wheel turned `dy` points over the window `name`, the pointer over its middle.
fn wheel(sh: &mut Shots, ctx: &Context, name: &'static str, dy: f32) {
    let Some(r) = ctx.memory(|m| m.area_rect(egui::Id::new(name))) else { return };
    sh.events.push(Event::PointerMoved(r.center()));
    sh.events.push(Event::MouseWheel {
        unit: egui::MouseWheelUnit::Point,
        delta: egui::vec2(0.0, dy),
        phase: egui::TouchPhase::Move,
        modifiers: Default::default(),
    });
}

/// The list of a run's products, kept in its folder for JANUS_TSA_RUN.
fn keep_products(s: &State, run: &str, written: &[(String, String)], seconds: f64) {
    let maps: Vec<Value> = s
        .zeit
        .results
        .iter()
        .filter(|r| r.run == run)
        .map(|r| {
            json!({"name": r.name, "path": r.path, "unit": r.unit,
                "colormap": janus_gpu::colormaps::all()[r.cmap].name, "classes": r.classes})
        })
        .collect();
    let series: Vec<Value> =
        written.iter().map(|(n, p)| json!({"name": n, "path": p, "series": true, "bands": true})).collect();
    let all: Vec<Value> = maps.into_iter().chain(series).collect();
    let text = serde_json::to_string_pretty(&json!({"outputs": all, "seconds": seconds})).unwrap_or_default();
    let _ = std::fs::write(Path::new(run).join("tsa_shots.json"), text);
}

impl State {
    /// The products of an earlier run (`run`, JANUS_TSA_RUN) as a task that has just ended.
    fn shots_tsa_reuse(&mut self, sh: &mut Shots, run: &str) -> Option<()> {
        let text = std::fs::read_to_string(Path::new(run).join("tsa_shots.json")).ok()?;
        let v: Value = serde_json::from_str(&text).ok()?;
        let outputs = v["outputs"].as_array()?.clone();
        let seconds = v["seconds"].as_f64().unwrap_or(0.0);
        let info = self.session.as_ref()?.info.clone();
        let written: Vec<(String, String)> = outputs
            .iter()
            .filter(|o| o["series"].as_bool() == Some(true))
            .filter_map(|o| Some((o["name"].as_str()?.to_string(), o["path"].as_str()?.to_string())))
            .collect();
        *self.tsa.series_out.lock().unwrap() = written;
        sh.results = self.zeit.results.len();
        let status = JobStatus {
            state: JobState::Done,
            progress: 1.0,
            message: String::new(),
            error: String::new(),
            result: Some(JobResult { outputs, window: [0, 0, info.width, info.height] }),
            seconds,
        };
        self.zeit.jobs.push(Job {
            title: format!("Time series analysis - whole image ({} x {} px)", info.width, info.height),
            tool: crate::tsa::JOB_TOOL.into(),
            cube: info.id,
            output_dir: run.to_string(),
            log_path: Path::new(run).join("job.log").to_string_lossy().into_owned(),
            started: Instant::now(),
            status: Arc::new(Mutex::new(status)),
            cancel: Arc::default(),
            loaded: false,
        });
        sh.job = Some(self.zeit.jobs.len() - 1);
        Some(())
    }

    /// The layer of a series the chain wrote, by the step's folder and the file's end.
    fn shots_tsa_layer(&self, written: &[(String, String)], name: &str) -> Option<(usize, String)> {
        let path = written.iter().find(|(n, _)| n.ends_with(name))?.1.clone();
        Some((self.series_layer(&path)?, path))
    }

    /// Only the layer `k` of the layers drawn.
    fn shots_only_layer(&mut self, k: usize) {
        for (i, l) in self.layers.iter_mut().enumerate() {
            l.visible = i == k;
        }
        self.map.dirty = true;
    }

    pub(crate) fn shots_tsa(&mut self, sh: &mut Shots, ctx: &Context) -> Option<i32> {
        let fail = |sh: &Shots, what: &str| {
            println!("FAIL (tsa, stage {}): {what}", sh.stage);
            Some(1)
        };
        let t = sh.time();
        // the chain (stage 8) takes as long as it takes
        if t > if sh.stage == 8 { 7200.0 } else { 240.0 } {
            return fail(sh, "timeout");
        }
        // (no notice of a task that ended over a window or the chart)
        self.clear_notices();
        match sh.stage {
            0 => {
                let cache = std::env::var_os("JANUS_SHOTS_CACHE")
                    .map(PathBuf::from)
                    .unwrap_or_else(|| std::env::temp_dir().join("janus-tsa-shots"));
                let _ = std::fs::create_dir_all(cache.join("results"));
                self.zeit.results_dir = Some(cache.join("results"));
                sh.tsa.cache = cache;
                sh.tsa.pin = std::env::var("JANUS_TSA_PIN")
                    .ok()
                    .and_then(|v| {
                        let mut it = v.split(',').filter_map(|x| x.trim().parse().ok());
                        Some((it.next()?, it.next()?))
                    })
                    .unwrap_or(PIN);
                let input = sh.input.clone();
                self.shots_open(&input, janus_cube::BandSelection::default(), ctx);
                sh.next("the EVI series opening");
            }
            1 => {
                if self.opening.is_some() || self.session.is_none() {
                    return None;
                }
                sh.under = 0.5;
                sh.layout = Some((vec![], vec![Tab::Tasks]));
                self.shots_colormap("NDVI");
                let i = self.shots_date_of("2020-07");
                self.set_date(i);
                sh.tsa.series = self.active;
                print_series(self);
                sh.next("the series open");
            }
            2 => {
                if sh.frames == 1 {
                    self.clear_pins();
                    let p = sh.tsa.pin;
                    self.add_pin(p.0, p.1);
                    self.set_chart_layers(0);
                    sh.chart_years = Some((2018.0, 2022.0));
                    return None;
                }
                if sh.frames == 30 {
                    self.map.fit();
                }
                if sh.frames < 40 || !self.shots_quiet() || t < 6.0 {
                    return None;
                }
                sh.shoot("01-series", &[]);
                sh.next("the series and the pin");
            }
            3 => {
                if sh.frames == 1 {
                    self.tsa.on = ON;
                    self.shots_set_params("polar_metrics", json!({ "metrics": ["DSS", "DPS", "DES", "VSA"] }));
                    (self.tsa.open, self.tsa.tab, self.tsa.scope) = (true, 0, 0);
                    return None;
                }
                if sh.frames < 8 || t < 2.0 {
                    return None;
                }
                sh.shoot("-", &[("02-input", Target::Area("tsa window"))]);
                sh.next("the Input tab");
            }
            4 => {
                if sh.frames == 1 {
                    self.tsa.tab = 1;
                    self.tsa.pixel.at = self.session.as_ref().map(|s| (s.info.id, sh.tsa.pin.0, sh.tsa.pin.1));
                    print_advice(self);
                    return None;
                }
                if sh.frames < 10 || t < 3.0 {
                    return None;
                }
                sh.shoot("-", &[("03-steps", Target::Area("tsa window"))]);
                sh.next("the Steps tab, its top");
            }
            5 => {
                // without Interpolate: what To look at says; the window scrolled to its end
                if sh.frames == 1 {
                    self.tsa.on[1] = false;
                    print_advice(self);
                }
                if sh.frames > 3 && sh.frames < 60 {
                    wheel(sh, ctx, "tsa window", -400.0);
                    return None;
                }
                if sh.frames < 90 || t < 6.0 {
                    return None;
                }
                sh.shoot("-", &[("04-to-look", Target::Area("tsa window"))]);
                sh.next("To look at without Interpolate");
            }
            6 => {
                if sh.frames == 1 {
                    self.tsa.on[1] = true;
                    print_advice(self);
                }
                if sh.frames > 3 && sh.frames < 60 {
                    wheel(sh, ctx, "tsa window", -400.0);
                    return None;
                }
                let ready = matches!(&self.tsa.pixel.shown, Some((_, Ok(_))));
                if sh.frames < 90 || !ready || t < 12.0 {
                    return None;
                }
                if let Some((_, Ok(v))) = &self.tsa.pixel.shown {
                    let n = v.clear.iter().filter(|&&c| c).count();
                    println!("    pixel {:?}: {n} of {} dates have a value", sh.tsa.pin, v.clear.len());
                    for (id, r) in &v.chain.steps {
                        match r {
                            Ok(r) => {
                                for row in &r.rows {
                                    println!("      {id}: {} = {}", row[0], row[1]);
                                }
                            }
                            Err(e) => println!("      {id}: {e}"),
                        }
                    }
                }
                sh.shoot("-", &[("05-pixel", Target::Area("tsa window"))]);
                sh.next("the pixel chart");
            }
            7 => {
                if sh.frames == 1 {
                    self.tsa.tab = 2;
                    sh.tsa.layers = self.layers.len();
                    // back to the top
                }
                if sh.frames < 20 {
                    wheel(sh, ctx, "tsa window", 4000.0);
                    return None;
                }
                if let Some(run) = std::env::var_os("JANUS_TSA_RUN") {
                    let run = run.to_string_lossy().into_owned();
                    if self.shots_tsa_reuse(sh, &run).is_none() {
                        return fail(sh, "no tsa_shots.json in JANUS_TSA_RUN");
                    }
                    println!("    the products of {run} opened instead of a new run");
                } else {
                    sh.results = self.zeit.results.len();
                    let before = self.zeit.jobs.len();
                    self.tsa_run(ctx);
                    if self.zeit.jobs.len() == before {
                        return fail(sh, &format!("the chain did not start: {:?}", self.error_popup));
                    }
                    sh.job = Some(before);
                }
                self.zeit.show_tasks = false;
                sh.next("the chain started");
            }
            8 => {
                let Some(job) = sh.job.and_then(|j| self.zeit.jobs.get(j)) else { return fail(sh, "no job") };
                let (state, progress, seconds, error) = {
                    let s = job.status.lock().unwrap();
                    (s.state, s.progress, s.seconds, s.error.clone())
                };
                if state == JobState::Running {
                    if progress > 0.15 && sh.tsa.year == 0 {
                        sh.tsa.year = 1;
                        sh.shoot("-", &[("06-running", Target::Area("tsa window"))]);
                    }
                    return None;
                }
                if state != JobState::Done {
                    return fail(sh, &format!("the chain failed: {error}"));
                }
                let run = job.output_dir.clone();
                let written = self.tsa.series_out.lock().unwrap().clone();
                // every series opened as a layer, the maps read
                if !job.loaded
                    || !self.zeit.series_to_open.is_empty()
                    || self.opening.is_some()
                    || !self.layer_jobs.queue.is_empty()
                    || self.zeit.loads_pending()
                    || self.layers.len() < sh.tsa.layers + written.len()
                    || !crate::ui_test::loaded(self.layer_session(self.layers.len() - 1))
                {
                    return None;
                }
                println!("    chain: {seconds:.0} s, folder {run}");
                if let Ok(log) = std::fs::read_to_string(Path::new(&run).join("job.log")) {
                    println!("    job.log:\n{log}");
                }
                sh.tsa.run = run.clone();
                sh.tsa.written = written;
                if std::env::var_os("JANUS_TSA_RUN").is_none() {
                    keep_products(self, &run, &sh.tsa.written, seconds);
                }
                for l in &self.layers {
                    println!("    layer: {}", l.name);
                }
                print_maps(self, &run);
                if let Some((_, path)) =
                    self.shots_tsa_layer(&sh.tsa.written, ": DSS: date of the start of the season (days)")
                {
                    sh.tsa.year = print_polar(&path).unwrap_or(0);
                } else {
                    for (n, p) in &sh.tsa.written {
                        println!("    series written: {n} {p}");
                    }
                    return fail(sh, "no DSS series");
                }
                for name in ["DPS: date of the peak (days)", "DES: date of the end of the season (days)"] {
                    if let Some((_, p)) = self.shots_tsa_layer(&sh.tsa.written, name) {
                        print_polar(&p);
                    }
                }
                sh.next("the chain done");
            }
            9 => {
                // the Output tab and the layers
                if sh.frames == 1 {
                    self.tsa.tab = 2;
                    self.set_active(sh.tsa.series, ctx);
                    self.shots_hide_results();
                    self.shots_only_layer(sh.tsa.series);
                    return None;
                }
                if sh.frames < 10 || t < 3.0 {
                    return None;
                }
                sh.shoot("-", &[("07-output", Target::Area("tsa window"))]);
                sh.next("the Output tab, done");
            }
            10 => {
                if sh.frames == 1 {
                    self.tsa.open = false;
                    let k = self.shots_date_of("2020-07");
                    self.set_date(k);
                    self.map.fit();
                    return None;
                }
                if sh.frames < 10 || !self.shots_quiet() || t < 4.0 {
                    return None;
                }
                sh.shoot("-", &[("08-layers", Shots::tab(Tab::Layers))]);
                // the maps alone from here on: the map's column as tall as it goes
                sh.under = 0.93;
                sh.layout = Some((vec![], vec![Tab::Tasks]));
                sh.next("the layers");
            }
            11..=15 => {
                let (suffix, file) = match sh.stage {
                    11 => (": Median", "09-median"),
                    12 => (": Slope (per period)", "10-slope"),
                    13 => ("Significance (-1, 0, 1)", "11-significance"),
                    14 => ("Time of the change (the year, or the period's number)", "12-cat-year"),
                    _ => (": Change (the greatest loss)", "13-cat-change"),
                };
                if sh.frames == 1 {
                    if !self.shots_show_result(sh, suffix) {
                        return fail(sh, &format!("no result {suffix}"));
                    }
                    self.clear_pins();
                    // the series' own colour bar out of the picture
                    self.layers[sh.tsa.series].visible = false;
                    return None;
                }
                if sh.frames == 10 {
                    self.map.fit();
                }
                if sh.frames < 20 || !self.shots_quiet() || t < 4.0 {
                    return None;
                }
                sh.shoot("-", &[(file, Shots::tab(Tab::Map))]);
                sh.next(file);
            }
            16 => {
                // the polar phenology's start of season, one year of it
                if sh.frames == 1 {
                    let Some((k, _)) =
                        self.shots_tsa_layer(&sh.tsa.written, ": DSS: date of the start of the season (days)")
                    else {
                        return fail(sh, "no DSS layer");
                    };
                    self.shots_hide_results();
                    self.set_active(k, ctx);
                    self.shots_only_layer(k);
                    return None;
                }
                if sh.frames == 4 {
                    self.set_date(sh.tsa.year);
                    self.shots_colormap("Viridis");
                    self.map.fit();
                }
                if sh.frames < 10 || !self.shots_quiet() || t < 6.0 {
                    return None;
                }
                sh.shoot("-", &[("14-dss", Shots::tab(Tab::Map))]);
                sh.next("the start of the season");
            }
            17 => {
                // the menu of the series the chain wrote, opened by a click
                if sh.frames == 1 {
                    self.set_active(sh.tsa.series, ctx);
                    self.shots_only_layer(sh.tsa.series);
                    sh.under = 0.5;
                    sh.layout = Some((vec![], vec![Tab::Tasks]));
                    (self.tsa.open, self.tsa.tab) = (true, 2);
                    return None;
                }
                if (10..=11).contains(&sh.frames) {
                    let r = ctx.memory(|m| m.area_rect(egui::Id::new("tsa window")))?;
                    // the list sits over the button, at the foot of the window
                    let at = egui::pos2(r.center().x, r.max.y - USE_LIST_UP);
                    sh.events.push(Event::PointerMoved(at));
                    sh.events.push(Event::PointerButton {
                        pos: at,
                        button: egui::PointerButton::Primary,
                        pressed: sh.frames == 10,
                        modifiers: Default::default(),
                    });
                    return None;
                }
                if sh.frames < 40 || t < 3.0 {
                    return None;
                }
                sh.shoot("16-use-menu", &[]);
                sh.next("the series to use in the Classification");
            }
            18 => {
                // Use in Classification, on the yearly fold
                if sh.frames == 1 {
                    self.set_active(sh.tsa.series, ctx);
                    self.shots_only_layer(sh.tsa.series);
                    let Some((_, path)) = self.shots_tsa_layer(&sh.tsa.written, ": Mean by period") else {
                        for (n, _) in &sh.tsa.written {
                            println!("    series written: {n}");
                        }
                        return fail(sh, "no fold series");
                    };
                    self.tsa_use_series(&path, ctx);
                    return None;
                }
                if sh.frames < 20 || !self.shots_quiet() || t < 6.0 {
                    return None;
                }
                self.ml.open = false;
                if let Some(s) = &self.session {
                    println!(
                        "    classification: active series of {} dates, {} to {}",
                        s.info.t(),
                        s.info.layers[0].label,
                        s.info.layers[s.info.t() - 1].label
                    );
                }
                sh.next("Use in Classification");
            }
            _ => {
                println!("    run: {}", sh.tsa.run);
                println!("OK");
                return Some(0);
            }
        }
        None
    }
}
