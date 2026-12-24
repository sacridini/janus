//! File > Build VRT...: a folder of rasters, or some picked, joined into ONE .vrt (janus_zeit::vrt_file): a mosaic
//! (one image) or a stack (a band a file). The headers are read in the background, the plan is redone only when the
//! ticks or the mode change, and the .vrt is written as a task and opened on the map when done.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use egui::{Ui, vec2};
use janus_zeit::vrt_file::{VrtInput, VrtMode, VrtPlan, plan, read_inputs, write};

use crate::app::State;
use crate::emb_download::EmbDownload;
use crate::zeit::{Job, JobLog, JobState, JobStatus};

/// What a background read hands back: the headers, the files left out with the reason.
type Read = (Vec<VrtInput>, Vec<(String, String)>);

/// A batch of headers being read.
struct Reading {
    /// the batch: each file and whether it came from a folder
    batch: Vec<(String, bool)>,
    out: Arc<Mutex<Option<Read>>>,
    progress: Arc<Mutex<(f64, String)>>,
    cancel: Arc<AtomicBool>,
}

#[derive(Default)]
pub struct VrtUi {
    pub show: bool,
    /// the files whose headers were read, and whether each is ticked
    pub inputs: Vec<VrtInput>,
    pub checked: Vec<bool>,
    /// the files that could not be read, with the reason
    pub left_out: Vec<(String, String)>,
    /// every path in the list or being read (what choosing again must not repeat)
    known: HashSet<String>,
    /// files waiting for the read in progress
    queue: Vec<(String, bool)>,
    reading: Option<Reading>,
    pub mode: VrtMode,
    pub plan: Option<VrtPlan>,
    /// the ticks or the mode changed since the plan was made
    dirty: bool,
    pub path: String,
    pub dont_open: bool,
    pub status: String,
    /// the last VRT written (or being written)
    job: Option<Arc<Mutex<JobStatus>>>,
}

/// A file starts ticked unless it is a .vrt that came from a folder: it may be a mosaic of the very files beside it.
fn starts_ticked(path: &str, from_folder: bool) -> bool {
    !(from_folder && Path::new(path).extension().is_some_and(|e| e.eq_ignore_ascii_case("vrt")))
}

/// The files of `batch` not yet known (nor repeated within it), added to `known`.
fn fresh(known: &mut HashSet<String>, batch: Vec<(String, bool)>) -> Vec<(String, bool)> {
    batch.into_iter().filter(|(f, _)| known.insert(f.clone())).collect()
}

/// The path ending in .vrt (added to the name as it is: `tiles.v2` is `tiles.v2.vrt`).
fn with_vrt(path: &Path) -> PathBuf {
    if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("vrt")) {
        return path.to_path_buf();
    }
    let mut p = path.as_os_str().to_owned();
    p.push(".vrt");
    p.into()
}

/// The folder of the first file and the name `<folder>.vrt` for the dialog.
fn default_target(first: Option<&str>) -> (Option<PathBuf>, String) {
    let dir = first.and_then(|f| Path::new(f).parent()).map(Path::to_path_buf);
    let name = dir.as_ref().and_then(|d| d.file_name()).map(|n| n.to_string_lossy().into_owned());
    (dir, format!("{}.vrt", janus_cube::stac_vrt::sanitize(&name.unwrap_or_else(|| "mosaic".into()))))
}

/// A pixel's size without a tail of decimals (0.00026949, 30).
fn pixel_text(v: f64) -> String {
    format!("{v:.8}").trim_end_matches('0').trim_end_matches('.').to_string()
}

/// The pixel's unit in the CRS (degrees for a geographic one).
fn unit_of(wkt: &str) -> String {
    let Ok(s) = gdal::spatial_ref::SpatialRef::from_wkt(wkt) else { return "units of the CRS".into() };
    if s.is_geographic() {
        return "degrees".into();
    }
    match s.linear_units_name() {
        Some(n) if !n.is_empty() => {
            let n = n.to_lowercase();
            if n == "metre" || n == "meter" { "m".into() } else { n }
        }
        _ => "units of the CRS".into(),
    }
}

fn running() -> Arc<Mutex<JobStatus>> {
    Arc::new(Mutex::new(JobStatus {
        state: JobState::Running,
        progress: 0.0,
        message: "starting".into(),
        error: String::new(),
        result: None,
        seconds: 0.0,
    }))
}

impl VrtUi {
    /// Forgets the list; a read in progress is cancelled and its result dropped.
    fn clear(&mut self) {
        if let Some(r) = self.reading.take() {
            r.cancel.store(true, Ordering::Relaxed);
        }
        self.inputs.clear();
        self.checked.clear();
        self.left_out.clear();
        self.known.clear();
        self.queue.clear();
        self.plan = None;
        self.dirty = false;
        self.status.clear();
        self.job = None;
    }

    /// Adds files (a folder gives its rasters), not the ones already there.
    fn add(&mut self, files: &[String]) {
        let mut batch = vec![];
        for f in files {
            let from_folder = Path::new(f).is_dir();
            batch.extend(
                janus_cube::inputs::expand_inputs(std::slice::from_ref(f)).into_iter().map(|p| (p, from_folder)),
            );
        }
        let fresh = fresh(&mut self.known, batch);
        self.queue.extend(fresh);
    }

    /// Starts reading the queued files when no read is going.
    fn start_reading(&mut self, ctx: &egui::Context) {
        if self.reading.is_some() || self.queue.is_empty() {
            return;
        }
        let batch = std::mem::take(&mut self.queue);
        let files: Vec<String> = batch.iter().map(|(f, _)| f.clone()).collect();
        let out: Arc<Mutex<Option<Read>>> = Arc::new(Mutex::new(None));
        let progress = Arc::new(Mutex::new((0.0, String::new())));
        let cancel = Arc::new(AtomicBool::new(false));
        let (o, p, c, ctx) = (out.clone(), progress.clone(), cancel.clone(), ctx.clone());
        janus_gdal::thread::Builder::new()
            .name("vrt headers".into())
            .spawn(move || {
                let n = files.len();
                let report = |f: f64, m: &str| {
                    *p.lock().unwrap() = (f, format!("{m} ({n} files)"));
                    ctx.request_repaint();
                };
                let r = read_inputs(&files, &report, &c);
                *o.lock().unwrap() = Some(r);
                ctx.request_repaint();
            })
            .ok();
        self.reading = Some(Reading { batch, out, progress, cancel });
    }

    /// Takes in the headers a finished read hands back.
    fn pump(&mut self, ctx: &egui::Context) {
        let done = self.reading.as_ref().and_then(|r| r.out.lock().unwrap().take());
        if let Some((inputs, skipped)) = done {
            let r = self.reading.take().expect("reading");
            // the files a cancelled read never reached are not known any more (choosing them again reads them)
            let read: HashSet<&str> =
                inputs.iter().map(|i| i.path.as_str()).chain(skipped.iter().map(|(f, _)| f.as_str())).collect();
            for (f, _) in &r.batch {
                if !read.contains(f.as_str()) {
                    self.known.remove(f);
                }
            }
            let from_folder: HashSet<&str> = r.batch.iter().filter(|(_, d)| *d).map(|(f, _)| f.as_str()).collect();
            for i in inputs {
                self.checked.push(starts_ticked(&i.path, from_folder.contains(i.path.as_str())));
                self.inputs.push(i);
            }
            self.left_out.extend(skipped);
            self.dirty = true;
        }
        self.start_reading(ctx);
    }

    /// The plan of the ticked files, when the ticks or the mode changed.
    fn refresh_plan(&mut self) {
        if !self.dirty {
            return;
        }
        self.dirty = false;
        let ticked: Vec<VrtInput> =
            self.inputs.iter().zip(&self.checked).filter(|(_, c)| **c).map(|(i, _)| i.clone()).collect();
        self.plan = Some(plan(&ticked, self.mode));
    }
}

impl State {
    /// File > Build VRT with these files in place of the list.
    pub(crate) fn vrt_start(&mut self, files: Vec<String>) {
        self.vrt.clear();
        self.vrt.add(&files);
        self.vrt.path.clear();
        self.vrt.show = true;
    }

    pub(crate) fn vrt_window(&mut self, ctx: &egui::Context) {
        if !self.vrt.show {
            // closed: the read in progress stops
            if let Some(r) = &self.vrt.reading {
                r.cancel.store(true, Ordering::Relaxed);
            }
            if self.vrt.reading.is_some() {
                for (f, _) in std::mem::take(&mut self.vrt.queue) {
                    self.vrt.known.remove(&f);
                }
                self.vrt.pump(ctx);
            }
            return;
        }
        self.vrt.pump(ctx);
        self.vrt.refresh_plan();
        let mut open = true;
        crate::panels::fitted_window("Build VRT", ctx, 520.0)
            .open(&mut open)
            .show(ctx, |ui| crate::panels::fitted_body(ui, |ui| self.vrt_ui(ui)));
        self.vrt.show = open;
    }

    fn vrt_ui(&mut self, ui: &mut Ui) {
        ui.label(
            "A folder of rasters, or some picked, joined into ONE .vrt file: nothing is copied, the VRT says where \
             the pixels are.",
        );
        let mut files: Vec<String> = vec![];
        let mut clear = false;
        ui.horizontal(|ui| {
            if ui.button("Pick files...").clicked()
                && let Some(f) = rfd::FileDialog::new().pick_files()
            {
                files.extend(f.iter().map(|p| p.to_string_lossy().into_owned()));
            }
            if ui.button("Pick a folder...").clicked()
                && let Some(d) = rfd::FileDialog::new().pick_folder()
            {
                files.push(d.to_string_lossy().into_owned());
            }
            clear = ui.add_enabled(!self.vrt.known.is_empty(), egui::Button::new("Clear")).clicked();
        });
        if clear {
            self.vrt.clear();
        }
        if !files.is_empty() {
            self.vrt.add(&files);
        }
        self.vrt.pump(ui.ctx());
        if let Some(r) = &self.vrt.reading {
            let (f, m) = r.progress.lock().unwrap().clone();
            ui.add(egui::ProgressBar::new(f as f32).text(if m.is_empty() { "reading the headers".into() } else { m }));
        }
        let v = &mut self.vrt;
        if v.inputs.is_empty() {
            if v.reading.is_none() {
                ui.weak("Pick the files, or a folder. Choosing again adds to the list.");
            }
        } else {
            ui.horizontal(|ui| {
                if ui.small_button("All").clicked() {
                    v.checked.iter_mut().for_each(|c| *c = true);
                    v.dirty = true;
                }
                if ui.small_button("None").clicked() {
                    v.checked.iter_mut().for_each(|c| *c = false);
                    v.dirty = true;
                }
                let n = v.checked.iter().filter(|c| **c).count();
                ui.weak(format!("{n} of {} ticked", v.inputs.len())).on_hover_text(
                    "The .vrt files that came from a folder start unticked: they may be mosaics of the very files \
                     beside them. Tick them to use them.",
                );
            });
            let row = ui.text_style_height(&egui::TextStyle::Body) + ui.spacing().item_spacing.y + 2.0;
            let n = v.inputs.len();
            egui::ScrollArea::vertical()
                .id_salt("vrt files")
                .max_height(row * 9.0)
                .auto_shrink([false, true])
                .show_rows(ui, row, n, |ui, range| {
                    for k in range {
                        let name = Path::new(&v.inputs[k].path)
                            .file_name()
                            .map_or(v.inputs[k].path.clone(), |n| n.to_string_lossy().into_owned());
                        if ui.checkbox(&mut v.checked[k], name).on_hover_text(&v.inputs[k].path).changed() {
                            v.dirty = true;
                        }
                    }
                });
        }
        ui.separator();
        let before = v.mode;
        ui.horizontal(|ui| {
            ui.radio_value(&mut v.mode, VrtMode::Mosaic, "Mosaic (one image)").on_hover_text(
                "The files side by side in one grid: the same CRS, number of bands and data types.\n\
                 Where files overlap, the LAST of the list is on top.",
            );
            ui.radio_value(&mut v.mode, VrtMode::Stack, "Stack (a band per file)").on_hover_text(
                "A band for each file (each band of a file with several), whatever their size and pixel.\n\
                 With dates in the names, the VRT opens as a series.",
            );
        });
        if v.mode != before {
            v.dirty = true;
        }
        v.refresh_plan();
        if let Some(p) = &v.plan {
            match &p.grid {
                Some(g) => {
                    ui.strong(format!(
                        "{} file(s), {} band(s): {} x {} px of {} {}",
                        p.files.len(),
                        p.bands.len(),
                        g.w,
                        g.h,
                        pixel_text(g.gt[1]),
                        unit_of(&g.wkt)
                    ));
                    let mut names = p.bands.iter().take(8).cloned().collect::<Vec<_>>().join(", ");
                    if p.bands.len() > 8 {
                        names += ", ...";
                    }
                    ui.weak(format!("Bands: {names}"));
                }
                None => {
                    ui.colored_label(crate::theme::warning(), "No file to build from: tick some.");
                }
            }
        }
        let n_out = v.left_out.len() + v.plan.as_ref().map_or(0, |p| p.skipped.len());
        if n_out > 0 {
            egui::CollapsingHeader::new(format!("{n_out} file(s) left out")).show(ui, |ui| {
                let all = v.left_out.iter().chain(v.plan.iter().flat_map(|p| p.skipped.iter()));
                egui::ScrollArea::vertical().id_salt("vrt left out").max_height(120.0).show(ui, |ui| {
                    for (f, why) in all {
                        let n = Path::new(f).file_name().map_or(f.clone(), |n| n.to_string_lossy().into_owned());
                        ui.weak(format!("{n}: {why}"));
                    }
                });
            });
        }
        ui.checkbox(&mut v.dont_open, "Don't open it when written");
        let ok = v.plan.as_ref().is_some_and(|p| p.grid.is_some()) && v.reading.is_none();
        let first = v.plan.as_ref().and_then(|p| p.files.first()).cloned();
        if ui.add_enabled(ok, crate::theme::primary_button("Save VRT as...").min_size(vec2(130.0, 0.0))).clicked() {
            let (dir, name) = default_target(first.as_deref());
            let mut d = rfd::FileDialog::new().add_filter("vrt", &["vrt"]).set_file_name(name);
            if let Some(dir) = dir {
                d = d.set_directory(dir);
            }
            if let Some(p) = d.save_file() {
                self.vrt.path = with_vrt(&p).to_string_lossy().into_owned();
                self.vrt_run(ui.ctx());
            }
        }
        if let Some(j) = &self.vrt.job {
            let s = j.lock().unwrap();
            match s.state {
                JobState::Done => self.vrt.status = format!("written: {}", self.vrt.path),
                JobState::Failed => {
                    ui.colored_label(crate::theme::warning(), &s.error);
                    self.vrt.status.clear();
                }
                _ => {}
            }
        }
        if !self.vrt.status.is_empty() {
            ui.weak(&self.vrt.status);
        }
    }

    /// Writes the plan to vrt.path as a task; opened when done.
    pub(crate) fn vrt_run(&mut self, ctx: &egui::Context) {
        self.vrt.refresh_plan();
        let Some(p) = self.vrt.plan.clone().filter(|p| p.grid.is_some()) else {
            self.vrt.status = "No file to build from.".into();
            return;
        };
        if self.vrt.path.trim().is_empty() {
            self.vrt.status = "No output path.".into();
            return;
        }
        let out = with_vrt(Path::new(self.vrt.path.trim()));
        self.vrt.path = out.to_string_lossy().into_owned();
        let name = out.file_name().map_or("vrt".to_string(), |n| n.to_string_lossy().into_owned());
        let stem = janus_cube::stac_vrt::sanitize(
            &out.file_stem().map_or("vrt".to_string(), |n| n.to_string_lossy().into_owned()),
        );
        let folder = self.results_dir().join("vrt").join(format!("{stem}_{}", crate::zeit::timestamp()));
        if let Err(e) = std::fs::create_dir_all(&folder) {
            self.vrt.status = format!("could not create {}: {e}", folder.display());
            return;
        }
        let log = JobLog { path: folder.join("job.log"), t0: Instant::now() };
        let g = p.grid.clone().expect("grid");
        log.write(&format!(
            "=== Build VRT: {name}\n{}\n{} files as {:?}: {} band(s), {} x {} px\noutput: {}\n",
            crate::zeit::timestamp_text(),
            p.files.len(),
            p.mode,
            p.bands.len(),
            g.w,
            g.h,
            out.display()
        ));
        for (f, why) in self.vrt.left_out.iter().chain(&p.skipped) {
            log.line(&format!("left out {f}: {why}"));
        }
        {
            let mut pr = crate::provenance::Provenance::start("build_vrt", "build_vrt", "Build VRT");
            pr.scope = "the files' extent at their finest pixel".into();
            for (k, v) in [
                ("files", serde_json::json!(p.files)),
                ("bands", serde_json::json!(p.bands)),
                ("mode", serde_json::json!(format!("{:?}", p.mode))),
                ("output", serde_json::json!(out.to_string_lossy())),
            ] {
                pr.params.insert(k.into(), v);
            }
            pr.python_note = "gdalbuildvrt -strict -te -tr -r nearest (-separate for a stack): gdal.BuildVRT".into();
            let code = crate::scripts::build_vrt(&p, &out);
            if !code.is_empty() {
                crate::scripts::attach(&folder, &mut pr, code);
            }
            self.begin_provenance(&folder, pr);
        }
        let status = running();
        let job = status.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let (st, c, o) = (status.clone(), ctx.clone(), out.clone());
        let plan_run = p;
        janus_gdal::thread::Builder::new()
            .name("build vrt".into())
            .spawn(move || {
                let t0 = Instant::now();
                {
                    let mut s = st.lock().unwrap();
                    (s.progress, s.message) = (0.1, "building the VRT".into());
                }
                let r = write(&plan_run, &o);
                let mut s = st.lock().unwrap();
                s.seconds = t0.elapsed().as_secs_f64();
                match r {
                    Ok(()) => {
                        log.line(&format!("written, {:.1} s", s.seconds));
                        log.line("done");
                        (s.state, s.progress) = (JobState::Done, 1.0);
                    }
                    Err(e) => {
                        log.line(&format!("error: {e}"));
                        (s.state, s.error) = (JobState::Failed, e);
                    }
                }
                c.request_repaint();
            })
            .ok();
        let title = format!("Build VRT {name}");
        self.zeit.jobs.push(Job {
            title: title.clone(),
            tool: "build_vrt".into(),
            cube: 0,
            output_dir: folder.to_string_lossy().into_owned(),
            log_path: folder.join("job.log").to_string_lossy().into_owned(),
            started: Instant::now(),
            status: status.clone(),
            cancel,
            loaded: true,
        });
        if !self.vrt.dont_open {
            self.emb_downloads.push(EmbDownload {
                title,
                status,
                started: Instant::now(),
                folder: out.to_string_lossy().into_owned(),
                name: Some(name.clone()),
                keep_active: false,
                sel: None,
                opened: false,
                ended: None,
            });
        }
        self.vrt.status = format!("writing {}...", out.display());
        self.vrt.job = Some(job);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folder_vrts_start_unticked() {
        assert!(!starts_ticked("C:/d/mosaic.vrt", true));
        assert!(!starts_ticked("C:/d/MOSAIC.VRT", true));
        assert!(starts_ticked("C:/d/mosaic.vrt", false));
        assert!(starts_ticked("C:/d/a.tif", true));
    }

    #[test]
    fn choosing_again_adds_without_repeating() {
        let mut known = HashSet::new();
        let a = fresh(&mut known, vec![("a.tif".into(), false), ("b.tif".into(), true), ("a.tif".into(), false)]);
        assert_eq!(a.len(), 2);
        let b = fresh(&mut known, vec![("b.tif".into(), false), ("c.tif".into(), false)]);
        assert_eq!(b, vec![("c.tif".to_string(), false)]);
        assert_eq!(known.len(), 3);
    }

    #[test]
    fn add_expands_a_folder_and_marks_its_vrts() {
        let dir = std::env::temp_dir().join(format!("janus_vrt_ui_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for n in ["a.tif", "b.tif", "all.vrt"] {
            std::fs::write(dir.join(n), b"x").unwrap();
        }
        let mut v = VrtUi::default();
        let d = dir.to_string_lossy().into_owned();
        v.add(std::slice::from_ref(&d));
        assert_eq!(v.queue.len(), 3, "{:?}", v.queue);
        assert!(v.queue.iter().all(|(_, from_folder)| *from_folder));
        // the same folder, and one of its files, again: nothing new
        v.add(&[d, dir.join("a.tif").to_string_lossy().into_owned()]);
        assert_eq!(v.queue.len(), 3);
        // a file picked one by one is not "from a folder"
        v.add(&[dir.join("z.tif").to_string_lossy().into_owned()]);
        assert_eq!(v.queue.len(), 4);
        v.clear();
        assert!(v.queue.is_empty() && v.known.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn names_and_units() {
        assert_eq!(with_vrt(Path::new("C:/x/mosaic")), PathBuf::from("C:/x/mosaic.vrt"));
        assert_eq!(with_vrt(Path::new("C:/x/m.tif")), PathBuf::from("C:/x/m.tif.vrt"));
        assert_eq!(with_vrt(Path::new("C:/x/m.VRT")), PathBuf::from("C:/x/m.VRT"));
        let (dir, name) = default_target(Some("C:/data/tiles/a.tif"));
        assert_eq!((dir, name.as_str()), (Some(PathBuf::from("C:/data/tiles")), "tiles.vrt"));
        assert_eq!(default_target(None).1, "mosaic.vrt");
        assert_eq!((pixel_text(30.0).as_str(), pixel_text(0.000269494585).as_str()), ("30", "0.00026949"));
    }
}
