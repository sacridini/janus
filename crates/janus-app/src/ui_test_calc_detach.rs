//! `--selftest-ui` stages 385-388: Tools > Raster calculator in a window of its own (an egui viewport). 385 opens the
//! calculator and detaches it; 386 checks it is drawn in a viewport other than the main window's (its expression
//! checked there, by the window's own frames) and runs it; 387 waits for the result's layer and brings the calculator
//! back into the main window; 388 checks it is drawn there again and puts everything back. Then 389-392: every other
//! window of Janus (the list in `entries`), one after the other: 389 opens it, 390 checks it is drawn in the main
//! window and detaches it, 391 checks it is drawn in a viewport of its own (not the root's) with its content and
//! brings it back, 392 checks it is drawn in the main window again and closes it. Then 299, the end.

use std::sync::Mutex;

use egui::Id;
use std::time::Instant;

use super::UiTest;
use crate::app::State;

/// What the stages share: the layers and the active one before the run.
static KEPT: Mutex<Option<(usize, usize)>> = Mutex::new(None);

/// The window 389-392 are at (an index in `entries`).
static AT: Mutex<usize> = Mutex::new(0);

/// A window of Janus that can be detached: how it is found, opened and closed.
pub(super) struct Entry {
    pub(super) name: &'static str,
    /// the window's egui id
    pub(super) id: fn() -> Id,
    pub(super) open: fn(&mut State),
    pub(super) close: fn(&mut State),
}

pub(super) fn entries() -> Vec<Entry> {
    macro_rules! flag {
        ($name:expr, $id:expr, $($f:ident).+) => {
            Entry { name: $name, id: || Id::new($id), open: |s| s.$($f).+ = true, close: |s| s.$($f).+ = false }
        };
    }
    vec![
        flag!("Settings", "Settings", settings.show),
        flag!("Welcome", "welcome window", welcome.show),
        flag!("Climate data", "climate window", climate.show),
        flag!("Search STAC catalog", "stac window", stac.show),
        flag!("Add web layer", "Add web layer", web.ui.show),
        flag!("Analysis-ready data", "ard window", ard.open),
        flag!("Classification", "ml window", ml.open),
        flag!("Time series analysis", "tsa window", tsa.open),
        flag!("Regularize series", "Regularize series", reg.show),
        flag!("Speckle filter", "Speckle filter", speckle.show),
        flag!("Harmonize sensors", "Harmonize sensors", harmonize.show),
        flag!("Polygonize", "Polygonize", poly.show),
        flag!("Field delineation", "Field delineation", fields.show),
        flag!("Reproject, resample, clip", "Reproject, resample, clip", warp.show),
        flag!("Rasterize", "Rasterize on the series' grid", raster.show),
        flag!("Zonal statistics", "Zonal statistics over time", zonal.show),
        flag!("Profiles of every line", "Profiles of every line", profiles.show),
        flag!("Tasks", "Tasks", zeit.show_tasks),
        flag!("Log", "Log", zeit.log.show),
        flag!("Python history", "python history window", history.show),
        flag!("Build series", "Build series", build.show),
        flag!("Build VRT", "Build VRT", vrt.show),
        flag!("Save series as", "Save series as", save.show),
        flag!("Exports", "Exports", show_exports),
        flag!("Janus updates", "Janus updates", update.open),
        flag!("QGIS plugin", "QGIS plugin", qgis.open),
        flag!("Chips", "Chips", val.show_chips),
        flag!("About", "about", about_open),
        // a tool's window (the generic one of the Tools menu) and Tune on samples
        Entry {
            name: "A Zeit tool",
            id: || Id::new(("zeit tool", &"bfast_lite".to_string())),
            open: |s| {
                if let Some(t) = janus_zeit::manifest().tool("bfast_lite") {
                    s.set_tool_open(t, true);
                }
            },
            close: |s| {
                if let Some(t) = janus_zeit::manifest().tool("bfast_lite") {
                    s.set_tool_open(t, false);
                }
            },
        },
        Entry {
            name: "Tune on samples",
            id: || Id::new("tune window"),
            open: |s| {
                if let Some(t) = janus_zeit::manifest().tool("bfast_lite") {
                    s.open_tune(t);
                }
            },
            close: |s| s.tune.open = false,
        },
        Entry {
            name: "Provenance",
            id: || Id::new("Provenance"),
            open: |s| s.prov.shown = Some((std::path::PathBuf::new(), crate::provenance::Provenance::default())),
            close: |s| s.prov.shown = None,
        },
        Entry {
            name: "Save figure",
            id: || Id::new("figure dialog"),
            open: |s| s.open_figure(crate::figure_ui::Source::Chart),
            close: |s| s.export.figure.source = None,
        },
        Entry {
            name: "Crash notice",
            id: || Id::new("crash notice"),
            open: |s| {
                s.crash_notice.closed = Some(crate::crash::Closed {
                    when: 0,
                    text: "self-test".into(),
                    file: std::path::PathBuf::from("report.txt"),
                    markers: Vec::new(),
                    earlier: 0,
                })
            },
            close: |s| s.crash_notice.closed = None,
        },
    ]
}

impl State {
    pub(super) fn test_calc_detach(&mut self, st: &mut UiTest, t0: Instant, ctx: &egui::Context) -> Option<i32> {
        let stage = st.stage;
        let fail = |what: &str| {
            println!("FAIL (stage {stage}): {what}");
            Some(1)
        };
        let next = |st: &mut UiTest, done: &str| {
            println!("[{:5.1} s] {done}", t0.elapsed().as_secs_f64());
            st.stage += 1;
            st.since = Some(Instant::now());
            st.frames = 0;
        };
        let waited = st.since.map_or(0.0, |s| s.elapsed().as_secs_f64());
        match stage {
            385 => {
                let (ls, at) = self.calc_layers();
                let a = ls[at.iter().position(|&k| k == self.active)?].alias.clone();
                *KEPT.lock().unwrap() = Some((self.layers.len(), self.active));
                self.calc.show = true;
                self.calc.text = format!("max({a}) + 1");
                self.calc.out_name = "Detached calculator".into();
                self.calc.name_typed = true;
                self.calc.primary = None;
                self.calc.cog = false;
                self.calc.live.on = false;
                self.calc.live.chart = false;
                next(st, "Tools > Raster calculator: opened in its OS window");
            }
            386 => {
                st.frames += 1;
                if st.frames < 6 {
                    return None;
                }
                match crate::panels::detached_viewport(ctx, State::calc_window_id()) {
                    Some((v, _)) if v != egui::ViewportId::ROOT => {}
                    other => return fail(&format!("the calculator should be drawn in its own viewport: {other:?}")),
                }
                if !self.calc.check.as_ref().is_some_and(|c| c.result.is_ok()) {
                    return fail("the calculator's expression should be checked (and fine) in its window");
                }
                self.calc_run(ctx);
                next(st, "the calculator is in its own viewport and runs max + 1 from there");
            }
            387 => {
                let (before, _) = (*KEPT.lock().unwrap())?;
                if self.opening.is_some() || self.layers.len() != before + 1 {
                    if waited > 90.0 {
                        return fail("the calculator's result should open as a layer");
                    }
                    return None;
                }
                if crate::panels::detached_viewport(ctx, State::calc_window_id()).is_none() {
                    return fail("the calculator should still be in its viewport while the result opens");
                }
                self.calc.show = false;
                next(st, "the calculator made a layer; closing its window");
            }
            388 => {
                st.frames += 1;
                if st.frames < 6 {
                    return None;
                }
                if crate::panels::detached_viewport(ctx, State::calc_window_id()).is_some() {
                    return fail("the calculator's viewport should be gone after closing");
                }
                let (before, _) = (*KEPT.lock().unwrap())?;
                for i in (before..self.layers.len()).rev() {
                    self.remove_layer(i, ctx);
                }
                *KEPT.lock().unwrap() = None;
                next(st, "the calculator closed; everything put back");
                *AT.lock().unwrap() = 0;
                st.stage = 389;
            }
            389 => {
                let i = *AT.lock().unwrap();
                let list = entries();
                let Some(e) = list.get(i) else {
                    st.stage = 400; // MNF, CVA, iMAD and the normalization (400-406, ui_test_envi.rs), then 299
                    return None;
                };
                (e.open)(self);
                next(st, &format!("{}: opened", e.name));
            }
            390 => {
                st.frames += 1;
                if st.frames < 5 {
                    return None;
                }
                let list = entries();
                let e = &list[*AT.lock().unwrap()];
                let id = (e.id)();
                if !crate::panels::drawn_last_frame(ctx, id) {
                    return fail(&format!("{} should be marked drawn last frame (its id {id:?})", e.name));
                }
                match crate::panels::detached_viewport(ctx, id) {
                    Some((v, size)) if v != egui::ViewportId::ROOT && size.x > 1.0 && size.y > 1.0 => {}
                    other => {
                        return fail(&format!(
                            "{} should be drawn with its content in a viewport of its own: {other:?}",
                            e.name
                        ));
                    }
                }
                next(st, &format!("{}: drawn in a viewport of its own", e.name));
            }
            391 => {
                let list = entries();
                let e = &list[*AT.lock().unwrap()];
                (e.close)(self);
                next(st, &format!("{}: closing", e.name));
            }
            392 => {
                st.frames += 1;
                if st.frames < 4 {
                    return None;
                }
                let list = entries();
                let mut at = AT.lock().unwrap();
                let e = &list[*at];
                let id = (e.id)();
                if crate::panels::detached_viewport(ctx, id).is_some() || crate::panels::drawn_last_frame(ctx, id) {
                    return fail(&format!("{} should not be in a viewport after closing", e.name));
                }
                *at += 1;
                drop(at);
                next(st, &format!("{}: closed", e.name));
                st.stage = 389;
            }
            _ => {}
        }
        None
    }
}

/// Where 413-419 move the calculator's OS window: its outer position and inner size.
const TARGET: [f32; 4] = [150.0, 120.0, 620.0, 420.0];

/// The size kept for the only window that has one (the stages clear the list first).
fn kept_size(ctx: &egui::Context) -> Option<(String, [f32; 2])> {
    let all = crate::panels::detach_sizes(ctx);
    if all.len() == 1 { all.into_iter().next() } else { None }
}

fn near(a: [f32; 2], b: [f32; 2]) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 3.0)
}

/// Where the OS window of this viewport is and where it would be centred on the main one, when it is not there. None
/// too where the system does not say (Wayland).
pub(super) fn off_centre(ctx: &egui::Context, vid: egui::ViewportId) -> Option<(egui::Pos2, egui::Pos2)> {
    let (main, outer) = ctx.input(|i| (i.viewport().outer_rect, i.raw.viewports.get(&vid).and_then(|v| v.outer_rect)));
    let (main, outer) = main.zip(outer)?;
    let want = crate::panels::centred(main, outer.size());
    ((outer.min - want).length() > 3.0).then_some((outer.min, want))
}

impl State {
    /// `--selftest-ui` stages 413-419: a detached window remembers its OS window's size and opens centred on the main
    /// window. 413 detaches the calculator with nothing kept; 414 moves and resizes its OS window with viewport
    /// commands; 415 checks the size kept follows, and that the settings text holds it and reads back, and brings the
    /// window back; 416 detaches it again; 417 checks it opened with that size, centred rather than where it was left,
    /// then changes the size kept and brings it back; 418 detaches it; 419 checks it opened with that size, centred,
    /// then puts everything back.
    pub(super) fn test_detach_geom(&mut self, st: &mut UiTest, t0: Instant, ctx: &egui::Context) -> Option<i32> {
        let stage = st.stage;
        let fail = |what: &str| {
            println!("FAIL (stage {stage}): {what}");
            Some(1)
        };
        let next = |st: &mut UiTest, done: &str| {
            println!("[{:5.1} s] {done}", t0.elapsed().as_secs_f64());
            st.stage += 1;
            st.since = Some(Instant::now());
            st.frames = 0;
        };
        let id = State::calc_window_id();
        let wait = |st: &mut UiTest, n: usize| {
            st.frames += 1;
            ctx.request_repaint();
            st.frames < n
        };
        // the calculator's OS window has the kept size and is centred on the main one
        let opened = |size: [f32; 2]| -> Result<(), String> {
            let Some((vid, _)) = crate::panels::detached_viewport(ctx, id) else {
                return Err("the calculator should be in a viewport of its own".into());
            };
            let Some((_, g)) = kept_size(ctx) else { return Err("the size should be kept".into()) };
            if !near(g, size) {
                return Err(format!("the window should open with the kept size {size:?}, it has {g:?}"));
            }
            match off_centre(ctx, vid) {
                Some((at, want)) => Err(format!("the window should open centred, at {want:?}: it is at {at:?}")),
                None => Ok(()),
            }
        };
        let [_, _, w, h] = TARGET;
        match stage {
            413 => {
                crate::panels::set_detach_sizes(ctx, Vec::new());
                self.calc.show = true;
                next(st, "window geometry: the calculator opened with no size kept");
            }
            414 => {
                if wait(st, 24) {
                    return None;
                }
                let Some((vid, _)) = crate::panels::detached_viewport(ctx, id) else {
                    return fail("the calculator should be in a viewport of its own");
                };
                let [x, y, ..] = TARGET;
                ctx.send_viewport_cmd_to(vid, egui::ViewportCommand::OuterPosition(egui::pos2(x, y)));
                ctx.send_viewport_cmd_to(vid, egui::ViewportCommand::InnerSize(egui::vec2(w, h)));
                next(st, "window geometry: its OS window moved and resized");
            }
            415 => {
                if wait(st, 14) {
                    return None;
                }
                let Some((_, g)) = kept_size(ctx) else {
                    return fail(&format!("one size should be kept: {:?}", crate::panels::detach_sizes(ctx)));
                };
                if !near(g, [w, h]) {
                    return fail(&format!("the kept size {g:?} should follow the window to {w} x {h}"));
                }
                if self.settings.s.detached_sizes != crate::panels::detach_sizes(ctx) {
                    return fail("the settings should hold the size kept");
                }
                let text = crate::settings::to_ini(&self.settings.s, &self.basemap.ui);
                if !text.contains("DetachedWindow=")
                    || crate::settings::parse(&text).0.detached_sizes != vec![kept_size(ctx)?]
                {
                    return fail("the settings text should hold the size and read it back");
                }
                self.calc.show = false;
                next(
                    st,
                    &format!("window geometry: the kept {g:?} follows the OS window and the settings text holds it"),
                );
            }
            416 => {
                if wait(st, 5) {
                    return None;
                }
                if crate::panels::detached_viewport(ctx, id).is_some() {
                    return fail("the calculator viewport should be closed");
                }
                self.calc.show = true;
                next(st, "window geometry: opened again");
            }
            417 => {
                if wait(st, 24) {
                    return None;
                }
                if let Err(what) = opened([w, h]) {
                    return fail(&what);
                }
                self.calc.show = false;
                let (title, _) = kept_size(ctx)?;
                crate::panels::set_detach_sizes(ctx, vec![(title, [580.0, 350.0])]);
                next(st, "window geometry: opened with its size, centred; another size kept");
            }
            418 => {
                if wait(st, 5) {
                    return None;
                }
                self.calc.show = true;
                next(st, "window geometry: opened with the other size");
            }
            419 => {
                if wait(st, 24) {
                    return None;
                }
                if let Err(what) = opened([580.0, 350.0]) {
                    return fail(&what);
                }
                self.calc.show = false;
                crate::panels::set_detach_sizes(ctx, Vec::new());
                next(st, "window geometry: the other size taken, centred");
                st.stage = 430; // the title bar (430-433), then 299
            }
            _ => {}
        }
        None
    }

    /// `--selftest-ui` stages 430-433: a tool's title bar. 430 opens Speckle filter with a run of its own half done;
    /// 431 checks its bar has the run's progress (another tool's none) and collapses the window; 432 checks its OS
    /// window is only the title bar, the progress still followed, the size it opens to kept, and expands it; 433
    /// checks it has its size back, then puts everything back.
    pub(super) fn test_title_bar(&mut self, st: &mut UiTest, t0: Instant, ctx: &egui::Context) -> Option<i32> {
        use crate::title_bar::{Phase, height, progress_of};
        let stage = st.stage;
        let fail = |what: &str| {
            println!("FAIL (stage {stage}): {what}");
            Some(1)
        };
        let next = |st: &mut UiTest, done: &str| {
            println!("[{:5.1} s] {done}", t0.elapsed().as_secs_f64());
            st.stage += 1;
            st.since = Some(Instant::now());
            st.frames = 0;
        };
        const TOOL: &str = "speckle";
        let id = crate::title_bar::window_of(TOOL)?;
        let inner = || {
            let (vid, _) = crate::panels::detached_viewport(ctx, id)?;
            ctx.input(|i| i.raw.viewports.get(&vid).and_then(|v| v.inner_rect)).map(|r| r.size())
        };
        let job = |s: &State| s.zeit.jobs.iter().position(|j| j.title == "title bar test");
        st.frames += 1;
        if st.frames < 12 {
            return None;
        }
        match stage {
            430 => {
                crate::panels::set_detach_sizes(ctx, Vec::new());
                self.speckle.show = true;
                self.zeit.jobs.push(crate::zeit::Job {
                    title: "title bar test".into(),
                    tool: TOOL.into(),
                    cube: 0,
                    output_dir: String::new(),
                    log_path: String::new(),
                    started: Instant::now(),
                    status: std::sync::Arc::new(std::sync::Mutex::new(crate::zeit::JobStatus {
                        state: crate::zeit::JobState::Running,
                        progress: 0.5,
                        message: "half".into(),
                        error: String::new(),
                        result: None,
                        seconds: 0.0,
                    })),
                    cancel: Default::default(),
                    loaded: true,
                });
                next(st, "title bar: Speckle filter opened, a run of it half done");
            }
            431 => {
                match progress_of(ctx, id) {
                    Some(p) if p.phase == Phase::Running && p.fraction == 0.5 => {}
                    other => return fail(&format!("the tool's title bar should be half done: {other:?}")),
                }
                if let Some(p) = progress_of(ctx, egui::Id::new("Harmonize sensors")) {
                    return fail(&format!("a tool that ran nothing should have no progress: {p:?}"));
                }
                let Some(size) = inner() else { return fail("the tool should be in an OS window") };
                *KEPT_SIZE.lock().unwrap() = Some(size);
                crate::panels::set_collapsed(ctx, id, true);
                next(st, &format!("title bar: it has the run's progress; collapsing the window ({size:?})"));
            }
            432 => {
                let (Some(was), Some(now)) = (*KEPT_SIZE.lock().unwrap(), inner()) else {
                    return fail("the collapsed tool should still have its OS window");
                };
                if !crate::panels::is_collapsed(ctx, id) || (now.y - height(ctx)).abs() > 2.0 {
                    return fail(&format!("collapsed, the window should be its title bar: {now:?}, was {was:?}"));
                }
                if (now.x - was.x).abs() > 2.0 {
                    return fail(&format!("collapsed, the window should be as wide: {now:?}, was {was:?}"));
                }
                if let Some(i) = job(self) {
                    self.zeit.jobs[i].status.lock().unwrap().progress = 0.75;
                }
                self.publish_progress(ctx);
                if progress_of(ctx, id).is_none_or(|p| p.fraction != 0.75) {
                    return fail("collapsed, the title bar should follow the run");
                }
                if let Some((_, g)) = kept_size(ctx)
                    && (g[1] - was.y).abs() > 3.0
                {
                    return fail(&format!("the size kept should be the open window's: {g:?}, was {was:?}"));
                }
                crate::panels::set_collapsed(ctx, id, false);
                next(st, &format!("title bar: collapsed to it ({now:?}), the run followed; expanding"));
            }
            433 => {
                let (Some(was), Some(now)) = (KEPT_SIZE.lock().unwrap().take(), inner()) else {
                    return fail("the tool should still have its OS window");
                };
                if (now - was).length() > 3.0 {
                    return fail(&format!("expanded, the window should have its size back: {now:?}, was {was:?}"));
                }
                if let Some(i) = job(self) {
                    self.zeit.jobs.remove(i);
                }
                self.speckle.show = false;
                crate::panels::set_detach_sizes(ctx, Vec::new());
                next(st, "title bar: its size back; everything put back");
                st.stage = 434; // the windows' size limits (434-439, ui_test_window_limits), then 299
            }
            _ => {}
        }
        None
    }
}

/// The open window's size in 431-433.
static KEPT_SIZE: std::sync::Mutex<Option<egui::Vec2>> = std::sync::Mutex::new(None);
