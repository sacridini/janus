//! The title bar of Janus' own OS windows (`panels::window`, `panels::modal`), drawn by Janus instead of the system:
//! it collapses the window to itself, and it is the progress bar of what its tool runs, collapsed or not. The runs
//! are the jobs of Tools > Tasks (and the exports), published once a frame under the id of the window they were
//! started from.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use egui::{Color32, Id, Pos2, Rect, ResizeDirection, Sense, Stroke, Ui, ViewportCommand, pos2, vec2};

use crate::app::State;
use crate::exports::ExportState;
use crate::theme;
use crate::zeit::JobState;

/// macOS keeps its own buttons (over the bar's left end), its edges and its shadow; elsewhere the bar has them.
const SYSTEM_BUTTONS: bool = cfg!(target_os = "macos");
/// The room macOS' three buttons take.
const SYSTEM_BUTTONS_WIDTH: f32 = 76.0;
/// How wide the edges that resize the window are.
const EDGE: f32 = 4.0;
/// How long the bar of a run that ended stays on an open window (s): done, failed. On a collapsed one it stays until
/// the window is opened: it is what says the run ended.
const DONE_SECONDS: f64 = 5.0;
const FAILED_SECONDS: f64 = 20.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Phase {
    Running,
    /// a download waiting its turn
    Waiting,
    Cancelling,
    Done,
    Failed,
}

/// What a window's title bar shows of its tool's runs.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Progress {
    /// which run (the newest)
    pub key: usize,
    pub phase: Phase,
    /// [0, 1]
    pub fraction: f32,
    /// seconds since it ended
    pub ended: f64,
    /// the runs' titles and messages (the bar's tooltip)
    pub tip: String,
}

/// A run as `summary` takes it.
pub(crate) struct Run {
    pub key: usize,
    pub title: String,
    pub message: String,
    pub fraction: f64,
    /// None: it was cancelled
    pub phase: Option<Phase>,
    pub ended: f64,
    pub started: Instant,
}

impl Run {
    fn under_way(&self) -> bool {
        matches!(self.phase, Some(Phase::Running | Phase::Waiting | Phase::Cancelling))
    }
}

/// The runs of one window as one bar: those under way together (their mean), else how the newest ended.
pub(crate) fn summary(runs: &[Run]) -> Option<Progress> {
    let on: Vec<&Run> = runs.iter().filter(|r| r.under_way()).collect();
    let line = |r: &Run| if r.message.is_empty() { r.title.clone() } else { format!("{}: {}", r.title, r.message) };
    if let Some(last) = on.iter().max_by_key(|r| r.started) {
        let phase = [Phase::Running, Phase::Waiting]
            .into_iter()
            .find(|p| on.iter().any(|r| r.phase == Some(*p)))
            .unwrap_or(Phase::Cancelling);
        return Some(Progress {
            key: last.key,
            phase,
            fraction: (on.iter().map(|r| r.fraction.clamp(0.0, 1.0)).sum::<f64>() / on.len() as f64) as f32,
            ended: 0.0,
            tip: on.iter().map(|r| line(r)).collect::<Vec<_>>().join("\n"),
        });
    }
    let last = runs.iter().max_by_key(|r| r.started)?;
    Some(Progress { key: last.key, phase: last.phase?, fraction: 1.0, ended: last.ended, tip: line(last) })
}

/// The id of the window a job is started from (by its tool's name); None: a panel or a tab, with no title bar.
pub(crate) fn window_of(tool: &str) -> Option<Id> {
    Some(match tool {
        "alerts" | "areas" | "embeddings" => return None,
        "calculator" => State::calc_window_id(),
        crate::ard::JOB_TOOL => Id::new("ard window"),
        crate::tsa::JOB_TOOL => Id::new("tsa window"),
        crate::tune_ui::JOB_TOOL => Id::new("tune window"),
        "build_series" => Id::new("Build series"),
        "build_vrt" => Id::new("Build VRT"),
        "climate" => Id::new("climate window"),
        "fields" => Id::new("Field delineation"),
        "harmonize" => Id::new("Harmonize sensors"),
        "polygonize" => Id::new("Polygonize"),
        "profiles" => Id::new("Profiles of every line"),
        "rasterize" => Id::new("Rasterize on the series' grid"),
        "regularize" => Id::new("Regularize series"),
        "sample" => Id::new("welcome window"),
        "save_series" => Id::new("Save series as"),
        "speckle" => Id::new("Speckle filter"),
        "stac" => Id::new("stac window"),
        "warp" => Id::new("Reproject, resample, clip"),
        "web" => Id::new("Add web layer"),
        "zonal" => Id::new("Zonal statistics over time"),
        t if janus_zeit::manifest().tool(t).is_some() => Id::new(("zeit tool", t)),
        // a network's or a classifier's name
        _ => Id::new("ml window"),
    })
}

fn runs_key() -> Id {
    Id::new("title bars' progress")
}

/// The bar of the window with this id (None: nothing ran from it).
pub(crate) fn progress_of(ctx: &egui::Context, id: Id) -> Option<Progress> {
    ctx.data(|d| d.get_temp::<Arc<HashMap<Id, Progress>>>(runs_key())).and_then(|m| m.get(&id).cloned())
}

impl State {
    /// The runs' progress for the windows drawn this frame.
    pub(crate) fn publish_progress(&mut self, ctx: &egui::Context) {
        let mut runs: HashMap<Id, Vec<Run>> = HashMap::new();
        let mut alive = std::collections::HashSet::new();
        let ends = &mut self.run_ends;
        let mut ended = |key: usize, running: bool| {
            alive.insert(key);
            if running {
                ends.remove(&key);
                return 0.0;
            }
            ends.entry(key).or_insert_with(Instant::now).elapsed().as_secs_f64()
        };
        for j in &self.zeit.jobs {
            let key = Arc::as_ptr(&j.status) as usize;
            // (read before the status is locked: the line of downloads locks it)
            let waiting = crate::downloads::place(&j.status).is_some();
            let cancelling = j.cancel.load(Ordering::Relaxed);
            let s = j.status.lock().unwrap();
            let secs = ended(key, s.state == JobState::Running);
            let Some(id) = window_of(&j.tool) else { continue };
            let phase = match s.state {
                JobState::Running if cancelling => Some(Phase::Cancelling),
                JobState::Running if waiting => Some(Phase::Waiting),
                JobState::Running => Some(Phase::Running),
                JobState::Done => Some(Phase::Done),
                JobState::Failed => Some(Phase::Failed),
                JobState::Cancelled => None,
            };
            runs.entry(id).or_default().push(Run {
                key,
                title: j.title.clone(),
                message: if s.state == JobState::Failed { s.error.clone() } else { s.message.clone() },
                fraction: s.progress,
                phase,
                ended: secs,
                started: j.started,
            });
        }
        for e in &self.exports {
            let key = Arc::as_ptr(e) as usize;
            let state = e.state();
            let secs = ended(key, state == ExportState::Running);
            runs.entry(Id::new("Exports")).or_default().push(Run {
                key,
                title: e.title.clone(),
                message: e.error(),
                fraction: e.progress(),
                phase: match state {
                    ExportState::Running if e.cancelled() => Some(Phase::Cancelling),
                    ExportState::Running => Some(Phase::Running),
                    ExportState::Done => Some(Phase::Done),
                    ExportState::Failed => Some(Phase::Failed),
                    ExportState::Cancelled => None,
                },
                ended: secs,
                started: e.started(),
            });
        }
        self.run_ends.retain(|k, _| alive.contains(k));
        let mut bars: HashMap<Id, Progress> =
            runs.into_iter().filter_map(|(id, r)| summary(&r).map(|p| (id, p))).collect();
        if let Some(fraction) = self.update.downloading() {
            let p = Progress { key: 1, phase: Phase::Running, fraction, ended: 0.0, tip: String::new() };
            bars.insert(Id::new("Janus updates"), p);
        }
        // the next change: a run's progress, or the end of a bar's time
        for p in bars.values() {
            let after = match p.phase {
                Phase::Done => DONE_SECONDS - p.ended,
                Phase::Failed => FAILED_SECONDS - p.ended,
                _ => 0.25,
            };
            if after > 0.0 {
                ctx.request_repaint_after(std::time::Duration::from_secs_f64(after + 0.02));
            }
        }
        ctx.data_mut(|d| d.insert_temp(runs_key(), Arc::new(bars)));
    }
}

/// Whether the bar is drawn: `seen` is the last ended run whose bar had its time on an open window.
fn shown(p: &Progress, collapsed: bool, seen: &mut usize) -> bool {
    let limit = match p.phase {
        Phase::Done => DONE_SECONDS,
        Phase::Failed => FAILED_SECONDS,
        _ => return true,
    };
    if *seen == p.key {
        return false;
    }
    if !collapsed && p.ended >= limit {
        *seen = p.key;
        return false;
    }
    true
}

fn colour(phase: Phase) -> Color32 {
    match phase {
        Phase::Running => theme::primary(),
        Phase::Waiting => Color32::from_rgb(120, 120, 120),
        Phase::Cancelling => Color32::from_rgb(180, 130, 50),
        Phase::Done => Color32::from_rgb(46, 140, 92),
        Phase::Failed => Color32::from_rgb(180, 52, 52),
    }
}

/// The bar's height at the interface's font.
pub(crate) fn height(ctx: &egui::Context) -> f32 {
    let text = ctx.global_style().text_styles.get(&egui::TextStyle::Body).map_or(14.0, |f| f.size);
    (text * 1.3 + 10.0).round().max(28.0)
}

/// The window's builder without the system's title bar.
pub(crate) fn undecorated(builder: egui::ViewportBuilder) -> egui::ViewportBuilder {
    if SYSTEM_BUTTONS {
        builder.with_fullsize_content_view(true).with_titlebar_shown(false).with_title_shown(false)
    } else {
        builder.with_decorations(false)
    }
}

/// What the bar was asked.
#[derive(Default)]
pub(crate) struct Asked {
    pub close: bool,
    pub toggle: bool,
}

/// The title bar, at the top of the window's `ui`. `collapsed`: None for a window that does not collapse.
pub(crate) fn bar(
    ui: &mut Ui,
    title: &str,
    collapsed: Option<bool>,
    run: Option<&Progress>,
    seen: &mut usize,
) -> Asked {
    let mut asked = Asked::default();
    let h = height(ui.ctx());
    egui::Panel::top("title bar").exact_size(h).frame(egui::Frame::NONE).show_separator_line(false).show(ui, |ui| {
        let rect = ui.max_rect();
        let base = theme::title_fill();
        ui.painter().rect_filled(rect, 0.0, base);
        let run = run.filter(|p| shown(p, collapsed == Some(true), seen));
        // the bar under the text: at least a sliver, so that a run that just started is seen
        let done = run.map(|p| {
            let w = (rect.width() * p.fraction.clamp(0.0, 1.0)).max(if p.phase == Phase::Waiting {
                rect.width()
            } else {
                6.0
            });
            let c = colour(p.phase);
            let r = Rect::from_min_size(rect.min, vec2(w, rect.height()));
            ui.painter().rect_filled(r, 0.0, c);
            (r, c)
        });
        // everything over the bar twice: on what is done and on what is left, each in the colour read on it
        let over = |ui: &Ui, area: Rect, draw: &dyn Fn(&egui::Painter, Color32)| {
            let p = ui.painter().with_clip_rect(area.intersect(ui.clip_rect()));
            draw(&p, theme::text_on(base));
            if let Some((r, c)) = done {
                let p = p.with_clip_rect(area.intersect(r).intersect(ui.clip_rect()));
                p.rect_filled(r, 0.0, c);
                draw(&p, theme::text_on(c));
            }
        };

        let drag = ui.interact(rect, ui.id().with("drag"), Sense::click_and_drag());
        if drag.drag_started_by(egui::PointerButton::Primary) {
            ui.ctx().send_viewport_cmd(ViewportCommand::StartDrag);
        }
        if collapsed.is_some() && drag.double_clicked() {
            asked.toggle = true;
        }
        let mut left = rect.left() + if SYSTEM_BUTTONS { SYSTEM_BUTTONS_WIDTH } else { 0.0 };
        let mut right = rect.right();
        let button = |ui: &mut Ui,
                      x: f32,
                      name: &str,
                      tip: &str,
                      hot: Option<Color32>,
                      icon: &dyn Fn(&egui::Painter, Pos2, Stroke)| {
            let r = Rect::from_min_size(pos2(x, rect.top()), vec2(h, h));
            let resp = ui.interact(r, ui.id().with(name), Sense::click());
            resp.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, name));
            let c = r.center();
            if resp.hovered() || resp.has_focus() {
                let fill = hot.unwrap_or_else(|| theme::text_on(base).gamma_multiply(0.18));
                over(ui, r, &|p, col| {
                    p.rect_filled(r, 0.0, fill);
                    icon(p, c, Stroke::new(1.4, if hot.is_some() { Color32::WHITE } else { col }));
                });
            } else {
                over(ui, r, &|p, col| icon(p, c, Stroke::new(1.4, col)));
            }
            resp.on_hover_text(tip).clicked()
        };
        let k = h * 0.16;
        if let Some(col) = collapsed {
            let (name, tip) = if col {
                ("Expand", "Open the window again (or double-click its title)")
            } else {
                ("Collapse", "Only the title bar, with the progress of what runs (or double-click it)")
            };
            asked.toggle |= button(ui, left, name, tip, None, &|p, c, s| {
                let tri = if col {
                    [vec2(-k * 0.6, -k), vec2(k * 0.8, 0.0), vec2(-k * 0.6, k)]
                } else {
                    [vec2(-k, -k * 0.6), vec2(k, -k * 0.6), vec2(0.0, k * 0.8)]
                };
                p.add(egui::Shape::convex_polygon(tri.iter().map(|v| c + *v).collect(), s.color, Stroke::NONE));
            });
            left += h;
        } else {
            left += 10.0;
        }
        if !SYSTEM_BUTTONS {
            right -= h;
            asked.close |= button(ui, right, "Close", "Close", Some(Color32::from_rgb(196, 43, 28)), &|p, c, s| {
                p.line_segment([c + vec2(-k, -k), c + vec2(k, k)], s);
                p.line_segment([c + vec2(-k, k), c + vec2(k, -k)], s);
            });
            right -= h;
            if button(ui, right, "Minimize", "Minimize", None, &|p, c, s| {
                p.line_segment([c + vec2(-k, 0.0), c + vec2(k, 0.0)], s);
            }) {
                ui.ctx().send_viewport_cmd(ViewportCommand::Minimized(true));
            }
        }
        let font = egui::TextStyle::Body.resolve(ui.style());
        let mut job = egui::text::LayoutJob::simple_singleline(title.to_string(), font, Color32::PLACEHOLDER);
        job.wrap = egui::text::TextWrapping::truncate_at_width((right - left - 6.0).max(0.0));
        let g = ui.painter().layout_job(job);
        let area = Rect::from_min_max(pos2(left, rect.top()), pos2(right, rect.bottom()));
        let at = pos2(left + 2.0, rect.center().y - g.size().y * 0.5);
        over(ui, area, &|p, col| {
            p.galley_with_override_text_color(at, g.clone(), col);
        });
        // (a collapsed window has no room for a tooltip)
        if collapsed != Some(true)
            && let Some(p) = run
            && !p.tip.is_empty()
        {
            drag.on_hover_text_at_pointer(&p.tip);
        }
    });
    asked
}

/// The edge or corner of `rect` under `p`, of the axes that resize (`axes.x`: the left and right edges).
#[cfg_attr(target_os = "macos", allow(dead_code))]
fn edge_at(rect: Rect, p: Pos2, axes: egui::Vec2b) -> Option<ResizeDirection> {
    if !rect.contains(p) {
        return None;
    }
    // the corners reach further along the edges: easier to take
    let near = |d: f32, corner: f32, on: bool| (on && d < EDGE, on && d < corner);
    let (w, wc) = near(p.x - rect.left(), 3.0 * EDGE, axes.x);
    let (e, ec) = near(rect.right() - p.x, 3.0 * EDGE, axes.x);
    let (n, nc) = near(p.y - rect.top(), 3.0 * EDGE, axes.y);
    let (s, sc) = near(rect.bottom() - p.y, 3.0 * EDGE, axes.y);
    if !(w || e || n || s) {
        return None;
    }
    use ResizeDirection as D;
    Some(match (nc, sc, wc, ec) {
        (true, _, true, _) => D::NorthWest,
        (true, _, _, true) => D::NorthEast,
        (_, true, true, _) => D::SouthWest,
        (_, true, _, true) => D::SouthEast,
        _ if n => D::North,
        _ if s => D::South,
        _ if w => D::West,
        _ => D::East,
    })
}

/// The window's outline and its edges, which resize it in the `axes` that may change: after its content, over it.
pub(crate) fn frame(ui: &mut Ui, axes: egui::Vec2b) {
    if SYSTEM_BUTTONS {
        return;
    }
    let rect = ui.ctx().viewport_rect();
    let stroke = ui.visuals().window_stroke;
    let top = ui.ctx().layer_painter(egui::LayerId::new(egui::Order::Middle, Id::new("window outline")));
    top.rect_stroke(rect, 0.0, stroke, egui::StrokeKind::Inside);
    if !axes.any() {
        return;
    }
    let Some(dir) = ui.input(|i| i.pointer.latest_pos()).and_then(|p| edge_at(rect, p, axes)) else { return };
    // the edge under the pointer takes the press, not what is beneath
    let strip = match dir {
        ResizeDirection::North => rect.with_max_y(rect.top() + EDGE),
        ResizeDirection::South => rect.with_min_y(rect.bottom() - EDGE),
        ResizeDirection::West => rect.with_max_x(rect.left() + EDGE),
        ResizeDirection::East => rect.with_min_x(rect.right() - EDGE),
        _ => {
            let c = |x: f32, y: f32| Rect::from_center_size(pos2(x, y), vec2(6.0 * EDGE, 6.0 * EDGE));
            let (x, y) = match dir {
                ResizeDirection::NorthWest => (rect.left(), rect.top()),
                ResizeDirection::NorthEast => (rect.right(), rect.top()),
                ResizeDirection::SouthWest => (rect.left(), rect.bottom()),
                _ => (rect.right(), rect.bottom()),
            };
            c(x, y).intersect(rect)
        }
    };
    let r = ui.interact(strip, ui.id().with("edge"), Sense::drag());
    if r.hovered() || r.is_pointer_button_down_on() {
        ui.ctx().set_cursor_icon(match dir {
            ResizeDirection::North | ResizeDirection::South => egui::CursorIcon::ResizeVertical,
            ResizeDirection::West | ResizeDirection::East => egui::CursorIcon::ResizeHorizontal,
            ResizeDirection::NorthWest | ResizeDirection::SouthEast => egui::CursorIcon::ResizeNwSe,
            _ => egui::CursorIcon::ResizeNeSw,
        });
    }
    if r.is_pointer_button_down_on() && ui.input(|i| i.pointer.primary_pressed()) {
        ui.ctx().send_viewport_cmd(ViewportCommand::BeginResize(dir));
    }
}

/// The main window owns the tools' windows (Windows): they stay over it, collapsed ones too, and are minimized with
/// it; it is never blocked by them. `title` is the tool window's. True: done (or nothing to do on this system).
#[cfg(windows)]
pub(crate) fn own(title: &str) -> bool {
    use windows_sys::Win32::Foundation::{HWND, LPARAM};
    use windows_sys::Win32::System::Threading::GetCurrentThreadId;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        EnumThreadWindows, GWLP_HWNDPARENT, GetWindowTextW, SetWindowLongPtrW,
    };
    struct Search {
        title: Vec<u16>,
        found: HWND,
    }
    unsafe extern "system" fn each(h: HWND, p: LPARAM) -> i32 {
        // SAFETY: `p` is the `Search` below, alive during the enumeration, which calls this on the same thread
        let s = unsafe { &mut *(p as *mut Search) };
        let mut text = [0u16; 256];
        // SAFETY: the buffer and its length
        let n = unsafe { GetWindowTextW(h, text.as_mut_ptr(), text.len() as i32) }.max(0) as usize;
        if text[..n] == s.title[..] {
            s.found = h;
            return 0;
        }
        1
    }
    let main = MAIN.load(Ordering::Relaxed) as HWND;
    if main.is_null() {
        return true;
    }
    let mut s = Search { title: title.encode_utf16().take(255).collect(), found: std::ptr::null_mut() };
    // SAFETY: this thread's windows, visited by `each` with `s`
    unsafe { EnumThreadWindows(GetCurrentThreadId(), Some(each), &raw mut s as LPARAM) };
    if s.found.is_null() || s.found == main {
        return false;
    }
    // SAFETY: both are windows of this thread, alive
    unsafe { SetWindowLongPtrW(s.found, GWLP_HWNDPARENT, main as isize) };
    true
}

#[cfg(not(windows))]
pub(crate) fn own(_title: &str) -> bool {
    true
}

/// The main window's handle (Windows).
#[cfg(windows)]
static MAIN: std::sync::atomic::AtomicIsize = std::sync::atomic::AtomicIsize::new(0);

/// Remembers the main window, which owns the others.
pub(crate) fn set_main_window(frame: &eframe::Frame) {
    #[cfg(windows)]
    if MAIN.load(Ordering::Relaxed) == 0 {
        use eframe::wgpu::rwh::{HasWindowHandle, RawWindowHandle};
        if let Ok(h) = frame.window_handle()
            && let RawWindowHandle::Win32(h) = h.as_raw()
        {
            MAIN.store(h.hwnd.get(), Ordering::Relaxed);
        }
    }
    #[cfg(not(windows))]
    let _ = frame;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(key: usize, phase: Option<Phase>, fraction: f64, ago: u64) -> Run {
        Run {
            key,
            title: format!("run {key}"),
            message: String::new(),
            fraction,
            phase,
            ended: 0.0,
            started: Instant::now() + std::time::Duration::from_secs(1000 - ago),
        }
    }

    #[test]
    fn the_runs_of_a_window_are_one_bar() {
        assert_eq!(summary(&[]), None);
        // two under way and one that ended: the mean of the two
        let p = summary(&[
            run(1, Some(Phase::Done), 1.0, 1),
            run(2, Some(Phase::Running), 0.8, 9),
            run(3, Some(Phase::Waiting), 0.0, 5),
        ])
        .unwrap();
        assert_eq!((p.key, p.phase), (3, Phase::Running));
        assert!((p.fraction - 0.4).abs() < 1e-6);
        assert_eq!(p.tip, "run 2\nrun 3");
        // none under way: how the newest ended; a cancelled one leaves no bar
        let p = summary(&[run(1, Some(Phase::Failed), 0.3, 9), run(2, Some(Phase::Done), 1.0, 5)]).unwrap();
        assert_eq!((p.key, p.phase, p.fraction), (2, Phase::Done, 1.0));
        assert_eq!(summary(&[run(1, Some(Phase::Done), 1.0, 9), run(2, None, 0.5, 5)]), None);
    }

    /// What a click at `at` of a 460 x 300 window does: the bar's answer and the commands to the system.
    fn clicked(at: Pos2, times: usize, collapsed: Option<bool>) -> (Asked, Vec<ViewportCommand>) {
        let ctx = egui::Context::default();
        let run = summary(&[run(1, Some(Phase::Running), 0.5, 1)]);
        let (mut asked, mut cmds) = (Asked::default(), Vec::new());
        let press = |pressed| egui::Event::PointerButton {
            pos: at,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: Default::default(),
        };
        let mut frames = vec![vec![], vec![egui::Event::PointerMoved(at)], vec![]];
        for _ in 0..times {
            frames.extend([vec![press(true)], vec![press(false)]]);
        }
        for (k, events) in frames.into_iter().enumerate() {
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(460.0, 300.0))),
                time: Some(k as f64 * 0.03),
                events,
                ..Default::default()
            };
            let mut out = ctx.run_ui(input, |ui| {
                let a = bar(ui, "Speckle filter", collapsed, run.as_ref(), &mut 0);
                asked.close |= a.close;
                asked.toggle ^= a.toggle;
                frame(ui, egui::Vec2b::TRUE);
            });
            out.textures_delta.clear();
            cmds.extend(out.viewport_output.into_values().flat_map(|v| v.commands));
        }
        // (egui's own, at its first frame)
        cmds.retain(|c| !matches!(c, ViewportCommand::SetTheme(_)));
        (asked, cmds)
    }

    #[test]
    fn the_title_bars_buttons_answer() {
        // (after macOS' own buttons)
        let arrow = pos2(14.0 + if SYSTEM_BUTTONS { SYSTEM_BUTTONS_WIDTH } else { 0.0 }, 14.0);
        for collapsed in [false, true] {
            let (a, c) = clicked(arrow, 1, Some(collapsed));
            assert!(a.toggle && !a.close && c.is_empty(), "the arrow: {c:?}");
        }
        if !SYSTEM_BUTTONS {
            let (a, c) = clicked(pos2(446.0, 14.0), 1, Some(false));
            assert!(a.close && !a.toggle && c.is_empty(), "the X: {c:?}");
            let (a, c) = clicked(pos2(418.0, 14.0), 1, Some(false));
            assert!(!a.close && !a.toggle && c == [ViewportCommand::Minimized(true)], "minimize: {c:?}");
        }
        // the title: once is nothing, twice collapses; a dialog does not collapse
        assert!(!clicked(pos2(220.0, 14.0), 1, Some(false)).0.toggle);
        assert!(clicked(pos2(220.0, 14.0), 2, Some(false)).0.toggle);
        assert!(!clicked(pos2(220.0, 14.0), 2, None).0.toggle);
        // the foot's edge resizes
        if !SYSTEM_BUTTONS {
            let (_, c) = clicked(pos2(220.0, 299.0), 1, Some(false));
            assert_eq!(c, [ViewportCommand::BeginResize(ResizeDirection::South)]);
        }
    }

    #[test]
    fn an_ended_runs_bar_waits_on_a_collapsed_window() {
        let mut p = summary(&[run(7, Some(Phase::Done), 1.0, 1)]).unwrap();
        p.ended = 3600.0;
        let mut seen = 0;
        assert!(shown(&p, true, &mut seen));
        // opened after its time: gone, and it does not come back when the window collapses again
        assert!(!shown(&p, false, &mut seen));
        assert!(!shown(&p, true, &mut seen));
        // the next run is another
        p.key = 8;
        p.ended = 1.0;
        assert!(shown(&p, false, &mut seen));
    }

    #[test]
    fn a_job_finds_its_window() {
        assert_eq!(window_of("stac"), Some(Id::new("stac window")));
        assert_eq!(window_of("ccdc"), Some(Id::new(("zeit tool", &"ccdc".to_string()))));
        assert_eq!(window_of("TempCNN"), Some(Id::new("ml window")));
        assert_eq!(window_of("areas"), None);
        // Janus' own names are not a Zeit tool's: the window would be the wrong one
        for t in &janus_zeit::manifest().tools {
            assert_eq!(window_of(&t.id), Some(Id::new(("zeit tool", &t.id))), "{}", t.id);
        }
    }

    #[test]
    fn edges_and_corners() {
        let r = Rect::from_min_size(pos2(0.0, 0.0), vec2(400.0, 300.0));
        let at = |x, y| edge_at(r, pos2(x, y), egui::Vec2b::TRUE);
        assert_eq!(at(200.0, 150.0), None);
        assert_eq!(at(1.0, 150.0), Some(ResizeDirection::West));
        assert_eq!(at(399.0, 150.0), Some(ResizeDirection::East));
        assert_eq!(at(200.0, 299.0), Some(ResizeDirection::South));
        assert_eq!(at(200.0, 1.0), Some(ResizeDirection::North));
        assert_eq!(at(399.0, 291.0), Some(ResizeDirection::SouthEast));
        assert_eq!(at(8.0, 1.0), Some(ResizeDirection::NorthWest));
        assert_eq!(at(500.0, 1.0), None);
    }

    #[test]
    fn a_fixed_axis_has_no_edges() {
        let r = Rect::from_min_size(pos2(0.0, 0.0), vec2(400.0, 300.0));
        let width = |x, y| edge_at(r, pos2(x, y), egui::Vec2b::new(true, false));
        let height = |x, y| edge_at(r, pos2(x, y), egui::Vec2b::new(false, true));
        // a fixed height: only the sides, the corners horizontal
        assert_eq!(width(200.0, 299.0), None);
        assert_eq!(width(200.0, 1.0), None);
        assert_eq!(width(399.0, 291.0), Some(ResizeDirection::East));
        assert_eq!(width(1.0, 1.0), Some(ResizeDirection::West));
        // a fixed width: only the top and the foot
        assert_eq!(height(1.0, 150.0), None);
        assert_eq!(height(399.0, 299.0), Some(ResizeDirection::South));
        assert_eq!(height(8.0, 1.0), Some(ResizeDirection::North));
        assert_eq!(edge_at(r, pos2(1.0, 1.0), egui::Vec2b::FALSE), None);
    }
}
