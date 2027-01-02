//! The side panels: Display (date, mode, colormap, stretch, histogram), Layers (the series), Statistics (the
//! cursor's pixel) and Performance (the timings this phase is judged by, RUST_MIGRATION.md).

use egui::{Color32, ComboBox, Grid, Rect, Sense, Slider, Ui, vec2};
use janus_cube::multidim::format_g;
use janus_cube::spectral::{COMPOSITES, INDICES, composite_layers, index_bands};
use janus_cube::{BandSelection, QaRule};
use janus_gpu::{Mode, colormaps};

use crate::app::State;
use crate::colormap_picker::{self, Offer};
use crate::display::{MODE_ORDER, POWER_DB_NOTE, Stretch, mode_name_of, range_label};
use crate::theme;

/// A section's title with a line after it (ImGui's SeparatorText).
/// A window of Janus: naturally an OS window of its own (an egui viewport) that can be moved to another screen,
/// opening centred on the main window and remembering its size across openings and runs. In inline mode (`--shots` /
/// `--screenshot`) or with `inline_only` it is drawn inside the main window with a thin title bar.
pub(crate) fn window<'a>(title: impl Into<egui::WidgetText>, ctx: &egui::Context) -> PanelWindow<'a> {
    let style = ctx.global_style();
    let m = style.spacing.window_margin;
    let bar =
        egui::Frame::window(&style).inner_margin(egui::Margin { left: m.left, right: m.right, top: 3, bottom: 3 });
    let title: egui::WidgetText = title.into();
    let text = title.text().to_string();
    let id = egui::Id::new(text.as_str());
    PanelWindow {
        win: egui::Window::new(title).title_frame(bar).id(id),
        title: text,
        id,
        open: None,
        size: vec2(340.0, 420.0),
        min_size: vec2(240.0, 140.0),
        os_resizable: true,
        collapsible: true,
        fitted: false,
        shrinkable: false,
        fixed_width: false,
        max_width: None,
        inline_only: false,
    }
}

// ---------------------------------------------------------------------------------------------------------------
// OS windows (egui viewports) and inline fallback for screenshots.

fn inline_windows_key() -> egui::Id {
    egui::Id::new("janus inline windows")
}

/// Draw `PanelWindow` / `PanelModal` inside the main window instead of OS viewports (`--shots` / `--screenshot`).
pub(crate) fn set_inline_windows(ctx: &egui::Context, on: bool) {
    ctx.data_mut(|d| d.insert_temp(inline_windows_key(), on));
}

fn inline_windows(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp::<bool>(inline_windows_key())).unwrap_or(false)
}

fn window_icon_key() -> egui::Id {
    egui::Id::new("janus window icon")
}

/// Registers the Janus window icon applied to every OS viewport opened by `PanelWindow` and `PanelModal`.
pub(crate) fn set_window_icon(ctx: &egui::Context, icon: std::sync::Arc<egui::IconData>) {
    ctx.data_mut(|d| d.insert_temp(window_icon_key(), icon));
}

fn window_icon(ctx: &egui::Context) -> Option<std::sync::Arc<egui::IconData>> {
    ctx.data(|d| d.get_temp::<std::sync::Arc<egui::IconData>>(window_icon_key()))
}

/// The height asked for a fitted window, the one it has for it and the frames it took.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Given {
    asked: f32,
    height: f32,
    waited: u32,
}

impl Given {
    /// How many frames the system has to give the height asked for.
    const FRAMES: u32 = 30;
    /// `waited` once the window has its height.
    const SETTLED: u32 = u32::MAX;
}

/// What a fitted window does in a frame.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Fit {
    /// asks the system for its content's height
    Ask,
    /// waits for the one it asked for
    Wait,
    Keep,
}

/// The inner sizes an OS window may have, its title bar and margins included (a filling window has no maximum:
/// infinite).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Limits {
    pub min: egui::Vec2,
    pub max: egui::Vec2,
}

/// The heights a fitted window may have and the one it is given.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Heights {
    lo: f32,
    hi: f32,
    target: f32,
}

/// The least height of a fitted window and of a dialog.
const FITTED_FLOOR: f32 = 140.0;
const DIALOG_FLOOR: f32 = 100.0;

/// The heights of a window whose content and frame are `total` tall: it is given its content's, up to the automatic
/// limit `cap`; past that the user may make it taller, up to its content and the `screen`. A `shrinkable` one (a
/// list) may also be made shorter.
fn height_range(total: f32, cap: f32, screen: f32, floor: f32, shrinkable: bool) -> Heights {
    let h = total.max(floor).round();
    let screen = screen.max(floor).round();
    let target = h.min(cap.max(floor).min(screen)).round();
    Heights { lo: if shrinkable { floor.min(h) } else { target }, hi: h.min(screen), target }
}

/// The widths of a fitted window: from its default one (or what its content asks for, `need`) to `max` (or half as
/// much again as the default), within the `screen`; never a maximum below the minimum.
fn width_range(default: f32, max: Option<f32>, need: f32, screen: f32) -> (f32, f32) {
    let min = default.max(need).min(screen).round();
    (min, max.unwrap_or(1.5 * default).min(screen).round().max(min))
}

/// The width a fitted window's content asks for, past its default one: raised when the content is wider than the
/// window.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Widen {
    /// the least width the content asks for (0: the default is enough)
    need: f32,
    /// a raise under way: the width and the overflow before it, and the need before it
    tried: Option<(f32, f32, f32)>,
    /// the content's width follows the window's: raising it would never end
    follows: bool,
    /// the window's width and the content's height last measured: a change of the height alone is a new content
    seen: Option<(f32, f32)>,
}

impl Widen {
    /// A frame of a window `now` wide whose content is `content` tall and `over` points wider than it. Returns a width
    /// to go back to.
    fn measure(&mut self, now: f32, content: f32, over: f32, screen: f32) -> Option<f32> {
        if self.tried.is_none() {
            match self.seen {
                Some((w, h)) if (w - now).abs() <= 2.0 => {
                    if (h - content).abs() > 3.0 {
                        (self.need, self.follows) = (0.0, false);
                        self.seen = Some((now, content));
                    }
                }
                _ => self.seen = Some((now, content)),
            }
        }
        if self.follows {
            return None;
        }
        if let Some((width, overflow, need)) = self.tried {
            // the raise is not there yet
            if now < self.need - 2.0 {
                return None;
            }
            self.tried = None;
            self.seen = None;
            if over > 2.0 && over > overflow - 0.5 * (now - width) {
                (self.need, self.follows) = (need, true);
                return Some(width);
            }
        }
        if over > 2.0 {
            let need = (now + over).ceil().min(screen);
            if need > now + 0.5 {
                self.tried = Some((now, over, self.need));
                self.need = need;
            }
        }
        None
    }
}

/// How often a size the system does not give is asked for again (once given, it counts anew).
const PUSHES: u8 = 3;

/// Asking again for a size the window should have and has not: at most `PUSHES` times, the system given time.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Push {
    tries: u8,
    wait: u32,
}

impl Push {
    /// `off`: the window is not the size it should be. `true`: ask for it now.
    fn ask(&mut self, off: bool) -> bool {
        if !off {
            *self = Self::default();
        } else if self.wait > 0 {
            self.wait -= 1;
        } else if self.tries < PUSHES {
            self.tries += 1;
            self.wait = Given::FRAMES;
            return true;
        }
        false
    }

    /// Whether something may still happen: the system's answer, or another try.
    fn pending(&self, off: bool) -> bool {
        off && (self.wait > 0 || self.tries < PUSHES)
    }
}

/// What the content of a window was measured to be in the last frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Measured {
    /// what does not fit in the height
    pub hidden: f32,
    /// by how much it is wider than the window
    pub over: f32,
    /// its own width, and the room a scroll bar takes beside it
    width: f32,
    bar: f32,
}

/// Where a window of Janus is drawn and its transient OS viewport state. It lives in the context's memory under
/// the window's id, so a window needs no field for it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct WindowState {
    /// Where (on the screen) and how large the OS window opens.
    at: Option<egui::Pos2>,
    size: Option<egui::Vec2>,
    /// The viewport it was drawn in during the last frame (the main window's is `ViewportId::ROOT`).
    pub viewport: Option<egui::ViewportId>,
    /// The size of the content drawn in the OS window during the last frame.
    pub content: Option<egui::Vec2>,
    /// The last frame the window was asked for.
    seen: u64,
    /// The height the user gave a fitted window, inside the range it has.
    user: Option<f32>,
    /// The height a fitted window was given for its content.
    fit: Option<Given>,
    /// The sizes its OS window may have.
    limits: Option<Limits>,
    widen: Widen,
    /// The tries to bring the window within its limits (its width, and a filling window's both).
    push: Push,
    /// The times a height not given was asked for again.
    pushed: u8,
    /// What the content was in the last frame, and the tallest a fitted window is made on its own.
    measured: Measured,
    cap: f32,
    /// Only its title bar is there; the size it had, to go back to.
    pub collapsed: bool,
    open_size: Option<egui::Vec2>,
    /// The last ended run whose bar was seen (`title_bar::progress_of`).
    seen_run: usize,
    /// The main window owns it (Windows).
    owned: bool,
    /// Frames since it opened, while its place is not final (`place`).
    placing: Option<u32>,
    /// The main window's rectangle last seen while placing.
    main: Option<Rect>,
}

impl WindowState {
    /// Called once in each frame the window is asked for. Returns `true` on a fresh opening (first time, or after
    /// at least one frame where it was not drawn), resetting transient viewport state.
    pub fn begin_frame(&mut self, frame: u64) -> bool {
        let opening = self.seen == 0 || self.seen.saturating_add(1) < frame;
        if opening {
            self.reset();
        }
        self.seen = frame;
        opening
    }

    /// The height range a fitted window has: the content's, or only the height asked for when there is no choice.
    fn bounds(&self, r: Heights, shrinkable: bool) -> (f32, f32) {
        match self.fit {
            Some(f) if !shrinkable && r.hi - r.lo <= 3.0 => (f.asked, f.asked),
            _ => (r.lo, r.hi.max(r.lo)),
        }
    }

    /// What a fitted window `now` tall does: it follows its content; a height the user gave it within an open range is
    /// kept (a `shrinkable` one's until it is opened again), always clamped to the range.
    fn follow(&mut self, now: f32, r: Heights, shrinkable: bool) -> Fit {
        // the range the system held the window to until now, in which the user resized it (the content's may have
        // changed in this very frame, laid out at the new size)
        let (lo, hi) = self.limits.map_or((r.lo, r.hi), |l| (l.min.y, l.max.y));
        let want = |user: Option<f32>| user.map_or(r.target, |u| u.clamp(r.lo, r.hi.max(r.lo))).round();
        let Some(mut f) = self.fit else {
            let h = want(self.user);
            self.fit = Some(Given { asked: h, height: h, waited: 0 });
            return Fit::Ask;
        };
        if f.waited < Given::SETTLED {
            // asked for and not there yet: the system takes some frames; past them, what it gave is what there is
            if (now - f.height).abs() > 2.0 && f.waited < Given::FRAMES {
                f.waited += 1;
                self.fit = Some(f);
                return Fit::Wait;
            }
            (f.height, f.waited) = (now, Given::SETTLED);
        } else if (now - f.height).abs() > 2.0 {
            f.height = now;
            // (one past the range, as egui reports a size asked of it for a frame, is the range's end)
            if hi - lo > 3.0 {
                self.user = Some(now.clamp(lo, hi));
                f.asked = want(self.user);
            }
        }
        let h = want(self.user);
        // a few points of difference are left: no window that trembles
        let changed = (h - f.asked).abs() > 3.0;
        if changed {
            self.pushed = 0;
            self.fit = Some(Given { asked: h, height: h, waited: 0 });
            return Fit::Ask;
        }
        self.fit = Some(f);
        let (lo, hi) = self.bounds(r, shrinkable);
        if now >= lo - 2.0 && now <= hi + 2.0 {
            self.pushed = 0;
        } else if self.pushed < PUSHES {
            self.pushed += 1;
            let h = now.clamp(lo, hi);
            self.fit = Some(Given { asked: h, height: h, waited: 0 });
            return Fit::Ask;
        }
        Fit::Keep
    }

    /// Resets transient viewport state when the window is closed.
    pub fn closed(&mut self) {
        self.reset();
        self.seen = 0;
    }

    fn reset(&mut self) {
        *self = Self { seen: self.seen, seen_run: self.seen_run, ..Self::default() };
    }
}

/// What the self-test reads of a window in an OS window of its own.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SizeReport {
    pub viewport: egui::ViewportId,
    pub content: egui::Vec2,
    pub measured: Measured,
    pub limits: Limits,
    pub frame: f32,
    pub cap: f32,
}

pub(crate) fn size_report(ctx: &egui::Context, id: egui::Id) -> Option<SizeReport> {
    let st = detach_load(ctx, id);
    let (viewport, content) = detached_viewport(ctx, id)?;
    Some(SizeReport {
        viewport,
        content,
        measured: st.measured,
        limits: st.limits?,
        frame: frame_height(ctx),
        cap: st.cap,
    })
}

fn detach_key(id: egui::Id) -> egui::Id {
    egui::Id::new(("detach state", id))
}

fn detach_load(ctx: &egui::Context, id: egui::Id) -> WindowState {
    ctx.data(|d| d.get_temp::<WindowState>(detach_key(id))).unwrap_or_default()
}

fn detach_store(ctx: &egui::Context, id: egui::Id, st: WindowState) {
    ctx.data_mut(|d| d.insert_temp(detach_key(id), st));
}

/// How a window's content was measured while it was drawn (`scrolled`).
fn measure_key(vid: egui::ViewportId) -> egui::Id {
    egui::Id::new(("window content measured", vid))
}

/// The viewport the window was drawn in during the last frame and the size of its content (None while it is not
/// drawn in an OS window of its own).
pub(crate) fn detached_viewport(ctx: &egui::Context, id: egui::Id) -> Option<(egui::ViewportId, egui::Vec2)> {
    let st = detach_load(ctx, id);
    if st.seen > 0 && st.seen.saturating_add(1) >= ctx.cumulative_frame_nr() {
        st.viewport.zip(st.content)
    } else {
        None
    }
}

/// The content size of a window drawn in its own OS viewport, or its `egui::Area` size when drawn inline.
pub(crate) fn window_size(ctx: &egui::Context, id: egui::Id) -> Option<egui::Vec2> {
    detached_viewport(ctx, id).map(|(_, s)| s).or_else(|| ctx.memory(|m| m.area_rect(id)).map(|r| r.size()))
}

/// Whether the window with this id was asked for in the last frame or the one before.
pub(crate) fn drawn_last_frame(ctx: &egui::Context, id: egui::Id) -> bool {
    let st = detach_load(ctx, id);
    st.seen > 0 && st.seen.saturating_add(1) >= ctx.cumulative_frame_nr()
}

fn collapse_key(id: egui::Id) -> egui::Id {
    egui::Id::new(("collapse asked", id))
}

/// Collapses a window to its title bar, or expands it (its next frame does it).
pub(crate) fn set_collapsed(ctx: &egui::Context, id: egui::Id, on: bool) {
    if detach_load(ctx, id).collapsed != on {
        ctx.data_mut(|d| d.insert_temp(collapse_key(id), true));
        ctx.request_repaint();
    }
}

/// Whether the window is collapsed to its title bar.
pub(crate) fn is_collapsed(ctx: &egui::Context, id: egui::Id) -> bool {
    detach_load(ctx, id).collapsed
}

/// Collapses or expands the window being drawn: its OS window becomes as tall as its title bar, or as it was.
fn toggle_collapsed(ctx: &egui::Context, st: &mut WindowState) {
    use egui::ViewportCommand::{InnerSize, MinInnerSize};
    let Some(now) = ctx.input(|i| i.viewport().inner_rect).map(|r| r.size()) else { return };
    let Some(lim) = st.limits else { return };
    st.collapsed = !st.collapsed;
    if st.collapsed {
        st.open_size = Some(now);
        let h = crate::title_bar::height(ctx);
        ctx.send_viewport_cmd(MinInnerSize(vec2(lim.min.x, h)));
        ctx.send_viewport_cmd(InnerSize(vec2(now.x, h)));
    } else {
        let size = st.open_size.take().unwrap_or(lim.min).max(lim.min).min(lim.max);
        if let Some(f) = &mut st.fit {
            (f.height, f.waited) = (size.y, 0);
        }
        ctx.send_viewport_cmd(MinInnerSize(lim.min));
        ctx.send_viewport_cmd(InnerSize(size));
    }
    ctx.request_repaint();
}

/// The viewport of a window in an OS window of its own.
fn detached_viewport_id(id: egui::Id) -> egui::ViewportId {
    egui::ViewportId::from_hash_of(("detached window", id))
}

/// The inner size an OS window of a window of Janus had when it was last seen, in points, `[width, height]`: what
/// `with_inner_size` takes, so that it round-trips. Its place is not kept: a window opens centred on the main one.
fn sizes_key() -> egui::Id {
    egui::Id::new("detached windows size")
}

/// The sizes kept, by the window's title (stable between runs, unlike its id's hash). They live in the context's
/// memory; `pump_settings` carries them to and from the settings file.
pub(crate) fn detach_sizes(ctx: &egui::Context) -> Vec<(String, [f32; 2])> {
    ctx.data(|d| d.get_temp::<Vec<(String, [f32; 2])>>(sizes_key())).unwrap_or_default()
}

pub(crate) fn set_detach_sizes(ctx: &egui::Context, sizes: Vec<(String, [f32; 2])>) {
    ctx.data_mut(|d| d.insert_temp(sizes_key(), sizes));
}

/// How many windows' sizes are kept.
const MAX_SIZES: usize = 64;

/// Keeps the size of the OS window being drawn (called inside its viewport), when it changed. A minimized window or
/// one not placed yet is left out. A collapsed one keeps the size it opens to (`open_size`).
fn record_size(ctx: &egui::Context, key: &str, open_size: Option<egui::Vec2>) {
    let (inner, minimized) = ctx.input(|i| (i.viewport().inner_rect, i.viewport().minimized));
    let Some(inner) = inner else { return };
    let size = open_size.unwrap_or(inner.size());
    if minimized == Some(true) || size.x < 100.0 || size.y < 60.0 {
        return;
    }
    // whole points: no jitter from the scale factor's fractions
    let s = [size.x.round(), size.y.round()];
    let mut all = detach_sizes(ctx);
    match all.iter_mut().find(|(k, _)| k == key) {
        Some(e) if e.1 == s => return,
        Some(e) => e.1 = s,
        None => {
            if all.len() >= MAX_SIZES {
                all.remove(0);
            }
            all.push((key.to_string(), s));
        }
    }
    set_detach_sizes(ctx, all);
}

/// Where a window `size` large goes to be centred on the main one, its title bar kept within reach: not left of the
/// main window nor above its title bar.
pub(crate) fn centred(main: Rect, size: egui::Vec2) -> egui::Pos2 {
    let at = main.center() - size * 0.5;
    egui::pos2(at.x.round().max(main.left() + 16.0), at.y.round().max(main.top() + 36.0))
}

/// A fresh opening: the size kept (or `init_size`), centred on the main window, and placed again while it settles
/// (`place`).
fn window_start(ctx: &egui::Context, st: &mut WindowState, title: &str, main: Option<Rect>, init_size: egui::Vec2) {
    let saved = detach_sizes(ctx).into_iter().find(|(k, _)| k == title).map(|e| e.1);
    let size = saved.map_or(init_size, |[w, h]| vec2(w, h));
    st.size = Some(size);
    st.at = main.map(|m| centred(m, size));
    st.placing = Some(0);
}

/// The frames a window that opens has to get to its place (a system that places windows itself never says it is
/// there).
const PLACE_FRAMES: u32 = 20;
/// The main window's frame from which its rectangle is taken as the one it stays at (it is maximized on the first).
const MAIN_SETTLED: u64 = 8;

/// Whether a window that opens is in its place after `waited` frames: its size `settled`, `there` where it is wanted,
/// the main window `still` where it was and past its first `frame`s; or it has waited long enough.
fn placed(waited: u32, settled: bool, there: bool, still: bool, frame: u64) -> bool {
    waited >= PLACE_FRAMES || settled && there && still && frame >= MAIN_SETTLED
}

/// Keeps a window that opens centred on the main one until its size is settled (a fitted one takes its content's
/// height) and the main window stays where it is. Called in the window's viewport after `size_window`.
fn place(ctx: &egui::Context, st: &mut WindowState, main: Option<Rect>, settled: bool, frame: u64) {
    let Some(waited) = st.placing else { return };
    let mut there = false;
    if let Some((outer, main)) = ctx.input(|i| i.viewport().outer_rect).zip(main) {
        let want = centred(main, outer.size());
        there = (outer.min - want).length() <= 1.5;
        if !there {
            ctx.send_viewport_cmd(egui::ViewportCommand::OuterPosition(want));
        }
    }
    let still = st.main == main;
    st.main = main;
    let waited = waited + 1;
    st.placing = (!placed(waited, settled, there, still, frame)).then_some(waited);
    // the main window's too: it draws this one, and a window not shown yet may not be asked to redraw itself
    ctx.request_repaint();
    ctx.request_repaint_of(egui::ViewportId::ROOT);
}

/// The OS window's builder: titled, sized, within its limits, resizable, with icon and initial position. The inner
/// size is the one it opened with (egui resizes a window whose builder changes it).
fn os_window_builder(
    ctx: &egui::Context,
    title: &str,
    st: &mut WindowState,
    default_size: egui::Vec2,
    resizable: bool,
) -> egui::ViewportBuilder {
    let size = st.size.unwrap_or(default_size);
    let lim = st.limits.unwrap_or(Limits { min: vec2(200.0, 100.0), max: egui::Vec2::INFINITY });
    let min_h = if st.collapsed { crate::title_bar::height(ctx) } else { lim.min.y };
    let mut builder = egui::ViewportBuilder::default()
        .with_title(format!("Janus - {title}"))
        .with_inner_size(size)
        .with_min_inner_size([lim.min.x, min_h])
        .with_resizable(resizable);
    // a window with a maximum always gives one: egui keeps the last one otherwise
    if lim.max.x.is_finite() {
        builder = builder.with_max_inner_size(lim.max);
    }
    builder = crate::title_bar::undecorated(builder);
    if let Some(icon) = window_icon(ctx) {
        builder = builder.with_icon(icon);
    }
    if let Some(at) = st.at.take() {
        builder = builder.with_position(at);
    }
    // Windows creates a window visible at its own place and size and moves it then: it is shown once it is sized and
    // in place. Other systems are left alone: not tested there, and they may not lay out a hidden window.
    if cfg!(windows) {
        builder = builder.with_visible(st.placing.is_none());
    }
    builder
}

/// How a window's size follows its content.
#[derive(Clone, Copy)]
struct Rules {
    fitted: bool,
    shrinkable: bool,
    /// the content sets its width (`ui.set_width`): the window's is the content's
    fixed_width: bool,
    /// the default width and the maximum given, at the current font
    width: f32,
    max_width: Option<f32>,
    floor: f32,
    /// a filling window's minimum
    min_size: egui::Vec2,
}

/// What is around a window: the main window, the screen and the tallest a fitted one is made on its own.
#[derive(Clone, Copy)]
struct Around {
    main: Option<Rect>,
    monitor: Option<egui::Vec2>,
    cap: f32,
}

impl Around {
    fn of(ctx: &egui::Context) -> Self {
        // (a minimized window is parked far away: nothing is placed by it)
        let (main, monitor) = ctx.input(|i| {
            let v = i.viewport();
            (v.outer_rect.filter(|_| v.minimized != Some(true)), v.monitor_size)
        });
        Self { main, monitor, cap: fitted_height(ctx) * 0.85 }
    }

    /// The largest inner size a window is given on the screen.
    fn screen(&self) -> egui::Vec2 {
        self.monitor.map_or(vec2(f32::MAX, self.cap), |m| vec2(m.x - 40.0, m.y - 80.0))
    }
}

impl Rules {
    /// The limits of a window that opens, before its content is measured.
    fn first_limits(&self, around: &Around) -> Limits {
        let screen = around.screen();
        if !self.fitted {
            return Limits { min: self.filling_min(screen), max: egui::Vec2::INFINITY };
        }
        let (min_w, max_w) = if self.fixed_width {
            (200.0, screen.x.min(10_000.0))
        } else {
            width_range(self.width, self.max_width, 0.0, screen.x)
        };
        Limits { min: vec2(min_w, self.floor), max: vec2(max_w, screen.y.max(around.cap).max(self.floor)) }
    }

    fn filling_min(&self, screen: egui::Vec2) -> egui::Vec2 {
        vec2(self.min_size.x.min(screen.x).max(200.0), self.min_size.y.min(screen.y).max(100.0))
    }
}

/// What an OS window has beside its content: the panel's margins and the outline.
fn frame_width(ctx: &egui::Context) -> f32 {
    let margin = egui::Frame::central_panel(&ctx.global_style()).inner_margin;
    f32::from(margin.left) + f32::from(margin.right) + 2.0
}

/// The window's limits after its content was drawn (in its viewport), and the size asked of the system when it
/// should be another. `true`: the size is settled (it may be kept).
fn size_window(ctx: &egui::Context, st: &mut WindowState, rules: Rules, around: Around) -> bool {
    use egui::ViewportCommand::{InnerSize, MaxInnerSize, MinInnerSize, OuterPosition};
    let (inner, outer, minimized) = ctx.input(|i| {
        let v = i.viewport();
        (v.inner_rect, v.outer_rect, v.minimized)
    });
    let Some(now) = inner.map(|r| r.size()).filter(|s| s.y >= 30.0 && minimized != Some(true)) else { return false };
    let screen = around.screen();
    let measured = st.measured;
    let mut back = None;
    let mut fit = Fit::Keep;
    let limits = if rules.fitted {
        let Some(content) = st.content.filter(|c| c.y + measured.hidden > 1.0) else { return false };
        let content_h = content.y + measured.hidden;
        let (min_w, max_w) = if rules.fixed_width {
            let w = (measured.width + measured.bar + frame_width(ctx)).ceil().min(screen.x);
            (w, w)
        } else {
            // (a window not yet, or no longer, within its limits says nothing of what its content asks for)
            if st.limits.is_none_or(|l| now.x >= l.min.x - 2.0 && now.x <= l.max.x + 2.0) {
                back = st.widen.measure(now.x, content_h, measured.over, screen.x);
            }
            width_range(rules.width, rules.max_width, st.widen.need, screen.x)
        };
        let r = height_range(content_h + frame_height(ctx), around.cap, screen.y, rules.floor, rules.shrinkable);
        fit = st.follow(now.y, r, rules.shrinkable);
        let (lo, hi) = st.bounds(r, rules.shrinkable);
        Limits { min: vec2(min_w, lo), max: vec2(max_w, hi) }
    } else {
        Limits { min: rules.filling_min(screen), max: egui::Vec2::INFINITY }
    };
    let changed = st.limits != Some(limits);
    if changed {
        st.limits = Some(limits);
        st.push = Push::default();
        // the limits before the size: the old maximum would clamp the new one
        ctx.send_viewport_cmd(MinInnerSize(limits.min));
        if limits.max.x.is_finite() {
            ctx.send_viewport_cmd(MaxInnerSize(limits.max));
        }
    }
    let width = back.unwrap_or(now.x).max(limits.min.x).min(limits.max.x);
    let off = if rules.fitted {
        (width - now.x).abs() > 2.0
    } else {
        now.x < limits.min.x - 2.0 || now.y < limits.min.y - 2.0
    };
    let push = st.push.ask(off);
    if fit == Fit::Ask || push {
        let height = match st.fit {
            Some(f) if rules.fitted && f.waited < Given::SETTLED => f.asked,
            _ => now.y.max(limits.min.y).min(limits.max.y),
        };
        // over the main window it stays within it: moved up rather than off the screen's foot (one that opens is
        // centred by `place`)
        if st.placing.is_none()
            && height > now.y
            && let Some(p) = outer.zip(around.main).and_then(|(o, m)| raised(o, height, m))
        {
            ctx.send_viewport_cmd(OuterPosition(p));
        }
        ctx.send_viewport_cmd(InnerSize(vec2(width, height)));
    }
    let pending = changed || fit != Fit::Keep || st.widen.tried.is_some() && off || st.push.pending(off);
    if pending {
        ctx.request_repaint();
    }
    !pending
}

/// A window of Janus (`window`, `fitted_window`): drawn natively as an OS window (an egui viewport) that can be
/// moved freely to any screen, or inline inside the main window when `inline_only` or `inline_windows(ctx)` is set.
#[must_use = "You should call .show()"]
pub(crate) struct PanelWindow<'a> {
    win: egui::Window<'a>,
    title: String,
    id: egui::Id,
    open: Option<&'a mut bool>,
    /// The default size for the OS window when no size is kept.
    size: egui::Vec2,
    min_size: egui::Vec2,
    os_resizable: bool,
    collapsible: bool,
    fitted: bool,
    /// A list that may be made shorter than its content.
    shrinkable: bool,
    /// The content sets the width (`ui.set_width`).
    fixed_width: bool,
    /// The widest a fitted window gets, at the default font size.
    max_width: Option<f32>,
    inline_only: bool,
}

impl<'a> PanelWindow<'a> {
    pub fn id(mut self, id: egui::Id) -> Self {
        self.win = self.win.id(id);
        self.id = id;
        self
    }
    pub fn open(mut self, open: &'a mut bool) -> Self {
        self.open = Some(open);
        self
    }
    pub fn resizable(mut self, r: impl Into<egui::Vec2b>) -> Self {
        let r = r.into();
        if !self.fitted || !r.any() {
            self.os_resizable = r.any();
        }
        self.win = self.win.resizable(r);
        self
    }
    pub fn collapsible(mut self, c: bool) -> Self {
        self.collapsible = c;
        self.win = self.win.collapsible(c);
        self
    }
    /// Like `current_pos`, `anchor` and `pivot`, counts only for a window drawn inline (`--shots` / `--screenshot`):
    /// an OS window always opens centred on the main one (`window_start`).
    pub fn default_pos(mut self, p: impl Into<egui::Pos2>) -> Self {
        self.win = self.win.default_pos(p);
        self
    }
    pub fn current_pos(mut self, p: impl Into<egui::Pos2>) -> Self {
        self.win = self.win.current_pos(p);
        self
    }
    pub fn anchor(mut self, a: egui::Align2, offset: impl Into<egui::Vec2>) -> Self {
        self.win = self.win.anchor(a, offset);
        self
    }
    pub fn pivot(mut self, p: egui::Align2) -> Self {
        self.win = self.win.pivot(p);
        self
    }
    pub fn default_size(mut self, s: impl Into<egui::Vec2>) -> Self {
        let s = s.into();
        self.size = s;
        self.win = self.win.default_size(s);
        self
    }
    pub fn default_width(mut self, w: f32) -> Self {
        self.size.x = w;
        self.win = self.win.default_width(w);
        self
    }
    pub fn default_height(mut self, h: f32) -> Self {
        self.size.y = h;
        self.win = self.win.default_height(h);
        self
    }
    pub fn fixed_size(mut self, s: impl Into<egui::Vec2>) -> Self {
        let s = s.into();
        self.size = s;
        self.win = self.win.fixed_size(s);
        self
    }
    pub fn min_size(mut self, s: impl Into<egui::Vec2>) -> Self {
        let s = s.into();
        self.min_size = s;
        self.win = self.win.min_size(s);
        self
    }
    pub fn max_width(mut self, w: f32) -> Self {
        self.win = self.win.max_width(w);
        self.max_width = Some(w);
        self
    }
    pub fn max_height(mut self, h: f32) -> Self {
        self.win = self.win.max_height(h);
        self
    }

    /// A fitted window the user may make shorter than its content (a list, scrolled).
    pub fn shrinkable(mut self) -> Self {
        self.shrinkable = true;
        self
    }

    /// A fitted window as wide as its content, which sets its own width.
    pub fn fixed_width(mut self) -> Self {
        self.fixed_width = true;
        self
    }

    /// Keeps an internal fixture window inside the main window instead of opening an OS viewport.
    pub fn inline_only(mut self) -> Self {
        self.inline_only = true;
        self
    }

    /// Draws the window: as an OS viewport by default, or inside the main window when `inline_only` or
    /// `inline_windows(ctx)` is enabled. The return value is only produced in inline mode.
    pub fn show<R>(
        self,
        ctx: &egui::Context,
        add: impl FnOnce(&mut Ui) -> R,
    ) -> Option<egui::InnerResponse<Option<R>>> {
        let Self {
            mut win,
            title,
            id,
            open,
            size,
            min_size,
            os_resizable,
            collapsible,
            fitted,
            shrinkable,
            fixed_width,
            max_width,
            inline_only,
        } = self;
        if matches!(open, Some(&mut false)) {
            return None;
        }
        let frame = ctx.cumulative_frame_nr();
        let mut st = detach_load(ctx, id);
        if inline_only || inline_windows(ctx) {
            if let Some(o) = open {
                win = win.open(o);
            }
            let out = win.show(ctx, add);
            st.seen = frame;
            st.viewport = None;
            detach_store(ctx, id, st);
            return out;
        }
        let scale = crate::fit::scale_of(ctx);
        let around = Around::of(ctx);
        let rules = Rules {
            fitted,
            shrinkable,
            fixed_width,
            width: size.x,
            max_width: max_width.map(|w| w * scale),
            floor: FITTED_FLOOR,
            min_size,
        };
        let opening = st.begin_frame(frame);
        if opening {
            window_start(ctx, &mut st, &title, around.main, size);
            let lim = rules.first_limits(&around);
            st.limits = Some(lim);
            st.size = st.size.map(|s| s.max(lim.min).min(lim.max));
        }
        st.cap = around.cap;
        let vid = detached_viewport_id(id);
        ctx.data_mut(|d| d.remove_temp::<Measured>(measure_key(vid)));
        let builder = os_window_builder(ctx, &title, &mut st, size, os_resizable);
        let mut add = Some(add);
        let run = crate::title_bar::progress_of(ctx, id);
        let closed = ctx.show_viewport_immediate(vid, builder, |ui, _class| {
            st.viewport = Some(ui.ctx().viewport_id());
            if !st.owned {
                st.owned = crate::title_bar::own(&format!("Janus - {title}"));
            }
            let collapsed = collapsible.then_some(st.collapsed);
            let mut asked = crate::title_bar::bar(ui, &title, collapsed, run.as_ref(), &mut st.seen_run);
            asked.toggle |= collapsible && ui.ctx().data_mut(|d| d.remove_temp::<bool>(collapse_key(id))).is_some();
            if !st.collapsed {
                egui::CentralPanel::default().show(ui, |ui| {
                    if let Some(add) = add.take() {
                        show_content(ui, &mut st, add);
                    }
                });
            }
            crate::title_bar::frame(ui, edges(&st, os_resizable));
            let was_collapsed = st.collapsed;
            if asked.toggle {
                toggle_collapsed(ui.ctx(), &mut st);
            }
            let settled = !asked.toggle && (st.collapsed || size_window(ui.ctx(), &mut st, rules, around));
            place(ui.ctx(), &mut st, around.main, settled, frame);
            if settled || was_collapsed && !asked.toggle {
                record_size(ui.ctx(), &title, was_collapsed.then_some(st.open_size).flatten());
            }
            asked.close || ui.input(|i| i.viewport().close_requested())
        });
        if closed {
            if let Some(o) = open {
                *o = false;
            }
            st.closed();
        }
        detach_store(ctx, id, st);
        None
    }
}

/// Draws a window's content in its OS window's panel, measured.
fn show_content<R>(ui: &mut Ui, st: &mut WindowState, add: impl FnOnce(&mut Ui) -> R) -> R {
    let room = ui.available_width();
    let out = ui.scope(add);
    let size = out.response.rect.size();
    let vid = ui.ctx().viewport_id();
    let mut m = ui
        .ctx()
        .data(|d| d.get_temp::<Measured>(measure_key(vid)))
        .unwrap_or_else(|| Measured { width: size.x, ..Measured::default() });
    m.over = m.over.max(size.x - room).max(0.0);
    st.content = Some(size);
    st.measured = m;
    out.inner
}

/// Which edges of a window resize it: none of a collapsed one, nor in an axis where it has one size only.
fn edges(st: &WindowState, resizable: bool) -> egui::Vec2b {
    if !resizable || st.collapsed {
        return egui::Vec2b::FALSE;
    }
    st.limits.map_or(egui::Vec2b::TRUE, |l| egui::Vec2b::new(l.max.x - l.min.x > 0.5, l.max.y - l.min.y > 0.5))
}

/// What a dialog's content gave and whether it asks to be closed (`egui::ModalResponse`'s `inner` and
/// `should_close`).
pub(crate) struct ModalOut<T> {
    pub inner: T,
    close: bool,
}

impl<T> ModalOut<T> {
    pub fn should_close(&self) -> bool {
        self.close
    }
}

/// A dialog of Janus: naturally an OS window of its own (so the main window stays accessible and it can be moved to
/// another screen), or an `egui::Modal` in inline mode (`--shots` / `--screenshot`). Escape or closing the window
/// closes it.
#[must_use = "You should call .show()"]
pub(crate) struct PanelModal {
    id: egui::Id,
    title: String,
    default_size: egui::Vec2,
    fills: bool,
    fixed_width: bool,
    /// the content's own maximum width
    max_width: Option<f32>,
    min_size: egui::Vec2,
}

pub(crate) fn modal(id: egui::Id, title: &str) -> PanelModal {
    PanelModal {
        id,
        title: title.to_string(),
        default_size: vec2(480.0, 320.0),
        fills: false,
        fixed_width: false,
        max_width: None,
        min_size: vec2(240.0, DIALOG_FLOOR),
    }
}

impl PanelModal {
    pub fn default_size(mut self, s: impl Into<egui::Vec2>) -> Self {
        self.default_size = s.into();
        self
    }

    /// A dialog whose content fills the room it has (it does not follow it), at least `min` (at the default font).
    pub fn fills(mut self, min: impl Into<egui::Vec2>) -> Self {
        self.fills = true;
        self.min_size = min.into();
        self
    }

    /// A dialog as wide as its content, which sets its own width.
    pub fn fixed_width(mut self) -> Self {
        self.fixed_width = true;
        self
    }

    /// The width the content does not go past (`ui.set_max_width`).
    pub fn max_width(mut self, w: f32) -> Self {
        self.max_width = Some(w);
        self
    }

    pub fn show<T: Default>(self, ctx: &egui::Context, add: impl FnOnce(&mut Ui) -> T) -> ModalOut<T> {
        let Self { id, title, default_size, fills, fixed_width, max_width, min_size } = self;
        let frame = ctx.cumulative_frame_nr();
        let mut st = detach_load(ctx, id);
        if inline_windows(ctx) {
            let out = egui::Modal::new(id).show(ctx, add);
            let close = out.should_close();
            st.seen = frame;
            st.viewport = None;
            detach_store(ctx, id, st);
            return ModalOut { inner: out.inner, close };
        }
        let scale = crate::fit::scale_of(ctx);
        let around = Around::of(ctx);
        let max_width = max_width.map(|w| w + frame_width(ctx));
        let width = (default_size.x * scale).min(max_width.unwrap_or(f32::MAX));
        let default_size = vec2(width, default_size.y);
        let rules = Rules {
            fitted: !fills,
            shrinkable: false,
            fixed_width,
            width,
            max_width,
            floor: DIALOG_FLOOR,
            min_size: min_size * scale,
        };
        let opening = st.begin_frame(frame);
        if opening {
            window_start(ctx, &mut st, &title, around.main, default_size);
            let lim = rules.first_limits(&around);
            st.limits = Some(lim);
            st.size = st.size.map(|s| s.max(lim.min).min(lim.max));
        }
        st.cap = around.cap;
        let vid = detached_viewport_id(id);
        ctx.data_mut(|d| d.remove_temp::<Measured>(measure_key(vid)));
        let builder = os_window_builder(ctx, &title, &mut st, default_size, true);
        let (mut add, mut inner, mut esc) = (Some(add), None, false);
        let closed = ctx.show_viewport_immediate(vid, builder, |ui, _class| {
            st.viewport = Some(ui.ctx().viewport_id());
            if !st.owned {
                st.owned = crate::title_bar::own(&format!("Janus - {title}"));
            }
            let asked = crate::title_bar::bar(ui, &title, None, None, &mut st.seen_run);
            egui::CentralPanel::default().show(ui, |ui| {
                if let Some(add) = add.take() {
                    inner = Some(show_content(ui, &mut st, |ui| {
                        if fills {
                            add(ui)
                        } else {
                            let room = ui.available_height().max(60.0);
                            scrolled(ui, room, add)
                        }
                    }));
                }
            });
            crate::title_bar::frame(ui, edges(&st, true));
            let settled = size_window(ui.ctx(), &mut st, rules, around);
            place(ui.ctx(), &mut st, around.main, settled, frame);
            if settled {
                record_size(ui.ctx(), &title, None);
            }
            esc = ui.input(|i| i.key_pressed(egui::Key::Escape)) && !egui::Popup::is_any_open(ui.ctx());
            asked.close || ui.input(|i| i.viewport().close_requested())
        });
        let close = closed || esc;
        if close {
            st.closed();
        }
        detach_store(ctx, id, st);
        ModalOut { inner: inner.unwrap_or_default(), close }
    }
}

/// A window whose height follows its content (what a search or a choice adds below grows it, and it shrinks back),
/// up to the screen's; past that its content scrolls. The width (`width` at the default font, larger with a larger
/// one) stays the user's to change, within limits. Its content goes in `fitted_body`.
pub(crate) fn fitted_window<'a>(
    title: impl Into<egui::WidgetText>,
    ctx: &egui::Context,
    width: f32,
) -> PanelWindow<'a> {
    let max_h = fitted_height(ctx);
    let mut w =
        window(title, ctx).resizable([true, false]).default_width(width).default_height(max_h).max_height(max_h);
    w.fitted = true;
    w.os_resizable = true;
    w.size = vec2(width * crate::fit::scale_of(ctx), max_h.min(520.0));
    w
}

/// Where a window at `at` goes to be `h` tall without passing the foot of the main window, when it is over it.
fn raised(at: Rect, h: f32, main: Rect) -> Option<egui::Pos2> {
    let foot = main.bottom() - 16.0;
    (main.contains(at.min) && at.top() + h > foot)
        .then(|| egui::pos2(at.left(), (foot - h).max(main.top() + 36.0).min(at.top()).round()))
}

/// What an OS window has besides its content: its title bar, the panel's margins and the outline.
fn frame_height(ctx: &egui::Context) -> f32 {
    let margin = egui::Frame::central_panel(&ctx.global_style()).inner_margin;
    crate::title_bar::height(ctx) + f32::from(margin.top) + f32::from(margin.bottom) + 2.0
}

/// The tallest a fitted window can be: the screen less the menu bar and a gap at the bottom (the window's own
/// limit takes its title bar off).
fn fitted_height(ctx: &egui::Context) -> f32 {
    (ctx.content_rect().height() - 56.0).max(120.0)
}

/// The content of a `fitted_window`: as tall as it is, up to the screen's height, then scrolled.
pub(crate) fn fitted_body<R>(ui: &mut Ui, add: impl FnOnce(&mut Ui) -> R) -> R {
    // in an OS window of its own the content scrolls in what it has (the window is as tall as it may be)
    let max_h = if ui.ctx().viewport_id() == egui::ViewportId::ROOT {
        fitted_height(ui.ctx())
    } else {
        ui.available_height().max(120.0)
    };
    scrolled(ui, max_h, add)
}

/// A window's content in a vertical scroll `max_h` tall at most; in an OS window of its own, measured.
fn scrolled<R>(ui: &mut Ui, max_h: f32, add: impl FnOnce(&mut Ui) -> R) -> R {
    let vid = ui.ctx().viewport_id();
    let room = ui.available_width();
    let out = egui::ScrollArea::vertical().auto_shrink([false, true]).max_height(max_h).show(ui, add);
    if vid != egui::ViewportId::ROOT {
        // what does not fit: the window needs it besides what it shows (this and what is above and below)
        let hidden = (out.content_size.y - out.inner_rect.height()).max(0.0);
        let m = Measured {
            hidden,
            over: (out.content_size.x - room).max(0.0),
            width: out.content_size.x,
            bar: if hidden > 3.0 { ui.spacing().scroll.allocated_width() } else { 0.0 },
        };
        ui.ctx().data_mut(|d| d.insert_temp(measure_key(vid), m));
    }
    out.inner
}

pub(crate) fn section(ui: &mut Ui, title: &str) {
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.strong(title);
        ui.add(egui::Separator::default().horizontal());
    });
}

/// A colormap's gradient with its name, `width` points wide (ImPlot's ColormapButton).
pub(crate) fn colormap_button(ui: &mut Ui, cmap: usize, width: f32) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(vec2(width, crate::fit::scaled(ui, 20.0)), Sense::click());
    let cm = &colormaps::all()[cmap];
    let n = if cm.qualitative { cm.keys().count() } else { 48 };
    for i in 0..n {
        let c = if cm.qualitative { cm.keys().nth(i).unwrap() } else { cm.sample((i as f32 + 0.5) / n as f32) };
        let x0 = rect.min.x + rect.width() * i as f32 / n as f32;
        let r =
            Rect::from_min_max(egui::pos2(x0, rect.min.y), egui::pos2(x0 + rect.width() / n as f32 + 0.5, rect.max.y));
        ui.painter().rect_filled(r, 0.0, Color32::from_rgb(c[0], c[1], c[2]));
    }
    // the name over it, legible on any colours: outlined in black
    let font = egui::FontId::proportional(crate::fit::scaled(ui, 13.0));
    for (dx, dy) in
        [(-1.0, -1.0), (0.0, -1.0), (1.0, -1.0), (-1.0, 0.0), (1.0, 0.0), (-1.0, 1.0), (0.0, 1.0), (1.0, 1.0)]
    {
        let at = rect.center() + vec2(dx, dy);
        ui.painter().text(at, egui::Align2::CENTER_CENTER, cm.name, font.clone(), Color32::BLACK);
    }
    ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, cm.name, font, Color32::WHITE);
    if resp.hovered() {
        ui.painter().rect_stroke(rect, 0.0, egui::Stroke::new(1.0, Color32::WHITE), egui::StrokeKind::Inside);
    }
    resp
}

impl State {
    /// What the active series allows (C++ modeAvailable): class codes have no means or trends; a single date no
    /// temporal statistics; a stack of variables neither (a mean of different variables means nothing), only its
    /// bands one at a time or three as RGB.
    pub(crate) fn mode_available(&self, m: Mode) -> bool {
        let n = self.session.as_ref().map_or(0, |s| s.info.t());
        let stack = self.session.as_ref().is_some_and(|s| s.info.stack);
        if self.classes.on() {
            m == Mode::Value
        } else if m == Mode::Similarity {
            n >= 3 && !stack
        } else if m == Mode::Phase {
            // a series of dates round the year
            n >= 6 && !stack && self.session.as_ref().is_some_and(|s| s.info.time_is_date && !s.info.spectral)
        } else {
            m == Mode::Value || m == Mode::Rgb || (n >= 2 && !stack)
        }
    }

    /// The Display panel (app.cpp, uiLayer): the series, its bands, what the map shows (mode, colormap, stretch,
    /// histogram) and the detail at full resolution.
    pub fn display_ui(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        if self.canvas_active() {
            if self.map_view_mode() {
                ui.weak("The map is in a vector layer's CRS: the series' display is not editable here.");
                ui.weak("Go back to the series' CRS (Layers > the layer's menu) to change it.");
            } else {
                ui.weak("Only vector layers are open: the map stands on their CRS and extent.");
                ui.weak("Open a series (File > Open) to see its values; the vector layers stay.");
            }
            return;
        }
        // a run's map selected in Layers: its own colours (the active series' again once a series is clicked)
        if let Some(k) = self.selected_result() {
            self.result_display_ui(ui, k);
            return;
        }
        let Some(s) = &self.session else {
            ui.weak("No series open.");
            if ui
                .add_sized([ui.available_width(), crate::fit::button_height(ui)], egui::Button::new("Open file(s)..."))
                .clicked()
                && let Some(files) = rfd::FileDialog::new().pick_files()
            {
                self.open_inputs(files.iter().map(|f| f.to_string_lossy().into_owned()).collect(), true, &ctx);
            }
            if ui
                .add_sized([ui.available_width(), crate::fit::button_height(ui)], egui::Button::new("Open folder..."))
                .clicked()
                && let Some(dir) = rfd::FileDialog::new().pick_folder()
            {
                self.open_inputs(vec![dir.to_string_lossy().into_owned()], true, &ctx);
            }
            return;
        };
        let info = s.info.clone();
        let n = info.t();
        if let Some(l) = self.layers.get(self.active) {
            ui.colored_label(theme::accent(), &l.name);
        }
        section(ui, "Series");
        ui.add(egui::Label::new(&info.description).wrap());
        let what = info.steps_noun();
        ui.label(format!("{n} {what}: {} to {}", info.layers[0].label, info.layers[n - 1].label));
        ui.label(format!("{} x {} px, {}", info.width, info.height, info.data_type));
        let crs = if info.crs_name.is_empty() { "(no CRS)" } else { &info.crs_name };
        ui.add(egui::Label::new(format!("CRS: {crs} {}", info.crs_authority)).wrap());
        if let Some(g) = info.geo_transform {
            ui.label(format!("Pixel: {} x {}", format_g(g[1], 6), format_g(g[5].abs(), 6)));
        }
        // one file of several bands without dates: a stack of variables or a series, as its bands' names say
        // unless set here
        let one_file = info.layers.iter().all(|l| l.path == info.layers[0].path);
        if n > 1 && one_file && !info.spectral && !info.time_is_date && !info.multidim && info.bands_per_date <= 1 {
            let mut stack = info.stack;
            if ui
                .checkbox(&mut stack, "A stack of variables")
                .on_hover_text(
                    "On: each band is a variable of its own (its own stretch, its own classes), shown one at a \
                     time; no temporal statistics, trends or playback.\nOff: the bands are a series (dates in \
                     order).\nSet from the bands' names (each named: a stack), or when the bands have very different \
                     scales; opens the file again.",
                )
                .changed()
            {
                let sel = janus_cube::BandSelection { stack: Some(stack), ..info.sel };
                self.reopen_layer(self.active, sel, &ctx);
            }
        }
        self.bands_ui(ui, &info);
        self.composite_ui(ui);

        section(ui, "Display");
        let Some(s) = &self.session else { return };
        let available: Vec<bool> = MODE_ORDER.iter().map(|&m| self.mode_available(m)).collect();
        let sim_pins: Vec<u32> = self.series.pins.iter().map(|p| p.id).collect();
        let sim_roi = self.series.roi_rect.is_some();
        // the cursor's peak, marked on the months' wheel
        let phase_mark = (self.display.mode == Mode::Phase)
            .then_some(self.series.hover.as_ref())
            .flatten()
            .zip(self.session.as_ref())
            .and_then(|(h, s)| {
                let (times, offset) = self.display.gpu_times(s);
                (h.values.len() == times.len()).then(|| janus_gpu::phase::harmonic(&times, offset, |t| h.values[t]))?
            })
            .map(|h| h[0]);
        let d = &mut self.display;
        let mut dirty = false;
        let mut stretch_visible = false;
        let db_note = info.power_db();
        let mode_combo = ComboBox::from_id_salt("mode")
            .width(ui.available_width())
            .height(400.0)
            .selected_text(mode_name_of(d.mode, &info))
            .show_ui(ui, |ui| {
                for (k, m) in MODE_ORDER.into_iter().enumerate() {
                    let item = ui
                        .add_enabled_ui(available[k], |ui| ui.selectable_value(&mut d.mode, m, mode_name_of(m, &info)))
                        .inner;
                    dirty |= item.changed();
                    if db_note && m == Mode::Mean {
                        item.on_hover_text(POWER_DB_NOTE);
                    }
                }
            });
        if db_note && d.mode == Mode::Mean {
            mode_combo.response.on_hover_text(POWER_DB_NOTE);
        }
        if d.mode == Mode::Similarity {
            dirty |= crate::similarity::options_ui(ui, &mut d.sim, &sim_pins, sim_roi);
        }
        if d.mode == Mode::Phase {
            dirty |= crate::phase::options_ui(ui, &mut d.phase, phase_mark);
        }
        let (changed, turned_on) = self.classes.ui(ui, s, d.t);
        if changed {
            self.map.dirty = true;
        }
        if turned_on {
            d.mode = Mode::Value;
        }
        if self.classes.on()
            && ui
                .add_sized([ui.available_width(), 0.0], egui::Button::new("Classes over time..."))
                .on_hover_text(
                    "Analysis > Classes: the share of each class at every date, what became what between dates (a \
                     Sankey diagram) and the transitions' table",
                )
                .clicked()
        {
            // as State::open_class_timeline (the display is borrowed)
            (self.analysis.show, self.analysis.tab, self.analysis.focus) = (true, 1, true);
        }
        if d.mode == Mode::Composite && crate::season::temporal_options_ui(ui, d, &info) {
            dirty = true;
        }
        if crate::season::season_ui(ui, d, &info) {
            dirty = true;
        }
        if !self.classes.on() {
            // colormap, range and histogram: continuous data only
            if d.mode.needs_stats() {
                ui.weak(if s.stats.is_some() {
                    "Computed on the GPU for every pixel (overview)."
                } else {
                    "Waiting for the complete overview..."
                });
                if d.mode == Mode::Slope {
                    ui.weak(format!("Unit: value{}", if info.time_is_date { "/yr" } else { "/step" }));
                }
                if matches!(d.mode, Mode::DropDate | Mode::DropMag) {
                    ui.weak("Largest decrease between consecutive valid\nobservations; dated at the lower one.");
                }
            }
            if d.mode == Mode::Diff {
                let label = |r: i32| {
                    if r < 0 {
                        "Previous date (t-1)".to_string()
                    } else {
                        info.layers[(r as usize).min(n - 1)].label.clone()
                    }
                };
                ui.horizontal(|ui| {
                    ComboBox::from_id_salt("reference")
                        .width(ui.available_width() - 70.0)
                        .height(300.0)
                        .selected_text(label(d.diff_ref))
                        .show_ui(ui, |ui| {
                            for r in -1..n as i32 {
                                if ui.selectable_value(&mut d.diff_ref, r, label(r)).changed() {
                                    d.ranges[Mode::Diff as usize].invalidate();
                                    dirty = true;
                                }
                            }
                        })
                        .response
                        .on_hover_text("The map shows value(date) - value(reference): a fixed date,\nor the previous date of the series");
                    ui.label("Reference");
                });
            }
            if d.mode == Mode::Phase {
                // no colormap: the months' wheel above
            } else if d.mode == Mode::Rgb {
                if info.spectral {
                    // composites by wavelength; the sliders below fine-tune them
                    let current = COMPOSITES
                        .iter()
                        .find(|c| composite_layers(&info, c) == Some(d.rgb))
                        .map_or("Composite...", |c| c.name);
                    ComboBox::from_id_salt("spectral composite")
                        .width(ui.available_width())
                        .selected_text(current)
                        .show_ui(ui, |ui| {
                            for c in &COMPOSITES {
                                let covered = composite_layers(&info, c);
                                let r = ui
                                    .add_enabled(covered.is_some(), egui::Button::selectable(current == c.name, c.name))
                                    .on_disabled_hover_text("Outside this spectrum (no band within 40 nm)");
                                if r.clicked()
                                    && let Some(rgb) = covered
                                {
                                    d.rgb = rgb;
                                    dirty = true;
                                }
                            }
                        })
                        .response
                        .on_hover_text("Bands nearest to each wavelength as red, green and blue");
                }
                for (c, name) in ["R", "G", "B"].iter().enumerate() {
                    ui.horizontal(|ui| {
                        let label = info.layers[d.rgb[c]].label.clone();
                        dirty |= ui
                            .add(
                                Slider::new(&mut d.rgb[c], 0..=n - 1)
                                    .custom_formatter(move |_, _| label.clone())
                                    .show_value(true),
                            )
                            .changed();
                        ui.label(*name);
                    });
                }
            } else {
                // the colormap: its gradient, the others in a popup (the qualitative ones left out)
                let cmap = &mut d.cmap[d.mode as usize];
                let width = ui.available_width();
                if let Some(k) = colormap_picker::button(ui, "colormaps", *cmap, Offer::Continuous, width) {
                    *cmap = k;
                    dirty = true;
                }
            }
            let r = &mut d.ranges[d.mode as usize];
            ui.horizontal(|ui| {
                if crate::histogram::range_fields(ui, &mut r.lo, &mut r.hi) {
                    r.manual = true;
                    dirty = true;
                }
                if ui
                    .add_sized([ui.available_width(), crate::fit::button_height(ui)], egui::Button::new("Auto"))
                    .on_hover_text(format!(
                        "Automatic range: {} (symmetric for anomaly, difference and trend)",
                        d.stretch.describe()
                    ))
                    .clicked()
                {
                    r.manual = false;
                    r.invalidate();
                }
            });
            // how the automatic range is taken, and the stretch of the pixels in view kept as a fixed range
            let mut visible = false;
            ui.horizontal_wrapped(|ui| {
                let was = d.stretch;
                let name = match d.stretch {
                    Stretch::Percent { .. } => "Percentiles",
                    Stretch::MinMax => "Min-max",
                    Stretch::Sigma(_) => "Mean ± kσ",
                };
                let combo_w = crate::fit::combo_width(ui, ["Percentiles", "Min-max", "Mean ± kσ"]);
                let field_w = crate::fit::button_width(ui, "100.0%").max(ui.spacing().interact_size.x);
                egui::ComboBox::from_id_salt("stretch_kind")
                    .selected_text(name)
                    .width(combo_w)
                    .show_ui(ui, |ui| {
                        let is_p = matches!(d.stretch, Stretch::Percent { .. });
                        let is_s = matches!(d.stretch, Stretch::Sigma(_));
                        if ui.selectable_label(is_p, "Percentiles").clicked() && !is_p {
                            d.stretch = Stretch::default();
                        }
                        if ui.selectable_label(d.stretch == Stretch::MinMax, "Min-max").clicked() {
                            d.stretch = Stretch::MinMax;
                        }
                        if ui.selectable_label(is_s, "Mean ± kσ").clicked() && !is_s {
                            d.stretch = Stretch::Sigma(2.0);
                        }
                    })
                    .response
                    .on_hover_text("How the automatic range is taken from the values");
                let h = crate::fit::button_height(ui);
                match &mut d.stretch {
                    Stretch::Percent { lo, hi } => {
                        // the two ends on one row
                        crate::fit::wrap_before(ui, 2.0 * field_w + ui.spacing().item_spacing.x);
                        ui.add_sized([field_w, h], egui::DragValue::new(lo).range(0.0..=50.0).speed(0.1).suffix("%"))
                            .on_hover_text("Low percentile");
                        crate::fit::wrap_before(ui, field_w);
                        ui.add_sized([field_w, h], egui::DragValue::new(hi).range(50.0..=100.0).speed(0.1).suffix("%"))
                            .on_hover_text("High percentile");
                    }
                    Stretch::Sigma(k) => {
                        crate::fit::wrap_before(ui, field_w);
                        ui.add_sized([field_w, h], egui::DragValue::new(k).range(0.5..=5.0).speed(0.05).prefix("k "))
                            .on_hover_text("Standard deviations around the mean");
                    }
                    Stretch::MinMax => {}
                }
                if d.stretch != was {
                    // the range follows the new stretch
                    d.ranges[d.mode as usize].manual = false;
                    d.ranges[d.mode as usize].invalidate();
                    dirty = true;
                }
                // the rest of the row, or a row of its own when the rest is too narrow for it
                let button_w = crate::fit::button_width(ui, "Visible area");
                crate::fit::wrap_before(ui, button_w);
                let w = ui.available_size_before_wrap().x.max(button_w);
                visible = ui
                    .add_sized([w, h], egui::Button::new("Visible area"))
                    .on_hover_text("The stretch of the pixels in view, kept as a fixed range (Auto goes back)")
                    .clicked();
            });
            stretch_visible = visible;
            // a stack: each band has its own range
            if crate::display::time_dependent(d.mode)
                && !info.stack
                && ui
                    .checkbox(&mut d.per_date_range, "Per-date range")
                    .on_hover_text("Off: same range for every date (colors comparable through time)")
                    .changed()
            {
                d.ranges[d.mode as usize].invalidate();
            }
            // the histogram of the values shown, in the colormap, with the stretch's ends to drag
            if !d.hist.xs.is_empty() {
                ui.add_space(4.0);
                let cmap = (!matches!(d.mode, Mode::Rgb | Mode::Phase)).then(|| d.cmap[d.mode as usize]);
                let discrete = d.mode == Mode::DropDate && d.hist.xs.len() == info.t();
                let mode = d.mode;
                let label = |v: f32| range_label(mode, v, &info);
                let r = &mut d.ranges[d.mode as usize];
                let mut hl = d.highlight.filter(|h| h.0 == mode).map(|h| (h.1, h.2));
                let was = hl;
                dirty |= crate::histogram::histogram_ui(ui, &d.hist, r, cmap, discrete, &label, &mut hl);
                // (left alone otherwise: the values' highlight is also the 3D cube's filter, set in another mode)
                if hl != was {
                    d.highlight = hl.map(|(a, b)| (mode, a, b));
                }
                if let Some((a, b)) = hl {
                    // its share of the pixels, from the histogram's bars inside it
                    let share: f64 = d
                        .hist
                        .xs
                        .iter()
                        .zip(&d.hist.ys)
                        .filter(|(x, _)| **x >= f64::from(a) && **x <= f64::from(b))
                        .map(|(_, y)| y)
                        .sum::<f64>()
                        // (no bar inside it: the empty sum is -0.0)
                        + 0.0;
                    let what = if discrete {
                        let (t0, t1) = ((a + 0.5).round(), (b - 0.5).round());
                        if t0 >= t1 { label(t0) } else { format!("{} .. {}", label(t0), label(t1)) }
                    } else {
                        format!("{} .. {}", label(a), label(b))
                    };
                    ui.horizontal(|ui| {
                        ui.colored_label(theme::accent(), format!("Highlighted: {what} ({share:.1} % of the pixels)"));
                        if ui.small_button("Clear").on_hover_text("Every pixel in its colours again").clicked() {
                            d.highlight = None;
                            dirty = true;
                        }
                    });
                }
            }
        }
        section(ui, "Detail");
        dirty |= ui
            .checkbox(&mut d.detail, "Full resolution when zoomed in")
            .on_hover_text(
                "Past the overview resolution, reads tiles of the visible area\nin the background ('Value at date' \
                 and 'Difference' modes;\nthe difference reads the tiles of both dates).",
            )
            .changed();
        if dirty {
            self.map.dirty = true;
        }
        if stretch_visible {
            self.stretch_to_visible();
        }
    }

    /// A spectrum: an index of its bands as a map of its own, added as a layer above it (app.cpp, uiSpectralIndex).
    fn spectral_index_ui(&mut self, ui: &mut Ui, info: &janus_cube::CubeInfo) {
        section(ui, "Index map");
        let covered: Vec<&janus_cube::spectral::SpectralIndex> =
            INDICES.iter().filter(|s| index_bands(&info.band_nm, s).is_some()).collect();
        if covered.is_empty() {
            ui.weak("No index fits these wavelengths.");
            return;
        }
        self.spectral_index = self.spectral_index.min(covered.len() - 1);
        let label = |s: &janus_cube::spectral::SpectralIndex| format!("{}  {}", s.name, s.what);
        ComboBox::from_id_salt("spectral index")
            .width(ui.available_width())
            .selected_text(label(covered[self.spectral_index]))
            .show_ui(ui, |ui| {
                for (i, s) in covered.iter().enumerate() {
                    ui.selectable_value(&mut self.spectral_index, i, label(s));
                }
            });
        let s = covered[self.spectral_index];
        let Some((a, b)) = index_bands(&info.band_nm, s) else { return };
        let busy = self.opening.is_some();
        let r = ui
            .add_enabled(!busy, egui::Button::new("Add as a layer").min_size(vec2(ui.available_width(), 0.0)))
            .on_hover_text(format!(
                "(A - B) / (A + B) with A = {:.1} nm and B = {:.1} nm (the nearest bands),\n\
                 as a map of its own on top of the spectrum",
                info.band_nm[a as usize - 1],
                info.band_nm[b as usize - 1]
            ));
        if r.clicked() {
            self.add_spectral_index_layer(s, ui.ctx());
        }
    }

    /// An index of the spectrum's bands opened as a layer above it (a map of its own); false if the spectrum does
    /// not cover its bands.
    pub(crate) fn add_spectral_index_layer(
        &mut self,
        s: &janus_cube::spectral::SpectralIndex,
        ctx: &egui::Context,
    ) -> bool {
        let Some(info) = self.session.as_ref().map(|s| s.info.clone()) else { return false };
        let Some((a, b)) = index_bands(&info.band_nm, s) else { return false };
        let sel = BandSelection { band: a, nd_band: b, chosen: true, ..Default::default() };
        let mut o = crate::session::Opening::start_with(vec![info.first_path.clone()], true, sel, ctx);
        o.name = Some(format!("{} - {}", s.name, self.layers.get(self.active).map_or("", |l| l.name.as_str())));
        self.opening = Some(o);
        true
    }

    /// The Display panel's band selection of a series with several bands per date (app.cpp, uiBands): the band
    /// shown, a normalized difference, a quality band; applied by reopening the layer.
    fn bands_ui(&mut self, ui: &mut Ui, info: &janus_cube::CubeInfo) {
        if info.spectral {
            if self.lists_variables(info) {
                self.multidim_ui(ui, info);
            }
            self.spectral_index_ui(ui, info);
            section(ui, "Analysis");
            if ui
                .add(egui::Button::new("Principal components, similarity").min_size(vec2(ui.available_width(), 0.0)))
                .on_hover_text(
                    "Each pixel's spectrum as one vector (Embeddings panel): its principal\n\
                     components as RGB, of the scene or of an ROI, or its similarity to the\n\
                     spectrum of the cursor, a pin or the ROI",
                )
                .clicked()
            {
                self.show_spectral_analysis();
            }
            return;
        }
        if self.lists_variables(info) {
            self.multidim_ui(ui, info);
            return;
        }
        if info.bands_per_date <= 1 {
            return;
        }
        if self.band_sel.as_ref().is_none_or(|(id, _)| *id != info.id) {
            self.band_sel = Some((info.id, info.sel));
        }
        let Some((_, mut sel_now)) = self.band_sel else { return };
        let sel = &mut sel_now;
        let expr_on = sel.expr.is_some();
        section(ui, "Bands");
        if expr_on {
            ui.weak("Shown: the expression below (bands A and B are not used)");
        }
        ui.add_enabled_ui(!expr_on, |ui| self.bands_ab_ui(ui, info, sel));
        section(ui, "Index or expression");
        self.expression_ui(ui, info, sel);
        self.band_sel = Some((info.id, *sel));
        let name = |b: i32| {
            format!("{b}: {}", info.band_names.get((b - 1).max(0) as usize).filter(|_| b >= 1).map_or("?", |s| s))
        };
        let band_combo = |ui: &mut Ui, id: &str, b: &mut i32, none: Option<&str>| {
            let text = if *b > 0 { name(*b) } else { none.unwrap_or("?").to_string() };
            ComboBox::from_id_salt(id).width(ui.available_width()).selected_text(text).show_ui(ui, |ui| {
                if let Some(none) = none {
                    ui.selectable_value(b, 0, none);
                }
                for k in 1..=info.bands_per_date as i32 {
                    ui.selectable_value(b, k, name(k));
                }
            });
        };
        section(ui, "Quality");
        ui.weak("Quality band");
        band_combo(ui, "qa band", &mut sel.qa_band, Some("None"));
        if sel.qa_band > 0 {
            if sel.qa_rule == QaRule::None {
                sel.qa_rule = QaRule::Fmask;
            }
            ComboBox::from_id_salt("qa rule")
                .width(ui.available_width())
                .selected_text(sel.qa_rule.label())
                .show_ui(ui, |ui| {
                    for r in [QaRule::Fmask, QaRule::LandsatC2, QaRule::Scl, QaRule::HlsFmask, QaRule::NonZero] {
                        ui.selectable_value(&mut sel.qa_rule, r, r.label());
                    }
                })
                .response
                .on_hover_text(
                    "Observations the quality code marks as cloud, shadow, cirrus or snow (and fill or no data)\n\
                     become no-data in the map, the charts and the tools. Water is kept unless ticked.",
                );
            if sel.qa_rule.has_classes() {
                ui.weak("Mask these classes");
                qa_mask_checkboxes(ui, &mut sel.qa_mask);
            }
        } else {
            sel.qa_rule = QaRule::None;
        }
        self.band_sel = Some((info.id, *sel));
        let same = sel.band == info.sel.band
            && sel.nd_band == info.sel.nd_band
            && sel.qa_band == info.sel.qa_band
            && sel.qa_rule == info.sel.qa_rule
            && (sel.qa_mask == info.sel.qa_mask || !sel.qa_rule.has_classes())
            && sel.expr == info.sel.expr;
        if !same {
            let sel = *sel;
            let busy = self.opening.is_some();
            if ui
                .add_enabled(
                    !busy,
                    crate::theme::primary_button("Apply (reopens the layer)")
                        .min_size(egui::vec2(ui.available_width(), 0.0)),
                )
                .clicked()
            {
                let ctx = ui.ctx().clone();
                self.reopen_layer(self.active, BandSelection { chosen: true, ..sel }, &ctx);
            }
            if ui.small_button("Revert").clicked() {
                self.band_sel = Some((info.id, info.sel));
                self.calc.draft = None;
            }
        }
    }

    /// Band A shown, or the normalized difference of A and B (an index of two bands by wavelength).
    fn bands_ab_ui(&mut self, ui: &mut Ui, info: &janus_cube::CubeInfo, sel: &mut BandSelection) {
        if !info.band_nm.is_empty() {
            // bands with wavelengths: indices by name
            let current = INDICES
                .iter()
                .find(|s| index_bands(&info.band_nm, s) == Some((sel.band, sel.nd_band)))
                .map_or("Index by wavelength...", |s| s.name);
            ComboBox::from_id_salt("index")
                .width(ui.available_width())
                .selected_text(current)
                .show_ui(ui, |ui| {
                    for s in &INDICES {
                        let covered = index_bands(&info.band_nm, s);
                        let label = format!("{}  {}", s.name, s.what);
                        if ui
                            .add_enabled(covered.is_some(), egui::Button::selectable(current == s.name, label))
                            .clicked()
                            && let Some((a, b)) = covered
                        {
                            sel.band = a;
                            sel.nd_band = b;
                        }
                    }
                })
                .response
                .on_hover_text("Picks A and B below: the bands nearest to the index's wavelengths");
        }
        let name = |b: i32| {
            format!("{b}: {}", info.band_names.get((b - 1).max(0) as usize).filter(|_| b >= 1).map_or("?", |s| s))
        };
        let band_combo = |ui: &mut Ui, id: &str, b: &mut i32, none: Option<&str>| {
            let text = if *b > 0 { name(*b) } else { none.unwrap_or("?").to_string() };
            ComboBox::from_id_salt(id).width(ui.available_width()).selected_text(text).show_ui(ui, |ui| {
                if let Some(none) = none {
                    ui.selectable_value(b, 0, none);
                }
                for k in 1..=info.bands_per_date as i32 {
                    ui.selectable_value(b, k, name(k));
                }
            });
        };
        ui.weak("Shown band (A)");
        band_combo(ui, "band", &mut sel.band, None);
        let mut nd = sel.nd_band > 0;
        if ui
            .checkbox(&mut nd, "Normalized difference with B")
            .on_hover_text(
                "Shows (A - B) / (A + B): A = NIR and B = Red gives NDVI,\nA = NIR and B = SWIR1 gives NDMI.",
            )
            .changed()
        {
            sel.nd_band = if nd { if sel.band == 1 { 2 } else { 1 } } else { 0 };
        }
        if nd {
            band_combo(ui, "nd band", &mut sel.nd_band, None);
        }
    }

    /// The Statistics panel (app.cpp, uiStats): a column per series on the chart (the cursor, the pins, the ROI's
    /// mean, and the other layers' with "All visible layers"), a row per statistic; a categorical series' classes.
    pub fn statistics_ui(&mut self, ui: &mut Ui) {
        let Some(s) = &self.session else { return };
        // no series shown: the statistics of the map described in Pixel values (a stack shown keeps its bands')
        let stack_shown =
            s.info.stack && self.layers.get(self.active).is_some_and(|l| l.visible && !self.result_over(l.z));
        if !self.chart_shown() && !stack_shown {
            self.values_statistics_ui(ui);
            return;
        }
        let Some(s) = &self.session else { return };
        let info = s.info.clone();
        struct Col<'a> {
            name: String,
            st: &'a janus_cube::stats::SeriesStats,
            color: Color32,
            /// a pin's id, to remove it
            pin: Option<u32>,
            roi: bool,
            /// whose dates arg_min / arg_max refer to (None: the active layer)
            cube: Option<&'a janus_cube::CubeInfo>,
            values: Option<&'a [f32]>,
            classes: Option<&'a crate::classes::LayerClasses>,
            t: usize,
            /// the Zeit tools fitted on it (the chart's tools, in order)
            fits: Vec<crate::zeit::ToolFit<'a>>,
        }
        let sr = &self.series;
        let active_classes = self.classes.on().then_some(&self.classes);
        let mut cols: Vec<Col> = Vec::new();
        let t = self.display.t;
        if let Some(h) = &sr.hover {
            let name = format!("Cursor{}{}", h.suffix(), if h.exact { "" } else { "*" });
            cols.push(Col {
                name,
                st: &h.stats,
                color: h.color,
                pin: None,
                roi: false,
                cube: None,
                values: Some(&h.values),
                classes: active_classes,
                t,
                fits: self.zeit.fits_of(info.id, crate::zeit::Which::Hover, h.x, h.y),
            });
        }
        for p in &sr.pins {
            let name = format!("Pin {}{}{}", p.id, p.suffix(), if p.exact { "" } else { "*" });
            cols.push(Col {
                name,
                st: &p.stats,
                color: p.color,
                pin: Some(p.id),
                roi: false,
                cube: None,
                values: Some(&p.values),
                classes: active_classes,
                t,
                fits: self.zeit.fits_of(info.id, crate::zeit::Which::Pin(p.id), p.x, p.y),
            });
        }
        if !sr.roi.mean.is_empty() {
            let color = crate::series::ROI_COLOR;
            cols.push(Col {
                name: "ROI mean".into(),
                st: &sr.roi.stats,
                color,
                pin: None,
                roi: true,
                cube: None,
                values: None,
                classes: None,
                t,
                fits: self.roi_fits(),
            });
        }
        if sr.chart_layers == 1 {
            for (i, l) in self.layers.iter().enumerate() {
                let Some(ls) = l.session.as_ref().filter(|_| i != self.active && l.visible) else { continue };
                let lc = l.classes.on().then_some(&l.classes);
                if let Some(h) = &l.series.hover {
                    let name = format!("Cursor [{}]{}{}", l.name, h.suffix(), if h.exact { "" } else { "*" });
                    cols.push(Col {
                        name,
                        st: &h.stats,
                        color: h.color,
                        pin: None,
                        roi: false,
                        cube: Some(&ls.info),
                        values: Some(&h.values),
                        classes: lc,
                        t: l.disp.t,
                        fits: self.zeit.fits_of(ls.info.id, crate::zeit::Which::Hover, h.x, h.y),
                    });
                }
                for p in &l.series.pins {
                    let name = format!("Pin {} [{}]{}{}", p.id, l.name, p.suffix(), if p.exact { "" } else { "*" });
                    cols.push(Col {
                        name,
                        st: &p.stats,
                        color: p.color,
                        pin: None,
                        roi: false,
                        cube: Some(&ls.info),
                        values: Some(&p.values),
                        classes: lc,
                        t: l.disp.t,
                        fits: self.zeit.fits_of(ls.info.id, crate::zeit::Which::Pin(p.id), p.x, p.y),
                    });
                }
                if !l.series.roi.mean.is_empty() && lc.is_none() {
                    let name = format!("ROI mean [{}]{}", l.name, if l.series.roi.complete() { "" } else { "*" });
                    let color = crate::series::ROI_COLOR;
                    cols.push(Col {
                        name,
                        st: &l.series.roi.stats,
                        color,
                        pin: None,
                        roi: false,
                        cube: Some(&ls.info),
                        values: Some(&l.series.roi.mean),
                        classes: None,
                        t: l.disp.t,
                        fits: vec![],
                    });
                }
            }
        }
        if cols.is_empty() {
            ui.weak("Hover over the map, click to drop pins\nor Shift+drag for an ROI.");
            return;
        }
        let unit = if info.time_is_date { "/yr" } else { "/step" };
        let num = |v: f64| janus_cube::multidim::format_g(v, 5);
        let date = |cube: &janus_cube::CubeInfo, i: Option<usize>| {
            i.and_then(|i| cube.layers.get(i)).map_or("-".to_string(), |l| l.label.clone())
        };
        type Row = (
            &'static str,
            fn(
                &janus_cube::stats::SeriesStats,
                &dyn Fn(Option<usize>) -> String,
                &dyn Fn(f64) -> String,
                &str,
            ) -> String,
        );
        let rows: [Row; 12] = [
            ("Valid n", |s, _, _, _| s.n.to_string()),
            ("Mean", |s, _, num, _| num(s.level)),
            ("Median", |s, _, num, _| num(s.median)),
            ("Std. deviation", |s, _, num, _| num(s.std)),
            ("CV", |s, _, num, _| num(s.cv)),
            ("Minimum", |s, date, num, _| format!("{} ({})", num(s.min), date(s.arg_min))),
            ("Maximum", |s, date, num, _| format!("{} ({})", num(s.max), date(s.arg_max))),
            ("Amplitude", |s, _, num, _| num(s.max - s.min)),
            ("OLS trend", |s, _, num, unit| format!("{}{unit}", num(s.ols_slope))),
            ("R\u{b2} (OLS)", |s, _, num, _| num(s.r2)),
            ("Sen's slope", |s, _, num, unit| format!("{}{unit}", num(s.sen_slope))),
            ("Largest drop", |s, date, num, _| match s.arg_drop {
                Some(_) => format!("{} ({})", num(s.drop_mag), date(s.arg_drop)),
                None if s.n >= 2 => "none".into(),
                None => "-".into(),
            }),
        ];
        let (mut remove_pin, mut remove_roi) = (None, false);
        egui::ScrollArea::horizontal().show(ui, |ui| {
            // rows of a line of text, as ImGui's table (egui's grid makes each as tall as a button)
            let row = ui.text_style_height(&egui::TextStyle::Body);
            let gap = egui::vec2(ui.spacing().item_spacing.x, 3.0);
            Grid::new("stats").striped(true).num_columns(1 + cols.len()).min_row_height(row).spacing(gap).show(
                ui,
                |ui| {
                    ui.strong("Metric");
                    for c in &cols {
                        ui.horizontal(|ui| {
                            if (c.pin.is_some() || c.roi)
                                && ui
                                    .small_button("x")
                                    .on_hover_text(if c.roi { "Remove the ROI" } else { "Remove this pin" })
                                    .clicked()
                            {
                                if c.roi {
                                    remove_roi = true;
                                } else {
                                    remove_pin = c.pin;
                                }
                            }
                            let name =
                                ui.colored_label(theme::on_window(c.color), egui::RichText::new(&c.name).strong());
                            if c.roi && info.power_db() {
                                name.on_hover_text(POWER_DB_NOTE);
                            }
                        });
                    }
                    ui.end_row();
                    if info.stack {
                        // a stack of variables: each band's value (a mean or a trend over different variables
                        // means nothing), the band shown in bold and by its class when it has classes
                        for (k, l) in info.layers.iter().enumerate() {
                            let label = egui::RichText::new(&l.label);
                            if k == t {
                                ui.label(label.strong());
                            } else {
                                ui.weak(label);
                            }
                            for c in &cols {
                                let values = if c.roi { Some(&sr.roi.mean[..]) } else { c.values };
                                let v = values.filter(|_| c.cube.is_none()).and_then(|v| v.get(k)).copied();
                                ui.label(match (v, active_classes) {
                                    (Some(x), Some(ac)) if x.is_finite() && k == t => ac.name_of(x),
                                    (Some(x), _) if x.is_finite() => num(f64::from(x)),
                                    _ => "-".to_string(),
                                });
                            }
                            ui.end_row();
                        }
                    } else if let Some(ac) = active_classes {
                        // categorical: class summaries (majority, changes...) instead of means and trends
                        let summaries: Vec<Vec<(String, String)>> = cols
                            .iter()
                            .map(|c| match (c.classes, c.values) {
                                (Some(cl), Some(v)) => cl.summary(c.cube.unwrap_or(&info), v, c.t),
                                _ => Vec::new(),
                            })
                            .collect();
                        let labels = ac.summary(&info, &[], 0);
                        for (r, (label, _)) in labels.iter().enumerate() {
                            ui.weak(label);
                            for sm in &summaries {
                                ui.label(sm.get(r).map_or("-", |x| x.1.as_str()));
                            }
                            ui.end_row();
                        }
                    } else {
                        let db = cols.iter().any(|c| c.cube.unwrap_or(&info).power_db());
                        for (label, f) in rows {
                            let name = ui.weak(label);
                            if db && label == "Mean" {
                                name.on_hover_text(POWER_DB_NOTE);
                            }
                            for c in &cols {
                                let cube = c.cube.unwrap_or(&info);
                                ui.label(f(c.st, &|i| date(cube, i), &num, unit));
                            }
                            ui.end_row();
                        }
                        // the rows of each Zeit tool fitted on the chart, in the order they first appear
                        for (k, (tool, style)) in self.zeit.chart_tools().into_iter().enumerate() {
                            let fits: Vec<_> = cols.iter().map(|c| c.fits.get(k).and_then(|f| f.result)).collect();
                            let rows: Vec<Vec<(String, String)>> =
                                fits.iter().map(|f| crate::zeit::fit_rows(*f)).collect();
                            let mut names: Vec<&String> = vec![];
                            for r in &rows {
                                for (n, _) in r {
                                    if !names.contains(&n) {
                                        names.push(n);
                                    }
                                }
                            }
                            ui.horizontal(|ui| {
                                crate::zeit::fit_swatch(ui, style);
                                ui.colored_label(
                                    theme::on_window(style.color),
                                    egui::RichText::new(&tool.name).strong(),
                                );
                            });
                            for (f, c) in fits.iter().zip(&cols) {
                                match f {
                                    Some(Err(e)) => ui.weak("error").on_hover_text(e),
                                    None => ui.weak("..."),
                                    Some(Ok(_)) if c.fits.get(k).is_some_and(|f| f.alone) => {
                                        ui.weak("the pixel alone").on_hover_text(crate::zeit::ALONE_NOTE)
                                    }
                                    Some(Ok(_)) => ui.label(""),
                                };
                            }
                            ui.end_row();
                            for n in names {
                                ui.weak(n);
                                for r in &rows {
                                    // a long one (a message: "add at least one class pattern...") wrapped, not
                                    // widening its column past the panel
                                    let v = r.iter().find(|(k, _)| k == n).map_or("", |(_, v)| v.as_str());
                                    crate::fit::cell(ui, v, 16.0 * crate::fit::em(ui));
                                }
                                ui.end_row();
                            }
                        }
                        if self.display.mode == janus_gpu::Mode::Diff {
                            // what the map shows, from each series (active layer)
                            let r = self.display.diff_ref_date(t, info.t());
                            ui.weak(format!("Difference vs {}", r.map_or("-", |r| info.layers[r].label.as_str())));
                            for c in &cols {
                                let v = c.values.or(c.roi.then_some(sr.roi.mean.as_slice()));
                                let d = v
                                    .filter(|_| c.cube.is_none())
                                    .and_then(|v| Some(v.get(t)? - v.get(r?)?))
                                    .filter(|d| !d.is_nan());
                                ui.label(d.map_or("-".to_string(), |d| num(f64::from(d))));
                            }
                            ui.end_row();
                        }
                    }
                },
            );
        });
        if let Some(id) = remove_pin {
            self.remove_pin(id);
        }
        if remove_roi {
            self.clear_roi();
        }
    }

    /// The Performance panel (app.cpp, uiPerf): the frame, the startup, the active layer's disk, threads, overview
    /// and on-demand reads (the full-resolution and disk caches and the basemap follow).
    pub fn performance_ui(&mut self, ui: &mut Ui) {
        let f = &self.perf;
        if let Some((p50, p95, max)) = f.summary() {
            ui.label(format!("Frame: {p50:.2} ms of CPU (p95 {p95:.2}, max {max:.2})")).on_hover_text(
                "The interface's CPU time per frame, the last few hundred frames. The app only\n\
                 redraws when something changes (mouse, keyboard, new data); idle, the CPU sleeps.",
            );
        }
        let st = &self.startup;
        let gpu = self.render_state.adapter.get_info();
        ui.label(format!(
            "Startup: window {:.0} ms, first frame {}",
            st.window_ms,
            st.first_frame_ms.map_or("-".into(), |v| format!("{v:.0} ms"))
        ))
        .on_hover_text(format!(
            "Since process start: GDAL {:.0} ms ({}), window + wgpu {:.0} ms, first frame {};\n\
             the map's shaders {} (in the background). GPU: {} ({:?})",
            st.gdal_ms,
            janus_cube::gdal_version(),
            st.window_ms,
            st.first_frame_ms.map_or("-".into(), |v| format!("{v:.0} ms")),
            st.gpu_ms.map_or("-".into(), |v| format!("{v:.0} ms")),
            gpu.name,
            gpu.backend
        ));
        if let Some(s) = &self.session {
            let mb = 1024.0 * 1024.0;
            let disk = if s.info.remote {
                "remote (HTTP range requests)"
            } else if s.s.rotational {
                "spinning HDD"
            } else {
                "SSD / network"
            };
            ui.label(format!("Disk: {disk}"));
            ui.label(format!(
                "Threads: {} background readers + {} interactive",
                s.s.bg().threads(),
                s.s.fg().threads()
            ));
            ui.label(format!("Open (metadata): {:.0} ms", s.open_ms));
            section(ui, "Overview (GPU)");
            let ov = &s.s.overview;
            let mean = if ov.averaged() { ", mean" } else { "" };
            ui.label(format!("{} x {} x {} dates (1:{:.1}{mean})", ov.w, ov.h, ov.t, ov.factor));
            let bytes = s.cube.as_ref().map_or(0, |c| c.bytes());
            ui.label(format!("Memory: {:.0} MB (cube + statistics)", bytes as f64 / mb));
            let secs = ov.build_seconds().unwrap_or(0.0);
            if !ov.complete() {
                ui.label(format!("Loading {}/{}...", ov.layers_done(), ov.t));
            } else if ov.from_cache() {
                ui.label(format!("Read from cache in {secs:.2} s"));
            } else if ov.cached_layers() > 0 {
                ui.label(format!("Built in {secs:.2} s ({} dates resumed from cache)", ov.cached_layers()));
            } else if !ov.cache_error().is_empty() {
                ui.colored_label(
                    theme::warning(),
                    format!("Built in {secs:.2} s, not saved to cache: {}", ov.cache_error()),
                );
            } else {
                ui.label(format!("Built in {secs:.2} s (saved to cache)"));
            }
            if s.s.defer_random_reads() {
                ui.weak("Pins, ROI and detail wait for the build (HDD)");
            }
            if ov.failed() > 0 {
                ui.colored_label(theme::error(), format!("{} dates failed", ov.failed()));
            }
            if let Some(stats) = &s.stats {
                ui.label(format!("Temporal statistics: {:.1} ms", stats.ms)).on_hover_text(format!(
                    "{:.1} ms on the GPU, {:.1} ms reading them back",
                    stats.gpu_ms,
                    stats.ms - stats.gpu_ms
                ));
            }
            section(ui, "On-demand reads");
            let t = &s.tiles;
            ui.label(format!(
                "Tiles: {} on GPU ({:.0} MB), {} reading",
                t.gpu_tiles(),
                t.gpu_bytes() as f64 / mb,
                t.inflight()
            ));
            ui.label(format!("Average tile: {:.1} ms", t.avg_load_ms()));
            let last = self.series.hover.as_ref().and_then(|h| s.exact(h.x, h.y, h.window)).map(|r| r.ms);
            ui.label(format!(
                "Exact series ({} dates): {}",
                s.info.t(),
                last.map_or("-".into(), |ms| format!("{ms:.1} ms"))
            ));
            if let Some(ms) = self.series.roi.data.as_ref().and_then(|d| d.ms()) {
                ui.label(format!("ROI: {ms:.0} ms"));
            }
            ui.label(format!("Queue: {} (background), {} (interactive)", s.s.bg().pending(), s.s.fg().pending()));
        }
    }

    /// The Performance panel's end: the processing threads, and the Settings.
    pub fn performance_end_ui(&mut self, ui: &mut Ui) {
        ui.separator();
        let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
        let n = self.processing_threads();
        ui.label(format!("Processing threads: {n} of {cores}"));
        if ui
            .add_sized([ui.available_width(), crate::fit::button_height(ui)], egui::Button::new("Settings..."))
            .on_hover_text("Processing threads, overview memory, full-resolution cache (Ctrl+,)")
            .clicked()
        {
            self.settings.show = true;
        }
    }
}

/// A progress bar with buttons after it on one row: the buttons laid from the row's right end (`buttons` adds them
/// right to left, the last one first), the bar taking exactly the room they leave. A row wider than its window
/// makes a window that fits its content grow, and the next frame's row with it: measured instead (the labels'
/// widths, the paddings), the row came out a fraction of a point too wide in the modern interface's font, and the
/// Tasks window grew frame after frame.
pub(crate) fn progress_row<R>(ui: &mut Ui, bar: egui::ProgressBar, buttons: impl FnOnce(&mut Ui) -> R) -> R {
    ui.horizontal(|ui| {
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let r = buttons(ui);
            ui.add(bar.desired_width(ui.available_width().max(0.0)));
            r
        })
        .inner
    })
    .inner
}

/// A long text without spaces (a path) on one line, cut with "..." to the room it has (its whole on hover):
/// it would not wrap, and would widen its window to its own length.
pub(crate) fn path_label(ui: &mut Ui, text: &str) -> egui::Response {
    // whole on hover, cut or not (egui's own tooltip of a cut label left out: it would show it twice)
    crate::layout_audit::cut_on_purpose(text);
    ui.add(egui::Label::new(egui::RichText::new(text).weak()).truncate().show_tooltip_when_elided(false))
        .on_hover_text(text)
}

/// Cloud, shadow, cirrus, snow and water: the classes of the quality band that mask (all unticked: only the fill).
pub(crate) fn qa_mask_checkboxes(ui: &mut egui::Ui, mask: &mut janus_cube::QaMask) {
    ui.horizontal_wrapped(|ui| {
        for (i, name) in ["Cloud", "Shadow", "Cirrus", "Snow", "Water"].iter().enumerate() {
            let bit = 1u8 << i;
            let mut on = mask.0 & bit != 0;
            if ui
                .checkbox(&mut on, *name)
                .on_hover_text("Untick every class to mask only the fill (no data) of the quality band.")
                .changed()
            {
                mask.0 = if on { mask.0 | bit } else { mask.0 & !bit };
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_window_that_grows_stays_on_the_screen() {
        let main = Rect::from_min_size(egui::pos2(-8.0, -8.0), vec2(2576.0, 1408.0));
        let at = Rect::from_min_size(egui::pos2(728.0, 470.0), vec2(480.0, 500.0));
        assert_eq!(raised(at, 600.0, main), None);
        assert_eq!(raised(at, 1100.0, main), Some(egui::pos2(728.0, 284.0)));
        assert_eq!(raised(at, 1390.0, main), Some(egui::pos2(728.0, 28.0)));
        // on another screen it is left where it is
        assert_eq!(raised(at.translate(vec2(4000.0, 0.0)), 1390.0, main), None);
    }

    /// A frame of a window `now` tall whose content and frame are `total` tall (cap 800, screen 1000).
    fn frame(st: &mut WindowState, now: f32, total: f32, shrinkable: bool) -> Fit {
        let r = height_range(total, 800.0, 1000.0, FITTED_FLOOR, shrinkable);
        st.follow(now, r, shrinkable)
    }

    fn asked(st: &WindowState) -> f32 {
        st.fit.unwrap().asked
    }

    #[test]
    fn heights_follow_the_content() {
        let r = |total, shrinkable| {
            let r = height_range(total, 800.0, 1000.0, 140.0, shrinkable);
            (r.lo, r.hi, r.target)
        };
        assert_eq!(r(300.0, false), (300.0, 300.0, 300.0));
        // never under the floor; past the cap, the user's to make taller up to the content and the screen
        assert_eq!(r(90.0, false), (140.0, 140.0, 140.0));
        assert_eq!(r(900.0, false), (800.0, 900.0, 800.0));
        assert_eq!(r(1500.0, false), (800.0, 1000.0, 800.0));
        // a list may be shorter
        assert_eq!(r(600.0, true), (140.0, 600.0, 600.0));
        assert_eq!(r(100.0, true), (140.0, 140.0, 140.0));
        // a cap past the screen is the screen
        let r = height_range(1500.0, 1200.0, 1000.0, 140.0, false);
        assert_eq!((r.lo, r.hi, r.target), (1000.0, 1000.0, 1000.0));
    }

    #[test]
    fn widths_have_limits() {
        assert_eq!(width_range(440.0, None, 0.0, 2000.0), (440.0, 660.0));
        assert_eq!(width_range(600.0, Some(900.0), 0.0, 2000.0), (600.0, 900.0));
        // the content asks for more: the maximum is never below it
        assert_eq!(width_range(440.0, None, 700.0, 2000.0), (700.0, 700.0));
        // nor past the screen
        assert_eq!(width_range(440.0, None, 3000.0, 1200.0), (1200.0, 1200.0));
    }

    #[test]
    fn a_wider_content_raises_the_width_once() {
        let mut w = Widen::default();
        assert_eq!(w.measure(440.0, 300.0, 1.5, 2000.0), None);
        assert_eq!(w.need, 0.0);
        assert_eq!(w.measure(440.0, 300.0, 60.0, 2000.0), None);
        assert_eq!(w.need, 500.0);
        // not there yet, then there and fitting
        assert_eq!(w.measure(440.0, 300.0, 60.0, 2000.0), None);
        assert_eq!(w.measure(500.0, 280.0, 0.0, 2000.0), None);
        assert_eq!((w.need, w.follows), (500.0, false));
        // the same width, another content: measured again
        assert_eq!(w.measure(500.0, 280.0, 0.0, 2000.0), None);
        assert_eq!(w.measure(500.0, 200.0, 0.0, 2000.0), None);
        assert_eq!(w.need, 0.0);
        // a content that follows the window's width: back, and no more
        let mut w = Widen::default();
        assert_eq!(w.measure(440.0, 300.0, 8.0, 2000.0), None);
        assert_eq!(w.measure(448.0, 300.0, 8.0, 2000.0), Some(440.0));
        assert_eq!((w.need, w.follows), (0.0, true));
        assert_eq!(w.measure(440.0, 300.0, 8.0, 2000.0), None);
        assert_eq!(w.need, 0.0);
    }

    #[test]
    fn a_fitted_window_follows_its_content() {
        let mut st = WindowState::default();
        assert_eq!(frame(&mut st, 520.0, 300.0, false), Fit::Ask);
        assert_eq!(frame(&mut st, 520.0, 300.0, false), Fit::Wait);
        assert_eq!(frame(&mut st, 300.0, 301.0, false), Fit::Keep);
        // more below (a search's answers), then less
        assert_eq!(frame(&mut st, 300.0, 480.0, false), Fit::Ask);
        assert_eq!(frame(&mut st, 480.0, 480.0, false), Fit::Keep);
        // the system gives less than asked (a small screen): not asked for ever
        assert_eq!(frame(&mut st, 480.0, 700.0, false), Fit::Ask);
        let n = (0..1000).filter(|_| frame(&mut st, 600.0, 700.0, false) != Fit::Keep).count();
        assert!(n <= (usize::from(PUSHES) + 1) * 31, "{n}");
        assert_eq!(frame(&mut st, 600.0, 200.0, false), Fit::Ask);
        assert_eq!(frame(&mut st, 200.0, 200.0, false), Fit::Keep);
        // the height is not the user's: one the system let through is taken back
        assert_eq!(frame(&mut st, 420.0, 200.0, false), Fit::Ask);
        assert_eq!(asked(&st), 200.0);
    }

    #[test]
    fn a_tall_contents_window_keeps_the_users_height_within_its_range() {
        let mut st = WindowState::default();
        assert_eq!(frame(&mut st, 520.0, 950.0, false), Fit::Ask);
        assert_eq!(asked(&st), 800.0);
        assert_eq!(frame(&mut st, 800.0, 950.0, false), Fit::Keep);
        assert_eq!(frame(&mut st, 900.0, 950.0, false), Fit::Keep);
        // more content: theirs stays
        assert_eq!(frame(&mut st, 900.0, 980.0, false), Fit::Keep);
        // less than theirs: clamped to it
        assert_eq!(frame(&mut st, 900.0, 850.0, false), Fit::Ask);
        assert_eq!(asked(&st), 850.0);
        // less than the cap: the content's again; more, theirs
        assert_eq!(frame(&mut st, 850.0, 400.0, false), Fit::Ask);
        assert_eq!(frame(&mut st, 400.0, 400.0, false), Fit::Keep);
        assert_eq!(frame(&mut st, 400.0, 950.0, false), Fit::Ask);
        assert_eq!(asked(&st), 900.0);
    }

    #[test]
    fn a_lists_window_stays_as_short_as_the_user_made_it() {
        let mut st = WindowState::default();
        assert_eq!(frame(&mut st, 520.0, 600.0, true), Fit::Ask);
        assert_eq!(frame(&mut st, 600.0, 600.0, true), Fit::Keep);
        assert_eq!(frame(&mut st, 300.0, 600.0, true), Fit::Keep);
        assert_eq!(frame(&mut st, 300.0, 700.0, true), Fit::Keep);
        // less content than that, then more: theirs again
        assert_eq!(frame(&mut st, 300.0, 200.0, true), Fit::Ask);
        assert_eq!(frame(&mut st, 200.0, 200.0, true), Fit::Keep);
        assert_eq!(frame(&mut st, 200.0, 700.0, true), Fit::Ask);
        assert_eq!(asked(&st), 300.0);
    }

    #[test]
    fn window_state_tracks_open_consecutive_and_closed_frames() {
        let mut st = WindowState::default();
        assert!(st.begin_frame(10));
        st.at = Some(egui::pos2(5.0, 6.0));
        st.size = Some(vec2(300.0, 200.0));
        st.viewport = Some(egui::ViewportId::from_hash_of("w"));
        st.content = Some(vec2(280.0, 180.0));
        st.user = Some(200.0);
        st.seen_run = 7;

        // Consecutive frames keep state.
        assert!(!st.begin_frame(11));
        assert!(!st.begin_frame(12));
        assert!(st.viewport.is_some());
        assert!(st.user.is_some());

        // Skipping a frame counts as a fresh opening and resets transient state.
        assert!(st.begin_frame(14));
        assert_eq!((st.viewport, st.content, st.at, st.size), (None, None, None, None));
        assert_eq!((st.user, st.seen_run), (None, 7));

        // Explicit close resets everything including `seen`.
        st.viewport = Some(egui::ViewportId::from_hash_of("w"));
        st.closed();
        assert_eq!((st.viewport, st.content, st.seen, st.at, st.size), (None, None, 0, None, None));
        assert_eq!(st.user, None);
    }

    #[test]
    fn a_window_opens_centred_on_the_main_one() {
        let at = |min: [f32; 2], size: [f32; 2], window: [f32; 2]| {
            let main = Rect::from_min_size(egui::pos2(min[0], min[1]), vec2(size[0], size[1]));
            centred(main, vec2(window[0], window[1]))
        };
        // a maximized main window
        assert_eq!(at([-8.0, -8.0], [2576.0, 1408.0], [480.0, 700.0]), egui::pos2(1040.0, 346.0));
        // a window taller (and wider) than the main one keeps its title bar within reach
        assert_eq!(at([-8.0, -8.0], [1000.0, 600.0], [480.0, 900.0]), egui::pos2(252.0, 28.0));
        assert_eq!(at([100.0, 50.0], [400.0, 600.0], [480.0, 300.0]), egui::pos2(116.0, 200.0));
        // the main window on a monitor left of the first
        assert_eq!(at([-2560.0, 0.0], [2560.0, 1400.0], [480.0, 700.0]), egui::pos2(-1520.0, 350.0));
    }

    #[test]
    fn a_window_is_placed_once_it_and_the_main_one_are_settled() {
        assert!(placed(3, true, true, true, MAIN_SETTLED));
        assert!(!placed(3, false, true, true, 100));
        assert!(!placed(3, true, false, true, 100));
        assert!(!placed(3, true, true, false, 100));
        assert!(!placed(3, true, true, true, MAIN_SETTLED - 1));
        // whatever happens, not past the limit
        assert!(!placed(PLACE_FRAMES - 1, false, false, false, 1));
        assert!(placed(PLACE_FRAMES, false, false, false, 1));
    }

    #[test]
    fn inline_windows_flag_lives_in_context() {
        let ctx = egui::Context::default();
        assert!(!inline_windows(&ctx));
        set_inline_windows(&ctx, true);
        assert!(inline_windows(&ctx));
        set_inline_windows(&ctx, false);
        assert!(!inline_windows(&ctx));
    }
}
