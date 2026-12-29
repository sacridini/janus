//! `--selftest-ui` stages 434-439: the sizes of the OS windows. Every window of `entries` (and a few more) is opened,
//! several at once, at the default font and at a large one, and checked: (434) opened, (435) its own size, centred on
//! the main window, (436) asked far too large, its maximum, (437) far too small, its minimum, (438) then no change
//! over some frames. A fitted window never has an empty strip under its content, hides nothing unless it is as tall as
//! it may be, and is never narrower than its content; a filling one shows its rows whole at its minimum. Then 440
//! (ui_test_paste.rs).

use std::sync::Mutex;
use std::time::Instant;

use egui::{Id, Vec2, vec2};

use super::UiTest;
use super::calc_detach_tests::{Entry, entries, off_centre};
use crate::app::State;
use crate::panels::SizeReport;

/// The windows opened together.
const BATCH: usize = 8;
/// The large font size of the second round.
const LARGE: i32 = 24;
/// Sizes asked that are past any window's limits.
const LARGER: Vec2 = vec2(5000.0, 5000.0);
const SMALLER: Vec2 = vec2(60.0, 60.0);

/// What the stages share.
#[derive(Default)]
struct Kept {
    /// the font size before the test's, 0 before it starts
    font: i32,
    sizes_before: Vec<(String, [f32; 2])>,
    /// the round (0: the default font, 1: the large one) and the batch's first window
    round: usize,
    at: usize,
    /// the size far too large or small was asked a second time
    again: bool,
    /// each window's size at the last frame and for how many frames it has not changed
    sizes: Vec<(Vec2, usize)>,
    /// every window that is not as it should be: the test goes on and fails at its end
    wrong: usize,
}

static KEPT: Mutex<Option<Kept>> = Mutex::new(None);

/// The windows checked: those of `entries` and the ones reachable without the network that it does not list.
fn windows(s: &State) -> Vec<Entry> {
    let mut v = entries();
    macro_rules! entry {
        ($name:expr, $id:expr, $open:expr, $close:expr) => {
            v.push(Entry { name: $name, id: || Id::new($id), open: $open, close: $close })
        };
    }
    entry!("Shortcuts and usage", "help", |s| s.help_popup = true, |s| s.help_popup = false);
    entry!("Go to", "Go to", |s| s.nav.goto_open = true, |s| s.nav.goto_open = false);
    entry!("Paste geometry", "Paste geometry", |s| s.open_paste("POINT (-46.6 -23.5)".into()), |s| s.paste.open =
        false);
    entry!("Error", "error", |s| s.error_popup = Some("self-test".into()), |s| s.error_popup = None);
    entry!("Map info", "Map info", |s| s.web.info = Some(crate::web_layers::WebInfo::sample()), |s| s.web.info = None);
    entry!("Properties", "layer properties window", |s| s.props.show = true, |s| s.props.show = false);
    entry!("Open URL", "open url", |s| s.open_ui.url_open = true, |s| s.open_ui.url_open = false);
    if s.classes.on() {
        entry!("Class flows", "class flows window", |s| s.analysis.flow_window = true, |s| {
            s.analysis.flow_window = false
        });
    }
    v
}

/// The dialogs, whose least height is smaller than a tool window's.
fn floor(name: &str) -> f32 {
    if ["About", "Error", "Crash notice", "Open URL", "Save figure"].contains(&name) { 100.0 } else { 140.0 }
}

/// Lists, which may be shorter than their content.
fn shrinkable(name: &str) -> bool {
    ["Tasks", "Exports", "Map info", "Properties"].contains(&name)
}

/// What is wrong with a window as it is (`smallest`: it was asked to be far too small).
fn check(name: &str, size: Vec2, r: &SizeReport, smallest: bool) -> Option<String> {
    let fitted = r.limits.max.y.is_finite();
    let numbers = || {
        format!(
            "{name}: inner {size:?}, content {:?}, hidden {:.1}, over {:.1}, frame {:.1}, cap {:.1}, limits {:?}",
            r.content, r.measured.hidden, r.measured.over, r.frame, r.cap, r.limits
        )
    };
    if r.measured.over > 2.0 {
        return Some(format!("wider than its window: {}", numbers()));
    }
    if !fitted {
        return None;
    }
    if size.y - r.content.y - r.frame > 4.0 && size.y > floor(name) + 2.0 {
        return Some(format!("an empty strip under its content: {}", numbers()));
    }
    let may_hide = size.y >= r.cap - 3.0 || smallest && shrinkable(name);
    if r.measured.hidden > 3.0 && !may_hide {
        return Some(format!("content hidden: {}", numbers()));
    }
    None
}

impl State {
    pub(super) fn test_window_limits(&mut self, st: &mut UiTest, t0: Instant, ctx: &egui::Context) -> Option<i32> {
        let stage = st.stage;
        let fail = |what: &str| {
            println!("FAIL (stage {stage}): {what}");
            Some(1)
        };
        let next = |st: &mut UiTest, to: usize| {
            st.stage = to;
            st.since = Some(Instant::now());
            st.frames = 0;
        };
        let mut guard = KEPT.lock().unwrap();
        let kept = guard.get_or_insert_with(Kept::default);
        if kept.font == 0 {
            kept.font = self.settings.s.font_size;
            kept.sizes_before = crate::panels::detach_sizes(ctx);
            self.test_font(ctx, crate::theme::DEFAULT_FONT_SIZE);
            // nothing else open: its windows would be in the way
            println!("[{:5.1} s] window limits: {} windows", t0.elapsed().as_secs_f64(), windows(self).len());
        }
        let list = windows(self);
        let batch: Vec<&Entry> = list.iter().skip(kept.at).take(BATCH).collect();
        st.frames += 1;
        ctx.request_repaint();
        // settled: some frames past what was done and the sizes the same for a while
        let size_of = |r: &SizeReport| {
            ctx.input(|i| i.raw.viewports.get(&r.viewport).and_then(|v| v.inner_rect)).map(|r| r.size())
        };
        let reports: Vec<Option<(Vec2, SizeReport)>> = batch
            .iter()
            .map(|e| crate::panels::size_report(ctx, (e.id)()).and_then(|r| size_of(&r).map(|s| (s, r))))
            .collect();
        kept.sizes.resize(batch.len(), (Vec2::ZERO, 0));
        for (k, r) in reports.iter().enumerate() {
            let now = r.map_or(Vec2::ZERO, |r| r.0);
            let (last, same) = &mut kept.sizes[k];
            *same = if (now - *last).length() < 0.5 { *same + 1 } else { 0 };
            *last = now;
        }
        // (a window that opens may take 20 frames to get to its place)
        let least = if stage == 435 { 24 } else { 12 };
        let settled = st.frames >= least && kept.sizes.iter().all(|s| s.1 >= 6);
        let slow = st.since.is_some_and(|s| s.elapsed().as_secs_f64() > 6.0);
        match stage {
            434 => {
                crate::panels::set_detach_sizes(ctx, Vec::new());
                for e in &batch {
                    (e.open)(self);
                }
                kept.sizes.clear();
                next(st, 435);
            }
            435..=437 => {
                if !settled && !slow {
                    return None;
                }
                // asked twice: a window's limits may change with its size (its content laid out at the new width)
                if stage > 435 && !kept.again {
                    let to = if stage == 436 { LARGER } else { SMALLER };
                    for r in reports.iter().flatten() {
                        ctx.send_viewport_cmd_to(r.1.viewport, egui::ViewportCommand::InnerSize(to));
                    }
                    kept.again = true;
                    kept.sizes.iter_mut().for_each(|s| s.1 = 0);
                    (st.since, st.frames) = (Some(Instant::now()), 0);
                    return None;
                }
                kept.again = false;
                for (e, r) in batch.iter().zip(&reports) {
                    let Some((size, r)) = r else { return fail(&format!("{} should be in an OS window", e.name)) };
                    let font = self.settings.s.font_size;
                    if let Some(what) = check(e.name, *size, r, stage == 437) {
                        kept.wrong += 1;
                        println!("FAIL (stage {stage}): (font {font}) {what}");
                    }
                    if stage == 435
                        && let Some((at, want)) = off_centre(ctx, r.viewport)
                    {
                        kept.wrong += 1;
                        println!(
                            "FAIL (stage {stage}): (font {font}) {} not centred: at {at:?}, should be at {want:?}",
                            e.name
                        );
                    }
                    let lim = match stage {
                        436 if r.limits.max.y.is_finite() => r.limits.max,
                        437 => r.limits.min,
                        _ => *size,
                    };
                    if (*size - lim).abs().max_elem() > 4.0 {
                        kept.wrong += 1;
                        println!(
                            "FAIL (stage {stage}): (font {font}) {} asked far too {}: inner {size:?}, limits {:?}",
                            e.name,
                            if stage == 436 { "large" } else { "small" },
                            r.limits
                        );
                    }
                    if stage < 437 {
                        let to = if stage == 435 { LARGER } else { SMALLER };
                        ctx.send_viewport_cmd_to(r.viewport, egui::ViewportCommand::InnerSize(to));
                    }
                }
                kept.sizes.iter_mut().for_each(|s| s.1 = 0);
                next(st, stage + 1);
            }
            438 => {
                // no trembling: the sizes as they were for some frames more
                if st.frames == 1 {
                    return None;
                }
                if st.frames < 12 {
                    if let Some(k) = kept.sizes.iter().position(|s| s.1 == 0) {
                        let now = reports[k].map(|r| r.0);
                        kept.wrong += 1;
                        println!("FAIL (stage {stage}): {} does not keep its size: {now:?}", batch[k].name);
                        st.frames = 12;
                    }
                    return None;
                }
                for e in &batch {
                    (e.close)(self);
                }
                next(st, 439);
            }
            439 => {
                if st.frames < 4 {
                    return None;
                }
                let names: Vec<&str> = batch.iter().map(|e| e.name).collect();
                println!(
                    "[{:5.1} s] window limits, font {}: {} within their limits",
                    t0.elapsed().as_secs_f64(),
                    self.settings.s.font_size,
                    names.join(", ")
                );
                kept.at += BATCH;
                if kept.at >= list.len() {
                    (kept.at, kept.round) = (0, kept.round + 1);
                    if kept.round == 2 {
                        self.test_font(ctx, kept.font);
                        crate::panels::set_detach_sizes(ctx, std::mem::take(&mut kept.sizes_before));
                        let wrong = kept.wrong;
                        *guard = None;
                        if wrong > 0 {
                            return fail(&format!("{wrong} windows outside their limits (above)"));
                        }
                        next(st, 440); // Paste geometry (440-446, ui_test_paste.rs), then 299
                        return None;
                    }
                    self.test_font(ctx, LARGE);
                }
                next(st, 434);
            }
            _ => {}
        }
        None
    }

    /// The interface at a font size.
    fn test_font(&mut self, ctx: &egui::Context, font: i32) {
        self.settings.s.font_size = font;
        let s = &self.settings.s;
        crate::theme::apply(ctx, s.look(), s.panel_opacity, font);
    }
}
