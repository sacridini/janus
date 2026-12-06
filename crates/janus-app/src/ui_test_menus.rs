//! `--selftest-ui` stages 410-412: the menu bar's top menus switch on hover. 410 hovers each top menu with none open
//! (nothing may open); 411 takes every ordered pair of top menus (File, Edit, View, Tools, Validation, Help): clicks the
//! first, checks it is open, moves the pointer onto the second without a click and checks the second is open and the
//! first closed; 412 puts the pointer and the menus back.
//! 420 (after it): Tab unfolds and folds the active series in Layers, twice in a row (no button may take the focus);
//! folded, the down and up arrows make the next and the previous layer in the list the active one; unfolded, they show
//! the next and the previous date, the layer hidden before shown; each key comes with a Layers row holding the focus
//! (a widget that is not a text field must not stop the keys).

use std::sync::Mutex;
use std::time::Instant;

use egui::{Event, PointerButton, Pos2};

use super::UiTest;
use crate::app::{State, bar_menu_open, bar_menu_rects};
use crate::contents::Sel;

const LABELS: [&str; 6] = ["File", "Edit", "View", "Tools", "Validation & uncertainty", "Help"];

/// Where the stages are: the step of the current pair (or of the hover with nothing open), the frames to wait before
/// it, and the pair's index.
static AT: Mutex<(usize, u8, usize)> = Mutex::new((0, 0, 0));

/// Stage 420's notes: the fold the series had at the start, the series, its date, the layer the list's key goes to,
/// the key's direction (down: true) and the tries to come back.
#[derive(Clone, Copy)]
struct Keep {
    open: usize,
    sel: Option<Sel>,
    t: usize,
    target: Option<Sel>,
    down: bool,
    tries: usize,
}

static KEEP: Mutex<Option<Keep>> = Mutex::new(None);

fn press(pos: Pos2, pressed: bool) -> Event {
    Event::PointerButton { pos, button: PointerButton::Primary, pressed, modifiers: egui::Modifiers::NONE }
}

impl State {
    pub(super) fn test_menus(&mut self, st: &mut UiTest, t0: Instant, ctx: &egui::Context) -> Option<i32> {
        let stage = st.stage;
        let fail = |what: &str| {
            println!("FAIL (stage {stage}): {what}");
            Some(1)
        };
        let rect_of = |label: &str| bar_menu_rects(ctx).into_iter().find(|(l, _)| l == label).map(|r| r.1);
        // events given now reach the pointer at the next frame, their effect is seen at the one after
        {
            let mut at = AT.lock().unwrap();
            if at.1 > 0 {
                at.1 -= 1;
                return None;
            }
        }
        let (step, _, pair) = *AT.lock().unwrap();
        let go = |step: usize, pair: usize, events: Vec<Event>, this: &mut State| {
            this.roi_edit.test_pointer = true;
            this.roi_edit.events.extend(events);
            *AT.lock().unwrap() = (step, 2, pair);
        };
        let away = Pos2::new(600.0, 500.0);
        match stage {
            410 => {
                let r = rect_of(LABELS[step.min(LABELS.len() - 1)])?;
                if step == 0 {
                    egui::Popup::close_all(ctx);
                    // a window the earlier stages left open (the Tasks window opens with a run) may cover the bar
                    self.zeit.show_tasks = false;
                }
                if step > 0
                    && let Some(open) = bar_menu_open(ctx)
                {
                    return fail(&format!("hovering {} opened {open} with no menu open", LABELS[step - 1]));
                }
                if step == LABELS.len() {
                    println!(
                        "[{:5.1} s] hovering the top menus with none open opens nothing",
                        t0.elapsed().as_secs_f64()
                    );
                    *AT.lock().unwrap() = (0, 0, 0);
                    st.stage = 411;
                    return None;
                }
                go(step + 1, 0, vec![Event::PointerMoved(r.center())], self);
            }
            411 => {
                let n = LABELS.len();
                // the pair: (a, b) for a != b, in order
                let (a, b) = (pair / (n - 1), {
                    let k = pair % (n - 1);
                    let a = pair / (n - 1);
                    if k >= a { k + 1 } else { k }
                });
                if pair >= n * (n - 1) {
                    println!(
                        "[{:5.1} s] every top menu opens by hover from every other one that is open (30 pairs), and closes it",
                        t0.elapsed().as_secs_f64()
                    );
                    *AT.lock().unwrap() = (0, 0, 0);
                    st.stage = 412;
                    return None;
                }
                let (Some(ra), Some(rb)) = (rect_of(LABELS[a]), rect_of(LABELS[b])) else {
                    return fail("the menu bar's buttons were not found");
                };
                let name = format!("{} -> {}", LABELS[a], LABELS[b]);
                match step {
                    0 => go(1, pair, vec![Event::PointerMoved(ra.center())], self),
                    1 => go(2, pair, vec![press(ra.center(), true)], self),
                    2 => go(3, pair, vec![press(ra.center(), false)], self),
                    3 => {
                        if bar_menu_open(ctx).as_deref() != Some(LABELS[a]) {
                            return fail(&format!("{name}: a click should open {}", LABELS[a]));
                        }
                        go(4, pair, vec![Event::PointerMoved(rb.center())], self);
                    }
                    4 => {
                        let open = bar_menu_open(ctx);
                        if open.as_deref() != Some(LABELS[b]) {
                            return fail(&format!("{name}: hovering {} should open it (open: {open:?})", LABELS[b]));
                        }
                        egui::Popup::close_all(ctx);
                        go(5, pair, vec![Event::PointerMoved(away)], self);
                    }
                    _ => {
                        if let Some(open) = bar_menu_open(ctx) {
                            return fail(&format!("{name}: {open} still open after closing"));
                        }
                        *AT.lock().unwrap() = (0, 0, pair + 1);
                    }
                }
            }
            420 => {
                let Some(n) = self.session.as_ref().map(|s| s.info.t()).filter(|&n| n > 1) else {
                    return fail("a series of several dates should be active");
                };
                let open = usize::from(self.active_unfolded());
                let t = self.display.t;
                let key = |key| Event::Key {
                    key,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: egui::Modifiers::NONE,
                };
                // a Layers row holding the focus, as after a keyboard step through the widgets: the keys are the window's
                // all the same (egui's own Tab and arrows would move the focus on and stop them)
                let focus_row = |what: &str| {
                    let Some(id) = crate::contents::active_row_id(ctx) else {
                        return Err(format!("{what}: no active row in Layers to give the focus"));
                    };
                    ctx.memory_mut(|m| m.request_focus(id));
                    if ctx.memory(|m| m.focused()) != Some(id) {
                        return Err(format!("{what}: the row did not take the focus"));
                    }
                    Ok(())
                };
                let arrow = |down: bool| key(if down { egui::Key::ArrowDown } else { egui::Key::ArrowUp });
                let me = self.session.as_ref().map(|s| Sel::Series(s.info.id));
                let mut keep =
                    KEEP.lock().unwrap().unwrap_or(Keep { open, sel: me, t, target: me, down: true, tries: 0 });
                // the row unfolded at first (`keep.open`), then: Tab twice; with the series folded, down (up at the end
                // of the list) makes the next layer in the list the active one and the opposite key comes back; unfolded,
                // down (up at the last date) shows the next date and the opposite key the one before
                match step {
                    0 => {
                        if let Err(e) = focus_row("Tab") {
                            return fail(&e);
                        }
                        *KEEP.lock().unwrap() = Some(keep);
                        go(1, open, vec![key(egui::Key::Tab)], self)
                    }
                    1 | 2 => {
                        if open != (pair + step) % 2 {
                            return fail(&format!("Tab number {step} should unfold or fold the series"));
                        }
                        if ctx.egui_wants_keyboard_input() {
                            return fail("Tab gave the focus to a widget");
                        }
                        if let Err(e) = focus_row(if step == 1 { "Tab again" } else { "Tab to fold" }) {
                            return fail(&e);
                        }
                        if step == 1 {
                            go(2, pair, vec![key(egui::Key::Tab)], self);
                        } else if open == 1 {
                            // back where it was, unfolded: fold it for the list's keys
                            go(3, pair, vec![key(egui::Key::Tab)], self);
                        } else {
                            go(3, pair, vec![], self);
                        }
                    }
                    3 => {
                        if open != 0 {
                            return fail("Tab should fold the series before the list's keys");
                        }
                        let order = self.contents.order.clone();
                        let Some(pos) = me.and_then(|m| order.iter().position(|&s| s == m)) else {
                            return fail("the active series is not on the Layers list");
                        };
                        if order.len() < 2 {
                            // one row only: nothing to walk, on to the dates
                            keep = Keep { sel: me, t, ..keep };
                            *KEEP.lock().unwrap() = Some(keep);
                            go(5, pair, vec![], self);
                            return None;
                        }
                        let down = pos + 1 < order.len();
                        let target = order[if down { pos + 1 } else { pos - 1 }];
                        keep = Keep { sel: me, t, target: Some(target), down, tries: 0, ..keep };
                        *KEEP.lock().unwrap() = Some(keep);
                        self.contents.selected.clear();
                        if let Err(e) = focus_row("list") {
                            return fail(&e);
                        }
                        go(4, pair, vec![arrow(down)], self);
                    }
                    4 => {
                        let target = keep.target.expect("target");
                        let alone = self.contents.selected.len() == 1 && self.contents.selected.contains(&target);
                        let active_ok =
                            if matches!(target, Sel::Series(_)) { me == Some(target) } else { me == keep.sel };
                        if !alone || !active_ok {
                            return fail(&format!(
                                "{} from the folded series should go to {target:?} (selected {:?}, active {me:?})",
                                if keep.down { "down" } else { "up" },
                                self.contents.selected,
                            ));
                        }
                        if let Err(e) = focus_row("list back") {
                            return fail(&e);
                        }
                        go(5, pair, vec![arrow(!keep.down)], self);
                    }
                    5 => {
                        // back: the opposite key (more than once when the layer it went to is unfolded, its dates first)
                        let back = me == keep.sel && self.contents.selected.iter().all(|&s| Some(s) == keep.sel);
                        if !back {
                            keep.tries += 1;
                            if keep.tries > 64 {
                                return fail("the opposite key should come back to the layer it started from");
                            }
                            *KEEP.lock().unwrap() = Some(keep);
                            if let Err(e) = focus_row("list back again") {
                                return fail(&e);
                            }
                            go(5, pair, vec![arrow(!keep.down)], self);
                            return None;
                        }
                        // unfolded again for the dates
                        if open == 0 {
                            if let Err(e) = focus_row("Tab to unfold") {
                                return fail(&e);
                            }
                            go(6, pair, vec![key(egui::Key::Tab)], self);
                        } else {
                            go(6, pair, vec![], self);
                        }
                    }
                    6 => {
                        if open != 1 {
                            return fail("Tab should unfold the series for its dates");
                        }
                        if let Err(e) = focus_row("down") {
                            return fail(&e);
                        }
                        keep = Keep { t, down: t + 1 < n, ..keep };
                        *KEEP.lock().unwrap() = Some(keep);
                        self.layers[self.active].visible = false;
                        go(7, t, vec![arrow(keep.down)], self);
                    }
                    7 => {
                        let want = if keep.down { keep.t + 1 } else { keep.t - 1 };
                        if t != want || !self.layers[self.active].visible {
                            return fail(&format!("a key from date {} of {n}: date {t}, or the layer hidden", keep.t));
                        }
                        if let Err(e) = focus_row("up") {
                            return fail(&e);
                        }
                        go(8, pair, vec![arrow(!keep.down)], self);
                    }
                    8 => {
                        if t != keep.t {
                            return fail(&format!("the opposite key should go back to date {}, not {t}", keep.t));
                        }
                        if open != keep.open {
                            // the fold it had at the start
                            if let Err(e) = focus_row("Tab to put back") {
                                return fail(&e);
                            }
                            go(9, pair, vec![key(egui::Key::Tab)], self);
                            return None;
                        }
                        return self.finish_420(st, t0);
                    }
                    _ => return self.finish_420(st, t0),
                }
            }
            _ => {
                self.roi_edit.test_pointer = false;
                self.roi_edit.events.clear();
                egui::Popup::close_all(ctx);
                println!("[{:5.1} s] the menus and the pointer put back", t0.elapsed().as_secs_f64());
                *AT.lock().unwrap() = (0, 0, 0);
                st.stage = 420;
            }
        }
        None
    }

    /// Stage 420 done: the pointer given back, on to the ruler's stage.
    fn finish_420(&mut self, st: &mut UiTest, t0: Instant) -> Option<i32> {
        println!(
            "[{:5.1} s] Tab unfolds and folds the series, up and down walk the list and, unfolded, the dates",
            t0.elapsed().as_secs_f64()
        );
        self.roi_edit.test_pointer = false;
        *AT.lock().unwrap() = (0, 0, 0);
        *KEEP.lock().unwrap() = None;
        st.stage = 421; // the ruler (421, ui_test_measure.rs), the detached windows' geometry (413-419), then 299
        st.since = Some(Instant::now());
        st.frames = 0;
        None
    }
}
