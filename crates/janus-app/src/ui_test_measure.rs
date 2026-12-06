//! `--selftest-ui` stage 421 (it runs in the chain after 420, on the series the menus stages leave active, with
//! the same letters as the rest): the ruler (ruler.rs). U turns it on (and stops a transect or polygon being drawn), three clicks on the
//! main map are three vertices (and drop no pin), Enter ends the line: three vertices, a length and an area above
//! zero; Esc clears it and leaves the mode. The pointer and the keys are the test's own events.

use std::sync::Mutex;
use std::time::Instant;

use egui::{Event, Key, PointerButton, Pos2, Rect, vec2};

use super::UiTest;
use crate::app::State;

/// Where the stage is: the step, the frames to wait before it, the pins there were at the start.
static AT: Mutex<(usize, u8, usize)> = Mutex::new((0, 0, 0));

fn press(pos: Pos2, pressed: bool) -> Event {
    Event::PointerButton { pos, button: PointerButton::Primary, pressed, modifiers: egui::Modifiers::NONE }
}

fn key(key: Key) -> Event {
    Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers: egui::Modifiers::NONE }
}

/// The three clicks, a triangle in the middle of the canvas.
fn corners(rect: Rect) -> [Pos2; 3] {
    let (c, w, h) = (rect.center(), rect.width(), rect.height());
    [c + vec2(-0.15 * w, 0.10 * h), c + vec2(0.15 * w, 0.10 * h), c + vec2(0.0, -0.15 * h)]
}

impl State {
    pub(super) fn test_measure(&mut self, st: &mut UiTest, t0: Instant, ctx: &egui::Context) -> Option<i32> {
        let stage = st.stage;
        let fail = |what: &str| {
            println!("FAIL (stage {stage}): {what}");
            Some(1)
        };
        {
            let mut at = AT.lock().unwrap();
            if at.1 > 0 {
                at.1 -= 1;
                return None;
            }
        }
        let (step, _, pins) = *AT.lock().unwrap();
        // events given now reach the pointer at the next frame, their effect is seen at the one after
        let go = |step: usize, pins: usize, events: Vec<Event>, this: &mut State| {
            this.roi_edit.test_pointer = true;
            this.roi_edit.events.extend(events);
            *AT.lock().unwrap() = (step, 2, pins);
        };
        let canvas = self.measure.rects.iter().map(|r| r.1).max_by(|a, b| a.area().total_cmp(&b.area()));
        match step {
            0 => {
                if self.session.is_none() || self.map_view_mode() {
                    return fail("a series should be active on its own map");
                }
                egui::Popup::close_all(ctx);
                self.set_measure(false);
                self.measure.rects.clear();
                // a transect being drawn: the ruler must stop it
                self.transect_draft.mode = true;
                println!("[{:5.1} s] ruler: a transect being drawn, then U", t0.elapsed().as_secs_f64());
                go(1, self.series.pins.len(), vec![key(Key::U)], self);
            }
            1 => {
                if !self.measure.on {
                    return fail("U should turn the ruler on");
                }
                if self.transect_draft.mode || self.series.poly.on {
                    return fail("the ruler on should turn the transect and the polygon off");
                }
                let p = corners(canvas?);
                go(2, pins, vec![Event::PointerMoved(p[0])], self);
            }
            2..=10 => {
                let Some(rect) = canvas else { return fail("the map canvas was not seen") };
                let (i, phase) = ((step - 2) / 3, (step - 2) % 3);
                let p = corners(rect)[i];
                if phase == 0 && self.measure.vertices.len() != i {
                    return fail(&format!("{} vertices before click {}", self.measure.vertices.len(), i + 1));
                }
                let events = match phase {
                    0 => vec![press(p, true)],
                    1 => vec![press(p, false)],
                    _ => match corners(rect).get(i + 1) {
                        Some(&q) => vec![Event::PointerMoved(q)],
                        None => Vec::new(),
                    },
                };
                go(step + 1, pins, events, self);
            }
            11 => {
                let m = &self.measure;
                if m.vertices.len() != 3 || m.done {
                    return fail(&format!("three clicks: {} vertices, ended {}", m.vertices.len(), m.done));
                }
                go(12, pins, vec![key(Key::Enter)], self);
            }
            12 => {
                let m = &self.measure;
                let Some(r) = m.result.as_ref() else { return fail("three vertices should have a result") };
                if m.vertices.len() != 3 || !m.done {
                    return fail("Enter should end the line, its three vertices kept");
                }
                if r.total.is_nan() || r.total <= 0.0 || !r.area.is_some_and(|a| a > 0.0) || r.perimeter.is_none() {
                    return fail(&format!("total {} and area {:?} should be above zero", r.total, r.area));
                }
                if self.series.pins.len() != pins {
                    return fail("the clicks of the ruler dropped a pin");
                }
                let rows: Vec<String> = r.rows().into_iter().map(|(n, v)| format!("{n} {v}")).collect();
                println!(
                    "[{:5.1} s] ruler: three clicks and Enter: {} ({}), no pin",
                    t0.elapsed().as_secs_f64(),
                    rows.join(", "),
                    r.units_note()
                );
                go(13, pins, vec![key(Key::Escape)], self);
            }
            _ => {
                if self.measure.on || !self.measure.vertices.is_empty() || self.measure.result.is_some() {
                    return fail("Esc should clear the measurement and leave the mode");
                }
                println!("[{:5.1} s] ruler: Esc clears it and leaves the mode", t0.elapsed().as_secs_f64());
                self.roi_edit.test_pointer = false;
                self.roi_edit.events.clear();
                *AT.lock().unwrap() = (0, 0, 0);
                st.stage = 422; // the layer properties (422), the detached windows' geometry (413-419), then 299
                st.since = Some(Instant::now());
                st.frames = 0;
            }
        }
        None
    }
}
