//! `--selftest-ui` stages 447-449: Analysis > Cube's selection, driven by synthetic pointer events on series B (a date
//! a file). 447 opens it and the tab. 448: a click on a face of the block goes to that voxel's date (a double click
//! only resets the view), the date's grip dragged steps through the dates (the camera still), the filter set on the
//! tab's histogram is the map's highlight (its middle dragged moves both ends; the gaps take no notice of it), the
//! wheel zooms at the pointer and scrolls nothing. Then the anomaly from the mean, its filter the map's highlight, the
//! anomaly from the same time of year, the change since the date before and its "Falls" button (a filter of its own),
//! and the values again with theirs; a click on the time profile beside the block goes to its date. Then the crop:
//! the east and the bottom faces dragged by their handles (the camera still), "To ROI", "Whole", "From ROI", a pin
//! from a voxel's menu, "Whole" again. Then the curtain: a transect made, "Curtain" clicked, a click on the floor
//! (the date kept) and one on the wall (its voxel's date), "Curtain" off.
//! Last, "Full resolution" on B opened with an overview at 1:2: turned on over a crop, a voxel's value is the
//! file's; turned off the crop is as it was; the tab closed and opened again; a season; "From ROI" and "Whole"
//! leave it; the crop changed and the series opened again while it is read; another series.
//! 449 puts things back, and the test ends (299).

use std::sync::Mutex;
use std::time::Instant;

use egui::{Event, PointerButton, Pos2, pos2, vec2};
use janus_gpu::Mode;
use janus_gpu::cube3d::{Camera, Crop, Quantity};

use super::UiTest;
use crate::app::State;
use crate::cube_quantity::View;

/// A point a share `f` of the way along the filter's histogram.
fn along(r: egui::Rect, f: f32) -> Pos2 {
    pos2(r.left() + f * r.width(), r.center().y)
}

/// --budget as it was before the reduced overview of the last part.
static BUDGET: Mutex<Option<i64>> = Mutex::new(None);
/// An overview of B at 1:2 (150 x 100, 16 dates).
const HALF: i64 = 150 * 100 * 4 * (16 + 8);
/// The crop the last part reads at full resolution (overview voxels) and its pixels (x, y, w, h).
const CROP: Crop = Crop { lo: [20, 10, 0], hi: [80, 50, 16] };
const WINDOW: (usize, usize, usize, usize) = (40, 20, 120, 80);

/// The crop's columns and rows, the image's pixels of them.
static ROI: Mutex<[usize; 4]> = Mutex::new([0; 4]);

/// A press and a release of the primary button at `p`, the pointer moved there first.
fn click(p: Pos2) -> Vec<Event> {
    vec![Event::PointerMoved(p), press(p, true), press(p, false)]
}

/// The step of stage 448, the frames to wait, and what is expected.
static AT: Mutex<(usize, usize, usize, [f32; 2])> = Mutex::new((0, 0, 0, [0.0; 2]));

fn press(pos: Pos2, pressed: bool) -> Event {
    Event::PointerButton { pos, button: PointerButton::Primary, pressed, modifiers: egui::Modifiers::NONE }
}

impl State {
    pub(super) fn test_cube(
        &mut self,
        st: &mut UiTest,
        input: &dyn Fn(usize) -> Option<String>,
        t0: Instant,
        ctx: &egui::Context,
    ) -> Option<i32> {
        let stage = st.stage;
        let fail = |what: &str| {
            println!("FAIL (stage {stage}): {what}");
            Some(1)
        };
        let next = |st: &mut UiTest, done: &str| {
            println!("[{:5.1} s] {done}", t0.elapsed().as_secs_f64());
            st.stage += 1;
            st.since = Some(Instant::now());
        };
        ctx.request_repaint();
        match stage {
            447 => {
                self.open_inputs(vec![input(0)?], false, ctx);
                (self.analysis.show, self.analysis.tab, self.analysis.focus) = (true, crate::cube_view::TAB, true);
                self.cube_view.camera = Camera::isometric();
                self.cube_view.cut = false;
                self.zeit.show_tasks = false;
                self.roi_edit.test_pointer = true;
                next(st, "the cube on B");
            }
            448 => {
                let mut at = AT.lock().unwrap();
                let (step, wait, expected, point) = *at;
                if wait > 0 {
                    at.1 -= 1;
                    return None;
                }
                if self.opening.is_some() || !self.cube_settled() {
                    return None;
                }
                let go = |events: Vec<Event>, this: &mut State| {
                    this.roi_edit.events.extend(events);
                };
                let point = pos2(point[0], point[1]);
                let t = self.display.t;
                match step {
                    // a click on a face of the block, at another date
                    0 => {
                        let (p, date) = self.cube_test_face(ctx, t)?;
                        go(vec![Event::PointerMoved(p), press(p, true)], self);
                        *at = (1, 2, date, [p.x, p.y]);
                    }
                    1 => {
                        go(vec![press(point, false)], self);
                        *at = (2, 3, expected, [point.x, point.y]);
                    }
                    2 => {
                        if t != expected {
                            return fail(&format!("a click on the block: date {t}, expected {expected}"));
                        }
                        println!("    a click on the block: date {}", t + 1);
                        st.since = Some(Instant::now());
                        *at = (20, 0, expected, [point.x, point.y]);
                    }
                    // a double click on another date's voxel: the view put back, the date as it was
                    20 => {
                        // (egui counts clicks by time: the one before long past, whatever the frames take)
                        if st.since.is_some_and(|s| s.elapsed().as_secs_f64() < 1.0) {
                            return None;
                        }
                        let (p, _) = self.cube_test_face(ctx, t)?;
                        self.cube_view.camera.zoom = 1.05;
                        *at = (21, 4, t, [p.x, p.y]);
                    }
                    21 => {
                        go(vec![Event::PointerMoved(point), press(point, true), press(point, false)], self);
                        *at = (22, 0, expected, [point.x, point.y]);
                    }
                    22 => {
                        go(vec![press(point, true), press(point, false)], self);
                        *at = (23, 4, expected, [point.x, point.y]);
                    }
                    23 => {
                        if t != expected {
                            return fail(&format!("a double click left the date {t}, it was {expected}"));
                        }
                        if self.cube_view.camera != Camera::isometric() {
                            return fail("a double click did not reset the view");
                        }
                        println!("    a double click: the view reset, the date kept ({})", t + 1);
                        *at = (3, 40, expected, [point.x, point.y]);
                    }
                    // the grip, dragged by a slot and a half or more
                    3 => {
                        let Some((p, per_slot, slots)) = self.cube_test_grip(ctx) else {
                            return fail("no mark of the date on the block");
                        };
                        let by: i64 = if t > 0 { -1 } else { 1 };
                        // (more than egui takes for a click)
                        let by = by * ((10.0 / per_slot).ceil() as i64).min(slots as i64 - 1).max(1);
                        let expected = (t as i64 + by).clamp(0, slots as i64 - 1) as usize;
                        let to = p - vec2(0.0, by as f32 * per_slot);
                        go(vec![Event::PointerMoved(p), press(p, true)], self);
                        *at = (4, 2, expected, [to.x, to.y]);
                    }
                    4 => {
                        go(vec![Event::PointerMoved(point)], self);
                        *at = (5, 3, expected, [point.x, point.y]);
                    }
                    5 => {
                        go(vec![press(point, false)], self);
                        *at = (6, 3, expected, [point.x, point.y]);
                    }
                    6 => {
                        if t != expected {
                            return fail(&format!("the grip dragged: date {t}, expected {expected}"));
                        }
                        if self.cube_view.camera != Camera::isometric() {
                            return fail("the grip dragged turned the block");
                        }
                        println!("    the grip dragged: date {}", t + 1);
                        // the filter: from the histogram's left end to its middle
                        let r = self.cube_view.seen_values;
                        let p = pos2(r.left() + 6.0, r.center().y);
                        go(vec![Event::PointerMoved(p), press(p, true)], self);
                        *at = (7, 2, 0, [r.center().x, r.center().y]);
                    }
                    7 => {
                        go(vec![Event::PointerMoved(point)], self);
                        *at = (8, 3, 0, [point.x, point.y]);
                    }
                    8 => {
                        go(vec![press(point, false)], self);
                        *at = (9, 3, 0, [point.x, point.y]);
                    }
                    9 => {
                        let Some((Mode::Value, lo, hi)) = self.display.highlight else {
                            return fail("the filter set in the cube is not the map's highlight");
                        };
                        if self.display.mode != Mode::Value || hi <= lo {
                            return fail("the map does not show the filter's range");
                        }
                        println!("    the filter: {lo} to {hi}, the map's highlight");
                        st.since = Some(Instant::now());
                        *at = (30, 0, 0, [lo, hi]);
                    }
                    // the filter's middle dragged to the left: both ends follow
                    30 => {
                        if st.since.is_some_and(|s| s.elapsed().as_secs_f64() < 1.0) {
                            return None;
                        }
                        let p = along(self.cube_view.seen_values, 0.75);
                        go(vec![Event::PointerMoved(p), press(p, true)], self);
                        *at = (31, 2, 0, [point.x, point.y]);
                    }
                    31 => {
                        go(vec![Event::PointerMoved(along(self.cube_view.seen_values, 0.55))], self);
                        *at = (32, 3, 0, [point.x, point.y]);
                    }
                    32 => {
                        go(vec![press(along(self.cube_view.seen_values, 0.55), false)], self);
                        *at = (33, 3, 0, [point.x, point.y]);
                    }
                    33 => {
                        let Some((Mode::Value, lo, hi)) = self.display.highlight else {
                            return fail("the filter's middle dragged: no highlight");
                        };
                        if !(lo < point.x && hi < point.y) {
                            return fail(&format!(
                                "the filter's middle dragged left: {lo} to {hi}, from {} to {}",
                                point.x, point.y
                            ));
                        }
                        println!("    the filter's middle dragged: {lo} to {hi}");
                        // the Gaps view takes no notice of it
                        self.cube_view.view = View::Gaps;
                        *at = (34, 4, 0, [point.x, point.y]);
                    }
                    34 => {
                        if self.cube_test_filter(ctx).is_some() || self.display.highlight.is_none() {
                            return fail("the gaps are filtered, or the map's highlight is gone");
                        }
                        self.cube_view.view = View::Values;
                        *at = (35, 4, 0, [point.x, point.y]);
                    }
                    35 => {
                        if self.cube_test_filter(ctx).is_none() {
                            return fail("the values are not filtered again after the gaps");
                        }
                        println!("    the gaps ignore the filter");
                        let p = self.cube_view.seen_canvas.center();
                        let wheel = Event::MouseWheel {
                            unit: egui::MouseWheelUnit::Point,
                            delta: vec2(0.0, -40.0),
                            phase: egui::TouchPhase::Move,
                            modifiers: egui::Modifiers::NONE,
                        };
                        let top = self.cube_view.seen_values.top();
                        go(vec![Event::PointerMoved(p), wheel.clone()], self);
                        *at = (36, 30, 0, [top, self.cube_view.camera.zoom]);
                    }
                    36 => {
                        if self.cube_view.camera.zoom >= point.y {
                            return fail(&format!("the wheel back: zoom {}", self.cube_view.camera.zoom));
                        }
                        if (self.cube_view.seen_values.top() - point.x).abs() > 0.5 {
                            return fail("the panel scrolled under the wheel on the block");
                        }
                        let p = self.cube_view.seen_canvas.center();
                        let wheel = Event::MouseWheel {
                            unit: egui::MouseWheelUnit::Point,
                            delta: vec2(0.0, 120.0),
                            phase: egui::TouchPhase::Move,
                            modifiers: egui::Modifiers::NONE,
                        };
                        go(vec![Event::PointerMoved(p), wheel], self);
                        *at = (10, 30, 0, [self.cube_view.seen_values.top(), 0.0]);
                    }
                    10 => {
                        if self.cube_view.camera.zoom <= 1.1 {
                            return fail(&format!("the wheel: zoom {}", self.cube_view.camera.zoom));
                        }
                        if (self.cube_view.seen_values.top() - point.x).abs() > 0.5 {
                            return fail("the panel scrolled under the wheel on the block");
                        }
                        println!("    the wheel: zoom {:.2}, the panel still", self.cube_view.camera.zoom);
                        self.cube_view.camera = Camera::isometric();
                        self.cube_view.view = View::Anomaly;
                        self.cube_view.from_mean = Some(true);
                        *at = (40, 4, 0, [point.x, point.y]);
                    }
                    // (each view waited for until its block is drawn whole)
                    40 => {
                        let of = self.cube_test_quantity(ctx)?;
                        if of != Quantity::FromMean {
                            return fail(&format!("the anomaly from the mean shows {of:?}"));
                        }
                        // (the reference's row and the tail buttons push the histogram down: the column scrolled)
                        let r = self.cube_view.seen_values;
                        let wheel = Event::MouseWheel {
                            unit: egui::MouseWheelUnit::Point,
                            delta: vec2(0.0, (self.cube_view.seen_canvas.bottom() - r.bottom() - 4.0).min(0.0)),
                            phase: egui::TouchPhase::Move,
                            modifiers: egui::Modifiers::NONE,
                        };
                        go(vec![Event::PointerMoved(pos2(r.center().x, r.top() + 4.0)), wheel], self);
                        *at = (39, 40, 0, [point.x, point.y]);
                    }
                    39 => {
                        let r = self.cube_view.seen_values;
                        let p = pos2(r.left() + 6.0, r.center().y);
                        go(vec![Event::PointerMoved(p), press(p, true)], self);
                        *at = (41, 2, 0, [r.left() + 0.4 * r.width(), r.center().y]);
                    }
                    41 => {
                        go(vec![Event::PointerMoved(point)], self);
                        *at = (42, 3, 0, [point.x, point.y]);
                    }
                    42 => {
                        go(vec![press(point, false)], self);
                        *at = (43, 4, 0, [point.x, point.y]);
                    }
                    43 => {
                        let Some((Mode::Anomaly, lo, hi)) = self.display.highlight else {
                            return fail("the anomaly's filter is not the map's anomaly highlight");
                        };
                        if self.cube_view.filters[Quantity::Value as usize].is_none() {
                            return fail("the values' filter was lost to the anomaly's");
                        }
                        println!("    the anomaly from the mean: {lo} to {hi}, the map's highlight");
                        self.cube_view.from_mean = Some(false);
                        *at = (44, 4, 0, [lo, hi]);
                    }
                    44 => {
                        let of = self.cube_test_quantity(ctx)?;
                        if of != Quantity::FromMonth || self.cube_test_filter(ctx).is_some() {
                            return fail(&format!("the anomaly from the same time of year shows {of:?}, or filtered"));
                        }
                        println!("    the anomaly from the same time of year drawn, unfiltered");
                        self.cube_view.view = View::Change;
                        self.cube_view.since_before = Some(true);
                        *at = (45, 4, 0, [point.x, point.y]);
                    }
                    45 => {
                        let of = self.cube_test_quantity(ctx)?;
                        if of != Quantity::SinceBefore {
                            return fail(&format!("the change since the date before shows {of:?}"));
                        }
                        // (the buttons under the histogram may be below the column's visible part)
                        let canvas = self.cube_view.seen_canvas;
                        let wheel = Event::MouseWheel {
                            unit: egui::MouseWheelUnit::Point,
                            delta: vec2(0.0, (canvas.bottom() - self.cube_view.seen_tail.bottom() - 4.0).min(0.0)),
                            phase: egui::TouchPhase::Move,
                            modifiers: egui::Modifiers::NONE,
                        };
                        let over = pos2(self.cube_view.seen_values.center().x, canvas.center().y);
                        go(vec![Event::PointerMoved(over), wheel], self);
                        *at = (38, 40, 0, [point.x, point.y]);
                    }
                    38 => {
                        let p = self.cube_view.seen_tail.center();
                        go(vec![Event::PointerMoved(p), press(p, true)], self);
                        *at = (46, 2, 0, [p.x, p.y]);
                    }
                    46 => {
                        go(vec![press(point, false)], self);
                        *at = (47, 4, 0, [point.x, point.y]);
                    }
                    47 => {
                        let Some([_, most]) = self.cube_test_filter(ctx) else {
                            return fail("\"Falls\" set no filter of the change");
                        };
                        if !matches!(self.display.highlight, Some((Mode::Anomaly, ..))) {
                            return fail("the change's filter took the map's highlight");
                        }
                        println!("    the change since the date before: falls, up to {most}");
                        self.cube_view.view = View::Values;
                        *at = (48, 4, 0, [point.x, point.y]);
                    }
                    48 => {
                        let of = self.cube_test_quantity(ctx)?;
                        let filtered = self.cube_test_filter(ctx).is_some();
                        if of != Quantity::Value
                            || !filtered
                            || !matches!(self.display.highlight, Some((Mode::Value, ..)))
                        {
                            return fail("back to the values: their filter is not the map's highlight again");
                        }
                        println!("    the values again, with their own filter");
                        // a click on the time profile, at the other end of the series
                        let Some(r) = self.cube_view.profile.seen else {
                            return fail("no time profile beside the block");
                        };
                        if r.height() < 20.0 {
                            return fail("the time profile has no height");
                        }
                        let (other, y) = if t > 0 { (0, r.bottom() - 1.0) } else { (usize::MAX, r.top() + 1.0) };
                        let p = pos2(r.center().x, y);
                        go(vec![Event::PointerMoved(p), press(p, true)], self);
                        let last = self.session.as_ref().map_or(0, |s| s.info.t() - 1);
                        *at = (49, 2, other.min(last), [p.x, p.y]);
                    }
                    49 => {
                        go(vec![press(point, false)], self);
                        *at = (50, 4, expected, [point.x, point.y]);
                    }
                    50 => {
                        if t != expected {
                            return fail(&format!("a click on the time profile: date {t}, expected {expected}"));
                        }
                        println!("    a click on the time profile: date {}", t + 1);
                        self.display.highlight = None;
                        self.cube_view.filters = [None; 7];
                        self.cube_view.camera = Camera::isometric();
                        self.cube_view.place.handles = true;
                        // (the low panel's column scrolled down for the histogram: up again, the crop's buttons there)
                        let (column, block) = (self.cube_view.seen_values, self.cube_view.seen_canvas);
                        let wheel = Event::MouseWheel {
                            unit: egui::MouseWheelUnit::Point,
                            delta: vec2(0.0, 300.0),
                            phase: egui::TouchPhase::Move,
                            modifiers: egui::Modifiers::NONE,
                        };
                        go(vec![Event::PointerMoved(pos2(column.center().x, block.center().y)), wheel], self);
                        st.since = Some(Instant::now());
                        *at = (51, 0, 0, [point.x, point.y]);
                    }
                    // (the scrolling is smooth: over before the pointer is on the block, where it would zoom)
                    51 => {
                        if st.since.is_some_and(|s| s.elapsed().as_secs_f64() < 1.0) {
                            return None;
                        }
                        *at = (60, 0, 0, [point.x, point.y]);
                    }
                    // a face dragged by its handle: the east one in (60), the bottom one up (63)
                    60 | 63 => {
                        let (axis, high) = if step == 60 { (0, true) } else { (2, false) };
                        let (Some((p, per)), Some((_, whole))) =
                            (self.cube_test_handle(ctx, axis, high), self.cube_test_crop(ctx))
                        else {
                            return fail("no handle on the block");
                        };
                        let by = (whole.hi[axis] / 4).max(1);
                        let to = p + per * by as f32 * if high { -1.0 } else { 1.0 };
                        let expected = if high { whole.hi[axis] - by } else { by };
                        go(vec![Event::PointerMoved(p), press(p, true)], self);
                        *at = (step + 1, 2, expected as usize, [to.x, to.y]);
                    }
                    61 | 64 => {
                        go(vec![Event::PointerMoved(point)], self);
                        *at = (if step == 61 { 62 } else { 65 }, 3, expected, [point.x, point.y]);
                    }
                    62 | 65 => {
                        go(vec![press(point, false)], self);
                        *at = (if step == 62 { 66 } else { 67 }, 6, expected, [point.x, point.y]);
                    }
                    66 | 67 => {
                        let Some((crop, _)) = self.cube_test_crop(ctx) else { return fail("no block") };
                        let (what, got) = if step == 66 { ("east", crop.hi[0]) } else { ("bottom", crop.lo[2]) };
                        if (got as i64 - expected as i64).abs() > 1 {
                            return fail(&format!("the {what} face dragged: {got}, expected {expected}"));
                        }
                        if self.cube_view.camera != Camera::isometric() {
                            return fail("a handle dragged turned the block");
                        }
                        println!("    the {what} face dragged by its handle: {got}");
                        if step == 66 {
                            *at = (63, 40, 0, [point.x, point.y]);
                        } else {
                            go(click(self.cube_view.place.seen_to_roi.center()), self);
                            *at = (68, 6, 0, [point.x, point.y]);
                        }
                    }
                    68 => {
                        let (Some(r), Some((crop, whole))) = (self.series.roi_rect, self.cube_test_crop(ctx)) else {
                            return fail("\"To ROI\" made no ROI");
                        };
                        if r[2] - r[0] >= self.session.as_ref()?.info.width || crop.lo[2] == 0 || crop == whole {
                            return fail(&format!("\"To ROI\": {r:?}, of {crop:?}"));
                        }
                        println!("    To ROI: {r:?}");
                        *ROI.lock().unwrap() = r;
                        go(click(self.cube_view.place.seen_whole.center()), self);
                        *at = (69, 40, crop.hi[0] as usize, [point.x, point.y]);
                    }
                    69 => {
                        let (crop, whole) = self.cube_test_crop(ctx)?;
                        if crop != whole {
                            return fail(&format!("\"Whole\" left {crop:?}"));
                        }
                        go(click(self.cube_view.place.seen_from_roi.center()), self);
                        *at = (70, 40, expected, [point.x, point.y]);
                    }
                    70 => {
                        let (crop, whole) = self.cube_test_crop(ctx)?;
                        if crop.hi[0] as usize != expected || crop.lo[2] != 0 || crop.hi[2] != whole.hi[2] {
                            return fail(&format!("\"From ROI\": {crop:?}, columns to {expected} and every date"));
                        }
                        println!("    Whole, then From ROI: columns to {}", crop.hi[0]);
                        let p = self.cube_test_top(ctx)?;
                        let secondary = |pressed| Event::PointerButton {
                            pos: p,
                            button: PointerButton::Secondary,
                            pressed,
                            modifiers: egui::Modifiers::NONE,
                        };
                        self.clear_pins();
                        go(vec![Event::PointerMoved(p), secondary(true), secondary(false)], self);
                        *at = (71, 8, 0, [point.x, point.y]);
                    }
                    71 => {
                        go(click(self.cube_view.place.seen_pin.center()), self);
                        *at = (72, 6, 0, [point.x, point.y]);
                    }
                    72 => {
                        let [x0, y0, x1, y1] = *ROI.lock().unwrap();
                        let [pin] = self.series.pins.as_slice() else {
                            return fail(&format!("the menu's pin: {} pins", self.series.pins.len()));
                        };
                        if !(x0..x1).contains(&pin.x) || !(y0..y1).contains(&pin.y) {
                            return fail(&format!("the pin at {}, {} is outside the crop", pin.x, pin.y));
                        }
                        println!("    a pin from a voxel's menu: col {} row {}", pin.x, pin.y);
                        go(click(self.cube_view.place.seen_whole.center()), self);
                        *at = (73, 40, 0, [point.x, point.y]);
                    }
                    73 => {
                        let (crop, whole) = self.cube_test_crop(ctx)?;
                        if crop != whole || self.series.roi_rect.is_none() {
                            return fail(&format!("\"Whole\" at the end: {crop:?}, or the ROI gone"));
                        }
                        // the curtain: a line across the image
                        self.cube_view.place.handles = false;
                        self.cube_view.camera = Camera::isometric();
                        let info = self.session.as_ref()?.info.clone();
                        let (w, h) = (info.width as f64, info.height as f64);
                        self.set_transect(vec![[0.1 * w, 0.2 * h], [0.9 * w, 0.85 * h]]);
                        if !self.transect.on {
                            return fail("no transect");
                        }
                        // (its panel, a new tab, must not stay in front of the cube: the button is clicked next)
                        st.since = Some(Instant::now());
                        *at = (74, 4, 0, [point.x, point.y]);
                    }
                    // (the transect's panel is in place)
                    74 => {
                        if st.since.is_some_and(|s| s.elapsed().as_secs_f64() < 1.0) {
                            return None;
                        }
                        go(click(self.cube_view.curtain.seen.center()), self);
                        st.since = Some(Instant::now());
                        *at = (75, 6, 0, [point.x, point.y]);
                    }
                    75 => {
                        if !self.cube_view.curtain.on || self.cube_test_walled(ctx) != Some(true) {
                            return fail(&format!(
                                "\"Curtain\" clicked at {:?}: no curtain",
                                self.cube_view.curtain.seen
                            ));
                        }
                        if st.since.is_some_and(|s| s.elapsed().as_secs_f64() < 1.0) {
                            return None;
                        }
                        let Some((p, date, floor)) = self.cube_test_curtain(ctx, t) else {
                            return fail("no wall at another date, or no floor");
                        };
                        go(click(floor), self);
                        st.since = Some(Instant::now());
                        *at = (76, 6, date, [p.x, p.y]);
                    }
                    76 => {
                        // (the date as before; the next click not a double one)
                        if st.since.is_some_and(|s| s.elapsed().as_secs_f64() < 1.0) {
                            return None;
                        }
                        if t == expected {
                            return fail("a click on the floor changed the date");
                        }
                        go(click(point), self);
                        *at = (77, 6, expected, [point.x, point.y]);
                    }
                    77 => {
                        if t != expected {
                            return fail(&format!("a click on the wall: date {t}, expected {expected}"));
                        }
                        println!(
                            "    the curtain: a click on the floor kept the date, one on the wall: date {}",
                            t + 1
                        );
                        go(click(self.cube_view.curtain.seen.center()), self);
                        *at = (78, 6, 0, [point.x, point.y]);
                    }
                    78 => {
                        if self.cube_view.curtain.on || self.cube_test_walled(ctx) != Some(false) {
                            return fail("\"Curtain\" clicked again: still a curtain");
                        }
                        self.clear_transect();
                        self.clear_pins();
                        self.clear_roi();
                        // full resolution: B again with an overview at 1:2
                        let mut budget = BUDGET.lock().unwrap();
                        *budget = self.opts.budget_bytes;
                        self.opts.budget_bytes = Some(HALF);
                        drop(budget);
                        self.open_inputs(vec![input(0)?], false, ctx);
                        *at = (80, 8, 0, [0.0; 2]);
                    }
                    80 => {
                        self.opts.budget_bytes = *BUDGET.lock().unwrap();
                        let Some((_, whole)) = self.cube_test_crop(ctx) else { return fail("no block") };
                        if whole.hi[..2] != [150, 100] {
                            return fail(&format!("the reduced overview: {:?}", whole.hi));
                        }
                        self.cube_view.camera = Camera::isometric();
                        self.cube_view.place.crop = Some(CROP);
                        *at = (81, 8, 0, [0.0; 2]);
                    }
                    // the button turns it on (81, and again in 85)
                    81 | 85 => {
                        if self.cube_test_window().is_some() {
                            return fail("full resolution without being asked for");
                        }
                        go(click(self.cube_full.seen.center()), self);
                        *at = (step + 1, 8, 0, [0.0; 2]);
                    }
                    82 => {
                        let (Some(window), Some((crop, whole))) = (self.cube_test_window(), self.cube_test_crop(ctx))
                        else {
                            return fail(&format!("\"Full resolution\" at {:?}: no window", self.cube_full.seen));
                        };
                        if window != WINDOW || crop != whole || whole.hi != [120, 80, 16] {
                            return fail(&format!("full resolution: {window:?}, {crop:?} of {whole:?}"));
                        }
                        // a voxel of the block: the value of the file at its pixel
                        let p = self.cube_test_top(ctx)?;
                        let Some(([col, row, date], value, lines)) = self.cube_test_voxel(ctx, p) else {
                            return fail("no voxel on the top face");
                        };
                        let info = self.session.as_ref()?.info.clone();
                        let file = janus_cube::CubeReader::new(info).read_pixel(date, col, row)?;
                        let (x, y, w, h) = WINDOW;
                        if value != file || !(x..x + w).contains(&col) || !(y..y + h).contains(&row) {
                            return fail(&format!("full resolution at {col}, {row}, {date}: {value}, file {file}"));
                        }
                        if lines[0] != format!("col {col}  row {row}") {
                            return fail(&format!("the tooltip at full resolution: {lines:?}"));
                        }
                        println!("    full resolution, {w} x {h}: col {col} row {row} is {value}, as in the file");
                        // the tab closed and opened again: made again from memory
                        self.analysis.show = false;
                        *at = (83, 8, 0, [0.0; 2]);
                    }
                    83 => {
                        (self.analysis.show, self.analysis.focus) = (true, true);
                        *at = (84, 8, 0, [0.0; 2]);
                    }
                    84 => {
                        if self.cube_test_window() != Some(WINDOW) {
                            return fail("the tab closed and opened again: no window");
                        }
                        go(click(self.cube_full.seen.center()), self);
                        *at = (180, 8, 0, [0.0; 2]);
                    }
                    180 => {
                        let (crop, whole) = self.cube_test_crop(ctx)?;
                        if self.cube_test_window().is_some() || whole.hi[..2] != [150, 100] || crop != CROP {
                            return fail(&format!("full resolution off: {crop:?} of {whole:?}"));
                        }
                        println!("    off: the crop as it was");
                        *at = (85, 0, 0, [0.0; 2]);
                    }
                    86 => {
                        if self.cube_test_window() != Some(WINDOW) {
                            return fail("full resolution again: no window");
                        }
                        // a season none of the (yearly) dates is in: the window's statistics of none
                        self.set_test_season(0)?;
                        *at = (183, 8, self.cube_test_counted()? as usize, [0.0; 2]);
                    }
                    183 => {
                        let n = self.cube_test_counted()? as usize;
                        if self.cube_test_window() != Some(WINDOW) || n != 0 || expected == 0 {
                            return fail(&format!("a season at full resolution: {n} dates, {expected} without it"));
                        }
                        println!("    a season without dates at full resolution: none counted, {expected} without it");
                        self.display.season = Default::default();
                        *at = (184, 8, expected, [0.0; 2]);
                    }
                    184 => {
                        let n = self.cube_test_counted()? as usize;
                        if n != expected {
                            return fail(&format!("the season taken off: {n} dates, {expected} before it"));
                        }
                        self.set_roi_rect([10, 10, 101, 91]);
                        *at = (87, 8, 0, [0.0; 2]);
                    }
                    87 => {
                        go(click(self.cube_view.place.seen_from_roi.center()), self);
                        *at = (181, 8, 0, [0.0; 2]);
                    }
                    181 => {
                        let (crop, whole) = self.cube_test_crop(ctx)?;
                        if self.cube_test_window().is_some() || (crop.lo, crop.hi) != ([5, 5, 0], [51, 46, 16]) {
                            return fail(&format!("\"From ROI\" at full resolution: {crop:?} of {whole:?}"));
                        }
                        println!("    From ROI leaves it: {crop:?}");
                        // the crop changed while another is read: the last one's window
                        if !self.cube_test_read(Crop { lo: [90, 40, 0], hi: [140, 80, 16] }, ctx) {
                            return fail("full resolution: no read begun");
                        }
                        self.cube_view.place.crop = Some(CROP);
                        *at = (89, 8, 0, [0.0; 2]);
                    }
                    89 => {
                        if self.cube_test_window() != Some(WINDOW) {
                            return fail(&format!("the crop changed while read: {:?}", self.cube_test_window()));
                        }
                        go(click(self.cube_view.place.seen_whole.center()), self);
                        *at = (182, 8, 0, [0.0; 2]);
                    }
                    182 => {
                        let (crop, whole) = self.cube_test_crop(ctx)?;
                        if self.cube_test_window().is_some() || crop != whole || whole.hi[..2] != [150, 100] {
                            return fail(&format!("\"Whole\" at full resolution: {crop:?} of {whole:?}"));
                        }
                        println!("    Whole leaves it: the overview again");
                        // the series opened again while a window of it is read
                        if !self.cube_test_read(CROP, ctx) {
                            return fail("full resolution: no read begun");
                        }
                        self.opts.budget_bytes = Some(HALF);
                        self.open_inputs(vec![input(0)?], false, ctx);
                        *at = (185, 8, 0, [0.0; 2]);
                    }
                    185 => {
                        self.opts.budget_bytes = *BUDGET.lock().unwrap();
                        if self.cube_test_window().is_some() || self.cube_test_crop(ctx)?.1.hi[..2] != [150, 100] {
                            return fail("opened again while a window was read: still a window");
                        }
                        if !self.cube_test_read(CROP, ctx) {
                            return fail("full resolution: no read begun");
                        }
                        *at = (186, 8, 0, [0.0; 2]);
                    }
                    // another series (B with the whole overview) over a window
                    186 => {
                        if self.cube_test_window() != Some(WINDOW) {
                            return fail("full resolution before another series: no window");
                        }
                        self.open_inputs(vec![input(0)?], false, ctx);
                        *at = (187, 8, 0, [0.0; 2]);
                    }
                    _ => {
                        let (_, whole) = self.cube_test_crop(ctx)?;
                        if self.cube_test_window().is_some() || whole.hi[..2] != [300, 200] {
                            return fail(&format!("another series over a window: {whole:?}"));
                        }
                        println!("    another series, also while a window is read: its own block");
                        drop(at);
                        next(
                            st,
                            "a click, the grip, the filter, the gaps, the wheel, anomalies, changes, the time \
                             profile, the crop, the ROI both ways, a pin, the curtain and full resolution",
                        );
                    }
                }
            }
            _ => {
                self.display.highlight = None;
                (self.cube_view.view, self.cube_view.filters) = (View::Values, [None; 7]);
                (self.cube_view.from_mean, self.cube_view.since_before) = (None, None);
                self.cube_view.camera = Camera::isometric();
                self.cube_view.place = Default::default();
                self.cube_view.curtain = Default::default();
                self.clear_transect();
                self.clear_pins();
                self.clear_roi();
                self.analysis.show = false;
                self.roi_edit.test_pointer = false;
                self.map.dirty = true;
                println!("[{:5.1} s] the cube's selection", t0.elapsed().as_secs_f64());
                st.stage = 450;
                st.since = Some(Instant::now());
            }
        }
        None
    }

    /// Stages 450 and 451: the cube of few dates and of classes. 450: 5 of B's dates are plates, a plate each; a
    /// click on one goes to its date; "Plates" joins them into the block and parts them again; the top face dragged
    /// down keeps a date, and the crop keeps its dates as they are joined. 451: D's classes are listed with their
    /// shares; one hidden from the list is hidden on the map; a name clicked leaves that class alone, and again all.
    /// 452: D's changes of class, as counted from the overview; the first suggested is chosen by its button; the ends
    /// of the area chart go to the ends of the series; a changed voxel's tooltip.
    /// 453: "First time only" of the changes and of a class, as counted from the overview; a voxel's tooltip; off with
    /// every class shown, and by its box; dates in a row; and of B's values with a filter, by its box.
    /// The changes from `pair[0]` to `pair[1]` counted from the overview, date by date, gaps skipped: how many, the
    /// share of the pixels with one, and the most common with its number.
    fn cube_test_changes(&self, pair: [i32; 2]) -> Option<(u64, f64, ([i32; 2], u64))> {
        let s = self.session.as_ref()?;
        let ov = &s.s.overview;
        let mut of = std::collections::BTreeMap::new();
        let (mut events, mut pixels, mut changed) = (0, 0, 0);
        for p in 0..ov.w * ov.h {
            let classes: Vec<i32> = (0..s.info.t())
                .filter_map(|t| ov.layer(t)?.get(p).copied().filter(|v| !v.is_nan()))
                .map(|v| v.round() as i32)
                .collect();
            let found = classes
                .windows(2)
                .filter(|c| c[0] != c[1] && (pair[0] < 0 || c[0] == pair[0]) && (pair[1] < 0 || c[1] == pair[1]));
            let mut n = 0;
            for c in found {
                *of.entry([c[0], c[1]]).or_insert(0u64) += 1;
                n += 1;
            }
            events += n;
            pixels += u64::from(!classes.is_empty());
            changed += u64::from(n > 0);
        }
        // (ties: the smallest pair, as the list ranks them)
        let top = of.into_iter().fold(([0; 2], 0), |best, x| if x.1 > best.1 { x } else { best });
        Some((events, changed as f64 / pixels.max(1) as f64, top))
    }

    /// Of the pixels of the overview, `first` of its dates with a value (index, and whether it was already there):
    /// how many got there, how many were there, the middle date.
    fn cube_test_tally(
        &self,
        first: impl Fn(&[(usize, f32)]) -> Option<(usize, bool)>,
    ) -> Option<(u64, u64, Option<usize>)> {
        let s = self.session.as_ref()?;
        let ov = &s.s.overview;
        let (mut dates, mut already) = (Vec::new(), 0);
        for p in 0..ov.w * ov.h {
            let seen: Vec<(usize, f32)> = (0..s.info.t())
                .filter_map(|t| Some((t, ov.layer(t)?.get(p).copied().filter(|v| !v.is_nan())?)))
                .collect();
            match first(&seen) {
                Some((_, true)) => already += 1,
                Some((i, false)) => dates.push(seen[i].0),
                None => {}
            }
        }
        dates.sort_unstable();
        let middle = dates.get(dates.len().saturating_sub(1) / 2).copied();
        Some((dates.len() as u64, already, middle))
    }

    /// The first times of classes: as `class`, else (None) a change of class, for `run` dates in a row.
    fn cube_test_firsts(&self, class: Option<i32>, run: usize) -> Option<(u64, u64, Option<usize>)> {
        self.cube_test_tally(|seen| {
            let holds = |i: usize| {
                let as_long = || (i..i + run).all(|k| seen.get(k).is_some_and(|d| d.1 == seen[i].1));
                match class {
                    Some(c) => seen[i].1 == c as f32 && as_long(),
                    // (from a class that lasted as long)
                    None => {
                        let was = || (i - run..i).all(|k| seen[k].1 == seen[i - 1].1);
                        i >= run && seen[i - 1].1 != seen[i].1 && was() && as_long()
                    }
                }
            };
            (0..seen.len()).find(|&i| holds(i)).map(|i| (i, i == 0))
        })
    }

    /// The first times of values from `lo` to `hi` for `run` dates in a row.
    fn cube_test_values(&self, [lo, hi]: [f32; 2], run: usize) -> Option<(u64, u64, Option<usize>)> {
        self.cube_test_tally(|seen| {
            let inside = |d: &(usize, f32)| d.1 >= lo && d.1 <= hi;
            let i = seen.windows(run).position(|w| w.iter().all(inside))?;
            Some((i, i == 0))
        })
    }

    pub(super) fn test_cube_data(
        &mut self,
        st: &mut UiTest,
        input: &dyn Fn(usize) -> Option<String>,
        t0: Instant,
        ctx: &egui::Context,
    ) -> Option<i32> {
        let stage = st.stage;
        let fail = |what: &str| {
            println!("FAIL (stage {stage}): {what}");
            Some(1)
        };
        ctx.request_repaint();
        let mut at = AT.lock().unwrap();
        // (449 left the steps at their end)
        if at.0 < 500 {
            *at = (500, 0, 0, [0.0; 2]);
        }
        let (step, wait, expected, point) = *at;
        if wait > 0 {
            at.1 -= 1;
            return None;
        }
        if step == 500 {
            let dir = std::path::PathBuf::from(input(0)?);
            let files = (2000..2005).map(|y| dir.join(format!("v_{y}.tif")).to_string_lossy().into_owned()).collect();
            self.open_inputs(files, false, ctx);
            (self.analysis.show, self.analysis.tab, self.analysis.focus) = (true, crate::cube_view::TAB, true);
            (self.cube_view.view, self.cube_view.camera) = (View::Values, Camera::isometric());
            self.roi_edit.test_pointer = true;
            *at = (501, 8, 0, [0.0; 2]);
            return None;
        }
        // (the layout was reset: the panel shown again before the cube can settle)
        if step == 519 {
            (self.analysis.show, self.analysis.tab, self.analysis.focus) = (true, crate::cube_view::TAB, true);
            *at = (520, 8, 0, [0.0; 2]);
            return None;
        }
        if self.opening.is_some() || !self.cube_settled() {
            return None;
        }
        let point = pos2(point[0], point[1]);
        let t = self.display.t;
        match step {
            501 => {
                let (plates, slots, height, dates) = self.cube_test_plates(ctx)?;
                if !plates || slots != 25 || dates != 5 || (height - 2.0).abs() > 1e-6 {
                    return fail(&format!("5 dates: plates {plates}, {slots} slots, {dates} dates, height {height}"));
                }
                println!("    5 dates are plates: {slots} slots, height {height}");
                let (p, date) = self.cube_test_plate(ctx, t)?;
                self.roi_edit.events.extend(click(p));
                *at = (502, 6, date, [p.x, p.y]);
            }
            502 => {
                if t != expected {
                    return fail(&format!("a click on a plate: date {t}, expected {expected}"));
                }
                println!("    a click on a plate: date {}", t + 1);
                self.roi_edit.events.extend(click(self.cube_view.seen_plates.center()));
                *at = (503, 8, expected, [0.0; 2]);
            }
            503 => {
                let (plates, slots, height, _) = self.cube_test_plates(ctx)?;
                if plates || slots != 5 || (height - 0.7).abs() > 1e-6 || t != expected {
                    return fail(&format!("\"Plates\" off: {plates}, {slots} slots, height {height}"));
                }
                self.roi_edit.events.extend(click(self.cube_view.seen_plates.center()));
                *at = (504, 8, expected, [0.0; 2]);
            }
            504 => {
                let (plates, slots, ..) = self.cube_test_plates(ctx)?;
                if !plates || slots != 25 {
                    return fail(&format!("\"Plates\" on again: {plates}, {slots} slots"));
                }
                println!("    \"Plates\" off and on: 5 slots and 25");
                self.cube_view.place.handles = true;
                *at = (505, 8, 0, [0.0; 2]);
            }
            // the top face's handle down to the bottom: the lowest plate stays
            505 => {
                let (p, per) = self.cube_test_handle(ctx, 2, true)?;
                let to = p - per * 40.0;
                self.roi_edit.events.extend(vec![Event::PointerMoved(p), press(p, true)]);
                *at = (506, 2, 0, [to.x, to.y]);
            }
            506 => {
                self.roi_edit.events.extend(vec![Event::PointerMoved(point)]);
                *at = (507, 3, 0, [point.x, point.y]);
            }
            507 => {
                self.roi_edit.events.extend(vec![press(point, false)]);
                *at = (508, 8, 0, [0.0; 2]);
            }
            508 => {
                let (crop, whole) = self.cube_test_crop(ctx)?;
                if (crop.lo[2], crop.hi[2], whole.hi[2]) != (0, 1, 25) {
                    return fail(&format!("the top face dragged to the bottom: {crop:?} of {whole:?}"));
                }
                // three plates, then the block: the same three dates
                self.cube_view.place.crop = Some(Crop { lo: [0, 0, 4], hi: [whole.hi[0], whole.hi[1], 20] });
                *at = (509, 8, 0, [0.0; 2]);
            }
            509 => {
                self.cube_view.plates = Some(false);
                *at = (510, 8, 0, [0.0; 2]);
            }
            510 => {
                let (crop, _) = self.cube_test_crop(ctx)?;
                if (crop.lo[2], crop.hi[2]) != (1, 4) {
                    return fail(&format!("the plates' crop in the block: {crop:?}, expected slots 1 to 4"));
                }
                println!("    cropped with plates: a date kept at least, the same dates in the block");
                self.cube_view.plates = None;
                self.cube_view.place = Default::default();
                let Some(d) = input(2) else {
                    *at = (530, 0, 0, [0.0; 2]);
                    return None;
                };
                drop(at);
                println!("[{:5.1} s] the cube's plates", t0.elapsed().as_secs_f64());
                st.stage = 451;
                st.since = Some(Instant::now());
                *AT.lock().unwrap() = (519, 8, 0, [0.0; 2]);
                self.open_inputs(vec![d], false, ctx);
                // (the panels as they come, by "Reset layout"'s keys: an earlier stage left the Analysis panel too low
                // for the list of classes)
                let keys = egui::Modifiers::COMMAND | egui::Modifiers::SHIFT;
                self.roi_edit.events.push(Event::Key {
                    key: egui::Key::R,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: keys,
                });
            }
            520 => {
                if !self.classes.on() || !self.classes.complete {
                    return None;
                }
                let seen = &self.cube_view.classes.seen;
                let values: Vec<i32> = seen.iter().map(|s| s.0).collect();
                let shares: Option<Vec<f64>> = values.iter().map(|&v| self.cube_view.classes.share(v)).collect();
                let total: f64 = shares?.iter().sum();
                if values != [3, 15, 24, 33] || (total - 1.0).abs() > 1e-9 {
                    return fail(&format!("the list of classes: {values:?}, shares adding up to {total}"));
                }
                println!("    the classes listed, their shares adding up to 100 %");
                // (the layout settled before the pointer is used)
                *at = (526, 20, 0, [0.0; 2]);
            }
            526 => {
                let p = self.cube_view.classes.seen.first()?.1.center();
                self.roi_edit.events.extend(click(p));
                *at = (521, 10, 0, [0.0; 2]);
            }
            521 => {
                if self.classes.find(3).is_none_or(|c| c.visible) {
                    return fail("the box of class 3 clicked in the cube: still shown");
                }
                // the map too: a pixel of class 3 is the background
                self.display.mode = Mode::Value;
                self.test_fit();
                let (x, y) = self.test_class_pixel(3)?;
                let colour = self.test_map_pixel(x, y)?;
                let bg = crate::theme::map_background().map(|v| (v * 255.0).round() as u8);
                if colour != [bg[0], bg[1], bg[2]] {
                    return fail(&format!("class 3 hidden in the cube: {colour:?} on the map at {x},{y}"));
                }
                println!("    class 3 hidden from the cube's list: hidden on the map");
                let name = self.cube_view.classes.seen.iter().find(|s| s.0 == 15)?.2.center();
                self.roi_edit.events.extend(click(name));
                *at = (522, 10, 0, [0.0; 2]);
            }
            522 | 523 => {
                let shown: Vec<i32> = self.classes.list.iter().filter(|c| c.visible).map(|c| c.value).collect();
                let want: &[i32] = if step == 522 { &[15] } else { &[3, 15, 24, 33] };
                if shown != want {
                    return fail(&format!("the name of class 15 clicked: {shown:?} shown, expected {want:?}"));
                }
                let name = self.cube_view.classes.seen.iter().find(|s| s.0 == 15)?.2.center();
                if step == 522 {
                    // (egui would take two quick clicks for a double one: the same either way)
                    self.roi_edit.events.extend(click(name));
                    *at = (523, 10, 0, [0.0; 2]);
                } else {
                    println!("    a name clicked: that class alone, and again: all");
                    self.roi_edit.events.extend(click(self.cube_view.classes.seen.first()?.1.center()));
                    *at = (524, 10, 0, [0.0; 2]);
                }
            }
            524 => {
                self.roi_edit.events.extend(click(self.cube_view.classes.seen_all?.center()));
                *at = (525, 10, 0, [0.0; 2]);
            }
            525 => {
                if self.classes.list.iter().any(|c| !c.visible) {
                    return fail("\"All\": a class is still hidden");
                }
                drop(at);
                println!("[{:5.1} s] the cube's plates and classes", t0.elapsed().as_secs_f64());
                st.stage = 452;
                st.since = Some(Instant::now());
                (self.cube_view.view, self.cube_view.since_first) = (View::Change, false);
                *AT.lock().unwrap() = (540, 8, 0, [0.0; 2]);
            }
            // stage 452: the changes of class, counted here from the overview too
            540 => {
                let (events, share, top) = self.cube_test_changes([-1; 2])?;
                let (got_share, got) = self.cube_view.classes.changes_of([-1; 2])?;
                if events == 0 || got != events || (got_share - share).abs() > 1e-9 {
                    return fail(&format!("the changes: {got} ({got_share}), counted {events} ({share})"));
                }
                println!("    {events} changes of class, {:.1} % of the pixels", share * 100.0);
                self.roi_edit.events.extend(click(self.cube_view.seen_pair[2].center()));
                *at = (541, 10, top.1 as usize, [top.0[0] as f32, top.0[1] as f32]);
            }
            541 => {
                let pair = [point.x as i32, point.y as i32];
                if self.cube_view.pair != pair {
                    return fail(&format!("the first change suggested: {:?}, expected {pair:?}", self.cube_view.pair));
                }
                let (events, share, _) = self.cube_test_changes(pair)?;
                let (got_share, got) = self.cube_view.classes.changes_of(pair)?;
                if got != events || events != expected as u64 || (got_share - share).abs() > 1e-9 {
                    return fail(&format!("{pair:?}: {got} ({got_share}), counted {events} ({share})"));
                }
                println!("    From {} To {} suggested: {events} changes, {:.1} %", pair[0], pair[1], share * 100.0);
                self.cube_view.pair = [-1; 2];
                *at = (542, 8, 0, [0.0; 2]);
            }
            542 => {
                let bars = self.cube_view.seen_areas;
                if !bars.is_positive() {
                    return fail("no area chart beside the block");
                }
                self.roi_edit.events.extend(click(pos2(bars.center().x, bars.bottom() - 2.0)));
                *at = (544, 8, 0, [0.0; 2]);
            }
            544 => {
                // (the bottom clicked: one end of the series; then the top, the other)
                let last = self.session.as_ref()?.info.t() - 1;
                if t != 0 && t != last {
                    return fail(&format!("a click at an end of the area chart: date {t} of {last}"));
                }
                let bars = self.cube_view.seen_areas;
                self.roi_edit.events.extend(click(pos2(bars.center().x, bars.top() + 2.0)));
                *at = (545, 8, last - t, [0.0; 2]);
            }
            545 => {
                if t != expected {
                    return fail(&format!("a click at the other end of the area chart: date {t}, expected {expected}"));
                }
                println!("    the ends of the area chart clicked: the first date and the last");
                // (from above: the changes are few, and thin)
                self.cube_view.camera = Camera::top();
                *at = (546, 8, 0, [0.0; 2]);
            }
            546 => {
                let rect = self.cube_view.seen_canvas;
                let found = (1..80).flat_map(|i| (1..80).map(move |j| (i, j))).find_map(|(i, j)| {
                    let p = rect.min + egui::vec2(rect.width() * i as f32 / 80.0, rect.height() * j as f32 / 80.0);
                    let (_, _, lines) = self.cube_test_voxel(ctx, p)?;
                    lines.iter().any(|l| l.contains(" -> ")).then_some(lines)
                });
                let Some(lines) = found else { return fail("no voxel of a change on the block") };
                if !lines.iter().any(|l| l.starts_with("since ") && l.contains("before: ")) {
                    return fail(&format!("the tooltip of a change: {lines:?}"));
                }
                println!("    the tooltip of a change: {}", lines.join(" | "));
                *at = (550, 8, 0, [0.0; 2]);
            }
            // stage 453: "First time only", of the changes and of a class
            550 => {
                drop(at);
                println!("[{:5.1} s] the cube's changes of class", t0.elapsed().as_secs_f64());
                st.stage = 453;
                st.since = Some(Instant::now());
                self.cube_view.first = true;
                *AT.lock().unwrap() = (551, 8, 0, [0.0; 2]);
            }
            551 => {
                let got = self.cube_test_first(ctx)?;
                let want = self.cube_test_firsts(None, 1)?;
                if got != want || got.0 == 0 {
                    return fail(&format!("the first changes: {got:?}, counted {want:?}"));
                }
                println!("    the first change of each pixel: {} pixels, middle date {:?}", got.0, got.2);
                let rect = self.cube_view.seen_canvas;
                let found = (1..80).flat_map(|i| (1..80).map(move |j| (i, j))).find_map(|(i, j)| {
                    let p = rect.min + egui::vec2(rect.width() * i as f32 / 80.0, rect.height() * j as f32 / 80.0);
                    let (_, _, lines) = self.cube_test_voxel(ctx, p)?;
                    lines.iter().any(|l| l == "first time").then_some(lines)
                });
                let Some(lines) = found else { return fail("no voxel of a first time on the block") };
                println!("    its tooltip: {}", lines.join(" | "));
                self.cube_view.view = View::Values;
                *at = (552, 8, 0, [0.0; 2]);
            }
            552 => {
                // every class shown: nothing to ask for
                if self.cube_test_first(ctx).is_some() || self.cube_view.seen_first == egui::Rect::NOTHING {
                    return fail("\"First time only\" with every class shown");
                }
                for value in [3, 24, 33] {
                    self.classes.set_visible(value, false);
                }
                *at = (553, 10, 0, [0.0; 2]);
            }
            553 => {
                let got = self.cube_test_first(ctx)?;
                let want = self.cube_test_firsts(Some(15), 1)?;
                if got != want || got.0 == 0 {
                    return fail(&format!("the first time as class 15: {got:?}, counted {want:?}"));
                }
                println!("    class 15: {} pixels got there, {} were there", got.0, got.1);
                self.roi_edit.events.extend(click(self.cube_view.seen_first.center()));
                *at = (554, 10, 0, [0.0; 2]);
            }
            554 => {
                if self.cube_view.first || self.cube_test_first(ctx).is_some() {
                    return fail("the box \"First time only\" clicked: still on");
                }
                for value in [3, 24, 33] {
                    self.classes.set_visible(value, true);
                }
                // the changes again, two dates in a row and then more than D's last class has
                (self.cube_view.view, self.cube_view.first) = (View::Change, true);
                self.cube_view.runs = [Some(2); 7];
                *at = (555, 10, 0, [0.0; 2]);
            }
            555 | 556 => {
                let run = if step == 555 { 2 } else { 5 };
                let got = self.cube_test_first(ctx)?;
                let want = self.cube_test_firsts(None, run)?;
                // (D's change is at its fifth date of eight: four dates in the new class)
                if got != want || (got.0 == 0) != (run > 4) {
                    return fail(&format!("{run} dates in a row: {got:?}, counted {want:?}"));
                }
                println!("    {run} dates in a row: {} pixels got there", got.0);
                if step == 555 {
                    self.cube_view.runs = [Some(5); 7];
                    *at = (556, 10, 0, [0.0; 2]);
                } else {
                    // B's values, with a filter
                    self.cube_view.runs = [None; 7];
                    (self.cube_view.view, self.cube_view.first) = (View::Values, false);
                    let dir = std::path::PathBuf::from(input(0)?);
                    let files =
                        (2000..2005).map(|y| dir.join(format!("v_{y}.tif")).to_string_lossy().into_owned()).collect();
                    drop(at);
                    self.open_inputs(files, false, ctx);
                    *AT.lock().unwrap() = (557, 20, 0, [0.0; 2]);
                }
            }
            557 => {
                // (the filter: the upper half of the values of the overview)
                let ov = &self.session.as_ref()?.s.overview;
                let mut all: Vec<f32> = (0..ov.t).filter_map(|t| ov.layer(t)).flatten().copied().collect();
                all.retain(|v| !v.is_nan());
                all.sort_by(f32::total_cmp);
                let (middle, most) = (*all.get(all.len() / 2)?, *all.last()?);
                self.display.highlight = Some((Mode::Value, middle, most));
                *at = (558, 10, 0, [0.0; 2]);
            }
            558 => {
                if !self.cube_view.seen_first.is_positive() || self.cube_test_first(ctx).is_some() {
                    return fail("\"First time only\" of values before its box is clicked");
                }
                self.roi_edit.events.extend(click(self.cube_view.seen_first.center()));
                *at = (559, 10, 0, [0.0; 2]);
            }
            559 | 560 => {
                // two dates in a row of values unless asked otherwise
                let run = if step == 559 { 2 } else { 1 };
                let got = self.cube_test_first(ctx)?;
                let (_, lo, hi) = self.display.highlight?;
                let want = self.cube_test_values([lo, hi], run)?;
                if !self.cube_view.first || got != want || got.0 + got.1 == 0 {
                    return fail(&format!("values, {run} in a row: {got:?}, counted {want:?}"));
                }
                println!("    values, {run} in a row: {} pixels got there, {} were there", got.0, got.1);
                if step == 559 {
                    self.cube_view.runs = [Some(1); 7];
                    *at = (560, 10, 0, [0.0; 2]);
                } else {
                    (self.cube_view.first, self.cube_view.runs) = (false, [None; 7]);
                    self.display.highlight = None;
                    *at = (570, 0, 0, [0.0; 2]);
                }
            }
            _ => {
                drop(at);
                self.cube_view.place = Default::default();
                self.cube_view.plates = None;
                self.analysis.show = false;
                self.roi_edit.test_pointer = false;
                self.map.dirty = true;
                println!("[{:5.1} s] the cube's first times", t0.elapsed().as_secs_f64());
                st.stage = 299;
            }
        }
        None
    }
}
