//! Where the 3D cube looks (a child of cube_view.rs). The block cropped to a box of columns, rows and slots, by a
//! handle on each face, by the ROI or from a voxel's menu; the box then fills the room (Fill), and it can be the
//! map's ROI. The pins marked on the block.
//!
//! The box is in the overview's voxels. While a handle is dragged, what is costly or would move under the pointer
//! (the scale of Fill, the samples of the numbers) follows the box as it was when the drag began.

use std::time::Instant;

use egui::{Color32, CursorIcon, PointerButton, Pos2, Rect, Response, Stroke, Ui, Vec2, pos2, vec2};
use janus_cube::CubeInfo;
use janus_cube::multidim::format_g;
use janus_gpu::cube3d::{self, Crop, Projection};

use super::{NORMALS, Scene};
use crate::app::State;
use crate::map::body_font;
use crate::theme;

/// How near a handle or a pin the pointer takes it, points.
const GRAB: f32 = 10.0;
/// A handle is not shown where its axis points this much at the viewer (the cosine): it would not move with the
/// pointer.
const END_ON: f32 = 0.95;

/// The box asked for and what goes with it.
pub struct Place {
    /// None: the whole block. Its ends may pass the data's (the command line's)
    pub crop: Option<Crop>,
    /// the handles are shown
    pub handles: bool,
    /// the cropped box scaled to fill the room
    pub fill: bool,
    /// --analysis cube:roi: crop to the ROI once there is one
    pub wants_roi: bool,
    /// the image and the length of the series the box is of
    of: Option<u64>,
    /// the box as it was when no handle was being dragged
    still: Option<Crop>,
    /// the date of each slot of the block the box is in (None: the block in one piece)
    axis: Option<Vec<Option<usize>>>,
    drag: Option<Drag>,
    menu: Option<Menu>,
    /// where the buttons and the menu's pin entry were drawn last (the self-test's pointer)
    pub seen_whole: Rect,
    pub seen_from_roi: Rect,
    pub seen_to_roi: Rect,
    pub seen_pin: Rect,
}

impl Default for Place {
    fn default() -> Self {
        Place {
            crop: None,
            handles: false,
            fill: true,
            wants_roi: false,
            of: None,
            still: None,
            axis: None,
            drag: None,
            menu: None,
            seen_whole: Rect::NOTHING,
            seen_from_roi: Rect::NOTHING,
            seen_to_roi: Rect::NOTHING,
            seen_pin: Rect::NOTHING,
        }
    }
}

/// A handle being dragged: the voxel its face was at, where the pointer took it, and the points a voxel of its axis
/// takes on the screen.
#[derive(Clone, Copy)]
struct Drag {
    axis: usize,
    high: bool,
    start: u32,
    from: Pos2,
    per: Vec2,
}

/// The voxel (or the pin's marker) the menu is of.
#[derive(Clone, Copy)]
struct Menu {
    voxel: Option<Voxel>,
    pin: Option<u32>,
}

#[derive(Clone, Copy)]
struct Voxel {
    /// the image's pixel
    at: (usize, usize),
    slot: usize,
    date: usize,
}

/// A face's handle.
#[derive(Clone, Copy)]
pub struct Handle {
    pub axis: usize,
    /// the face at the box's upper end of the axis
    pub high: bool,
    pub pos: Pos2,
    /// its face is turned to the viewer
    front: bool,
    /// points a voxel along the axis takes
    pub per: Vec2,
}

/// The box shown, of the whole `voxels`, and what follows it when no handle is dragged.
#[derive(Clone, Copy)]
pub struct Shown {
    /// the box drawn
    pub crop: Crop,
    /// the box as it was before a drag under way
    pub still: Crop,
    /// `still` scaled to fill the room (Fill, and it is not the whole)
    pub frame: Option<Crop>,
}

impl Shown {
    /// The columns and rows (from, from, to, to) the numbers are of, where they are not the whole image's.
    pub fn area(&self, voxels: [u32; 3]) -> Option<[usize; 4]> {
        let c = &self.still;
        (c.lo[0] > 0 || c.lo[1] > 0 || c.hi[0] < voxels[0] || c.hi[1] < voxels[1])
            .then(|| [c.lo[0], c.lo[1], c.hi[0], c.hi[1]].map(|v| v as usize))
    }
}

impl Place {
    /// The box for data of `voxels`, put back whole when the image or the series' length is another. `axis`: the
    /// date of each slot; `solid`: the block's in one piece, which the command line's crop is in. Parting the dates
    /// into plates or joining them, the box keeps its dates; it always has one.
    pub fn shown(
        &mut self,
        info: &CubeInfo,
        voxels: [u32; 3],
        axis: &[Option<usize>],
        solid: &[Option<usize>],
    ) -> Shown {
        let key = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (info.width, info.height, info.t(), info.geo_transform.map(|g| g.map(f64::to_bits))).hash(&mut h);
            h.finish()
        };
        if self.of.is_some_and(|of| of != key) {
            (self.crop, self.still, self.drag, self.menu, self.axis) = (None, None, None, None, None);
        }
        self.of = Some(key);
        let old = self.axis.as_deref().unwrap_or(solid);
        if old != axis {
            self.crop = self.crop.map(|c| moved(c, old, axis));
            (self.still, self.drag, self.menu) = (None, None, None);
        }
        self.axis = Some(axis.to_vec());
        let whole = Crop::whole(voxels);
        let crop = self.crop.map_or(whole, |c| with_a_date(c.clamped(voxels), axis));
        if self.drag.is_none() {
            self.still = Some(crop);
        }
        let still = self.still.map_or(crop, |c| c.clamped(voxels));
        Shown { crop, still, frame: (self.fill && still != whole).then_some(still) }
    }

    pub fn dragging(&self) -> bool {
        self.drag.is_some()
    }

    /// The box put in another data's voxels (the overview's or a window's): what was of the old ones goes.
    pub fn replaced(&mut self, crop: Option<Crop>) {
        (self.crop, self.still, self.drag, self.menu) = (crop, None, None, None);
    }

    /// --analysis cube: `crop=X0:X1:Y0:Y1[:T0:T1]`, overview voxels from 1, both ends shown.
    pub fn parse(value: &str) -> Option<Crop> {
        let n: Vec<u32> =
            value.split(':').map(|v| v.trim().parse::<u32>().ok().filter(|&v| v > 0)).collect::<Option<_>>()?;
        if !matches!(n.len(), 4 | 6) || n.chunks(2).any(|p| p[1] < p[0]) {
            return None;
        }
        let (t0, t1) = if n.len() == 6 { (n[4] - 1, n[5]) } else { (0, u32::MAX) };
        Some(Crop { lo: [n[0] - 1, n[2] - 1, t0], hi: [n[1], n[3], t1] })
    }
}

/// Where the block's columns and rows are on the image: the pixels they cover and the voxels across them. Every
/// conversion between a voxel and a pixel of the image goes through it.
#[derive(Clone, Copy, Debug)]
pub struct Grid {
    /// the image's pixels covered: x, y, columns, rows (the whole image, or the detail's window)
    pub window: [usize; 4],
    pub voxels: [u32; 2],
}

impl Grid {
    /// The whole of an image `width` x `height` in `voxels` columns and rows.
    pub fn whole(width: usize, height: usize, voxels: [u32; 2]) -> Grid {
        Grid { window: [0, 0, width, height], voxels }
    }

    /// The pixel in the middle of voxel (x, y).
    pub fn pixel(&self, x: usize, y: usize) -> (usize, usize) {
        let at = |v: usize, a: usize| {
            self.window[a] + ((v as f64 + 0.5) * self.window[a + 2] as f64 / f64::from(self.voxels[a].max(1))) as usize
        };
        (at(x, 0), at(y, 1))
    }

    /// The voxel of pixel (x, y); None outside the window.
    pub fn voxel(&self, x: usize, y: usize) -> Option<[u32; 2]> {
        let at = |p: usize, a: usize| {
            let p = p.checked_sub(self.window[a]).filter(|&p| p < self.window[a + 2])?;
            Some((p as u64 * u64::from(self.voxels[a]) / self.window[a + 2] as u64) as u32)
        };
        Some([at(x, 0)?, at(y, 1)?])
    }

    /// A point of the image (pixels) in voxels, also outside them.
    pub fn point(&self, p: [f64; 2]) -> [f32; 2] {
        std::array::from_fn(|a| {
            let k = f64::from(self.voxels[a]) / self.window[a + 2].max(1) as f64;
            ((p[a] - self.window[a] as f64) * k) as f32
        })
    }

    /// The image's pixels (x0, y0, x1, y1) of the box's columns and rows: those whose voxel is in it (a pixel `x`
    /// of the window is in column `x * columns / width`, as the series of a pixel is read).
    pub fn pixels_of(&self, crop: &Crop) -> [i64; 4] {
        let at = |v: u32, a: usize| {
            let within = (u64::from(v) * self.window[a + 2] as u64).div_ceil(u64::from(self.voxels[a].max(1)));
            (self.window[a] as u64 + within) as i64
        };
        [at(crop.lo[0], 0), at(crop.lo[1], 1), at(crop.hi[0], 0), at(crop.hi[1], 1)]
    }

    /// The box of the columns and rows that have a pixel of the image's rectangle (what is outside the window: its
    /// nearest), all the slots of `crop`.
    pub fn crop_of(&self, [x0, y0, x1, y1]: [usize; 4], crop: Crop) -> Crop {
        let ends = |from: usize, to: usize, a: usize| {
            let (at, n) = (self.window[a], self.window[a + 2].max(1));
            let from = from.saturating_sub(at).min(n - 1);
            let last = to.saturating_sub(at).clamp(from + 1, n) - 1;
            let voxel = |p: usize| (p as u64 * u64::from(self.voxels[a]) / n as u64) as u32;
            (voxel(from), voxel(last) + 1)
        };
        let ((a, b), (c, d)) = (ends(x0, x1, 0), ends(y0, y1, 1));
        Crop { lo: [a, c, crop.lo[2]], hi: [b, d, crop.hi[2]] }
    }
}

/// The box with the face of `drag` where the pointer at `p` takes it: at least a voxel stays, and along the slots
/// (`axis`: their dates) a date.
fn dragged(mut crop: Crop, drag: &Drag, p: Pos2, voxels: [u32; 3], axis: &[Option<usize>]) -> Crop {
    let a = drag.axis;
    let by = (p - drag.from).dot(drag.per) / drag.per.length_sq().max(1e-12);
    let to = (drag.start as f32 + by).round().max(0.0) as u32;
    let dated = |k: &u32| axis.get(*k as usize).is_some_and(Option::is_some);
    if drag.high {
        let least = (crop.lo[a]..crop.hi[a]).find(dated).filter(|_| a == 2).unwrap_or(crop.lo[a]);
        crop.hi[a] = to.clamp(least + 1, voxels[a]);
    } else {
        let most = (crop.lo[a]..crop.hi[a]).rev().find(dated).filter(|_| a == 2).unwrap_or(crop.hi[a] - 1);
        crop.lo[a] = to.min(most);
    }
    crop
}

/// A box of the block whose slots are `old` in the block whose slots are `new`: the same columns, rows and dates.
fn moved(crop: Crop, old: &[Option<usize>], new: &[Option<usize>]) -> Crop {
    let [lo, hi] = [crop.lo[2] as usize, (crop.hi[2] as usize).min(old.len())];
    let dates = || old.get(lo..hi).unwrap_or_default().iter().flatten().copied();
    let slot = |date: usize| new.iter().position(|&d| d == Some(date));
    // (an end at the block's stays there)
    let bottom = if lo == 0 { Some(0) } else { dates().next().and_then(slot) };
    let top = if hi == old.len() { Some(new.len()) } else { dates().next_back().and_then(slot).map(|k| k + 1) };
    let (bottom, top) = bottom.zip(top).unwrap_or((0, new.len()));
    Crop { lo: [crop.lo[0], crop.lo[1], bottom as u32], hi: [crop.hi[0], crop.hi[1], top as u32] }
}

/// The box with a date in it: one whose slots are all between dates takes the nearest.
fn with_a_date(mut crop: Crop, axis: &[Option<usize>]) -> Crop {
    let (lo, hi) = (crop.lo[2] as usize, crop.hi[2] as usize);
    let dated = |k: &usize| axis.get(*k).is_some_and(Option::is_some);
    if (lo..hi).any(|k| dated(&k)) {
        return crop;
    }
    let below = (0..lo).rev().find(dated);
    let above = (hi..axis.len()).find(dated);
    match (below, above) {
        (Some(b), Some(a)) if a + 1 - hi < lo - b => crop.hi[2] = a as u32 + 1,
        (Some(b), _) => crop.lo[2] = b as u32,
        (None, Some(a)) => crop.hi[2] = a as u32 + 1,
        (None, None) => {}
    }
    crop
}

/// Where a point in voxels falls on the screen, the picture of `projection` in `rect`.
pub fn screen(projection: &Projection, rect: Rect) -> impl Fn([f32; 3]) -> Pos2 + '_ {
    let k = vec2(projection.image[0] / rect.width().max(1.0), projection.image[1] / rect.height().max(1.0));
    move |v| {
        let p = projection.project(v);
        pos2(rect.min.x + p[0] / k.x, rect.min.y + p[1] / k.y)
    }
}

/// Whether face `f` of a box (NORMALS' order) is turned to the viewer.
fn faces_viewer(f: usize, forward: [f32; 3]) -> bool {
    let n = NORMALS[f];
    n[0] * forward[0] + n[1] * forward[1] + n[2] * forward[2] < -1e-4
}

/// Whether face `f` is turned away from the viewer.
fn faces_away(f: usize, forward: [f32; 3]) -> bool {
    let n = NORMALS[f];
    n[0] * forward[0] + n[1] * forward[1] + n[2] * forward[2] > 1e-4
}

/// The handles of the box, those on faces turned to the viewer first.
pub fn handles(projection: &Projection, crop: &Crop, rect: Rect) -> Vec<Handle> {
    let at = screen(projection, rect);
    let (_, _, forward) = projection.camera.basis();
    let mid: [f32; 3] = std::array::from_fn(|a| (crop.lo[a] + crop.hi[a]) as f32 / 2.0);
    let mut out = Vec::new();
    for axis in (0..3).filter(|&a| forward[a].abs() <= END_ON) {
        for high in [false, true] {
            let mut v = mid;
            v[axis] = if high { crop.hi[axis] } else { crop.lo[axis] } as f32;
            let pos = at(v);
            v[axis] += 1.0;
            // (the faces across y: north is the low end)
            let face = 2 * axis + usize::from(high);
            // (a face seen edge on, as the sides from above, is behind nothing)
            let front = !faces_away(face, forward);
            out.push(Handle { axis, high, pos, front, per: at(v) - pos });
        }
    }
    out.sort_by_key(|h| !h.front);
    out
}

/// The handle the pointer at `p` takes.
fn taken(handles: &[Handle], p: Pos2) -> Option<Handle> {
    handles.iter().find(|h| (h.pos - p).length() <= GRAB).copied()
}

/// A handle: `hot` under the pointer or dragged.
fn draw_handle(painter: &egui::Painter, h: &Handle, hot: bool) {
    let r = if hot { 7.0 } else { 5.0 };
    let shade = if h.front || hot { 1.0 } else { 0.45 };
    painter.circle_filled(h.pos, r + 2.0, Color32::from_black_alpha(190).gamma_multiply(shade));
    painter.circle_filled(h.pos, r + 0.5, Color32::WHITE.gamma_multiply(shade));
    painter.circle_filled(h.pos, r - 1.5, theme::accent().gamma_multiply(shade));
}

/// A pin on the block: its marker on the top face, and its lines down the side faces it is on.
pub struct PinMark {
    pub id: u32,
    color: Color32,
    /// where its column leaves the top face (None: the top is not seen)
    pub top: Option<Pos2>,
    sides: Vec<[Pos2; 2]>,
}

/// The marks of pins at voxel columns and rows, on the box as drawn (`top`: the slot under which it ends).
pub fn pin_marks(
    pins: impl Iterator<Item = (u32, [u32; 2], Color32)>,
    crop: &Crop,
    top: u32,
    projection: &Projection,
    rect: Rect,
) -> Vec<PinMark> {
    let at = screen(projection, rect);
    let (_, _, forward) = projection.camera.basis();
    let (lo, hi) = (crop.lo, crop.hi);
    pins.filter(|(_, [x, y], _)| *x >= lo[0] && *x < hi[0] && *y >= lo[1] && *y < hi[1])
        .map(|(id, [x, y], color)| {
            let (cx, cy) = (x as f32 + 0.5, y as f32 + 0.5);
            let mut sides = Vec::new();
            let on = [
                (x == lo[0], 0, [lo[0] as f32, cy]),
                (x + 1 == hi[0], 1, [hi[0] as f32, cy]),
                (y == lo[1], 2, [cx, lo[1] as f32]),
                (y + 1 == hi[1], 3, [cx, hi[1] as f32]),
            ];
            for (on, face, [px, py]) in on {
                if on && faces_viewer(face, forward) {
                    sides.push([at([px, py, lo[2] as f32]), at([px, py, top as f32])]);
                }
            }
            let top = faces_viewer(5, forward).then(|| at([cx, cy, top as f32]));
            PinMark { id, color, top, sides }
        })
        .collect()
}

/// The pins as the map draws them, a little smaller.
pub fn draw_pins(painter: &egui::Painter, marks: &[PinMark]) {
    let font = body_font(painter);
    for m in marks {
        for &s in &m.sides {
            painter.line_segment(s, Stroke::new(4.0, Color32::from_black_alpha(220)));
            painter.line_segment(s, Stroke::new(2.0, m.color));
        }
    }
    for m in marks {
        let Some(c) = m.top else { continue };
        painter.circle_stroke(c, 6.5, Stroke::new(2.5, Color32::from_black_alpha(220)));
        painter.circle_filled(c, 5.0, m.color);
        painter.circle_stroke(c, 5.0, Stroke::new(1.5, Color32::WHITE));
        let galley = painter.layout_no_wrap(m.id.to_string(), font.clone(), m.color);
        let tp = c + vec2(9.0, -galley.size().y - 2.0);
        let back = Rect::from_min_size(tp, galley.size()).expand2(vec2(3.0, 1.0));
        painter.rect_filled(back, 3.0, Color32::from_black_alpha(190));
        painter.galley(tp, galley, m.color);
    }
}

/// What a handle's face is and where it is: its column or row (the image's, with the map's coordinate) or its date.
fn side_text(scene: &Scene, crop: &Crop, h: &Handle) -> String {
    let info = &scene.info;
    if h.axis == 2 {
        let end = if h.high { crop.hi[2] - 1 } else { crop.lo[2] } as usize;
        // (the nearest slot with a date in the box: a break of a spectrum has none, nor the space between plates)
        let within = crop.lo[2] as usize..(crop.hi[2] as usize).min(scene.axis.len());
        let date = within.filter_map(|k| scene.axis[k].map(|d| (k.abs_diff(end), d))).min();
        let what = date.map_or_else(String::new, |(_, d)| {
            if info.spectral { format!("{:.1} nm", info.layers[d].time) } else { info.layers[d].label.clone() }
        });
        return format!("{}: {what}", if h.high { "Top" } else { "Bottom" });
    }
    let pixels = scene.grid.pixels_of(crop);
    let edge = pixels[usize::from(h.high) * 2 + h.axis];
    let (name, unit) = match (h.axis, h.high) {
        (0, false) => (if scene.north { "West" } else { "First column" }, "col"),
        (0, true) => (if scene.north { "East" } else { "Last column" }, "col"),
        (_, false) => (if scene.north { "North" } else { "First row" }, "row"),
        (_, true) => (if scene.north { "South" } else { "Last row" }, "row"),
    };
    let mut text = format!("{name}: {unit} {}", if h.high { edge - 1 } else { edge });
    if let Some(g) = info.geo_transform.filter(|g| g[2] == 0.0 && g[4] == 0.0) {
        let (axis, v) = if h.axis == 0 { ("x", g[0] + g[1] * edge as f64) } else { ("y", g[3] + g[5] * edge as f64) };
        text += &format!(", edge at {axis} {}", format_g(v, 8));
    }
    text
}

impl State {
    /// The crop's controls, among what is shown.
    pub(super) fn cube_place_controls(&mut self, ui: &mut Ui, scene: &Scene) {
        let cropped = scene.place.crop != Crop::whole(scene.voxels);
        let full = self.cube_full_on();
        let place = &mut self.cube_view.place;
        let what = if scene.info.spectral || scene.info.stack { "bands" } else { "dates" };
        ui.toggle_value(&mut place.handles, "Crop").on_hover_text(format!(
            "A handle on each face of the block: drag it to leave out columns, rows or {what}.\n\
             The crop stays when the handles are hidden. A right click on a voxel crops from it too."
        ));
        if !place.handles && !cropped && !full {
            return;
        }
        // (with a window at full resolution the block is not the whole image even uncropped)
        let window = scene.source != 0;
        let whole = ui.add_enabled(cropped || full, egui::Button::new("Whole")).on_hover_text("The whole block again");
        place.seen_whole = whole.rect;
        let whole = whole.clicked();
        ui.add_enabled(cropped, egui::Checkbox::new(&mut place.fill, "Fill")).on_hover_text(
            "The cropped box drawn as a block of its own, filling the room; else in its place in the whole",
        );
        if full || scene.place.area(scene.voxels).is_some() {
            self.cube_full_controls(ui, scene.grid.pixels_of(&scene.place.still));
        }
        if whole {
            self.cube_full_off();
            self.cube_view.place.crop = None;
        }

        let no_ground = self.map_view_mode().then_some("The map is in a vector layer's CRS: it takes no ROI");
        let roi = self.series.roi_rect;
        let why = no_ground.or_else(|| roi.is_none().then_some("No ROI: Shift + drag on the map draws one"));
        let from = ui
            .add_enabled(why.is_none(), egui::Button::new("From ROI"))
            .on_hover_text("Crop the columns and rows to the ROI's bounding box")
            .on_disabled_hover_text(why.unwrap_or_default());
        self.cube_view.place.seen_from_roi = from.rect;
        if from.clicked()
            && let Some(r) = roi
        {
            // (the ROI may pass a window: from the overview)
            self.cube_full_off();
            if let Some(s) = &self.session {
                let voxels = [s.s.overview.w as u32, s.s.overview.h as u32];
                let grid = Grid::whole(scene.info.width, scene.info.height, voxels);
                self.cube_view.place.crop = Some(grid.crop_of(r, scene.place.crop));
            }
        }
        let ground = window || scene.place.area(scene.voxels).is_some();
        let why = no_ground.or_else(|| (!ground).then_some("The box takes every column and row of the image"));
        let to = ui
            .add_enabled(why.is_none(), egui::Button::new("To ROI"))
            .on_hover_text(
                "The map's ROI made of the box's columns and rows (the ground only: the ROI keeps every date).\n\
                 Later changes of either do not change the other.",
            )
            .on_disabled_hover_text(why.unwrap_or_default());
        self.cube_view.place.seen_to_roi = to.rect;
        if to.clicked() {
            self.set_roi_rect(scene.grid.pixels_of(&scene.place.crop));
        }
    }

    /// A handle taken and dragged. Whether the pointer is a handle's: then it neither turns the block, moves the
    /// date nor picks a voxel. `label`: the date's grip, which comes first.
    pub(super) fn cube_handle_input(
        &mut self,
        ui: &Ui,
        resp: &Response,
        scene: &Scene,
        projection: &Projection,
        rect: Rect,
        label: Option<Rect>,
    ) -> bool {
        let place = &mut self.cube_view.place;
        if !place.handles {
            place.drag = None;
            return false;
        }
        let shift = ui.input(|i| i.modifiers.shift);
        let handles = handles(projection, &scene.place.crop, rect);
        let on = |p: Pos2| taken(&handles, p).filter(|_| !label.is_some_and(|l| l.expand(3.0).contains(p)));
        if resp.drag_started_by(PointerButton::Primary)
            && !shift
            && let Some(from) = ui.input(|i| i.pointer.press_origin())
            && let Some(h) = on(from)
        {
            let c = &scene.place.crop;
            let start = if h.high { c.hi[h.axis] } else { c.lo[h.axis] };
            place.drag = Some(Drag { axis: h.axis, high: h.high, start, from, per: h.per });
        }
        if let Some(drag) = place.drag {
            if let Some(p) = resp.interact_pointer_pos() {
                let next = dragged(scene.place.crop, &drag, p, scene.voxels, &scene.axis);
                if next != scene.place.crop {
                    place.crop = (next != Crop::whole(scene.voxels)).then_some(next);
                    self.cube_view.moved = Some(Instant::now());
                    ui.ctx().request_repaint();
                }
            }
            if !resp.dragged() {
                place.drag = None;
                ui.ctx().request_repaint();
            }
            return true;
        }
        resp.interact_pointer_pos().or_else(|| resp.hover_pos()).is_some_and(|p| on(p).is_some())
    }

    /// The handles over the picture, with what the one under the pointer or dragged is. Whether one is.
    pub(super) fn cube_handles(
        &mut self,
        ui: &Ui,
        resp: &Response,
        scene: &Scene,
        projection: &Projection,
        painter: &egui::Painter,
        rect: Rect,
    ) -> bool {
        let place = &self.cube_view.place;
        if !place.handles {
            return false;
        }
        let handles = handles(projection, &scene.place.crop, rect);
        let hot = match place.drag {
            Some(d) => handles.iter().find(|h| h.axis == d.axis && h.high == d.high).copied(),
            None => resp.hover_pos().filter(|_| !resp.dragged()).and_then(|p| taken(&handles, p)),
        };
        // (the ones turned away under the others)
        for h in handles.iter().rev() {
            draw_handle(painter, h, hot.is_some_and(|o| o.axis == h.axis && o.high == h.high));
        }
        let Some(h) = hot else { return false };
        ui.ctx().set_cursor_icon(if h.per.x.abs() > h.per.y.abs() {
            CursorIcon::ResizeHorizontal
        } else {
            CursorIcon::ResizeVertical
        });
        let text = side_text(scene, &scene.place.crop, &h);
        if resp.dragged() {
            // (a tooltip waits for the pointer to rest: drawn here while it moves)
            let font = body_font(painter);
            let galley = painter.layout(text, font, Color32::WHITE, rect.width() - 16.0);
            let size = galley.size() + vec2(10.0, 6.0);
            let min = pos2(rect.center().x - size.x / 2.0, rect.max.y - size.y - 2.0);
            painter.rect_filled(Rect::from_min_size(min, size), 4.0, Color32::from_black_alpha(210));
            painter.galley(min + vec2(5.0, 3.0), galley, Color32::WHITE);
        } else {
            resp.clone().on_hover_text_at_pointer(format!("{text}\nDrag to crop"));
        }
        true
    }

    /// The pins' marks on the box as `projection` draws it.
    pub(super) fn cube_pin_marks(&self, scene: &Scene, projection: &Projection, rect: Rect) -> Vec<PinMark> {
        let pins = self.series.pins.iter().filter_map(|p| Some((p.id, scene.grid.voxel(p.x, p.y)?, p.color)));
        // with a curtain on the floor, where the image is (no side faces then)
        let walled = scene.wall.is_some();
        let top = if walled { scene.place.crop.lo[2] } else { scene.top() };
        let mut marks = pin_marks(pins, &scene.place.crop, top, projection, rect);
        if walled {
            marks.iter_mut().for_each(|m| m.sides.clear());
        }
        marks
    }

    /// A right click on a voxel or a pin: its menu.
    pub(super) fn cube_menu(&mut self, resp: &Response, scene: &Scene, projection: &Projection, rect: Rect, k: Vec2) {
        let mut open = false;
        if resp.secondary_clicked()
            && let Some(p) = resp.interact_pointer_pos()
        {
            let pixel = [(p.x - rect.min.x) * k.x, (p.y - rect.min.y) * k.y];
            let voxel = self.cube_pick(scene, projection, pixel).map(|hit: cube3d::Hit| Voxel {
                at: self.cube_pixel(scene, &hit),
                slot: hit.z,
                date: hit.date,
            });
            let marks = self.cube_pin_marks(scene, projection, rect);
            let pin = marks.iter().find(|m| m.top.is_some_and(|t| (t - p).length() <= GRAB)).map(|m| m.id);
            let menu = Menu { voxel, pin };
            open = menu.voxel.is_some() || menu.pin.is_some();
            self.cube_view.place.menu = open.then_some(menu);
        }
        let Some(menu) = self.cube_view.place.menu else { return };
        if !open && !egui::Popup::is_id_open(&resp.ctx, egui::Popup::default_response_id(resp)) {
            self.cube_view.place.menu = None;
            return;
        }
        let command = open.then_some(egui::SetOpenCommand::Bool(true));
        let whole = Crop::whole(scene.voxels);
        let crop = scene.place.crop;
        let info = scene.info.clone();
        egui::Popup::menu(resp).open_memory(command).at_pointer_fixed().show(|ui| {
            if let Some(id) = menu.pin
                && ui.button(format!("Remove pin {id}")).clicked()
            {
                self.remove_pin(id);
            }
            let Some(v) = menu.voxel else { return };
            ui.weak(format!("col {}  row {}, {}", v.at.0, v.at.1, info.layers[v.date].label));
            let pin = ui.add_enabled(!self.map_view_mode(), egui::Button::new("Pin this pixel"));
            self.cube_view.place.seen_pin = pin.rect;
            if pin.clicked() {
                self.drop_pin(v.at.0, v.at.1);
            }
            let what = if info.spectral || info.stack { "band" } else { "date" };
            if ui.button(format!("Go to this {what}")).clicked() {
                self.cube_go_to(ui.ctx(), v.date);
            }
            ui.separator();
            let slot = v.slot as u32;
            let mut next = None;
            if ui.button("Crop from here up").on_hover_text(format!("The {what}s below left out")).clicked() {
                next = Some(Crop { lo: [crop.lo[0], crop.lo[1], slot], ..crop });
            }
            if ui.button("Crop from here down").on_hover_text(format!("The {what}s above left out")).clicked() {
                next = Some(Crop { hi: [crop.hi[0], crop.hi[1], slot + 1], ..crop });
            }
            if let Some(next) = next {
                self.cube_view.place.crop = (next != whole).then_some(next);
            }
        });
    }

    /// For the self-test: where the handle of `axis` at its upper (`high`) end is, and the points a voxel takes.
    pub(crate) fn cube_test_handle(&mut self, ctx: &egui::Context, axis: usize, high: bool) -> Option<(Pos2, Vec2)> {
        let (scene, projection, rect, _) = self.cube_test_view(ctx)?;
        let h = handles(&projection, &scene.place.crop, rect).into_iter().find(|h| h.axis == axis && h.high == high)?;
        Some((h.pos, h.per))
    }

    /// For the self-test: a point on the top face of the box, away from the handles and the marks.
    pub(crate) fn cube_test_top(&mut self, ctx: &egui::Context) -> Option<Pos2> {
        let (scene, projection, rect, _) = self.cube_test_view(ctx)?;
        let (c, top) = (scene.place.crop, scene.top() as f32);
        let mix = |a: usize, f: f32| c.lo[a] as f32 + f * (c.hi[a] - c.lo[a]) as f32;
        Some(screen(&projection, rect)([mix(0, 0.3), mix(1, 0.7), top]))
    }

    /// For the self-test: the box the block is drawn with, and the whole one.
    pub(crate) fn cube_test_crop(&mut self, ctx: &egui::Context) -> Option<(Crop, Crop)> {
        let scene = self.cube_scene(ctx)?;
        Some((scene.place.crop, Crop::whole(scene.voxels)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use janus_gpu::cube3d::{Camera, Shape};

    #[test]
    fn the_roi_of_a_box_and_back() {
        // an overview 3.7 and 2.3 times smaller than the image
        let (image, voxels) = ([1000, 701], [270, 305]);
        let grid = Grid::whole(image[0], image[1], voxels);
        let whole = Crop::whole([voxels[0], voxels[1], 9]);
        assert_eq!(grid.pixels_of(&whole), [0, 0, 1000, 701]);
        for (x, y) in [(0, 0), (1, 7), (133, 150), (268, 303), (269, 304)] {
            for size in [1, 2, 13] {
                let c = Crop { lo: [x, y, 2], hi: [(x + size).min(voxels[0]), (y + size).min(voxels[1]), 7] };
                let r = grid.pixels_of(&c).map(|v| v as usize);
                assert!(r[0] < r[2] && r[1] < r[3], "{c:?}: {r:?}");
                assert_eq!(grid.crop_of(r, c), c);
                // every pixel of the rectangle is in a column of the box, and no other is
                let column = |p: usize| (p * voxels[0] as usize / image[0]) as u32;
                assert_eq!((column(r[0]), column(r[2] - 1) + 1), (c.lo[0], c.hi[0]));
                assert!(r[0] == 0 || column(r[0] - 1) < c.lo[0]);
            }
        }
        // a rectangle of one pixel: its voxel; the slots are the box's
        let c = grid.crop_of([999, 0, 1000, 1], whole);
        assert_eq!((c.lo, c.hi), ([269, 0, 0], [270, 1, 9]));
    }

    #[test]
    fn a_voxel_and_its_pixel_in_a_window() {
        // a window of 90 x 60 pixels at full resolution, and half of it, of an image
        for voxels in [[90, 60], [45, 30], [7, 60]] {
            let grid = Grid { window: [300, 40, 90, 60], voxels };
            for x in 0..voxels[0] {
                let (col, row) = grid.pixel(x as usize, 0);
                assert_eq!(grid.voxel(col, row), Some([x, 0]), "{voxels:?}");
                let c = Crop { lo: [x, 0, 0], hi: [x + 1, voxels[1], 1] };
                let r = grid.pixels_of(&c).map(|v| v as usize);
                assert_eq!(grid.crop_of(r, c), c, "{voxels:?}");
            }
            let whole = Crop::whole([voxels[0], voxels[1], 3]);
            assert_eq!(grid.pixels_of(&whole), [300, 40, 390, 100]);
            // the edges: the window's first and last pixels are in it, the next ones are not
            assert_eq!(grid.voxel(300, 40), Some([0, 0]));
            assert_eq!(grid.voxel(389, 99), Some([voxels[0] - 1, voxels[1] - 1]));
            for (x, y) in [(299, 40), (300, 39), (390, 40), (300, 100), (0, 0)] {
                assert_eq!(grid.voxel(x, y), None, "{x} {y}");
            }
            // a rectangle past the window: what of it is inside; one outside it: the nearest voxels
            assert_eq!(grid.crop_of([0, 0, 5000, 5000], whole), whole);
            let c = grid.crop_of([0, 500, 10, 600], whole);
            assert_eq!((c.lo[0], c.hi[0], c.lo[1], c.hi[1]), (0, 1, voxels[1] - 1, voxels[1]));
        }
        let grid = Grid { window: [300, 40, 90, 60], voxels: [90, 60] };
        assert_eq!(grid.pixel(0, 59), (300, 99));
        assert_eq!(grid.point([390.0, 70.0]), [90.0, 30.0]);
        assert_eq!(grid.point([0.0, 0.0]), [-300.0, -40.0]);
    }

    #[test]
    fn a_handle_dragged_along_its_axis() {
        let crop = Crop { lo: [10, 0, 0], hi: [40, 30, 12] };
        // 2 points a column, down and to the right
        let per = vec2(1.6, 1.2);
        let drag = |high| Drag { axis: 0, high, start: if high { 40 } else { 10 }, from: pos2(100.0, 100.0), per };
        let at = |by: f32| pos2(100.0, 100.0) + per * by;
        let voxels = [50, 30, 12];
        let axis: Vec<Option<usize>> = (0..12).map(Some).collect();
        let drag_to = |drag: Drag, p| dragged(crop, &drag, p, voxels, &axis);
        assert_eq!(drag_to(drag(true), at(5.2)).hi[0], 45);
        assert_eq!(drag_to(drag(true), at(99.0)).hi[0], 50);
        assert_eq!(drag_to(drag(true), at(-99.0)).hi[0], 11);
        assert_eq!(drag_to(drag(false), at(-3.0)).lo[0], 7);
        assert_eq!(drag_to(drag(false), at(99.0)).lo[0], 39);
        // across the axis: nothing
        assert_eq!(drag_to(drag(true), pos2(88.0, 116.0)), crop);
    }

    #[test]
    fn a_face_between_two_plates() {
        // 3 dates, 2 empty slots between them
        let plates = [Some(0), None, None, Some(1), None, None, Some(2)];
        let voxels = [10, 8, 7];
        let drag = |high, start| Drag { axis: 2, high, start, from: pos2(0.0, 0.0), per: vec2(0.0, -10.0) };
        let to = |slots: f32| pos2(0.0, -10.0 * slots);
        // the top face down: it stops between two plates, and at last over the lowest date
        let whole = Crop::whole(voxels);
        assert_eq!(dragged(whole, &drag(true, 7), to(-2.0), voxels, &plates).hi[2], 5);
        assert_eq!(dragged(whole, &drag(true, 7), to(-99.0), voxels, &plates).hi[2], 1);
        // the bottom face up: at most under the highest date
        assert_eq!(dragged(whole, &drag(false, 0), to(2.0), voxels, &plates).lo[2], 2);
        assert_eq!(dragged(whole, &drag(false, 0), to(99.0), voxels, &plates).lo[2], 6);
        // from a bottom face between plates, the top one leaves the date over it
        let c = Crop { lo: [0, 0, 1], ..whole };
        assert_eq!(dragged(c, &drag(true, 7), to(-99.0), voxels, &plates).hi[2], 4);
        // a box with no date (a command line's): the nearest taken
        let z = |lo, hi| Crop { lo: [0, 0, lo], hi: [10, 8, hi] };
        assert_eq!(with_a_date(z(1, 2), &plates), z(0, 2));
        assert_eq!(with_a_date(z(2, 3), &plates), z(2, 4));
        assert_eq!(with_a_date(z(1, 5), &plates), z(1, 5));
        // parted into plates and joined again, the same dates
        let solid = [Some(0), Some(1), Some(2)];
        let second = Crop { lo: [2, 1, 1], hi: [9, 8, 2] };
        let parted = moved(second, &solid, &plates);
        assert_eq!((parted.lo, parted.hi), ([2, 1, 3], [9, 8, 4]));
        assert_eq!(moved(parted, &plates, &solid), second);
        assert_eq!(moved(z(2, 5), &plates, &solid), z(1, 2));
        assert_eq!(moved(Crop::whole([10, 8, 3]), &solid, &plates), Crop::whole(voxels));
        assert_eq!(moved(z(1, u32::MAX), &solid, &plates), z(3, 7));
    }

    #[test]
    fn a_handle_end_on_is_not_shown() {
        let shape = Shape::new([40, 30, 12], [4000.0, 3000.0], 0.7);
        let rect = Rect::from_min_size(pos2(0.0, 0.0), vec2(400.0, 300.0));
        let crop = Crop::whole(shape.voxels);
        let axes = |camera| {
            let p = Projection::new(&camera, &shape, [400.0, 300.0]);
            let h = handles(&p, &crop, rect);
            (h.len(), h.iter().filter(|h| h.front).count())
        };
        assert_eq!(axes(Camera::isometric()), (6, 3));
        assert_eq!(axes(Camera::top()), (4, 4));
        assert_eq!(axes(Camera::south()), (4, 4));
    }

    #[test]
    fn the_crop_of_a_screenshot() {
        let c = Place::parse("11:20:1:5").unwrap();
        assert_eq!((c.lo, c.hi), ([10, 0, 0], [20, 5, u32::MAX]));
        assert_eq!(c.clamped([100, 100, 7]).hi, [20, 5, 7]);
        let c = Place::parse("1:1:2:2:3:9").unwrap();
        assert_eq!((c.lo, c.hi), ([0, 1, 2], [1, 2, 9]));
        for wrong in ["", "1:2:3", "0:2:1:2", "5:4:1:2", "a:2:1:2", "1:2:3:4:5"] {
            assert_eq!(Place::parse(wrong), None, "{wrong}");
        }
    }
}
