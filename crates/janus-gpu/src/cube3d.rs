//! The 3D cube of Analysis > Cube: a series (x, y, date) or a spectrum (x, y, wavelength) as an opaque block,
//! drawn by a ray walking shader (cube3d.wgsl) from the texture of the dates already on the GPU, into one of the
//! offscreen targets. No copy of the data, no mesh. The first part of this file is free of wgpu: the camera, the
//! slots of the vertical axis, and the same walk and colours on the CPU (the pointer's voxel, the tests). A voxel
//! shows its value, or the value less a reference (Quantity). With a curtain the block gives way to a wall along a
//! line on the ground, over the image of one date on the floor.

use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use wgpu::util::DeviceExt;

use crate::{Gpu, GpuCube, GpuTexture, TARGET_FORMAT, buffer_entry, tex_entry};

/// The voxels of a brick (columns, rows, slots).
pub const BRICK: [u32; 3] = [4, 4, 4];
/// The colour of a gap.
pub const WARM: [u8; 3] = [232, 128, 44];
/// The most dates averaged where they fall within one pixel of a side face, and in the still picture the most
/// columns (rows) beside them.
const MAX_AVERAGE: f32 = 16.0;
const MAX_COLUMNS: f32 = 4.0;
/// With this many slots or fewer a darker line parts them on the side faces (once a slot is 4 pixels or more).
const LINE_SLOTS: usize = 12;
const LINE_LIGHT: f32 = 0.55;
/// The voxels of a slab of bricks where the caller does not time them.
const SLAB: u64 = 16_000_000;
/// How many slots back the value before a voxel is looked for (Quantity::SinceBefore), not counting those between
/// plates.
pub const LOOK_BACK: usize = 8;
/// A slot between two plates (the dates parted from each other): nothing there, as -1, but it is not a break of the
/// data, so it is not counted in looking back and casts no shadow on the plate under it.
pub const PLATE_GAP: i32 = -2;
/// The most stretches of the line of a curtain.
pub const MAX_WALL: usize = 64;
/// The light of the image on the floor under a curtain.
const FLOOR_LIGHT: f32 = 0.55;
/// The shares of the target's width and height the box may take at zoom 1 (the labels stand at its sides).
const FILL: [f32; 2] = [0.80, 0.94];

/// What the cube shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Show {
    /// every valid voxel, in the map's colours
    #[default]
    Values,
    /// only the nodata voxels of pixels with a value at some date
    Gaps,
}

/// What a voxel shows in Values: its value, or the value less a reference. Without its reference a voxel is not
/// shown. The number of each is the shaders'.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Quantity {
    #[default]
    Value = 0,
    /// less the mean of the pixel's values of the same calendar month, over every year
    FromMonth = 1,
    /// less the pixel's mean over time
    FromMean = 2,
    /// less the pixel's value at another date, given per slot
    SinceSlot = 3,
    /// less the pixel's valid value before, at most LOOK_BACK slots back
    SinceBefore = 4,
    /// classes: the voxel's class where it is not the pixel's valid class before (as far back as SinceBefore), from
    /// the one and to the other of Voxels::pair
    ClassBefore = 5,
    /// classes: where it is not the pixel's first valid class, from the slot of `refs` up
    ClassFirst = 6,
}

impl Quantity {
    /// Whether what shows is the class of a voxel that changed, not a number.
    pub fn is_change(self) -> bool {
        matches!(self, Quantity::ClassBefore | Quantity::ClassFirst)
    }
}

/// A class's code, as the shaders take it.
fn code(v: f32) -> i32 {
    (v + 0.5).floor() as i32
}

/// The box: its voxels (columns, rows, slots) and its size in the world (x east, y north, z up), the longer side
/// of the ground 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub voxels: [u32; 3],
    pub size: [f32; 3],
}

impl Shape {
    /// `ground`: the image's width and height on the ground (any unit); `height`: the block's, as a share of the
    /// shorter of them.
    pub fn new(voxels: [u32; 3], ground: [f64; 2], height: f32) -> Shape {
        let long = ground[0].max(ground[1]).max(1e-30);
        // (a strip of an image keeps a side to be seen)
        let x = (ground[0] / long).max(0.02) as f32;
        let y = (ground[1] / long).max(0.02) as f32;
        Shape { voxels, size: [x, y, height * x.min(y)] }
    }

    /// The box of `voxels` on `ground` with the sizes of its voxels such that `frame` is the block a picture is
    /// framed on (Projection::framed): the longer side of its ground 1, `height` a share of the shorter one.
    pub fn framing(voxels: [u32; 3], ground: [f64; 2], height: f32, frame: &Crop) -> Shape {
        let of = frame.size();
        let share = |a: usize| ground[a] * f64::from(of[a]) / f64::from(voxels[a].max(1));
        let long = share(0).max(share(1)).max(1e-30);
        let x = (share(0) / long).max(0.02) as f32;
        let y = (share(1) / long).max(0.02) as f32;
        // (a thin slab keeps a height to be seen)
        let size = [x, y, height * x.min(y).max(0.35 * x.max(y))];
        Shape { voxels, size: std::array::from_fn(|a| size[a] / of[a].max(1) as f32 * voxels[a] as f32) }
    }

    /// The size of a voxel in the world.
    pub fn voxel_size(&self) -> [f32; 3] {
        std::array::from_fn(|a| self.size[a] / self.voxels[a].max(1) as f32)
    }

    /// A point in voxels (column east, row south, slot up) in the world, the box centred at the origin.
    pub fn world(&self, v: [f32; 3]) -> [f32; 3] {
        let s = self.voxel_size();
        let half = self.voxels.map(|n| n as f32 / 2.0);
        [(v[0] - half[0]) * s[0], (half[1] - v[1]) * s[1], (v[2] - half[2]) * s[2]]
    }

    /// The radius of the sphere around the box.
    pub fn radius(&self) -> f32 {
        0.5 * self.size.iter().map(|v| v * v).sum::<f32>().sqrt()
    }
}

/// A part of the box: from `lo` to `hi` (excluded) along each axis (columns, rows, slots).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Crop {
    pub lo: [u32; 3],
    pub hi: [u32; 3],
}

impl Crop {
    pub fn whole(voxels: [u32; 3]) -> Crop {
        Crop { lo: [0; 3], hi: voxels }
    }

    /// Within `voxels`, at least a voxel along each axis.
    pub fn clamped(&self, voxels: [u32; 3]) -> Crop {
        let lo: [u32; 3] = std::array::from_fn(|a| self.lo[a].min(voxels[a].saturating_sub(1)));
        Crop { lo, hi: std::array::from_fn(|a| self.hi[a].clamp(lo[a] + 1, voxels[a].max(lo[a] + 1))) }
    }

    /// The box as a picture of `voxels` draws it: clamped, its top no higher than the date it is cut at (a voxel
    /// stays where the date is under the box).
    fn shown(crop: Option<Crop>, cut: Option<u32>, voxels: [u32; 3]) -> Crop {
        let mut c = crop.map_or_else(|| Crop::whole(voxels), |c| c.clamped(voxels));
        if let Some(cut) = cut {
            c.hi[2] = cut.clamp(c.lo[2] + 1, c.hi[2]);
        }
        c
    }

    /// Its voxels along each axis.
    pub fn size(&self) -> [u32; 3] {
        std::array::from_fn(|a| self.hi[a] - self.lo[a])
    }
}

/// An orthographic camera looking at the box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    /// where it stands, degrees clockwise from north
    pub azimuth: f32,
    /// degrees above the ground, -90 to 90
    pub elevation: f32,
    /// 1: the whole box in the target
    pub zoom: f32,
    /// the point at the target's centre, in the world's units across and up the screen
    pub pan: [f32; 2],
}

impl Default for Camera {
    fn default() -> Self {
        Camera::isometric()
    }
}

impl Camera {
    pub fn looking_from(azimuth: f32, elevation: f32) -> Camera {
        Camera { azimuth: azimuth.rem_euclid(360.0), elevation: elevation.clamp(-90.0, 90.0), zoom: 1.0, pan: [0.0; 2] }
    }

    pub fn isometric() -> Camera {
        Camera::looking_from(135.0, 35.264)
    }

    pub fn top() -> Camera {
        Camera::looking_from(180.0, 90.0)
    }

    pub fn south() -> Camera {
        Camera::looking_from(180.0, 0.0)
    }

    pub fn east() -> Camera {
        Camera::looking_from(90.0, 0.0)
    }

    /// Turned by these degrees; the elevation stops at straight above and below, so it never flips.
    pub fn turn(&mut self, azimuth: f32, elevation: f32) {
        self.azimuth = (self.azimuth + azimuth).rem_euclid(360.0);
        self.elevation = (self.elevation + elevation).clamp(-90.0, 90.0);
    }

    /// The screen's right and up, and the way it looks, in the world.
    pub fn basis(&self) -> ([f32; 3], [f32; 3], [f32; 3]) {
        let (sa, ca) = self.azimuth.to_radians().sin_cos();
        let (se, ce) = self.elevation.to_radians().sin_cos();
        let f = [-sa * ce, -ca * ce, -se];
        let r = [-ca, sa, 0.0];
        let u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
        (r, u, f)
    }
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// A camera on a box in a target of `image` pixels: where voxels fall in it, and each pixel's ray in voxels.
#[derive(Clone, Copy, Debug)]
pub struct Projection {
    pub shape: Shape,
    pub camera: Camera,
    pub image: [f32; 2],
    /// pixels per world unit
    pub ppu: f32,
    right: [f32; 3],
    up: [f32; 3],
    /// the part of the box the picture is fitted to and centred on, and its centre in the world
    frame: Crop,
    centre: [f32; 3],
    /// the ray of pixel (0, 0): its origin (outside the box), what a pixel right and down add, its direction
    pub o: [f32; 3],
    pub dx: [f32; 3],
    pub dy: [f32; 3],
    pub d: [f32; 3],
}

impl Projection {
    pub fn new(camera: &Camera, shape: &Shape, image: [f32; 2]) -> Projection {
        Projection::framed(camera, shape, image, Crop::whole(shape.voxels))
    }

    /// The camera on the part `frame` of the box: at zoom 1 it fills the target.
    pub fn framed(camera: &Camera, shape: &Shape, image: [f32; 2], frame: Crop) -> Projection {
        let (right, up, forward) = camera.basis();
        let radius = shape.radius().max(1e-6);
        // the same whatever the azimuth (turning does not change the size): the ground's half diagonal across, and
        // what it and the height take up the screen at this elevation
        let voxel = shape.voxel_size();
        let size: [f32; 3] = std::array::from_fn(|k| frame.size()[k] as f32 * voxel[k]);
        let centre = shape.world(std::array::from_fn(|k| (frame.lo[k] + frame.hi[k]) as f32 / 2.0));
        let across = 0.5 * size[0].hypot(size[1]).max(1e-6);
        let (se, ce) = camera.elevation.to_radians().sin_cos();
        let up_half = (across * se.abs() + 0.5 * size[2] * ce.abs()).max(1e-6);
        let fit = (FILL[0] * image[0].max(1.0) / (2.0 * across)).min(FILL[1] * image[1].max(1.0) / (2.0 * up_half));
        let ppu = fit * camera.zoom.max(1e-3);
        let s = shape.voxel_size();
        let half = shape.voxels.map(|n| n as f32 / 2.0);
        // a direction in the world in voxels (rows grow southwards)
        let lin = |v: [f32; 3]| [v[0] / s[0], -v[1] / s[1], v[2] / s[2]];
        let a = camera.pan[0] - image[0] / 2.0 / ppu;
        let b = camera.pan[1] + image[1] / 2.0 / ppu;
        // back along the view, past the box wherever the camera is panned to
        let back = 2.0 * radius + 1.0;
        let p: [f32; 3] = std::array::from_fn(|k| centre[k] + right[k] * a + up[k] * b - forward[k] * back);
        let at = lin(p);
        let o = [at[0] + half[0], at[1] + half[1], at[2] + half[2]];
        let dx = lin(right.map(|v| v / ppu));
        let dy = lin(up.map(|v| -v / ppu));
        let mut d = lin(forward);
        // no component 0: its reciprocal is the walk's
        let least = 1e-6 * d.iter().fold(0f32, |m, v| m.max(v.abs()));
        for v in &mut d {
            if v.abs() < least {
                *v = least;
            }
        }
        Projection { shape: *shape, camera: *camera, image, ppu, right, up, frame, centre, o, dx, dy, d }
    }

    /// The same view in a target of `image` pixels.
    pub fn resized(&self, image: [f32; 2]) -> Projection {
        Projection::framed(&self.camera, &self.shape, image, self.frame)
    }

    /// Where a point in voxels falls in the target (pixels).
    pub fn project(&self, v: [f32; 3]) -> [f32; 2] {
        let at = self.shape.world(v);
        let w: [f32; 3] = std::array::from_fn(|k| at[k] - self.centre[k]);
        [
            self.image[0] / 2.0 + (dot(w, self.right) - self.camera.pan[0]) * self.ppu,
            self.image[1] / 2.0 - (dot(w, self.up) - self.camera.pan[1]) * self.ppu,
        ]
    }

    /// The origin of the ray through pixel `p` (continuous: a pixel's centre at its half), in voxels.
    pub fn origin(&self, p: [f32; 2]) -> [f32; 3] {
        std::array::from_fn(|a| self.o[a] + self.dx[a] * p[0] + self.dy[a] * p[1])
    }

    /// The camera zoomed by `factor`, the point under pixel `p` staying there.
    pub fn zoomed_at(&self, factor: f32, p: [f32; 2]) -> Camera {
        let mut c = self.camera;
        c.zoom = (c.zoom * factor).clamp(0.2, 40.0);
        let ppu = self.ppu * c.zoom / self.camera.zoom.max(1e-3);
        let off = [p[0] - self.image[0] / 2.0, self.image[1] / 2.0 - p[1]];
        for (pan, off) in c.pan.iter_mut().zip(off) {
            *pan += off / self.ppu - off / ppu;
        }
        c
    }

    /// The camera with the picture moved by `d` pixels.
    pub fn panned(&self, d: [f32; 2]) -> Camera {
        let mut c = self.camera;
        c.pan[0] -= d[0] / self.ppu;
        c.pan[1] += d[1] / self.ppu;
        c
    }
}

/// The vertical axis' slots from the bottom up: a date each, or None in a break. `runs` are the ranges of dates
/// without a break (a spectrum's), `gap` the empty slots between two of them. `first_on_top`: a spectrum, its
/// shortest wavelength on top; else the last date on top.
pub fn axis_slots(runs: &[(usize, usize)], first_on_top: bool, gap: usize) -> Vec<Option<usize>> {
    let mut out = Vec::new();
    for (k, &(a, b)) in runs.iter().enumerate() {
        if k > 0 {
            out.extend(std::iter::repeat_n(None, gap));
        }
        out.extend((a..b).map(Some));
    }
    if first_on_top {
        out.reverse();
    }
    out
}

/// The slots of a block of plates: each date a slot of its own, `gap` empty ones between two dates and `break_gap`
/// between two runs (a spectrum's breaks). `runs` and `first_on_top` as axis_slots.
pub fn plate_slots(runs: &[(usize, usize)], first_on_top: bool, gap: usize, break_gap: usize) -> Vec<Option<usize>> {
    let mut out = Vec::new();
    for &(a, b) in runs {
        for date in a..b {
            if !out.is_empty() {
                out.extend(std::iter::repeat_n(None, if date == a { break_gap } else { gap }));
            }
            out.push(Some(date));
        }
    }
    if first_on_top {
        out.reverse();
    }
    out
}

/// Whether the boundary under slot `line` parts a plate from the space between two.
fn parts_plates(slots: &[i32], line: usize) -> bool {
    slots[line] == PLATE_GAP || slots[line - 1] == PLATE_GAP
}

/// The data on the CPU as the shader reads it: the overview's dates and the slots (-1 or PLATE_GAP: nothing there).
pub struct Voxels<'a> {
    pub w: usize,
    pub h: usize,
    pub slots: &'a [i32],
    /// by date (a date without data: an empty slice, never in a slot)
    pub layers: &'a [&'a [f32]],
    /// per slot, what the quantity needs: the calendar month (FromMonth, 0 to 11) or the date compared with
    /// (SinceSlot, -1: none) or the lowest slot looked at (ClassFirst); empty for the others
    pub refs: &'a [i32],
    /// of the changes of class, the ones asked for: from this class to that one (-1: any)
    pub pair: [i32; 2],
    /// of a pixel (row * width + column): its mean of a calendar month (FromMonth), or its mean over time
    /// (FromMean, the month not used)
    pub base: &'a dyn Fn(usize, usize) -> f32,
}

impl Voxels<'_> {
    fn at(&self, date: usize, x: usize, y: usize) -> f32 {
        self.layers[date].get(y * self.w + x).copied().unwrap_or(f32::NAN)
    }

    /// The value the voxel at slot `z` is compared with, and the date it is of where it is of one; NaN: none.
    pub fn reference(&self, of: Quantity, x: usize, y: usize, z: usize) -> (f32, Option<usize>) {
        let none = (f32::NAN, None);
        let at = |date: usize| (self.at(date, x, y), Some(date));
        let of_ref = || self.refs.get(z).copied().unwrap_or(-1);
        match of {
            Quantity::Value => none,
            Quantity::FromMonth => ((self.base)(y * self.w + x, usize::try_from(of_ref()).unwrap_or(0)), None),
            Quantity::FromMean => ((self.base)(y * self.w + x, 0), None),
            Quantity::SinceSlot => usize::try_from(of_ref()).map_or(none, at),
            Quantity::ClassFirst => {
                let lowest = usize::try_from(of_ref()).unwrap_or(0).min(z);
                let first = self.slots[lowest..=z].iter().filter_map(|&t| usize::try_from(t).ok());
                first.map(at).find(|(v, _)| !v.is_nan()).unwrap_or(none)
            }
            Quantity::SinceBefore | Quantity::ClassBefore => self.slots[..z]
                .iter()
                .rev()
                .filter(|&&t| t != PLATE_GAP)
                .take(LOOK_BACK)
                .filter_map(|&t| usize::try_from(t).ok())
                .map(at)
                .find(|(v, _)| !v.is_nan())
                .unwrap_or(none),
        }
    }

    /// What the voxel at slot `z` shows (the shader's quantity_at): NaN for nothing.
    pub fn quantity(&self, of: Quantity, x: usize, y: usize, z: usize) -> f32 {
        let Ok(date) = usize::try_from(self.slots[z]) else { return f32::NAN };
        let v = self.at(date, x, y);
        if of == Quantity::Value || v.is_nan() {
            return v;
        }
        let r = self.reference(of, x, y, z).0;
        if !of.is_change() {
            return v - r;
        }
        let (from, to) = (code(r), code(v));
        let [was, now] = self.pair;
        let asked = (was < 0 || from == was) && (now < 0 || to == now);
        if !r.is_nan() && from != to && asked { v } else { f32::NAN }
    }

    /// Of a voxel shown: whether it is one of the changes asked for (true where `of` is not a change).
    fn changed(&self, of: Quantity, x: usize, y: usize, z: usize) -> bool {
        !of.is_change() || !self.quantity(of, x, y, z).is_nan()
    }

    /// Whether the pixel has a value at some shown date.
    pub fn ever_valid(&self, x: usize, y: usize) -> bool {
        self.slots.iter().any(|&t| t >= 0 && !self.at(t as usize, x, y).is_nan())
    }
}

/// A pixel of FirstTimes without a voxel.
pub const NO_FIRST: u32 = u32::MAX;

/// "First time only": of each pixel, the voxel of the first date where what is asked for holds (first_rows), the
/// only one shown then, coloured by its date.
pub struct FirstTimes {
    id: u64,
    /// by row and column of the data: NO_FIRST, or the slot, its date's place in the colormap in bits 16 to 23, and
    /// bit 24 where it already held at the pixel's first date
    pub map: Vec<u32>,
    /// the pixels with a value at some date of the part looked at
    pub pixels: u64,
}

impl FirstTimes {
    pub fn new(map: Vec<u32>, pixels: u64) -> FirstTimes {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        FirstTimes { id: NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed), map, pixels }
    }

    /// Which finding these are: another for each.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Of pixel `p`: the slot, and whether it was already there.
    pub fn at(&self, p: usize) -> Option<(usize, bool)> {
        let word = *self.map.get(p)?;
        (word != NO_FIRST).then_some(((word & 0xffff) as usize, word >> 24 != 0))
    }

    /// The pixels that got there, those already there, and the middle slot of the first ones.
    pub fn tally(&self) -> (u64, u64, Option<usize>) {
        let mut by_slot = Vec::new();
        let (mut arrived, mut already) = (0u64, 0u64);
        for (z, was) in (0..self.map.len()).filter_map(|p| self.at(p)) {
            if was {
                already += 1;
                continue;
            }
            arrived += 1;
            if by_slot.len() <= z {
                by_slot.resize(z + 1, 0u64);
            }
            by_slot[z] += 1;
        }
        let mut met = 0;
        let middle = by_slot.iter().position(|&n| {
            met += n;
            met * 2 >= arrived && n > 0
        });
        (arrived, already, middle)
    }
}

/// The first slot of `shown` where pixel (x, y) changes class for good: from a class it had for `run` valid dates in a
/// row to another it has for as long (Voxels::pair, the new one shown by the table). A class of fewer dates is passed
/// over, so that a date classified wrongly is neither a change nor, the next date, a change back. The dates under
/// `shown` say what the class was.
fn lasting_change(
    v: &Voxels,
    classes: Option<&[u8]>,
    [x, y]: [usize; 2],
    shown: std::ops::Range<usize>,
    run: usize,
) -> Option<usize> {
    let mut lasting = None;
    let (mut class, mut start, mut dates) = (0, 0, 0);
    for z in 0..shown.end {
        let Ok(date) = usize::try_from(v.slots[z]) else { continue };
        let value = v.at(date, x, y);
        if value.is_nan() {
            continue;
        }
        if dates == 0 || code(value) != class {
            (class, start, dates) = (code(value), z, 0);
        }
        dates += 1;
        if dates != run {
            continue;
        }
        let was = lasting.replace(class);
        let [from, to] = v.pair;
        if was.is_some_and(|was| was != class && (from < 0 || from == was))
            && (to < 0 || to == class)
            && start >= shown.start
            && classes.is_none_or(|table| class_color(table, value)[3] != 0.0)
        {
            return Some(start);
        }
    }
    None
}

/// Of the pixels of the rows `rows` of `part`, into `out` (those rows whole, NO_FIRST before): the first voxel of
/// `part` whose quantity `of` is in `range` (None: any), or of a class the table shows, and stays so for `run` of the
/// pixel's valid dates (gaps neither count nor break it; one cut short by the end of `part` does not count). A change
/// of class holds while the pixel stays in the new class; since the date before, from a class that lasted as long
/// (lasting_change). `hue` has each slot's place in the colormap. A state (a
/// value, an anomaly, a class) that holds from a pixel's first date was already there; a change has its date. Returns
/// the pixels with a value.
#[allow(clippy::too_many_arguments)]
pub fn first_rows(
    v: &Voxels,
    of: Quantity,
    range: Option<[f32; 2]>,
    classes: Option<&[u8]>,
    part: Crop,
    hue: &[u8],
    run: usize,
    rows: std::ops::Range<usize>,
    out: &mut [u32],
) -> u64 {
    let state = matches!(of, Quantity::Value | Quantity::FromMonth | Quantity::FromMean);
    let (lo, hi) = (part.lo.map(|n| n as usize), part.hi.map(|n| n as usize));
    let mut pixels = 0;
    for y in rows.start.max(lo[1])..rows.end.min(hi[1]) {
        for x in lo[0]..hi[0] {
            if of == Quantity::ClassBefore && run > 1 {
                if let Some(z) = lasting_change(v, classes, [x, y], lo[2]..hi[2], run) {
                    out[(y - rows.start) * v.w + x] = z as u32 | u32::from(hue[z]) << 16;
                }
                let has_value = |&t: &i32| usize::try_from(t).is_ok_and(|date| !v.at(date, x, y).is_nan());
                pixels += u64::from(v.slots[lo[2]..hi[2]].iter().any(has_value));
                continue;
            }
            // the first slot with a quantity; the run under way: where it began, its dates, the class changed to
            let (mut valid, mut first, mut start, mut dates, mut class) = (false, None, 0, 0, 0);
            for z in lo[2]..hi[2] {
                let Ok(date) = usize::try_from(v.slots[z]) else { continue };
                let raw = v.at(date, x, y);
                if raw.is_nan() {
                    continue;
                }
                valid = true;
                if of.is_change() && dates > 0 && code(raw) == class {
                    dates += 1;
                } else {
                    let q = v.quantity(of, x, y, z);
                    if q.is_nan() {
                        // (a class not changed to breaks the run; a date with nothing to compare with does not)
                        if of.is_change() {
                            dates = 0;
                        }
                        continue;
                    }
                    first.get_or_insert(z);
                    let holds = match classes {
                        Some(table) => class_color(table, q)[3] != 0.0,
                        None => range.is_none_or(|[a, b]| q >= a && q <= b),
                    };
                    if !holds {
                        dates = 0;
                        continue;
                    }
                    if dates == 0 || of.is_change() {
                        (start, dates, class) = (z, 0, code(q));
                    }
                    dates += 1;
                }
                if dates >= run {
                    let already = u32::from(state && first == Some(start));
                    out[(y - rows.start) * v.w + x] = start as u32 | u32::from(hue[start]) << 16 | already << 24;
                    break;
                }
            }
            pixels += u64::from(valid);
        }
    }
    pixels
}

/// The light grey of a pixel already there at its first date.
const ALREADY: f32 = 0.55;

/// The colour of a voxel of FirstTimes: its date's in the colormap.
fn first_color(lut: &[[u8; 4]; 256], word: u32) -> [f32; 3] {
    if word >> 24 != 0 { [ALREADY; 3] } else { lut_color(lut, ((word >> 16) & 0xff) as f32 / 255.0) }
}

/// How the voxels are coloured (the map's).
pub struct Paint<'a> {
    pub show: Show,
    /// what Values shows of a voxel
    pub of: Quantity,
    pub range: [f32; 2],
    pub lut: &'a [[u8; 4]; 256],
    /// categorical data: CLASS_LUT_SIZE RGBA texels, as the map's table
    pub classes: Option<&'a [u8]>,
    /// a spectrum's top face: three dates and their stretch
    pub rgb: Option<([usize; 3], [f32; 2])>,
    pub bg: [f32; 4],
    /// only the slots under this many are there (None: all): the block cut at a date, which is its top face then
    pub cut: Option<u32>,
    /// only this part of the box is there (None: all)
    pub crop: Option<Crop>,
    /// in Values, the values from the first to the second are the ones asked for (not for classes)
    pub filter: Option<[f32; 2]>,
    /// the others then drawn dimmed, as the map draws them, the block staying whole; else they are see-through. Of
    /// classes' changes: the voxels that did not change, grey
    pub dim: bool,
    /// the curtain: instead of the block, a wall along this line on the ground (vertices in voxels, column and row;
    /// MAX_WALL stretches at most are drawn), each voxel of it as the block's
    pub wall: Option<&'a [[f32; 2]]>,
    /// with a curtain: the image of this date on the floor of the box, seen from above
    pub floor: Option<usize>,
    /// in Values, each pixel's voxel of the first time alone, coloured by its date
    pub first: Option<&'a FirstTimes>,
    /// in Values, a range of its own for each date (by date): `range` then is only where they are put
    pub ranges: Option<&'a [[f32; 2]]>,
}

impl Paint<'_> {
    /// A value of `date` put where the colormap's range has it (cube3d.wgsl, `scaled`).
    fn scaled(&self, v: f32, date: usize) -> f32 {
        let Some(ranges) = self.ranges else { return v };
        let [lo, hi] = own_range(ranges, date);
        let [a, b] = widest(self.range);
        a + (v - lo) / (hi - lo) * (b - a)
    }

    /// The box as it is cropped and cut.
    fn shown(&self, v: &Voxels) -> Crop {
        Crop::shown(self.crop, self.cut, [v.w as u32, v.h as u32, v.slots.len() as u32])
    }

    /// The filter that applies.
    fn range_shown(&self) -> Option<[f32; 2]> {
        self.filter.filter(|_| self.show == Show::Values && self.classes.is_none())
    }

    /// Whether the (valid) value is in the filter's range.
    fn passes(&self, v: f32) -> bool {
        self.range_shown().is_none_or(|[lo, hi]| v >= lo && v <= hi)
    }

    /// Whether the values outside the filter are see-through.
    fn hides(&self) -> bool {
        !self.dim && self.range_shown().is_some()
    }

    /// Whether they are drawn dimmed.
    fn dims(&self) -> bool {
        self.dim && self.range_shown().is_some()
    }
}

/// The voxel a ray meets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub x: usize,
    pub y: usize,
    /// the slot (0 the bottom) and its date
    pub z: usize,
    pub date: usize,
    /// NaN for a gap
    pub value: f32,
    /// the axis the face met is across (2: the top or the bottom)
    pub axis: usize,
    /// a spectrum's top face, drawn as its composite: the three values
    pub rgb: Option<[f32; 3]>,
    /// how far inside the box the voxel is entered (world units; 0: on a face)
    pub depth: f32,
    /// the height (slots from the bottom) where the ray enters it
    pub at: f32,
    pub surface: Surface,
}

/// What the ray meets the voxel on.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Surface {
    /// the block
    #[default]
    Block,
    /// the curtain's wall: its stretch, and the voxels along it from its first vertex
    Wall { stretch: usize, along: f32 },
    /// the image on the floor under a curtain
    Floor,
}

/// A stretch of a curtain's line: its first vertex, what leads to the next, and its length, in voxels.
fn stretch_of(wall: &[[f32; 2]], k: usize) -> ([f32; 2], [f32; 2], f32) {
    let (a, b) = (wall[k], wall[k + 1]);
    let e = [b[0] - a[0], b[1] - a[1]];
    (a, e, (e[0] * e[0] + e[1] * e[1]).sqrt())
}

fn cross(a: [f32; 2], b: [f32; 2]) -> f32 {
    a[0] * b[1] - a[1] * b[0]
}

/// The date and the value of the voxel at slot `z`, where it is shown.
fn solid(v: &Voxels, paint: &Paint, x: usize, y: usize, z: usize) -> Option<(usize, f32)> {
    let date = usize::try_from(v.slots[z]).ok()?;
    let mut value = match paint.show {
        Show::Gaps => v.at(date, x, y),
        Show::Values => v.quantity(paint.of, x, y, z),
    };
    if value.is_nan() && paint.show == Show::Values && paint.of.is_change() && paint.dim {
        value = v.at(date, x, y);
    }
    if let Some(f) = paint.first.filter(|_| paint.show == Show::Values) {
        // (a lasting change may come after a class of a date or two: not the change from the date before)
        let value = if value.is_nan() { v.at(date, x, y) } else { value };
        let there = f.at(y * v.w + x).is_some_and(|(slot, _)| slot == z);
        return (there && !value.is_nan()).then_some((date, value));
    }
    let solid = match paint.show {
        Show::Gaps => value.is_nan() && v.ever_valid(x, y),
        Show::Values => {
            !value.is_nan()
                && paint.classes.is_none_or(|t| class_color(t, value)[3] != 0.0)
                && (!paint.hides() || paint.passes(value))
        }
    };
    solid.then_some((date, value))
}

/// The nearest point of the wall where the ray meets a voxel shown, else the floor under it.
fn walk_curtain(v: &Voxels, paint: &Paint, wall: &[[f32; 2]], o: [f32; 3], d: [f32; 3]) -> Option<Hit> {
    let shown = paint.shown(v);
    let (lo, hi) = (shown.lo.map(|n| n as f32), shown.hi.map(|n| n as f32));
    let cell = |at: f32, a: usize| (at.floor() as i32).clamp(shown.lo[a] as i32, shown.hi[a] as i32 - 1) as usize;
    let most = d[0].abs().max(d[1].abs()).max(d[2].abs());
    let mut best: Option<(f32, Hit)> = None;
    for k in 0..wall.len().saturating_sub(1).min(MAX_WALL) {
        let (a, e, len) = stretch_of(wall, k);
        let denom = cross([d[0], d[1]], e);
        // (seen edge on, as from straight above, it is not there)
        if denom.abs() <= 1e-5 * len * most {
            continue;
        }
        let q = [a[0] - o[0], a[1] - o[1]];
        let t = cross(q, e) / denom;
        let s = cross(q, [d[0], d[1]]) / denom;
        if t <= 0.0 || !(-1e-4..=1.0 + 1e-4).contains(&s) || best.is_some_and(|b| t >= b.0) {
            continue;
        }
        let s = s.clamp(0.0, 1.0);
        // (from the stretch's own numbers: a line along a column stays in it)
        let at = [a[0] + e[0] * s, a[1] + e[1] * s, o[2] + d[2] * t];
        if (0..3).any(|k| at[k] < lo[k] - 1e-3 || at[k] > hi[k] + 1e-3) {
            continue;
        }
        let (x, y, z) = (cell(at[0], 0), cell(at[1], 1), cell(at[2], 2));
        if let Some((date, value)) = solid(v, paint, x, y, z) {
            let surface = Surface::Wall { stretch: k, along: s * len };
            let hit = Hit { x, y, z, date, value, axis: 0, rgb: None, depth: 0.0, at: at[2], surface };
            best = Some((t, hit));
        }
    }
    if let Some((_, hit)) = best {
        return Some(hit);
    }
    // the floor, from above
    let date = paint.floor.filter(|_| d[2] < 0.0)?;
    let z = v.slots.iter().position(|&t| t == date as i32)?;
    let t = (lo[2] - o[2]) / d[2];
    let at = [o[0] + d[0] * t, o[1] + d[1] * t];
    if (0..2).any(|k| !(lo[k]..hi[k]).contains(&at[k])) {
        return None;
    }
    let (x, y) = (cell(at[0], 0), cell(at[1], 1));
    // (under the gaps, the image's values)
    let value = match paint.show {
        Show::Values if !paint.of.is_change() => v.quantity(paint.of, x, y, z),
        _ => v.at(date, x, y),
    };
    if value.is_nan() || paint.classes.is_some_and(|t| class_color(t, value)[3] == 0.0) {
        return None;
    }
    Some(Hit { x, y, z, date, value, axis: 2, rgb: None, depth: 0.0, at: lo[2], surface: Surface::Floor })
}

fn class_color(table: &[u8], v: f32) -> [f32; 4] {
    let c = (v + 0.5).floor() as i32;
    if c >= 0 && (c as usize) < table.len() / 4 {
        let t = &table[c as usize * 4..c as usize * 4 + 4];
        std::array::from_fn(|k| f32::from(t[k]) / 255.0)
    } else {
        [0.5, 0.5, 0.5, 1.0]
    }
}

/// A class's colour in the light `shade`; grey where its voxel is not one of the changes asked for.
fn class_light(table: &[u8], v: f32, changed: bool, shade: f32) -> [f32; 3] {
    let c = class_color(table, v);
    let c = [c[0], c[1], c[2]];
    if changed { c.map(|c| c * shade) } else { dimmed(c).map(|c| c * shade) }
}

/// The first voxel shown along the ray from `o` (in voxels, Projection::origin).
pub fn walk(v: &Voxels, paint: &Paint, o: [f32; 3], d: [f32; 3]) -> Option<Hit> {
    if v.slots.is_empty() {
        return None;
    }
    if let Some(wall) = paint.wall {
        return walk_curtain(v, paint, wall, o, d);
    }
    let shown = paint.shown(v);
    let (lo, hi) = (shown.lo.map(|n| n as i32), shown.hi.map(|n| n as i32));
    let inv = d.map(|x| 1.0 / x);
    let tn: [f32; 3] = std::array::from_fn(|a| ((if d[a] > 0.0 { lo[a] } else { hi[a] }) as f32 - o[a]) * inv[a]);
    let tf: [f32; 3] = std::array::from_fn(|a| ((if d[a] > 0.0 { hi[a] } else { lo[a] }) as f32 - o[a]) * inv[a]);
    let t0 = tn[0].max(tn[1]).max(tn[2].max(0.0));
    let t1 = tf[0].min(tf[1]).min(tf[2]);
    if t0.partial_cmp(&t1) != Some(std::cmp::Ordering::Less) {
        return None;
    }
    let mut axis = if tn[0] >= tn[1] && tn[0] >= tn[2] {
        0
    } else if tn[1] >= tn[2] {
        1
    } else {
        2
    };
    let mut cell: [i32; 3] = std::array::from_fn(|a| ((o[a] + d[a] * t0).floor() as i32).clamp(lo[a], hi[a] - 1));
    cell[axis] = if d[axis] > 0.0 { lo[axis] } else { hi[axis] - 1 };
    if let Some((dates, _)) = paint.rgb
        && paint.show == Show::Values
        && axis == 2
        && d[2] < 0.0
    {
        let (x, y) = (cell[0] as usize, cell[1] as usize);
        let rgb = dates.map(|t| v.at(t, x, y));
        if rgb.iter().all(|c| !c.is_nan()) {
            let z = cell[2] as usize;
            let date = usize::try_from(v.slots[z]).unwrap_or(dates[2]);
            let value = v.at(date, x, y);
            let (at, surface) = (hi[2] as f32, Surface::Block);
            return Some(Hit { x, y, z, date, value, axis, rgb: Some(rgb), depth: 0.0, at, surface });
        }
    }
    loop {
        let (x, y, z) = (cell[0] as usize, cell[1] as usize, cell[2] as usize);
        if let Some((date, value)) = solid(v, paint, x, y, z) {
            let into = (0..3)
                .map(|a| (cell[a] as f32 + if d[a] > 0.0 { 0.0 } else { 1.0 } - o[a]) * inv[a])
                .fold(f32::MIN, f32::max);
            let (depth, at) = ((into - t0).max(0.0), o[2] + d[2] * into);
            return Some(Hit { x, y, z, date, value, axis, rgb: None, depth, at, surface: Surface::Block });
        }
        let tmax: [f32; 3] =
            std::array::from_fn(|a| (cell[a] as f32 + if d[a] > 0.0 { 1.0 } else { 0.0 } - o[a]) * inv[a]);
        let a = if tmax[0] <= tmax[1] && tmax[0] <= tmax[2] {
            0
        } else if tmax[1] <= tmax[2] {
            1
        } else {
            2
        };
        cell[a] += if d[a] > 0.0 { 1 } else { -1 };
        if cell[a] < lo[a] || cell[a] >= hi[a] {
            return None;
        }
        axis = a;
    }
}

fn norm(v: f32, range: [f32; 2]) -> f32 {
    let hi = if range[1] > range[0] { range[1] } else { range[0] + 1e-6 };
    ((v - range[0]) / (hi - range[0])).clamp(0.0, 1.0)
}

/// A range the shaders can divide by: one whose end is not above its start is widened a little.
fn widest(r: [f32; 2]) -> [f32; 2] {
    [r[0], if r[1] > r[0] { r[1] } else { r[0] + 1e-6 }]
}

/// The range of `date` among one range a date; the values' own where there is none.
fn own_range(ranges: &[[f32; 2]], date: usize) -> [f32; 2] {
    ranges.get(date).map_or([0.0, 1.0], |&r| widest(r))
}

/// A colour dimmed to a dark grey, as the map's shader draws a value outside the highlight (display.wgsl).
fn dimmed(c: [f32; 3]) -> [f32; 3] {
    [0.06 + 0.3 * (c[0] * 0.299 + c[1] * 0.587 + c[2] * 0.114); 3]
}

/// A colour of the colormap's 256, bilinear as the GPU samples it.
fn lut_color(lut: &[[u8; 4]; 256], t: f32) -> [f32; 3] {
    let f = t.clamp(0.0, 1.0) * 255.0;
    let (a, b) = (lut[f.floor() as usize], lut[f.ceil() as usize]);
    let k = f - f.floor();
    std::array::from_fn(|c| (f32::from(a[c]) + (f32::from(b[c]) - f32::from(a[c])) * k) / 255.0)
}

/// The light of a slab's top seen through the break above it.
const SHADOW: f32 = 0.35;
/// The light of what is seen through the holes of the date the block is cut at: an older date, not that one.
const CUT_SHADOW: f32 = 0.45;

/// The light of a value shown inside a filtered block, `depth` in: dimmer than on a face, and dimmer with depth,
/// else the values scattered through a deep box make it one flat block. Less so for anomalies and changes: the ends
/// of a diverging colormap are dark themselves, and what is filtered for is there.
fn filtered_light(depth: f32, of: Quantity) -> f32 {
    let (low, more) = if of == Quantity::Value { (0.45, 0.40) } else { (0.75, 0.25) };
    low + more * (-depth * 8.0).exp()
}

/// A gap's light: full on a face of the box; inside it, seen through voxels with values, dim and dimmer with
/// depth. Without it a few gaps scattered in a deep box make it one flat block.
fn gap_light(depth: f32) -> f32 {
    if depth > 1e-4 { 0.22 + 0.30 * (-depth * 8.0).exp() } else { 1.0 }
}

/// The colour of `value` where what a pixel covers has the mean `all` and this share of it in the filter's range.
fn ramp(paint: &Paint, value: f32, share: f32, all: f32) -> [f32; 3] {
    let colour = lut_color(paint.lut, norm(value, paint.range));
    if !paint.dims() || share >= 1.0 {
        return colour;
    }
    let grey = dimmed(lut_color(paint.lut, norm(all, paint.range)));
    // (by the square root of the share, as the histogram's heights: a few inside are still seen in a long series,
    // and look far from all inside)
    let lit = share.sqrt();
    std::array::from_fn(|k| grey[k] + (colour[k] - grey[k]) * lit)
}

/// The colour of a shown voxel on the curtain's wall: one light a stretch, by the way it faces.
fn wall_color(
    v: &Voxels,
    paint: &Paint,
    p: &Projection,
    hit: &Hit,
    (stretch, along): (usize, f32),
    rays: u32,
) -> [f32; 3] {
    let shown = paint.shown(v);
    let (lo, hi) = (shown.lo.map(|n| n as usize), shown.hi.map(|n| n as usize));
    let top = hi[2];
    let (a, e, len) = stretch_of(paint.wall.unwrap_or_default(), stretch);
    let size = p.shape.voxel_size();
    let normal = [e[1] * size[1], e[0] * size[0]];
    let mut shade = 0.80 + 0.20 * normal[1].abs() / (normal[0] * normal[0] + normal[1] * normal[1]).sqrt();
    // what a pixel covers of the wall: slots up it, voxels along it
    let d = [p.d[0], p.d[1]];
    let denom = cross(d, e);
    let up = |step: [f32; 3]| (step[2] - p.d[2] * cross([step[0], step[1]], e) / denom).abs();
    let on = |step: [f32; 3]| (cross([step[0], step[1]], d) * len / denom).abs();
    let (tall, wide) = (up(p.dx).max(up(p.dy)), on(p.dx).max(on(p.dy)));
    if top - lo[2] <= LINE_SLOTS && tall < 0.25 {
        let line = (hit.at + 0.5).floor();
        if line >= lo[2] as f32 + 1.0
            && line <= top as f32 - 1.0
            && (hit.at - line).abs() < 0.5 * tall
            && !parts_plates(v.slots, line as usize)
        {
            shade *= LINE_LIGHT;
        }
    }
    if paint.show == Show::Gaps {
        return WARM.map(|c| f32::from(c) / 255.0 * shade);
    }
    if let Some(f) = paint.first {
        return first_color(paint.lut, f.map[hit.y * v.w + hit.x]).map(|c| c * shade);
    }
    let mut value = hit.value;
    if let Some(table) = paint.classes {
        return class_light(table, value, v.changed(paint.of, hit.x, hit.y, hit.z), shade);
    }
    // the mean of the dates within the pixel, and once still of the voxels along the stretch (as on a side face)
    let n = rays.max(1) as f32;
    let count = (tall / n + 0.5).min(MAX_AVERAGE / n) as i32;
    let cols = if rays > 1 { (wide / n + 0.5).clamp(1.0, MAX_COLUMNS) as i32 } else { 1 };
    let mut share = if paint.passes(value) { 1.0 } else { 0.0 };
    value = paint.scaled(value, hit.date);
    let mut all = value;
    if count >= 2 || cols >= 2 {
        let count = count.max(1);
        let first = hit.z as i32 - count / 2;
        let (mut sum, mut k, mut sum_all, mut k_all) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for z in (first..first + count).filter(|&z| z >= lo[2] as i32 && (z as usize) < top) {
            if v.slots[z as usize] < 0 {
                continue;
            }
            for c in 0..cols {
                let on = along + (c - cols / 2) as f32;
                if on < 0.0 || on > len {
                    continue;
                }
                let (x, y) = ((a[0] + e[0] * (on / len)).floor(), (a[1] + e[1] * (on / len)).floor());
                if x < lo[0] as f32 || x >= hi[0] as f32 || y < lo[1] as f32 || y >= hi[1] as f32 {
                    continue;
                }
                let x = v.quantity(paint.of, x as usize, y as usize, z as usize);
                if x.is_nan() {
                    continue;
                }
                let y = paint.scaled(x, v.slots[z as usize] as usize);
                sum_all += y;
                k_all += 1.0;
                if !paint.passes(x) {
                    continue;
                }
                sum += y;
                k += 1.0;
            }
        }
        if k > 0.0 {
            value = sum / k;
        }
        if k_all > 0.0 {
            share = k / k_all;
            all = sum_all / k_all;
        }
    }
    ramp(paint, value, share, all).map(|c| c * shade)
}

/// The colour (0-1) of the voxel met by one of `rays` x `rays` rays of a pixel.
pub fn color(v: &Voxels, paint: &Paint, p: &Projection, hit: &Hit, rays: u32) -> [f32; 3] {
    match hit.surface {
        Surface::Block => {}
        Surface::Wall { stretch, along } => return wall_color(v, paint, p, hit, (stretch, along), rays),
        Surface::Floor => {
            let colour = match paint.classes {
                Some(table) => {
                    let c = class_color(table, hit.value);
                    [c[0], c[1], c[2]]
                }
                None => lut_color(paint.lut, norm(paint.scaled(hit.value, hit.date), paint.range)),
            };
            return colour.map(|c| c * FLOOR_LIGHT);
        }
    }
    if let (Some(rgb), Some((_, range))) = (hit.rgb, paint.rgb) {
        return rgb.map(|x| norm(x, range));
    }
    let shown = paint.shown(v);
    let (lo, hi) = (shown.lo.map(|n| n as usize), shown.hi.map(|n| n as usize));
    let top = hi[2];
    let mut shade = match hit.axis {
        2 if p.d[2] < 0.0 => 1.0,
        2 => 0.70,
        0 => 0.80,
        _ => 0.90,
    };
    // on a side face, what a pixel covers of it: slots up it, columns (rows) along it
    let (mut tall, mut wide) = (0.0f32, 0.0f32);
    if hit.axis != 2 {
        let n = hit.axis;
        let m = 1 - n;
        let along = |step: [f32; 3], a: usize| (step[a] - p.d[a] * step[n] / p.d[n]).abs();
        tall = along(p.dx, 2).max(along(p.dy, 2));
        wide = along(p.dx, m).max(along(p.dy, m));
        if top - lo[2] <= LINE_SLOTS && tall < 0.25 {
            let line = (hit.at + 0.5).floor();
            if line >= lo[2] as f32 + 1.0
                && line <= top as f32 - 1.0
                && (hit.at - line).abs() < 0.5 * tall
                && !parts_plates(v.slots, line as usize)
            {
                shade *= LINE_LIGHT;
            }
        }
    }
    // a plate's own face, met from the space beside it: lit as a face of the box, however far inside it is
    let from = if p.d[2] < 0.0 { Some(hit.z + 1) } else { hit.z.checked_sub(1) };
    let open = hit.axis == 2 && from.is_some_and(|z| z >= lo[2] && z < top && v.slots[z] == PLATE_GAP);
    let depth = if open { 0.0 } else { hit.depth };
    if paint.show == Show::Gaps {
        let shade = shade * gap_light(depth);
        return WARM.map(|c| f32::from(c) / 255.0 * shade);
    }
    // (the first times: the date's colour in the face's light alone, so that from above they are a map of when)
    if let Some(f) = paint.first {
        return first_color(paint.lut, f.map[hit.y * v.w + hit.x]).map(|c| c * shade);
    }
    // the top of the slab under a break (an empty slot), seen through it: in its shadow, so the break reads as a
    // gap and not as a bright line (nodata's holes are left lit: a rotated footprint is seen inside the box too)
    let inside = hit.axis == 2 && depth > 1e-4;
    let shade = if inside && hit.z + 1 < top && v.slots[hit.z + 1] < 0 {
        shade * SHADOW
    } else if (paint.hides() || paint.of.is_change() && !paint.dim) && depth > 1e-4 {
        shade * filtered_light(depth, paint.of)
    } else if inside && paint.cut.is_some_and(|c| c <= paint.crop.map_or(u32::MAX, |b| b.hi[2])) {
        shade * CUT_SHADOW
    } else {
        shade
    };
    let mut value = hit.value;
    if let Some(table) = paint.classes {
        return class_light(table, value, v.changed(paint.of, hit.x, hit.y, hit.z), shade);
    }
    // where several dates fall within a pixel (and, once still, several columns): their mean around the hit, so
    // that dense series neither shimmer nor streak. The rays of a pixel share it between them.
    let n = rays.max(1) as f32;
    let count = (tall / n + 0.5).min(MAX_AVERAGE / n) as i32;
    let cols = if rays > 1 { (wide / n + 0.5).clamp(1.0, MAX_COLUMNS) as i32 } else { 1 };
    // where the others are dimmed: how much of what the pixel covers is in the range, and the mean of all of it
    let mut share = if paint.passes(value) { 1.0 } else { 0.0 };
    value = paint.scaled(value, hit.date);
    let mut all = value;
    if hit.axis != 2 && (count >= 2 || cols >= 2) {
        let count = count.max(1);
        let first = hit.z as i32 - count / 2;
        let m = usize::from(hit.axis == 0);
        let column = if hit.axis == 0 { hit.y } else { hit.x };
        let left = column as i32 - cols / 2;
        let (mut sum, mut k, mut sum_all, mut k_all) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        // (within the box: the side of a cropped one averages nothing outside it)
        for z in (first..first + count).filter(|&z| z >= lo[2] as i32 && (z as usize) < top) {
            if v.slots[z as usize] < 0 {
                continue;
            }
            for i in (left..left + cols).filter(|&i| i >= lo[m] as i32 && (i as usize) < hi[m]) {
                let (px, py) = if hit.axis == 0 { (hit.x, i as usize) } else { (i as usize, hit.y) };
                let x = v.quantity(paint.of, px, py, z as usize);
                if x.is_nan() {
                    continue;
                }
                let y = paint.scaled(x, v.slots[z as usize] as usize);
                sum_all += y;
                k_all += 1.0;
                if !paint.passes(x) {
                    continue;
                }
                sum += y;
                k += 1.0;
            }
        }
        if k > 0.0 {
            value = sum / k;
        }
        if k_all > 0.0 {
            share = k / k_all;
            all = sum_all / k_all;
        }
    }
    ramp(paint, value, share, all).map(|c| c * shade)
}

/// The cube drawn on the CPU as the shader draws it (RGBA, rows from the top), `rays` rays along each side of a
/// pixel: the reference of the tests.
pub fn render(v: &Voxels, paint: &Paint, p: &Projection, rays: u32) -> Vec<u8> {
    let (w, h) = (p.image[0] as usize, p.image[1] as usize);
    let n = rays.max(1);
    let mut out = Vec::with_capacity(w * h * 4);
    for py in 0..h {
        for px in 0..w {
            let mut sum = [0.0f32; 3];
            let mut met = 0.0f32;
            for j in 0..n {
                for i in 0..n {
                    let at = [
                        px as f32 + 0.5 + (i as f32 + 0.5) / n as f32 - 0.5,
                        py as f32 + 0.5 + (j as f32 + 0.5) / n as f32 - 0.5,
                    ];
                    let hit = walk(v, paint, p.origin(at), p.d);
                    met += if hit.is_some() { 1.0 } else { 0.0 };
                    let c = hit.map_or([paint.bg[0], paint.bg[1], paint.bg[2]], |hit| color(v, paint, p, &hit, n));
                    for (s, c) in sum.iter_mut().zip(c) {
                        *s += c;
                    }
                }
            }
            out.extend(sum.map(|s| (s / (n * n) as f32 * 255.0).round() as u8));
            let alpha = paint.bg[3] + (1.0 - paint.bg[3]) * met / (n * n) as f32;
            out.push((alpha * 255.0).round() as u8);
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------
// The GPU
// ---------------------------------------------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    o: [f32; 4],
    dx: [f32; 4],
    dy: [f32; 4],
    d: [f32; 4],
    size: [u32; 4],
    rgb: [i32; 4],
    range: [f32; 4],
    bg: [f32; 4],
    flags: [u32; 4],
    /// the values shown (lo, hi), and the same in the bricks' steps
    filter: [f32; 4],
    /// whether the block is cut at a date; the filter: 0 none, 1 the others hidden, 2 dimmed; the quantity
    more: [u32; 4],
    /// the box as it is cropped and cut: from the first voxels to the second (excluded)
    lo: [u32; 4],
    hi: [u32; 4],
    /// the curtain: its stretches, whether on, the floor's slot from 1 (0: no floor)
    wall: [u32; 4],
    /// a voxel's size on the ground (x, y), for the wall's light
    ground: [f32; 4],
    /// classes' changes: from, to (-1: any), and 0: not changes, 1: the changes alone, 2: the rest grey
    pair: [i32; 4],
    /// the ends of the curtain's stretches, in voxels
    stretches: [[f32; 4]; MAX_WALL],
}

/// One picture of the cube.
pub struct Picture<'a> {
    pub projection: Projection,
    /// the date of each slot, bottom to top (-1 or PLATE_GAP: nothing there): as many as the projection's shape has
    pub slots: &'a [i32],
    pub show: Show,
    /// what Values shows of a voxel (the classes and the composite are of Value only)
    pub of: Quantity,
    /// per slot, the calendar month (FromMonth), the date compared with (SinceSlot, -1: none) or the lowest slot
    /// looked at (ClassFirst); else empty
    pub refs: &'a [i32],
    /// of the changes of class, from this one to that one (-1: any)
    pub pair: [i32; 2],
    pub range: [f32; 2],
    pub cmap: usize,
    pub classes: Option<&'a GpuTexture>,
    pub rgb: Option<([usize; 3], [f32; 2])>,
    pub bg: [f32; 4],
    /// only the slots under this many are there (None: all)
    pub cut: Option<u32>,
    /// only this part of the box is there (None: all)
    pub crop: Option<Crop>,
    /// in Values, the values from the first to the second are the ones asked for (not for classes)
    pub filter: Option<[f32; 2]>,
    /// the others then drawn dimmed, the block staying whole; else they are see-through
    pub dim: bool,
    /// the curtain: instead of the block, a wall along this line on the ground (Paint::wall)
    pub wall: Option<&'a [[f32; 2]]>,
    /// with a curtain: the date whose image is on the floor
    pub floor: Option<usize>,
    /// in Values, each pixel's voxel of the first time alone (Paint::first)
    pub first: Option<&'a FirstTimes>,
    /// a range of its own for each date (Paint::ranges)
    pub ranges: Option<&'a [[f32; 2]]>,
    /// the values' range over every date, by which the bricks keep theirs (a value outside it is never skipped)
    pub span: [f32; 2],
    /// rays along each side of a pixel (1 while the camera moves, 2 when still)
    pub rays: u32,
    /// skip bricks with nothing to show (once every date is on the GPU: they are made then, and again when the
    /// slots or the texture change)
    pub bricks: bool,
}

struct Bricks {
    /// the texture of the dates, the slots and the values' range they are made from
    key: (u64, u64),
    view: wgpu::TextureView,
    /// bricks along x, y and the slots; the layers of them made so far
    count: [u32; 3],
    made: u32,
    bytes: usize,
}

/// The bricks' key: what they are made from.
fn brick_key(cube: &GpuCube, p: &Picture) -> (u64, u64) {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (p.slots, p.refs, p.of, p.pair).hash(&mut h);
    p.span.map(f32::to_bits).hash(&mut h);
    (cube.id, h.finish())
}

/// The monthly means' key: the texture of the dates, and the dates of each month.
fn means_key(cube: &GpuCube, slots: &[i32], months: &[i32]) -> (u64, u64) {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (slots, months).hash(&mut h);
    (cube.id, h.finish())
}

/// The slots as the shaders read them: the date, what the quantity needs, and the bits of the date's own range.
fn slot_pairs(slots: &[i32], refs: &[i32], ranges: Option<&[[f32; 2]]>) -> Vec<[i32; 4]> {
    let slot = |(k, &t): (usize, &i32)| {
        let own = ranges.zip(usize::try_from(t).ok()).map_or([0.0; 2], |(r, date)| own_range(r, date));
        let [lo, hi] = own.map(|v| v.to_bits() as i32);
        [t, refs.get(k).copied().unwrap_or(-1), lo, hi]
    };
    slots.iter().enumerate().map(slot).collect()
}

struct Means {
    key: (u64, u64),
    view: wgpu::TextureView,
    /// the 13 places and the dates by month (cube3d_means.wgsl)
    months: wgpu::Buffer,
    /// the rows of pixels made so far, of all of them
    made: u32,
    rows: u32,
    /// the dates the means read
    dates: u32,
    bytes: usize,
}

/// A colormap's or the bricks' range with a width.
fn widened(r: [f32; 2]) -> [f32; 2] {
    [r[0], if r[1] > r[0] { r[1] } else { r[0] + (r[0].abs() * 1e-6).max(1e-6) }]
}

/// The bricks along each axis, and whether this device has them.
fn brick_count(gpu: &Gpu, cube: &GpuCube, slots: &[i32]) -> ([u32; 3], bool) {
    let voxels = [cube.w, cube.h, slots.len() as u32];
    let count: [u32; 3] = std::array::from_fn(|a| voxels[a].div_ceil(BRICK[a]));
    // (OpenGL: bricks written there by wgpu 30 gave a wrong picture; the walk is the same without them)
    let has = !gpu.gl && !slots.is_empty() && count.iter().all(|&n| n <= gpu.device.limits().max_texture_dimension_3d);
    (count, has)
}

/// A submission about to be timed (`end` once it is made).
pub struct Started {
    since: Instant,
    /// when the GPU was through with what it had before
    before: Arc<OnceLock<Instant>>,
}

impl Started {
    /// Before the submission: anything written and not yet submitted (textures being uploaded) goes first, and is
    /// not counted.
    pub fn new(gpu: &Gpu) -> Started {
        gpu.queue.submit([]);
        let before = Arc::new(OnceLock::new());
        let at = before.clone();
        gpu.queue.on_submitted_work_done(move || {
            let _ = at.set(Instant::now());
        });
        Started { since: Instant::now(), before }
    }
}

/// A submission being timed without the interface waiting for it.
pub struct Timing(Arc<OnceLock<f64>>);

impl Timing {
    /// Times what was submitted after `started`: `ms` once the GPU is through with it, and `done` is then called
    /// (from another thread). `slowdown` over 1: as a GPU that many times slower would take, told as late.
    pub fn new(gpu: &Gpu, started: Started, slowdown: f64, done: impl FnOnce() + Send + 'static) -> Timing {
        let Started { since, before } = started;
        let ms = Arc::new(OnceLock::new());
        let end = Arc::new(OnceLock::new());
        let at = end.clone();
        gpu.queue.on_submitted_work_done(move || {
            let _ = at.set(Instant::now());
        });
        let (device, told) = (gpu.device.clone(), ms.clone());
        // (never uses GDAL: no need of janus_gdal::thread)
        #[allow(clippy::disallowed_methods)]
        std::thread::Builder::new()
            .name("cube timing".into())
            .spawn(move || {
                // polled, not waited for: a wait would hold wgpu's locks against the interface
                while end.get().is_none() && since.elapsed() < Duration::from_secs(10) {
                    if device.poll(wgpu::PollType::Poll).is_err() {
                        break;
                    }
                    let nap = (since.elapsed() / 20).clamp(Duration::from_micros(200), Duration::from_millis(4));
                    if end.get().is_none() {
                        std::thread::sleep(nap);
                    }
                }
                // from when the GPU could begin it: the work queued before it is not its cost
                let begun = before.get().map_or(since, |&b| b.max(since));
                let real = end.get().map_or_else(|| since.elapsed(), |e| e.saturating_duration_since(begun));
                // (both may be seen by the same poll)
                let real = real.max(Duration::from_micros(200));
                if slowdown > 1.0 {
                    std::thread::sleep(real.mul_f64(slowdown - 1.0).min(Duration::from_secs(10)));
                }
                let _ = told.set(real.as_secs_f64() * 1000.0 * slowdown.max(1.0));
                done();
            })
            .expect("thread");
        Timing(ms)
    }

    pub fn ms(&self) -> Option<f64> {
        self.0.get().copied()
    }
}

/// The cube's pipelines and what they keep on the GPU: made when first asked for.
/// What a picture is of, as its pipeline is compiled for it (the shader's overrides).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Variant {
    curtain: bool,
    first: bool,
    gaps: bool,
    classes: bool,
    /// each date in a range of its own
    own: bool,
    quantity: u32,
}

impl Variant {
    pub fn of(p: &Picture) -> Variant {
        Variant::new(p.show, p.of, p.classes.is_some(), p.ranges.is_some(), p.wall.is_some(), p.first.is_some())
    }

    pub fn new(show: Show, of: Quantity, classes: bool, own: bool, curtain: bool, first: bool) -> Variant {
        let gaps = show == Show::Gaps;
        let first = first && !gaps;
        // (in Gaps and in the block of the first times the values are not looked at; the curtain's floor shows them)
        let values = !gaps && (curtain || !first);
        Variant {
            curtain,
            first,
            gaps,
            classes: classes && (values || curtain),
            own: own && values,
            quantity: if values { of as u32 } else { 0 },
        }
    }

    /// The block's views of a series of classes or of values (`own`: each date in a range of its own), the likeliest
    /// to be asked for first.
    pub fn views(classes: bool, own: bool) -> Vec<Variant> {
        use Quantity::*;
        let changes: &[Quantity] =
            if classes { &[ClassBefore, ClassFirst] } else { &[FromMonth, SinceSlot, FromMean, SinceBefore] };
        let of = |show, q, first| Variant::new(show, q, classes, own && q == Value, false, first);
        let mut out = vec![of(Show::Values, Value, false), of(Show::Gaps, Value, false)];
        out.extend(changes.iter().map(|&q| of(Show::Values, q, false)));
        out.push(of(Show::Values, Value, true));
        out
    }
}

/// Makes the picture's pipelines, in any thread: a variant takes from a tenth of a second to seconds.
#[derive(Clone)]
pub struct Compiler {
    device: wgpu::Device,
    module: wgpu::ShaderModule,
    layout: wgpu::PipelineLayout,
}

impl Compiler {
    pub fn compile(&self, v: Variant) -> wgpu::RenderPipeline {
        let flag = f64::from;
        let constants = [
            ("CURTAIN", flag(u8::from(v.curtain))),
            ("FIRST", flag(u8::from(v.first))),
            ("GAPS", flag(u8::from(v.gaps))),
            ("CLASSES", flag(u8::from(v.classes))),
            ("OWN_RANGES", flag(u8::from(v.own))),
            ("QUANTITY", f64::from(v.quantity)),
        ];
        self.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cube3d"),
            layout: Some(&self.layout),
            vertex: wgpu::VertexState {
                module: &self.module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &self.module,
                entry_point: Some("fs"),
                compilation_options: wgpu::PipelineCompilationOptions { constants: &constants, ..Default::default() },
                targets: &[Some(wgpu::ColorTargetState {
                    format: TARGET_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        })
    }
}

pub struct Renderer {
    compiler: Compiler,
    pipelines: std::collections::HashMap<Variant, wgpu::RenderPipeline>,
    layout: wgpu::BindGroupLayout,
    brick_pipeline: wgpu::ComputePipeline,
    brick_layout: wgpu::BindGroupLayout,
    means_pipeline: wgpu::ComputePipeline,
    means_layout: wgpu::BindGroupLayout,
    no_first: wgpu::TextureView,
    /// the first times on the GPU, by their id
    firsts: Option<(u64, wgpu::TextureView)>,
    uniform: wgpu::Buffer,
    no_bricks: wgpu::TextureView,
    no_means: wgpu::TextureView,
    bricks: Option<Bricks>,
    means: Option<Means>,
    slots: Option<(Vec<[i32; 4]>, wgpu::Buffer)>,
}

fn means_texture(d: &wgpu::Device, [w, h]: [u32; 2], layers: u32) -> wgpu::TextureView {
    d.create_texture(&wgpu::TextureDescriptor {
        label: Some("cube monthly means"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: layers },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    })
    .create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

fn first_texture(d: &wgpu::Device, size: wgpu::Extent3d) -> wgpu::Texture {
    d.create_texture(&wgpu::TextureDescriptor {
        label: Some("cube first times"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Uint,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn brick_texture(d: &wgpu::Device, size: [u32; 3]) -> wgpu::Texture {
    d.create_texture(&wgpu::TextureDescriptor {
        label: Some("cube bricks"),
        size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: size[2] },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    })
}

impl Renderer {
    pub fn new(gpu: &Gpu) -> Renderer {
        Renderer::for_device(&gpu.device)
    }

    /// The same from the device alone, for a thread of its own: compiling the shaders takes most of a second on
    /// some backends.
    pub fn for_device(d: &wgpu::Device) -> Renderer {
        let frag = wgpu::ShaderStages::FRAGMENT;
        let compute = wgpu::ShaderStages::COMPUTE;
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let d2 = wgpu::TextureViewDimension::D2;
        let array = wgpu::TextureViewDimension::D2Array;
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cube3d"),
            entries: &[
                buffer_entry(0, frag, wgpu::BufferBindingType::Uniform, false),
                tex_entry(1, frag, array, false),
                tex_entry(2, frag, d2, false),
                buffer_entry(3, frag, read, false),
                tex_entry(4, frag, wgpu::TextureViewDimension::D3, false),
                tex_entry(5, frag, d2, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: frag,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                tex_entry(7, frag, d2, false),
                tex_entry(8, frag, array, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: frag,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: d2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cube3d"),
            source: wgpu::ShaderSource::Wgsl(include_str!("cube3d.wgsl").into()),
        });
        let pipeline_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cube3d"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let compiler = Compiler { device: d.clone(), module, layout: pipeline_layout };
        let brick_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cube bricks"),
            entries: &[
                tex_entry(0, compute, array, false),
                buffer_entry(1, compute, read, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: compute,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D3,
                    },
                    count: None,
                },
                tex_entry(3, compute, d2, false),
                buffer_entry(4, compute, wgpu::BufferBindingType::Uniform, false),
                tex_entry(5, compute, array, false),
            ],
        });
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cube bricks"),
            source: wgpu::ShaderSource::Wgsl(include_str!("cube3d_bricks.wgsl").into()),
        });
        let pipeline_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cube bricks"),
            bind_group_layouts: &[Some(&brick_layout)],
            immediate_size: 0,
        });
        let brick_pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cube bricks"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let means_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cube monthly means"),
            entries: &[
                tex_entry(0, compute, array, false),
                buffer_entry(1, compute, read, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: compute,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::R32Float,
                        view_dimension: array,
                    },
                    count: None,
                },
                buffer_entry(3, compute, wgpu::BufferBindingType::Uniform, false),
            ],
        });
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cube monthly means"),
            source: wgpu::ShaderSource::Wgsl(include_str!("cube3d_means.wgsl").into()),
        });
        let pipeline_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cube monthly means"),
            bind_group_layouts: &[Some(&means_layout)],
            immediate_size: 0,
        });
        let means_pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cube monthly means"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let uniform = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cube3d"),
            size: size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let no_bricks = brick_texture(d, [1, 1, 1]).create_view(&Default::default());
        let no_means = means_texture(d, [1, 1], 1);
        let one = wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 };
        let no_first = first_texture(d, one).create_view(&Default::default());
        Renderer {
            compiler,
            pipelines: Default::default(),
            layout,
            brick_pipeline,
            brick_layout,
            means_pipeline,
            means_layout,
            uniform,
            no_bricks,
            no_means,
            no_first,
            firsts: None,
            bricks: None,
            means: None,
            slots: None,
        }
    }

    /// For a thread that compiles what `has` says is missing.
    pub fn compiler(&self) -> Compiler {
        self.compiler.clone()
    }

    pub fn has(&self, v: Variant) -> bool {
        self.pipelines.contains_key(&v)
    }

    pub fn add(&mut self, v: Variant, pipeline: wgpu::RenderPipeline) {
        self.pipelines.insert(v, pipeline);
    }

    /// Bytes on the GPU besides the dates and the target: the bricks, the monthly means, the slots and the
    /// parameters.
    pub fn bytes(&self) -> usize {
        self.bricks.as_ref().map_or(0, |b| b.bytes)
            + self.means.as_ref().map_or(0, |m| m.bytes)
            + self.slots.as_ref().map_or(0, |s| s.0.len() * 16)
            + size_of::<Params>()
    }

    /// Whether the bricks are made (the last picture asked for could skip them).
    pub fn has_bricks(&self) -> bool {
        self.bricks.as_ref().is_some_and(|b| b.made == b.count[2])
    }

    /// Whether a picture with bricks can be drawn without making any first (also where there are none to be had).
    pub fn bricks_ready(&self, gpu: &Gpu, cube: &GpuCube, p: &Picture) -> bool {
        let key = brick_key(cube, p);
        // (a curtain reads none)
        p.wall.is_some()
            || p.of.is_change() && p.dim
            || !brick_count(gpu, cube, p.slots).1
            || self.bricks.as_ref().is_some_and(|b| b.key == key && b.made == b.count[2])
    }

    /// Whether the monthly means the picture reads are made (true where it reads none).
    pub fn means_ready(&self, cube: &GpuCube, p: &Picture) -> bool {
        p.of != Quantity::FromMonth
            || self.means.as_ref().is_some_and(|m| m.key == means_key(cube, p.slots, p.refs) && m.made == m.rows)
    }

    /// The monthly means thrown away (the data changed under them, or nothing reads them any more).
    pub fn drop_means(&mut self) {
        self.means = None;
    }

    /// Makes the next band of rows of the monthly means of these slots (`months`: the calendar month of each), of
    /// about `voxels` voxels (8 rows at least), in a submission of its own. Returns the voxels it reads (0: nothing
    /// left to make).
    pub fn make_means(&mut self, gpu: &Gpu, cube: &GpuCube, slots: &[i32], months: &[i32], voxels: u64) -> u64 {
        if slots.iter().any(|&t| t >= cube.t as i32) {
            return 0;
        }
        let d = &gpu.device;
        let key = means_key(cube, slots, months);
        if self.means.as_ref().is_none_or(|m| m.key != key) {
            let mut list = [0i32; 13];
            let mut dates = Vec::new();
            for (month, first) in (0..).zip(&mut list[..12]) {
                *first = 13 + dates.len() as i32;
                dates.extend(slots.iter().zip(months).filter(|&(&t, &m)| t >= 0 && m == month).map(|(&t, _)| t));
            }
            list[12] = 13 + dates.len() as i32;
            let n = dates.len() as u32;
            let mut all = list.to_vec();
            all.extend(dates);
            let months = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cube months"),
                contents: bytemuck::cast_slice(&all),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let view = means_texture(d, [cube.w, cube.h], 12);
            let bytes = cube.w as usize * cube.h as usize * 12 * 4;
            self.means = Some(Means { key, view, months, made: 0, rows: cube.h, dates: n.max(1), bytes });
        }
        let Some(means) = &mut self.means else { return 0 };
        if means.made >= means.rows {
            return 0;
        }
        let row = u64::from(cube.w) * u64::from(means.dates);
        // (whole workgroups, but for the last)
        let rows = ((voxels / row.max(1)).max(8) / 8 * 8).min(u64::from(means.rows - means.made)) as u32;
        let band = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cube months band"),
            contents: bytemuck::cast_slice(&[means.made, rows, crate::NAN_BITS, 0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let dates = cube.texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cube monthly means"),
            layout: &self.means_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&dates) },
                wgpu::BindGroupEntry { binding: 1, resource: means.months.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&means.view) },
                wgpu::BindGroupEntry { binding: 3, resource: band.as_entire_binding() },
            ],
        });
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cube monthly means"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.means_pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(cube.w.div_ceil(8), rows.div_ceil(8), 1);
        }
        gpu.queue.submit([enc.finish()]);
        means.made += rows;
        row * u64::from(rows)
    }

    fn upload_slots(&mut self, d: &wgpu::Device, slots: &[i32], refs: &[i32], ranges: Option<&[[f32; 2]]>) {
        let pairs = slot_pairs(slots, refs, ranges);
        if self.slots.as_ref().is_none_or(|s| s.0 != pairs) {
            let buffer = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cube slots"),
                contents: bytemuck::cast_slice(&pairs),
                usage: wgpu::BufferUsages::STORAGE,
            });
            self.slots = Some((pairs, buffer));
        }
    }

    /// Makes the next slab of the bricks of what the picture shows (its texture, slots, quantity and range of
    /// values), of about `voxels` voxels (a layer of bricks at least), in a submission of its own. Returns the
    /// voxels it reads (0: nothing left to make, or the monthly means are not made yet).
    pub fn make_bricks(&mut self, gpu: &Gpu, cube: &GpuCube, p: &Picture, voxels: u64) -> u64 {
        let (count, has) = brick_count(gpu, cube, p.slots);
        if !has
            || p.wall.is_some()
            || p.of.is_change() && p.dim
            || p.slots.iter().any(|&t| t >= cube.t as i32)
            || !self.means_ready(cube, p)
        {
            return 0;
        }
        let d = &gpu.device;
        let key = brick_key(cube, p);
        if self.bricks.as_ref().is_none_or(|b| b.key != key) {
            let view = brick_texture(d, count).create_view(&Default::default());
            let bytes = count.iter().map(|&n| n as usize).product::<usize>() * 4;
            self.bricks = Some(Bricks { key, view, count, made: 0, bytes });
        }
        self.upload_slots(d, p.slots, p.refs, p.ranges);
        let (Some(bricks), Some((_, slots))) = (&mut self.bricks, &self.slots) else { return 0 };
        if bricks.made >= count[2] {
            return 0;
        }
        let layer = u64::from(cube.w) * u64::from(cube.h) * u64::from(BRICK[2]);
        let layers = (voxels / layer.max(1)).clamp(1, u64::from(count[2] - bricks.made)) as u32;
        let [lo, hi] = widened(p.span);
        let slab = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cube slab"),
            contents: bytemuck::cast_slice(&[
                bricks.made,
                layers,
                p.of as u32,
                crate::NAN_BITS,
                lo.to_bits(),
                hi.to_bits(),
                p.pair[0] as u32,
                p.pair[1] as u32,
            ]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let dates = cube.texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let stats = cube.stats[0].create_view(&Default::default());
        let means = self.means.as_ref().filter(|_| p.of == Quantity::FromMonth).map_or(&self.no_means, |m| &m.view);
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cube bricks"),
            layout: &self.brick_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&dates) },
                wgpu::BindGroupEntry { binding: 1, resource: slots.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&bricks.view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&stats) },
                wgpu::BindGroupEntry { binding: 4, resource: slab.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(means) },
            ],
        });
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cube bricks"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.brick_pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(count[0].div_ceil(4), count[1].div_ceil(4), layers.div_ceil(4));
        }
        gpu.queue.submit([enc.finish()]);
        bricks.made += layers;
        layer * u64::from(layers)
    }

    /// The bricks thrown away, to be made again: also for the caller to do when the statistics over time (which
    /// say which pixels can have gaps) were computed again.
    pub fn drop_bricks(&mut self) {
        self.bricks = None;
    }

    /// Draws the picture into target `slot` of `size` pixels (made if needed), making first any monthly means and
    /// bricks it asks for and does not have.
    pub fn draw(&mut self, gpu: &mut Gpu, slot: i32, size: [u32; 2], cube: &GpuCube, p: &Picture) {
        if p.of == Quantity::FromMonth {
            while self.make_means(gpu, cube, p.slots, p.refs, SLAB) > 0 {}
        }
        if p.bricks {
            while self.make_bricks(gpu, cube, p, SLAB) > 0 {}
        }
        self.draw_rows(gpu, slot, size, cube, p, None);
    }

    /// Draws `rows` of the picture (None: all of it) into target `slot`, the rows outside them kept; the first row
    /// clears the target. Bricks only if they are made already; nothing without the monthly means it reads. Whether
    /// anything was submitted.
    pub fn draw_rows(
        &mut self,
        gpu: &mut Gpu,
        slot: i32,
        size: [u32; 2],
        cube: &GpuCube,
        p: &Picture,
        rows: Option<Range<u32>>,
    ) -> bool {
        let voxels = p.projection.shape.voxels;
        if p.slots.is_empty() || voxels != [cube.w, cube.h, p.slots.len() as u32] {
            return false;
        }
        if p.slots.iter().any(|&t| t >= cube.t as i32) || !self.means_ready(cube, p) {
            return false;
        }
        // (compiled here where the caller did not see to it beforehand)
        let variant = Variant::of(p);
        if !self.has(variant) {
            self.add(variant, self.compiler.compile(variant));
        }
        gpu.ensure_target(slot, size);
        let rows = rows.map(|r| r.start.min(size[1])..r.end.min(size[1]));
        if rows.as_ref().is_some_and(|r| r.is_empty()) {
            return false;
        }
        let cmap = gpu.colormap(p.cmap);
        let Some(target) = gpu.targets.get(&slot) else { return false };
        let d = &gpu.device;
        let mut enc = d.create_command_encoder(&Default::default());
        self.upload_slots(d, p.slots, p.refs, p.ranges);
        let Some((_, slots)) = &self.slots else { return false };
        let view = cube.texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let stats = cube.stats[0].create_view(&Default::default());
        let key = brick_key(cube, p);
        // (with the unchanged grey every voxel is there: nothing to skip)
        let skips = p.bricks && !(p.of.is_change() && p.dim);
        let bricks = self.bricks.as_ref().filter(|b| skips && b.key == key && b.made == b.count[2]);
        let pr = &p.projection;
        let wide = |v: [f32; 3]| [v[0], v[1], v[2], 0.0];
        let fix = |r: [f32; 2]| [r[0], if r[1] > r[0] { r[1] } else { r[0] + 1e-6 }];
        let range = fix(p.range);
        let shown = p.filter.filter(|_| p.show == Show::Values && p.classes.is_none());
        let [lo, hi] = shown.unwrap_or([0.0; 2]);
        let span = widened(p.span);
        let step = |v: f32| (v - span[0]) / (span[1] - span[0]) * 255.0;
        let part = Crop::shown(p.crop, p.cut, voxels);
        let cut = p.cut.is_some_and(|c| c <= p.crop.map_or(u32::MAX, |b| b.hi[2]));
        let (rgb, rgb_range) = match p.rgb {
            Some((t, r)) if t.iter().all(|&t| t < cube.t as usize) => {
                ([t[0] as i32, t[1] as i32, t[2] as i32, 1], fix(r))
            }
            _ => ([0; 4], [0.0, 1.0]),
        };
        let mut stretches = [[0.0f32; 4]; MAX_WALL];
        let mut count = 0;
        for (to, ends) in stretches.iter_mut().zip(p.wall.unwrap_or_default().windows(2)) {
            *to = [ends[0][0], ends[0][1], ends[1][0], ends[1][1]];
            count += 1;
        }
        let floor = p.floor.and_then(|date| p.slots.iter().position(|&t| t == date as i32));
        let floor = floor.map_or(0, |z| z as u32 + 1);
        if let Some(f) = p.first.filter(|f| self.firsts.as_ref().is_none_or(|t| t.0 != f.id)) {
            if f.map.len() != (cube.w * cube.h) as usize {
                return false;
            }
            let size = wgpu::Extent3d { width: cube.w, height: cube.h, depth_or_array_layers: 1 };
            let texture = first_texture(d, size);
            let layout =
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(cube.w * 4), rows_per_image: None };
            gpu.queue.write_texture(texture.as_image_copy(), bytemuck::cast_slice(&f.map), layout, size);
            self.firsts = Some((f.id, texture.create_view(&Default::default())));
        }
        let voxel = pr.shape.voxel_size();
        let params = Params {
            o: wide(pr.o),
            dx: wide(pr.dx),
            dy: wide(pr.dy),
            d: wide(pr.d),
            size: [voxels[0], voxels[1], voxels[2], crate::NAN_BITS],
            rgb,
            range: [range[0], range[1], rgb_range[0], rgb_range[1]],
            bg: p.bg,
            flags: [
                u32::from(p.show == Show::Gaps),
                u32::from(p.classes.is_some()),
                u32::from(bricks.is_some()),
                p.rays.clamp(1, 4),
            ],
            filter: [lo, hi, step(lo), step(hi)],
            more: [u32::from(cut), shown.map_or(0, |_| 1 + u32::from(p.dim)), p.of as u32, 0],
            lo: [part.lo[0], part.lo[1], part.lo[2], 0],
            hi: [part.hi[0], part.hi[1], part.hi[2], 0],
            wall: [count, u32::from(p.wall.is_some()), floor, u32::from(p.first.is_some())],
            ground: [voxel[0], voxel[1], 0.0, 0.0],
            pair: [p.pair[0], p.pair[1], if p.of.is_change() { 1 + i32::from(p.dim) } else { 0 }, 0],
            stretches,
        };
        gpu.queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&params));
        let bricks_view = bricks.map_or(&self.no_bricks, |b| &b.view);
        let means = self.means.as_ref().filter(|_| p.of == Quantity::FromMonth).map_or(&self.no_means, |m| &m.view);
        let tv = wgpu::BindingResource::TextureView;
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cube3d"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: tv(&view) },
                wgpu::BindGroupEntry { binding: 2, resource: tv(&stats) },
                wgpu::BindGroupEntry { binding: 3, resource: slots.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: tv(bricks_view) },
                wgpu::BindGroupEntry { binding: 5, resource: tv(&cmap.view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&gpu.linear_sampler) },
                wgpu::BindGroupEntry { binding: 7, resource: tv(&p.classes.unwrap_or(&gpu.dummy_rgba).view) },
                wgpu::BindGroupEntry { binding: 8, resource: tv(means) },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: tv(self.firsts.as_ref().filter(|_| p.first.is_some()).map_or(&self.no_first, |t| &t.1)),
                },
            ],
        });
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("cube3d"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: if rows.as_ref().is_some_and(|r| r.start > 0) {
                            wgpu::LoadOp::Load
                        } else {
                            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
                        },
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipelines[&variant]);
            pass.set_bind_group(0, &group, &[]);
            if let Some(r) = &rows {
                pass.set_scissor_rect(0, r.start, size[0].max(1), r.end - r.start);
            }
            pass.draw(0..3, 0..1);
        }
        gpu.queue.submit([enc.finish()]);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape() -> Shape {
        Shape::new([40, 30, 12], [4000.0, 3000.0], 0.7)
    }

    #[test]
    fn projected_points_are_on_their_rays() {
        let shape = shape();
        for (az, el) in [(135.0, 35.0), (10.0, -20.0), (180.0, 90.0), (90.0, 0.0), (300.0, 62.0)] {
            let mut camera = Camera::looking_from(az, el);
            camera.zoom = 1.7;
            camera.pan = [0.1, -0.05];
            let p = Projection::new(&camera, &shape, [640.0, 400.0]);
            for v in [[0.0, 0.0, 0.0], [40.0, 30.0, 12.0], [7.5, 21.0, 3.25]] {
                let o = p.origin(p.project(v));
                // the distance in the world from the point to the ray
                let (w, a) = (shape.world(v), shape.world(o));
                let far = shape.world(std::array::from_fn(|k| o[k] + p.d[k]));
                let f: [f32; 3] = std::array::from_fn(|k| far[k] - a[k]);
                let q: [f32; 3] = std::array::from_fn(|k| w[k] - a[k]);
                let along = dot(q, f) / dot(f, f);
                let off: [f32; 3] = std::array::from_fn(|k| q[k] - f[k] * along);
                assert!(dot(off, off).sqrt() < 1e-3, "az {az} el {el} {v:?}: {off:?}");
                assert!(along > 0.0, "the point is in front of the origin");
            }
        }
    }

    #[test]
    fn the_preset_views_look_the_right_way() {
        let shape = shape();
        let p = Projection::new(&Camera::top(), &shape, [400.0, 400.0]);
        // east is right, north is up
        assert!(p.project([40.0, 15.0, 12.0])[0] > p.project([0.0, 15.0, 12.0])[0]);
        assert!(p.project([20.0, 0.0, 12.0])[1] < p.project([20.0, 30.0, 12.0])[1]);
        let p = Projection::new(&Camera::south(), &shape, [400.0, 400.0]);
        assert!(p.project([40.0, 30.0, 0.0])[0] > p.project([0.0, 30.0, 0.0])[0]);
        assert!(p.project([0.0, 30.0, 12.0])[1] < p.project([0.0, 30.0, 0.0])[1]);
        let p = Projection::new(&Camera::east(), &shape, [400.0, 400.0]);
        // from the east, north is right
        assert!(p.project([40.0, 0.0, 0.0])[0] > p.project([40.0, 30.0, 0.0])[0]);
    }

    #[test]
    fn zoom_keeps_the_point_under_the_pointer() {
        let shape = shape();
        let p = Projection::new(&Camera::isometric(), &shape, [500.0, 300.0]);
        let v = [40.0, 30.0, 12.0];
        let at = p.project(v);
        let q = Projection::new(&p.zoomed_at(2.5, at), &shape, [500.0, 300.0]);
        let got = q.project(v);
        assert!((got[0] - at[0]).abs() < 0.01 && (got[1] - at[1]).abs() < 0.01, "{at:?} {got:?}");
        let r = Projection::new(&p.panned([12.0, -7.0]), &shape, [500.0, 300.0]);
        let moved = r.project(v);
        assert!((moved[0] - at[0] - 12.0).abs() < 0.01 && (moved[1] - at[1] + 7.0).abs() < 0.01);
    }

    #[test]
    fn slots_of_a_series_and_of_a_spectrum() {
        assert_eq!(axis_slots(&[(0, 3)], false, 2), [Some(0), Some(1), Some(2)]);
        // the shortest wavelength (the first band) on top, the break between the runs
        assert_eq!(axis_slots(&[(0, 2), (2, 3)], true, 1), [Some(2), None, Some(1), Some(0)]);
    }

    #[test]
    fn the_first_time_of_each_pixel() {
        // 4 pixels, 4 dates: a value reached at the third date; there from the start, past a gap; never; no value
        let dates: [[f32; 4]; 4] = [
            [1.0, f32::NAN, 1.0, f32::NAN],
            [2.0, 5.0, 1.0, f32::NAN],
            [6.0, 5.0, f32::NAN, f32::NAN],
            [7.0, 1.0, 2.0, f32::NAN],
        ];
        let layers: Vec<&[f32]> = dates.iter().map(|d| d.as_slice()).collect();
        let slots = [0, 1, 2, 3];
        let v = Voxels { w: 4, h: 1, slots: &slots, layers: &layers, refs: &[], pair: [-1; 2], base: &|_, _| f32::NAN };
        let run = |of, range, lo| {
            let mut map = vec![NO_FIRST; 4];
            let part = Crop { lo: [0, 0, lo], hi: [4, 1, 4] };
            let pixels = first_rows(&v, of, range, None, part, &[0, 85, 170, 255], 1, 0..1, &mut map);
            FirstTimes::new(map, pixels)
        };
        let first = run(Quantity::Value, Some([4.0, 9.0]), 0);
        assert_eq!((first.pixels, first.at(0), first.at(1)), (3, Some((2, false)), Some((1, true))));
        assert_eq!((first.at(2), first.at(3), first.tally()), (None, None, (1, 1, Some(2))));
        assert_eq!(first.map[0] >> 16 & 0xff, 170);
        // cropped from the third date: pixel 0 is there at the start
        assert_eq!(run(Quantity::Value, Some([4.0, 9.0]), 2).at(0), Some((2, true)));
        // a change has its date, never "already there"
        let changed = run(Quantity::SinceBefore, Some([1.0, 9.0]), 0);
        assert_eq!((changed.at(0), changed.at(2), changed.tally().1), (Some((1, false)), Some((3, false)), 0));
    }

    #[test]
    fn the_first_time_of_dates_in_a_row() {
        // a pixel a column, 6 dates: a gap inside the run; broken, then a run; a run cut short by the end; from the
        // first date
        let n = f32::NAN;
        let pixels = [
            [1.0, 5.0, n, 5.0, 5.0, 1.0],
            [5.0, 1.0, 5.0, 5.0, 5.0, 1.0],
            [1.0, 1.0, 1.0, 1.0, 5.0, 5.0],
            [5.0, 5.0, 5.0, 1.0, 1.0, 1.0],
        ];
        let dates: Vec<[f32; 4]> = (0..6).map(|t| std::array::from_fn(|p| pixels[p][t])).collect();
        let layers: Vec<&[f32]> = dates.iter().map(|d| d.as_slice()).collect();
        let slots = [0, 1, 2, 3, 4, 5];
        let v = Voxels { w: 4, h: 1, slots: &slots, layers: &layers, refs: &[0; 6], pair: [-1; 2], base: &|_, _| n };
        let found = |of, range, run| {
            let mut map = vec![NO_FIRST; 4];
            let part = Crop { lo: [0, 0, 0], hi: [4, 1, 6] };
            first_rows(&v, of, range, None, part, &[0; 6], run, 0..1, &mut map);
            let f = FirstTimes::new(map, 4);
            [f.at(0), f.at(1), f.at(2), f.at(3)]
        };
        let (new, was) = (|z| Some((z, false)), |z| Some((z, true)));
        let high = Some([4.0, 9.0]);
        assert_eq!(found(Quantity::Value, high, 1), [new(1), was(0), new(4), was(0)]);
        // the gap neither counts nor breaks it; two dates at the end are not three
        assert_eq!(found(Quantity::Value, high, 3), [new(1), new(2), None, was(0)]);
        assert_eq!(found(Quantity::Value, high, 4), [None; 4]);
        // classes changed to: from one that lasted as long to one that does (not pixel 1's date away and back)
        assert_eq!(found(Quantity::ClassBefore, None, 1), [new(1), new(1), new(4), new(3)]);
        assert_eq!(found(Quantity::ClassBefore, None, 2), [None, None, new(4), new(3)]);
        assert_eq!(found(Quantity::ClassBefore, None, 3), [None, None, None, new(3)]);
        // since the first date, pixel 1 is back to its class after one date
        assert_eq!(found(Quantity::ClassFirst, None, 3), [new(1), None, None, new(3)]);
    }

    #[test]
    fn a_lasting_change_passes_over_a_wrong_date() {
        // 3 3 24 15 15 3 3: a wrong date at the change, then the change back
        let dates: Vec<[f32; 1]> = [3.0, 3.0, 24.0, 15.0, 15.0, 3.0, 3.0].map(|v| [v]).to_vec();
        let layers: Vec<&[f32]> = dates.iter().map(|d| d.as_slice()).collect();
        let slots = [0, 1, 2, 3, 4, 5, 6];
        let found = |pair, shown, run| {
            let v = Voxels { w: 1, h: 1, slots: &slots, layers: &layers, refs: &[], pair, base: &|_, _| f32::NAN };
            lasting_change(&v, None, [0, 0], shown, run)
        };
        assert_eq!(found([-1; 2], 0..7, 2), Some(3));
        assert_eq!(found([3, 15], 0..7, 2), Some(3));
        assert_eq!(found([24, 15], 0..7, 2), None);
        assert_eq!(found([15, 3], 0..7, 2), Some(5));
        // cropped from the change up: what the class was is under the crop
        assert_eq!((found([-1; 2], 3..7, 2), found([-1; 2], 4..7, 2)), (Some(3), Some(5)));
        assert_eq!(found([-1; 2], 0..7, 3), None);
    }

    #[test]
    fn changes_of_class_skip_gaps() {
        // one pixel: class 3, a gap, 3, 15, a plate's space, a gap, 15, 24
        let values = [3.0, f32::NAN, 3.0, 15.0, f32::NAN, 15.0, 24.0];
        let layers: Vec<[f32; 1]> = values.iter().map(|&v| [v]).collect();
        let refs: Vec<&[f32]> = layers.iter().map(|l| l.as_slice()).collect();
        let slots = [0, 1, 2, 3, PLATE_GAP, 4, 5, 6];
        let found = |of, needed: &[i32], pair| {
            let v = Voxels { w: 1, h: 1, slots: &slots, layers: &refs, refs: needed, pair, base: &|_, _| f32::NAN };
            let at = |z| (v.quantity(of, 0, 0, z), z);
            (0..slots.len()).map(at).filter(|q| !q.0.is_nan()).map(|(q, z)| (z, q)).collect::<Vec<_>>()
        };
        assert_eq!(found(Quantity::ClassBefore, &[], [-1; 2]), [(3, 15.0), (7, 24.0)]);
        assert_eq!(found(Quantity::ClassBefore, &[], [15, -1]), [(7, 24.0)]);
        assert_eq!(found(Quantity::ClassBefore, &[], [-1, 15]), [(3, 15.0)]);
        assert!(found(Quantity::ClassBefore, &[], [24, 3]).is_empty());
        // since the first: everything that is not class 3
        assert_eq!(found(Quantity::ClassFirst, &[0; 8], [-1; 2]), [(3, 15.0), (6, 15.0), (7, 24.0)]);
        // from slot 1, a gap: the first valid one is slot 2's
        assert_eq!(found(Quantity::ClassFirst, &[1; 8], [3, 24]), [(7, 24.0)]);
        // from slot 5, a gap: 15 is the first
        assert_eq!(found(Quantity::ClassFirst, &[5; 8], [-1; 2]), [(7, 24.0)]);
    }

    #[test]
    fn plates_part_every_date() {
        let (a, b, c) = (Some(0), Some(1), Some(2));
        assert_eq!(plate_slots(&[(0, 3)], false, 2, 4), [a, None, None, b, None, None, c]);
        // a spectrum: the first band on top, a wider space at its break
        assert_eq!(plate_slots(&[(0, 2), (2, 3)], true, 1, 2), [c, None, None, b, None, a]);
        assert_eq!(plate_slots(&[(0, 1)], false, 2, 4), [a]);
        assert!(plate_slots(&[(0, 0)], false, 2, 4).is_empty());
    }
}
