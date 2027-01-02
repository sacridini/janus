//! Analysis > Cube: the series (x, y, date) or the spectrum (x, y, wavelength) as an opaque block, to see what is
//! in it before an analysis. The block is drawn by janus_gpu::cube3d from the dates already on the GPU into a
//! target of its own, and only when something changed; its edges, ticks and labels are egui's, from the same
//! projection. Values: every valid voxel in the map's colours. Gaps: only the nodata of pixels that have a value
//! at some date. Equal steps between dates, the newest on top; a spectrum's shortest wavelength on top, its RGB
//! composite on that face, empty where it breaks. With few dates each one is a plate of its own, apart from the
//! others, so that its image is seen. Anomaly: each value less the mean of its calendar month or of its
//! pixel; Change: less the value a year or a date before (cube_quantity.rs); both in the map's diverging colours.
//!
//! The block is linked to the rest of Janus: the date (band) the map shows is marked on it (cube_date.rs), dragged
//! there or picked with a click on a voxel; the block can be cut at it, its top then that image. The map's value
//! highlight is the block's filter (cube_values.rs): what is outside it is see-through here and dimmed on the map
//! (the anomaly from the mean shares the map's anomaly one; the other anomalies and the changes keep their own).
//! With classes the filter is the list of them, the legend's visibility (cube_classes.rs).
//!
//! The block is cropped, made the map's ROI and marked with the pins in cube_place.rs; the map's transect is a wall
//! in it (cube_curtain.rs).
//!
//! The block is made of the series' overview or, with "Full resolution", of the cropped area's own pixels read
//! from the files (cube_detail.rs).
//!
//! So that a slow GPU does not stutter, no submission is longer than a few ms (janus_gpu::cube_quality): the
//! submissions are timed without waiting for them, one at a time; while the camera moves the picture is drawn
//! smaller as needed; once still it is refined in bands at full size; the bricks are made in slabs. Nothing is drawn
//! again once the still picture is whole. JANUS_CUBE_SLOWDOWN=N takes the GPU for N times slower, to see here what a
//! slow one does. `--measure-cube` times the drawing.

use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

use egui::{Align2, Color32, PointerButton, Pos2, Rect, Response, Sense, Shape, Stroke, Ui, pos2, vec2};
use janus_cache::Overview;
use janus_cube::CubeInfo;
use janus_cube::multidim::format_g;
use janus_gpu::cube_quality::{self, BUDGET_MS, Quality};
use janus_gpu::cube3d::{
    self, Camera, Crop, FirstTimes, Paint, Picture, Projection, Quantity, Renderer, Show, Started, Surface, Timing,
    Variant, WARM,
};
use janus_gpu::{CLASS_LUT_SIZE, GpuTexture, Mode, colormaps};

use crate::analysis::{colour_scale, colour_scale_width, percent};
use crate::app::State;
use crate::cube_date::{self, Mark};
use crate::cube_profile::{self, Profile};
use crate::cube_quantity::{self, View};
use crate::cube_values::{Asked, FilterStyle, SAMPLE, Values, ValuesJob, signed, unit};
use crate::display::{range_label, stretch_range};
use crate::map::body_font;
use crate::theme;
use export::Ink;

#[path = "cube_areas.rs"]
mod areas;
#[path = "cube_bands.rs"]
pub(crate) mod bands;
#[path = "cube_classes.rs"]
mod classes;
#[path = "cube_curtain.rs"]
mod curtain;
#[path = "cube_detail.rs"]
mod detail;
#[path = "cube_export.rs"]
pub(crate) mod export;
#[path = "cube_first.rs"]
mod first;
#[path = "cube_place.rs"]
mod place;
#[path = "cube_summary_ui.rs"]
mod summary_ui;

pub use detail::Full;

/// Analysis' tab of the cube.
pub const TAB: usize = 13;
/// The targets the block is drawn into: one shown while the next is drawn in the other.
pub const CUBE_SLOTS: [i32; 2] = [97, 95];
/// The camera is taken for moving this long after its last change: one ray a pixel meanwhile.
const MOVING: Duration = Duration::from_millis(200);
const LONG: Color32 = Color32::from_rgb(255, 153, 51);
/// With this many dates or fewer each one is labelled, where the labels fit.
const FEW_DATES: usize = 12;
/// With 2 to this many dates (bands of a spectrum) each one can be a plate of its own; up to PLATES_ALONE it is
/// unless turned off (with more, only the top one is seen whole).
const PLATES: std::ops::RangeInclusive<usize> = 2..=12;
const PLATES_ALONE: usize = 8;
/// The empty slots between two plates (a plate is thin beside them); twice as many at a spectrum's break.
const PLATE_SPACE: usize = 5;
/// The block's height, as a share of the shorter side of its ground: of the solid block, and of each plate.
const HEIGHT: f32 = 0.7;
const PLATE_HEIGHT: f32 = 0.5;
/// With this many slots or fewer the values outside the filter start hidden; above, dimmed (the block whole): with
/// many dates every pixel has some value inside, and hiding the others leaves a solid block that tells nothing.
const FEW_SLOTS: usize = 60;
/// An anomaly's or a change's colours saturate at this share of the sample at each end. With the 2 % of the map's
/// stretches a scene-wide anomaly (a drought, a few hundredths) stays near the diverging colormap's pale middle on
/// the block's sides.
const COLOUR_TAIL: f64 = 0.05;

/// A filter asked for on the command line, set once the values are there.
#[derive(Clone, Copy)]
enum Wanted {
    Range([f32; 2]),
    /// the 2 % at the low end, or the high one
    Tail(bool),
}

/// The map's mode whose highlight is the filter of what is shown: the values' and the anomaly's from the mean.
fn shared_mode(of: Quantity) -> Option<Mode> {
    match of {
        Quantity::Value => Some(Mode::Value),
        Quantity::FromMean => Some(Mode::Anomaly),
        _ => None,
    }
}

pub struct CubeView {
    pub view: View,
    /// the anomaly from the pixel's mean (else from the same time of year), once the user chose; None: by the dates
    pub from_mean: Option<bool>,
    /// the change since the date before (else since a year before), once the user chose; None: by the dates
    pub since_before: Option<bool>,
    /// of classes, the change since the first date shown (else since the date before)
    pub since_first: bool,
    /// of classes' changes, the ones shown: from this class to that one (-1: any), and the series they were chosen on
    pub pair: [i32; 2],
    /// of each pixel, the first time alone (cube_first.rs), and where its box was drawn last (the self-test's)
    pub first: bool,
    /// the dates in a row each quantity's first time is asked to hold for (None: its usual number, first::run_of)
    pub runs: [Option<usize>; 7],
    firsts: ValuesJob<first::Found>,
    pub seen_first: Rect,
    /// where the area by class was drawn last (the self-test's pointer)
    pub seen_areas: Rect,
    /// where From, To and the first suggested change were drawn last (the same)
    pub seen_pair: [Rect; 3],
    /// the block's height, as a share of the shorter side of its ground, once the user set it; None: by what is shown
    pub height: Option<f32>,
    /// the data the height was set on
    height_of: Option<u64>,
    /// each date a plate of its own, once the user chose; None: by the number of dates
    pub plates: Option<bool>,
    /// where the Plates button was drawn last (the self-test's pointer)
    pub seen_plates: Rect,
    /// the list of classes (cube_classes.rs)
    pub classes: classes::Classes,
    /// the card of what the series is (cube_summary_ui.rs)
    pub summary: summary_ui::Summary,
    /// the steps already said (trace)
    traced: Vec<&'static str>,
    pub camera: Camera,
    /// the slices above the date shown hidden
    pub cut: bool,
    /// the values outside the filter see-through (else dimmed), once the user chose; None: by the number of slots.
    /// This and the next two by Quantity
    pub hide: [Option<bool>; 7],
    /// each quantity's filter (the values' and the anomaly's from the mean as the map's highlight leaves them)
    pub filters: [Option<[f32; 2]>; 7],
    /// a sample of each quantity's values, for its filter's histogram and its range
    values: [ValuesJob; 7],
    /// the same of a cropped block's columns and rows, for the histogram (the colours keep the whole's range)
    area_values: [ValuesJob; 7],
    /// a range a date (cube_bands.rs)
    own_ranges: ValuesJob<bands::Taken>,
    /// the crop, its handles (cube_place.rs)
    pub place: place::Place,
    /// the transect as a wall (cube_curtain.rs)
    pub curtain: curtain::Curtain,
    /// --analysis cube:full: the crop read at full resolution once it is there (cube_detail.rs)
    wants_full: bool,
    /// when the tab was drawn last
    drawn: Option<Instant>,
    /// the mode of the map's highlight when last looked at, and the quantity shown then
    highlight_seen: Option<Mode>,
    shown_of: Quantity,
    wanted: Option<Wanted>,
    /// what the GPU takes of the monthly means
    means_quality: Quality,
    /// the pipelines, made in a thread of their own when the tab is first opened, and that thread's answer
    renderer: Option<Renderer>,
    renderer_rx: Option<Receiver<Renderer>>,
    /// the pipeline of a view being compiled in a thread
    compiling: Option<Receiver<(Variant, wgpu::RenderPipeline)>>,
    /// the values' least and largest over every date (by the statistics they were taken from)
    span: Option<((u64, u64), [f32; 2])>,
    /// the date's mark being dragged
    date_drag: Option<DateDrag>,
    /// the date before the last click on the block, and when: a double click gives it back
    clicked: Option<(f64, usize)>,
    /// where the block, the filter's histogram and its first tail button were drawn last (the self-test's pointer)
    pub seen_canvas: Rect,
    pub seen_values: Rect,
    pub seen_tail: Rect,
    /// the time profile beside the block
    pub profile: Profile,
    /// what the GPU takes and what is drawn at once
    quality: Quality,
    /// the picture shown
    front: Option<Front>,
    /// the submission the GPU has (never more than one)
    job: Option<Job>,
    /// the still picture under way
    refine: Option<Refine>,
    /// the still picture of what is asked for is shown whole
    settled: bool,
    /// the statistics the bricks were made with (which data's, and their number)
    bricks_stats: Option<(u64, u64)>,
    /// JANUS_CUBE_SLOWDOWN: the GPU taken for this many times slower
    slowdown: f64,
    /// the panel asked for in a window of its own (app.rs)
    pub own_window: bool,
    moved: Option<Instant>,
    /// the image's ground (the cube's id, its width and height, whether north is up)
    ground: Option<(u64, [f64; 2], bool)>,
    /// the values' range when the map has none for every date, and the composite's (by what they were taken from)
    range: Option<(u64, [f32; 2])>,
    rgb_range: Option<(u64, [f32; 2])>,
    /// the share of missing values and of pixels without any (by the statistics they were taken from)
    gaps: Option<Gaps>,
}

/// The shares of the Gaps view's line: what they are of (which data, its statistics' number and the series) and
/// the area, then the share of missing values and of pixels without any.
type Gaps = ((u64, u64), Option<[usize; 4]>, f64, f64);

/// The date's mark dragged: the slot (its middle) and the pointer's height when it was taken.
#[derive(Clone, Copy)]
struct DateDrag {
    z: f32,
    y: f32,
}

/// A picture in one of CUBE_SLOTS.
#[derive(Clone, Copy)]
struct Front {
    slot: i32,
    /// which data it is of (Scene::source)
    source: u64,
    /// what it was drawn from
    key: u64,
    /// the still picture (not the moving one, small and one ray a pixel)
    full: bool,
    /// its camera over the whole panel, for the edges, the labels and the pointer's voxel
    projection: Projection,
}

/// A submission being timed.
struct Job {
    timing: Timing,
    work: Work,
}

enum Work {
    /// a band of the monthly means of these voxels
    Means(u64),
    /// a slab of bricks of these voxels
    Bricks(u64),
    /// the moving picture: its view and its rays
    Picture(usize, f64),
    /// a band of the still picture: its view, its rays and its rows
    Band(usize, f64, u32),
}

/// The still picture under way, band by band.
struct Refine {
    key: u64,
    next: u32,
    /// the last band's rows and ms
    last: Option<(u32, f64)>,
    rays: f64,
    ms: f64,
    pieces: u32,
    longest: f64,
    started: Instant,
}

impl Default for CubeView {
    fn default() -> Self {
        let slowdown = std::env::var("JANUS_CUBE_SLOWDOWN").ok().and_then(|v| v.parse::<f64>().ok());
        CubeView {
            view: View::Values,
            from_mean: None,
            since_before: None,
            height: None,
            height_of: None,
            plates: None,
            seen_plates: Rect::NOTHING,
            since_first: false,
            pair: [-1; 2],
            seen_areas: Rect::NOTHING,
            first: false,
            runs: [None; 7],
            firsts: Default::default(),
            seen_first: Rect::NOTHING,
            seen_pair: [Rect::NOTHING; 3],
            classes: Default::default(),
            summary: Default::default(),
            traced: Vec::new(),
            camera: Camera::isometric(),
            cut: false,
            hide: [None; 7],
            filters: [None; 7],
            values: Default::default(),
            area_values: Default::default(),
            own_ranges: Default::default(),
            place: Default::default(),
            curtain: Default::default(),
            wants_full: false,
            drawn: None,
            highlight_seen: None,
            shown_of: Quantity::Value,
            wanted: None,
            means_quality: Quality::default(),
            renderer: None,
            renderer_rx: None,
            compiling: None,
            span: None,
            date_drag: None,
            clicked: None,
            seen_canvas: Rect::NOTHING,
            seen_values: Rect::NOTHING,
            seen_tail: Rect::NOTHING,
            profile: Profile::default(),
            quality: Quality::default(),
            front: None,
            job: None,
            refine: None,
            settled: false,
            bricks_stats: None,
            slowdown: slowdown.filter(|v| v.is_finite()).map_or(1.0, |v| v.clamp(1.0, 1000.0)),
            own_window: false,
            moved: None,
            ground: None,
            range: None,
            rgb_range: None,
            gaps: None,
        }
    }
}

impl CubeView {
    /// The block takes other data: a sample of a crop of the old one still under way is not waited for.
    fn forget_area(&mut self) {
        self.area_values = Default::default();
        self.own_ranges = Default::default();
        self.classes.forget();
    }

    /// --analysis cube:...: values, gaps, anomaly (month or mean: what it is from) or change (year or before: since
    /// when), az=DEG, el=DEG, zoom=Z, height=H, iso, top, south, east, plates or solid (a few dates parted into
    /// plates, or one block), cut, t=N (the date, from 1), range=LO:HI (the
    /// values shown), falls or low, rises or high (the 2 % at that end of an anomaly or a change), hide, dim (the
    /// others), curtain (the transect as a wall), window (the panel in a window of its own),
    /// crop=X0:X1:Y0:Y1[:T0:T1] (overview voxels from 1, both ends shown), roi (cropped to the ROI), fill, nofill,
    /// handles, full (the crop's columns and rows at full resolution). Returns the date and the range of values
    /// asked for, the program's to set. Of classes: change,first (since the first date), from=CODE, to=CODE.
    /// firsttime: of each pixel, the first time alone; firsttime=N: once it holds for N dates in a row.
    pub fn apply(&mut self, spec: &str) -> (Option<usize>, Option<[f32; 2]>) {
        let (mut date, mut range) = (None, None);
        for part in spec.split(',').map(str::trim) {
            let (key, value) = part.split_once('=').unwrap_or((part, ""));
            let number = value.parse::<f32>().ok().filter(|v| v.is_finite());
            match (key, number) {
                ("values", _) => self.view = View::Values,
                ("gaps", _) => self.view = View::Gaps,
                ("anomaly", _) => self.view = View::Anomaly,
                ("change", _) => self.view = View::Change,
                ("month", _) => self.from_mean = Some(false),
                ("mean", _) => self.from_mean = Some(true),
                ("year", _) => self.since_before = Some(false),
                ("before", _) => (self.since_before, self.since_first) = (Some(true), false),
                ("first", _) => self.since_first = true,
                ("firsttime", n) => {
                    self.first = true;
                    if let Some(n) = n {
                        self.runs = [Some(n.clamp(1.0, 12.0) as usize); 7];
                    }
                }
                ("from", Some(v)) => self.pair[0] = v as i32,
                ("to", Some(v)) => self.pair[1] = v as i32,
                ("falls" | "low", _) => self.wanted = Some(Wanted::Tail(false)),
                ("rises" | "high", _) => self.wanted = Some(Wanted::Tail(true)),
                ("cut", _) => self.cut = true,
                ("plates", _) => self.plates = Some(true),
                ("solid", _) => self.plates = Some(false),
                ("curtain", _) => self.curtain.on = true,
                ("hide", _) => self.hide = [Some(true); 7],
                ("dim", _) => self.hide = [Some(false); 7],
                ("window", _) => self.own_window = true,
                ("summary", _) => self.summary.on = true,
                ("crop", _) => self.place.crop = place::Place::parse(value),
                ("roi", _) => self.place.wants_roi = true,
                ("fill", _) => self.place.fill = true,
                ("nofill", _) => self.place.fill = false,
                ("handles", _) => self.place.handles = true,
                ("full", _) => self.wants_full = true,
                ("t", Some(v)) => date = Some((v.max(1.0) as usize) - 1),
                ("range", _) => {
                    range =
                        value.split_once(':').and_then(|(a, b)| Some([a.parse::<f32>().ok()?, b.parse::<f32>().ok()?]));
                }
                ("iso", _) => self.camera = Camera::isometric(),
                ("top", _) => self.camera = Camera::top(),
                ("south", _) => self.camera = Camera::south(),
                ("east", _) => self.camera = Camera::east(),
                ("az", Some(v)) => self.camera.azimuth = v.rem_euclid(360.0),
                ("el", Some(v)) => self.camera.elevation = v.clamp(-90.0, 90.0),
                ("zoom", Some(v)) => self.camera.zoom = v.clamp(0.2, 40.0),
                ("height", Some(v)) => self.height = Some(v.clamp(0.2, 2.0)),
                _ => {}
            }
        }
        // (an anomaly's or a change's range is the tab's own)
        if matches!(self.view, View::Anomaly | View::Change)
            && let Some(r) = range.take()
        {
            self.wanted = Some(Wanted::Range(r));
        }
        (date, range)
    }
}

/// What the block is made of, now.
struct Scene {
    info: Arc<CubeInfo>,
    /// the columns and rows of the data drawn, the slots
    voxels: [u32; 3],
    /// where those columns and rows are on the image
    grid: place::Grid,
    /// which data it is (cube_detail.rs; 0: the overview)
    source: u64,
    /// the date of each slot, bottom to top (None: a break of the spectrum, or between two plates)
    axis: Vec<Option<usize>>,
    /// the same for the shader: -1 also for a date not read yet or out of the season, PLATE_GAP between plates
    slots: Vec<i32>,
    /// each date a plate of its own
    plates: bool,
    /// the block's height, as a share of the shorter side of its ground
    height: f32,
    /// the view that applies (an anomaly or a change of a spectrum or of classes: the values), how the block is
    /// drawn, what a voxel shows and what that needs per slot (cube3d::Picture)
    view: View,
    show: Show,
    of: Quantity,
    refs: Vec<i32>,
    /// of classes' changes, from which to which (-1: any)
    pair: [i32; 2],
    /// why there is no anomaly, and no change
    no_differences: Option<&'static str>,
    no_change: Option<&'static str>,
    /// why there is no "First time only"; where it is on, the first times once found, their colormap and the times
    /// of its ends
    no_first: Option<&'static str>,
    first: Option<Arc<first::Found>>,
    first_cmap: Option<usize>,
    first_ends: [f64; 2],
    /// the dates in a row it has to hold for, and whether that can be chosen
    run: usize,
    run_field: bool,
    /// an anomaly's or a change's sample, once taken (without it nothing is drawn)
    sample: Option<Arc<Values>>,
    ready: bool,
    /// a range of its own for each date of the values (cube_bands.rs)
    own: Option<Arc<Vec<[f32; 2]>>>,
    ground: [f64; 2],
    north: bool,
    range: [f32; 2],
    cmap: usize,
    classes: Option<GpuTexture>,
    rgb: Option<([usize; 3], [f32; 2])>,
    /// every date on the GPU
    complete: bool,
    /// the box shown (the crop)
    place: place::Shown,
    /// the curtain's line in voxels (the block is not drawn then), and the date whose image is on the floor
    wall: Option<Vec<[f32; 2]>>,
    floor: Option<usize>,
    /// the date the map shows, and its slot
    date: usize,
    mark: Option<usize>,
    /// the slots of the block cut there
    cut: Option<u32>,
    /// the values asked for (the map's highlight), and whether the others are dimmed (else see-through)
    filter: Option<[f32; 2]>,
    dim: bool,
    /// the values' least and largest over every date (0 to 1 before the statistics); of an anomaly or a change, the
    /// ends of its sample either side of 0
    span: [f32; 2],
}

impl Scene {
    /// A range a date, where each date has one.
    fn ranges(&self) -> Option<&[[f32; 2]]> {
        self.own.as_deref().map(Vec::as_slice)
    }

    /// The one range that colours what is beside the block (a histogram's bars, the profile's): with a range a date,
    /// the date's the map shows.
    fn shared_range(&self) -> [f32; 2] {
        self.ranges().and_then(|r| r.get(self.date)).copied().unwrap_or(self.range)
    }

    /// The slot under which the block ends: its crop's top, or the date it is cut at.
    fn top(&self) -> u32 {
        let c = self.place.crop;
        self.cut.map_or(c.hi[2], |cut| cut.clamp(c.lo[2] + 1, c.hi[2]))
    }

    /// The block's box in the world for a panel's picture, and the camera on it (Fill: on what is cropped).
    fn projection(&self, camera: &Camera, height: f32, image: [f32; 2]) -> Projection {
        match &self.place.frame {
            Some(frame) => {
                let shape = cube3d::Shape::framing(self.voxels, self.ground, height, frame);
                Projection::framed(camera, &shape, image, *frame)
            }
            None => Projection::new(camera, &cube3d::Shape::new(self.voxels, self.ground, height), image),
        }
    }
}

impl Scene {
    /// The pipeline that draws it.
    fn variant(&self) -> Variant {
        let own = self.own.is_some();
        Variant::new(self.show, self.of, self.classes.is_some(), own, self.wall.is_some(), self.first.is_some())
    }
}

/// The block's picture in full, as it stays.
fn still_picture(scene: &Scene, projection: Projection, bg: [f32; 4]) -> Picture<'_> {
    Picture {
        projection,
        slots: &scene.slots,
        show: scene.show,
        of: scene.of,
        refs: &scene.refs,
        pair: scene.pair,
        range: scene.range,
        cmap: scene.first_cmap.unwrap_or(scene.cmap),
        classes: scene.classes.as_ref(),
        rgb: scene.rgb,
        bg,
        cut: scene.cut,
        crop: Some(scene.place.crop),
        filter: scene.filter,
        dim: scene.dim,
        wall: scene.wall.as_deref(),
        floor: scene.floor,
        first: scene.first.as_ref().map(|f| &f.times),
        ranges: scene.ranges(),
        span: scene.span,
        rays: 2,
        bricks: true,
    }
}

/// The ends of the scale beside the block and how its numbers are written (dates, of the first times).
fn scale_of(scene: &Scene) -> ([f64; 2], impl Fn(f64) -> String + use<>) {
    let dated = scene.first.is_some();
    let (info, of) = (scene.info.clone(), scene.of);
    let label = move |v: f64| match of {
        _ if dated => {
            let nearest = info.layers.iter().min_by(|a, b| (a.time - v).abs().total_cmp(&(b.time - v).abs()));
            nearest.map_or_else(String::new, |l| l.label.clone())
        }
        Quantity::Value => range_label(Mode::Value, v as f32, &info),
        _ => format!("{}{}", signed(v), unit(&info)),
    };
    (if dated { scene.first_ends } else { scene.range.map(f64::from) }, label)
}

/// A sample of the anomalies or changes `of` in the overview's columns and rows of `area` (None: all), over `span`.
fn difference_values(
    overview: &Overview,
    slots: &[i32],
    refs: &[i32],
    of: Quantity,
    area: Option<[usize; 4]>,
    span: [f32; 2],
) -> Values {
    let layers: Vec<&[f32]> = (0..overview.t).map(|t| overview.layer(t).unwrap_or(&[])).collect();
    let size = [overview.w, overview.h];
    let area = area.unwrap_or([0, 0, overview.w, overview.h]);
    Values::from_sorted(cube_quantity::sample(size, &layers, slots, refs, of, area, SAMPLE), span)
}

fn geographic(wkt: &str) -> bool {
    !wkt.is_empty() && gdal::spatial_ref::SpatialRef::from_wkt(wkt).is_ok_and(|s| s.is_geographic())
}

/// The image's width and height on the ground (the CRS's units; degrees of longitude shortened by the latitude),
/// and whether its rows run from north to south.
fn ground(info: &CubeInfo) -> ([f64; 2], bool) {
    let (w, h) = (info.width as f64, info.height as f64);
    let Some(g) = info.geo_transform else { return ([w, h], false) };
    let mut px = g[1].hypot(g[4]);
    let py = g[2].hypot(g[5]);
    if geographic(&info.crs_wkt) {
        let latitude = g[3] + g[4] * w / 2.0 + g[5] * h / 2.0;
        px *= latitude.to_radians().cos().abs().max(0.01);
    }
    ([w * px, h * py], g[5] < 0.0 && g[2] == 0.0 && g[4] == 0.0)
}

/// The boundaries between slots (from the bottom) where the interval between two dates is over 3 times the median
/// one: equal steps hide it.
fn long_intervals(times: &[f64]) -> Vec<usize> {
    let steps: Vec<f64> = times.windows(2).map(|w| w[1] - w[0]).collect();
    if steps.len() < 2 {
        return Vec::new();
    }
    let mut sorted = steps.clone();
    let m = sorted.len() / 2;
    let median = *sorted.select_nth_unstable_by(m, f64::total_cmp).1;
    (0..steps.len()).filter(|&i| median > 0.0 && steps[i] > 3.0 * median).map(|i| i + 1).collect()
}

/// The labels of the vertical axis: each at a height in slots from the bottom, at round steps at least `least`
/// slots apart. `plates`: each plate's date (every so many where they are too close).
fn ticks(info: &CubeInfo, axis: &[Option<usize>], least: f64, plates: bool) -> Vec<(f64, String)> {
    let n = axis.len();
    if plates {
        let mut out: Vec<(f64, String)> = Vec::new();
        for (k, d) in axis.iter().enumerate().filter_map(|(k, d)| Some((k, (*d)?))) {
            let at = k as f64 + 0.5;
            if out.last().is_none_or(|last| at - last.0 >= least) {
                let layer = &info.layers[d];
                out.push(if info.spectral {
                    (at, format!("{:.0} nm", layer.time))
                } else if info.time_is_date || info.stack {
                    (at, layer.label.clone())
                } else {
                    (at, (d + 1).to_string())
                });
            }
        }
        return out;
    }
    // the first round step whose labels are apart, else the last one's thinned
    let spaced = |steps: &[i64], of: &dyn Fn(i64) -> Vec<(f64, String)>| {
        let mut last = Vec::new();
        for &step in steps {
            last = of(step);
            if last.windows(2).all(|w| (w[1].0 - w[0].0).abs() >= least) {
                return last;
            }
        }
        let mut kept: Vec<(f64, String)> = Vec::new();
        for t in last {
            if kept.last().is_none_or(|k| (t.0 - k.0).abs() >= least) {
                kept.push(t);
            }
        }
        kept
    };
    let time = |k: usize| axis[k].map(|d| info.layers[d].time);
    if info.spectral {
        return spaced(&[50, 100, 200, 500, 1000], &|step| {
            let mut out = Vec::new();
            for k in 0..n.saturating_sub(1) {
                // (no label inside a break)
                let (Some(a), Some(b)) = (time(k), time(k + 1)) else { continue };
                let (lo, hi) = (a.min(b), a.max(b));
                let mut v = (lo / step as f64).ceil() * step as f64;
                while v < hi {
                    out.push((k as f64 + 0.5 + (v - a) / (b - a), format!("{v:.0} nm")));
                    v += step as f64;
                }
            }
            out.sort_by(|a, b| a.0.total_cmp(&b.0));
            out
        });
    }
    if info.stack {
        return bands::band_ticks(info, axis, least);
    }
    // a few dates: each one, where the labels fit; else every so many
    let dates = || {
        let step = (least.ceil() as usize).max(1);
        (0..n)
            .step_by(step)
            .filter_map(|k| axis[k].map(|d| (k as f64 + 0.5, info.layers[d].label.clone())))
            .collect::<Vec<_>>()
    };
    if info.time_is_date && n <= FEW_DATES && least <= 1.0 {
        return dates();
    }
    if info.time_is_date {
        let year = |t: f64| i64::from(janus_cube::dates::civil_from_days((t / 86400.0).floor() as i64).0);
        let years: Vec<i64> = (0..n).filter_map(|k| time(k).map(year)).collect();
        let (Some(&first), Some(&last)) = (years.first(), years.last()) else { return Vec::new() };
        let out = spaced(&[1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 50], &|step| {
            (first + 1..=last)
                .filter(|y| y % step == 0)
                .filter_map(|y| Some((years.iter().position(|&v| v >= y)? as f64, y.to_string())))
                .collect()
        });
        if out.len() >= 2 {
            return out;
        }
        if n <= FEW_DATES && dates().len() >= 2 {
            return dates();
        }
        // within a year or two: the first and the last date
        let label = |k: usize| axis[k].map_or_else(String::new, |d| info.layers[d].label.clone());
        return vec![(0.5, label(0)), (n as f64 - 0.5, label(n - 1))];
    }
    spaced(&[1, 2, 5, 10, 20, 50, 100, 200, 500, 1000], &|step| {
        (0..n)
            .filter_map(|k| axis[k].map(|d| (k, d + 1)))
            .filter(|&(_, i)| i as i64 % step == 0)
            .map(|(k, i)| (k as f64 + 0.5, i.to_string()))
            .collect()
    })
}

/// The date of the slot at height `z` (slots from the bottom), or of the nearest slot that has one.
fn nearest_date(slots: &[i32], z: f32) -> Option<usize> {
    let far = |k: usize| (k as f32 + 0.5 - z).abs();
    let slot = (0..slots.len()).filter(|&k| slots[k] >= 0).min_by(|&a, &b| far(a).total_cmp(&far(b)))?;
    usize::try_from(slots[slot]).ok()
}

/// A way of drawing that `--measure-cube` times.
struct Case {
    name: &'static str,
    show: Show,
    of: Quantity,
    refs: Vec<i32>,
    pair: [i32; 2],
    range: [f32; 2],
    span: [f32; 2],
    cmap: usize,
    cut: Option<u32>,
    filter: Option<[f32; 2]>,
    dim: bool,
    /// the block cropped so (and filling the room)
    crop: Option<Crop>,
    /// the curtain along this line, instead of the block
    wall: Option<Vec<[f32; 2]>>,
    /// the first times alone
    first: Option<Arc<FirstTimes>>,
}

impl Case {
    /// The block of the case seen by `camera` in a target of `image` pixels.
    fn projection(&self, scene: &Scene, camera: &Camera, height: f32, image: [f32; 2]) -> Projection {
        match &self.crop {
            Some(frame) => {
                let shape = cube3d::Shape::framing(scene.voxels, scene.ground, height, frame);
                Projection::framed(camera, &shape, image, *frame)
            }
            None => Projection::new(camera, &cube3d::Shape::new(scene.voxels, scene.ground, height), image),
        }
    }

    fn picture<'a>(&'a self, scene: &'a Scene, projection: Projection, rays: u32, bricks: bool) -> Picture<'a> {
        Picture {
            projection,
            slots: &scene.slots,
            show: self.show,
            of: self.of,
            refs: &self.refs,
            pair: self.pair,
            range: self.range,
            cmap: self.cmap,
            classes: scene.classes.as_ref().filter(|_| self.of == Quantity::Value || self.of.is_change()),
            rgb: scene.rgb.filter(|_| self.of == Quantity::Value && self.cut.is_none() && self.filter.is_none()),
            bg: theme::map_background(),
            cut: self.cut,
            crop: self.crop,
            filter: self.filter,
            dim: self.dim,
            wall: self.wall.as_deref(),
            floor: self.wall.as_ref().map(|_| scene.date),
            first: self.first.as_deref(),
            ranges: scene.ranges().filter(|_| self.of == Quantity::Value),
            span: self.span,
            rays,
            bricks,
        }
    }
}

/// The box's 12 edges (corners: bit 0 east, bit 1 south, bit 2 top) and the two faces of each (0 west, 1 east, 2
/// north, 3 south, 4 bottom, 5 top).
const EDGES: [(usize, usize, [usize; 2]); 12] = [
    (0, 1, [2, 4]),
    (2, 3, [3, 4]),
    (4, 5, [2, 5]),
    (6, 7, [3, 5]),
    (0, 2, [0, 4]),
    (1, 3, [1, 4]),
    (4, 6, [0, 5]),
    (5, 7, [1, 5]),
    (0, 4, [0, 2]),
    (1, 5, [1, 2]),
    (2, 6, [0, 3]),
    (3, 7, [1, 3]),
];
const NORMALS: [[f32; 3]; 6] =
    [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [0.0, 0.0, 1.0]];

/// JANUS_CUBE_TRACE=1: when each step to the block's picture is first through, in ms since the series was opened.
fn trace(seen: &mut Vec<&'static str>, opened: Instant, what: &'static str, done: bool) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if done && *ON.get_or_init(|| std::env::var_os("JANUS_CUBE_TRACE").is_some()) && !seen.contains(&what) {
        seen.push(what);
        eprintln!("cube: {:6.0} ms  {what}", opened.elapsed().as_secs_f64() * 1000.0);
    }
}

impl State {
    /// The pipelines of the block's views of this series, the one it opens in first.
    fn cube_views(&self) -> Vec<Variant> {
        let stack = self.session.as_ref().is_some_and(|s| s.info.stack);
        let typed = self.display.ranges[Mode::Value as usize].manual;
        let own = stack || self.display.per_date_range && !typed;
        let mut views = Variant::views(self.classes.on() && !stack, own);
        if stack {
            views.truncate(2);
        }
        views
    }

    fn cube_trace(&mut self, what: &'static str, done: bool) {
        if let Some(s) = &self.session {
            trace(&mut self.cube_view.traced, s.opened, what, done);
        }
    }

    /// Each frame: the window at full resolution taken further while the tab is shown (cube_detail.rs); once it
    /// is closed (the panel closed, another tab, another data), the tab's targets, bricks and textures released.
    pub(crate) fn pump_cube(&mut self, ctx: &egui::Context) {
        let shown = self.analysis.show && self.session.is_some() && self.shown_analysis_tab() == TAB;
        if shown {
            self.cube_trace("tab shown", true);
            let read = self.session.as_ref().is_some_and(|s| s.s.overview.complete());
            self.cube_trace("dates read", read);
            let up = self.session.as_ref().is_some_and(|s| s.uploaded.iter().all(|&u| u));
            self.cube_trace("dates on the GPU", up);
            let counted = self.session.as_ref().is_some_and(|s| s.stats.is_some());
            self.cube_trace("statistics", counted);
            let views = self.cube_views();
            let guess = views[0];
            // (the first picture's pipeline while the dates are read, the other views' once it is there)
            let next = match &self.cube_view.renderer {
                Some(r) if self.cube_view.settled && !self.cube_export.running(export::Of::Cube) => {
                    views.into_iter().find(|&v| !r.has(v))
                }
                _ => self.cube_view.front.is_none().then_some(guess),
            };
            self.cube_prepare(ctx, next);
            self.cube_trace("pipelines", self.cube_view.renderer.as_ref().is_some_and(|r| r.has(guess)));
            self.cube_trace("first picture", self.cube_view.front.is_some());
            self.cube_trace("settled", self.cube_settled());
            self.cube_full_pump(ctx);
            return;
        }
        self.cube_full_rest();
        // a series read: what the cube's first picture needs, so that the tab opens with it
        if self.session.as_ref().is_some_and(|s| s.stats.is_some()) && self.analysis_tab_unavailable(TAB).is_none() {
            let first = self.cube_views()[0];
            self.cube_prepare(ctx, Some(first));
        }
        if self.cube_view.front.is_none() && self.cube_view.job.is_none() {
            return;
        }
        self.release_cube();
    }

    fn release_cube(&mut self) {
        self.cube_view.front = None;
        self.cube_view.job = None;
        self.cube_view.refine = None;
        self.cube_view.settled = false;
        self.cube_view.traced.clear();
        if let Some(r) = &mut self.cube_view.renderer {
            r.drop_bricks();
            r.drop_means();
        }
        for slot in CUBE_SLOTS {
            if let Some(gpu) = &mut self.gpu {
                gpu.release_target(slot);
            }
            if let Some(id) = self.map_textures.remove(&slot) {
                self.render_state.renderer.write().free_texture(&id);
            }
        }
    }

    /// --screenshot: the block drawn as it stays (or the tab not shown).
    pub(crate) fn cube_settled(&self) -> bool {
        if !self.analysis.show || self.session.is_none() || self.shown_analysis_tab() != TAB {
            return true;
        }
        let Some(src) = self.cube_source() else { return true };
        self.cube_view.settled
            && !self.cube_view.firsts.busy()
            && self.cube_full_settled()
            && src.uploaded.iter().all(|&u| u)
            && !self.cube_view.profile.busy()
            && self.cube_view.area_values.iter().all(|j| !j.busy())
            && !self.cube_view.own_ranges.busy()
            && !self.cube_view.classes.busy()
            && !self.cube_view.summary.busy()
            && (self.cube_view.view != View::Gaps || src.stats.is_some())
    }

    fn cube_scene(&mut self, ctx: &egui::Context) -> Option<Scene> {
        let taken_ranges = self.cube_own_ranges(ctx);
        let class_table = self.cube_class_table();
        let s = self.session.as_ref()?;
        let src = detail::source(s, &self.cube_full);
        src.cube?;
        let info = s.info.clone();
        let (ov, t) = (src.overview, info.t());
        let runs = if info.spectral { janus_cube::spectral::plot_runs(&info) } else { vec![(0, t)] };
        let gap = ((t as f32 * 0.03).round() as usize).max(1);
        // (a spectrum's shortest wavelength and a stack's first band on top, as a list reads)
        let first_on_top = info.spectral || info.stack;
        let solid = cube3d::axis_slots(&runs, first_on_top, gap);
        // (the window's voxels across and down: the curtain's line and the ROI are in them)
        let grid = place::Grid { window: src.window, voxels: [ov.w as u32, ov.h as u32] };
        let wall = self.cube_view.curtain.on.then(|| curtain::line(&self.transect, &info, grid)).flatten();
        // (a curtain is a section through time: in plates it would be thin ribbons apart from one another)
        let alone = if info.stack { bands::STACK_PLATES } else { PLATES_ALONE };
        let plates = PLATES.contains(&t) && wall.is_none() && self.cube_view.plates.unwrap_or(t <= alone);
        let axis =
            if plates { cube3d::plate_slots(&runs, first_on_top, PLATE_SPACE, 2 * PLATE_SPACE) } else { solid.clone() };
        let slots: Vec<i32> = axis
            .iter()
            .map(|d| match *d {
                Some(d) if src.uploaded[d] && self.display.season.contains(&info, d) => d as i32,
                None if plates => cube3d::PLATE_GAP,
                _ => -1,
            })
            .collect();
        let view = &mut self.cube_view;
        if view.ground.is_none_or(|g| g.0 != info.id) {
            let (size, north) = ground(&info);
            view.ground = Some((info.id, size, north));
        }
        let (_, ground, north) = view.ground?;
        // (a window's ground is its part of the image's)
        let [_, _, across, down] = src.window;
        let ground = [ground[0] * across as f64 / info.width as f64, ground[1] * down as f64 / info.height as f64];
        let voxels = [ov.w as u32, ov.h as u32, slots.len() as u32];
        if view.place.wants_roi
            && src.id == 0
            && let Some(r) = self.series.roi_rect
        {
            view.place.crop = Some(grid.crop_of(r, Crop::whole(voxels)));
            view.place.wants_roi = false;
        }
        let place = view.place.shown(&info, voxels, &axis, &solid);
        let date = self.display.t.min(t - 1);
        let mark = axis.iter().position(|&d| d == Some(date));
        // (a date under the crop: cut over its lowest date, not in the space under it)
        let lowest = (place.crop.lo[2]..place.crop.hi[2]).find(|&k| axis[k as usize].is_some());
        let cut = mark.filter(|_| view.cut).map(|m| (m as u32 + 1).max(lowest.map_or(0, |k| k + 1)));
        // another series: its height by what it shows again, and any change of class
        if view.height_of.replace(info.id).is_some_and(|of| of != info.id) {
            (view.height, view.pair) = (None, [-1; 2]);
        }
        let height = view.height.unwrap_or_else(|| {
            if !plates {
                return HEIGHT;
            }
            // (Fill: the plates of the crop fill the room)
            let of = place.frame.unwrap_or_else(|| Crop::whole(voxels));
            let dates = axis[of.lo[2] as usize..of.hi[2] as usize].iter().flatten().count();
            (PLATE_HEIGHT * dates as f32).clamp(HEIGHT, 2.0)
        });
        // (a stack's classes are of one of its bands: its block keeps the values' colours)
        let classes_on = self.classes.on() && !info.stack;
        // what a voxel shows
        let no_differences = if info.stack {
            Some("A stack's bands are not dates: nothing to compare")
        } else if info.spectral {
            Some("A spectrum has no dates to compare")
        } else if classes_on {
            Some("Classes are not numbers to subtract")
        } else if t < 2 {
            Some("Needs two dates")
        } else {
            None
        };
        // (classes do change: where, from which and to which)
        let no_change = if classes_on && !info.spectral && t >= 2 { None } else { no_differences };
        let shown = match view.view {
            View::Anomaly if no_differences.is_some() => View::Values,
            View::Change if no_change.is_some() => View::Values,
            v => v,
        };
        let times: Vec<f64> = info.layers.iter().map(|l| l.time).collect();
        // with a season to take out, the same time of year; else the pixel's mean and the date before
        let several = info.time_is_date && cube_quantity::several_a_year(&times);
        let from_mean = !info.time_is_date || view.from_mean.unwrap_or(!several);
        let before = !info.time_is_date || view.since_before.unwrap_or(!several);
        let of = match shown {
            View::Anomaly if from_mean => Quantity::FromMean,
            View::Anomaly => Quantity::FromMonth,
            View::Change if classes_on && view.since_first => Quantity::ClassFirst,
            View::Change if classes_on => Quantity::ClassBefore,
            View::Change if before => Quantity::SinceBefore,
            View::Change => Quantity::SinceSlot,
            View::Values | View::Gaps => Quantity::Value,
        };
        let refs = match of {
            Quantity::FromMonth => cube_quantity::months(&times, &slots),
            Quantity::SinceSlot => cube_quantity::year_before(&times, &slots),
            // (the first date of the block as it is cropped)
            Quantity::ClassFirst => vec![place.crop.lo[2] as i32; slots.len()],
            _ => Vec::new(),
        };
        let show = if shown == View::Gaps { Show::Gaps } else { Show::Values };
        // the map's highlight, as it is now, is the filter of what shares it
        let index = |m: Mode| match m {
            Mode::Value => Some(Quantity::Value as usize),
            Mode::Anomaly => Some(Quantity::FromMean as usize),
            _ => None,
        };
        let highlight = self.display.highlight;
        if highlight.is_none()
            && let Some(k) = view.highlight_seen.and_then(index)
        {
            view.filters[k] = None;
        }
        if let Some((mode, lo, hi)) = highlight
            && let Some(k) = index(mode)
        {
            view.filters[k] = Some([lo, hi]);
        }
        view.highlight_seen = highlight.map(|h| h.0);
        // another view of the two that share it: its own filter the map's again
        if view.shown_of != of {
            view.shown_of = of;
            if show == Show::Values
                && let (Some(mode), Some([lo, hi])) = (shared_mode(of), view.filters[of as usize])
                && highlight.is_none_or(|h| h.0 != mode)
            {
                self.display.highlight = Some((mode, lo, hi));
                view.highlight_seen = Some(mode);
                self.map.dirty = true;
            }
        }
        if let Some(stats) = src.stats
            && view.span.is_none_or(|c| c.0 != (src.id, src.stats_gen))
        {
            let (lo, hi) = stats.s1.iter().fold((f32::MAX, f32::MIN), |(lo, hi), p| {
                (if p[0].is_finite() { lo.min(p[0]) } else { lo }, if p[1].is_finite() { hi.max(p[1]) } else { hi })
            });
            view.span = Some(((src.id, src.stats_gen), if lo <= hi { [lo, hi] } else { [0.0, 1.0] }));
        }
        let mut span = view.span.map_or([0.0, 1.0], |c| c.1);
        let complete = src.uploaded.iter().all(|&u| u);
        // an anomaly's or a change's values, sampled off the interface's thread
        let numbers = of != Quantity::Value && !of.is_change();
        let sample = if numbers && complete && src.stats.is_some() {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (info.id, src.id, src.stats_gen, ov.layers_done(), &slots, &refs, of).hash(&mut h);
            let most = (span[1] - span[0]).abs().max(1e-6);
            view.values[of as usize].get(ctx, h.finish(), || {
                let (overview, slots, refs) = (ov.clone(), slots.clone(), refs.clone());
                // (no difference of two values is past their whole span)
                move || difference_values(&overview, &slots, &refs, of, None, [-most, most])
            })
        } else {
            None
        };
        // (the colours are the map's, whatever part of the image is drawn: its ranges from the series' overview)
        let mut key = std::collections::hash_map::DefaultHasher::new();
        (info.id, s.s.overview.layers_done(), self.display.stretch.key(), s.stats_gen).hash(&mut key);
        let key = key.finish();
        let classes = self.classes.lut.clone().filter(|_| classes_on);
        // the map's range when it is one for every date, else one taken from every date
        let mode = if numbers { Mode::Anomaly } else { Mode::Value };
        let r = self.display.ranges[mode as usize];
        // (cut at a date, the top is the map's image: in its colours even with a range a date; one typed is for every
        // date)
        let maps = r.is_set() && (!self.display.per_date_range || r.manual || cut.is_some());
        let range = if !numbers {
            if maps {
                [r.lo, r.hi]
            } else {
                if view.range.is_none_or(|c| c.0 != key) {
                    let (lo, hi) = self.display.auto_range_of(Mode::Value, s).unwrap_or((0.0, 1.0));
                    view.range = Some((key, [lo, hi]));
                }
                view.range?.1
            }
        } else {
            // either side of 0: the map's own range for its anomaly, else one by the sample
            span = sample.as_ref().map_or([-1.0, 1.0], |v| {
                let m = v.domain()[0].abs().max(v.domain()[1].abs()).max(1e-30);
                [-m, m]
            });
            if of == Quantity::FromMean && maps {
                [r.lo, r.hi]
            } else {
                sample.as_ref().map_or([-1.0, 1.0], |v| {
                    let (a, b) = (v.quantile(COLOUR_TAIL), v.quantile(1.0 - COLOUR_TAIL));
                    let m = a.abs().max(b.abs()).max(1e-30);
                    [-m, m]
                })
            }
        };
        // (no filter of a stack: one histogram of bands of different units says nothing)
        let filter = view.filters[of as usize].filter(|_| show == Show::Values && !classes_on && !info.stack);
        // "First time only": what there is to find the first of
        let hidden = classes_on && self.classes.list.iter().any(|c| !c.visible);
        let no_first = if info.stack {
            Some("A stack's bands are not dates")
        } else if info.spectral {
            Some("A spectrum's bands are not dates")
        } else if t < 2 {
            Some("Needs two dates")
        } else if classes_on && !of.is_change() && !hidden {
            Some("Hide a class in the legend, or choose Change: with all shown it is every pixel's first date")
        } else if !classes_on && filter.is_none() {
            Some("Choose a range first (drag on the histogram)")
        } else {
            None
        };
        let first_on = view.first && no_first.is_none() && show == Show::Values;
        // a spectrum's top: the Display panel's composite (true colour unless chosen otherwise)
        let bands = self.display.rgb;
        let mut rgb = None;
        // (cut or filtered, the top is a band's values like the rest)
        if info.spectral
            && of == Quantity::Value
            && classes.is_none()
            && cut.is_none()
            && place.crop.hi[2] == voxels[2]
            && filter.is_none()
            && bands.iter().all(|&b| b < t && src.uploaded[b])
        {
            let set = self.display.ranges[Mode::Rgb as usize];
            let stretch = if set.is_set() {
                [set.lo, set.hi]
            } else {
                let mut h = std::collections::hash_map::DefaultHasher::new();
                (key, bands).hash(&mut h);
                let key = h.finish();
                if view.rgb_range.is_none_or(|c| c.0 != key) {
                    let mut sample: Vec<f32> = Vec::new();
                    for layer in bands.iter().filter_map(|&b| s.s.overview.layer(b)) {
                        let step = (layer.len() / 100_000).max(1);
                        sample.extend(layer.iter().step_by(step).copied().filter(|v| !v.is_nan()));
                    }
                    let (lo, hi) = if sample.is_empty() {
                        (0.0, 1.0)
                    } else {
                        stretch_range(Mode::Rgb, self.display.stretch, &mut sample)
                    };
                    view.rgb_range = Some((key, [lo, hi]));
                }
                view.rgb_range?.1
            };
            rgb = Some((bands, stretch));
        }
        // (of plates, their dates: the spaces between them are not data)
        let axis_len = if plates { axis.iter().flatten().count() } else { axis.len() };
        // (changes of class are few: alone unless the rest is asked for)
        // (the first times: the rest is hidden)
        let dim = !first_on && !view.hide[of as usize].unwrap_or(of.is_change() || axis_len <= FEW_SLOTS);
        let mut ready = !numbers || sample.is_some();
        let pair = if of.is_change() { view.pair } else { [-1; 2] };
        let (mut first, mut first_ends) = (None, [0.0; 2]);
        let (run_field, usual) = first::run_of(of, classes_on);
        let run = view.runs[of as usize].filter(|_| run_field).unwrap_or(usual);
        if first_on {
            let (lo, hi) = (place.crop.lo[2] as usize, place.crop.hi[2] as usize);
            let (hue, ends) = first::hues(&times, &axis, lo..hi);
            first_ends = ends;
            let mut part = place.crop;
            part.hi[2] = part.hi[2].min(cut.unwrap_or(u32::MAX));
            if complete {
                let search = first::Search {
                    of,
                    slots: slots.clone(),
                    refs: refs.clone(),
                    pair,
                    range: filter,
                    classes: class_table.clone(),
                    part,
                    hue,
                    run,
                };
                let key = (info.id, src.stats_gen, ov.layers_done());
                first = first::found(&mut view.firsts, ctx, ov, search, src.id, key);
            }
            ready &= first.is_some();
        } else {
            view.firsts = Default::default();
        }
        // a range a date of the values, put where 0 to 1 is
        let mut own = None;
        let mut range = range;
        if of == Quantity::Value
            && show == Show::Values
            && classes.is_none()
            && !first_on
            && let Some(taken) = taken_ranges
        {
            ready &= taken.is_some();
            (own, range) = (taken, [0.0, 1.0]);
        }
        let first_cmap = first_on.then(|| self.display.cmap[Mode::Value as usize]);
        let rgb = rgb.filter(|_| !first_on);
        Some(Scene {
            plates,
            height,
            voxels,
            grid,
            source: src.id,
            place,
            floor: wall.as_ref().map(|_| date),
            wall,
            info,
            axis,
            slots,
            view: shown,
            show,
            of,
            refs,
            pair,
            no_differences,
            no_change,
            no_first,
            first,
            first_cmap,
            first_ends,
            run,
            run_field,
            sample,
            ready,
            own,
            ground,
            north,
            range,
            cmap: self.display.cmap[mode as usize],
            classes,
            rgb,
            complete,
            date,
            mark,
            cut,
            filter,
            dim,
            span,
        })
    }

    /// The filter of what is shown set from the tab: the map's highlight too where they share it.
    fn cube_set_filter(&mut self, of: Quantity, range: Option<[f32; 2]>) {
        self.cube_view.filters[of as usize] = range;
        if let Some(mode) = shared_mode(of) {
            match range {
                Some([lo, hi]) => self.display.highlight = Some((mode, lo, hi)),
                None if self.display.highlight.is_some_and(|h| h.0 == mode) => self.display.highlight = None,
                None => {}
            }
            self.cube_view.highlight_seen = self.display.highlight.map(|h| h.0);
            self.map.dirty = true;
        }
    }

    /// The filter the command line asked for, once what it counts is there.
    fn cube_take_wanted(&mut self, ctx: &egui::Context, scene: &Scene) {
        let numbers = scene.of != Quantity::Value && !scene.of.is_change();
        let Some(wanted) = self.cube_view.wanted.filter(|_| numbers) else { return };
        let Some(values) = self.cube_filter_values(ctx, scene) else { return };
        self.cube_view.wanted = None;
        let range = match wanted {
            Wanted::Range(r) => Some(r),
            Wanted::Tail(high) => values.tail(high),
        };
        self.cube_set_filter(scene.of, range);
        ctx.request_repaint();
    }

    /// Every date's values, once the dates and the statistics are there.
    fn cube_values(&mut self, ctx: &egui::Context, scene: &Scene) -> Option<Arc<Values>> {
        let src = detail::source(self.session.as_ref()?, &self.cube_full);
        src.stats.filter(|_| scene.complete)?;
        let area = scene.place.area(scene.voxels);
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (scene.info.id, src.id, src.stats_gen, src.overview.layers_done(), &scene.slots, area).hash(&mut h);
        let (overview, span) = (src.overview, scene.span);
        let job = if area.is_some() { &mut self.cube_view.area_values } else { &mut self.cube_view.values };
        job[Quantity::Value as usize].get(ctx, h.finish(), || {
            let overview = overview.clone();
            let dates: Vec<usize> = scene.slots.iter().filter_map(|&t| usize::try_from(t).ok()).collect();
            move || Values::of(&overview, &dates, area, span)
        })
    }

    /// What the filter of what is shown counts: the values of the block's columns and rows.
    fn cube_filter_values(&mut self, ctx: &egui::Context, scene: &Scene) -> Option<Arc<Values>> {
        if scene.of == Quantity::Value {
            return self.cube_values(ctx, scene);
        }
        let Some(area) = scene.place.area(scene.voxels) else { return scene.sample.clone() };
        let sample = scene.sample.as_ref()?;
        let src = detail::source(self.session.as_ref()?, &self.cube_full);
        let (overview, of) = (src.overview, scene.of);
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (scene.info.id, src.id, src.stats_gen, overview.layers_done(), &scene.slots, &scene.refs, of, area)
            .hash(&mut h);
        let most = sample.span();
        self.cube_view.area_values[of as usize].get(ctx, h.finish(), || {
            let (overview, slots, refs) = (overview.clone(), scene.slots.clone(), scene.refs.clone());
            move || difference_values(&overview, &slots, &refs, of, Some(area), most)
        })
    }

    /// Analysis > Cube.
    pub(crate) fn cube_tab(&mut self, ui: &mut Ui) {
        let Some(info) = self.session.as_ref().map(|s| s.info.clone()) else { return };
        self.cube_view.drawn = Some(Instant::now());
        let scene = self.cube_scene(ui.ctx());
        if let Some(scene) = &scene {
            self.cube_take_wanted(ui.ctx(), scene);
        }
        // a low panel with the width for both (the default one, also with a large font): the controls beside the
        // block, which keeps the whole height. Classes in any: their list is long
        let scale = crate::fit::scale_of(ui.ctx());
        let room = ui.available_size();
        let list = scene.as_ref().is_some_and(|s| s.classes.is_some());
        if room.x >= 240.0 * scale + 300.0 && (list || room.y < 330.0 * scale) {
            ui.horizontal_top(|ui| {
                ui.vertical(|ui| {
                    // (with a large font, no more than leaves the block its room: the numbers wrap)
                    let w = (240.0 * scale).min((room.x * 0.4).max(240.0));
                    ui.set_width(w);
                    ui.set_max_width(w);
                    // (a low panel or a large font: scrolled rather than cut)
                    egui::ScrollArea::vertical().id_salt("cube controls").show(ui, |ui| {
                        self.cube_controls(ui, true, scene.as_ref());
                        if let Some(scene) = &scene {
                            self.cube_summary_column(ui, scene, true);
                            self.cube_filter(ui, scene, ui.available_width());
                            self.cube_note(ui, scene);
                        }
                        self.cube_camera_controls(ui, true, scene.as_ref());
                    });
                });
                self.cube_picture(ui, &info, scene.as_ref());
            });
        } else {
            self.cube_controls(ui, false, scene.as_ref());
            if let Some(scene) = &scene {
                self.cube_summary_column(ui, scene, false);
                let w = ui.available_width().min(380.0 * scale);
                self.cube_filter(ui, scene, w);
                self.cube_note(ui, scene);
            }
            self.cube_picture(ui, &info, scene.as_ref());
        }
    }

    /// The filter of what is shown (Values of continuous data, anomalies, changes), or the list of classes.
    fn cube_filter(&mut self, ui: &mut Ui, scene: &Scene, width: f32) {
        if scene.show != Show::Values {
            return;
        }
        if scene.info.stack {
            ui.weak("Each band in its own range: no filter by value.");
            self.cube_first_ui(ui, scene);
            return;
        }
        if scene.classes.is_some() {
            if scene.of.is_change() {
                self.cube_changes_ui(ui, scene, width);
            }
            self.cube_first_ui(ui, scene);
            self.cube_classes_ui(ui, scene, width);
            return;
        }
        let Some(values) = self.cube_filter_values(ui.ctx(), scene) else {
            ui.weak("Counting the values...");
            return;
        };
        let (what, tails) = match scene.view {
            View::Anomaly => ("Anomalies", Some(["Low", "High"])),
            View::Change => ("Changes", Some(["Falls", "Rises"])),
            View::Values | View::Gaps => ("Values", None),
        };
        let style = FilterStyle { what, tails, signed: scene.of != Quantity::Value, cmap: scene.cmap };
        let asked = self.cube_values_ui(ui, &values, scene.filter, !scene.dim, scene.shared_range(), width, &style);
        self.cube_first_ui(ui, scene);
        if let Asked::Hide(hide) = asked {
            self.cube_view.hide[scene.of as usize] = Some(hide);
            ui.ctx().request_repaint();
        }
        if let Asked::Range(range) = asked {
            self.cube_set_filter(scene.of, range);
            self.cube_view.moved = Some(Instant::now());
            ui.ctx().request_repaint();
        }
    }

    /// What is shown. `column`: beside the block, where the camera's controls come after the filter.
    fn cube_controls(&mut self, ui: &mut Ui, column: bool, scene: Option<&Scene>) {
        let bands = scene.is_some_and(|s| s.info.spectral || s.info.stack);
        let shown = scene.map_or(self.cube_view.view, |s| s.view);
        let no_differences = scene.and_then(|s| s.no_differences);
        let no_change = scene.and_then(|s| s.no_change);
        crate::figure::controls_wrapped(ui, |ui| {
            let view = &mut self.cube_view;
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
            // (four views in the narrow column beside the block)
            let spacing = (ui.spacing().item_spacing.x, ui.spacing().button_padding.x);
            (ui.spacing_mut().item_spacing.x, ui.spacing_mut().button_padding.x) = (4.0, 4.0);
            // (checked by what is drawn: a view that does not apply to these data gives the values)
            let mut radio = |ui: &mut Ui, choice: View, name: &str, why: Option<&str>, tip: &str| {
                let button = egui::Button::selectable(shown == choice, name);
                let resp = ui.add_enabled(why.is_none(), button).on_hover_text(tip);
                if resp.on_disabled_hover_text(why.unwrap_or_default()).clicked() {
                    view.view = choice;
                }
            };
            let own = scene.is_some_and(|s| s.info.stack);
            radio(
                ui,
                View::Values,
                "Values",
                None,
                if own {
                    "Every valid value, each band in the range the map gives it; nodata is see-through."
                } else {
                    "Every valid value, in the map's colours and range; nodata is see-through.\n\
                     Classes: those hidden in the legend are see-through too."
                },
            );
            radio(
                ui,
                View::Gaps,
                "Gaps",
                None,
                "Only the missing values (cloud, nodata) of the pixels that have a value at some date:\n\
                 where and when data are missing. Bright: missing on that face of the block;\n\
                 dim: a value there, a gap further inside.",
            );
            radio(
                ui,
                View::Anomaly,
                "Anomaly",
                no_differences,
                "What is out of the ordinary, and when: each value less the mean of the same calendar month\n\
                 over every year (a drought is a layer), or less the pixel's mean over time.",
            );
            radio(
                ui,
                View::Change,
                "Change",
                no_change,
                "Where it fell or rose: each value less the one a year before (the season cancels out), or\n\
                 less the pixel's value at the date before (gaps skipped, at most 8 slices back).\n\
                 Classes: where a pixel is of another class than before, in the new class's colour.",
            );
            (ui.spacing_mut().item_spacing.x, ui.spacing_mut().button_padding.x) = spacing;
            if let Some(scene) = scene.filter(|s| matches!(s.view, View::Anomaly | View::Change)) {
                if column {
                    ui.end_row();
                }
                if scene.of.is_change() {
                    since_choice(ui, view);
                } else {
                    reference_choice(ui, view, scene);
                }
            }
            let what = if bands { "band" } else { "date" };
            if let Some(scene) = scene.filter(|s| PLATES.contains(&s.info.t())) {
                let mut on = scene.plates;
                let button = ui
                    .add_enabled_ui(scene.wall.is_none(), |ui| ui.toggle_value(&mut on, "Plates"))
                    .inner
                    .on_hover_text(format!("Each {what} a plate of its own, apart from the others"))
                    .on_disabled_hover_text(format!(
                        "The curtain is a section through the {what}s: they stay together"
                    ));
                view.seen_plates = button.rect;
                if button.changed() {
                    (view.plates, view.height) = (Some(on), None);
                    ui.ctx().request_repaint();
                }
            }
            let under = if bands { "another" } else { "an older" };
            ui.checkbox(&mut view.cut, format!("Cut at the {what}")).on_hover_text(format!(
                "The {what}s above the one the map shows hidden: the top of the block is its image.\n\
                 Dim on top: {under} {what}, seen through its gaps."
            ));
            self.cube_curtain_controls(ui, scene.map(|s| s.info.as_ref()));
            if let Some(scene) = scene {
                self.cube_place_controls(ui, scene);
            }
        });
        if !column {
            self.cube_camera_controls(ui, false, scene);
        }
    }

    /// The block's height and the camera.
    fn cube_camera_controls(&mut self, ui: &mut Ui, column: bool, scene: Option<&Scene>) {
        let view = &mut self.cube_view;
        let mut height = scene.map_or_else(|| view.height.unwrap_or(HEIGHT), |s| s.height);
        crate::figure::controls_wrapped(ui, |ui| {
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
            crate::fit::wrap_before(ui, crate::fit::slider_width(ui, "2.00", "Height"));
            let slider = ui
                .add(egui::Slider::new(&mut height, 0.2..=2.0).fixed_decimals(2).text("Height"))
                .on_hover_text("The block's height, as a share of the shorter side of the image on the ground");
            if slider.changed() {
                view.height = Some(height);
                ui.ctx().request_repaint();
            }
            if !column {
                ui.separator();
            }
            let presets = [
                ("Isometric", Camera::isometric as fn() -> Camera),
                ("Top", Camera::top),
                ("South", Camera::south),
                ("East", Camera::east),
            ];
            for (name, camera) in presets {
                if ui.button(name).clicked() {
                    view.camera = camera();
                }
            }
            if ui.ctx().viewport_id() == egui::ViewportId::ROOT
                && ui
                    .button("Own window")
                    .on_hover_text("The Analysis panel in a larger window of its own; close it to bring it back")
                    .clicked()
            {
                view.own_window = true;
                ui.ctx().request_repaint();
            }
            let ready = scene.is_some_and(|s| s.ready && s.complete);
            if self.cube_export.button(ui, export::Of::Cube, ready) {
                ui.ctx().request_repaint();
            }
            let bands = scene.is_some_and(|s| s.info.stack);
            ui.weak("(?)").on_hover_text(if bands {
                "Left drag: turn. Middle drag or Shift + drag: move. Wheel: zoom at the pointer.\n\
                 Double click: back to the isometric view. Hover: the pixel, band and value.\n\
                 Click: go to that voxel's band. Drag the band's grip or outline: change the band.\n\
                 The first band on top; each band in the range the map gives it."
            } else {
                "Left drag: turn. Middle drag or Shift + drag: move. Wheel: zoom at the pointer.\n\
                 Double click: back to the isometric view. Hover: the pixel, date and value.\n\
                 Click: go to that voxel's date. Drag the date's grip or outline: change the date.\n\
                 Equal steps between dates, the newest on top (a spectrum: the shortest wavelength\n\
                 on top); an orange mark on the edge where an interval is much longer than usual."
            });
        });
    }

    /// The line under the controls: what is missing, or that the dates are still read.
    fn cube_note(&mut self, ui: &mut Ui, scene: &Scene) {
        if scene.show == Show::Gaps {
            self.cube_gaps_text(ui, scene);
        } else if !scene.complete {
            ui.weak(format!("Reading the {}...", scene.info.steps_noun()));
        }
    }

    /// The block, its time profile and its colour scale, in the room left.
    fn cube_picture(&mut self, ui: &mut Ui, info: &CubeInfo, scene: Option<&Scene>) {
        let Some(scene) = scene else {
            ui.weak(format!("Reading the {}...", info.steps_noun()));
            return;
        };
        // (the first times: a scale of dates in place of the values')
        let dated = scene.first.is_some();
        // (with a range a date there is no one scale of the colours)
        let one_scale = scene.show == Show::Values && scene.own.is_none();
        let scale = one_scale && (scene.classes.is_none() || dated) && scene.ready;
        let ([lo, hi], label) = scale_of(scene);
        let scale_w =
            if scale { colour_scale_width(ui, &label(hi), &label(lo)) + ui.spacing().item_spacing.x } else { 0.0 };
        let avail = ui.available_size();
        // in a narrow room the block goes without the scale: the filter's histogram is in the same colours
        let narrow = avail.x - scale_w < 300.0 * crate::fit::scale_of(ui.ctx());
        let (scale, scale_w) = if narrow { (false, 0.0) } else { (scale, scale_w) };
        // the summary's card takes the place of the chart beside the block, where there is room for it
        let least = 300.0 * crate::fit::scale_of(ui.ctx());
        let card = self.cube_summary_width(ui, scene, avail.x - scale_w, least);
        // the time profile where the block keeps its room beside it (classes have no numbers to profile)
        let profile_w = cube_profile::width(ui);
        let room = avail.x - scale_w - profile_w - ui.spacing().item_spacing.x;
        // (of a stack only the share missing by band: a mean over bands of different units says nothing)
        let numbers = scene.classes.is_none() && !(scene.info.stack && scene.show == Show::Values);
        let profile = card.is_none() && numbers && room >= 300.0 * crate::fit::scale_of(ui.ctx());
        // classes have no numbers to profile: their areas take its place
        let areas_w = areas::width(ui);
        let areas_room = avail.x - areas_w - ui.spacing().item_spacing.x - scale_w;
        let chart = card.is_none()
            && scene.classes.is_some()
            && scene.show == Show::Values
            // (beside the scale of dates the block does with a little less)
            && areas_room >= if dated { 240.0 } else { 300.0 } * crate::fit::scale_of(ui.ctx());
        let width = if let Some(card) = card {
            avail.x - scale_w - card - ui.spacing().item_spacing.x
        } else if profile {
            room
        } else if chart {
            areas_room
        } else {
            avail.x - scale_w
        };
        if !profile {
            self.cube_view.profile.hidden();
        }
        let list = scene.show == Show::Values && scene.classes.is_some();
        self.cube_view.classes.hidden(list, list && scene.of.is_change());
        let size = vec2(width.max(64.0), avail.y.max(100.0));
        ui.horizontal_top(|ui| {
            self.cube_canvas(ui, size, scene);
            self.cube_summary_button(ui, scene);
            if profile {
                self.cube_time_profile(ui, vec2(profile_w, size.y), scene);
            }
            if chart {
                self.cube_area_chart(ui, vec2(areas_w, size.y), scene);
            }
            if let Some(card) = card {
                self.cube_summary_beside(ui, vec2(card, size.y), scene);
            }
            if scale {
                colour_scale(ui, size.y, scene.first_cmap.unwrap_or(scene.cmap), lo, hi, &label);
            }
        });
    }

    /// The time profile (cube_profile.rs): a click or a drag on it is the program's date.
    fn cube_time_profile(&mut self, ui: &mut Ui, size: egui::Vec2, scene: &Scene) {
        let Some(s) = &self.session else { return };
        let src = detail::source(s, &self.cube_full);
        // (the numbers of a window are an area's, cropped or not)
        let window = || (scene.source != 0).then(|| [0, 0, scene.voxels[0] as usize, scene.voxels[1] as usize]);
        let input = cube_profile::Input {
            source: src.id,
            area: scene.place.area(scene.voxels).or_else(window),
            slots_shown: scene.place.crop.lo[2] as usize..scene.place.crop.hi[2] as usize,
            info: &scene.info,
            overview: src.overview,
            complete: scene.complete,
            slots: &scene.slots,
            refs: &scene.refs,
            of: scene.of,
            axis: &scene.axis,
            gaps: scene.show == Show::Gaps,
            filter: scene.filter,
            cmap: scene.cmap,
            range: scene.shared_range(),
            mark: scene.mark,
        };
        if let Some(z) = self.cube_view.profile.show(ui, size, &input)
            && let Some(date) = nearest_date(&scene.slots, z)
        {
            self.cube_go_to(ui.ctx(), date);
        }
    }

    /// The Gaps view's line: the share of missing values.
    fn cube_gaps_text(&mut self, ui: &mut Ui, scene: &Scene) {
        let Some(s) = &self.session else { return };
        let src = detail::source(s, &self.cube_full);
        let Some(stats) = src.stats else {
            ui.weak("Computing the statistics...");
            return;
        };
        let key = (src.id, src.stats_gen.wrapping_mul(1000003).wrapping_add(scene.info.id));
        let area = scene.place.area(scene.voxels);
        if self.cube_view.gaps.is_none_or(|g| (g.0, g.1) != (key, area)) {
            let info = &scene.info;
            let dates = (0..info.t()).filter(|&t| self.display.season.contains(info, t)).count() as f64;
            let (mut with, mut missing) = (0u64, 0.0f64);
            let (w, h) = (scene.voxels[0] as usize, scene.voxels[1] as usize);
            let [x0, y0, x1, y1] = area.unwrap_or([0, 0, w, h]);
            for row in (y0..y1).filter_map(|y| stats.s0.get(y * w + x0..y * w + x1)) {
                for p in row {
                    if p[3] > 0.0 {
                        with += 1;
                        missing += dates - f64::from(p[3]);
                    }
                }
            }
            let share = missing / (with as f64 * dates).max(1.0);
            let never = 1.0 - with as f64 / ((x1 - x0) * (y1 - y0)).max(1) as f64;
            self.cube_view.gaps = Some((key, area, share, never));
        }
        let Some((_, _, share, never)) = self.cube_view.gaps else { return };
        ui.horizontal_wrapped(|ui| {
            let h = ui.text_style_height(&egui::TextStyle::Body) * 0.75;
            let (r, _) = ui.allocate_exact_size(vec2(h, h), Sense::hover());
            ui.painter().rect_filled(r, 2.0, Color32::from_rgb(WARM[0], WARM[1], WARM[2]));
            let mut text = format!("{} of the values are missing", percent(share));
            if never > 0.0 {
                let any = if scene.info.spectral || scene.info.stack { "in any band" } else { "at any date" };
                text +=
                    &format!("; {} of the pixels have no value {any} (left see-through, not counted)", percent(never));
            }
            ui.label(text);
        });
    }

    /// The block: its input, its picture (drawn again only when something changed), the edges and labels over it,
    /// the voxel under the pointer.
    fn cube_canvas(&mut self, ui: &mut Ui, size: egui::Vec2, scene: &Scene) {
        let (rect, resp) = ui.allocate_exact_size(size, Sense::click_and_drag());
        self.cube_view.seen_canvas = rect;
        let ppp = ui.ctx().pixels_per_point();
        let most = self.render_state.device.limits().max_texture_dimension_2d.min(4096) as f32;
        let pixels = [
            (rect.width() * ppp).round().clamp(1.0, most) as u32,
            (rect.height() * ppp).round().clamp(1.0, most) as u32,
        ];
        let image = pixels.map(|v| v as f32);
        let k = vec2(image[0] / rect.width().max(1.0), image[1] / rect.height().max(1.0));
        self.cube_prepare(ui.ctx(), Some(scene.variant()));
        let ready = self.cube_view.renderer.as_ref().is_some_and(|r| r.has(scene.variant()));
        if self.cube_view.front.is_none() && !ready {
            ui.painter().text(
                rect.center(),
                Align2::CENTER_CENTER,
                "Preparing the cube...",
                body_font(ui.painter()),
                ui.visuals().weak_text_color(),
            );
            return;
        }
        if !scene.ready {
            // (an anomaly's or a change's range is its sample's: nothing is drawn before it)
            self.cube_view.settled = false;
            ui.painter().text(
                rect.center(),
                Align2::CENTER_CENTER,
                "Counting the values...",
                body_font(ui.painter()),
                ui.visuals().weak_text_color(),
            );
            return;
        }
        let on_handle = self.cube_input(ui, &resp, rect, image, k, scene);
        let projection = scene.projection(&self.cube_view.camera, scene.height, image);

        // (the date dragged changes the block only when it is cut there; a handle held still is no movement: the box
        // it changes is, cube_handle_input)
        let dragged = resp.dragged()
            && !self.cube_view.place.dragging()
            && (self.cube_view.date_drag.is_none() || scene.cut.is_some());
        let moving = dragged || self.cube_view.moved.is_some_and(|m| m.elapsed() < MOVING);
        if moving {
            ui.ctx().request_repaint_after(MOVING);
        }
        let bg = theme::map_background();
        let show = scene.show;
        let key = {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            let c = &self.cube_view.camera;
            [c.azimuth, c.elevation, c.zoom, c.pan[0], c.pan[1], scene.height].map(f32::to_bits).hash(&mut h);
            (pixels, show, scene.cmap, &scene.slots, scene.complete, scene.info.id).hash(&mut h);
            (scene.of, &scene.refs).hash(&mut h);
            // (of classes' changes: which, and the rest grey or hidden; of the first times: which were found)
            (scene.pair, scene.dim, scene.first.as_ref().map(|f| f.times.id()), scene.first_cmap).hash(&mut h);
            scene.range.map(f32::to_bits).hash(&mut h);
            scene.ranges().map(|r| r.iter().map(|r| r.map(f32::to_bits)).collect::<Vec<_>>()).hash(&mut h);
            bg.map(f32::to_bits).hash(&mut h);
            scene.classes.as_ref().map(|c| Arc::as_ptr(c) as usize).hash(&mut h);
            scene.rgb.map(|(b, r)| (b, r.map(f32::to_bits))).hash(&mut h);
            let filter = scene.filter.map(|r| (r.map(f32::to_bits), scene.dim));
            (scene.cut, filter, scene.span.map(f32::to_bits)).hash(&mut h);
            (scene.place.crop, scene.place.frame).hash(&mut h);
            let wall = scene.wall.as_ref().map(|w| w.iter().map(|p| p.map(f32::to_bits)).collect::<Vec<_>>());
            (wall, scene.floor).hash(&mut h);
            if let Some(src) = self.cube_source() {
                (src.id, src.stats_gen, src.stats.is_some(), src.cube.is_some_and(|c| c.is_half())).hash(&mut h);
            }
            h.finish()
        };
        if !self.cube_export.running(export::Of::Cube) {
            self.cube_collect();
            self.cube_submit(ui.ctx(), scene, projection, key, moving);
        }
        let view = &mut self.cube_view;
        view.settled = view.job.is_none() && view.front.is_some_and(|f| f.full && f.key == key);
        let full = view.settled && scene.complete && self.session.as_ref().is_some_and(|s| s.stats.is_some());
        self.cube_trace("picture in full", full);
        let view = &mut self.cube_view;

        let Some(front) = view.front else { return };
        let Some(&texture) = self.map_textures.get(&front.slot) else { return };
        // the picture shown may be of the camera a moment ago: what is drawn over it follows it
        let projection = front.projection;
        let k = vec2(projection.image[0] / rect.width().max(1.0), projection.image[1] / rect.height().max(1.0));
        let painter = ui.painter_at(rect);
        painter.image(texture, rect, Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)), Color32::WHITE);
        let at = |v: [f32; 3]| {
            let p = projection.project(v);
            pos2(rect.min.x + p[0] / k.x, rect.min.y + p[1] / k.y)
        };
        // (not over another series' picture, nor the overview's over a window's)
        if projection.shape.voxels != scene.voxels || front.source != scene.source {
            return;
        }
        let mark = self.date_mark(&painter, scene, &projection, rect);
        draw_marks(&painter, scene, &projection, show, &at, mark.as_ref().map(Mark::label), &Ink::SCREEN);
        draw_caption(&painter, scene, rect, &at, &Ink::SCREEN);
        curtain::draw_line(&painter, scene, &at);
        place::draw_pins(&painter, &self.cube_pin_marks(scene, &projection, rect));
        self.cube_menu(&resp, scene, &projection, rect, k);
        let dragging = self.cube_view.date_drag.is_some();
        let on_mark = !on_handle && resp.hover_pos().filter(|p| mark.as_ref().is_some_and(|m| m.takes(*p))).is_some();
        if let Some(m) = &mark {
            m.draw(&painter, dragging || (on_mark && !resp.dragged()));
        }
        if dragging || (on_mark && !resp.dragged()) {
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
        } else if resp.dragged() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
        } else if resp.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
        }
        // (the handles over the mark's outline)
        if self.cube_handles(ui, &resp, scene, &projection, &painter, rect) {
            return;
        }
        if let Some(p) = resp.hover_pos()
            && !resp.dragged()
            && !egui::Popup::is_id_open(ui.ctx(), egui::Popup::default_response_id(&resp))
        {
            if on_mark {
                let what = if scene.info.spectral { "band" } else { "date" };
                resp.on_hover_text_at_pointer(format!("Drag up or down: the {what} the whole program shows"));
                return;
            }
            let pixel = [(p.x - rect.min.x) * k.x, (p.y - rect.min.y) * k.y];
            if let Some(hit) = self.cube_pick(scene, &projection, pixel) {
                let lines = self.cube_describe(scene, &hit);
                // the pixel's curve in the Time series chart, as the map's pointer shows it
                let (col, row) = self.cube_pixel(scene, &hit);
                self.series.pointer_on_map = true;
                if !self.opts.scripted() {
                    self.set_hover(Some((col, row)));
                }
                resp.on_hover_ui_at_pointer(|ui| {
                    for l in &lines {
                        ui.label(l);
                    }
                });
            }
        }
    }

    /// The mark of the date shown, over the picture of `projection` in `rect`.
    fn date_mark(&self, painter: &egui::Painter, scene: &Scene, projection: &Projection, rect: Rect) -> Option<Mark> {
        let c = scene.place.crop;
        // (a date outside the crop has no mark)
        let slot = scene.mark.filter(|&m| (c.lo[2] as usize..c.hi[2] as usize).contains(&m))?;
        let mark = cube_date::mark(painter, &scene.info, scene.date, slot, scene.cut.is_some(), &c, projection, rect);
        Some(if scene.wall.is_some() { mark.quiet() } else { mark })
    }

    /// The pipelines, made in threads of their own, one at a time: compiling one takes most of a second with
    /// Direct3D 12's compiler. `wanted`: the view's, if it is not there yet.
    fn cube_prepare(&mut self, ctx: &egui::Context, wanted: Option<Variant>) {
        let view = &mut self.cube_view;
        if let Some(r) = view.renderer_rx.as_ref().and_then(|rx| rx.try_recv().ok()) {
            view.renderer = Some(r);
            view.renderer_rx = None;
        }
        if let (Some(r), Some((v, pipeline))) =
            (&mut view.renderer, view.compiling.as_ref().and_then(|rx| rx.try_recv().ok()))
        {
            r.add(v, pipeline);
            view.compiling = None;
        }
        if let Some(r) = &view.renderer {
            let Some(v) = wanted.filter(|&v| view.compiling.is_none() && !r.has(v)) else { return };
            let (tx, rx) = std::sync::mpsc::channel();
            let (compiler, ctx, viewport) = (r.compiler(), ctx.clone(), ctx.viewport_id());
            janus_gdal::thread::Builder::new()
                .name("cube pipeline".into())
                .spawn(move || {
                    let _ = tx.send((v, compiler.compile(v)));
                    ctx.request_repaint_of(viewport);
                })
                .expect("thread");
            view.compiling = Some(rx);
            return;
        }
        if view.renderer_rx.is_some() {
            return;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let (device, ctx, viewport) = (self.render_state.device.clone(), ctx.clone(), ctx.viewport_id());
        janus_gdal::thread::Builder::new()
            .name("cube pipelines".into())
            .spawn(move || {
                let _ = tx.send(Renderer::for_device(&device));
                ctx.request_repaint_of(viewport);
            })
            .expect("thread");
        view.renderer_rx = Some(rx);
    }

    /// What the GPU has finished since the last frame, taken into the estimates.
    fn cube_collect(&mut self) {
        let view = &mut self.cube_view;
        let Some(ms) = view.job.as_ref().and_then(|j| j.timing.ms()) else { return };
        let Some(job) = view.job.take() else { return };
        match job.work {
            Work::Means(voxels) => view.means_quality.slab_done(voxels, ms),
            Work::Bricks(voxels) => view.quality.slab_done(voxels, ms),
            Work::Picture(kind, rays) => view.quality.observe(kind, rays, ms),
            Work::Band(kind, rays, rows) => {
                let Some(r) = &mut view.refine else { return };
                r.last = Some((rows, ms));
                r.rays += rays;
                r.ms += ms;
                r.pieces += 1;
                r.longest = r.longest.max(ms);
                // the whole picture is what the estimate learns from: its bands differ in cost
                if view.front.is_some_and(|f| f.full && f.key == r.key) {
                    view.quality.observe(kind, r.rays, r.ms);
                    if view.slowdown > 1.0 {
                        eprintln!(
                            "cube: still picture in {:.0} ms, {} pieces, longest {:.1} ms; moving at {} of each side",
                            r.started.elapsed().as_secs_f64() * 1000.0,
                            r.pieces,
                            r.longest,
                            view.quality.scale()
                        );
                    }
                    view.refine = None;
                }
            }
        }
    }

    /// The next submission toward the picture asked for (`key`), if the GPU has none: the moving picture while the
    /// camera moves (or first, when the still one takes long), then the bricks a slab at a time, then the still
    /// picture a band at a time. An anomaly from the same time of year first has its monthly means made, in bands.
    fn cube_submit(&mut self, ctx: &egui::Context, scene: &Scene, projection: Projection, key: u64, moving: bool) {
        let view = &self.cube_view;
        if view.job.is_some() {
            return;
        }
        let shown = view.front.is_some_and(|f| f.key == key);
        if shown && (moving || view.front.is_some_and(|f| f.full)) {
            return;
        }
        let back = if view.front.is_some_and(|f| f.slot == CUBE_SLOTS[0]) { CUBE_SLOTS[1] } else { CUBE_SLOTS[0] };
        let show = scene.show;
        let pixels = projection.image.map(|v| v as u32);
        // the bricks know which pixels can have gaps from the statistics: none before them, and again after
        let stats = self.cube_source().filter(|s| s.stats.is_some()).map(|s| (s.id, s.stats_gen));
        let cube = self.session.as_ref().and_then(|s| detail::source(s, &self.cube_full).cube);
        let (Some(gpu), Some(cube)) = (self.gpu.as_ref(), cube) else { return };
        let view = &mut self.cube_view;
        let Some(renderer) = view.renderer.as_mut() else { return };
        if stats != view.bricks_stats {
            renderer.drop_bricks();
            view.bricks_stats = stats;
        }
        let still = still_picture(scene, projection, theme::map_background());
        if scene.complete && !renderer.means_ready(cube, &still) {
            let (start, voxels) = (Started::new(gpu), view.means_quality.slab_voxels());
            let voxels = renderer.make_means(gpu, cube, &scene.slots, &scene.refs, voxels);
            if voxels > 0 {
                let timing = timing(gpu, start, view.slowdown, ctx);
                view.job = Some(Job { timing, work: Work::Means(voxels) });
            }
            return;
        }
        let wanted = scene.complete && stats.is_some();
        let ready = wanted && renderer.bricks_ready(gpu, cube, &still);
        if let Some(s) = &self.session {
            trace(&mut view.traced, s.opened, "bricks", ready);
        }
        let gaps = show == Show::Gaps;
        let whole = f64::from(pixels[0]) * f64::from(pixels[1]);
        // (dimmed, the walk is the plain one)
        let filtered = (scene.filter.is_some() || scene.of.is_change() || scene.first.is_some()) && !scene.dim;
        let kind = |bricks: bool| match &scene.wall {
            Some(_) => cube_quality::CURTAIN,
            None => cube_quality::view(gaps, filtered, bricks),
        };
        // (the view's pipeline still being compiled: its bricks meanwhile, the picture before it left as it is)
        let compiled = renderer.has(scene.variant());
        if !compiled && (ready || !wanted) {
            return;
        }
        let last = view.quality.predict(kind(wanted), whole * 4.0);
        let preview = compiled && !shown && (moving || last.is_none_or(|ms| ms > BUDGET_MS));
        let kind = kind(ready);
        if preview {
            // (drawn over whatever a still picture had done there)
            view.refine = None;
        }
        let (size, rays, filter) = if preview {
            let scale = view.quality.moving_scale(kind, whole);
            let size = pixels.map(|v| ((v as f32 * scale).round() as u32).max(1));
            (size, 1, if scale < 1.0 { wgpu::FilterMode::Linear } else { wgpu::FilterMode::Nearest })
        } else if wanted && !ready {
            let (start, voxels) = (Started::new(gpu), view.quality.slab_voxels());
            let voxels = renderer.make_bricks(gpu, cube, &still, voxels);
            if voxels > 0 {
                let timing = timing(gpu, start, view.slowdown, ctx);
                view.job = Some(Job { timing, work: Work::Bricks(voxels) });
            }
            return;
        } else {
            (pixels, 2, wgpu::FilterMode::Nearest)
        };
        let picture = Picture { projection: projection.resized(size.map(|v| v as f32)), rays, bricks: ready, ..still };
        let band = (!preview).then(|| {
            if view.refine.as_ref().is_none_or(|r| r.key != key) {
                view.refine = Some(Refine {
                    key,
                    next: 0,
                    last: None,
                    rays: 0.0,
                    ms: 0.0,
                    pieces: 0,
                    longest: 0.0,
                    started: Instant::now(),
                });
            }
            let (next, last) = view.refine.as_ref().map_or((0, None), |r| (r.next, r.last));
            let rows = view.quality.band_rows(kind, [size[0] * 4, size[1]], size[1] - next, last);
            next..next + rows
        });
        let Some((texture, _)) = self.target_texture(back, size) else { return };
        {
            let rs = &self.render_state;
            let Some(target) = self.gpu.as_ref().and_then(|g| g.target(back)) else { return };
            rs.renderer.write().update_egui_texture_from_wgpu_texture(&rs.device, &target.view, filter, texture);
        }
        let cube = self.session.as_ref().and_then(|s| detail::source(s, &self.cube_full).cube);
        let (Some(gpu), Some(cube)) = (self.gpu.as_mut(), cube) else { return };
        let view = &mut self.cube_view;
        let Some(renderer) = &mut view.renderer else { return };
        let start = Started::new(gpu);
        if !renderer.draw_rows(gpu, back, size, cube, &picture, band.clone()) {
            return;
        }
        let front = Front { slot: back, source: scene.source, key, full: !preview, projection };
        let work = match band {
            None => {
                view.front = Some(front);
                Work::Picture(kind, f64::from(size[0]) * f64::from(size[1]))
            }
            Some(rows) => {
                if let Some(r) = &mut view.refine {
                    r.next = rows.end;
                }
                // shown once its last band is on its way (the interface's own drawing comes after it)
                if rows.end >= size[1] {
                    view.front = Some(front);
                }
                let n = rows.end - rows.start;
                Work::Band(kind, f64::from(size[0]) * f64::from(n) * 4.0, n)
            }
        };
        view.job = Some(Job { timing: timing(gpu, start, view.slowdown, ctx), work });
    }

    /// A date of the block taken for the program's.
    fn cube_go_to(&mut self, ctx: &egui::Context, date: usize) {
        if date != self.display.t {
            self.set_date(date);
            self.map.dirty = true;
            self.cube_view.moved = Some(Instant::now());
            ctx.request_repaint();
        }
    }

    /// Left drag turns (on the date's mark: changes the date), middle or Shift + left drag moves, the wheel zooms at
    /// the pointer, a click goes to the voxel's date, a double click resets the view.
    fn cube_input(
        &mut self,
        ui: &Ui,
        resp: &Response,
        rect: Rect,
        image: [f32; 2],
        k: egui::Vec2,
        scene: &Scene,
    ) -> bool {
        let projection = scene.projection(&self.cube_view.camera, scene.height, image);
        let shift = ui.input(|i| i.modifiers.shift);
        let painter = ui.painter_at(rect);
        let mark = self.date_mark(&painter, scene, &projection, rect);
        let label = mark.as_ref().map(Mark::label);
        let on_handle = self.cube_handle_input(ui, resp, scene, &projection, rect, label);
        if resp.drag_started_by(PointerButton::Primary)
            && !shift
            && !on_handle
            && let Some(p) = ui.input(|i| i.pointer.press_origin())
            && let (Some(m), Some(slot)) = (&mark, scene.mark)
            && m.per_slot > 0.0
            && m.takes(p)
        {
            self.cube_view.date_drag = Some(DateDrag { z: slot as f32 + 0.5, y: p.y });
        }
        if let Some(drag) = self.cube_view.date_drag {
            if let (Some(p), Some(m)) = (resp.interact_pointer_pos(), &mark)
                && resp.dragged()
                && m.per_slot > 0.0
            {
                let (lo, hi) = (scene.place.crop.lo[2] as usize, scene.place.crop.hi[2] as usize);
                let z = drag.z + (drag.y - p.y) / m.per_slot;
                if let Some(date) = nearest_date(&scene.slots[lo..hi], z - lo as f32) {
                    self.cube_go_to(ui.ctx(), date);
                }
            }
            if !resp.dragged() {
                self.cube_view.date_drag = None;
            }
        }
        let now = ui.input(|i| i.time);
        if resp.double_clicked() {
            // (the first click of the two changed the date: given back)
            if let Some((when, date)) = self.cube_view.clicked.take()
                && now - when < 0.6
            {
                self.cube_go_to(ui.ctx(), date);
            }
        } else if resp.clicked()
            && let Some(p) = resp.interact_pointer_pos()
        {
            self.cube_view.clicked = Some((now, self.display.t));
            if !on_handle && !mark.as_ref().is_some_and(|m| m.takes(p)) {
                let pixel = [(p.x - rect.min.x) * k.x, (p.y - rect.min.y) * k.y];
                // (the floor is the image of the date shown)
                if let Some(hit) = self.cube_pick(scene, &projection, pixel).filter(|h| h.surface != Surface::Floor) {
                    self.cube_go_to(ui.ctx(), hit.date);
                }
            }
        }
        let view = &mut self.cube_view;
        let before = view.camera;
        let d = resp.drag_delta();
        if d != egui::Vec2::ZERO && view.date_drag.is_none() && !view.place.dragging() {
            if resp.dragged_by(PointerButton::Middle) || (shift && resp.dragged_by(PointerButton::Primary)) {
                view.camera = projection.panned([d.x * k.x, d.y * k.y]);
            } else if resp.dragged_by(PointerButton::Primary) {
                view.camera.turn(d.x * 0.4, d.y * 0.4);
            }
        }
        if let Some(p) = resp.hover_pos() {
            let (wheel, pinch) = ui.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
            let factor = (wheel / 250.0).exp() * pinch;
            if factor != 1.0 {
                let pixel = [(p.x - rect.min.x) * k.x, (p.y - rect.min.y) * k.y];
                view.camera = scene.projection(&view.camera, scene.height, image).zoomed_at(factor, pixel);
            }
            if wheel != 0.0 {
                // (the panel does not scroll under it)
                ui.ctx().input_mut(|i| i.smooth_scroll_delta = egui::Vec2::ZERO);
            }
        }
        if resp.double_clicked() && !on_handle {
            view.camera = Camera::isometric();
        } else if view.camera != before {
            view.moved = Some(Instant::now());
        }
        on_handle
    }

    /// The voxel under image pixel `at`, by the CPU's walk over the overview with the shader's rules.
    fn cube_pick(&self, scene: &Scene, projection: &Projection, at: [f32; 2]) -> Option<cube3d::Hit> {
        let (info, ov) = (&scene.info, self.cube_source()?.overview);
        let layers: Vec<&[f32]> = (0..info.t()).map(|t| ov.layer(t).unwrap_or(&[])).collect();
        let table = self.cube_class_table();
        let lut = colormaps::all()[scene.first_cmap.unwrap_or(scene.cmap)].lut();
        let paint = Paint {
            show: scene.show,
            of: scene.of,
            range: scene.range,
            lut: &lut,
            classes: table.as_deref(),
            rgb: scene.rgb,
            bg: [0.0; 4],
            cut: scene.cut,
            crop: Some(scene.place.crop),
            filter: scene.filter,
            dim: scene.dim,
            wall: scene.wall.as_deref(),
            floor: scene.floor,
            first: scene.first.as_ref().map(|f| &f.times),
            ranges: scene.ranges(),
        };
        let (size, slots, refs) = ([ov.w, ov.h], &scene.slots, &scene.refs);
        cube_quantity::with_voxels(size, &layers, slots, refs, scene.of, scene.pair, |voxels| {
            cube3d::walk(voxels, &paint, projection.origin(at), projection.d)
        })
    }

    /// The map's class table as the CPU reads it: a hidden class is see-through.
    fn cube_class_table(&self) -> Option<Vec<u8>> {
        let stack = self.session.as_ref().is_some_and(|s| s.info.stack);
        (self.classes.on() && !stack).then(|| {
            let mut table = [128u8, 128, 128, 255].repeat(CLASS_LUT_SIZE as usize);
            for c in self.classes.list.iter().filter(|c| c.value >= 0 && (c.value as u32) < CLASS_LUT_SIZE) {
                table[c.value as usize * 4 + 3] = if c.visible { 255 } else { 0 };
            }
            table
        })
    }

    /// An anomaly's or a change's lines of the tooltip: the value, what it is compared with and the difference.
    fn cube_describe_difference(&self, scene: &Scene, hit: &cube3d::Hit) -> Vec<String> {
        let info = &scene.info;
        let Some(ov) = self.cube_source().map(|s| s.overview) else { return Vec::new() };
        let layers: Vec<&[f32]> = (0..info.t()).map(|t| ov.layer(t).unwrap_or(&[])).collect();
        let (size, slots, refs) = ([ov.w, ov.h], &scene.slots, &scene.refs);
        let (reference, date) =
            cube_quantity::with_voxels(size, &layers, slots, refs, scene.of, scene.pair, |voxels| {
                voxels.reference(scene.of, hit.x, hit.y, hit.z)
            });
        let value = layers[hit.date].get(hit.y * ov.w + hit.x).copied().unwrap_or(f32::NAN);
        let db = unit(info);
        let number = |v: f32| format!("{}{db}", format_g(f64::from(v), 6));
        let mut lines = vec![format!("value {}", number(value))];
        let date = date.map_or("", |d| info.layers[d].label.as_str());
        lines.push(match scene.of {
            Quantity::FromMonth => {
                const MONTHS: [&str; 12] = [
                    "January",
                    "February",
                    "March",
                    "April",
                    "May",
                    "June",
                    "July",
                    "August",
                    "September",
                    "October",
                    "November",
                    "December",
                ];
                let month = scene.refs.get(hit.z).and_then(|&m| usize::try_from(m).ok()).unwrap_or(0);
                let years = || {
                    let of_month = scene.slots.iter().zip(&scene.refs).filter(|&(&t, &m)| t >= 0 && m == month as i32);
                    of_month.filter_map(|(&t, _)| info.layers[t as usize].label.get(..4))
                };
                let (first, last) = (years().min().unwrap_or(""), years().max().unwrap_or(""));
                format!("mean of {}, {first} to {last}: {}", MONTHS[month], number(reference))
            }
            Quantity::FromMean => format!("the pixel's mean: {}", number(reference)),
            Quantity::SinceSlot => format!("a year before, {date}: {}", number(reference)),
            _ => format!("the date before, {date}: {}", number(reference)),
        });
        let what = if scene.view == View::Change { "change" } else { "anomaly" };
        lines.push(format!("{what} {}{db}", signed(f64::from(hit.value))));
        lines
    }

    /// The image's column and row of a voxel (the middle of what it covers).
    fn cube_pixel(&self, scene: &Scene, hit: &cube3d::Hit) -> (usize, usize) {
        scene.grid.pixel(hit.x, hit.y)
    }

    /// The voxel's pixel, date and value, as the tooltip says them.
    fn cube_describe(&self, scene: &Scene, hit: &cube3d::Hit) -> Vec<String> {
        let mut lines = self.cube_describe_voxel(scene, hit);
        if let Some(f) = scene.first.as_ref().filter(|_| hit.surface != Surface::Floor) {
            let [w, ..] = scene.voxels.map(|v| v as usize);
            match f.times.at(hit.y * w + hit.x) {
                Some((z, already)) if z == hit.z => {
                    let mut line = if already { "already there at its first date" } else { "first time" }.to_string();
                    if scene.run > 1 {
                        line += &format!(", {} dates in a row", scene.run);
                    }
                    lines.push(line);
                }
                _ => {}
            }
        }
        lines
    }

    fn cube_describe_voxel(&self, scene: &Scene, hit: &cube3d::Hit) -> Vec<String> {
        let info = &scene.info;
        let (col, row) = self.cube_pixel(scene, hit);
        let [w, h, _] = scene.voxels.map(|v| v as usize);
        let [_, _, across, down] = scene.grid.window;
        let approx = if w < across || h < down { "  (overview)" } else { "" };
        let mut lines = vec![format!("col {col}  row {row}{approx}")];
        if let (Some(rgb), Some((bands, _))) = (hit.rgb, scene.rgb) {
            for (v, b) in rgb.iter().zip(bands) {
                lines.push(format!("{}: {}{}", info.layers[b].label, format_g(f64::from(*v), 6), unit(info)));
            }
        } else {
            lines.push(info.layers[hit.date].label.clone());
            if info.spectral {
                lines.push(format!("{:.1} nm", info.layers[hit.date].time));
            }
            if self.classes.on() && !info.stack && scene.show == Show::Values {
                lines.extend(self.cube_describe_class(scene, hit));
                return lines;
            }
            if scene.of != Quantity::Value {
                lines.extend(self.cube_describe_difference(scene, hit));
                return lines;
            }
            lines.push(if hit.value.is_nan() {
                "no data".to_string()
            } else if self.classes.on() && !info.stack {
                format!("class {}", self.classes.name_of(hit.value))
            } else {
                format!("value {}{}", format_g(f64::from(hit.value), 6), unit(info))
            });
            lines.extend(scene.ranges().and_then(|r| bands::range_line(info, r, hit.date)));
        }
        lines
    }

    /// What `--measure-cube` times: the values, the top 5 % of them alone and with the others dimmed, the block cut
    /// at its middle, the gaps, then the anomaly and the change the tab would show (where there are any), each whole
    /// and with the 2 % at its low end alone.
    fn measure_cube_cases(&self, scene: &Scene) -> Option<Vec<Case>> {
        let overview = self.cube_source()?.overview;
        let dates: Vec<usize> = scene.slots.iter().filter_map(|&t| usize::try_from(t).ok()).collect();
        let top = Values::of(overview, &dates, None, scene.span).quantile(0.95);
        let case = |name, show, cut, filter| Case {
            name,
            show,
            of: Quantity::Value,
            refs: Vec::new(),
            pair: [-1; 2],
            range: scene.range,
            span: scene.span,
            cmap: scene.cmap,
            cut,
            filter,
            dim: false,
            crop: None,
            wall: None,
            first: None,
        };
        // the middle half of the columns and rows
        let [w, h, n] = scene.voxels;
        let middle = Crop { lo: [w / 4, h / 4, 0], hi: [w - w / 4, h - h / 4, n] };
        let mut cases = vec![
            case("Values", Show::Values, None, None),
            case("Top 5 %", Show::Values, None, Some([top, scene.span[1]])),
            Case { dim: true, ..case("Dimmed", Show::Values, None, Some([top, scene.span[1]])) },
            case("Cut", Show::Values, Some(scene.voxels[2].div_ceil(2)), None),
            case("Gaps", Show::Gaps, None, None),
            Case { crop: Some(middle), ..case("Cropped", Show::Values, None, None) },
        ];
        // (with --transect)
        if let Some(wall) = curtain::line(&self.transect, &scene.info, scene.grid) {
            cases.push(Case { wall: Some(wall), ..case("Curtain", Show::Values, None, None) });
        }
        // "First time only": of the values past the top 5 %, or of the classes' changes
        let first = |of, range, classes: Option<Vec<u8>>, run| {
            let times: Vec<f64> = scene.info.layers.iter().map(|l| l.time).collect();
            let (hue, _) = first::hues(&times, &scene.axis, 0..scene.slots.len());
            let search = first::Search {
                of,
                slots: scene.slots.clone(),
                refs: Vec::new(),
                pair: [-1; 2],
                range,
                classes,
                part: Crop::whole(scene.voxels),
                hue,
                run,
            };
            let start = Instant::now();
            let found = first::first_times(overview, &search);
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            println!("First times of {of:?}, {run} in a row, found in {ms:.0} ms");
            Some(Arc::new(found))
        };
        if scene.classes.is_none() {
            let filter = Some([top, f32::MAX]);
            first(Quantity::Value, filter, None, 3);
            let found = first(Quantity::Value, filter, None, 1);
            // (second, after the values it is compared with)
            cases.insert(1, Case { first: found, dim: false, ..case("First time", Show::Values, None, filter) });
        } else if scene.no_change.is_none() {
            first(Quantity::ClassBefore, None, self.cube_class_table(), 2);
            let found = first(Quantity::ClassBefore, None, self.cube_class_table(), 1);
            let change = case("First change", Show::Values, None, None);
            cases.insert(1, Case { of: Quantity::ClassBefore, first: found, dim: false, ..change });
        }
        if scene.classes.is_some() && scene.no_change.is_none() {
            let first = vec![0; scene.slots.len()];
            for (name, of, refs, dim) in [
                ("Changes", Quantity::ClassBefore, Vec::new(), false),
                ("Changes, grey", Quantity::ClassBefore, Vec::new(), true),
                ("Since first", Quantity::ClassFirst, first, false),
            ] {
                cases.push(Case { of, refs, dim, ..case(name, Show::Values, None, None) });
            }
        }
        if scene.no_differences.is_some() {
            return Some(cases);
        }
        let times: Vec<f64> = scene.info.layers.iter().map(|l| l.time).collect();
        let several = scene.info.time_is_date && cube_quantity::several_a_year(&times);
        let anomaly = if several {
            (Quantity::FromMonth, cube_quantity::months(&times, &scene.slots), "Anomaly", "Low 2 %")
        } else {
            (Quantity::FromMean, Vec::new(), "Anomaly", "Low 2 %")
        };
        let change = if several {
            (Quantity::SinceSlot, cube_quantity::year_before(&times, &scene.slots), "Change", "Falls 2 %")
        } else {
            (Quantity::SinceBefore, Vec::new(), "Change", "Falls 2 %")
        };
        let layers: Vec<&[f32]> = (0..overview.t).map(|t| overview.layer(t).unwrap_or(&[])).collect();
        let most = scene.span[1] - scene.span[0];
        for (of, refs, whole, low) in [anomaly, change] {
            let all = [0, 0, overview.w, overview.h];
            let sorted = cube_quantity::sample([overview.w, overview.h], &layers, &scene.slots, &refs, of, all, SAMPLE);
            let values = Values::from_sorted(sorted, [-most, most]);
            let reach = values.domain()[0].abs().max(values.domain()[1].abs());
            let m = values.quantile(COLOUR_TAIL).abs().max(values.quantile(1.0 - COLOUR_TAIL).abs());
            println!("{whole}: {of:?}, colours -{m} to +{m}, {low} up to {}", values.quantile(0.02));
            for (name, filter) in [(whole, None), (low, values.tail(false))] {
                cases.push(Case {
                    name,
                    show: Show::Values,
                    of,
                    refs: refs.clone(),
                    pair: [-1; 2],
                    range: [-m, m],
                    span: [-reach, reach],
                    cmap: self.display.cmap[Mode::Anomaly as usize],
                    cut: None,
                    filter,
                    dim: false,
                    crop: None,
                    wall: None,
                    first: None,
                });
            }
        }
        Some(cases)
    }

    /// For the self-test: a point on a side face of the block as it was drawn last, over a voxel of another date
    /// than `t`, and that date.
    pub(crate) fn cube_test_face(&mut self, ctx: &egui::Context, t: usize) -> Option<(Pos2, usize)> {
        let (scene, projection, rect, k) = self.cube_test_view(ctx)?;
        for (fx, fy) in [(0.42, 0.72), (0.58, 0.72), (0.42, 0.65), (0.58, 0.65), (0.45, 0.6), (0.55, 0.78)] {
            let p = rect.min + vec2(rect.width() * fx, rect.height() * fy);
            let pixel = [(p.x - rect.min.x) * k.x, (p.y - rect.min.y) * k.y];
            if let Some(hit) = self.cube_pick(&scene, &projection, pixel)
                && hit.date != t
                && hit.axis != 2
            {
                return Some((p, hit.date));
            }
        }
        None
    }

    /// For the self-test: a point of the curtain's wall at another date than `t` and that date, and a point of the
    /// floor; both clear of the date's mark.
    pub(crate) fn cube_test_curtain(&mut self, ctx: &egui::Context, t: usize) -> Option<(Pos2, usize, Pos2)> {
        let (scene, projection, rect, k) = self.cube_test_view(ctx)?;
        let painter = ctx.layer_painter(egui::LayerId::background());
        let mark = self.date_mark(&painter, &scene, &projection, rect);
        let (mut wall, mut floor) = (None, None);
        for i in 0..40 * 40 {
            let f = vec2((i % 40) as f32 + 0.5, (i / 40) as f32 + 0.5) / 40.0;
            let p = rect.min + vec2(rect.width() * f.x, rect.height() * f.y);
            if mark.as_ref().is_some_and(|m| m.takes(p)) {
                continue;
            }
            let pixel = [(p.x - rect.min.x) * k.x, (p.y - rect.min.y) * k.y];
            match self.cube_pick(&scene, &projection, pixel) {
                Some(hit) if hit.surface == Surface::Floor => floor = floor.or(Some(p)),
                Some(hit) if hit.surface != Surface::Block && hit.date != t => wall = wall.or(Some((p, hit.date))),
                _ => {}
            }
        }
        wall.zip(floor).map(|((p, date), floor)| (p, date, floor))
    }

    /// For the self-test: the voxel under the point `p` of the block: its pixel, date and value, and what the
    /// tooltip says of it.
    pub(crate) fn cube_test_voxel(&mut self, ctx: &egui::Context, p: Pos2) -> Option<([usize; 3], f32, Vec<String>)> {
        let (scene, projection, rect, k) = self.cube_test_view(ctx)?;
        let hit = self.cube_pick(&scene, &projection, [(p.x - rect.min.x) * k.x, (p.y - rect.min.y) * k.y])?;
        let (col, row) = self.cube_pixel(&scene, &hit);
        Some(([col, row, hit.date], hit.value, self.cube_describe(&scene, &hit)))
    }

    /// For the self-test: whether the block is of plates, its slots, its height, and the dates on its axis.
    pub(crate) fn cube_test_plates(&mut self, ctx: &egui::Context) -> Option<(bool, usize, f32, usize)> {
        let scene = self.cube_scene(ctx)?;
        Some((scene.plates, scene.slots.len(), scene.height, scene.axis.iter().flatten().count()))
    }

    /// For the self-test: a point of the block as it was drawn last over a voxel of another date than `t`, clear of
    /// the date's mark, and that date.
    pub(crate) fn cube_test_plate(&mut self, ctx: &egui::Context, t: usize) -> Option<(Pos2, usize)> {
        let (scene, projection, rect, k) = self.cube_test_view(ctx)?;
        let painter = ctx.layer_painter(egui::LayerId::background());
        let mark = self.date_mark(&painter, &scene, &projection, rect);
        (1..8).flat_map(|i| (1..16).map(move |j| (i, j))).find_map(|(i, j)| {
            let p = rect.min + vec2(rect.width() * i as f32 / 8.0, rect.height() * j as f32 / 16.0);
            if mark.as_ref().is_some_and(|m| m.takes(p)) {
                return None;
            }
            let pixel = [(p.x - rect.min.x) * k.x, (p.y - rect.min.y) * k.y];
            self.cube_pick(&scene, &projection, pixel).filter(|h| h.date != t).map(|h| (p, h.date))
        })
    }

    /// For the self-test: once "First time only" is found, the pixels that got there, those already there, and the
    /// middle date.
    pub(crate) fn cube_test_first(&mut self, ctx: &egui::Context) -> Option<(u64, u64, Option<usize>)> {
        let scene = self.cube_scene(ctx)?;
        let (arrived, already, middle) = scene.first.as_ref()?.times.tally();
        Some((arrived, already, middle.and_then(|z| scene.axis.get(z).copied().flatten())))
    }

    /// For the self-test: the filter the block is drawn with.
    pub(crate) fn cube_test_filter(&mut self, ctx: &egui::Context) -> Option<[f32; 2]> {
        self.cube_scene(ctx)?.filter
    }

    /// For the self-test: what a voxel shows, once the block of it is drawn whole.
    pub(crate) fn cube_test_quantity(&mut self, ctx: &egui::Context) -> Option<Quantity> {
        let scene = self.cube_scene(ctx)?;
        (scene.ready && self.cube_view.settled).then_some(scene.of)
    }

    /// For the self-test: the date's label (where it is dragged from), the points a slot takes, and the slots.
    pub(crate) fn cube_test_grip(&mut self, ctx: &egui::Context) -> Option<(Pos2, f32, usize)> {
        let (scene, projection, rect, _) = self.cube_test_view(ctx)?;
        let painter = ctx.layer_painter(egui::LayerId::background());
        let mark = self.date_mark(&painter, &scene, &projection, rect)?;
        Some((mark.label().center(), mark.per_slot, scene.slots.len()))
    }

    fn cube_test_view(&mut self, ctx: &egui::Context) -> Option<(Scene, Projection, Rect, egui::Vec2)> {
        let scene = self.cube_scene(ctx)?;
        let front = self.cube_view.front?;
        let rect = self.cube_view.seen_canvas;
        let k = vec2(front.projection.image[0] / rect.width(), front.projection.image[1] / rect.height());
        Some((scene, front.projection, rect, k))
    }

    /// `--measure-cube`: with the series loaded, the block drawn at 1920 x 1080 from 120 angles, each view, still
    /// and moving, with and without bricks, waiting for the GPU each time.
    pub(crate) fn measure_cube_step(&mut self, ctx: &egui::Context) -> Option<i32> {
        ctx.request_repaint();
        if self.opening.is_some() || !self.session.as_ref().is_some_and(|s| s.loaded() && s.uploaded.iter().all(|&u| u))
        {
            return None;
        }
        let why = self.analysis_tab_unavailable(TAB);
        if let Some(why) = why {
            eprintln!("--measure-cube: the cube {why}");
            return Some(1);
        }
        let scene = self.cube_scene(ctx)?;
        // (the statistics: the values' range the bricks need)
        self.cube_source()?.stats?;
        let cases = self.measure_cube_cases(&scene)?;
        let cube = detail::source(self.session.as_ref()?, &self.cube_full).cube?;
        let gpu = self.gpu.as_mut()?;
        let size = [1920u32, 1080];
        let image = size.map(|v| v as f32);
        let height = scene.height;
        let mut renderer = Renderer::new(gpu);
        let draw = |renderer: &mut Renderer, gpu: &mut janus_gpu::Gpu, camera: Camera, case: &Case, rays, bricks| {
            let start = Instant::now();
            let picture = case.picture(&scene, case.projection(&scene, &camera, height, image), rays, bricks);
            renderer.draw(gpu, CUBE_SLOTS[0], size, cube, &picture);
            let done = gpu.device().poll(wgpu::PollType::wait_indefinitely()).is_ok();
            if done { start.elapsed().as_secs_f64() * 1000.0 } else { f64::NAN }
        };
        let [w, h, n] = scene.voxels;
        let adapter = self.render_state.adapter.get_info();
        println!("adapter: {} ({:?}, {:?})", adapter.name, adapter.backend, adapter.device_type);
        println!("cube {w} x {h} x {n} slots ({} dates), drawn at {} x {}", scene.info.t(), size[0], size[1]);
        // the pipelines' and the target's first use
        let plain = &cases[0];
        draw(&mut renderer, gpu, Camera::isometric(), plain, 1, true);
        renderer.drop_bricks();
        let first = draw(&mut renderer, gpu, Camera::isometric(), plain, 1, true);
        let again = draw(&mut renderer, gpu, Camera::isometric(), plain, 1, true);
        if renderer.has_bricks() {
            println!("bricks made in about {:.1} ms", (first - again).max(0.0));
        } else {
            println!("no bricks on this device");
        }
        for case in &cases {
            // (the monthly means and the bricks of the case made before it is timed)
            draw(&mut renderer, gpu, Camera::isometric(), case, 1, true);
            for (quality, rays) in [("still", 2), ("moving", 1)] {
                for bricks in [true, false] {
                    let mut ms: Vec<f64> = (0..120)
                        .map(|a| {
                            let camera = Camera::looking_from(a as f32 * 3.0, [15.0, 35.0, 60.0][a % 3]);
                            draw(&mut renderer, gpu, camera, case, rays, bricks)
                        })
                        .collect();
                    ms.sort_by(f64::total_cmp);
                    println!(
                        "{:<8} {quality:<6} bricks {:<3}  median {:7.2} ms  p95 {:7.2} ms",
                        case.name,
                        if bricks { "yes" } else { "no" },
                        ms[ms.len() / 2],
                        ms[ms.len() * 95 / 100]
                    );
                }
            }
        }
        self.measure_cube_pieces(&scene, &cases)?;
        let gpu = self.gpu.as_mut()?;
        // (the last pictures were without bricks: they are still held)
        let target = size[0] as usize * size[1] as usize * 8;
        println!(
            "GPU memory added: {:.1} MB (bricks, monthly means and slots {:.2} MB, the target with its depth {:.1} MB)",
            (renderer.bytes() + target) as f64 / 1048576.0,
            renderer.bytes() as f64 / 1048576.0,
            target as f64 / 1048576.0
        );
        gpu.release_target(CUBE_SLOTS[0]);
        // once: the window takes a frame or two more to close
        self.opts.measure_cube = false;
        Some(0)
    }
}

/// A submission's timing that wakes the interface when it is done.
fn timing(gpu: &janus_gpu::Gpu, start: Started, slowdown: f64, ctx: &egui::Context) -> Timing {
    let (ctx, viewport) = (ctx.clone(), ctx.viewport_id());
    Timing::new(gpu, start, slowdown, move || ctx.request_repaint_of(viewport))
}

impl State {
    /// `--measure-cube`'s last part: the block drawn at 1920 x 1080 the way the tab draws it (the bricks in slabs,
    /// the moving picture at the scale the budget gives, the still one in bands), and the longest submission.
    fn measure_cube_pieces(&mut self, scene: &Scene, cases: &[Case]) -> Option<()> {
        let gpu = self.gpu.as_mut()?;
        let cube = detail::source(self.session.as_ref()?, &self.cube_full).cube?;
        let slowdown = self.cube_view.slowdown;
        let height = scene.height;
        let size = [1920u32, 1080];
        let wait = |gpu: &janus_gpu::Gpu, start: Instant| {
            let done = gpu.device().poll(wgpu::PollType::wait_indefinitely()).is_ok();
            if done { start.elapsed().as_secs_f64() * 1000.0 * slowdown } else { f64::NAN }
        };
        if slowdown > 1.0 {
            println!("in pieces, the GPU taken for {slowdown} times slower (JANUS_CUBE_SLOWDOWN):");
        } else {
            println!("in pieces, as the tab draws:");
        }
        let mut renderer = Renderer::new(gpu);
        let mut quality = Quality::default();
        let mut longest = 0.0f64;
        for case in cases {
            let name = case.name;
            let kind = match &case.wall {
                Some(_) => cube_quality::CURTAIN,
                None => cube_quality::view(case.show == Show::Gaps, case.filter.is_some() && !case.dim, true),
            };
            renderer.drop_bricks();
            let first = case.picture(scene, case.projection(scene, &Camera::isometric(), height, [1.0; 2]), 1, true);
            if case.of == Quantity::FromMonth {
                renderer.drop_means();
                let mut means = Quality::default();
                let (mut bands, mut band_ms, mut band_all) = (0, 0.0f64, 0.0);
                loop {
                    let start = Instant::now();
                    let voxels = renderer.make_means(gpu, cube, &scene.slots, &case.refs, means.slab_voxels());
                    if voxels == 0 {
                        break;
                    }
                    let ms = wait(gpu, start);
                    means.slab_done(voxels, ms);
                    bands += 1;
                    band_ms = band_ms.max(ms);
                    band_all += ms;
                }
                println!("{name} monthly means: {bands} bands, {band_all:.1} ms, longest {band_ms:.1} ms");
                longest = longest.max(band_ms);
            }
            let (mut slabs, mut slab_ms, mut slab_all) = (0, 0.0f64, 0.0);
            loop {
                let start = Instant::now();
                let voxels = renderer.make_bricks(gpu, cube, &first, quality.slab_voxels());
                if voxels == 0 {
                    break;
                }
                let ms = wait(gpu, start);
                quality.slab_done(voxels, ms);
                slabs += 1;
                slab_ms = slab_ms.max(ms);
                slab_all += ms;
            }
            println!("{name} bricks: {slabs} slabs, {slab_all:.1} ms, longest {slab_ms:.1} ms");
            let picture = |camera: Camera, size: [u32; 2], rays| {
                case.picture(scene, case.projection(scene, &camera, height, size.map(|v| v as f32)), rays, true)
            };
            let pixels = f64::from(size[0]) * f64::from(size[1]);
            let mut ms: Vec<f64> = (0..120)
                .map(|a| {
                    let camera = Camera::looking_from(a as f32 * 3.0, [15.0, 35.0, 60.0][a % 3]);
                    let scale = quality.moving_scale(kind, pixels);
                    let small = size.map(|v| ((v as f32 * scale).round() as u32).max(1));
                    let start = Instant::now();
                    renderer.draw_rows(gpu, CUBE_SLOTS[0], small, cube, &picture(camera, small, 1), None);
                    let ms = wait(gpu, start);
                    quality.observe(kind, f64::from(small[0]) * f64::from(small[1]), ms);
                    ms
                })
                .collect();
            let first = ms.iter().copied().fold(0f64, f64::max);
            // (the first pictures find the scale)
            let mut settled = ms.split_off(10);
            settled.sort_by(f64::total_cmp);
            println!(
                "{name} moving: scale {}, median {:.1} ms, p95 {:.1} ms, longest {first:.1} ms",
                quality.scale(),
                settled[settled.len() / 2],
                settled[settled.len() * 95 / 100]
            );
            let still = picture(Camera::isometric(), size, 2);
            let (mut row, mut last, mut pieces, mut all, mut most) = (0, None, 0, 0.0, 0.0f64);
            let began = Instant::now();
            while row < size[1] {
                let rows = quality.band_rows(kind, [size[0] * 4, size[1]], size[1] - row, last);
                let start = Instant::now();
                if !renderer.draw_rows(gpu, CUBE_SLOTS[0], size, cube, &still, Some(row..row + rows)) {
                    break;
                }
                let ms = wait(gpu, start);
                last = Some((rows, ms));
                row += rows;
                pieces += 1;
                all += ms;
                most = most.max(ms);
            }
            quality.observe(kind, pixels * 4.0, all);
            println!(
                "{name} still: {pieces} pieces, {all:.1} ms on the GPU ({:.1} ms here), longest {most:.1} ms",
                began.elapsed().as_secs_f64() * 1000.0
            );
            longest = longest.max(slab_ms).max(first).max(most);
        }
        println!("longest single submission: {longest:.1} ms");
        Some(())
    }
}

/// The choice of what an anomaly is from, or since when a change is.
fn since_choice(ui: &mut Ui, view: &mut CubeView) {
    const NAMES: [&str; 2] = ["the date before", "the first date"];
    ui.label("since");
    egui::ComboBox::from_id_salt("cube since").selected_text(NAMES[usize::from(view.since_first)]).show_ui(ui, |ui| {
        ui.selectable_value(&mut view.since_first, false, NAMES[0])
            .on_hover_text("Where a pixel's class is not its valid one before (gaps skipped, at most 8 slices back)");
        ui.selectable_value(&mut view.since_first, true, NAMES[1])
            .on_hover_text("Where a pixel's class is not its first one in the block: what has been converted");
    });
}

fn reference_choice(ui: &mut Ui, view: &mut CubeView, scene: &Scene) {
    let anomaly = scene.view == View::Anomaly;
    let (label, names) = if anomaly {
        ("from", ["the same time of year", "the pixel's mean"])
    } else {
        ("since", ["a year before", "the date before"])
    };
    // the second of the two: the mean, the date before
    let second = matches!(scene.of, Quantity::FromMean | Quantity::SinceBefore);
    let mut picked = second;
    ui.label(label);
    egui::ComboBox::from_id_salt(("cube reference", anomaly)).selected_text(names[usize::from(second)]).show_ui(
        ui,
        |ui| {
            let dated = scene.info.time_is_date;
            ui.add_enabled_ui(dated, |ui| ui.selectable_value(&mut picked, false, names[0]))
                .response
                .on_disabled_hover_text("Needs dates");
            ui.selectable_value(&mut picked, true, names[1]);
        },
    );
    if picked != second {
        let choice = if anomaly { &mut view.from_mean } else { &mut view.since_before };
        *choice = Some(picked);
    }
}

/// Corner `c` of a box (bit 0 east, bit 1 south, bit 2 top), in voxels.
fn box_corner(b: &Crop, c: usize) -> [f32; 3] {
    std::array::from_fn(|a| if c & (1 << a) == 0 { b.lo[a] } else { b.hi[a] } as f32)
}

/// What an anomaly's or a change's numbers are, at the top left of the block's room (the date's grip moves along the
/// right). In a small room it is said on more lines or in fewer words, and where nothing stays off the block, not at
/// all: the choice beside the block says it too.
fn draw_caption(painter: &egui::Painter, scene: &Scene, rect: Rect, at: &dyn Fn([f32; 3]) -> Pos2, ink: &Ink) {
    let info = &scene.info;
    let name = if info.multidim {
        Some(&info.md_variable)
    } else {
        (info.bands_per_date > 1).then(|| info.band_names.get((info.sel.band - 1).max(0) as usize)).flatten()
    };
    let name = name.map(String::as_str).filter(|n| !n.is_empty() && n.len() <= 24).unwrap_or("value");
    let (less, short) = match scene.of {
        Quantity::Value => return,
        Quantity::FromMonth => ("its month's mean", "month's mean"),
        Quantity::FromMean => ("the pixel's mean", "mean"),
        Quantity::SinceSlot => ("a year before", "year before"),
        Quantity::SinceBefore => ("the date before", "date before"),
        Quantity::ClassBefore => ("the date before", "date before"),
        Quantity::ClassFirst => ("the first date", "first date"),
    };
    let (long, short) = if scene.of.is_change() {
        (format!("classes changed since {less}"), format!("changed since {short}"))
    } else {
        (format!("{name} minus {less}"), format!("minus {short}"))
    };
    let font = body_font(painter);
    let text = |words: &str, color: Color32, width: f32| {
        painter.layout_job(egui::text::LayoutJob::simple(words.to_string(), font.clone(), color, width))
    };
    let corner = rect.min + vec2(4.0, 2.0);
    let shown = scene.place.crop;
    let point = |c: usize| at(box_corner(&shown, c));
    // (the dates' labels begin at the leftmost upper corner, and go down)
    let labels = [4, 5, 6, 7].map(point).into_iter().min_by(|a, b| a.x.total_cmp(&b.x));
    let floor = labels.map_or(rect.max.y, |p| p.y - 0.5 * font.size);
    let clear = |(words, share): (&str, f32)| {
        let room = Rect::from_min_size(corner, text(words, Color32::WHITE, rect.width() * share).size());
        room.max.y <= floor
            && !EDGES.iter().any(|&(a, b, _)| {
                let (a, b) = (point(a), point(b));
                (0..=32).any(|k| room.contains(a + (b - a) * (k as f32 / 32.0)))
            })
    };
    let ways = [(long.as_str(), 0.6), (long.as_str(), 0.4), (short.as_str(), 0.6), (short.as_str(), 0.3)];
    let Some((words, share)) = ways.into_iter().find(|&way| clear(way)) else { return };
    let width = rect.width() * share;
    painter.galley(corner + vec2(1.0, 1.0), text(words, ink.shade(220), width), ink.shadow);
    painter.galley(corner, text(words, ink.text, width), ink.text);
}

/// The edges of the block (those behind only in Gaps, faint), those of the whole box where it is cropped in its
/// place, the vertical axis' ticks and labels on the leftmost edge, the marks of long intervals, north on the ground.
fn draw_marks(
    painter: &egui::Painter,
    scene: &Scene,
    projection: &Projection,
    show: Show,
    at: &dyn Fn([f32; 3]) -> Pos2,
    taken: Option<Rect>,
    ink: &Ink,
) {
    let shown = scene.place.crop;
    let (lo, hi) = (shown.lo.map(|v| v as usize), shown.hi.map(|v| v as usize));
    let [w, h, n] = scene.voxels.map(|v| v as f32);
    let corner = |c: usize| box_corner(&shown, c);
    let (_, _, forward) = projection.camera.basis();
    let front: [bool; 6] = NORMALS.map(|m| m[0] * forward[0] + m[1] * forward[1] + m[2] * forward[2] < -1e-4);
    let line = |a: Pos2, b: Pos2, width: f32, color: Color32| {
        painter.line_segment([a, b], Stroke::new(width + 1.5, ink.shade(color.a() / 2)));
        painter.line_segment([a, b], Stroke::new(width, color));
    };
    let whole = Crop::whole(scene.voxels);
    if shown != whole && scene.place.frame.is_none() {
        for (a, b, _) in EDGES {
            line(at(box_corner(&whole, a)), at(box_corner(&whole, b)), 0.5, ink.line.gamma_multiply(0.3));
        }
    }
    // a curtain stands in an empty box: its 12 edges, thin
    if scene.wall.is_some() {
        for (a, b, _) in EDGES {
            line(at(corner(a)), at(corner(b)), 0.7, ink.line.gamma_multiply(0.5));
        }
    }
    for (a, b, faces) in EDGES.into_iter().filter(|_| scene.wall.is_none()) {
        let seen = faces.iter().any(|&f| front[f]);
        if seen {
            line(at(corner(a)), at(corner(b)), 1.0, ink.line.gamma_multiply(0.7));
        } else if show == Show::Gaps {
            line(at(corner(a)), at(corner(b)), 1.0, ink.line.gamma_multiply(0.25));
        } else if let Some(cut) = scene.cut.map(|_| scene.top()).filter(|_| a & 4 == 4 || b & 4 == 4) {
            // the whole box stays outlined above the cut
            let mut from = corner(a);
            if a & 4 == 0 {
                from[2] = cut as f32;
            }
            line(at(from), at(corner(b)), 1.0, ink.line.gamma_multiply(0.35));
        }
    }
    let font = body_font(painter);
    let text = |p: Pos2, anchor: Align2, s: &str| {
        painter.text(p + vec2(1.0, 1.0), anchor, s, font.clone(), ink.shade(220));
        painter.text(p, anchor, s, font.clone(), ink.text);
    };
    // the leftmost of the 4 vertical edges stands at the silhouette; of two in line, the nearer
    let depth = |c: usize| {
        let p = projection.shape.world(corner(c));
        p[0] * forward[0] + p[1] * forward[1] + p[2] * forward[2]
    };
    let left = (0..4)
        .min_by(|&a, &b| {
            let (xa, xb) = (at(corner(a)).x.round(), at(corner(b)).x.round());
            xa.total_cmp(&xb).then(depth(a).total_cmp(&depth(b)))
        })
        .unwrap_or(0);
    let (bottom, top) = (at(corner(left)), at(corner(left + 4)));
    let length = (top - bottom).length();
    // (seen from straight above the edge is a point)
    if length >= 24.0 {
        // (z: slots from the crop's bottom)
        let slots = hi[2] - lo[2];
        let along = |z: f64| bottom + (top - bottom) * (z as f32 / slots as f32);
        let row = painter.fonts_mut(|f| f.row_height(&font));
        let least = f64::from((row + 2.0) / length) * slots as f64;
        for (z, label) in ticks(&scene.info, &scene.axis[lo[2]..hi[2]], least, scene.plates) {
            let p = along(z);
            line(p, p - vec2(6.0, 0.0), 1.0, ink.line);
            // (over its tick rather than cut where the room ends)
            let width = painter.layout_no_wrap(label.clone(), font.clone(), Color32::WHITE).size().x;
            let end = (p.x - 9.0).max(painter.clip_rect().min.x + width + 1.0);
            text(pos2(end, p.y), Align2::RIGHT_CENTER, &label);
        }
        if !scene.info.spectral && scene.info.time_is_date {
            let times: Vec<f64> = scene.info.layers.iter().map(|l| l.time).collect();
            // (half way between the slots of the two dates: between two plates, the middle of the space)
            let slot = |d: usize| scene.axis.iter().position(|&a| a == Some(d));
            for d in long_intervals(&times) {
                let (Some(a), Some(b)) = (slot(d - 1), slot(d)) else { continue };
                let z = (a + 1 + b) as f64 / 2.0;
                if z > lo[2] as f64 && z < hi[2] as f64 {
                    let p = along(z - lo[2] as f64);
                    line(p - vec2(5.0, 0.0), p + vec2(5.0, 0.0), 2.0, LONG);
                }
            }
        }
    }
    if scene.north {
        // beside the rightmost ground corner, outside the box
        let right = (0..4).max_by(|&a, &b| at(corner(a)).x.total_cmp(&at(corner(b)).x)).unwrap_or(1);
        let c = projection.shape.world(corner(right));
        let voxel = projection.shape.voxel_size();
        let half = [w / 2.0, h / 2.0, n / 2.0];
        let ground = |x: f32, y: f32| at([x / voxel[0] + half[0], half[1] - y / voxel[1], lo[2] as f32]);
        let middle = projection.shape.world(std::array::from_fn(|a| (lo[a] + hi[a]) as f32 / 2.0));
        let (x, y) = (c[0] + 0.09 * (c[0] - middle[0]).signum(), c[1] + 0.03 * (c[1] - middle[1]).signum());
        let (mut a, mut b) = (ground(x, y - 0.06), ground(x, y + 0.06));
        // (under or over the date's label where that stands there)
        let letter = (b - a).normalized() * 11.0;
        let room = Rect::from_points(&[a, b, b + letter]).expand(font.size * 0.5);
        if let Some(t) = taken.filter(|t| t.intersects(room)) {
            let down = t.max.y + 2.0 - room.min.y;
            let below = room.max.y + down <= painter.clip_rect().max.y;
            let aside = vec2(0.0, if below { down } else { t.min.y - 2.0 - room.max.y });
            (a, b) = (a + aside, b + aside);
        }
        // (within a narrow canvas)
        let over = Rect::from_points(&[a, b, b + letter]).expand(font.size * 0.5).max.x - painter.clip_rect().max.x;
        if over > 0.0 {
            (a, b) = (a - vec2(over, 0.0), b - vec2(over, 0.0));
        }
        let d = b - a;
        if d.length() >= 8.0 {
            let u = d.normalized();
            let side = vec2(-u.y, u.x);
            line(a, b, 1.5, ink.line);
            painter.add(Shape::convex_polygon(
                vec![b + u * 3.0, b - u * 5.0 + side * 4.0, b - u * 5.0 - side * 4.0],
                ink.line,
                Stroke::NONE,
            ));
            text(b + u * 11.0, Align2::CENTER_CENTER, "N");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_drag_takes_the_nearest_date() {
        let slots = [0, 1, -1, -1, 2];
        assert_eq!(nearest_date(&slots, 1.9), Some(1));
        assert_eq!(nearest_date(&slots, 3.6), Some(2));
        assert_eq!(nearest_date(&slots, -7.0), Some(0));
        assert_eq!(nearest_date(&[-1], 0.0), None);
    }

    #[test]
    fn the_spec_of_a_screenshot() {
        let mut view = CubeView::default();
        assert_eq!(view.apply("cube,cut,t=3,range=0.5:1e9"), (Some(2), Some([0.5, 1e9])));
        assert!(view.cut);
        // a change's range is the tab's own, whatever the order
        assert_eq!(view.apply("cube,range=-1:-0.2,change,before,hide"), (None, None));
        assert_eq!((view.view, view.since_before, view.hide[4]), (View::Change, Some(true), Some(true)));
        assert!(matches!(view.wanted, Some(Wanted::Range([a, b])) if a == -1.0 && b == -0.2));
        view.apply("anomaly,month,low");
        assert_eq!((view.view, view.from_mean), (View::Anomaly, Some(false)));
        assert!(matches!(view.wanted, Some(Wanted::Tail(false))));
    }

    #[test]
    fn long_intervals_are_marked() {
        // monthly, then half a year without a date
        let days = [0.0, 30.0, 60.0, 90.0, 270.0, 300.0];
        assert_eq!(long_intervals(&days), [4]);
        assert!(long_intervals(&[0.0, 30.0]).is_empty());
    }

    #[test]
    fn the_axis_is_labelled_at_round_steps() {
        let info = |time: &[f64], spectral: bool| CubeInfo {
            layers: time.iter().map(|&t| janus_cube::Layer { time: t, ..Default::default() }).collect(),
            time_is_date: !spectral,
            spectral,
            ..Default::default()
        };
        // one date a month of 2000 to 2009: every second year at 24 slots apart at least
        let day = |y: i64, m: i64| ((y - 1970) as f64 * 365.2425 + (m - 1) as f64 * 30.44 + 15.0).floor() * 86400.0;
        let times: Vec<f64> = (2000..2010).flat_map(|y| (1..=12).map(move |m| day(y, m))).collect();
        let axis: Vec<Option<usize>> = (0..times.len()).map(Some).collect();
        let out = ticks(&info(&times, false), &axis, 20.0, false);
        assert_eq!(out.iter().map(|t| t.1.as_str()).collect::<Vec<_>>(), ["2002", "2004", "2006", "2008"]);
        assert_eq!(out[0].0, 24.0);
        // a spectrum, the shortest on top, a break: no label inside it
        let nm = [400.0, 450.0, 500.0, 900.0, 950.0, 1000.0];
        let axis = cube3d::axis_slots(&[(0, 3), (3, 6)], true, 1);
        let out = ticks(&info(&nm, true), &axis, 0.5, false);
        assert!(!out.is_empty() && out.iter().all(|t| !["600 nm", "700 nm", "800 nm"].contains(&t.1.as_str())));
        // plates: every date at its own slot, or every other one where they are close
        let axis = cube3d::plate_slots(&[(0, 3)], false, 2, 4);
        let out = ticks(&info(&times[..3], false), &axis, 1.0, true);
        assert_eq!(out.iter().map(|t| t.0).collect::<Vec<_>>(), [0.5, 3.5, 6.5]);
        let out = ticks(&info(&times[..3], false), &axis, 4.0, true);
        assert_eq!(out.iter().map(|t| t.0).collect::<Vec<_>>(), [0.5, 6.5]);
    }
}
