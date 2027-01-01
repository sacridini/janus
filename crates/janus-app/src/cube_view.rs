//! Analysis > Cube: the series (x, y, date) or the spectrum (x, y, wavelength) as an opaque block, to see what is
//! in it before an analysis. The block is drawn by janus_gpu::cube3d from the dates already on the GPU into a
//! target of its own, and only when something changed; its edges, ticks and labels are egui's, from the same
//! projection. Values: every valid voxel in the map's colours. Gaps: only the nodata of pixels that have a value
//! at some date. Equal steps between dates, the newest on top; a spectrum's shortest wavelength on top, its RGB
//! composite on that face, empty where it breaks.
//!
//! So that a slow GPU does not stutter, no submission is longer than a few ms (janus_gpu::cube_quality): the
//! submissions are timed without waiting for them, one at a time; while the camera moves the picture is drawn
//! smaller as needed; once still it is refined in bands at full size; the bricks are made in slabs. Nothing is drawn
//! again once the still picture is whole. JANUS_CUBE_SLOWDOWN=N takes the GPU for N times slower, to see here what a
//! slow one does. `--measure-cube` times the drawing.

use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::time::{Duration, Instant};

use egui::{Align2, Color32, PointerButton, Pos2, Rect, Response, Sense, Shape, Stroke, Ui, pos2, vec2};
use janus_cube::CubeInfo;
use janus_cube::multidim::format_g;
use janus_gpu::cube_quality::{self, BUDGET_MS, Quality};
use janus_gpu::cube3d::{self, Camera, Paint, Picture, Projection, Renderer, Show, Started, Timing, Voxels, WARM};
use janus_gpu::{CLASS_LUT_SIZE, GpuTexture, Mode, colormaps};

use crate::analysis::{colour_scale, colour_scale_width, percent};
use crate::app::State;
use crate::display::{range_label, stretch_range};
use crate::map::body_font;
use crate::theme;

/// Analysis' tab of the cube.
pub const TAB: usize = 13;
/// The targets the block is drawn into: one shown while the next is drawn in the other.
pub const CUBE_SLOTS: [i32; 2] = [97, 95];
/// The camera is taken for moving this long after its last change: one ray a pixel meanwhile.
const MOVING: Duration = Duration::from_millis(200);
const LINE: Color32 = Color32::from_gray(215);
const LONG: Color32 = Color32::from_rgb(255, 153, 51);
/// With this many dates or fewer each one is labelled, where the labels fit.
const FEW_DATES: usize = 12;

pub struct CubeView {
    pub show: Show,
    /// the block's height, as a share of the shorter side of its ground
    pub height: f32,
    pub camera: Camera,
    /// the pipelines, made when the tab is first opened
    renderer: Option<Renderer>,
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
    /// the statistics the bricks were made with
    bricks_stats: Option<u64>,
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
    gaps: Option<(u64, f64, f64)>,
}

/// A picture in one of CUBE_SLOTS.
#[derive(Clone, Copy)]
struct Front {
    slot: i32,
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
            show: Show::Values,
            height: 0.7,
            camera: Camera::isometric(),
            renderer: None,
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
    /// --analysis cube:...: values or gaps, az=DEG, el=DEG, zoom=Z, height=H, iso, top, south, east.
    pub fn apply(&mut self, spec: &str) {
        for part in spec.split(',').map(str::trim) {
            let (key, value) = part.split_once('=').unwrap_or((part, ""));
            let number = value.parse::<f32>().ok().filter(|v| v.is_finite());
            match (key, number) {
                ("values", _) => self.show = Show::Values,
                ("gaps", _) => self.show = Show::Gaps,
                ("iso", _) => self.camera = Camera::isometric(),
                ("top", _) => self.camera = Camera::top(),
                ("south", _) => self.camera = Camera::south(),
                ("east", _) => self.camera = Camera::east(),
                ("az", Some(v)) => self.camera.azimuth = v.rem_euclid(360.0),
                ("el", Some(v)) => self.camera.elevation = v.clamp(-90.0, 90.0),
                ("zoom", Some(v)) => self.camera.zoom = v.clamp(0.2, 40.0),
                ("height", Some(v)) => self.height = v.clamp(0.2, 2.0),
                _ => {}
            }
        }
    }
}

/// What the block is made of, now.
struct Scene {
    info: Arc<CubeInfo>,
    /// the overview's columns and rows, the slots
    voxels: [u32; 3],
    /// the date of each slot, bottom to top (None: a break of the spectrum)
    axis: Vec<Option<usize>>,
    /// the same for the shader: -1 also for a date not read yet or out of the season
    slots: Vec<i32>,
    ground: [f64; 2],
    north: bool,
    range: [f32; 2],
    cmap: usize,
    classes: Option<GpuTexture>,
    rgb: Option<([usize; 3], [f32; 2])>,
    /// every date on the GPU
    complete: bool,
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
/// slots apart.
fn ticks(info: &CubeInfo, axis: &[Option<usize>], least: f64) -> Vec<(f64, String)> {
    let n = axis.len();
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

impl State {
    /// The tab's targets and bricks released once it is closed (the panel closed, another tab, another data).
    pub(crate) fn pump_cube(&mut self) {
        if self.cube_view.front.is_none() && self.cube_view.job.is_none() {
            return;
        }
        let shown = self.analysis.show && self.session.is_some() && self.shown_analysis_tab() == TAB;
        if shown {
            return;
        }
        self.release_cube();
    }

    fn release_cube(&mut self) {
        self.cube_view.front = None;
        self.cube_view.job = None;
        self.cube_view.refine = None;
        self.cube_view.settled = false;
        if let Some(r) = &mut self.cube_view.renderer {
            r.drop_bricks();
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
        let Some(s) = &self.session else { return true };
        self.cube_view.settled
            && s.uploaded.iter().all(|&u| u)
            && (self.cube_view.show == Show::Values || s.stats.is_some())
    }

    fn cube_scene(&mut self) -> Option<Scene> {
        let s = self.session.as_ref()?;
        s.cube.as_ref()?;
        let info = s.info.clone();
        let (ov, t) = (&s.s.overview, info.t());
        let runs = if info.spectral { janus_cube::spectral::plot_runs(&info) } else { vec![(0, t)] };
        let gap = ((t as f32 * 0.03).round() as usize).max(1);
        let axis = cube3d::axis_slots(&runs, info.spectral, gap);
        let slots: Vec<i32> = axis
            .iter()
            .map(|d| match *d {
                Some(d) if s.uploaded[d] && self.display.season.contains(&info, d) => d as i32,
                _ => -1,
            })
            .collect();
        let view = &mut self.cube_view;
        if view.ground.is_none_or(|g| g.0 != info.id) {
            let (size, north) = ground(&info);
            view.ground = Some((info.id, size, north));
        }
        let (_, ground, north) = view.ground?;
        let mut key = std::collections::hash_map::DefaultHasher::new();
        (info.id, ov.layers_done(), self.display.stretch.key(), s.stats_gen).hash(&mut key);
        let key = key.finish();
        let classes = self.classes.lut.clone().filter(|_| self.classes.on());
        // the map's range when it is one for every date, else one taken from every date
        let r = self.display.ranges[Mode::Value as usize];
        let range = if r.is_set() && !self.display.per_date_range {
            [r.lo, r.hi]
        } else {
            if view.range.is_none_or(|c| c.0 != key) {
                let (lo, hi) = self.display.auto_range_of(Mode::Value, s).unwrap_or((0.0, 1.0));
                view.range = Some((key, [lo, hi]));
            }
            view.range?.1
        };
        // a spectrum's top: the Display panel's composite (true colour unless chosen otherwise)
        let bands = self.display.rgb;
        let mut rgb = None;
        if info.spectral && classes.is_none() && bands.iter().all(|&b| b < t && s.uploaded[b]) {
            let set = self.display.ranges[Mode::Rgb as usize];
            let stretch = if set.is_set() {
                [set.lo, set.hi]
            } else {
                let mut h = std::collections::hash_map::DefaultHasher::new();
                (key, bands).hash(&mut h);
                let key = h.finish();
                if view.rgb_range.is_none_or(|c| c.0 != key) {
                    let mut sample: Vec<f32> = Vec::new();
                    for layer in bands.iter().filter_map(|&b| ov.layer(b)) {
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
        let complete = s.uploaded.iter().all(|&u| u);
        Some(Scene {
            voxels: [ov.w as u32, ov.h as u32, slots.len() as u32],
            info,
            axis,
            slots,
            ground,
            north,
            range,
            cmap: self.display.cmap[Mode::Value as usize],
            classes,
            rgb,
            complete,
        })
    }

    /// Analysis > Cube.
    pub(crate) fn cube_tab(&mut self, ui: &mut Ui) {
        let Some(info) = self.session.as_ref().map(|s| s.info.clone()) else { return };
        let scene = self.cube_scene();
        // a wide, low panel (the default one): the controls beside the block, which keeps the whole height
        let scale = crate::fit::scale_of(ui.ctx());
        let room = ui.available_size();
        if room.x >= 600.0 * scale && room.y < 330.0 * scale {
            ui.horizontal_top(|ui| {
                ui.vertical(|ui| {
                    let w = 200.0 * scale;
                    ui.set_width(w);
                    ui.set_max_width(w);
                    self.cube_controls(ui, true);
                    if let Some(scene) = &scene {
                        self.cube_note(ui, scene);
                    }
                });
                self.cube_picture(ui, &info, scene.as_ref());
            });
        } else {
            self.cube_controls(ui, false);
            if let Some(scene) = &scene {
                self.cube_note(ui, scene);
            }
            self.cube_picture(ui, &info, scene.as_ref());
        }
    }

    /// `column`: beside the block, where a separator between the wrapped controls would only be a stray line.
    fn cube_controls(&mut self, ui: &mut Ui, column: bool) {
        let view = &mut self.cube_view;
        crate::figure::controls_wrapped(ui, |ui| {
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
            ui.radio_value(&mut view.show, Show::Values, "Values")
                .on_hover_text("Every valid value, in the map's colours and range; nodata is see-through");
            ui.radio_value(&mut view.show, Show::Gaps, "Gaps").on_hover_text(
                "Only the missing values (cloud, nodata) of the pixels that have a value at some date:\n\
                 where and when data are missing. Bright: missing on that face of the block;\n\
                 dim: a value there, a gap further inside.",
            );
            if !column {
                ui.separator();
            }
            crate::fit::wrap_before(ui, crate::fit::slider_width(ui, "2.00", "Height"));
            ui.add(egui::Slider::new(&mut view.height, 0.2..=2.0).fixed_decimals(2).text("Height"))
                .on_hover_text("The block's height, as a share of the shorter side of the image on the ground");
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
            ui.weak("(?)").on_hover_text(
                "Left drag: turn. Middle drag or Shift + drag: move. Wheel: zoom at the pointer.\n\
                 Double click: back to the isometric view. Hover: the pixel, date and value.\n\
                 Equal steps between dates, the newest on top (a spectrum: the shortest wavelength\n\
                 on top); an orange mark on the edge where an interval is much longer than usual.",
            );
        });
    }

    /// The line under the controls: what is missing, or that the dates are still read.
    fn cube_note(&mut self, ui: &mut Ui, scene: &Scene) {
        if self.cube_view.show == Show::Gaps {
            self.cube_gaps_text(ui, scene);
        } else if !scene.complete {
            ui.weak(format!("Reading the {}...", scene.info.steps_noun()));
        }
    }

    /// The block and its colour scale, in the room left.
    fn cube_picture(&mut self, ui: &mut Ui, info: &CubeInfo, scene: Option<&Scene>) {
        let Some(scene) = scene else {
            ui.weak(format!("Reading the {}...", info.steps_noun()));
            return;
        };
        let scale = self.cube_view.show == Show::Values && scene.classes.is_none();
        let label = {
            let info = scene.info.clone();
            move |v: f64| range_label(Mode::Value, v as f32, &info)
        };
        let [lo, hi] = scene.range.map(f64::from);
        let scale_w =
            if scale { colour_scale_width(ui, &label(hi), &label(lo)) + ui.spacing().item_spacing.x } else { 0.0 };
        let avail = ui.available_size();
        let size = vec2((avail.x - scale_w).max(64.0), avail.y.max(100.0));
        ui.horizontal_top(|ui| {
            self.cube_canvas(ui, size, scene);
            if scale {
                colour_scale(ui, size.y, scene.cmap, lo, hi, &label);
            }
        });
    }

    /// The Gaps view's line: the share of missing values.
    fn cube_gaps_text(&mut self, ui: &mut Ui, scene: &Scene) {
        let Some(s) = &self.session else { return };
        let Some(stats) = &s.stats else {
            ui.weak("Computing the statistics...");
            return;
        };
        let key = s.stats_gen.wrapping_mul(1000003).wrapping_add(scene.info.id);
        if self.cube_view.gaps.is_none_or(|g| g.0 != key) {
            let info = &scene.info;
            let dates = (0..info.t()).filter(|&t| self.display.season.contains(info, t)).count() as f64;
            let (mut with, mut missing) = (0u64, 0.0f64);
            for p in &stats.s0 {
                if p[3] > 0.0 {
                    with += 1;
                    missing += dates - f64::from(p[3]);
                }
            }
            let share = missing / (with as f64 * dates).max(1.0);
            let never = 1.0 - with as f64 / stats.s0.len().max(1) as f64;
            self.cube_view.gaps = Some((key, share, never));
        }
        let Some((_, share, never)) = self.cube_view.gaps else { return };
        ui.horizontal_wrapped(|ui| {
            let h = ui.text_style_height(&egui::TextStyle::Body) * 0.75;
            let (r, _) = ui.allocate_exact_size(vec2(h, h), Sense::hover());
            ui.painter().rect_filled(r, 2.0, Color32::from_rgb(WARM[0], WARM[1], WARM[2]));
            let mut text = format!("{} of the values are missing", percent(share));
            if never > 0.0 {
                text += &format!(
                    "; {} of the pixels have no value at any date (left see-through, not counted)",
                    percent(never)
                );
            }
            ui.label(text);
        });
    }

    /// The block: its input, its picture (drawn again only when something changed), the edges and labels over it,
    /// the voxel under the pointer.
    fn cube_canvas(&mut self, ui: &mut Ui, size: egui::Vec2, scene: &Scene) {
        let (rect, resp) = ui.allocate_exact_size(size, Sense::click_and_drag());
        let ppp = ui.ctx().pixels_per_point();
        let most = self.render_state.device.limits().max_texture_dimension_2d.min(4096) as f32;
        let pixels = [
            (rect.width() * ppp).round().clamp(1.0, most) as u32,
            (rect.height() * ppp).round().clamp(1.0, most) as u32,
        ];
        let image = pixels.map(|v| v as f32);
        let k = vec2(image[0] / rect.width().max(1.0), image[1] / rect.height().max(1.0));
        let shape = cube3d::Shape::new(scene.voxels, scene.ground, self.cube_view.height);
        self.cube_input(ui, &resp, rect, &shape, image, k);
        let projection = Projection::new(&self.cube_view.camera, &shape, image);

        let moving = resp.dragged() || self.cube_view.moved.is_some_and(|m| m.elapsed() < MOVING);
        if moving {
            ui.ctx().request_repaint_after(MOVING);
        }
        let bg = theme::map_background();
        let show = self.cube_view.show;
        let key = {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            let c = &self.cube_view.camera;
            [c.azimuth, c.elevation, c.zoom, c.pan[0], c.pan[1], self.cube_view.height].map(f32::to_bits).hash(&mut h);
            (pixels, show, scene.cmap, &scene.slots, scene.complete, scene.info.id).hash(&mut h);
            scene.range.map(f32::to_bits).hash(&mut h);
            bg.map(f32::to_bits).hash(&mut h);
            scene.classes.as_ref().map(|c| Arc::as_ptr(c) as usize).hash(&mut h);
            scene.rgb.map(|(b, r)| (b, r.map(f32::to_bits))).hash(&mut h);
            if let Some(s) = &self.session {
                (s.stats_gen, s.stats.is_some(), s.cube.as_ref().is_some_and(|c| c.is_half())).hash(&mut h);
            }
            h.finish()
        };
        self.cube_collect();
        self.cube_submit(ui.ctx(), scene, projection, key, moving);
        let view = &mut self.cube_view;
        view.settled = view.job.is_none() && view.front.is_some_and(|f| f.full && f.key == key);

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
        // (not over another series' picture)
        if projection.shape.voxels == scene.voxels {
            draw_marks(&painter, scene, &projection, show, &at);
        }
        if let Some(p) = resp.hover_pos()
            && !resp.dragged()
            && projection.shape.voxels == scene.voxels
        {
            let pixel = [(p.x - rect.min.x) * k.x, (p.y - rect.min.y) * k.y];
            if let Some(lines) = self.cube_hover(scene, &projection, pixel) {
                resp.on_hover_ui_at_pointer(|ui| {
                    for l in &lines {
                        ui.label(l);
                    }
                });
            }
        }
    }

    /// What the GPU has finished since the last frame, taken into the estimates.
    fn cube_collect(&mut self) {
        let view = &mut self.cube_view;
        let Some(ms) = view.job.as_ref().and_then(|j| j.timing.ms()) else { return };
        let Some(job) = view.job.take() else { return };
        match job.work {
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
    /// picture a band at a time.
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
        let show = view.show;
        let pixels = projection.image.map(|v| v as u32);
        // the bricks know which pixels can have gaps from the statistics: none before them, and again after
        let stats = self.session.as_ref().filter(|s| s.stats.is_some()).map(|s| s.stats_gen);
        let (Some(gpu), Some(cube)) = (self.gpu.as_ref(), self.session.as_ref().and_then(|s| s.cube.as_ref())) else {
            return;
        };
        let view = &mut self.cube_view;
        let renderer = view.renderer.get_or_insert_with(|| Renderer::new(gpu));
        if stats != view.bricks_stats {
            renderer.drop_bricks();
            view.bricks_stats = stats;
        }
        let wanted = scene.complete && stats.is_some();
        let ready = wanted && renderer.bricks_ready(gpu, cube, &scene.slots);
        let gaps = show == Show::Gaps;
        let whole = f64::from(pixels[0]) * f64::from(pixels[1]);
        let last = view.quality.predict(cube_quality::view(gaps, wanted), whole * 4.0);
        let preview = !shown && (moving || last.is_none_or(|ms| ms > BUDGET_MS));
        let kind = cube_quality::view(gaps, ready);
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
            let voxels = renderer.make_bricks(gpu, cube, &scene.slots, voxels);
            if voxels > 0 {
                let timing = timing(gpu, start, view.slowdown, ctx);
                view.job = Some(Job { timing, work: Work::Bricks(voxels) });
            }
            return;
        } else {
            (pixels, 2, wgpu::FilterMode::Nearest)
        };
        let picture = Picture {
            projection: Projection::new(&projection.camera, &projection.shape, size.map(|v| v as f32)),
            slots: &scene.slots,
            show,
            range: scene.range,
            cmap: scene.cmap,
            classes: scene.classes.as_ref(),
            rgb: scene.rgb,
            bg: theme::map_background(),
            rays,
            bricks: ready,
        };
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
        let (Some(gpu), Some(cube)) = (self.gpu.as_mut(), self.session.as_ref().and_then(|s| s.cube.as_ref())) else {
            return;
        };
        let view = &mut self.cube_view;
        let Some(renderer) = &mut view.renderer else { return };
        let start = Started::new(gpu);
        if !renderer.draw_rows(gpu, back, size, cube, &picture, band.clone()) {
            return;
        }
        let front = Front { slot: back, key, full: !preview, projection };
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

    /// Left drag turns, middle or Shift + left drag moves, the wheel zooms at the pointer, a double click resets.
    fn cube_input(
        &mut self,
        ui: &Ui,
        resp: &Response,
        rect: Rect,
        shape: &cube3d::Shape,
        image: [f32; 2],
        k: egui::Vec2,
    ) {
        let view = &mut self.cube_view;
        let before = view.camera;
        let d = resp.drag_delta();
        if d != egui::Vec2::ZERO {
            let shift = ui.input(|i| i.modifiers.shift);
            if resp.dragged_by(PointerButton::Middle) || (shift && resp.dragged_by(PointerButton::Primary)) {
                view.camera = Projection::new(&view.camera, shape, image).panned([d.x * k.x, d.y * k.y]);
            } else if resp.dragged_by(PointerButton::Primary) {
                view.camera.turn(d.x * 0.4, d.y * 0.4);
            }
        }
        if let Some(p) = resp.hover_pos() {
            let (wheel, pinch) = ui.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
            let factor = (wheel / 250.0).exp() * pinch;
            if factor != 1.0 {
                let pixel = [(p.x - rect.min.x) * k.x, (p.y - rect.min.y) * k.y];
                view.camera = Projection::new(&view.camera, shape, image).zoomed_at(factor, pixel);
            }
            if wheel != 0.0 {
                // (the panel does not scroll under it)
                ui.ctx().input_mut(|i| i.smooth_scroll_delta = egui::Vec2::ZERO);
            }
        }
        if resp.double_clicked() {
            view.camera = Camera::isometric();
        } else if view.camera != before {
            view.moved = Some(Instant::now());
        }
    }

    /// The voxel under image pixel `at`, by the CPU's walk over the overview with the shader's rules.
    fn cube_hover(&self, scene: &Scene, projection: &Projection, at: [f32; 2]) -> Option<Vec<String>> {
        let s = self.session.as_ref()?;
        let (info, ov) = (&scene.info, &s.s.overview);
        let layers: Vec<&[f32]> = (0..info.t()).map(|t| ov.layer(t).unwrap_or(&[])).collect();
        let voxels = Voxels { w: ov.w, h: ov.h, slots: &scene.slots, layers: &layers };
        // the map's class table: a hidden class is see-through
        let table = self.classes.on().then(|| {
            let mut table = [128u8, 128, 128, 255].repeat(CLASS_LUT_SIZE as usize);
            for c in self.classes.list.iter().filter(|c| c.value >= 0 && (c.value as u32) < CLASS_LUT_SIZE) {
                table[c.value as usize * 4 + 3] = if c.visible { 255 } else { 0 };
            }
            table
        });
        let lut = colormaps::all()[scene.cmap].lut();
        let paint = Paint {
            show: self.cube_view.show,
            range: scene.range,
            lut: &lut,
            classes: table.as_deref(),
            rgb: scene.rgb,
            bg: [0.0; 4],
        };
        let hit = cube3d::walk(&voxels, &paint, projection.origin(at), projection.d)?;
        let col = ((hit.x as f64 + 0.5) * info.width as f64 / ov.w as f64) as usize;
        let row = ((hit.y as f64 + 0.5) * info.height as f64 / ov.h as f64) as usize;
        let approx = if ov.w < info.width || ov.h < info.height { "  (overview)" } else { "" };
        let mut lines = vec![format!("col {col}  row {row}{approx}")];
        if let (Some(rgb), Some((bands, _))) = (hit.rgb, scene.rgb) {
            for (v, b) in rgb.iter().zip(bands) {
                lines.push(format!("{}: {}", info.layers[b].label, format_g(f64::from(*v), 6)));
            }
        } else {
            lines.push(info.layers[hit.date].label.clone());
            if info.spectral {
                lines.push(format!("{:.1} nm", info.layers[hit.date].time));
            }
            lines.push(if hit.value.is_nan() {
                "no data".to_string()
            } else if self.classes.on() {
                format!("class {}", self.classes.name_of(hit.value))
            } else {
                format!("value {}", format_g(f64::from(hit.value), 6))
            });
        }
        Some(lines)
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
        let scene = self.cube_scene()?;
        let gpu = self.gpu.as_mut()?;
        let cube = self.session.as_ref()?.cube.as_ref()?;
        let size = [1920u32, 1080];
        let image = size.map(|v| v as f32);
        let shape = cube3d::Shape::new(scene.voxels, scene.ground, self.cube_view.height);
        let mut renderer = Renderer::new(gpu);
        let draw = |renderer: &mut Renderer, gpu: &mut janus_gpu::Gpu, camera: Camera, show, rays, bricks| {
            let start = Instant::now();
            let picture = Picture {
                projection: Projection::new(&camera, &shape, image),
                slots: &scene.slots,
                show,
                range: scene.range,
                cmap: scene.cmap,
                classes: scene.classes.as_ref(),
                rgb: scene.rgb,
                bg: theme::map_background(),
                rays,
                bricks,
            };
            renderer.draw(gpu, CUBE_SLOTS[0], size, cube, &picture);
            let done = gpu.device().poll(wgpu::PollType::wait_indefinitely()).is_ok();
            if done { start.elapsed().as_secs_f64() * 1000.0 } else { f64::NAN }
        };
        let [w, h, n] = scene.voxels;
        let adapter = self.render_state.adapter.get_info();
        println!("adapter: {} ({:?}, {:?})", adapter.name, adapter.backend, adapter.device_type);
        println!("cube {w} x {h} x {n} slots ({} dates), drawn at {} x {}", scene.info.t(), size[0], size[1]);
        // the pipelines' and the target's first use
        draw(&mut renderer, gpu, Camera::isometric(), Show::Values, 1, true);
        renderer.drop_bricks();
        let first = draw(&mut renderer, gpu, Camera::isometric(), Show::Values, 1, true);
        let again = draw(&mut renderer, gpu, Camera::isometric(), Show::Values, 1, true);
        if renderer.has_bricks() {
            println!("bricks made in about {:.1} ms", (first - again).max(0.0));
        } else {
            println!("no bricks on this device");
        }
        for show in [Show::Values, Show::Gaps] {
            for (quality, rays) in [("still", 2), ("moving", 1)] {
                for bricks in [true, false] {
                    let mut ms: Vec<f64> = (0..120)
                        .map(|a| {
                            let camera = Camera::looking_from(a as f32 * 3.0, [15.0, 35.0, 60.0][a % 3]);
                            draw(&mut renderer, gpu, camera, show, rays, bricks)
                        })
                        .collect();
                    ms.sort_by(f64::total_cmp);
                    println!(
                        "{:<6} {quality:<6} bricks {:<3}  median {:7.2} ms  p95 {:7.2} ms",
                        format!("{show:?}"),
                        if bricks { "yes" } else { "no" },
                        ms[ms.len() / 2],
                        ms[ms.len() * 95 / 100]
                    );
                }
            }
        }
        self.measure_cube_pieces(&scene)?;
        let gpu = self.gpu.as_mut()?;
        // (the last pictures were without bricks: they are still held)
        let target = size[0] as usize * size[1] as usize * 8;
        println!(
            "GPU memory added: {:.1} MB (bricks and slots {:.2} MB, the target with its depth {:.1} MB)",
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
    fn measure_cube_pieces(&mut self, scene: &Scene) -> Option<()> {
        let gpu = self.gpu.as_mut()?;
        let cube = self.session.as_ref()?.cube.as_ref()?;
        let slowdown = self.cube_view.slowdown;
        let shape = cube3d::Shape::new(scene.voxels, scene.ground, self.cube_view.height);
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
        for show in [Show::Values, Show::Gaps] {
            let kind = cube_quality::view(show == Show::Gaps, true);
            renderer.drop_bricks();
            let (mut slabs, mut slab_ms, mut slab_all) = (0, 0.0f64, 0.0);
            loop {
                let start = Instant::now();
                let voxels = renderer.make_bricks(gpu, cube, &scene.slots, quality.slab_voxels());
                if voxels == 0 {
                    break;
                }
                let ms = wait(gpu, start);
                quality.slab_done(voxels, ms);
                slabs += 1;
                slab_ms = slab_ms.max(ms);
                slab_all += ms;
            }
            println!("{show:?} bricks: {slabs} slabs, {slab_all:.1} ms, longest {slab_ms:.1} ms");
            let picture = |camera: Camera, size: [u32; 2], rays| Picture {
                projection: Projection::new(&camera, &shape, size.map(|v| v as f32)),
                slots: &scene.slots,
                show,
                range: scene.range,
                cmap: scene.cmap,
                classes: scene.classes.as_ref(),
                rgb: scene.rgb,
                bg: theme::map_background(),
                rays,
                bricks: true,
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
                "{show:?} moving: scale {}, median {:.1} ms, p95 {:.1} ms, longest {first:.1} ms",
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
                "{show:?} still: {pieces} pieces, {all:.1} ms on the GPU ({:.1} ms here), longest {most:.1} ms",
                began.elapsed().as_secs_f64() * 1000.0
            );
            longest = longest.max(slab_ms).max(first).max(most);
        }
        println!("longest single submission: {longest:.1} ms");
        Some(())
    }
}

/// The edges (those behind only in Gaps, faint), the vertical axis' ticks and labels on the leftmost edge, the
/// marks of long intervals, north on the ground.
fn draw_marks(
    painter: &egui::Painter,
    scene: &Scene,
    projection: &Projection,
    show: Show,
    at: &dyn Fn([f32; 3]) -> Pos2,
) {
    let [w, h, n] = scene.voxels.map(|v| v as f32);
    let corner = |c: usize| {
        [if c & 1 == 1 { w } else { 0.0 }, if c & 2 == 2 { h } else { 0.0 }, if c & 4 == 4 { n } else { 0.0 }]
    };
    let (_, _, forward) = projection.camera.basis();
    let front: [bool; 6] = NORMALS.map(|m| m[0] * forward[0] + m[1] * forward[1] + m[2] * forward[2] < -1e-4);
    let line = |a: Pos2, b: Pos2, width: f32, color: Color32| {
        painter.line_segment([a, b], Stroke::new(width + 1.5, Color32::from_black_alpha(color.a() / 2)));
        painter.line_segment([a, b], Stroke::new(width, color));
    };
    for (a, b, faces) in EDGES {
        let seen = faces.iter().any(|&f| front[f]);
        if seen {
            line(at(corner(a)), at(corner(b)), 1.0, LINE.gamma_multiply(0.7));
        } else if show == Show::Gaps {
            line(at(corner(a)), at(corner(b)), 1.0, LINE.gamma_multiply(0.25));
        }
    }
    let font = body_font(painter);
    let text = |p: Pos2, anchor: Align2, s: &str| {
        painter.text(p + vec2(1.0, 1.0), anchor, s, font.clone(), Color32::from_black_alpha(220));
        painter.text(p, anchor, s, font.clone(), Color32::from_gray(235));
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
        let along = |z: f64| bottom + (top - bottom) * (z as f32 / n);
        let row = painter.fonts_mut(|f| f.row_height(&font));
        let least = f64::from((row + 2.0) / length * n);
        for (z, label) in ticks(&scene.info, &scene.axis, least) {
            let p = along(z);
            line(p, p - vec2(6.0, 0.0), 1.0, LINE);
            text(p - vec2(9.0, 0.0), Align2::RIGHT_CENTER, &label);
        }
        if !scene.info.spectral && scene.info.time_is_date {
            let times: Vec<f64> = scene.info.layers.iter().map(|l| l.time).collect();
            for z in long_intervals(&times) {
                let p = along(z as f64);
                line(p - vec2(5.0, 0.0), p + vec2(5.0, 0.0), 2.0, LONG);
            }
        }
    }
    if scene.north {
        // beside the rightmost ground corner, outside the box
        let right = (0..4).max_by(|&a, &b| at(corner(a)).x.total_cmp(&at(corner(b)).x)).unwrap_or(1);
        let c = projection.shape.world(corner(right));
        let voxel = projection.shape.voxel_size();
        let half = [w / 2.0, h / 2.0, n / 2.0];
        let ground = |x: f32, y: f32| at([x / voxel[0] + half[0], half[1] - y / voxel[1], 0.0]);
        let (x, y) = (c[0] + 0.09 * c[0].signum(), c[1] + 0.03 * c[1].signum());
        let (a, b) = (ground(x, y - 0.06), ground(x, y + 0.06));
        let d = b - a;
        if d.length() >= 8.0 {
            let u = d.normalized();
            let side = vec2(-u.y, u.x);
            line(a, b, 1.5, LINE);
            painter.add(Shape::convex_polygon(
                vec![b + u * 3.0, b - u * 5.0 + side * 4.0, b - u * 5.0 - side * 4.0],
                LINE,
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
        let out = ticks(&info(&times, false), &axis, 20.0);
        assert_eq!(out.iter().map(|t| t.1.as_str()).collect::<Vec<_>>(), ["2002", "2004", "2006", "2008"]);
        assert_eq!(out[0].0, 24.0);
        // a spectrum, the shortest on top, a break: no label inside it
        let nm = [400.0, 450.0, 500.0, 900.0, 950.0, 1000.0];
        let axis = cube3d::axis_slots(&[(0, 3), (3, 6)], true, 1);
        let out = ticks(&info(&nm, true), &axis, 0.5);
        assert!(!out.is_empty() && out.iter().all(|t| !["600 nm", "700 nm", "800 nm"].contains(&t.1.as_str())));
    }
}
