//! Analysis > Terrain: the image the map shows laid over an elevation model, to see whether the relief affects the
//! values before a topographic correction. The surface is drawn by janus_gpu::terrain from two things: the map's
//! own picture of the series at the overview's size (the same draw as the map's, so every display mode holds,
//! classes never mixed) and the elevation on that grid (terrain_dem.rs: a file or the Copernicus DEM, asked for,
//! never downloaded on its own; chosen per grid while the program runs). The camera, the mouse and the edges are the
//! cube's; the pointer's point is cast on the CPU against the same mesh. Beside the picture, the values of the date
//! by the direction the ground faces and against the elevation (terrain_stats.rs).
//!
//! Nothing is drawn again while nothing changes; while the camera moves the picture is smaller and the mesh coarser,
//! by what the GPU takes (janus_gpu::cube_quality, timed without waiting).

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

use egui::{Align2, Color32, PointerButton, Pos2, Rect, Response, Sense, Shape, Stroke, Ui, pos2, vec2};
use janus_cube::CubeInfo;
use janus_cube::multidim::format_g;
use janus_gpu::Mode;
use janus_gpu::cube_quality::Quality;
use janus_gpu::cube3d::{Camera, Projection, Started, Timing};
use janus_gpu::terrain::{self, Field, Hit, Picture, Renderer};

use crate::app::State;
use crate::cube_view::export::{Ink, Of};
use crate::map::body_font;
use crate::theme;

#[path = "terrain_dem.rs"]
pub(crate) mod dem;
#[path = "terrain_export.rs"]
mod export;
#[path = "terrain_stats.rs"]
pub(crate) mod stats;

pub use dem::Source;
use dem::{Dem, Job, Place};

/// Analysis' tab of the terrain.
pub const TAB: usize = 14;
/// The map's picture of the grid, and the targets of the surface (one shown while the next is drawn).
const IMAGE_SLOT: i32 = 88;
const PICTURE_SLOTS: [i32; 2] = [87, 86];
/// The camera is taken for moving this long after its last change.
const MOVING: Duration = Duration::from_millis(200);
/// The relief as drawn by the automatic exaggeration, as a share of the shorter side of the ground.
const AUTO_RELIEF: f64 = 0.15;
const MOST_EXAGGERATION: f32 = 50.0;
/// The grids whose elevation is kept in memory.
const KEPT: usize = 4;

/// What was chosen for a grid.
#[derive(Default)]
struct Entry {
    source: Option<Source>,
    dem: Option<Arc<Dem>>,
    /// None: automatic
    exaggeration: Option<f32>,
    error: Option<String>,
    used: u64,
}

/// A picture in one of PICTURE_SLOTS.
#[derive(Clone, Copy)]
struct Front {
    slot: i32,
    key: u64,
    /// at full size with the still mesh
    full: bool,
    /// its camera over the whole panel
    projection: Projection,
    dem: u64,
}

/// The statistics beside the picture.
pub struct Numbers {
    pub by_aspect: stats::ByAspect,
    pub r2: Option<(f64, usize)>,
    pub bands: Vec<stats::Band>,
}

#[derive(Default)]
struct NumbersJob {
    key: Option<u64>,
    rx: Option<Receiver<Numbers>>,
    done: Option<Arc<Numbers>>,
}

pub struct TerrainView {
    /// the panel asked for in a window of its own (app.rs)
    pub own_window: bool,
    pub camera: Camera,
    pub shading: bool,
    entries: HashMap<String, Entry>,
    uses: u64,
    job: Option<(String, Job)>,
    /// the overview's grid in metres (by the image and the overview's size)
    place: Option<((u64, usize, usize), Option<Place>)>,
    renderer: Option<Renderer>,
    renderer_rx: Option<Receiver<Renderer>>,
    quality: Quality,
    front: Option<Front>,
    /// the submission the GPU has, and the pixels of a moving one
    timing: Option<(Timing, Option<f64>)>,
    image_key: Option<u64>,
    /// the image is of what the map shows now
    image_ready: bool,
    /// the scene and view of the frame being exported (terrain_export.rs)
    export_scene: Option<(Scene, Projection)>,
    moved: Option<Instant>,
    settled: bool,
    /// --analysis terrain:dem=, ex=: for the grid first seen
    wanted: Option<Source>,
    wanted_exaggeration: Option<f32>,
    numbers: NumbersJob,
    menu: Option<(usize, usize)>,
    /// the self-test holds a reading as if it went on, to press its Cancel
    hold_reading: bool,
    seen_cancel: Rect,
    /// where the picture and the pin entry were drawn last (the self-test's pointer)
    pub seen_canvas: Rect,
    pub seen_pin: Rect,
    /// the tooltip's lines as last said (the self-test)
    pub seen_tip: Vec<String>,
}

impl Default for TerrainView {
    fn default() -> Self {
        TerrainView {
            hold_reading: false,
            seen_cancel: Rect::NOTHING,
            own_window: false,
            camera: Camera::isometric(),
            shading: true,
            entries: HashMap::new(),
            uses: 0,
            job: None,
            place: None,
            renderer: None,
            renderer_rx: None,
            quality: Quality::default(),
            front: None,
            timing: None,
            image_key: None,
            image_ready: false,
            export_scene: None,
            moved: None,
            settled: false,
            wanted: None,
            wanted_exaggeration: None,
            numbers: Default::default(),
            menu: None,
            seen_canvas: Rect::NOTHING,
            seen_pin: Rect::NOTHING,
            seen_tip: Vec::new(),
        }
    }
}

impl TerrainView {
    /// --analysis terrain:...: dem=FILE|glo30|glo90, az=DEG, el=DEG, zoom=Z, ex=N, iso, top, south, east,
    /// shading, noshading, window (the panel in a window of its own).
    pub fn apply(&mut self, spec: &str) {
        for part in spec.split(',').map(str::trim) {
            let (key, value) = part.split_once('=').unwrap_or((part, ""));
            let number = value.parse::<f32>().ok().filter(|v| v.is_finite());
            match (key, number) {
                ("dem", _) => {
                    self.wanted = match value {
                        "" => None,
                        "glo30" | "copernicus" => Some(Source::Copernicus),
                        "glo90" => Some(Source::Glo90),
                        file => Some(Source::File(PathBuf::from(file))),
                    }
                }
                ("ex", Some(v)) => self.wanted_exaggeration = Some(v.clamp(0.0, MOST_EXAGGERATION)),
                ("az", Some(v)) => self.camera.azimuth = v.rem_euclid(360.0),
                ("el", Some(v)) => self.camera.elevation = v.clamp(0.0, 90.0),
                ("zoom", Some(v)) => self.camera.zoom = v.clamp(0.2, 40.0),
                ("iso", _) => self.camera = Camera::isometric(),
                ("top", _) => self.camera = Camera::top(),
                ("south", _) => self.camera = Camera::south(),
                ("east", _) => self.camera = Camera::east(),
                ("shading", _) => self.shading = true,
                ("noshading", _) => self.shading = false,
                ("window", _) => self.own_window = true,
                _ => {}
            }
        }
    }
}

/// The exaggeration that draws the relief at AUTO_RELIEF of the shorter side of the ground.
fn automatic(ground: [f64; 2], relief: f64) -> f32 {
    if relief <= 0.0 {
        return 1.0;
    }
    let x = (AUTO_RELIEF * ground[0].min(ground[1]) / relief) as f32;
    // (to the slider's decimal, so that it leaves it as it is)
    ((x * 10.0).round() / 10.0).clamp(0.1, MOST_EXAGGERATION)
}

/// What the surface is drawn from now.
struct Scene {
    info: Arc<CubeInfo>,
    place: Place,
    grid: String,
    dem: Arc<Dem>,
    exaggeration: f32,
    automatic: f32,
    date: usize,
}

impl Scene {
    fn size(&self) -> [u32; 2] {
        [self.dem.w as u32, self.dem.h as u32]
    }

    fn shape(&self) -> janus_gpu::cube3d::Shape {
        let relief = f64::from(self.dem.max - self.dem.min);
        terrain::shape(self.size(), self.place.ground(), relief, self.exaggeration)
    }

    /// The view of the box in a target of `image` pixels (terrain::view).
    fn view(&self, camera: &Camera, image: [f32; 2]) -> (Projection, f32) {
        terrain::view(camera, &self.shape(), image)
    }

    fn field(&self) -> Field<'_> {
        Field { w: self.dem.w, h: self.dem.h, z: &self.dem.z }
    }

    /// The image's pixel in the middle of what the grid's pixel (x, y) covers.
    fn pixel(&self, x: usize, y: usize) -> (usize, usize) {
        let at = |v: usize, grid: usize, image: usize| {
            (((v as f64 + 0.5) * image as f64 / grid as f64) as usize).min(image - 1)
        };
        (at(x, self.dem.w, self.info.width), at(y, self.dem.h, self.info.height))
    }

    /// The grid's column and row of the middle of the image's pixel.
    fn grid_of(&self, x: usize, y: usize) -> [f32; 2] {
        [
            ((x as f64 + 0.5) * self.dem.w as f64 / self.info.width as f64) as f32,
            ((y as f64 + 0.5) * self.dem.h as f64 / self.info.height as f64) as f32,
        ]
    }

    /// The direction north in the world of the picture (the image's columns east, its rows south).
    fn north(&self) -> [f32; 3] {
        let [[a, b], [c, d]] = self.place.jacobian;
        let det = a * d - b * c;
        // the columns and rows of one metre north
        let (col, row) = (-b / det, a / det);
        let voxel = self.shape().voxel_size();
        let w = [col as f32 * voxel[0], -row as f32 * voxel[1]];
        let n = w[0].hypot(w[1]).max(1e-30);
        [w[0] / n, w[1] / n, 0.0]
    }
}

impl State {
    fn terrain_shown(&self) -> bool {
        self.analysis.show && self.session.is_some() && self.shown_analysis_tab() == TAB
    }

    /// Each frame: once the tab is closed (the panel closed, another tab, another data), its targets and textures
    /// released.
    pub(crate) fn pump_terrain(&mut self) {
        if self.terrain_shown() || (self.terrain_view.front.is_none() && self.terrain_view.image_key.is_none()) {
            return;
        }
        let view = &mut self.terrain_view;
        view.front = None;
        view.timing = None;
        view.image_key = None;
        view.settled = false;
        view.menu = None;
        view.numbers = Default::default();
        if let Some(r) = &mut view.renderer {
            r.release();
        }
        for slot in [IMAGE_SLOT, PICTURE_SLOTS[0], PICTURE_SLOTS[1]] {
            if let Some(gpu) = &mut self.gpu {
                gpu.release_target(slot);
            }
            if let Some(id) = self.map_textures.remove(&slot) {
                self.render_state.renderer.write().free_texture(&id);
            }
        }
    }

    /// --screenshot: the surface drawn as it stays and the numbers counted, nothing being read (or the tab not
    /// shown).
    pub(crate) fn terrain_settled(&self) -> bool {
        if !self.terrain_shown() {
            return true;
        }
        let view = &self.terrain_view;
        let waiting = view.job.is_some() || view.numbers.rx.is_some();
        let chosen = view.wanted.is_some()
            || view.place.as_ref().and_then(|p| p.1.as_ref()).is_some_and(|p| {
                let e = view.entries.get(&janus_zeit::dem::grid_hash(&p.grid));
                e.is_some_and(|e| e.source.is_some() && e.error.is_none())
            });
        !waiting && view.place.is_some() && (!chosen || view.settled)
    }

    /// The grid of the series' overview, and its entry taken from the command line the first time.
    fn terrain_place(&mut self) -> Option<(Place, String)> {
        let s = self.session.as_ref()?;
        let info = &s.info;
        let ov = &s.s.overview;
        let key = (info.id, ov.w, ov.h);
        let view = &mut self.terrain_view;
        if view.place.as_ref().is_none_or(|p| p.0 != key) {
            let place =
                info.geo_transform.and_then(|g| Place::new(&info.crs_wkt, g, [info.width, info.height], [ov.w, ov.h]));
            view.place = Some((key, place));
        }
        let place = view.place.as_ref()?.1.clone()?;
        let grid = janus_zeit::dem::grid_hash(&place.grid);
        if view.wanted.is_some() || view.wanted_exaggeration.is_some() {
            let e = view.entries.entry(grid.clone()).or_default();
            if let Some(source) = view.wanted.take() {
                (e.source, e.dem, e.error) = (Some(source), None, None);
            }
            if let Some(x) = view.wanted_exaggeration.take() {
                e.exaggeration = Some(x);
            }
        }
        Some((place, grid))
    }

    /// The elevation asked for `grid` started, and what a reading has given taken.
    fn terrain_read(&mut self, ctx: &egui::Context, place: &Place, grid: &str) {
        let view = &mut self.terrain_view;
        view.uses += 1;
        if let Some((of, job)) = &view.job
            && !view.hold_reading
            && let Some(result) = job.poll()
        {
            let e = view.entries.entry(of.clone()).or_default();
            match result {
                Ok(dem) => (e.dem, e.error) = (Some(Arc::new(dem)), None),
                Err(m) => e.error = Some(m),
            }
            view.job = None;
        }
        let uses = view.uses;
        let e = view.entries.entry(grid.to_string()).or_default();
        e.used = uses;
        if e.dem.is_none()
            && e.error.is_none()
            && let Some(source) = e.source.clone()
            && view.job.as_ref().is_none_or(|j| j.0 != grid)
        {
            let cache = crate::settings::app_data_dir().join("dem");
            view.job = Some((grid.to_string(), Job::start(source, place.clone(), cache, ctx)));
        }
        // only the last few grids' elevations stay
        let mut held: Vec<(u64, String)> =
            view.entries.iter().filter(|e| e.1.dem.is_some()).map(|(k, e)| (e.used, k.clone())).collect();
        held.sort_unstable();
        let drop = held.len().saturating_sub(KEPT);
        for (_, k) in held.into_iter().take(drop) {
            if let Some(e) = view.entries.get_mut(&k) {
                e.dem = None;
            }
        }
    }

    /// The elevation chosen for `grid`: read in the background.
    fn terrain_choose(&mut self, grid: &str, source: Source) {
        let view = &mut self.terrain_view;
        view.job = None;
        let e = view.entries.entry(grid.to_string()).or_default();
        (e.source, e.dem, e.error) = (Some(source), None, None);
    }

    /// The reading stopped: the choice forgotten.
    fn terrain_cancel(&mut self, grid: &str) {
        let view = &mut self.terrain_view;
        view.job = None;
        if let Some(e) = view.entries.get_mut(grid) {
            (e.source, e.error) = (None, None);
        }
    }

    fn terrain_scene(&mut self, ctx: &egui::Context) -> Option<Scene> {
        let (place, grid) = self.terrain_place()?;
        self.terrain_read(ctx, &place, &grid);
        let info = self.session.as_ref()?.info.clone();
        let e = self.terrain_view.entries.get(&grid)?;
        let dem = e.dem.clone()?;
        let automatic = automatic(place.ground(), f64::from(dem.max - dem.min));
        let exaggeration = e.exaggeration.unwrap_or(automatic);
        let date = self.display.t.min(info.t() - 1);
        Some(Scene { info, place, grid, dem, exaggeration, automatic, date })
    }

    /// The map's picture of the series at the grid's size, drawn again where it changed; its key. None while what it
    /// shows is not on the GPU.
    fn terrain_image(&mut self, scene: &Scene) -> Option<u64> {
        let s = self.session.as_ref()?;
        let size = scene.size();
        let n = s.info.t();
        let mut params = self.display.layer_params(s);
        if self.classes.on() && params.mode == Mode::Value {
            params.class_lut = self.classes.lut.clone();
        }
        let cmap = self.display.cmap[params.mode as usize];
        let t = self.display.t.min(n - 1);
        let composite = self.composite.as_ref().filter(|c| c.on);
        let ready = match composite {
            Some(c) => c.ready(t, n),
            None => s.cube.is_some() && self.display.ready(s, &params),
        };
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (s.info.id, size, params.mode as i32, params.layers, params.range.map(f32::to_bits), cmap).hash(&mut h);
        params.class_lut.as_ref().map(|c| Arc::as_ptr(c) as usize).hash(&mut h);
        params.highlight.map(|h| h.map(f32::to_bits)).hash(&mut h);
        (s.stats_gen, s.season_applied, s.s.overview.layers_done(), s.uploaded.iter().filter(|&&u| u).count())
            .hash(&mut h);
        if let Some(c) = composite {
            (c.bands, c.lo.map(f32::to_bits), c.hi.map(f32::to_bits), c.fixed_date, c.date, t).hash(&mut h);
        }
        let key = h.finish();
        self.terrain_view.image_ready = self.terrain_view.image_key == Some(key) || ready;
        if self.terrain_view.image_key == Some(key) {
            return Some(key);
        }
        if !ready {
            return self.terrain_view.image_key;
        }
        let gpu = self.gpu.as_mut()?;
        let s = self.session.as_ref()?;
        let [w, h] = size.map(|v| v as f32);
        let (kx, ky) = (w / s.info.width as f32, h / s.info.height as f32);
        let mut f = gpu.begin_map(IMAGE_SLOT, size, [0.0; 4]);
        if let Some(c) = self.composite.as_mut().filter(|c| c.on) {
            State::draw_composite(c, gpu, &mut f, t, n, 1.0, |q| {
                [q[0] as f32 * kx, q[1] as f32 * ky, q[2] as f32 * kx, q[3] as f32 * ky]
            });
        } else if let Some(cube) = &s.cube {
            gpu.draw_cube(&mut f, cube, [0.0, 0.0, w, h], &params, cmap, 1.0);
        }
        gpu.end_map(f);
        self.terrain_view.image_key = Some(key);
        Some(key)
    }

    /// Whether the image shows something at the grid's pixel (what the shader's alpha says), by the overview.
    fn terrain_opaque<'a>(&'a self, scene: &Scene) -> Box<dyn Fn(usize, usize) -> bool + 'a> {
        let Some(s) = &self.session else { return Box::new(|_, _| true) };
        // a composite's holes are its own images' (on the GPU only): the whole surface answers
        if self.composite.as_ref().is_some_and(|c| c.on) {
            return Box::new(|_, _| true);
        }
        let (ov, w) = (&s.s.overview, scene.dem.w);
        if self.display.mode.needs_stats() {
            let stats = s.stats.as_ref();
            return Box::new(move |x, y| stats.is_none_or(|st| st.s0[y * w + x][3] > 0.0));
        }
        let dates = if self.display.mode == Mode::Rgb { self.display.rgb.to_vec() } else { vec![scene.date] };
        let layers: Vec<&[f32]> = dates.iter().filter_map(|&t| ov.layer(t)).collect();
        let classes = self.classes.on().then_some(&self.classes.list);
        Box::new(move |x, y| {
            layers.iter().all(|l| {
                let v = l.get(y * w + x).copied().unwrap_or(f32::NAN);
                let hidden =
                    || classes.is_some_and(|c| c.iter().any(|c| !c.visible && c.value == (v + 0.5).floor() as i32));
                v.is_finite() && !hidden()
            })
        })
    }

    /// What the pointer's point says.
    fn terrain_describe(&self, scene: &Scene, hit: &Hit) -> Vec<String> {
        let (dem, info) = (&scene.dem, &scene.info);
        let (x, y) = ((hit.at[0] as usize).min(dem.w - 1), (hit.at[1] as usize).min(dem.h - 1));
        let (col, row) = scene.pixel(x, y);
        let approx = if dem.w < info.width || dem.h < info.height { "  (overview)" } else { "" };
        let mut lines = vec![format!("col {col}  row {row}{approx}")];
        let p = y * dem.w + x;
        let (e, slope, aspect) = (dem.elevation[p], dem.slope[p], dem.aspect[p]);
        lines.push(if e.is_finite() { format!("elevation {e:.0} m") } else { "no elevation here".into() });
        if slope.is_finite() {
            lines.push(if slope < 0.5 {
                format!("slope {slope:.1} deg (flat)")
            } else {
                let facing = stats::ASPECTS[stats::aspect_bin(aspect)];
                format!("slope {slope:.1} deg, facing {facing} ({aspect:.0} deg)")
            });
        }
        let Some(s) = &self.session else { return lines };
        let value = |t: usize| s.s.overview.layer(t).and_then(|l| l.get(p)).copied().unwrap_or(f32::NAN);
        if let Some(c) = self.composite.as_ref().filter(|c| c.on) {
            // as the map writes it: the three bands, from the composite's own images
            lines.push(info.layers[c.date_of(scene.date, info.t())].label.clone());
            let bands = c.status_at(info, col as f64 + 0.5, row as f64 + 0.5, scene.date);
            let bands = bands.trim_start_matches([' ', '|']);
            if !bands.is_empty() {
                lines.push(bands.to_string());
            }
            return lines;
        }
        if self.display.mode == Mode::Rgb {
            for t in self.display.rgb {
                lines.push(format!("{}: {}", info.layers[t].label, format_g(f64::from(value(t)), 6)));
            }
            return lines;
        }
        if info.t() > 1 {
            lines.push(info.layers[scene.date].label.clone());
        }
        let v = value(scene.date);
        lines.push(if !v.is_finite() {
            "no data".to_string()
        } else if self.classes.on() {
            format!("class {}", self.classes.name_of(v))
        } else {
            format!("value {}", format_g(f64::from(v), 6))
        });
        lines
    }

    /// Analysis > Terrain.
    pub(crate) fn terrain_tab(&mut self, ui: &mut Ui) {
        let Some((_, grid)) = self.terrain_place() else {
            ui.weak("The image's grid cannot be placed on the ground.");
            return;
        };
        let scene = self.terrain_scene(ui.ctx());
        self.terrain_numbers(ui.ctx(), scene.as_ref());
        let scale = crate::fit::scale_of(ui.ctx());
        let room = ui.available_size();
        if room.x >= 240.0 * scale + 300.0 && room.y < 330.0 * scale {
            // a low panel: everything beside the picture, which keeps the whole height; the numbers on its other
            // side where the width allows
            let (controls, numbers) = ((240.0 * scale).min((room.x * 0.4).max(240.0)), 250.0 * scale);
            let beside = scene.is_some() && room.x - controls - numbers >= 360.0 * scale;
            ui.horizontal_top(|ui| {
                ui.vertical(|ui| {
                    ui.set_width(controls);
                    ui.set_max_width(controls);
                    egui::ScrollArea::vertical().id_salt("terrain controls").show(ui, |ui| {
                        self.terrain_controls(ui, &grid, scene.as_ref());
                        if !beside {
                            self.terrain_numbers_ui(ui, scene.as_ref());
                        }
                    });
                });
                let mut size = ui.available_size();
                if beside {
                    size.x -= numbers + ui.spacing().item_spacing.x;
                }
                self.terrain_canvas(ui, size, scene.as_ref());
                if beside {
                    ui.vertical(|ui| {
                        egui::ScrollArea::vertical().id_salt("terrain numbers").show(ui, |ui| {
                            self.terrain_numbers_ui(ui, scene.as_ref());
                        });
                    });
                }
            });
            return;
        }
        self.terrain_controls(ui, &grid, scene.as_ref());
        let avail = ui.available_size();
        let side = 250.0 * scale;
        let beside = scene.is_some() && avail.x - side >= 360.0 * scale;
        ui.horizontal_top(|ui| {
            let w = if beside { avail.x - side - ui.spacing().item_spacing.x } else { avail.x };
            self.terrain_canvas(ui, vec2(w.max(64.0), avail.y.max(120.0)), scene.as_ref());
            if beside {
                ui.vertical(|ui| {
                    egui::ScrollArea::vertical().id_salt("terrain numbers").show(ui, |ui| {
                        self.terrain_numbers_ui(ui, scene.as_ref());
                    });
                });
            }
        });
    }

    /// The elevation's choice and notices, the exaggeration, the light and the views.
    fn terrain_controls(&mut self, ui: &mut Ui, grid: &str, scene: Option<&Scene>) {
        let reading = self
            .terrain_view
            .job
            .as_ref()
            .filter(|j| j.0 == grid)
            .map(|j| j.1.progress.lock().unwrap_or_else(|e| e.into_inner()).clone());
        crate::figure::controls_wrapped(ui, |ui| {
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
            ui.label("Elevation:");
            if ui
                .button("Copernicus DEM")
                .on_hover_text(
                    "GLO-30 (30 m), or GLO-90 where the image is too large for it, from Planetary Computer or\n\
                     Earth Search: the tiles over the image are downloaded now and kept for the next time.",
                )
                .clicked()
            {
                self.terrain_choose(grid, Source::Copernicus);
            }
            if ui
                .button("File...")
                .on_hover_text("An elevation raster of yours (metres), warped to the image")
                .clicked()
                && let Some(f) =
                    rfd::FileDialog::new().add_filter("Raster", &["tif", "tiff", "vrt", "img", "asc"]).pick_file()
            {
                self.terrain_choose(grid, Source::File(f));
            }
            if let Some(what) = &reading {
                ui.spinner();
                ui.weak(what);
                let cancel = ui.button("Cancel");
                self.terrain_view.seen_cancel = cancel.rect;
                if cancel.clicked() {
                    self.terrain_cancel(grid);
                }
            }
        });
        if let Some(e) = self.terrain_view.entries.get(grid).and_then(|e| e.error.clone()) {
            ui.colored_label(ui.visuals().error_fg_color, e);
        }
        let Some(scene) = scene else { return };
        crate::figure::controls_wrapped(ui, |ui| {
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
            let view = &mut self.terrain_view;
            let mut x = scene.exaggeration;
            crate::fit::wrap_before(ui, crate::fit::slider_width(ui, "50.0", "Vertical exaggeration"));
            // (logarithmic: the small values need the room; 0 at the left end)
            let slider = egui::Slider::new(&mut x, 0.0..=MOST_EXAGGERATION)
                .logarithmic(true)
                .smallest_positive(0.1)
                .fixed_decimals(1)
                .suffix("x")
                .text("Vertical exaggeration");
            let changed = ui
                .add(slider)
                .on_hover_text(format!(
                    "Heights drawn this many times taller than to scale, 0 (flat) to {MOST_EXAGGERATION:.0}"
                ))
                .changed();
            let e = view.entries.entry(scene.grid.clone()).or_default();
            if changed && x != scene.exaggeration {
                e.exaggeration = Some(x);
                view.moved = Some(Instant::now());
            }
            if ui
                .selectable_label(e.exaggeration.is_none(), "Auto")
                .on_hover_text(format!(
                    "The relief drawn at about {:.0}% of the shorter side of the image: {:.1}x",
                    AUTO_RELIEF * 100.0,
                    scene.automatic
                ))
                .clicked()
            {
                e.exaggeration = None;
            }
            if ui.button("True").on_hover_text("Heights and distances to the same scale (1x)").clicked() {
                e.exaggeration = Some(1.0);
            }
            ui.checkbox(&mut view.shading, "Shading")
                .on_hover_text("A light shade by the slope, from the northwest; flat ground keeps the map's colour");
            for (name, camera) in [
                ("Isometric", Camera::isometric as fn() -> Camera),
                ("Top", Camera::top),
                ("South", Camera::south),
                ("East", Camera::east),
            ] {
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
            if self.cube_export.button(ui, Of::Terrain, true) {
                ui.ctx().request_repaint();
            }
            ui.weak("(?)").on_hover_text(
                "Left drag: turn. Middle drag or Shift + drag: move. Wheel: zoom at the pointer.\n\
                 Double click: back to the isometric view. Hover: the pixel, elevation, slope and value.\n\
                 Right click: pin the pixel. The colours are the map's; its date is the date shown.",
            );
        });
        let dem = &scene.dem;
        // (no "-0 m" of a height just under the sea)
        let metres = |v: f32| v.round() + 0.0;
        let mut text = format!("{}: {} to {} m", dem.what, metres(dem.min), metres(dem.max));
        if dem.elevation.iter().any(|v| !v.is_finite()) {
            text += " (drawn at the lowest height where it has none)";
        }
        ui.weak(text);
        if let Some(why) = &dem.swapped {
            ui.weak(why);
        }
        if let Some((notice, liability)) = &dem.notice {
            ui.add(egui::Label::new(egui::RichText::new(notice).small().weak()).wrap()).on_hover_text(liability);
        }
    }

    /// The numbers beside the picture counted again where the elevation, the date or the classes changed.
    fn terrain_numbers(&mut self, ctx: &egui::Context, scene: Option<&Scene>) {
        let job = &mut self.terrain_view.numbers;
        if let Some(n) = job.rx.as_ref().and_then(|rx| rx.try_recv().ok()) {
            job.done = Some(Arc::new(n));
            job.rx = None;
        }
        let (Some(scene), Some(s)) = (scene, &self.session) else { return };
        let ov = &s.s.overview;
        if ov.layer(scene.date).is_none() || !s.uploaded[scene.date] {
            return;
        }
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (scene.dem.id, scene.info.id, scene.date, self.classes.on(), ov.layers_done()).hash(&mut h);
        let key = h.finish();
        if job.key == Some(key) || job.rx.is_some() {
            return;
        }
        job.key = Some(key);
        let (tx, rx) = std::sync::mpsc::channel();
        job.rx = Some(rx);
        let (dem, overview, date, classes, ctx) =
            (scene.dem.clone(), ov.clone(), scene.date, self.classes.on(), ctx.clone());
        janus_gdal::thread::Builder::new()
            .name("terrain numbers".into())
            .spawn(move || {
                let values = overview.layer(date).unwrap_or(&[]);
                let empty = stats::ByAspect { mean: [f64::NAN; 8], n: [0; 8] };
                let numbers = if classes {
                    let bands = stats::classes_by_elevation(values, &dem.elevation);
                    Numbers { by_aspect: empty, r2: None, bands }
                } else {
                    Numbers {
                        by_aspect: stats::by_aspect(values, &dem.slope, &dem.aspect),
                        r2: stats::r2(values, &dem.elevation),
                        bands: Vec::new(),
                    }
                };
                let _ = tx.send(numbers);
                ctx.request_repaint();
            })
            .expect("thread");
    }

    /// "Value by aspect" and the R2 against the elevation; of classes, the commonest by band of elevation.
    fn terrain_numbers_ui(&mut self, ui: &mut Ui, scene: Option<&Scene>) {
        let Some(scene) = scene else { return };
        let Some(n) = self.terrain_view.numbers.done.clone() else {
            ui.weak("Counting...");
            return;
        };
        let date = &scene.info.layers[scene.date].label;
        if self.classes.on() {
            ui.strong("Classes by elevation");
            ui.weak(format!("the commonest class in each fifth of the heights, {date}"));
            for b in n.bands.iter().rev() {
                ui.label(format!(
                    "{:.0} to {:.0} m: {} ({:.0}%)",
                    b.lo,
                    b.hi,
                    self.classes.name_of(b.class as f32),
                    b.share * 100.0
                ))
                .on_hover_text(format!("{} pixels", b.n));
            }
            return;
        }
        ui.strong("Value by aspect");
        let of =
            if self.composite.as_ref().is_some_and(|c| c.on) { " (the shown band, not the composite)" } else { "" };
        ui.weak(format!("mean of {date}{of} where the slope is over {:.0} deg", stats::LEAST_SLOPE));
        let a = &n.by_aspect;
        let most = a.mean.iter().filter(|v| v.is_finite()).fold(0f64, |m, v| m.max(v.abs())).max(1e-30);
        // bars from zero: differences small against the values look small
        let any_negative = a.mean.iter().any(|&v| v < 0.0);
        let row = ui.text_style_height(&egui::TextStyle::Body);
        let label_w = row * 1.8;
        for k in 0..8 {
            ui.horizontal(|ui| {
                ui.add_sized([label_w, row], egui::Label::new(stats::ASPECTS[k]));
                let w = (ui.available_width() * 0.4).clamp(30.0, 160.0);
                let (r, resp) = ui.allocate_exact_size(vec2(w, row * 0.75), Sense::hover());
                ui.painter().rect_filled(r, 2.0, ui.visuals().extreme_bg_color);
                if a.n[k] > 0 {
                    let zero = if any_negative { r.center().x } else { r.left() };
                    let reach = if any_negative { w / 2.0 } else { w };
                    let end = zero + reach * (a.mean[k] / most) as f32;
                    let bar = Rect::from_x_y_ranges(zero.min(end)..=zero.max(end), r.y_range());
                    ui.painter().rect_filled(bar, 2.0, theme::accent());
                    ui.label(format!("{}  (n {})", format_g(a.mean[k], 3), a.n[k]));
                } else {
                    ui.weak("none");
                }
                resp.on_hover_text(format!("{} pixels facing {}", a.n[k], stats::ASPECTS[k]));
            });
        }
        match n.r2 {
            Some((r2, count)) => {
                ui.label(format!("R2 of value and elevation: {r2:.2}"))
                    .on_hover_text(format!("A straight line over the {count} pixels of the overview with both"));
            }
            None => {
                ui.weak("R2 of value and elevation: none (one of them does not vary)");
            }
        }
    }

    fn terrain_prepare(&mut self, ctx: &egui::Context) {
        let view = &mut self.terrain_view;
        if let Some(r) = view.renderer_rx.as_ref().and_then(|rx| rx.try_recv().ok()) {
            view.renderer = Some(r);
            view.renderer_rx = None;
        }
        if view.renderer.is_some() || view.renderer_rx.is_some() {
            return;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let (device, ctx) = (self.render_state.device.clone(), ctx.clone());
        janus_gdal::thread::Builder::new()
            .name("terrain pipelines".into())
            .spawn(move || {
                let _ = tx.send(Renderer::for_device(&device));
                ctx.request_repaint();
            })
            .expect("thread");
        view.renderer_rx = Some(rx);
    }

    /// The picture: its input, drawn again only when something changed, the outline, north and pins over it, the
    /// point under the pointer.
    fn terrain_canvas(&mut self, ui: &mut Ui, size: egui::Vec2, scene: Option<&Scene>) {
        let (rect, resp) = ui.allocate_exact_size(size, Sense::click_and_drag());
        self.terrain_view.seen_canvas = rect;
        let say = |ui: &Ui, text: &str| {
            let painter = ui.painter_at(rect);
            let color = ui.visuals().weak_text_color();
            let job = egui::text::LayoutJob::simple(
                text.to_string(),
                body_font(&painter),
                color,
                (rect.width() - 16.0).max(40.0),
            );
            let galley = painter.layout_job(job);
            painter.galley(rect.center() - galley.size() / 2.0, galley, color);
        };
        let Some(scene) = scene else {
            let reading = self.terrain_view.job.is_some();
            say(
                ui,
                if reading {
                    "Reading the elevation model..."
                } else {
                    "Choose an elevation model: the Copernicus DEM or a file"
                },
            );
            self.terrain_view.settled = false;
            return;
        };
        let ppp = ui.ctx().pixels_per_point();
        let most = self.render_state.device.limits().max_texture_dimension_2d.min(4096);
        let pixels = [
            ((rect.width() * ppp).round() as u32).clamp(1, most),
            ((rect.height() * ppp).round() as u32).clamp(1, most),
        ];
        let image = pixels.map(|v| v as f32);
        let k = vec2(image[0] / rect.width().max(1.0), image[1] / rect.height().max(1.0));
        self.terrain_prepare(ui.ctx());
        if scene.size().iter().any(|&v| v > self.render_state.device.limits().max_texture_dimension_2d) {
            say(ui, "The overview is too large for this GPU: open with a smaller --budget");
            return;
        }
        let image_key = self.terrain_image(scene);
        let (true, Some(image_key)) = (self.terrain_view.renderer.is_some(), image_key) else {
            say(ui, "Preparing the terrain...");
            self.terrain_view.settled = false;
            return;
        };
        self.terrain_input(ui, &resp, rect, image, k, scene);
        let shape = scene.shape();
        let (projection, _) = scene.view(&self.terrain_view.camera, image);
        let moving = resp.dragged() || self.terrain_view.moved.is_some_and(|m| m.elapsed() < MOVING);
        if moving {
            ui.ctx().request_repaint_after(MOVING);
        }
        let bg = theme::map_background();
        let key = {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            let c = &self.terrain_view.camera;
            [c.azimuth, c.elevation, c.zoom, c.pan[0], c.pan[1]].map(f32::to_bits).hash(&mut h);
            (pixels, shape.size.map(f32::to_bits), self.terrain_view.shading, image_key, scene.dem.id).hash(&mut h);
            bg.map(f32::to_bits).hash(&mut h);
            h.finish()
        };
        if !self.cube_export.running(Of::Terrain) {
            self.terrain_submit(ui.ctx(), scene, projection, key, moving, bg);
        }
        let view = &mut self.terrain_view;
        view.settled = view.timing.is_none() && view.front.is_some_and(|f| f.full && f.key == key);

        let Some(front) = view.front.filter(|f| f.dem == scene.dem.id) else { return };
        let Some(&texture) = self.map_textures.get(&front.slot) else { return };
        let projection = front.projection;
        let k = vec2(projection.image[0] / rect.width().max(1.0), projection.image[1] / rect.height().max(1.0));
        let painter = ui.painter_at(rect);
        painter.image(texture, rect, Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)), Color32::WHITE);
        draw_marks(&painter, scene, &projection, rect, k, &Ink::SCREEN);
        self.terrain_pins(&painter, scene, &projection, rect, k);
        self.terrain_menu(&resp, scene, &projection, rect, k);
        if resp.dragged() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
        } else if resp.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
        }
        self.terrain_view.seen_tip.clear();
        if let Some(p) = resp.hover_pos()
            && !resp.dragged()
            && !egui::Popup::is_id_open(ui.ctx(), egui::Popup::default_response_id(&resp))
        {
            let pixel = [(p.x - rect.min.x) * k.x, (p.y - rect.min.y) * k.y];
            if let Some(hit) = self.terrain_pick(scene, &projection, pixel) {
                let lines = self.terrain_describe(scene, &hit);
                // the pixel's curve in the Time series chart, as the map's pointer shows it
                let (col, row) = scene.pixel(hit.at[0] as usize, hit.at[1] as usize);
                self.series.pointer_on_map = true;
                if !self.opts.scripted() {
                    self.set_hover(Some((col, row)));
                }
                self.terrain_view.seen_tip = lines.clone();
                resp.on_hover_ui_at_pointer(|ui| {
                    for l in &lines {
                        ui.label(l);
                    }
                });
            }
        }
    }

    /// The point of the surface under picture pixel `at` (the sides are not points of the image).
    fn terrain_pick(&self, scene: &Scene, projection: &Projection, at: [f32; 2]) -> Option<Hit> {
        let cells = terrain::mesh_cells(scene.size(), terrain::STILL_CELLS);
        let opaque = self.terrain_opaque(scene);
        let o = projection.origin(at);
        terrain::cast(&scene.field(), cells, &projection.shape, o, projection.d, &*opaque).filter(|h| h.side.is_none())
    }

    /// The next submission, if the GPU has none and the picture shown is not the one asked for.
    fn terrain_submit(
        &mut self,
        ctx: &egui::Context,
        scene: &Scene,
        projection: Projection,
        key: u64,
        moving: bool,
        bg: [f32; 4],
    ) {
        let view = &mut self.terrain_view;
        if let Some((t, pixels)) = &view.timing
            && let Some(ms) = t.ms()
        {
            if let Some(rays) = *pixels {
                view.quality.observe(0, rays, ms);
            }
            view.timing = None;
        }
        let shown = view.front.is_some_and(|f| f.key == key);
        if view.timing.is_some() || (shown && (moving || view.front.is_some_and(|f| f.full))) {
            return;
        }
        let back =
            if view.front.is_some_and(|f| f.slot == PICTURE_SLOTS[0]) { PICTURE_SLOTS[1] } else { PICTURE_SLOTS[0] };
        let pixels = projection.image.map(|v| v as u32);
        let (size, most, filter) = if moving {
            let whole = f64::from(pixels[0]) * f64::from(pixels[1]);
            let scale = view.quality.moving_scale(0, whole);
            let size = pixels.map(|v| ((v as f32 * scale).round() as u32).max(1));
            // (a slower GPU still: a coarser mesh too)
            let most = if scale <= 0.375 { terrain::MOVING_CELLS / 2 } else { terrain::MOVING_CELLS };
            (size, most, wgpu::FilterMode::Linear)
        } else {
            (pixels, terrain::STILL_CELLS, wgpu::FilterMode::Nearest)
        };
        let Some((texture, _)) = self.target_texture(back, size) else { return };
        let Some(gpu) = self.gpu.as_mut() else { return };
        let view = &mut self.terrain_view;
        let Some(renderer) = &mut view.renderer else { return };
        let picture = Picture {
            camera: projection.camera,
            shape: projection.shape,
            cells: terrain::mesh_cells(scene.size(), most),
            image_slot: IMAGE_SLOT,
            shading: view.shading,
            bg,
            heights_key: scene.dem.id,
            heights: scene.field(),
        };
        let start = Started::new(gpu);
        if !renderer.draw(gpu, back, size, &picture) {
            return;
        }
        let (waker, viewport) = (ctx.clone(), ctx.viewport_id());
        let timing = Timing::new(gpu, start, 1.0, move || waker.request_repaint_of(viewport));
        let rays = moving.then(|| f64::from(size[0]) * f64::from(size[1]));
        view.timing = Some((timing, rays));
        view.front = Some(Front { slot: back, key, full: !moving, projection, dem: scene.dem.id });
        let rs = &self.render_state;
        if let Some(target) = self.gpu.as_ref().and_then(|g| g.target(back)) {
            rs.renderer.write().update_egui_texture_from_wgpu_texture(&rs.device, &target.view, filter, texture);
        }
    }

    /// Left drag turns, middle or Shift + left drag moves, the wheel zooms at the pointer, a double click resets the
    /// view.
    fn terrain_input(&mut self, ui: &Ui, resp: &Response, rect: Rect, image: [f32; 2], k: egui::Vec2, scene: &Scene) {
        let view = &mut self.terrain_view;
        let before = view.camera;
        // (the projection's camera carries the fit's factor in its zoom: taken out of what comes back)
        let (projection, _) = scene.view(&view.camera, image);
        let shift = ui.input(|i| i.modifiers.shift);
        let d = resp.drag_delta();
        if d != egui::Vec2::ZERO {
            if resp.dragged_by(PointerButton::Middle) || (shift && resp.dragged_by(PointerButton::Primary)) {
                view.camera = Camera { zoom: view.camera.zoom, ..projection.panned([d.x * k.x, d.y * k.y]) };
            } else if resp.dragged_by(PointerButton::Primary) {
                view.camera.turn(d.x * 0.4, d.y * 0.4);
                view.camera.elevation = view.camera.elevation.max(0.0);
            }
        }
        if let Some(p) = resp.hover_pos() {
            let (wheel, pinch) = ui.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
            let factor = (wheel / 250.0).exp() * pinch;
            if factor != 1.0 {
                let pixel = [(p.x - rect.min.x) * k.x, (p.y - rect.min.y) * k.y];
                let (projection, fit) = scene.view(&view.camera, image);
                let mut camera = projection.zoomed_at(factor, pixel);
                camera.zoom /= fit;
                view.camera = camera;
            }
            if wheel != 0.0 {
                // (the panel does not scroll under it)
                ui.ctx().input_mut(|i| i.smooth_scroll_delta = egui::Vec2::ZERO);
            }
        }
        if resp.double_clicked() {
            view.camera = Camera::isometric();
        }
        if view.camera != before {
            view.moved = Some(Instant::now());
        }
    }

    /// The pins on the surface, as the map draws them, a little smaller; faded where the relief hides them.
    fn terrain_pins(&self, painter: &egui::Painter, scene: &Scene, projection: &Projection, rect: Rect, k: egui::Vec2) {
        if self.series.pins.is_empty() {
            return;
        }
        let font = body_font(painter);
        let cells = terrain::mesh_cells(scene.size(), terrain::STILL_CELLS);
        let field = scene.field();
        for pin in &self.series.pins {
            let [col, row] = scene.grid_of(pin.x, pin.y);
            let point = [col, row, field.at(col, row)];
            let at = projection.project(point);
            let o = projection.origin(at);
            let along: f32 = (0..3).map(|a| (point[a] - o[a]) * projection.d[a]).sum::<f32>()
                / projection.d.iter().map(|v| v * v).sum::<f32>();
            let hidden = terrain::cast(&field, cells, &projection.shape, o, projection.d, &|_, _| true)
                .is_some_and(|h| h.t < along - 0.01);
            let c = rect.min + vec2(at[0] / k.x, at[1] / k.y);
            let fade = if hidden { 0.35 } else { 1.0 };
            let color = pin.color.gamma_multiply(fade);
            painter.circle_stroke(c, 6.5, Stroke::new(2.5, Color32::from_black_alpha(220).gamma_multiply(fade)));
            painter.circle_filled(c, 5.0, color);
            painter.circle_stroke(c, 5.0, Stroke::new(1.5, Color32::WHITE.gamma_multiply(fade)));
            let galley = painter.layout_no_wrap(pin.id.to_string(), font.clone(), color);
            let tp = c + vec2(9.0, -galley.size().y - 2.0);
            let back = Rect::from_min_size(tp, galley.size()).expand2(vec2(3.0, 1.0));
            painter.rect_filled(back, 3.0, Color32::from_black_alpha(190).gamma_multiply(fade));
            painter.galley(tp, galley, color);
        }
    }

    /// A right click on the surface: "Pin here".
    fn terrain_menu(&mut self, resp: &Response, scene: &Scene, projection: &Projection, rect: Rect, k: egui::Vec2) {
        let mut open = false;
        if resp.secondary_clicked()
            && let Some(p) = resp.interact_pointer_pos()
        {
            let pixel = [(p.x - rect.min.x) * k.x, (p.y - rect.min.y) * k.y];
            self.terrain_view.menu = self
                .terrain_pick(scene, projection, pixel)
                .map(|hit| scene.pixel(hit.at[0] as usize, hit.at[1] as usize));
            open = self.terrain_view.menu.is_some();
        }
        let Some((col, row)) = self.terrain_view.menu else { return };
        if !open && !egui::Popup::is_id_open(&resp.ctx, egui::Popup::default_response_id(resp)) {
            self.terrain_view.menu = None;
            return;
        }
        let command = open.then_some(egui::SetOpenCommand::Bool(true));
        egui::Popup::menu(resp).open_memory(command).at_pointer_fixed().show(|ui| {
            ui.weak(format!("col {col}  row {row}"));
            let pin = ui.add_enabled(!self.map_view_mode(), egui::Button::new("Pin here"));
            self.terrain_view.seen_pin = pin.rect;
            if pin.clicked() {
                self.drop_pin(col, row);
            }
        });
    }

    /// For the self-test: the surface drawn whole.
    pub(crate) fn terrain_test_drawn(&self) -> bool {
        self.terrain_view.settled
    }

    /// For the self-test: a screen point on the surface over the grid's pixel (x, y), and that pixel's elevation.
    pub(crate) fn terrain_test_point(&mut self, ctx: &egui::Context, x: usize, y: usize) -> Option<(Pos2, f32)> {
        let scene = self.terrain_scene(ctx)?;
        let front = self.terrain_view.front?;
        let rect = self.terrain_view.seen_canvas;
        let field = scene.field();
        let (col, row) = (x as f32 + 0.5, y as f32 + 0.5);
        let at = front.projection.project([col, row, field.at(col, row)]);
        let k = vec2(front.projection.image[0] / rect.width(), front.projection.image[1] / rect.height());
        Some((rect.min + vec2(at[0] / k.x, at[1] / k.y), scene.dem.elevation[y * scene.dem.w + x]))
    }

    /// For the self-test: the exaggeration drawn and the elevation's range.
    pub(crate) fn terrain_test_scene(&mut self, ctx: &egui::Context) -> Option<(f32, [f32; 2], f32)> {
        let scene = self.terrain_scene(ctx)?;
        Some((scene.exaggeration, [scene.dem.min, scene.dem.max], scene.automatic))
    }

    /// For the self-test: the key of the image drawn and the numbers beside it.
    pub(crate) fn terrain_test_numbers(&self) -> Option<(u64, Arc<Numbers>)> {
        Some((self.terrain_view.image_key?, self.terrain_view.numbers.done.clone()?))
    }

    /// For the self-test: what the tab says went wrong with the elevation.
    pub(crate) fn terrain_test_error(&mut self) -> Option<String> {
        let (_, grid) = self.terrain_place()?;
        self.terrain_view.entries.get(&grid)?.error.clone()
    }

    /// For the self-test: a reading held as if it went on (or let end).
    pub(crate) fn terrain_test_hold(&mut self, hold: bool) {
        self.terrain_view.hold_reading = hold;
    }

    /// For the self-test: whether an elevation is being read, its Cancel button, and whether one is chosen.
    pub(crate) fn terrain_test_reading(&mut self) -> Option<(bool, Pos2, bool)> {
        let (_, grid) = self.terrain_place()?;
        let view = &self.terrain_view;
        let chosen = view.entries.get(&grid).is_some_and(|e| e.source.is_some());
        Some((view.job.is_some(), view.seen_cancel.center(), chosen))
    }

    /// For the self-test and the measures: the elevation chosen for the series open.
    pub(crate) fn terrain_test_choose(&mut self, source: Source) {
        self.terrain_view.wanted = Some(source);
    }
}

/// The ground's outline (the edges of the sides that face the camera; from straight above, all) and north.
fn draw_marks(painter: &egui::Painter, scene: &Scene, projection: &Projection, rect: Rect, k: egui::Vec2, ink: &Ink) {
    let at = |v: [f32; 3]| {
        let p = projection.project(v);
        rect.min + vec2(p[0] / k.x, p[1] / k.y)
    };
    let [w, h] = [scene.dem.w as f32, scene.dem.h as f32];
    let line = |a: Pos2, b: Pos2, width: f32, color: Color32| {
        painter.line_segment([a, b], Stroke::new(width + 1.5, ink.shade(color.a() / 2)));
        painter.line_segment([a, b], Stroke::new(width, color));
    };
    let (_, _, forward) = projection.camera.basis();
    let corners = [[0.0, 0.0, 0.0], [w, 0.0, 0.0], [w, h, 0.0], [0.0, h, 0.0]];
    // north, east, south and west sides and their outward directions
    let sides = [(0, 1, [0.0, 1.0]), (1, 2, [1.0, 0.0]), (2, 3, [0.0, -1.0]), (3, 0, [-1.0, 0.0])];
    let seen = |n: [f32; 2]| n[0] * forward[0] + n[1] * forward[1] < -1e-4;
    let above = !sides.iter().any(|s| seen(s.2));
    for (a, b, n) in sides {
        if above || seen(n) {
            line(at(corners[a]), at(corners[b]), 1.0, ink.line.gamma_multiply(0.7));
        }
    }
    // north: an arrow beside the rightmost ground corner, outside the box
    let right = corners.into_iter().max_by(|a, b| at(*a).x.total_cmp(&at(*b).x)).unwrap_or(corners[1]);
    let c = projection.shape.world(right);
    let voxel = projection.shape.voxel_size();
    let ground = |x: f32, y: f32| at([x / voxel[0] + w / 2.0, h / 2.0 - y / voxel[1], 0.0]);
    let middle = projection.shape.world([w / 2.0, h / 2.0, 0.0]);
    let (x, y) = (c[0] + 0.09 * (c[0] - middle[0]).signum(), c[1] + 0.03 * (c[1] - middle[1]).signum());
    let north = scene.north();
    let (a, b) = (ground(x - 0.06 * north[0], y - 0.06 * north[1]), ground(x + 0.06 * north[0], y + 0.06 * north[1]));
    let d = b - a;
    if d.length() >= 8.0 {
        let u = d.normalized();
        let side = vec2(-u.y, u.x);
        // (the box fills the panel: the arrow and its letter are kept inside)
        let mut reach = Rect::from_two_pos(a, b);
        reach.extend_with(b + u * 11.0);
        let (reach, inside) = (reach.expand(9.0), rect);
        let into = vec2(
            (inside.min.x - reach.min.x).max(0.0) + (inside.max.x - reach.max.x).min(0.0),
            (inside.min.y - reach.min.y).max(0.0) + (inside.max.y - reach.max.y).min(0.0),
        );
        let (a, b) = (a + into, b + into);
        line(a, b, 1.5, ink.line);
        painter.add(Shape::convex_polygon(
            vec![b + u * 3.0, b - u * 5.0 + side * 4.0, b - u * 5.0 - side * 4.0],
            ink.line,
            Stroke::NONE,
        ));
        let font = body_font(painter);
        let p = b + u * 11.0;
        painter.text(p + vec2(1.0, 1.0), Align2::CENTER_CENTER, "N", font.clone(), ink.shade(220));
        painter.text(p, Align2::CENTER_CENTER, "N", font, ink.text);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_spec_of_a_screenshot() {
        let mut view = TerrainView::default();
        view.apply("dem=C:\\data\\dem.tif,ex=3,top,noshading");
        assert_eq!(view.wanted, Some(Source::File(PathBuf::from("C:\\data\\dem.tif"))));
        assert_eq!((view.wanted_exaggeration, view.shading, view.camera.elevation), (Some(3.0), false, 90.0));
        view.apply("dem=glo30,az=10,el=-20,zoom=2");
        assert_eq!(view.wanted, Some(Source::Copernicus));
        assert_eq!((view.camera.azimuth, view.camera.elevation, view.camera.zoom), (10.0, 0.0, 2.0));
    }

    #[test]
    fn the_automatic_exaggeration_draws_the_relief_at_a_share_of_the_ground() {
        // 10 km by 20 km, 300 m of relief: 1500 m drawn
        assert!((automatic([10_000.0, 20_000.0], 300.0) - 5.0).abs() < 1e-6);
        assert_eq!(automatic([10_000.0, 10_000.0], 0.0), 1.0);
        assert_eq!(automatic([100_000.0, 100_000.0], 10.0), MOST_EXAGGERATION);
    }
}
