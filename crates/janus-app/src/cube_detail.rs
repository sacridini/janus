//! What the 3D cube is made of (a child of cube_view.rs): the series' overview, or, with "Full resolution", the
//! pixels of the cropped area read from the files.
//!
//! The area is the crop's columns and rows when it is turned on, every date, one voxel a pixel. It is read in the
//! background (the block stays the overview's meanwhile) into an Overview of its own, sent to a texture of its
//! own, its statistics computed, and only then does the block change: its ground is that window, the crop's dates
//! stay. The colours are still the map's. Turned off, the crop is the same columns and rows of the overview again.

use std::sync::Arc;
use std::time::Duration;

use egui::Rect;
use janus_cache::Overview;
use janus_gpu::cube3d::Crop;
use janus_gpu::{GpuCube, Stats, StatsJob};
use janus_session::WindowData;

use super::place::Grid;
use crate::app::State;
use crate::session::Session;

/// The most memory a window takes on the GPU (the overview's setting, where less).
const MOST_BYTES: i64 = 256 << 20;
/// Bytes a pixel of the statistics: their textures (36) and the largest buffer they are read back by.
const STATS_BYTES: u64 = 36 + 16;
/// Bytes of a window's dates sent to the GPU in a frame.
const FRAME_BYTES: usize = 32 << 20;

/// The block's part of the image at full resolution.
pub struct Full {
    /// asked for: read, or drawn from
    on: bool,
    detail: Option<Detail>,
    /// the number of the last window read (Source::id)
    serial: u64,
    /// why it was turned off by itself
    note: Option<String>,
    /// where the button was drawn last (the self-test's pointer)
    pub seen: Rect,
}

impl Default for Full {
    fn default() -> Self {
        Full { on: false, detail: None, serial: 0, note: None, seen: Rect::NOTHING }
    }
}

/// A window of the image read at full resolution.
struct Detail {
    /// the series it is of (CubeInfo::id), its image's size and its overview's columns and rows
    series: u64,
    image: [usize; 2],
    base: [u32; 2],
    serial: u64,
    data: Arc<WindowData>,
    /// its dates on the GPU, and which of them
    cube: Option<GpuCube>,
    uploaded: Vec<bool>,
    stats: Option<Stats>,
    job: Option<StatsJob>,
    stats_gen: u64,
    /// the season the times on the GPU were made for (Session::season_applied)
    season: u64,
    /// the block is drawn from it: the crop is in its voxels
    active: bool,
}

impl Drop for Detail {
    fn drop(&mut self) {
        self.data.cancel();
    }
}

impl Detail {
    fn grid(&self) -> Grid {
        let (x, y, w, h) = self.data.rect;
        Grid { window: [x, y, w, h], voxels: [w as u32, h as u32] }
    }

    fn uploaded_all(&self) -> bool {
        self.uploaded.iter().all(|&u| u)
    }
}

/// What the block is drawn from: the series' overview, or a part of the image at full resolution.
#[derive(Clone, Copy)]
pub(super) struct Source<'a> {
    /// 0: the overview; else the window's own number (for what is kept of each)
    pub id: u64,
    pub overview: &'a Arc<Overview>,
    pub cube: Option<&'a GpuCube>,
    pub stats: Option<&'a Stats>,
    pub stats_gen: u64,
    /// the dates on the GPU
    pub uploaded: &'a [bool],
    /// the image's pixels its columns and rows cover: x, y, columns, rows
    pub window: [usize; 4],
}

/// The block's data: the one place that says which of the two.
pub(super) fn source<'a>(s: &'a Session, full: &'a Full) -> Source<'a> {
    match full.detail.as_ref().filter(|d| d.active && d.series == s.info.id) {
        Some(d) => Source {
            id: d.serial,
            overview: &d.data.overview,
            // (made again after the tab was closed: nothing is drawn of half of it)
            cube: d.cube.as_ref().filter(|_| d.uploaded_all()),
            stats: d.stats.as_ref(),
            stats_gen: d.stats_gen,
            uploaded: &d.uploaded,
            window: d.grid().window,
        },
        None => Source {
            id: 0,
            overview: &s.s.overview,
            cube: s.cube.as_ref(),
            stats: s.stats.as_ref(),
            stats_gen: s.stats_gen,
            uploaded: &s.uploaded,
            window: [0, 0, s.info.width, s.info.height],
        },
    }
}

/// The most pixels a window of `dates` dates may have, `bytes` a value on the GPU, with `budget` bytes for the
/// overview.
fn most_pixels(dates: usize, bytes: usize, budget: i64) -> u64 {
    budget.clamp(0, MOST_BYTES) as u64 / (dates.max(1) as u64 * bytes as u64 + STATS_BYTES)
}

/// Why a window of `w` x `h` pixels cannot be read: over `most` pixels, or `side` on a side. `noun`: dates or
/// bands.
fn too_large([w, h]: [usize; 2], most: u64, side: usize, noun: &str) -> Option<String> {
    (w as u64 * h as u64 > most || w > side || h > side).then(|| {
        let n = ((most as f64).sqrt().floor() as usize).min(side);
        format!("Crop a smaller area: at most about {n} x {n} pixels with this many {noun}")
    })
}

/// The crop, where its columns and rows are not the whole of `voxels`.
fn ground_crop(crop: Option<Crop>, voxels: [u32; 2]) -> Option<Crop> {
    let c = crop?.clamped([voxels[0], voxels[1], u32::MAX]);
    (c.lo[0] > 0 || c.lo[1] > 0 || c.hi[0] < voxels[0] || c.hi[1] < voxels[1]).then_some(c)
}

/// The series' overview's columns and rows.
fn overview_voxels(s: &Session) -> [u32; 2] {
    [s.s.overview.w as u32, s.s.overview.h as u32]
}

impl State {
    pub(super) fn cube_source(&self) -> Option<Source<'_>> {
        Some(source(self.session.as_ref()?, &self.cube_full))
    }

    /// Why the window (x0, y0, x1, y1) of the image cannot be read at full resolution; None: it can.
    fn cube_full_why_not(&self, [x0, y0, x1, y1]: [i64; 4]) -> Option<String> {
        let s = self.session.as_ref()?;
        let ov = &s.s.overview;
        if ov.w == s.info.width && ov.h == s.info.height {
            return Some("The block is at full resolution already".to_string());
        }
        let bytes = if janus_session::values_are_raw_bytes(&s.info) { 2 } else { 4 };
        let limits = self.render_state.device.limits();
        // (also the statistics' 16 bytes a pixel in one buffer)
        let most = most_pixels(s.info.t(), bytes, s.s.overview_budget_bytes()).min(limits.max_buffer_size / 16);
        let side = limits.max_texture_dimension_2d as usize;
        too_large([(x1 - x0).max(0) as usize, (y1 - y0).max(0) as usize], most, side, s.info.steps_noun())
    }

    /// "Full resolution", among the crop's controls: a toggle, and what is being read. `window`: the crop's pixels
    /// (x0, y0, x1, y1).
    pub(super) fn cube_full_controls(&mut self, ui: &mut egui::Ui, window: [i64; 4]) {
        let what = self.session.as_ref().map_or("date", |s| if s.info.stack { "band" } else { "date" });
        let mut on = self.cube_full.on;
        let why = if on { None } else { self.cube_full_why_not(window) };
        let button = ui
            .add_enabled_ui(why.is_none(), |ui| ui.toggle_value(&mut on, "Full resolution"))
            .inner
            .on_hover_text(format!(
                "The cropped area read from the files at full resolution, every {what}: a voxel a pixel"
            ))
            .on_disabled_hover_text(why.unwrap_or_default());
        self.cube_full.seen = button.rect;
        if button.changed() {
            self.cube_full.note = None;
            if on {
                self.cube_full.on = true;
            } else {
                self.cube_full_off();
            }
            ui.ctx().request_repaint();
        }
        if let Some(note) = &self.cube_full.note {
            ui.weak(note);
        }
        let Some(s) = self.session.as_ref().filter(|_| self.cube_full.on) else { return };
        match &self.cube_full.detail {
            Some(d) if !d.active => {
                let (done, n) = d.data.progress();
                if done < n {
                    ui.weak(format!("Reading {done} of {n} {}", s.info.steps_noun()));
                } else {
                    ui.weak("Preparing...");
                }
            }
            None if s.s.defer_random_reads() => {
                ui.weak("Reading after the overview");
            }
            _ => {}
        }
    }

    pub(super) fn cube_full_on(&self) -> bool {
        self.cube_full.on
    }

    /// Turned off: the read stopped, the window's texture let go, the crop the same columns and rows of the
    /// overview (its dates as they are).
    pub(super) fn cube_full_off(&mut self) {
        self.cube_full.on = false;
        let Some(d) = self.cube_full.detail.take() else { return };
        if !d.active {
            return;
        }
        let grid = d.grid();
        let all = [grid.voxels[0], grid.voxels[1], u32::MAX];
        let crop = self.cube_view.place.crop.unwrap_or(Crop::whole(all)).clamped(all);
        let pixels = grid.pixels_of(&crop).map(|v| v.max(0) as usize);
        let back = Grid::whole(d.image[0], d.image[1], d.base).crop_of(pixels, crop);
        self.cube_view.place.replaced(Some(back));
        self.cube_view.forget_area();
    }

    /// --analysis cube:...,full, and what the window needs each frame while the tab is shown: read, sent to the
    /// GPU, its statistics, and then taken by the block.
    pub(super) fn cube_full_pump(&mut self, ctx: &egui::Context) {
        self.cube_full_of_series();
        if self.cube_view.wants_full {
            self.cube_full_asked();
        }
        if !self.cube_full.on {
            return;
        }
        let Some(s) = &self.session else { return };
        // (until the block takes the window, the crop's ground says which it is)
        if self.cube_full.detail.as_ref().is_none_or(|d| !d.active) {
            let base = overview_voxels(s);
            let dragging = self.cube_view.place.dragging();
            let Some(crop) = ground_crop(self.cube_view.place.crop, base) else {
                // (the whole again)
                if !dragging {
                    (self.cube_full.on, self.cube_full.detail) = (false, None);
                }
                return;
            };
            let pixels = Grid::whole(s.info.width, s.info.height, base).pixels_of(&crop);
            let [x0, y0, x1, y1] = pixels.map(|v| v.max(0) as usize);
            let rect = (x0, y0, x1 - x0, y1 - y0);
            if !dragging && self.cube_full.detail.as_ref().is_some_and(|d| d.data.rect != rect) {
                self.cube_full.detail = None;
            }
            if self.cube_full.detail.is_none() {
                if dragging {
                    return;
                }
                if self.cube_full_why_not(pixels).is_some() {
                    self.cube_full.on = false;
                    return;
                }
                if s.s.defer_random_reads() {
                    return;
                }
                self.cube_full.serial += 1;
                self.cube_full.detail = Some(Detail {
                    series: s.info.id,
                    image: [s.info.width, s.info.height],
                    base,
                    serial: self.cube_full.serial,
                    data: s.s.start_window(rect),
                    cube: None,
                    uploaded: vec![false; s.info.t()],
                    stats: None,
                    job: None,
                    stats_gen: 0,
                    season: 0,
                    active: false,
                });
            }
        }
        self.cube_full_advance(ctx);
    }

    /// The window of another series, or of none: let go, the crop given back.
    fn cube_full_of_series(&mut self) {
        let now = self.session.as_ref().map(|s| s.info.id);
        if self.cube_full.detail.as_ref().is_some_and(|d| Some(d.series) != now) {
            self.cube_full_off();
        }
        if now.is_none() {
            self.cube_full.on = false;
        }
    }

    /// --analysis cube:...,full: turned on once the crop is there.
    fn cube_full_asked(&mut self) {
        let Some(s) = &self.session else { return };
        let base = overview_voxels(s);
        let Some(crop) = ground_crop(self.cube_view.place.crop, base) else {
            // (crop=roi is applied when the block is drawn)
            if !self.cube_view.place.wants_roi || self.series.roi_rect.is_none() {
                eprintln!("cube: full resolution needs a crop of the columns and rows");
                self.cube_view.wants_full = false;
            }
            return;
        };
        let pixels = Grid::whole(s.info.width, s.info.height, base).pixels_of(&crop);
        self.cube_view.wants_full = false;
        match self.cube_full_why_not(pixels) {
            Some(why) => eprintln!("cube: no full resolution: {why}"),
            None => self.cube_full.on = true,
        }
    }

    /// The window's next step: its dates to the GPU once read, the statistics, and then the block takes it.
    fn cube_full_advance(&mut self, ctx: &egui::Context) {
        let Some(s) = &self.session else { return };
        let Some(d) = self.cube_full.detail.as_mut() else { return };
        if !d.data.complete() {
            // (the progress beside the button)
            ctx.request_repaint_after(Duration::from_millis(100));
            return;
        }
        let ov = d.data.overview.clone();
        if ov.failed() > 0 {
            let note = format!("Could not read {} of the {}", ov.failed(), s.info.steps_noun());
            eprintln!("cube: {note}");
            self.cube_full_off();
            self.cube_full.note = Some(note);
            return;
        }
        let Some(gpu) = self.gpu.as_ref() else { return };
        let season = self.display.season;
        let times = || season.times(&s.info, &s.s.times_years);
        if d.cube.is_none() {
            // (16-bit floats as the series' overview: session.rs)
            let half = janus_session::values_are_raw_bytes(&s.info)
                && (0..ov.t).all(|t| ov.layer(t).is_some_and(janus_gpu::fits_half));
            d.cube = Some(gpu.create_cube_with(ov.w as u32, ov.h as u32, ov.t as u32, &times(), half));
            d.uploaded.fill(false);
            (d.stats, d.job, d.season) = (None, None, s.season_applied);
        }
        let Some(cube) = d.cube.as_mut() else { return };
        if d.season != s.season_applied {
            cube.set_times(&times());
            (d.stats, d.job, d.season) = (None, None, s.season_applied);
        }
        let mut sent = 0;
        for (t, uploaded) in d.uploaded.iter_mut().enumerate().take(ov.t) {
            if !*uploaded
                && sent < FRAME_BYTES
                && let Some(layer) = ov.layer(t)
            {
                cube.upload_layer(t as u32, layer);
                *uploaded = true;
                sent += layer.len() * 4;
            }
        }
        if !d.uploaded.iter().all(|&u| u) {
            ctx.request_repaint();
            return;
        }
        let several = s.info.t() >= 2;
        if several && d.stats.is_none() && d.job.is_none() {
            let c = ctx.clone();
            d.job = Some(gpu.compute_stats_async(cube, move || c.request_repaint()));
        }
        if let Some(stats) = d.job.as_ref().and_then(StatsJob::poll) {
            d.job = None;
            if stats.is_none() {
                let note = "Could not compute the statistics of the area".to_string();
                eprintln!("cube: {note}");
                self.cube_full_off();
                self.cube_full.note = Some(note);
                return;
            }
            d.stats = stats;
            d.stats_gen += 1;
            ctx.request_repaint();
        }
        if d.active || (several && d.stats.is_none()) {
            return;
        }
        d.active = true;
        if self.opts.scripted() || self.opts.screenshot.is_some() {
            let (_, _, w, h) = d.data.rect;
            let ms = d.data.ms().unwrap_or_default();
            eprintln!("cube: full resolution, {w} x {h} x {}, read in {ms:.0} ms", ov.t);
        }
        // the ground of the crop is now the whole window; its dates stay
        let voxels = d.grid().voxels;
        let place = &mut self.cube_view.place;
        let crop = place.crop.map(|c| Crop { lo: [0, 0, c.lo[2]], hi: [voxels[0], voxels[1], c.hi[2]] });
        place.replaced(crop);
        self.cube_view.forget_area();
        ctx.request_repaint();
    }

    /// The tab closed: the read stopped, the texture let go; a window read whole stays in memory.
    pub(super) fn cube_full_rest(&mut self) {
        self.cube_full_of_series();
        let Some(d) = self.cube_full.detail.as_mut() else { return };
        if !d.data.complete() {
            // (read again when the tab is back)
            self.cube_full.detail = None;
            return;
        }
        (d.cube, d.stats, d.job) = (None, None, None);
        d.uploaded.fill(false);
    }

    /// Whether what was asked for is what the block is drawn from (--screenshot waits).
    pub(super) fn cube_full_settled(&self) -> bool {
        if self.cube_view.wants_full {
            return false;
        }
        let drawn = |d: &Detail| d.active && d.uploaded_all() && d.job.is_none();
        !self.cube_full.on || self.cube_full.detail.as_ref().is_some_and(drawn)
    }

    /// For the self-test: the window the block is drawn from (x, y, w, h), once it is.
    pub(crate) fn cube_test_window(&self) -> Option<(usize, usize, usize, usize)> {
        self.cube_full.detail.as_ref().filter(|d| d.active).map(|d| d.data.rect)
    }

    /// For the self-test: a window asked for and its read begun in this same frame.
    pub(crate) fn cube_test_read(&mut self, crop: Crop, ctx: &egui::Context) -> bool {
        self.cube_view.place.replaced(Some(crop));
        self.cube_view.wants_full = true;
        self.pump_cube(ctx);
        self.cube_full.detail.as_ref().is_some_and(|d| !d.active)
    }

    /// For the self-test: the most dates with a value a pixel of the block has, by its statistics.
    pub(crate) fn cube_test_counted(&self) -> Option<f32> {
        let stats = self.cube_source()?.stats?;
        Some(stats.s0.iter().map(|p| p[3]).fold(0.0, f32::max))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_largest_window() {
        // 100 dates of 4 bytes and the statistics: 256 MB at most, or the overview's setting where less
        assert_eq!(most_pixels(100, 4, 1 << 30), (256 << 20) / 452);
        assert_eq!(most_pixels(100, 4, 64 << 20), (64 << 20) / 452);
        assert_eq!(most_pixels(100, 2, 64 << 20), (64 << 20) / 252);
        // few dates: the statistics are most of it
        assert_eq!(most_pixels(2, 4, 1 << 30), (256 << 20) / 60);
        let most = most_pixels(100, 4, 64 << 20);
        assert_eq!(too_large([385, 385], most, 16384, "dates"), None);
        assert_eq!(too_large([1000, 148], most, 16384, "dates"), None);
        let why = too_large([386, 386], most, 16384, "dates").unwrap();
        assert_eq!(why, "Crop a smaller area: at most about 385 x 385 pixels with this many dates");
        // a line past the side of a texture
        assert!(too_large([20000, 1], 1 << 30, 16384, "bands").unwrap().contains("16384 x 16384"));
    }

    #[test]
    fn a_ground_crop_is_of_columns_or_rows() {
        assert_eq!(ground_crop(None, [10, 8]), None);
        let c = Crop { lo: [0, 0, 2], hi: [10, 8, 5] };
        assert_eq!(ground_crop(Some(c), [10, 8]), None);
        // (ends past the data: the command line's)
        assert_eq!(ground_crop(Some(Crop { hi: [90, 90, u32::MAX], ..c }), [10, 8]), None);
        let c = Crop { lo: [0, 1, 2], hi: [10, 8, 5] };
        assert_eq!(ground_crop(Some(c), [10, 8]), Some(c));
    }
}
