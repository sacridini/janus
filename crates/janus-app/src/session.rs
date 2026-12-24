//! The open series in the interface: janus-session's Session, plus what the GPU has of it (the dates sent, the
//! statistics) and the exact series read for the cursor and the pins.

use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use janus_cube::CubeInfo;
use janus_gpu::{Gpu, GpuCube, GpuTexture, Stats, StatsJob};
use janus_session::TileManager;
use janus_session::{SeriesResult, SessionSettings};

/// A series being opened: the files' metadata are read off the interface's thread (the first frame never waits
/// for them).
pub struct Opening {
    pub inputs: Vec<String>,
    /// added as a layer (else the open layers are closed)
    pub add: bool,
    /// the layer whose session it replaces (the same files with another band selection)
    pub replace: Option<usize>,
    /// the name of the layer it adds (None: from its files)
    pub name: Option<String>,
    /// what the layer is given once open (a split's or a detach's group and colours)
    pub after: crate::split::AfterOpen,
    /// kept in File > Open recent once it is open (what the user opened, not what a tool made)
    pub recent: bool,
    pub started: Instant,
    rx: Receiver<crate::open::OpenResult>,
}

impl Opening {
    pub fn start(inputs: Vec<String>, add: bool, ctx: &egui::Context) -> Self {
        Self::start_with(inputs, add, janus_cube::BandSelection::default(), ctx)
    }

    /// With a band selection (the shown band, a normalized difference, a quality band).
    pub fn start_with(inputs: Vec<String>, add: bool, sel: janus_cube::BandSelection, ctx: &egui::Context) -> Self {
        let (tx, rx) = channel();
        let (i, ctx) = (inputs.clone(), ctx.clone());
        janus_gdal::thread::Builder::new()
            .name("open".into())
            .spawn(move || {
                let _ = tx.send(crate::open::open(i, &sel));
                ctx.request_repaint();
            })
            .expect("thread");
        Opening {
            inputs,
            add,
            replace: None,
            name: None,
            after: Default::default(),
            recent: false,
            started: Instant::now(),
            rx,
        }
    }

    pub fn poll(&self) -> Option<crate::open::OpenResult> {
        self.rx.try_recv().ok()
    }
}

pub struct Session {
    pub s: janus_session::Session,
    pub info: Arc<CubeInfo>,
    /// the overview on the GPU (made at the first frame with the GPU)
    pub cube: Option<GpuCube>,
    /// detail tiles at full resolution or intermediate levels, when the zoom goes past the overview's
    pub tiles: TileManager<GpuTexture>,
    /// the dates the GPU has
    pub uploaded: Vec<bool>,
    pub stats: Option<Stats>,
    /// each date's time in years since the first (the series' trends)
    pub years: Vec<f64>,
    /// statistics computed so far (a season computes them again)
    pub stats_gen: u64,
    /// the season the dates' times on the GPU were made for (0: none applied yet)
    pub season_applied: u64,
    stats_job: Option<StatsJob>,
    pub opened: Instant,
    /// from opening the files to the overview complete and its statistics computed (ms)
    pub ready_ms: Option<f64>,
    pub open_ms: f64,
    /// the exact series read, newest last (the cursor's and the pins')
    series: Mutex<Vec<SeriesResult>>,
}

impl Session {
    pub fn new(info: CubeInfo, opening: &Opening, settings: &SessionSettings, ctx: &egui::Context) -> Self {
        let info = Arc::new(info);
        let c = ctx.clone();
        let s = janus_session::Session::new(info.clone(), settings, Arc::new(move || c.request_repaint()));
        let tiles =
            TileManager::new(info.clone(), s.overview.factor, settings.tile_budget_bytes, Some(s.full_res.clone()));
        let years = (0..info.t()).map(|t| info.years_from_start(t)).collect();
        Session {
            years,
            cube: None,
            tiles,
            uploaded: vec![false; info.t()],
            info,
            s,
            stats: None,
            stats_gen: 0,
            season_applied: 0,
            stats_job: None,
            opened: opening.started,
            ready_ms: None,
            open_ms: opening.started.elapsed().as_secs_f64() * 1000.0,
            series: Mutex::new(Vec::new()),
        }
    }

    /// Sends the dates read since the last frame to the GPU, computes the statistics once all are there, and
    /// collects the exact series read. Returns whether the map changed.
    pub fn pump(&mut self, gpu: &mut Gpu, ctx: &egui::Context) -> bool {
        let ov = self.s.overview.clone();
        let ready = ov.take_ready();
        // the cube is made once the first date is at hand: an 8-bit file's values are exact as 16-bit floats, half
        // the GPU memory, if what the first date holds is
        if self.cube.is_none() && (!ready.is_empty() || ov.complete()) {
            let first = ready.first().and_then(|&t| ov.layer(t));
            let half = janus_session::values_are_raw_bytes(&self.info) && first.is_some_and(janus_gpu::fits_half);
            self.tiles.set_half(half);
            self.cube = Some(gpu.create_cube_with(ov.w as u32, ov.h as u32, ov.t as u32, &self.s.times_years, half));
        }
        // a later date that is not (a file of another type among the dates): the cube made again in 32-bit floats,
        // the dates already sent sent again from the overview, the tiles read again
        let narrow = self.cube.as_ref().is_some_and(|c| c.is_half());
        if narrow && ready.iter().any(|&t| ov.layer(t).is_some_and(|l| !janus_gpu::fits_half(l))) {
            let mut cube = gpu.create_cube_with(ov.w as u32, ov.h as u32, ov.t as u32, &self.s.times_years, false);
            for t in (0..self.uploaded.len()).filter(|&t| self.uploaded[t]) {
                if let Some(layer) = ov.layer(t) {
                    cube.upload_layer(t as u32, layer);
                }
            }
            self.cube = Some(cube);
            self.tiles.set_half(false);
            self.tiles.clear();
            (self.stats, self.stats_job) = (None, None);
        }
        if let Some(cube) = self.cube.as_mut() {
            for &t in &ready {
                if let Some(layer) = ov.layer(t) {
                    cube.upload_layer(t as u32, layer);
                    self.uploaded[t] = true;
                }
            }
        }
        let mut changed = !ready.is_empty();
        // every date on the GPU, not just read: the last one can complete after take_ready above, and statistics
        // of a cube with a date missing (zeros) would stay
        let all_up = ov.complete() && self.uploaded.iter().all(|&u| u);
        if self.info.t() < 2 {
            // a single date: no statistics over time, ready once on the GPU
            if all_up && self.ready_ms.is_none() {
                self.ready_ms = Some(self.opened.elapsed().as_secs_f64() * 1000.0);
            }
        } else if self.stats.is_none()
            && self.stats_job.is_none()
            && all_up
            && let Some(cube) = &self.cube
        {
            let c = ctx.clone();
            self.stats_job = Some(gpu.compute_stats_async(cube, move || c.request_repaint()));
        }
        // the tiles read since the last frame, to the GPU (16 at most per frame, as the C++)
        self.tiles.tick();
        let half = self.cube.as_ref().is_some_and(|c| c.is_half());
        if self.tiles.upload_ready(16, |d| {
            if half {
                gpu.create_tile_half(d.w as u32, d.h as u32, &d.data)
            } else {
                gpu.create_tile(d.w as u32, d.h as u32, &d.data)
            }
        }) {
            changed = true;
        }
        if let Some(job) = &self.stats_job
            && let Some(stats) = job.poll()
        {
            self.stats = stats;
            self.stats_job = None;
            self.stats_gen += 1;
            self.ready_ms = Some(self.opened.elapsed().as_secs_f64() * 1000.0);
            changed = true;
        }
        self.collect_series();
        changed
    }

    /// The overview complete and, with two dates or more, its statistics over time computed.
    pub fn loaded(&self) -> bool {
        self.s.overview.complete() && (self.info.t() < 2 || self.stats.is_some())
    }

    /// The exact series read since the last call, kept for the cursor and the pins.
    pub fn collect_series(&self) {
        let new = self.s.take_series();
        if !new.is_empty() {
            let mut all = self.series.lock().unwrap();
            all.extend(new);
            // the pins' and the last few cursor positions'
            let excess = all.len().saturating_sub(256);
            all.drain(..excess);
        }
    }

    /// The dates' times on the GPU changed (a season: NaN outside it): the statistics are computed again (a
    /// computation under way is dropped).
    pub fn recompute_stats(&mut self, times: &[f32]) {
        if let Some(cube) = &self.cube {
            cube.set_times(times);
        }
        self.stats = None;
        self.stats_job = None;
    }

    /// Asks for the exact series of the cursor's source pixel, the mean of a window x window neighbourhood above 1
    /// (an older request not yet read is dropped).
    pub fn request_hover(&self, x: usize, y: usize, window: usize) {
        self.s.request_series(x, y, window, true);
    }

    pub fn request_pin(&self, x: usize, y: usize, window: usize) {
        self.s.request_series(x, y, window, false);
    }

    /// The exact series of a source pixel read with this window, if read.
    pub fn exact(&self, x: usize, y: usize, window: usize) -> Option<SeriesResult> {
        self.series.lock().unwrap().iter().rev().find(|r| r.x == x && r.y == y && r.window == window).cloned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An exact series is found by its pixel and its window: a pixel's is never taken for its neighbourhood's mean.
    #[test]
    fn exact_does_not_mix_windows() {
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("janus-exact-window-{stamp}"));
        std::fs::create_dir_all(&dir).unwrap();
        let drv = gdal::DriverManager::get_driver_by_name("GTiff").unwrap();
        for k in 0..2 {
            let d = drv.create_with_band_type::<f32, _>(dir.join(format!("2020-0{}-15.tif", k + 1)), 5, 5, 1).unwrap();
            let v: Vec<f32> = (0..25).map(|i| (k * 100 + i) as f32).collect();
            d.rasterband(1).unwrap().write((0, 0), (5, 5), &mut gdal::raster::Buffer::new((5, 5), v)).unwrap();
        }
        let info = janus_cube::open_cube(&[dir.to_string_lossy().into_owned()], &Default::default()).unwrap();
        let settings = SessionSettings { cache_dir: dir.join("cache"), ..Default::default() };
        let ctx = egui::Context::default();
        let opening = Opening::start(vec![], false, &ctx);
        let s = Session::new(info, &opening, &settings, &ctx);
        let wait = |window: usize| {
            let start = Instant::now();
            loop {
                s.collect_series();
                if let Some(r) = s.exact(1, 1, window) {
                    return r.values;
                }
                assert!(start.elapsed().as_secs() < 60, "the series never read");
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        };
        s.request_pin(1, 1, 1);
        assert_eq!(wait(1), [6.0, 106.0]);
        assert!(s.exact(1, 1, 3).is_none());
        // 5 x 5 around (1, 1), clipped: columns and rows 0 to 3
        s.request_pin(1, 1, 5);
        assert_eq!(wait(5), [9.0, 109.0]);
        assert_eq!(wait(1), [6.0, 106.0]);
        drop(s);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
