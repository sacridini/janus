//! One open series and its background work (src/session.cpp): the overview, the full-resolution cache, the two
//! job pools (bg: the overview and cache builds; fg: what the user waits for, series, ROI and tiles), exact
//! series where the cursor's newest request wins, and an ROI's statistics date by date.

pub mod hdd;
pub mod tiles;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Instant;

use janus_cache::blocks::{BlockSampling, readers_for, usable_ram};
use janus_cache::{FullResCache, JobPool, Overview, OverviewOptions};
use janus_cube::stats::{SampleStats, sample_stats};
use janus_cube::{CubeInfo, CubeReader, with_thread_reader};

pub use tiles::{TileManager, ViewRect};

/// Whether the values the series' reader gives are the raw integers of an 8-bit file, exact as 16-bit floats (every
/// integer to 2048 is; nodata is NaN): a Byte or Int8 file, no scale or offset on any band, and nothing computed
/// from the bands (a normalized difference, an expression, Zeit's compact embeddings decoded to floats). The quality
/// band only turns values into NaN. Overviews and tiles are read nearest, so they stay integers. `data_type` is the
/// first file's: the caller still checks the first values it holds (`janus_gpu::fits_half`).
pub fn values_are_raw_bytes(info: &CubeInfo) -> bool {
    matches!(info.data_type.as_str(), "Byte" | "Int8")
        && info.encoding.is_none()
        && info.expr.is_none()
        && info.sel.expr.is_none()
        && info.sel.nd_band <= 0
        && info.layers.iter().all(|l| l.meta.scale == 1.0 && l.meta.offset == 0.0)
}

pub fn logical_cores() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// Every logical core but 2 (at least 1).
pub fn default_processing_threads() -> usize {
    logical_cores().saturating_sub(2).max(1)
}

/// Full-resolution cache: built for every series, for series on an HDD only, or never (then on demand:
/// Session::build_full_res).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FullResMode {
    Off,
    Hdd,
    All,
}

#[derive(Clone, Debug)]
pub struct SessionSettings {
    pub overview_budget_bytes: i64,
    pub tile_budget_bytes: usize,
    pub cache_dir: PathBuf,
    pub max_texture: usize,
    /// background readers (--threads); 0 = automatic (HDD: 1, SSD: the processing threads, at most 12)
    pub io_threads: usize,
    /// CPU threads Janus may use (Settings); 0 = every logical core but 2
    pub threads: usize,
    pub full_res: FullResMode,
    /// the disk cache budget (bytes, 0 = automatic)
    pub cache_budget: u64,
}

impl Default for SessionSettings {
    fn default() -> Self {
        SessionSettings {
            overview_budget_bytes: 1024 << 20,
            tile_budget_bytes: 384 << 20,
            cache_dir: janus_cache::overview::default_cache_dir(),
            max_texture: 16384,
            io_threads: 0,
            threads: 0,
            full_res: FullResMode::Hdd,
            cache_budget: 0,
        }
    }
}

impl SessionSettings {
    pub fn processing_threads(&self) -> usize {
        if self.threads > 0 { self.threads.min(logical_cores()) } else { default_processing_threads() }
    }

    /// Spinning HDD: 1 sequential reader, whatever the processing threads (measured cold, LZW 1-row strips: 1
    /// thread 1.2-1.4 s per date, close to the physical floor; 2 threads 5.0 s, the head jumping between files).
    fn bg_threads(&self, rotational: bool) -> usize {
        if self.io_threads > 0 {
            self.io_threads
        } else if rotational {
            1
        } else {
            self.processing_threads().min(12)
        }
    }

    fn fg_threads(&self, rotational: bool) -> usize {
        if rotational { 1 } else { self.processing_threads().min(4) }
    }

    /// Full-resolution cache on an HDD: one thread streams the file, these decode and compress.
    fn decode_threads(&self, rotational: bool) -> usize {
        if rotational { (self.processing_threads() / 2).clamp(1, 4) } else { 1 }
    }
}

/// A series' background workers: no more than its dates (a date is a job: a map of one date opened as a layer of
/// its own needs one, not the 12 that idled in each of 41 such layers).
fn bg_workers(s: &SessionSettings, rotational: bool, info: &CubeInfo) -> usize {
    s.bg_threads(rotational).min(info.t().max(1))
}

/// The background readers of every open series together (overviews, full-resolution caches): as many at once as
/// one series has, however many series are open; one gate for the files on HDDs (a sequential reader: two series
/// read at once made the head jump between their files), one for the rest.
fn bg_gate(rotational: bool) -> &'static Arc<janus_cache::pool::Gate> {
    static GATES: OnceLock<[Arc<janus_cache::pool::Gate>; 2]> = OnceLock::new();
    &GATES.get_or_init(|| [janus_cache::pool::Gate::new(1), janus_cache::pool::Gate::new(1)])[usize::from(rotational)]
}

/// The pixels of the `window` x `window` neighbourhood (side odd; 0 or 1: the pixel alone) of (x, y), clipped at
/// the edges of a width x height image: (x0, y0, w, h).
pub fn window_rect(x: usize, y: usize, window: usize, width: usize, height: usize) -> (usize, usize, usize, usize) {
    let r = window / 2;
    let (x0, y0) = (x.saturating_sub(r), y.saturating_sub(r));
    let (x1, y1) = ((x + r + 1).min(width), (y + r + 1).min(height));
    (x0, y0, x1.saturating_sub(x0).max(1), y1.saturating_sub(y0).max(1))
}

/// The mean of the valid values (NaN left out; NaN without any). `power_db`: the values are a power in decibels
/// (CubeInfo::power_db), averaged as linear power and converted back.
pub fn window_mean(values: &[f32], power_db: bool) -> f32 {
    let valid = values.iter().filter(|v| !v.is_nan()).map(|&v| f64::from(v));
    if power_db {
        return janus_cube::stats::power_mean_db(valid) as f32;
    }
    let (s, n) = valid.fold((0.0, 0usize), |(s, n), v| (s + v, n + 1));
    if n == 0 { f32::NAN } else { (s / n as f64) as f32 }
}

/// The pixels an ROI of a width x height image reads: its rectangle clipped to the image ([x0, x1) x [y0, y1)), the
/// size read (subsampled above 4 Mpx per date) and the pixels `mask_of` keeps (empty: all of them).
pub struct RoiGrid {
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
    pub bw: usize,
    pub bh: usize,
    pub sampled: bool,
    pub mask: Vec<bool>,
}

pub fn roi_grid(
    width: usize,
    height: usize,
    (x0, y0, x1, y1): (usize, usize, usize, usize),
    mask_of: Option<MaskOf<'_>>,
) -> RoiGrid {
    let rx0 = x0.min(x1).min(width - 1);
    let ry0 = y0.min(y1).min(height - 1);
    let rx1 = x0.max(x1).clamp(rx0 + 1, width);
    let ry1 = y0.max(y1).clamp(ry0 + 1, height);
    let (w, h) = (rx1 - rx0, ry1 - ry0);
    let s = (4.0e6 / (w as f64 * h as f64)).sqrt().min(1.0);
    let (bw, bh) = (((w as f64 * s) as usize).max(1), ((h as f64 * s) as usize).max(1));
    let mask = mask_of.map(|f| f(rx0, ry0, w, h, bw, bh)).unwrap_or_default();
    RoiGrid { x0: rx0, y0: ry0, x1: rx1, y1: ry1, bw, bh, sampled: s < 1.0, mask }
}

/// An exact series (full resolution) of a source pixel, or of the mean of its neighbourhood.
#[derive(Clone, Debug)]
pub struct SeriesResult {
    pub id: u64,
    pub x: usize,
    pub y: usize,
    /// the side of the neighbourhood averaged (1: the pixel alone)
    pub window: usize,
    pub values: Vec<f32>,
    /// dates read from the full-resolution cache
    pub cached: usize,
    pub ms: f64,
}

/// A window of the source at full resolution, every date (the 3D cube's): an Overview in memory of the window,
/// its dates filled as they are read. Dropping the session cancels it.
pub struct WindowData {
    /// source pixels (x, y, w, h)
    pub rect: (usize, usize, usize, usize),
    pub overview: Arc<Overview>,
    cancel: AtomicBool,
}

impl WindowData {
    /// The dates read and their number (block by block, the share of the blocks in dates).
    pub fn progress(&self) -> (usize, usize) {
        let t = self.overview.t;
        match self.overview.blocks_progress() {
            Some((done, n)) => (done * t / n.max(1), t),
            None => (self.overview.layers_done(), t),
        }
    }

    /// Every date read, or failed (Overview::failed).
    pub fn complete(&self) -> bool {
        self.overview.complete()
    }

    /// The time from the request to the last date (ms), once complete.
    pub fn ms(&self) -> Option<f64> {
        self.overview.build_seconds().map(|s| s * 1000.0)
    }

    /// The dates not yet read are left out (a date under way is cut short).
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.overview.abandon();
    }
}

/// The pixels an ROI keeps: (x0, y0, w, h) of the rectangle in source pixels and (bw, bh) read give a bw × bh
/// mask (a polygon's pixel centres inside).
pub type MaskOf<'a> = &'a dyn Fn(usize, usize, usize, usize, usize, usize) -> Vec<bool>;

/// Statistics of an ROI, date by date (computed in parallel): a rectangle, or the pixels of its bounding box a
/// mask keeps (a polygon's).
pub struct RoiData {
    /// source pixels, [x0, x1)
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
    /// the size read (subsampled above 4 Mpx per date)
    pub bw: usize,
    pub bh: usize,
    pub sampled: bool,
    /// bw × bh, false = left out; empty: the whole rectangle
    pub mask: Vec<bool>,
    pub per_t: Vec<OnceLock<SampleStats>>,
    pub done: AtomicUsize,
    pub cancel: AtomicBool,
    started: Instant,
    ms: Mutex<Option<f64>>,
    pub cached_dates: AtomicUsize,
}

impl RoiData {
    pub fn complete(&self) -> bool {
        self.done.load(Ordering::Acquire) == self.per_t.len()
    }

    /// The time from the request to the last date (ms), once complete.
    pub fn ms(&self) -> Option<f64> {
        *self.ms.lock().unwrap()
    }
}

#[derive(Default)]
struct SeriesState {
    results: Mutex<Vec<SeriesResult>>,
    next_id: AtomicU64,
    latest_hover: AtomicU64,
}

pub struct Session {
    // the pools first: dropped first, their workers joined before the rest goes (fg, then bg, as the C++)
    fg: JobPool,
    bg: JobPool,
    pub info: Arc<CubeInfo>,
    pub overview: Arc<Overview>,
    pub full_res: Arc<FullResCache>,
    /// the dates in decimal years from the first (the statistics' x)
    pub times_years: Vec<f32>,
    pub rotational: bool,
    pub opened: Instant,
    settings: Mutex<SessionSettings>,
    series: Arc<SeriesState>,
    /// a pixel-interleaved file's exact series all read by one reader: the block a series decompressed serves the
    /// next places in it (the cursor moving), not only when the pool gives the read to the same thread
    series_reader: Option<Arc<Mutex<CubeReader>>>,
    /// the windows being read (start_window), cancelled with the session
    windows: Mutex<Vec<Weak<WindowData>>>,
}

impl Session {
    /// Opens a series: the full-resolution cache first (on an HDD the overview pass builds both in the same read
    /// of each date), then the overview, then the dates the overview pass does not read. `wake` is called when
    /// background work produced something.
    pub fn new(info: Arc<CubeInfo>, s: &SessionSettings, wake: Arc<dyn Fn() + Send + Sync>) -> Self {
        // network reads gain from parallel requests: never an HDD
        let rotational = hdd::is_on_rotational_disk(std::path::Path::new(&info.layers[0].path));
        let w = wake.clone();
        let gate = bg_gate(rotational);
        gate.set_limit(s.bg_threads(rotational));
        let bg =
            JobPool::gated(bg_workers(s, rotational, &info), "bg", Some(Box::new(move || w())), Some(gate.clone()));
        let w = wake.clone();
        let fg = JobPool::new(s.fg_threads(rotational), "fg", Some(Box::new(move || w())));
        let full_res = FullResCache::new(info.clone(), s.cache_dir.clone());
        let want_full = s.full_res == FullResMode::All || (s.full_res == FullResMode::Hdd && rotational);
        if want_full {
            full_res.start(s.decode_threads(rotational), s.cache_budget);
        }
        let opts = OverviewOptions {
            budget_bytes: s.overview_budget_bytes,
            max_texture: s.max_texture,
            cache_dir: s.cache_dir.clone(),
            cache_budget: s.cache_budget,
            full_res: Some(full_res.clone()),
        };
        let w = wake.clone();
        let overview = Overview::start(info.clone(), &opts, &bg, move || w());
        if want_full {
            submit_full_res_build(&full_res, &bg);
        }
        let series_reader =
            janus_cube::interleaved_blocks(&info).map(|_| Arc::new(Mutex::new(CubeReader::new(info.clone()))));
        Session {
            fg,
            bg,
            times_years: (0..info.t()).map(|t| info.years_from_start(t) as f32).collect(),
            info,
            overview,
            full_res,
            rotational,
            opened: Instant::now(),
            settings: Mutex::new(s.clone()),
            series: Arc::new(SeriesState::default()),
            series_reader,
            windows: Mutex::new(Vec::new()),
        }
    }

    pub fn bg(&self) -> &JobPool {
        &self.bg
    }

    pub fn fg(&self) -> &JobPool {
        &self.fg
    }

    pub fn busy(&self) -> bool {
        !self.overview.complete() || self.bg.pending() > 0 || self.fg.pending() > 0
    }

    /// HDD with the overview still building: random reads (pins, tiles, ROI) wait, so the read head is not
    /// pulled away from the sequential pass.
    pub fn defer_random_reads(&self) -> bool {
        self.rotational && !self.overview.complete()
    }

    /// The exact series of a source pixel: the dates in the full-resolution cache first, the rest from the
    /// files. `cancellable` (the cursor): dropped if a newer cancellable request arrives before it is read.
    /// `window` above 1: each date is the mean of the pixels of the window x window neighbourhood (window_rect,
    /// window_mean).
    pub fn request_series(&self, x: usize, y: usize, window: usize, cancellable: bool) -> u64 {
        let window = window.max(1);
        let st = &self.series;
        let id = st.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        if cancellable {
            st.latest_hover.store(id, Ordering::Release);
        }
        let (st, info, full) = (st.clone(), self.info.clone(), self.full_res.clone());
        let one = self.series_reader.clone();
        self.fg.submit(0, move || {
            let stale = || cancellable && st.latest_hover.load(Ordering::Acquire) != id;
            if stale() {
                return; // the mouse has already moved on
            }
            let start = Instant::now();
            let t = info.t();
            if window > 1 {
                let rect = window_rect(x, y, window, info.width, info.height);
                if let Some((values, cached)) = window_series(&info, &full, one.as_deref(), rect, &stale) {
                    let ms = start.elapsed().as_secs_f64() * 1000.0;
                    st.results.lock().unwrap().push(SeriesResult { id, x, y, window, values, cached, ms });
                }
                return;
            }
            let mut values = vec![f32::NAN; t];
            let mut got = vec![false; t];
            let cached = full.read_series(x, y, &mut values, &mut got);
            if cached < t {
                let todo: Vec<usize> = (0..t).filter(|&i| !got[i]).collect();
                let gone = if info.network_sources && todo.len() > 1 {
                    // over the network a date is a few round trips: 12 dates at once (a STAC series' pixel of 107
                    // dates, 4.6 s a date one at a time)
                    let (next, gone) = (AtomicUsize::new(0), AtomicBool::new(false));
                    let read: Vec<AtomicU32> = todo.iter().map(|_| AtomicU32::new(f32::NAN.to_bits())).collect();
                    janus_gdal::thread::scope(|sc| {
                        for _ in 0..todo.len().min(12) {
                            sc.spawn(|| {
                                loop {
                                    let k = next.fetch_add(1, Ordering::Relaxed);
                                    if k >= todo.len() || gone.load(Ordering::Relaxed) {
                                        break;
                                    }
                                    if stale() {
                                        gone.store(true, Ordering::Relaxed);
                                        break;
                                    }
                                    let v = with_thread_reader(&info, |r| r.read_pixel(todo[k], x, y));
                                    read[k].store(v.unwrap_or(f32::NAN).to_bits(), Ordering::Relaxed);
                                }
                            });
                        }
                    });
                    for (k, &i) in todo.iter().enumerate() {
                        values[i] = f32::from_bits(read[k].load(Ordering::Relaxed));
                    }
                    gone.into_inner()
                } else {
                    let mut read = |r: &mut CubeReader| {
                        for &i in &todo {
                            if stale() {
                                return true;
                            }
                            values[i] = r.read_pixel(i, x, y).unwrap_or(f32::NAN);
                        }
                        false
                    };
                    match &one {
                        // every band of the pixel decompressed here at once, else through GDAL
                        Some(r) => {
                            let mut r = r.lock().unwrap();
                            if r.sample_pixels(&[(x, y)]) {
                                let mut v = [f32::NAN];
                                for &i in &todo {
                                    values[i] = if r.sampled_values(i, &mut v) { v[0] } else { f32::NAN };
                                }
                                false
                            } else {
                                read(&mut r)
                            }
                        }
                        None => with_thread_reader(&info, read),
                    }
                };
                if gone {
                    return;
                }
            }
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            st.results.lock().unwrap().push(SeriesResult { id, x, y, window, values, cached, ms });
        });
        id
    }

    /// The series read since the last call.
    pub fn take_series(&self) -> Vec<SeriesResult> {
        std::mem::take(&mut *self.series.results.lock().unwrap())
    }

    /// Every date of the window (x, y, w, h) of source pixels, one value a pixel (nodata NaN, radar values as they
    /// are): each from the full-resolution cache, else the file; a pixel-interleaved file block by block. The
    /// window must be inside the image. The caller holds it back while random reads are deferred.
    pub fn start_window(&self, rect: (usize, usize, usize, usize)) -> Arc<WindowData> {
        let (x, y, w, h) = rect;
        let data = Arc::new(WindowData {
            rect: (x, y, w, h),
            overview: Overview::window(self.info.clone(), rect, (w, h)),
            cancel: AtomicBool::new(false),
        });
        let mut windows = self.windows.lock().unwrap();
        windows.retain(|w| w.strong_count() > 0);
        windows.push(Arc::downgrade(&data));
        drop(windows);
        // a file whose blocks hold every band, not in the full-resolution cache: block by block
        if !self.full_res.complete()
            && let Some((block, block_bytes)) = janus_cube::interleaved_blocks(&self.info)
        {
            data.overview.read_blocks(rect, block, block_bytes, &self.fg, 5);
            return data;
        }
        for i in 0..self.info.t() {
            let (data, info, full) = (data.clone(), self.info.clone(), self.full_res.clone());
            // chronological: the oldest date first
            self.fg.submit(5 + i as i32, move || {
                if data.cancel.load(Ordering::Relaxed) {
                    return;
                }
                let mut buf = vec![f32::NAN; w * h];
                let ok = full.read_window(i, rect, &mut buf, (w, h))
                    || with_thread_reader(&info, |r| r.read_window_cancelable(i, rect, &mut buf, (w, h), &data.cancel));
                if !data.cancel.load(Ordering::Relaxed) {
                    data.overview.put_layer(i, ok.then_some(buf));
                }
            });
        }
        data
    }

    /// The memory the overviews of this series may take (bytes; the settings as they are now).
    pub fn overview_budget_bytes(&self) -> i64 {
        self.settings.lock().unwrap().overview_budget_bytes
    }

    /// The statistics of a rectangle of source pixels date by date, oldest first; `mask_of(bw, bh)` gives the
    /// pixels kept (a polygon's; None: the whole rectangle). Above 4 Mpx per date it is read subsampled.
    pub fn start_roi(&self, rect: (usize, usize, usize, usize), mask_of: Option<MaskOf<'_>>) -> Arc<RoiData> {
        let RoiGrid { x0: rx0, y0: ry0, x1: rx1, y1: ry1, bw, bh, sampled, mask } =
            roi_grid(self.info.width, self.info.height, rect, mask_of);
        let t = self.info.t();
        let roi = Arc::new(RoiData {
            x0: rx0,
            y0: ry0,
            x1: rx1,
            y1: ry1,
            bw,
            bh,
            sampled,
            mask,
            per_t: (0..t).map(|_| OnceLock::new()).collect(),
            done: AtomicUsize::new(0),
            cancel: AtomicBool::new(false),
            started: Instant::now(),
            ms: Mutex::new(None),
            cached_dates: AtomicUsize::new(0),
        });
        // a file whose blocks hold every band, not in the full-resolution cache: block by block
        if !self.full_res.complete()
            && let Some((block, block_bytes)) = janus_cube::interleaved_blocks(&self.info)
        {
            self.roi_by_blocks(&roi, block, block_bytes);
            return roi;
        }
        let power_db = self.info.power_db();
        for i in 0..t {
            let (roi, info, full) = (roi.clone(), self.info.clone(), self.full_res.clone());
            // chronological: the oldest date first
            self.fg.submit(5 + i as i32, move || {
                if !roi.cancel.load(Ordering::Relaxed) {
                    let mut buf = vec![0f32; roi.bw * roi.bh];
                    let win = (roi.x0, roi.y0, roi.x1 - roi.x0, roi.y1 - roi.y0);
                    let cached = full.read_window(i, win, &mut buf, (roi.bw, roi.bh));
                    if cached {
                        roi.cached_dates.fetch_add(1, Ordering::Relaxed);
                    }
                    if cached || with_thread_reader(&info, |r| r.read_window(i, win, &mut buf, (roi.bw, roi.bh))) {
                        for (v, &keep) in buf.iter_mut().zip(&roi.mask) {
                            if !keep {
                                *v = f32::NAN;
                            }
                        }
                        let _ = roi.per_t[i].set(sample_stats(&mut buf, power_db));
                    }
                }
                if roi.done.fetch_add(1, Ordering::AcqRel) + 1 == roi.per_t.len() {
                    *roi.ms.lock().unwrap() = Some(roi.started.elapsed().as_secs_f64() * 1000.0);
                }
            });
        }
        roi
    }

    /// An ROI of a pixel-interleaved file (janus_cube::interleaved_blocks): the dates in groups that fit in memory,
    /// oldest first, each group's blocks read by the workers, every date of the group from a block before the next
    /// (each block decompressed once a group, not once a date).
    fn roi_by_blocks(&self, roi: &Arc<RoiData>, block: (usize, usize), block_bytes: u64) {
        let (x, y, w, h) = (roi.x0, roi.y0, roi.x1 - roi.x0, roi.y1 - roi.y0);
        let sampling = Arc::new(BlockSampling::new(&self.info, (x, y, w, h), (roi.bw, roi.bh), block));
        let date_bytes = (roi.bw * roi.bh * 4) as u64;
        let group = ((usable_ram() / 8).clamp(64 << 20, 1 << 30) / date_bytes).clamp(1, roi.per_t.len() as u64);
        let dates: Vec<usize> = (0..roi.per_t.len()).collect();
        let readers = readers_for(block_bytes, self.fg.threads());
        for (g, dates) in dates.chunks(group as usize).enumerate() {
            let grp = Arc::new(RoiGroup {
                dates: dates.to_vec(),
                bufs: dates.iter().map(|_| Mutex::new(Vec::new())).collect(),
                next: AtomicUsize::new(0),
                left: AtomicUsize::new(sampling.windows.len()),
                failed: AtomicBool::new(false),
                threads: self.fg.threads(),
            });
            for _ in 0..readers.min(sampling.windows.len()) {
                let (roi, info, grp, sampling) = (roi.clone(), self.info.clone(), grp.clone(), sampling.clone());
                self.fg.submit(5 + g as i32, move || roi_group_work(&roi, &info, &grp, &sampling));
            }
        }
    }

    /// Starts (or resumes) building the full-resolution cache now, whatever the setting. False if it cannot be
    /// built: see full_res.error().
    pub fn build_full_res(&self) -> bool {
        let s = self.settings.lock().unwrap().clone();
        if !self.full_res.start(s.decode_threads(self.rotational), s.cache_budget) {
            return false;
        }
        submit_full_res_build(&self.full_res, &self.bg);
        true
    }

    /// New processing threads or disk cache budget settings: the pools grow or shrink now (jobs running keep
    /// going); a full-resolution build started later uses both.
    pub fn apply_settings(&self, s: &SessionSettings) {
        bg_gate(self.rotational).set_limit(s.bg_threads(self.rotational));
        self.bg.set_threads(bg_workers(s, self.rotational, &self.info));
        self.fg.set_threads(s.fg_threads(self.rotational));
        *self.settings.lock().unwrap() = s.clone();
    }
}

/// The series of a window's mean: the dates in the full-resolution cache from it, the rest from the files (over the
/// network 12 dates at once; a pixel-interleaved file block by block, every pixel of the window in it at once). The
/// values and the dates from the cache; None when `stale` (a newer request) stopped it.
fn window_series(
    info: &Arc<CubeInfo>,
    full: &FullResCache,
    one: Option<&Mutex<CubeReader>>,
    rect: (usize, usize, usize, usize),
    stale: &(dyn Fn() -> bool + Sync),
) -> Option<(Vec<f32>, usize)> {
    let (x0, y0, w, h) = rect;
    let (t, n, power_db) = (info.t(), w * h, info.power_db());
    let mut values = vec![f32::NAN; t];
    let mut buf = vec![f32::NAN; n];
    let mut todo = Vec::new();
    for (i, v) in values.iter_mut().enumerate() {
        if full.read_window(i, rect, &mut buf, (w, h)) {
            *v = window_mean(&buf, power_db);
        } else {
            todo.push(i);
        }
    }
    let cached = t - todo.len();
    if todo.is_empty() {
        return Some((values, cached));
    }
    let mean_of = |r: &mut CubeReader, i: usize, buf: &mut [f32]| {
        if r.read_window(i, rect, buf, (w, h)) { window_mean(buf, power_db) } else { f32::NAN }
    };
    if info.network_sources && todo.len() > 1 {
        let (next, gone) = (AtomicUsize::new(0), AtomicBool::new(false));
        let read: Vec<AtomicU32> = todo.iter().map(|_| AtomicU32::new(f32::NAN.to_bits())).collect();
        janus_gdal::thread::scope(|sc| {
            for _ in 0..todo.len().min(12) {
                sc.spawn(|| {
                    let mut buf = vec![f32::NAN; n];
                    loop {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        if k >= todo.len() || gone.load(Ordering::Relaxed) {
                            break;
                        }
                        if stale() {
                            gone.store(true, Ordering::Relaxed);
                            break;
                        }
                        let v = with_thread_reader(info, |r| mean_of(r, todo[k], &mut buf));
                        read[k].store(v.to_bits(), Ordering::Relaxed);
                    }
                });
            }
        });
        if gone.into_inner() {
            return None;
        }
        for (k, &i) in todo.iter().enumerate() {
            values[i] = f32::from_bits(read[k].load(Ordering::Relaxed));
        }
        return Some((values, cached));
    }
    let mut read = |r: &mut CubeReader, values: &mut [f32]| {
        for &i in &todo {
            if stale() {
                return true;
            }
            values[i] = mean_of(r, i, &mut buf);
        }
        false
    };
    let gone = match one {
        // every band of the window's pixels decompressed here, one block of them at a time, else through GDAL
        Some(r) => {
            let mut r = r.lock().unwrap();
            let block = janus_cube::interleaved_blocks(info).map_or((usize::MAX, usize::MAX), |b| b.0);
            let mut groups: Vec<Vec<(usize, usize)>> = Vec::new();
            for p in (y0..y0 + h).flat_map(|y| (x0..x0 + w).map(move |x| (x, y))) {
                let key = |q: (usize, usize)| (q.0 / block.0, q.1 / block.1);
                match groups.iter_mut().find(|g| key(g[0]) == key(p)) {
                    Some(g) => g.push(p),
                    None => groups.push(vec![p]),
                }
            }
            // [date][pixel], the groups one after the other
            let mut all = vec![f32::NAN; todo.len() * n];
            let mut done = 0;
            let sampled = groups.iter().all(|g| {
                if !r.sample_pixels(g) {
                    return false;
                }
                let mut v = vec![f32::NAN; g.len()];
                for (k, &i) in todo.iter().enumerate() {
                    if r.sampled_values(i, &mut v) {
                        all[k * n + done..k * n + done + g.len()].copy_from_slice(&v);
                    }
                }
                done += g.len();
                true
            });
            if sampled {
                for (k, &i) in todo.iter().enumerate() {
                    values[i] = window_mean(&all[k * n..(k + 1) * n], power_db);
                }
                false
            } else {
                read(&mut r, &mut values)
            }
        }
        None => with_thread_reader(info, |r| read(r, &mut values)),
    };
    (!gone).then_some((values, cached))
}

/// A group of an ROI's dates read block by block: each one's pixels as they are filled.
struct RoiGroup {
    dates: Vec<usize>,
    bufs: Vec<Mutex<Vec<f32>>>,
    next: AtomicUsize,
    left: AtomicUsize,
    failed: AtomicBool,
    /// the threads the statistics are computed by (the readers', free by then)
    threads: usize,
}

/// Takes the group's blocks while some are left; whoever reads the last one computes the group's statistics.
fn roi_group_work(roi: &RoiData, info: &Arc<CubeInfo>, grp: &RoiGroup, sampling: &BlockSampling) {
    let mut tile = Vec::new();
    loop {
        let k = grp.next.fetch_add(1, Ordering::Relaxed);
        if k >= sampling.windows.len() {
            break;
        }
        let ok = !grp.failed.load(Ordering::Relaxed)
            && with_thread_reader(info, |r| {
                sampling.read(r, k, &grp.dates, &mut tile, &roi.cancel, |j, sc| {
                    let mut b = grp.bufs[j].lock().unwrap();
                    if b.is_empty() {
                        b.resize(sampling.w * sampling.h, f32::NAN);
                    }
                    sc.put(&mut b);
                })
            });
        if !ok {
            grp.failed.store(true, Ordering::Relaxed);
        }
        if grp.left.fetch_sub(1, Ordering::AcqRel) == 1 {
            // each date's statistics (41 quantiles: 5 ms a date of 512 x 512) by this thread and as many more
            let next = AtomicUsize::new(0);
            let stats = || {
                loop {
                    let j = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&i) = grp.dates.get(j) else { break };
                    let mut buf = std::mem::take(&mut *grp.bufs[j].lock().unwrap());
                    if !grp.failed.load(Ordering::Relaxed) {
                        for (v, &keep) in buf.iter_mut().zip(&roi.mask) {
                            if !keep {
                                *v = f32::NAN;
                            }
                        }
                        let _ = roi.per_t[i].set(sample_stats(&mut buf, info.power_db()));
                    }
                    if roi.done.fetch_add(1, Ordering::AcqRel) + 1 == roi.per_t.len() {
                        *roi.ms.lock().unwrap() = Some(roi.started.elapsed().as_secs_f64() * 1000.0);
                    }
                }
            };
            janus_gdal::thread::scope(|sc| {
                for _ in 1..grp.threads.min(grp.dates.len()) {
                    sc.spawn(stats);
                }
                stats();
            });
        }
    }
    // GDAL's decompressed block of every band goes with the files
    janus_cube::drop_thread_reader();
}

/// The missing dates of the full-resolution cache, after the overview's jobs (priorities 0 and 10): on an HDD the
/// single reader finishes the overview first, then sweeps the files again for the dates whose overview came from
/// its cache. A file whose blocks hold every band: all its dates at once, block by block.
fn submit_full_res_build(full: &Arc<FullResCache>, pool: &JobPool) {
    if full.submit_by_blocks(pool, 20) {
        return;
    }
    for _ in 0..full.missing_dates() {
        let f = full.clone();
        pool.submit(20, move || f.build_next());
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        // the date being built is dropped instead of waited for, even when the overview reads it
        self.full_res.abandon();
        self.overview.abandon();
        for w in self.windows.lock().unwrap().iter().filter_map(Weak::upgrade) {
            w.cancel();
        }
        self.series.latest_hover.store(u64::MAX, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use janus_cube::Layer;

    fn byte_cube() -> CubeInfo {
        CubeInfo {
            data_type: "Byte".into(),
            layers: vec![Layer::default(), Layer::default()],
            sel: janus_cube::BandSelection::default(),
            ..Default::default()
        }
    }

    #[test]
    fn raw_bytes_qualify() {
        assert!(values_are_raw_bytes(&byte_cube()));
        let mut i = byte_cube();
        i.data_type = "Int8".into();
        // a quality band only masks
        i.sel.qa_band = 2;
        i.sel.qa_rule = janus_cube::QaRule::Fmask;
        assert!(values_are_raw_bytes(&i));
    }

    #[test]
    fn computed_or_wider_values_do_not() {
        for ty in ["UInt16", "Int16", "Float32", "Float64", "UInt32", ""] {
            let mut i = byte_cube();
            i.data_type = ty.into();
            assert!(!values_are_raw_bytes(&i), "{ty}");
        }
        let mut i = byte_cube();
        i.layers[1].meta.scale = 0.0001;
        assert!(!values_are_raw_bytes(&i), "scaled");
        let mut i = byte_cube();
        i.layers[0].meta.offset = -1.0;
        assert!(!values_are_raw_bytes(&i), "offset");
        let mut i = byte_cube();
        i.sel.nd_band = 2;
        assert!(!values_are_raw_bytes(&i), "normalized difference");
        let mut i = byte_cube();
        i.encoding = Some(janus_cube::Encoding::Scaled);
        assert!(!values_are_raw_bytes(&i), "compact embeddings");
    }
}
