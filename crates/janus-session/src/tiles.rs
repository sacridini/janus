//! Detail tiles (src/tiles.cpp): full resolution or intermediate levels, for when the zoom goes past the
//! overview's resolution. Only the current date (and the next one while playing) is asked for; requests that left
//! the screen are dropped before being read. The textures are the caller's (`T`, made by `upload_ready`), kept in
//! an LRU within a budget of bytes.
//!
//! A file whose blocks hold every band (pixel-interleaved, janus_cube::interleaved_blocks: a CCDC stack of 875
//! bands, 459 MB a block decompressed) is paged otherwise: a date's tile decompresses its blocks whole, so the
//! first tile read at a place reads it for every date at once (each block decompressed once,
//! janus_cache::blocks::BlockSampling) and keeps them in memory (an eighth of it at most, the least recently used
//! places going first): the other dates there, paged or played, come from memory.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Instant;

use janus_cache::blocks::{BlockSampling, usable_ram};
use janus_cache::{Averaging, FullResCache, JobPool};
use janus_cube::{CubeInfo, drop_thread_reader, interleaved_blocks, with_thread_reader};

/// A place's tile of every date (dates x h x w), or None if it could not be read so (read date by date then).
type Page = Option<Arc<Vec<f32>>>;

/// A place's page (made once) and when it was last used.
type Place = (Arc<OnceLock<Page>>, u64);

/// The tiles of every date of a pixel-interleaved file, by place (a tile's key of date 0).
struct Pages {
    block: (usize, usize),
    /// bytes kept at most
    max_bytes: usize,
    /// each place's page (made once, whoever asks first; the others wait for it) and when it was last used
    map: Mutex<(HashMap<u64, Place>, u64)>,
    /// pages made at once, at most: each holds a decompressed block of every band
    making: (Mutex<usize>, Condvar),
    limit: usize,
}

impl Pages {
    fn new(info: &CubeInfo) -> Option<Pages> {
        // (an EMIT or Tanager spectrum's tile of one band is read by itself: every band's would take several times as
        // long for the first tile, and 75 to 110 MB of memory a tile)
        if info.layers.first().is_some_and(|l| janus_cube::products::is_product(&l.path)) {
            return None;
        }
        let (block, block_bytes) = interleaved_blocks(info)?;
        let budget = usable_ram() / 8;
        Some(Pages {
            block,
            max_bytes: budget as usize,
            map: Mutex::default(),
            making: (Mutex::new(0), Condvar::new()),
            limit: (budget / block_bytes.max(1)).clamp(1, 4) as usize,
        })
    }

    /// Date t's tile at a place (`key`): the window `win` of the source in `size` pixels, from its page (made now
    /// if it is not there). False: not read so.
    fn read(
        &self,
        info: &Arc<CubeInfo>,
        key: u64,
        t: usize,
        win: (usize, usize, usize, usize),
        size: (usize, usize),
        out: &mut [f32],
    ) -> bool {
        let cell = {
            let mut m = self.map.lock().unwrap();
            m.1 += 1;
            let now = m.1;
            let e = m.0.entry(key).or_insert_with(|| (Arc::default(), now));
            e.1 = now;
            e.0.clone()
        };
        let mut made = false;
        let page = cell
            .get_or_init(|| {
                made = true;
                self.make(info, win, size)
            })
            .clone();
        if made {
            self.evict(key);
        }
        let n = size.0 * size.1;
        match page {
            Some(p) if p.len() >= (t + 1) * n => {
                out.copy_from_slice(&p[t * n..(t + 1) * n]);
                true
            }
            _ => false,
        }
    }

    /// Every date of the window, block by block.
    fn make(&self, info: &Arc<CubeInfo>, win: (usize, usize, usize, usize), size: (usize, usize)) -> Page {
        let (lock, cv) = &self.making;
        {
            let mut n = cv.wait_while(lock.lock().unwrap(), |n| *n >= self.limit).unwrap();
            *n += 1;
        }
        let dates: Vec<usize> = (0..info.t()).collect();
        let n = size.0 * size.1;
        let mut out = vec![f32::NAN; dates.len() * n];
        let sampling = BlockSampling::new(info, win, size, self.block);
        let (mut values, stop) = (Vec::new(), AtomicBool::new(false));
        let ok = with_thread_reader(info, |r| {
            (0..sampling.windows.len())
                .all(|k| sampling.read(r, k, &dates, &mut values, &stop, |j, sc| sc.put(&mut out[j * n..(j + 1) * n])))
        });
        // the decompressed block of every band goes with the reader
        drop_thread_reader();
        *lock.lock().unwrap() -= 1;
        cv.notify_one();
        ok.then(|| Arc::new(out))
    }

    /// The least recently used pages go while they are over the budget (never `keep`, the one just made).
    fn evict(&self, keep: u64) {
        let mut m = self.map.lock().unwrap();
        let size = |c: &OnceLock<Page>| c.get().and_then(|p| p.as_ref()).map_or(0, |p| p.len() * 4);
        let mut bytes: usize = m.0.values().map(|(c, _)| size(c)).sum();
        if bytes <= self.max_bytes {
            return;
        }
        let mut order: Vec<(u64, u64)> =
            m.0.iter().filter(|(k, _)| **k != keep).map(|(&k, (_, used))| (*used, k)).collect();
        order.sort_unstable();
        for (_, k) in order {
            if bytes <= self.max_bytes {
                break;
            }
            if let Some((c, _)) = m.0.remove(&k) {
                bytes -= size(&c);
            }
        }
    }

    fn clear(&self) {
        self.map.lock().unwrap().0.clear();
    }

    fn bytes(&self) -> usize {
        let m = self.map.lock().unwrap();
        m.0.values().map(|(c, _)| c.get().and_then(|p| p.as_ref()).map_or(0, |p| p.len() * 4)).sum()
    }
}

pub const TILE_SIZE: usize = 256;

/// The visible region in source pixels and its scale (screen pixels per source pixel).
#[derive(Clone, Copy, Debug)]
pub struct ViewRect {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
    pub scale: f64,
}

/// A tile read: its texels and where it goes in the source.
pub struct TileData {
    pub key: u64,
    pub w: usize,
    pub h: usize,
    /// its rectangle in source pixels
    pub x: f64,
    pub y: f64,
    pub sw: f64,
    pub sh: f64,
    pub data: Vec<f32>,
    pub ms: f64,
}

/// A tile on the GPU.
pub struct Tile<T> {
    pub tex: T,
    pub w: usize,
    pub h: usize,
    pub x: f64,
    pub y: f64,
    pub sw: f64,
    pub sh: f64,
    /// its bytes on the GPU
    bytes: usize,
    last_used: u64,
}

#[derive(Default)]
struct Shared {
    /// key -> the last frame it was visible
    wanted: HashMap<u64, u64>,
    inflight: HashSet<u64>,
    results: Vec<TileData>,
}

pub struct TileManager<T> {
    info: Arc<CubeInfo>,
    full_res: Option<Arc<FullResCache>>,
    /// a pixel-interleaved file's tiles of every date
    pages: Option<Arc<Pages>>,
    /// a radar series: the tiles of levels above 0 are cell means, as its overview (janus_cache::mean)
    average: Option<Averaging>,
    overview_factor: f64,
    /// the coarsest level still finer than the overview (None: the overview is enough at every zoom)
    max_level: Option<u32>,
    max_bytes: usize,
    bytes: usize,
    /// bytes a texel takes on the GPU (4: f32, 2: 16-bit floats)
    texel_bytes: usize,
    frame: u64,
    /// the last frame a view drew some of the tiles (visible, visible_pairs)
    last_drawn: u64,
    resident: HashMap<u64, Tile<T>>,
    shared: Arc<Mutex<Shared>>,
    shared_frame: Arc<AtomicU64>,
    load_ms_sum: f64,
    loads: usize,
}

pub fn make_key(t: usize, level: u32, tx: usize, ty: usize) -> u64 {
    ((t as u64) << 43) | (u64::from(level) << 38) | ((tx as u64) << 19) | ty as u64
}

/// The tiles of a level covering the view.
fn tiles_in_view(v: &ViewRect, level: u32, w: usize, h: usize) -> impl Iterator<Item = (usize, usize)> {
    let span = (TILE_SIZE << level) as f64;
    let (ntx, nty) = ((w as f64 / span).ceil() as i64, (h as f64 / span).ceil() as i64);
    let tx0 = (v.x0 / span).floor().max(0.0) as i64;
    let ty0 = (v.y0 / span).floor().max(0.0) as i64;
    let tx1 = (ntx - 1).min(((v.x1 - 1e-9) / span).floor() as i64);
    let ty1 = (nty - 1).min(((v.y1 - 1e-9) / span).floor() as i64);
    (ty0..=ty1).flat_map(move |ty| (tx0..=tx1).map(move |tx| (tx as usize, ty as usize)))
}

impl<T> TileManager<T> {
    /// Tiles are read from `full_res` when it has the date, else from the source.
    pub fn new(
        info: Arc<CubeInfo>,
        overview_factor: f64,
        max_bytes: usize,
        full_res: Option<Arc<FullResCache>>,
    ) -> Self {
        // the largest level L (2^L source pixels per texel) still finer than the overview
        let max_level = (overview_factor > 1.0001).then(|| (overview_factor.log2().ceil() as i64 - 1).max(0) as u32);
        TileManager {
            pages: Pages::new(&info).map(Arc::new),
            average: Averaging::of(&info),
            info,
            full_res,
            overview_factor,
            max_level,
            max_bytes,
            bytes: 0,
            texel_bytes: 4,
            frame: 0,
            last_drawn: 0,
            resident: HashMap::new(),
            shared: Arc::default(),
            shared_frame: Arc::default(),
            load_ms_sum: 0.0,
            loads: 0,
        }
    }

    /// The tiles `make` creates take 2 bytes a texel (16-bit floats) instead of 4, for the tiles uploaded from now on:
    /// the same budget holds twice as many.
    pub fn set_half(&mut self, half: bool) {
        self.texel_bytes = if half { 2 } else { 4 };
    }

    /// Once per frame, whatever the number of map panels calling update(): requests not renewed for 2 frames are
    /// dropped before being read.
    pub fn tick(&mut self) {
        self.frame += 1;
        self.shared_frame.store(self.frame, Ordering::Release);
        if self.frame.is_multiple_of(120) {
            let f = self.frame;
            self.shared.lock().unwrap().wanted.retain(|_, &mut seen| seen + 120 >= f);
        }
    }

    fn level_for(&self, v: &ViewRect) -> Option<u32> {
        let max = self.max_level?;
        if v.scale * self.overview_factor <= 1.0 {
            return None;
        }
        Some(((1.0 / v.scale).log2().floor().max(0.0) as u32).min(max))
    }

    /// For each map panel showing this layer: asks for the tiles of date t the view needs (and of `prefetch_t`,
    /// at a lower priority, while playing). Returns the level wanted (None: the overview is enough).
    pub fn update(&mut self, pool: &JobPool, t: usize, v: &ViewRect, prefetch_t: Option<usize>) -> Option<u32> {
        let level = self.level_for(v)?;
        self.request(pool, t, level, v, 1);
        if let Some(p) = prefetch_t {
            self.request(pool, p, level, v, 3);
        }
        Some(level)
    }

    /// Tiles of date t the view wants and the GPU does not have yet (an exported frame waits for them).
    pub fn missing(&self, t: usize, v: &ViewRect) -> usize {
        let Some(level) = self.level_for(v) else { return 0 };
        tiles_in_view(v, level, self.info.width, self.info.height)
            .filter(|&(tx, ty)| !self.resident.contains_key(&make_key(t, level, tx, ty)))
            .count()
    }

    fn request(&mut self, pool: &JobPool, t: usize, level: u32, v: &ViewRect, priority: i32) {
        let (w, h) = (self.info.width, self.info.height);
        for (tx, ty) in tiles_in_view(v, level, w, h) {
            let key = make_key(t, level, tx, ty);
            if let Some(tile) = self.resident.get_mut(&key) {
                tile.last_used = self.frame;
                continue;
            }
            {
                let mut sh = self.shared.lock().unwrap();
                sh.wanted.insert(key, self.frame);
                if !sh.inflight.insert(key) {
                    continue;
                }
            }
            let (shared, frame, info, full, pages) = (
                self.shared.clone(),
                self.shared_frame.clone(),
                self.info.clone(),
                self.full_res.clone(),
                self.pages.clone(),
            );
            let average = self.average.filter(|_| level > 0);
            pool.submit(priority, move || {
                {
                    let mut sh = shared.lock().unwrap();
                    let now = frame.load(Ordering::Acquire);
                    if sh.wanted.get(&key).is_none_or(|&seen| seen + 2 < now) {
                        sh.inflight.remove(&key); // left the screen before being read
                        return;
                    }
                }
                let start = Instant::now();
                let span = TILE_SIZE << level;
                let (x, y) = (tx * span, ty * span);
                let (sw, sh) = (span.min(info.width - x), span.min(info.height - y));
                let tw = sw.div_ceil(1 << level).max(1);
                let th = sh.div_ceil(1 << level).max(1);
                let mut data = vec![0f32; tw * th];
                let win = (x, y, sw, sh);
                let ok = if let Some(a) = average {
                    // (never a pixel-interleaved file: no pages)
                    let size = (tw, th);
                    full.as_ref().is_some_and(|c| {
                        a.read(win, size, 0..th, &mut data, |win, buf, size| c.read_window(t, win, buf, size))
                    }) || with_thread_reader(&info, |r| {
                        a.read(win, size, 0..th, &mut data, |win, buf, size| r.read_window(t, win, buf, size))
                    })
                } else {
                    full.as_ref().is_some_and(|c| c.read_window(t, win, &mut data, (tw, th)))
                        || pages
                            .as_ref()
                            .is_some_and(|p| p.read(&info, make_key(0, level, tx, ty), t, win, (tw, th), &mut data))
                        || with_thread_reader(&info, |r| r.read_window(t, win, &mut data, (tw, th)))
                };
                if !ok {
                    data.fill(f32::NAN);
                }
                let ms = start.elapsed().as_secs_f64() * 1000.0;
                shared.lock().unwrap().results.push(TileData {
                    key,
                    w: tw,
                    h: th,
                    x: x as f64,
                    y: y as f64,
                    sw: sw as f64,
                    sh: sh as f64,
                    data,
                    ms,
                });
            });
        }
    }

    /// Turns up to `max` tiles read into textures (`make`). True if anything changed.
    pub fn upload_ready(&mut self, max: usize, mut make: impl FnMut(&TileData) -> T) -> bool {
        let batch: Vec<TileData> = {
            let mut sh = self.shared.lock().unwrap();
            let n = max.min(sh.results.len());
            let at = sh.results.len() - n;
            let batch: Vec<TileData> = sh.results.drain(at..).collect();
            for r in &batch {
                sh.inflight.remove(&r.key);
            }
            batch
        };
        for r in &batch {
            if self.resident.contains_key(&r.key) {
                continue;
            }
            let bytes = r.w * r.h * self.texel_bytes;
            let tile =
                Tile { tex: make(r), w: r.w, h: r.h, x: r.x, y: r.y, sw: r.sw, sh: r.sh, bytes, last_used: self.frame };
            self.resident.insert(r.key, tile);
            self.bytes += bytes;
            self.load_ms_sum += r.ms;
            self.loads += 1;
        }
        if self.bytes > self.max_bytes {
            self.evict();
        }
        !batch.is_empty()
    }

    /// The least recently used tiles go, down to 90 % of the budget; never one used this frame.
    fn evict(&mut self) {
        let mut order: Vec<(u64, u64)> = self.resident.iter().map(|(&k, t)| (t.last_used, k)).collect();
        order.sort_unstable();
        for (used, key) in order {
            if self.bytes <= self.max_bytes * 9 / 10 || used >= self.frame {
                break;
            }
            if let Some(t) = self.resident.remove(&key) {
                self.bytes -= t.bytes;
            }
        }
    }

    /// The cached tiles of date t covering the view, from the coarsest to the finest (drawn in that order).
    pub fn visible(&mut self, t: usize, v: &ViewRect) -> Vec<&Tile<T>> {
        let Some(max) = self.max_level else { return Vec::new() };
        let frame = self.frame;
        let mut keys = Vec::new();
        for level in (0..=max).rev() {
            for (tx, ty) in tiles_in_view(v, level, self.info.width, self.info.height) {
                let key = make_key(t, level, tx, ty);
                if let Some(tile) = self.resident.get_mut(&key) {
                    tile.last_used = frame;
                    keys.push(key);
                }
            }
        }
        if !keys.is_empty() {
            self.last_drawn = frame;
        }
        keys.iter().map(|k| &self.resident[k]).collect()
    }

    /// The cached tiles of date t covering the view with, for each, the tile of date `t2` at the same place (the
    /// reference of a difference): only where both are cached. Coarsest first.
    pub fn visible_pairs(&mut self, t: usize, t2: usize, v: &ViewRect) -> Vec<(&Tile<T>, &Tile<T>)> {
        let Some(max) = self.max_level else { return Vec::new() };
        let frame = self.frame;
        let mut keys = Vec::new();
        for level in (0..=max).rev() {
            for (tx, ty) in tiles_in_view(v, level, self.info.width, self.info.height) {
                let (a, b) = (make_key(t, level, tx, ty), make_key(t2, level, tx, ty));
                if self.resident.contains_key(&a) && self.resident.contains_key(&b) {
                    for k in [a, b] {
                        self.resident.get_mut(&k).unwrap().last_used = frame;
                    }
                    keys.push((a, b));
                }
            }
        }
        if !keys.is_empty() {
            self.last_drawn = frame;
        }
        keys.iter().map(|(a, b)| (&self.resident[a], &self.resident[b])).collect()
    }

    pub fn gpu_bytes(&self) -> usize {
        self.bytes
    }

    /// Every tile let go, as clear(), unless a view drew some of them this frame or the one before: a map panel
    /// showing the layer keeps its tiles while the main map, where the layer is hidden or covered, does not want
    /// them (cleared every frame, the panel showed its overview and its tiles in turn: flickering).
    pub fn release_unused(&mut self) {
        if self.last_drawn + 1 < self.frame {
            self.clear();
        }
    }

    /// Every tile let go (the layer no longer active, or zoomed out: it draws its overview; a view that shows it
    /// asks again), and the pages of a pixel-interleaved file.
    pub fn clear(&mut self) {
        self.resident.clear();
        self.bytes = 0;
        if let Some(p) = &self.pages {
            p.clear();
        }
    }

    /// The bytes of a pixel-interleaved file's tiles of every date kept in memory (None: not paged so).
    pub fn paged_bytes(&self) -> Option<usize> {
        self.pages.as_ref().map(|p| p.bytes())
    }

    pub fn gpu_tiles(&self) -> usize {
        self.resident.len()
    }

    pub fn inflight(&self) -> usize {
        self.shared.lock().unwrap().inflight.len()
    }

    pub fn avg_load_ms(&self) -> f64 {
        if self.loads == 0 { 0.0 } else { self.load_ms_sum / self.loads as f64 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_of_a_view() {
        let v = ViewRect { x0: 100.0, y0: 0.0, x1: 600.0, y1: 256.0, scale: 1.0 };
        let t: Vec<_> = tiles_in_view(&v, 0, 1000, 1000).collect();
        assert_eq!(t, [(0, 0), (1, 0), (2, 0)]);
        // level 1: 512 source pixels per tile
        assert_eq!(tiles_in_view(&v, 1, 1000, 1000).count(), 2);
        assert_ne!(make_key(1, 0, 0, 0), make_key(0, 1, 0, 0));
    }
}
