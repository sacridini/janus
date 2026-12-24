//! Holes in the satellite basemap after zooming in and out. The app's frame loop is simulated as it is today
//! (janus-app basemap.rs `pump_basemap` / `draw`, map.rs `render_map`): the map is drawn again, and so
//! `Basemap::update` called, only when something is dirty or the view changed; `dirty` comes from a new map or a
//! tile uploaded. The tiles come from a tiny HTTP server on 127.0.0.1 (same 256 x 256 PNG per tile, its colour
//! carrying the tile's z, x, y mod 256) read through GDAL's WMS driver as in the app.
//!
//! After each view change frames run (2 ms apart, as a user moving the mouse) until nothing is in flight or drawn
//! for 30 frames; then a grid of points over the view is checked against what the display shader would draw from
//! the last drawn picture: the point's true tile (PROJ: layer CRS -> EPSG:3857) of the wanted zoom level, or of
//! any level (a coarser fallback), must be drawn there.
//!
//! The assertions state the correct behaviour. Run one at a time:
//! `cargo test -p janus-geo --test basemap_zoom -j 8 -- --ignored --nocapture --test-threads=1`

use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Once};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use gdal::DriverManager;
use gdal::raster::Buffer;
use gdal::spatial_ref::{AxisMappingStrategy, CoordTransform, SpatialRef};
use janus_cube::CubeInfo;
use janus_geo::Placement;
use janus_geo::basemap::{Basemap, BasemapSource, read_one_tile};

const E: f64 = 20037508.342789244;
const FRAME_MS: u64 = 2;
const QUIET_FRAMES: u32 = 30;

static LOCK: Mutex<()> = Mutex::new(());
static INIT: Once = Once::new();

/// One scenario at a time, GDAL's drivers registered once.
fn setup() -> MutexGuard<'static, ()> {
    let g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    INIT.call_once(|| {
        DriverManager::register_all();
        let _ = gdal::config::set_config_option("NO_PROXY", "127.0.0.1");
    });
    g
}

// ---------------------------------------------------------------------------------------------------------
// The tile server

type Png = Arc<Vec<u8>>;

struct Cfg {
    latency_ms: AtomicU64,
    /// percent of the requests that fail
    fail_pct: AtomicU64,
    /// 0: HTTP 503, 1: the connection closed without an answer, 2: either, by request
    fail_kind: AtomicU64,
    requests: AtomicU64,
    failures: AtomicU64,
    pngs: Mutex<HashMap<(u8, u8, u8), Png>>,
    dir: PathBuf,
}

struct Server {
    port: u16,
    cfg: Arc<Cfg>,
    stop: Arc<AtomicBool>,
    threads: Vec<JoinHandle<()>>,
}

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

/// A 256 x 256 RGB PNG of one colour: (z, x mod 256, y mod 256).
fn make_png(cfg: &Cfg, z: i32, x: i32, y: i32) -> Arc<Vec<u8>> {
    let key = (z as u8, (x & 255) as u8, (y & 255) as u8);
    let mut cache = cfg.pngs.lock().unwrap();
    if let Some(p) = cache.get(&key) {
        return p.clone();
    }
    let mem = DriverManager::get_driver_by_name("MEM").unwrap();
    let png = DriverManager::get_driver_by_name("PNG").unwrap();
    let ds = mem.create_with_band_type::<u8, _>("", 256, 256, 3).unwrap();
    for (b, v) in [key.0, key.1, key.2].into_iter().enumerate() {
        let mut buf = Buffer::new((256, 256), vec![v; 256 * 256]);
        ds.rasterband(b + 1).unwrap().write((0, 0), (256, 256), &mut buf).unwrap();
    }
    let f = cfg.dir.join(format!("t{}_{}_{}.png", key.0, key.1, key.2));
    ds.create_copy(&png, &f, &Default::default()).unwrap();
    let bytes = Arc::new(std::fs::read(&f).unwrap());
    let _ = std::fs::remove_file(&f);
    cache.insert(key, bytes.clone());
    bytes
}

fn handle(cfg: &Cfg, mut s: TcpStream) {
    let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
    let mut buf = Vec::new();
    let mut tmp = [0u8; 1024];
    while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
        match s.read(&mut tmp) {
            Ok(0) | Err(_) => return,
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
        }
        if buf.len() > 16384 {
            return;
        }
    }
    let text = String::from_utf8_lossy(&buf).into_owned();
    let path = text.split_whitespace().nth(1).unwrap_or("");
    let p: Vec<i32> =
        path.trim_start_matches('/').trim_end_matches(".png").split('/').filter_map(|v| v.parse().ok()).collect();
    if p.len() != 3 {
        let _ = s.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        return;
    }
    let n = cfg.requests.fetch_add(1, Ordering::Relaxed);
    std::thread::sleep(Duration::from_millis(cfg.latency_ms.load(Ordering::Relaxed)));
    let h = mix(n);
    if h % 100 < cfg.fail_pct.load(Ordering::Relaxed) {
        cfg.failures.fetch_add(1, Ordering::Relaxed);
        let close = match cfg.fail_kind.load(Ordering::Relaxed) {
            0 => false,
            1 => true,
            _ => (h >> 40) & 1 == 1,
        };
        if !close {
            let _ = s.write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        }
        return; // closed
    }
    let body = make_png(cfg, p[0], p[1], p[2]);
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = s.write_all(head.as_bytes());
    let _ = s.write_all(&body);
}

impl Server {
    fn start(dir: &Path) -> Server {
        std::fs::create_dir_all(dir).unwrap();
        let cfg = Arc::new(Cfg {
            latency_ms: AtomicU64::new(2),
            fail_pct: AtomicU64::new(0),
            fail_kind: AtomicU64::new(2),
            requests: AtomicU64::new(0),
            failures: AtomicU64::new(0),
            pngs: Mutex::new(HashMap::new()),
            dir: dir.to_path_buf(),
        });
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let threads = (0..8)
            .map(|_| {
                let (l, cfg, stop) = (listener.try_clone().unwrap(), cfg.clone(), stop.clone());
                janus_gdal::thread::spawn(move || {
                    while let Ok((s, _)) = l.accept() {
                        if stop.load(Ordering::Relaxed) {
                            break;
                        }
                        handle(&cfg, s);
                    }
                })
            })
            .collect();
        Server { port, cfg, stop, threads }
    }

    fn url(&self) -> String {
        format!("http://127.0.0.1:{}/{{z}}/{{x}}/{{y}}.png", self.port)
    }

    fn source(&self) -> BasemapSource {
        BasemapSource {
            id: "custom".into(),
            name: "test".into(),
            url: self.url(),
            max_zoom: 18,
            tile_size: 256,
            attribution: "Janus test tiles".into(),
            terms: String::new(),
            connections: 4,
            cache_days: 0, // no disk cache
            service: String::new(),
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        for _ in 0..self.threads.len() {
            let _ = TcpStream::connect(("127.0.0.1", self.port));
        }
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// The app's frame loop

/// What a tile (or the warp grid) is on the "GPU": the tile's z and x, y mod 256, read back from its pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
struct Id {
    z: i32,
    xm: u8,
    ym: u8,
}

fn layer() -> CubeInfo {
    CubeInfo {
        id: 1,
        width: 677,
        height: 680,
        geo_transform: Some([3463750.0, 250.0, 0.0, 2687000.0, 0.0, -250.0]),
        crs_wkt: SpatialRef::from_epsg(3035).unwrap().to_wkt().unwrap(),
        crs_authority: "EPSG:3035".into(),
        ..Default::default()
    }
}

/// pump_basemap's `around` rule: `v` the view of the previous frame's render, `cur` the part placed now.
fn around_rule(last_view: Option<[f64; 4]>, info: &CubeInfo, cur: Option<[f64; 4]>) -> Option<[f64; 4]> {
    let v = last_view?;
    let inside = |a: &[f64; 4]| v[0] >= a[0] && v[1] >= a[1] && v[2] <= a[2] && v[3] <= a[3];
    if inside(&Basemap::<Id>::default_around(info)) {
        return None;
    }
    let area = |a: &[f64; 4]| (a[2] - a[0]) * (a[3] - a[1]);
    if let Some(c) = cur
        && inside(&c)
        && area(&c) < 64.0 * area(&v)
    {
        return Some(c);
    }
    let (w, h) = (v[2] - v[0], v[3] - v[1]);
    Some([v[0] - w, v[1] - h, v[2] + w, v[3] + h])
}

/// The tile of zoom `z` under a Web Mercator point.
fn true_id(z: i32, m: [f64; 2]) -> Id {
    let n = 1i64 << z;
    let s = 2.0 * E / n as f64;
    let x = (((m[0] + E) / s).floor() as i64).clamp(0, n - 1);
    let y = (((E - m[1]) / s).floor() as i64).clamp(0, n - 1);
    Id { z, xm: (x & 255) as u8, ym: (y & 255) as u8 }
}

/// Whether tile `h` is the tile under `m` or a neighbour of it within 0.3% of a tile's side or 3 m (the warp grid's error,
/// a few metres, puts a point that close to an edge in either tile).
fn is_right_tile(h: Id, m: [f64; 2]) -> bool {
    let e = (0.003 * 2.0 * E / f64::from(1u32 << h.z)).max(3.0);
    [(-e, -e), (e, -e), (-e, e), (e, e), (0.0, 0.0)].iter().any(|d| true_id(h.z, [m[0] + d.0, m[1] + d.1]) == h)
}

#[derive(Clone, Debug, Default)]
struct Cov {
    points: usize,
    /// no tile of any level draws the point
    uncovered: usize,
    /// no tile of the wanted level draws it
    no_wanted: usize,
    /// a tile draws it that is not the tile under the point (a misplaced or deformed quad)
    wrong: usize,
    /// the point's tile of the wanted level is drawn somewhere, but not here
    misplaced: usize,
    wz: i32,
}

struct Step {
    first: Cov,
    last: Cov,
    settled: bool,
    frames: u32,
    loads: u32,
    /// times the map was drawn again
    redraws: u64,
}

struct Sim {
    bm: Basemap<Id>,
    info: CubeInfo,
    woken: Arc<AtomicBool>,
    /// frames only when the reader threads woke the UI (a user with the mouse still), not every 2 ms
    wake_only: bool,
    screen: [f64; 2],
    last_view: Option<[f64; 4]>,
    dirty: bool,
    drawn_key: Option<[u64; 5]>,
    view: [f64; 4],
    scale: f64,
    /// the wanted level of the last drawn picture
    last_z: Option<i32>,
    redraws: u64,
    /// sample points over the view: map space, and Web Mercator
    pts: Vec<[f64; 2]>,
    merc: Vec<[f64; 2]>,
    /// what the shader draws at each point, from the last drawn picture
    hits: Vec<Vec<Id>>,
    drawn_ids: HashSet<Id>,
    ct: CoordTransform,
}

impl Sim {
    fn new(server: &Server, dir: &Path, screen: [f64; 2], wake_only: bool) -> Sim {
        let woken = Arc::new(AtomicBool::new(false));
        let w = woken.clone();
        let bm = Basemap::new(&server.source(), &dir.join("cache"), Arc::new(move || w.store(true, Ordering::Relaxed)));
        let mut sa = SpatialRef::from_epsg(3035).unwrap();
        let mut sm = SpatialRef::from_epsg(3857).unwrap();
        sa.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);
        sm.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);
        let ct = CoordTransform::new(&sa, &sm).unwrap();
        Sim {
            bm,
            info: layer(),
            woken,
            wake_only,
            screen,
            last_view: None,
            dirty: false,
            drawn_key: None,
            view: [0.0; 4],
            scale: 1.0,
            last_z: None,
            redraws: 0,
            pts: Vec::new(),
            merc: Vec::new(),
            hits: Vec::new(),
            drawn_ids: HashSet::new(),
            ct,
        }
    }

    /// The view centred at `c` (layer pixels), `scale` screen pixels per layer pixel; its sample points.
    fn set_view(&mut self, c: (f64, f64), scale: f64) {
        let (w, h) = (self.screen[0] / scale, self.screen[1] / scale);
        self.view = [c.0 - w / 2.0, c.1 - h / 2.0, c.0 + w / 2.0, c.1 + h / 2.0];
        self.scale = scale;
        let g = self.info.geo_transform.unwrap();
        let (nx, ny) = (41, 23);
        self.pts.clear();
        for j in 0..ny {
            for i in 0..nx {
                let (u, v) = ((i as f64 + 0.37) / nx as f64, (j as f64 + 0.61) / ny as f64);
                self.pts.push([self.view[0] + u * w, self.view[1] + v * h]);
            }
        }
        // the points Web Mercator does not show (beyond the projection's reach, the poles) are left out
        (self.pts, self.merc) = self
            .pts
            .iter()
            .filter_map(|p| {
                let (mut x, mut y, mut z) = ([g[0] + p[0] * g[1]], [g[3] + p[1] * g[5]], [0.0]);
                self.ct.transform_coords(&mut x, &mut y, &mut z).ok()?;
                (x[0].abs() < E && y[0].abs() < E).then_some((*p, [x[0], y[0]]))
            })
            .unzip();
    }

    /// One frame of the app: pump_basemap, then render_map. Returns whether the map was drawn again.
    fn frame(&mut self) -> bool {
        let around = around_rule(self.last_view, &self.info, self.bm.around());
        let placed = self.bm.set_map(&self.info, around, |_, _, _| Id::default()).expect("set_map");
        if placed {
            self.dirty = true;
        }
        self.bm.tick();
        if self.bm.upload_ready(16, |rgba, _| Id { z: i32::from(rgba[0]), xm: rgba[1], ym: rgba[2] }) {
            self.dirty = true;
        }
        let (view, scale) = (self.view, self.scale);
        self.last_view = Some(view);
        let key = [view[0].to_bits(), view[1].to_bits(), view[2].to_bits(), view[3].to_bits(), scale.to_bits()];
        if !(self.dirty || self.drawn_key != Some(key)) {
            return false;
        }
        self.drawn_key = Some(key);
        self.dirty = false;
        self.redraws += 1;
        if !self.bm.has_map() {
            return true;
        }
        self.last_z = self.bm.update(&view, scale);
        let mut drawn: Vec<(Id, Placement)> = Vec::new();
        self.bm.for_each_visible(&view, scale, |t, _, p| drawn.push((*t, *p)));
        // what the display shader draws at each point: every quad containing it whose warped uv fall in the tile
        let hits: Vec<Vec<Id>> = {
            let r = self.bm.map().unwrap();
            let d = r.domain;
            self.pts
                .iter()
                .map(|&[mx, my]| {
                    let mut out = Vec::new();
                    for (id, p) in &drawn {
                        let q = p.quad;
                        if mx < q[0] || mx >= q[2] || my < q[1] || my >= q[3] {
                            continue;
                        }
                        let (qu, qv) = ((mx - q[0]) / (q[2] - q[0]), (my - q[1]) / (q[3] - q[1]));
                        let w = (
                            f64::from(p.warp_quad[0]) + qu * f64::from(p.warp_quad[2]),
                            f64::from(p.warp_quad[1]) + qv * f64::from(p.warp_quad[3]),
                        );
                        let Some((lu, lv)) = r.grid_uv(d[0] + w.0 * (d[2] - d[0]), d[1] + w.1 * (d[3] - d[1])) else {
                            continue;
                        };
                        let u = (lu - f64::from(p.warp_src[0])) / f64::from(p.warp_src[2]);
                        let v = (lv - f64::from(p.warp_src[1])) / f64::from(p.warp_src[3]);
                        if (0.0..1.0).contains(&u) && (0.0..1.0).contains(&v) {
                            out.push(*id);
                        }
                    }
                    out
                })
                .collect()
        };
        self.hits = hits;
        self.drawn_ids = drawn.iter().map(|d| d.0).collect();
        true
    }

    /// The last drawn picture against the view's sample points.
    fn cov(&self) -> Cov {
        let wz = self.last_z.unwrap_or(-1);
        let mut c = Cov { points: self.pts.len(), wz, ..Default::default() };
        for (hits, &m) in self.hits.iter().zip(&self.merc) {
            c.uncovered += usize::from(hits.is_empty());
            c.no_wanted += usize::from(!hits.iter().any(|h| h.z == wz));
            c.wrong += hits.iter().filter(|h| !is_right_tile(**h, m)).count();
            let t = true_id(wz.max(0), m);
            c.misplaced += usize::from(
                wz >= 0 && self.drawn_ids.contains(&t) && !hits.iter().any(|h| h.z == wz && is_right_tile(*h, m)),
            );
        }
        c
    }

    /// Frames until nothing is in flight, drawn or uploaded for QUIET_FRAMES; (settled, frames run).
    fn settle(&mut self, cap: Duration) -> (bool, u32) {
        let t0 = Instant::now();
        let (mut quiet, mut frames, mut loads) = (0, 0, self.bm.loads());
        while t0.elapsed() < cap {
            if !self.wake_only || self.woken.swap(false, Ordering::Relaxed) {
                frames += 1;
                let redrew = self.frame();
                if redrew || self.bm.loads() != loads {
                    quiet = 0;
                }
            }
            loads = self.bm.loads();
            if self.bm.inflight() > 0 {
                quiet = 0;
            } else {
                quiet += 1;
            }
            if quiet >= QUIET_FRAMES {
                return (true, frames);
            }
            std::thread::sleep(Duration::from_millis(FRAME_MS));
        }
        (false, frames)
    }

    /// A view change: its first frame, then frames until settled.
    fn step(&mut self, c: (f64, f64), scale: f64, cap: Duration) -> Step {
        self.set_view(c, scale);
        let (l0, r0) = (self.bm.loads(), self.redraws);
        self.woken.store(false, Ordering::Relaxed);
        self.frame();
        let first = self.cov();
        let (settled, frames) = self.settle(cap);
        Step { first, last: self.cov(), settled, frames, loads: self.bm.loads() - l0, redraws: self.redraws - r0 }
    }

    fn print(&self, name: &str, s: &Step) {
        let (f, l) = (&s.first, &s.last);
        println!(
            "{name:<28} scale {:>5.2} z{:<2} {} frames {:>5} loads +{:<4} (total {}) gpu {:>3} redraws {} | first frame: uncovered {}/{} | \
             settled: uncovered {} no-wanted-level {} wrong {} misplaced {} of {}",
            self.scale,
            l.wz,
            if s.settled { "settled    " } else { "NOT SETTLED" },
            s.frames,
            s.loads,
            self.bm.loads(),
            self.bm.gpu_tiles(),
            s.redraws,
            f.uncovered,
            f.points,
            l.uncovered,
            l.no_wanted,
            l.wrong,
            l.misplaced,
            l.points,
        );
        // a tile drawn where it is not: how far inside the true tile (0..1 across it) the point is
        let mut shown = 0;
        for (hits, &m) in self.hits.iter().zip(&self.merc) {
            for h in hits.iter().filter(|h| !is_right_tile(**h, m)) {
                if shown < 2 {
                    let t = 2.0 * E / f64::from(1u32 << h.z);
                    println!(
                        "    wrong: z{} tile {:?} drawn at a point in tile {:?}, at ({:.4}, {:.4}) of its tile",
                        h.z,
                        (h.xm, h.ym),
                        {
                            let i = true_id(h.z, m);
                            (i.xm, i.ym)
                        },
                        ((m[0] + E) / t).fract(),
                        ((E - m[1]) / t).fract()
                    );
                }
                shown += 1;
            }
        }
    }
}

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("janus-geo-basemap-zoom-{name}"));
    let _ = std::fs::remove_dir_all(&d);
    d
}

const SCREENS: [[f64; 2]; 2] = [[2560.0, 1440.0], [1920.0, 1080.0]];
/// the most tiles one step may read (a view at 2x the scale in four pans, 130 to 220 each, is the most asked)
const MAX_LOADS_PER_STEP: u32 = 600;
const C: (f64, f64) = (338.5, 340.0);

fn check(problems: &mut Vec<String>, name: &str, s: &Step) {
    if !s.settled {
        problems.push(format!("{name}: never settled"));
    }
    if s.last.uncovered > 0 || s.last.no_wanted > 0 || s.last.wrong > 0 || s.last.misplaced > 0 {
        problems.push(format!(
            "{name}: uncovered {} no-wanted {} wrong {} misplaced {}",
            s.last.uncovered, s.last.no_wanted, s.last.wrong, s.last.misplaced
        ));
    }
}

fn finish(problems: Vec<String>) {
    for p in &problems {
        println!("PROBLEM {p}");
    }
    assert!(problems.is_empty(), "{} problems, see the output", problems.len());
}

// ---------------------------------------------------------------------------------------------------------
// 1. Re-placement

fn replacement(screen: [f64; 2], wake_only: bool, problems: &mut Vec<String>) {
    let dir = scratch("replacement");
    let server = Server::start(&dir);
    let mut sim = Sim::new(&server, &dir, screen, wake_only);
    let cap = Duration::from_secs(30);
    println!(
        "-- re-placement, screen {}x{}, frames {}",
        screen[0],
        screen[1],
        if wake_only { "only when woken" } else { "every 2 ms" }
    );
    // the views inside Basemap::default_around (the layer and 1.5 times its longer side around it) and beyond it
    let beyond = [(C, 0.6), ((C.0 + 300.0, C.1 - 150.0), 0.6)];
    let inside = [(C, 4.0), (C, 2.0), (C, 1.1)];
    for (i, (c, s)) in beyond.iter().chain(inside.iter()).enumerate() {
        let name = format!("visit {i}");
        let st = sim.step(*c, *s, cap);
        sim.print(&name, &st);
        check(problems, &name, &st);
    }
    for round in 0..1 {
        for (b, (bc, bs)) in beyond.iter().enumerate() {
            for (ic, is) in [inside[2], inside[0]] {
                let name = format!("r{round} in {is} -> out {b}");
                let st = sim.step(ic, is, cap);
                check(problems, &format!("r{round} in {is}"), &st);
                let loads = sim.bm.loads();
                let st = sim.step(*bc, *bs, cap); // one step out, its tiles already on the GPU
                sim.print(&name, &st);
                check(problems, &name, &st);
                println!("    new loads on the way out: {}", sim.bm.loads() - loads);
                let name = format!("r{round} out {b} -> in {is}");
                let st = sim.step(ic, is, cap);
                sim.print(&name, &st);
                check(problems, &name, &st);
            }
        }
    }
}

#[test]
#[ignore = "timed against a local tile server (75 s): run by hand"]
fn replacement_after_zoom_out() {
    let _g = setup();
    let mut problems = Vec::new();
    for screen in SCREENS {
        replacement(screen, false, &mut problems);
    }
    replacement(SCREENS[0], true, &mut problems);
    finish(problems);
}

// ---------------------------------------------------------------------------------------------------------
// 2. Eviction

struct Lcg(u64);
impl Lcg {
    fn next(&mut self, lo: f64, hi: f64) -> f64 {
        self.0 = mix(self.0);
        lo + (hi - lo) * ((self.0 >> 11) as f64 / (1u64 << 53) as f64)
    }
}

fn eviction(screen: [f64; 2], problems: &mut Vec<String>) {
    let dir = scratch("eviction");
    let server = Server::start(&dir);
    let mut sim = Sim::new(&server, &dir, screen, false);
    let cap = Duration::from_secs(20);
    let mut rng = Lcg(7);
    println!("-- eviction, screen {}x{}, cache {} tiles", screen[0], screen[1], 128 << 20 >> 18);
    let (mut max_gpu, mut drops, mut prev_gpu, mut unsettled) = (0, 0, 0, 0);
    for (i, a) in [2.0, 3.0, 4.0, 6.0].into_iter().enumerate() {
        let c = (C.0 + rng.next(-300.0, 300.0), C.1 + rng.next(-300.0, 300.0));
        let (w, h) = (screen[0] / a, screen[1] / a);
        // the view at scale a seen at twice the scale in four pans: the next level down loaded for all of it
        let mut views = vec![];
        for (dx, dy) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
            views.push(((c.0 + dx * w / 4.0, c.1 + dy * h / 4.0), 2.0 * a, "pan at 2a"));
        }
        views.extend([(c, a, "view a"), (c, a * 0.5, "out a/2"), (c, a, "back a")]);
        for (k, (vc, vs, what)) in views.into_iter().enumerate() {
            let name = format!("c{i} {what} {k}");
            let st = sim.step(vc, vs, cap);
            sim.print(&name, &st);
            max_gpu = max_gpu.max(sim.bm.gpu_tiles());
            if sim.bm.gpu_tiles() < prev_gpu {
                drops += 1;
            }
            prev_gpu = sim.bm.gpu_tiles();
            unsettled += usize::from(!st.settled);
            // a step needs a few hundred tiles; thousands is the same tiles evicted and read again
            if st.loads > MAX_LOADS_PER_STEP {
                problems.push(format!("{name}: {} tiles read in one step (more than {MAX_LOADS_PER_STEP})", st.loads));
            }
            check(problems, &name, &st);
        }
    }
    println!(
        "gpu tiles: max {max_gpu} (limit 512 + 1), dropped between steps {drops} times, {unsettled} steps never settled"
    );
    // the view is still now: does it keep loading?
    let l0 = sim.bm.loads();
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_secs(5) {
        sim.frame();
        std::thread::sleep(Duration::from_millis(FRAME_MS));
    }
    println!("still view for 5 s: loads {} -> {}, in flight {}", l0, sim.bm.loads(), sim.bm.inflight());
    if sim.bm.loads() != l0 {
        problems.push("eviction: tiles still loading with the view still".into());
    }
    if drops == 0 {
        println!("NOTE the cache never filled: eviction was not exercised");
    }
}

#[test]
#[ignore = "timed against a local tile server (75 s): run by hand"]
fn eviction_of_visible_tiles() {
    let _g = setup();
    let mut problems = Vec::new();
    eviction(SCREENS[0], &mut problems);
    finish(problems);
}

// ---------------------------------------------------------------------------------------------------------
// 3. Failures

fn failures(screen: [f64; 2], problems: &mut Vec<String>) {
    let dir = scratch("failures");
    let server = Server::start(&dir);
    let cfg = server.cfg.clone();
    println!("-- failures, screen {}x{}", screen[0], screen[1]);
    // what each kind of failure gives (read_tile's (http, error)): HTTP n -> http n; "no connection" -> 0 (retry
    // after RETRY_MS, 15 s); a 503 the same, doubled at each failure
    cfg.fail_pct.store(100, Ordering::Relaxed);
    for (kind, name) in [(0, "HTTP 503"), (1, "connection closed")] {
        cfg.fail_kind.store(kind, Ordering::Relaxed);
        let src = server.source();
        println!("{name}: read_one_tile -> {:?}", read_one_tile(&src, &dir.join("one"), 10, 500, 400).map(|_| ()));
    }
    cfg.fail_pct.store(0, Ordering::Relaxed);

    let mut sim = Sim::new(&server, &dir, screen, false);
    let cap = Duration::from_secs(30);
    cfg.fail_kind.store(2, Ordering::Relaxed);
    cfg.fail_pct.store(10, Ordering::Relaxed);
    for (i, (c, s)) in [
        (C, 3.0),
        ((C.0 + 150.0, C.1 + 60.0), 6.0),
        (C, 6.0),
        ((C.0 - 120.0, C.1 + 40.0), 3.0),
        ((C.0 - 120.0, C.1 + 40.0), 6.0),
    ]
    .into_iter()
    .enumerate()
    {
        let st = sim.step(c, s, cap);
        sim.print(&format!("failing server {i}"), &st);
    }
    println!(
        "server: {} requests, {} failed; basemap error {:?}, offline {}",
        cfg.requests.load(Ordering::Relaxed),
        cfg.failures.load(Ordering::Relaxed),
        sim.bm.error(),
        sim.bm.offline()
    );
    let m0 = sim.cov();
    println!(
        "before recovery: uncovered {} no-wanted-level {} of {} (z{})",
        m0.uncovered, m0.no_wanted, m0.points, m0.wz
    );

    // the server is fine again; the user keeps the view still (frames, the mouse over the map)
    cfg.fail_pct.store(0, Ordering::Relaxed);
    // the failed tiles wait (RETRY_MS, doubled at each failure of a tile) and are asked for again without the view
    // moving; the wanted level must be complete within 40 s
    let (l0, r0, t0) = (sim.bm.loads(), sim.redraws, Instant::now());
    while t0.elapsed() < Duration::from_secs(40) && (sim.cov().no_wanted > 0 || sim.bm.inflight() > 0) {
        sim.frame();
        std::thread::sleep(Duration::from_millis(FRAME_MS));
    }
    let healed_after = t0.elapsed();
    let m1 = sim.cov();
    println!("recovered: wanted level complete after {:.1} s of a still view", healed_after.as_secs_f64());
    println!(
        "after recovery: uncovered {} no-wanted-level {} of {} (z{}); loads +{}, redraws +{}, in flight {}",
        m1.uncovered,
        m1.no_wanted,
        m1.points,
        m1.wz,
        sim.bm.loads() - l0,
        sim.redraws - r0,
        sim.bm.inflight()
    );
    if m1.no_wanted > 0 || m1.uncovered > 0 {
        problems.push(format!(
            "failures: {} points without the wanted level, {} uncovered, {:.0} s after the server recovered",
            m1.no_wanted,
            m1.uncovered,
            healed_after.as_secs_f64()
        ));
    }
    // a 1 px nudge of the view calls update() again: what comes back
    let (c, s) = ((C.0 - 120.0 + 0.5, C.1 + 40.0), 6.0);
    let st = sim.step(c, s, cap);
    sim.print("after a nudge of the view", &st);
}

#[test]
#[ignore = "timed against a local tile server (75 s): run by hand"]
fn failures_leave_holes() {
    let _g = setup();
    let mut problems = Vec::new();
    failures(SCREENS[0], &mut problems);
    finish(problems);
}

/// The map's whole zoom range (map.rs: from the CRS's area of use, Europe, to 1024 points per pixel).
#[test]
#[ignore = "timed against a local tile server (75 s): run by hand"]
fn every_zoom() {
    let _g = setup();
    let mut problems = Vec::new();
    let dir = scratch("every-zoom");
    let server = Server::start(&dir);
    let mut sim = Sim::new(&server, &dir, SCREENS[0], false);
    let europe = (3429.0, -2092.0);
    for (c, s) in [
        (C, 2.0),
        (C, 0.6),
        (C, 0.3),
        (C, 0.15),
        (europe, 0.09),
        (europe, 0.06),
        (C, 0.15),
        (C, 1.0),
        (C, 8.0),
        (C, 32.0),
        (C, 128.0),
        (C, 400.0),
        (C, 1024.0),
        ((C.0 + 900.0, C.1), 400.0),
        (C, 2.0),
    ] {
        let st = sim.step(c, s, Duration::from_secs(30));
        let name = format!("({:.0}, {:.0}) at {s}", c.0, c.1);
        sim.print(&name, &st);
        let r = sim.bm.map().unwrap();
        println!("    grid {} x {} error {:.3} px, domain {:?}", r.grid_w, r.grid_h, r.grid_error, r.domain);
        check(&mut problems, &name, &st);
    }
    finish(problems);
}

/// A session as a user's: zoom in with the wheel (smoothed as map.rs does: ZOOM_TAU), drag the map around, zoom out
/// again, over a server of 20 ms a tile. After each zoom out the view is left alone: it must become complete.
fn session(screen: [f64; 2], problems: &mut Vec<String>) {
    let dir = scratch("session");
    let server = Server::start(&dir);
    server.cfg.latency_ms.store(20, Ordering::Relaxed);
    let mut sim = Sim::new(&server, &dir, screen, false);
    let mut rng = Lcg(11);
    let (mut c, mut scale) = (C, 2.0f64);
    println!("-- session, map {}x{}", screen[0], screen[1]);
    let pause = |sim: &mut Sim, ms: u64| {
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_millis(ms) {
            sim.frame();
            std::thread::sleep(Duration::from_millis(8));
        }
    };
    for i in 0..3 {
        let home = (C.0 + rng.next(-200.0, 200.0), C.1 + rng.next(-200.0, 200.0));
        for (target, drags) in [(scale * 2.0, 5), (scale, 0)] {
            while (target / scale).ln().abs() > 1e-3 {
                scale *= (target / scale).powf(1.0 - (-0.016f64 / 0.06).exp());
                c = (c.0 + 0.2 * (home.0 - c.0), c.1 + 0.2 * (home.1 - c.1));
                sim.set_view(c, scale);
                sim.frame();
                std::thread::sleep(Duration::from_millis(8));
            }
            for d in 0..drags {
                let (dx, dy) = [(-0.5, -0.5), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.5, -0.5)][d];
                for _ in 0..8 {
                    c = (c.0 + dx * screen[0] / scale / 8.0, c.1 + dy * screen[1] / scale / 8.0);
                    sim.set_view(c, scale);
                    sim.frame();
                    std::thread::sleep(Duration::from_millis(8));
                }
                pause(&mut sim, 900);
            }
        }
        let l0 = sim.bm.loads();
        let (settled, _) = sim.settle(Duration::from_secs(20));
        let e = sim.cov();
        println!(
            "zoomed out {i} scale {scale:>5.2} z{}: {} loads +{} gpu {}: uncovered {} no-wanted-level {} of {}",
            e.wz,
            if settled { "settled" } else { "NOT SETTLED" },
            sim.bm.loads() - l0,
            sim.bm.gpu_tiles(),
            e.uncovered,
            e.no_wanted,
            e.points
        );
        if !settled || e.uncovered > 0 || e.no_wanted > 0 {
            problems
                .push(format!("zoom out {i}: settled {settled}, uncovered {} no-wanted {}", e.uncovered, e.no_wanted));
        }
        scale = [2.0, 3.0, 2.5][i];
    }
}

#[test]
#[ignore = "timed against a local tile server (75 s): run by hand"]
fn zoom_session() {
    let _g = setup();
    let mut problems = Vec::new();
    session(SCREENS[0], &mut problems);
    finish(problems);
}

#[test]
#[ignore = "timed against a local tile server (75 s): run by hand"]
fn retry_wakes_a_still_window() {
    let _g = setup();
    let dir = scratch("retry");
    let server = Server::start(&dir);
    let cfg = server.cfg.clone();
    let mut sim = Sim::new(&server, &dir, SCREENS[1], false);
    let cap = Duration::from_secs(30);
    sim.step(C, 6.0, cap);
    assert!(sim.bm.retry_in().is_none(), "nothing failed, nothing to wait for");
    // an HTTP 503 on every request: each tile waits RETRY_MS (15 s) before it is asked for again
    cfg.fail_kind.store(0, Ordering::Relaxed);
    cfg.fail_pct.store(100, Ordering::Relaxed);
    sim.step((C.0 + 40.0, C.1), 6.0, cap);
    let d = sim.bm.retry_in().expect("failed tiles of the view wait");
    println!("retry_in after 503s: {:.1} s", d.as_secs_f64());
    assert!(d > Duration::from_secs(10) && d < Duration::from_secs(16), "{d:?}");
    // a view that left the screen is forgotten: no wake for it
    cfg.fail_pct.store(0, Ordering::Relaxed);
    sim.step((C.0 + 4000.0, C.1), 6.0, cap);
    assert!(sim.bm.retry_in().is_none(), "the failed tiles are not on screen any more");
}
