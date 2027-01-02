//! `--selftest-ui` stages 480-485: "Export" of Analysis > Cube and > Terrain, on a small series the test writes
//! itself. 480 clicks the button and saves a PNG at the size on screen, whose picture is the tab's where nothing is
//! drawn over it; 481 a turn as a GIF; 482 the dates as a GIF, the block cut at each; 483 cancels an export and
//! writes an MP4 where there is an ffmpeg; 484 the terrain's PNG and GIF; 485 removes the layers and ends the test
//! (299).

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use egui::{Event, PointerButton};
use janus_gpu::cube3d::Camera;

use super::UiTest;
use crate::app::State;
use crate::cube_view::export::{Of, Options};
use crate::exports::ExportState;
use crate::terrain_view::Source;

const W: usize = 48;
const H: usize = 36;
const DATES: usize = 6;

#[derive(Default)]
struct Data {
    dir: PathBuf,
    layers: usize,
    active: usize,
    phase: u8,
    wait: usize,
    /// what was there before the export
    camera: Camera,
    date: usize,
}

static DATA: Mutex<Option<Data>> = Mutex::new(None);

fn create(path: &Path, data: Vec<f32>) -> Result<(), String> {
    let e = |e: gdal::errors::GdalError| format!("{}: {e}", path.display());
    let drv = gdal::DriverManager::get_driver_by_name("GTiff").map_err(e)?;
    let mut ds = drv.create_with_band_type::<f32, _>(path, W, H, 1).map_err(e)?;
    ds.set_geo_transform(&[600000.0, 30.0, 0.0, 7500000.0, 0.0, -30.0]).map_err(e)?;
    let wkt = gdal::spatial_ref::SpatialRef::from_epsg(32723).and_then(|s| s.to_wkt()).map_err(e)?;
    ds.set_projection(&wkt).map_err(e)?;
    let mut band = ds.rasterband(1).map_err(e)?;
    band.write((0, 0), (W, H), &mut gdal::raster::Buffer::new((W, H), data)).map_err(e)
}

/// The dates' files and a hill for a DEM.
fn write(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let all = || (0..W * H).map(|i| (i % W, i / W));
    let mut files = Vec::new();
    for t in 0..DATES {
        let path = dir.join(format!("export_{}-01-01.tif", 2001 + t));
        // a front moving east, a date at a time
        create(&path, all().map(|(x, y)| if x < 8 * t + 4 { 0.8 } else { 0.2 + 0.005 * y as f32 }).collect())?;
        files.push(path);
    }
    let hill =
        |x: usize, y: usize| 300.0 + 200.0 * (-((x as f32 - 20.0).powi(2) + (y as f32 - 18.0).powi(2)) / 100.0).exp();
    create(&dir.join("dem.tif"), all().map(|(x, y)| hill(x, y)).collect())?;
    Ok(files)
}

/// RGBA rows of a PNG.
fn read_png(path: &Path) -> Result<(usize, usize, Vec<u8>), String> {
    let e = |e: gdal::errors::GdalError| format!("{}: {e}", path.display());
    let ds = gdal::Dataset::open(path).map_err(e)?;
    let (w, h) = ds.raster_size();
    let mut out = vec![255u8; w * h * 4];
    for b in 0..ds.raster_count().min(4) {
        let band = ds.rasterband(b + 1).map_err(e)?;
        let data = band.read_as::<u8>((0, 0), (w, h), (w, h), None).map_err(e)?;
        for (p, v) in data.data().iter().enumerate() {
            out[p * 4 + b] = *v;
        }
    }
    Ok((w, h, out))
}

/// The mean difference of two frames.
fn apart(a: &[u8], b: &[u8]) -> f64 {
    let sum: u64 = a.iter().zip(b).map(|(a, b)| u64::from(a.abs_diff(*b))).sum();
    sum as f64 / a.len().max(1) as f64
}

impl State {
    pub(super) fn test_cube_export(&mut self, st: &mut UiTest, t0: Instant, ctx: &egui::Context) -> Option<i32> {
        let stage = st.stage;
        let fail = |what: &str| {
            println!("FAIL (stage {stage}): {what}");
            Some(1)
        };
        ctx.request_repaint();
        let mut guard = DATA.lock().unwrap();
        let d = guard.get_or_insert_with(Data::default);
        let next = |st: &mut UiTest, d: &mut Data, done: &str| {
            println!("[{:5.1} s] {done}", t0.elapsed().as_secs_f64());
            st.stage += 1;
            st.since = Some(Instant::now());
            (d.phase, d.wait) = (0, 0);
        };
        if st.since.is_some_and(|s| s.elapsed().as_secs_f64() > 60.0) {
            return fail(&format!("stuck in phase {}", d.phase));
        }
        if d.wait > 0 {
            d.wait -= 1;
            return None;
        }
        if self.opening.is_some() || !self.layer_jobs.queue.is_empty() {
            return None;
        }
        // an export started and ended: its job
        let ended = |this: &State| {
            this.cube_export.run.is_none() && this.exports.last().is_some_and(|j| j.state() != ExportState::Running)
        };
        let done = |this: &State| {
            let job = this.exports.last().expect("an export");
            (job.state(), job.error())
        };
        let small = Options { animation: true, anim_size: 0, fps: 6.0, seconds: 1.0, ..Options::default() };
        let back = |this: &State, d: &Data| {
            this.cube_view.camera == d.camera && this.display.t == d.date && !this.cube_view.cut
        };
        match stage {
            480 => {
                if d.phase == 0 {
                    let stamp =
                        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
                    d.dir = std::env::temp_dir().join(format!("janus-selftest-export-{stamp}"));
                    let _ = std::fs::create_dir_all(&d.dir);
                    (d.layers, d.active) = (self.layers.len(), self.active);
                    let files = match write(&d.dir) {
                        Ok(f) => f,
                        Err(e) => return fail(&format!("the test's data could not be written: {e}")),
                    };
                    let names = files.iter().map(|f| f.to_string_lossy().into_owned()).collect();
                    self.open_inputs(names, true, ctx);
                    d.phase = 1;
                    st.since = Some(Instant::now());
                    return None;
                }
                let k = self.layers.len().saturating_sub(1);
                if self.layers.len() <= d.layers || !crate::ui_test::loaded(self.layer_session(k)) {
                    return None;
                }
                if d.phase == 1 {
                    self.set_active(k, ctx);
                    (self.analysis.show, self.analysis.tab, self.analysis.focus) = (true, crate::cube_view::TAB, true);
                    self.cube_view.apply("values,iso,solid");
                    (self.cube_view.cut, self.cube_view.first) = (false, false);
                    self.display.highlight = None;
                    self.zeit.show_tasks = false;
                    self.roi_edit.test_pointer = true;
                    self.set_date(3);
                    d.phase = 2;
                    d.wait = 5;
                    return None;
                }
                if !self.cube_settled() {
                    return None;
                }
                if d.phase == 2 {
                    let Some(button) = self.cube_export.seen_button else { return fail("no Export button") };
                    // (in a low panel the button is in the controls' column, which scrolls)
                    let canvas = self.cube_view.seen_canvas;
                    if button.bottom() > canvas.bottom() {
                        let at = egui::pos2(button.center().x, canvas.center().y);
                        self.roi_edit.events.extend([
                            Event::PointerMoved(at),
                            Event::MouseWheel {
                                unit: egui::MouseWheelUnit::Point,
                                delta: egui::vec2(0.0, canvas.center().y - button.center().y),
                                phase: egui::TouchPhase::Move,
                                modifiers: egui::Modifiers::NONE,
                            },
                        ]);
                        d.wait = 30;
                        return None;
                    }
                    let press = |pressed| Event::PointerButton {
                        pos: button.center(),
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: egui::Modifiers::NONE,
                    };
                    self.roi_edit.events.extend([Event::PointerMoved(button.center()), press(true), press(false)]);
                    d.phase = 3;
                    d.wait = 6;
                    return None;
                }
                let png = d.dir.join("cube.png");
                if d.phase == 3 {
                    if self.cube_export.dialog != Some(Of::Cube) {
                        return fail("the Export button opened no dialog");
                    }
                    self.cube_export.dialog = None;
                    self.roi_edit.events.push(Event::PointerGone);
                    (d.camera, d.date) = (self.cube_view.camera, self.display.t);
                    self.cube_export.o = Options { png_size: 0, ..Options::default() };
                    let target = png.to_string_lossy().into_owned();
                    if self.start_cube_export(Of::Cube, target, ctx).is_none() {
                        return fail("the PNG did not start");
                    }
                    d.phase = 4;
                    return None;
                }
                if !ended(self) {
                    return None;
                }
                if done(self).0 != ExportState::Done {
                    return fail(&format!("the PNG: {:?}", done(self)));
                }
                let (w, h, pixels) = match read_png(&png) {
                    Ok(p) => p,
                    Err(e) => return fail(&e),
                };
                let seen = self.cube_export.seen.as_ref()?;
                let ([bx, by, bw, bh], size) = (seen.layout.block, seen.layout.size);
                let (sw, sh, screen) = self.cube_test_front()?;
                if [w, h] != size || [sw as usize, sh as usize] != [bw, bh] {
                    return fail(&format!("the PNG {w} x {h} for {size:?}, its block {bw} x {bh} of {sw} x {sh}"));
                }
                let (mut compared, mut other) = (0, 0);
                for y in 0..bh {
                    for x in 0..bw {
                        let p = (by + y) * w + bx + x;
                        if seen.alpha[p] == 0 {
                            compared += 1;
                            other += usize::from(pixels[p * 4..p * 4 + 3] != screen[(y * bw + x) * 4..][..3]);
                        }
                    }
                }
                if compared < bw * bh / 2 || other > 0 {
                    return fail(&format!("of {compared} pixels of the block, {other} are not the screen's"));
                }
                println!("    a PNG of {w} x {h}: {compared} pixels of its block as on screen");
                next(st, d, "the cube as a picture");
            }
            481 | 482 => {
                let dates = stage == 482;
                let gif = d.dir.join(if dates { "dates.gif" } else { "turn.gif" });
                if d.phase == 0 {
                    (d.camera, d.date) = (self.cube_view.camera, self.display.t);
                    self.cube_export.o =
                        Options { motion: usize::from(dates), seconds: if dates { 2.0 } else { 1.0 }, ..small };
                    let target = gif.to_string_lossy().into_owned();
                    if self.start_cube_export(Of::Cube, target, ctx).is_none() {
                        return fail("the GIF did not start");
                    }
                    d.phase = 1;
                    return None;
                }
                if !ended(self) {
                    return None;
                }
                if done(self).0 != ExportState::Done {
                    return fail(&format!("the GIF: {:?}", done(self)));
                }
                let g = match crate::gif::decode(&gif.to_string_lossy()) {
                    Ok(g) => g,
                    Err(e) => return fail(&e),
                };
                let f: Vec<&Vec<u8>> = g.frames.iter().map(|f| &f.1).collect();
                if !back(self, d) {
                    return fail("the camera, the date or the cut were not put back");
                }
                if dates {
                    // 6 dates in 12 frames: each twice, the block taller date after date
                    let bg = f[0][(g.w * g.h - 1) * 4..][..3].to_vec();
                    let drawn = |f: &[u8]| f.chunks(4).filter(|p| p[..3] != bg[..]).count();
                    if f.len() != 2 * DATES || f[0] != f[1] || apart(f[0], f[2]) == 0.0 {
                        return fail(&format!("{} frames of the dates", f.len()));
                    }
                    let (first, last) = (drawn(f[0]), drawn(f[f.len() - 1]));
                    if last <= first + first / 20 {
                        return fail(&format!("the cut did not rise: {first} pixels drawn, then {last}"));
                    }
                    println!(
                        "    dates: {} frames, {first} pixels drawn at the first date, {last} at the last",
                        f.len()
                    );
                } else {
                    let steps: Vec<f64> = (0..f.len()).map(|k| apart(f[k], f[(k + 1) % f.len()])).collect();
                    let (least, most) = steps.iter().fold((f64::MAX, 0f64), |(a, b), &s| (a.min(s), b.max(s)));
                    if f.len() != 6 || apart(f[0], f[3]) == 0.0 || least <= 0.0 || steps[5] > 2.0 * most {
                        return fail(&format!("{} frames of a turn, steps {steps:?}", f.len()));
                    }
                    println!("    a turn: {} frames, the steps between them {least:.2} to {most:.2}", f.len());
                }
                next(st, d, if dates { "the cube's dates as a GIF" } else { "the cube's turn as a GIF" });
            }
            483 => {
                let gif = d.dir.join("cancelled.gif");
                let mp4 = d.dir.join("turn.mp4");
                if d.phase == 0 {
                    (d.camera, d.date) = (self.cube_view.camera, self.display.t);
                    self.cube_export.o = Options { motion: 2, seconds: 10.0, ..small };
                    let target = gif.to_string_lossy().into_owned();
                    if self.start_cube_export(Of::Cube, target, ctx).is_none() {
                        return fail("the export to cancel did not start");
                    }
                    d.phase = 1;
                    return None;
                }
                if d.phase == 1 {
                    if self.cube_export.frame()? < 2 {
                        return None;
                    }
                    let job = self.exports.last()?;
                    job.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                    d.phase = 2;
                    return None;
                }
                if !ended(self) {
                    return None;
                }
                if d.phase == 2 {
                    let part = d.dir.join("cancelled.gif.part");
                    if done(self).0 != ExportState::Cancelled || gif.exists() || part.exists() || !back(self, d) {
                        return fail(&format!("a cancel: {:?}, a file left, or the view not put back", done(self).0));
                    }
                    println!("    cancelled: no file, the camera and the date as they were");
                    if self.find_ffmpeg().is_empty() {
                        println!("    no ffmpeg: no MP4");
                    } else {
                        self.cube_export.o = Options { format: 1, ..small };
                        let target = mp4.to_string_lossy().into_owned();
                        if self.start_cube_export(Of::Cube, target, ctx).is_none() {
                            return fail("the MP4 did not start");
                        }
                        d.phase = 3;
                        return None;
                    }
                } else {
                    let bytes = std::fs::metadata(&mp4).map_or(0, |m| m.len());
                    if done(self).0 != ExportState::Done || bytes < 500 {
                        return fail(&format!("the MP4: {:?}, {bytes} bytes", done(self)));
                    }
                    println!("    an MP4 of {bytes} bytes");
                }
                next(st, d, "the cube's export cancelled, and as video");
            }
            484 => {
                let png = d.dir.join("terrain.png");
                let gif = d.dir.join("terrain.gif");
                if d.phase == 0 {
                    (self.analysis.show, self.analysis.tab, self.analysis.focus) =
                        (true, crate::terrain_view::TAB, true);
                    self.terrain_test_choose(Source::File(d.dir.join("dem.tif")));
                    d.phase = 1;
                    d.wait = 5;
                    return None;
                }
                if d.phase == 1 {
                    if !self.terrain_test_drawn() {
                        return None;
                    }
                    self.cube_export.o = Options { png_size: 0, ..Options::default() };
                    let target = png.to_string_lossy().into_owned();
                    if self.start_cube_export(Of::Terrain, target, ctx).is_none() {
                        return fail("the terrain's PNG did not start");
                    }
                    d.phase = 2;
                    return None;
                }
                if !ended(self) {
                    return None;
                }
                if done(self).0 != ExportState::Done {
                    return fail(&format!("the terrain's export: {:?}", done(self)));
                }
                if d.phase == 2 {
                    let (w, h, pixels) = match read_png(&png) {
                        Ok(p) => p,
                        Err(e) => return fail(&e),
                    };
                    let size = self.cube_export.seen.as_ref()?.layout.size;
                    let bg = pixels[(w * h - 1) * 4..][..3].to_vec();
                    let drawn = pixels.chunks(4).filter(|p| p[..3] != bg[..]).count();
                    if [w, h] != size || drawn < w * h / 10 {
                        return fail(&format!("the terrain's PNG {w} x {h}, {drawn} pixels drawn"));
                    }
                    println!("    the terrain's PNG of {w} x {h}");
                    (d.camera, d.date) = (self.terrain_view.camera, self.display.t);
                    self.cube_export.o = Options { motion: 2, ..small };
                    let target = gif.to_string_lossy().into_owned();
                    if self.start_cube_export(Of::Terrain, target, ctx).is_none() {
                        return fail("the terrain's GIF did not start");
                    }
                    d.phase = 3;
                    return None;
                }
                let g = match crate::gif::decode(&gif.to_string_lossy()) {
                    Ok(g) => g,
                    Err(e) => return fail(&e),
                };
                let moved = g.frames.len() == 6 && apart(&g.frames[0].1, &g.frames[3].1) > 0.0;
                if !moved || self.terrain_view.camera != d.camera || self.display.t != d.date {
                    return fail(&format!("the terrain's GIF of {} frames, or the view not put back", g.frames.len()));
                }
                println!("    the terrain's GIF of {} frames", g.frames.len());
                next(st, d, "the terrain as a picture and a GIF");
            }
            _ => {
                if d.phase == 0 {
                    self.cube_export.o = Options::default();
                    self.show_exports = false;
                    self.analysis.show = false;
                    self.roi_edit.test_pointer = false;
                    for k in (d.layers..self.layers.len()).rev() {
                        self.remove_layer(k, ctx);
                    }
                    if d.active < self.layers.len() && d.active != self.active {
                        self.set_active(d.active, ctx);
                    }
                    let _ = std::fs::remove_dir_all(&d.dir);
                }
                println!("[{:5.1} s] the export's layers and files removed", t0.elapsed().as_secs_f64());
                st.stage = 299;
            }
        }
        None
    }
}
