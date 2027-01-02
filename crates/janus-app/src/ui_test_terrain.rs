//! `--selftest-ui` stages 460-465: Analysis > Terrain, driven by synthetic pointer events on data the test writes
//! itself: three dates of 96 x 80 pixels of 30 m in UTM 23S whose value follows the elevation, a DEM of two hills (a
//! file: nothing is downloaded) and a raster of classes by height on the same grid. 460 writes and opens the series;
//! 461 tries a file that is not there, a DEM elsewhere and a reading cancelled, then gives the tab the DEM (nothing is
//! read before one is chosen) and checks its range and the numbers beside it; 462 turns
//! the surface by a drag, resets it by a double click and sets the exaggeration; 463 hovers a pixel from above (its
//! elevation, slope and value), pins it from the menu and changes the date (the picture changes, the elevation is not
//! read again); 464 opens the classes (the DEM of the grid remembered) and checks the class of each height; 465 closes
//! the tab, removes the layers and ends the test (299).

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use egui::{Event, PointerButton, Pos2, pos2, vec2};
use janus_cube::multidim::format_g;
use janus_gpu::cube3d::Camera;

use super::UiTest;
use crate::app::State;
use crate::classes::ClassState;
use crate::terrain_view::{Source, TAB};

const W: usize = 96;
const H: usize = 80;
/// The pixel hovered and pinned.
const AT: (usize, usize) = (24, 30);

#[derive(Default)]
struct Data {
    dir: PathBuf,
    layers: usize,
    active: usize,
    phase: u8,
    wait: usize,
    /// the image's key and a screen point, carried between frames
    key: u64,
    point: [f32; 2],
}

static DATA: Mutex<Option<Data>> = Mutex::new(None);

fn elevation(x: usize, y: usize) -> f32 {
    let hill = |cx: f64, cy: f64, a: f64, s: f64| {
        a * (-((x as f64 - cx).powi(2) + (y as f64 - cy).powi(2)) / (2.0 * s * s)).exp()
    };
    (300.0 + hill(30.0, 36.0, 420.0, 11.0) + hill(66.0, 48.0, 360.0, 10.0)).round() as f32
}

fn value(t: usize, x: usize, y: usize) -> f32 {
    elevation(x, y) / 1000.0 + 0.125 * t as f32
}

fn class(x: usize, y: usize) -> u8 {
    let e = elevation(x, y);
    if e < 390.0 {
        1
    } else if e < 560.0 {
        2
    } else {
        3
    }
}

/// A GeoTIFF of one band on the test's grid; `table`: the classes' colours, set before the pixels are written.
fn create<T: gdal::raster::GdalType + Copy>(
    path: &Path,
    data: Vec<T>,
    table: Option<&gdal::raster::ColorTable>,
) -> Result<(), String> {
    let e = |e: gdal::errors::GdalError| format!("{}: {e}", path.display());
    let drv = gdal::DriverManager::get_driver_by_name("GTiff").map_err(e)?;
    let mut ds = drv.create_with_band_type::<T, _>(path, W, H, 1).map_err(e)?;
    ds.set_geo_transform(&[600000.0, 30.0, 0.0, 7500000.0, 0.0, -30.0]).map_err(e)?;
    let wkt = gdal::spatial_ref::SpatialRef::from_epsg(32723).and_then(|s| s.to_wkt()).map_err(e)?;
    ds.set_projection(&wkt).map_err(e)?;
    let mut band = ds.rasterband(1).map_err(e)?;
    if let Some(table) = table {
        band.set_color_table(table);
    }
    band.write((0, 0), (W, H), &mut gdal::raster::Buffer::new((W, H), data)).map_err(e)
}

/// The dates' files, the DEM and the classes in `dir`.
fn write(dir: &Path) -> Result<(Vec<PathBuf>, PathBuf, PathBuf), String> {
    let all = || (0..W * H).map(|i| (i % W, i / W));
    let mut files = Vec::new();
    for t in 0..3 {
        let path = dir.join(format!("terrain_2020-0{}-01.tif", t + 1));
        create(&path, all().map(|(x, y)| value(t, x, y)).collect(), None)?;
        files.push(path);
    }
    let dem = dir.join("dem.tif");
    create(&dem, all().map(|(x, y)| elevation(x, y)).collect(), None)?;
    // a DEM 500 km west of the image
    let far = dir.join("far.tif");
    create(&far, all().map(|(x, y)| elevation(x, y)).collect(), None)?;
    gdal::Dataset::open_ex(
        &far,
        gdal::DatasetOptions { open_flags: gdal::GdalOpenFlags::GDAL_OF_UPDATE, ..Default::default() },
    )
    .and_then(|mut ds| ds.set_geo_transform(&[100000.0, 30.0, 0.0, 7500000.0, 0.0, -30.0]))
    .map_err(|e| e.to_string())?;
    let classes = dir.join("classes.tif");
    let mut table = gdal::raster::ColorTable::new(gdal::raster::PaletteInterpretation::Rgba);
    for (k, [r, g, b]) in [[0, 0, 0], [40, 120, 40], [220, 180, 60], [150, 90, 60]].iter().enumerate() {
        table.set_color_entry(k as u16, &gdal::raster::ColorEntry::rgba(*r, *g, *b, 255));
    }
    create(&classes, all().map(|(x, y)| class(x, y)).collect(), Some(&table))?;
    Ok((files, dem, classes))
}

fn press(pos: Pos2, button: PointerButton, pressed: bool) -> Event {
    Event::PointerButton { pos, button, pressed, modifiers: egui::Modifiers::NONE }
}

impl State {
    pub(super) fn test_terrain(&mut self, st: &mut UiTest, t0: Instant, ctx: &egui::Context) -> Option<i32> {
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
        let point = pos2(d.point[0], d.point[1]);
        match stage {
            460 => {
                if d.phase == 0 {
                    let stamp =
                        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
                    d.dir = std::env::temp_dir().join(format!("janus-selftest-terrain-{stamp}"));
                    let _ = std::fs::create_dir_all(&d.dir);
                    let files = match write(&d.dir) {
                        Ok(f) => f.0,
                        Err(e) => return fail(&format!("the test's data could not be written: {e}")),
                    };
                    (d.layers, d.active) = (self.layers.len(), self.active);
                    self.open_inputs(files.iter().map(|f| f.to_string_lossy().into_owned()).collect(), true, ctx);
                    d.phase = 1;
                    st.since = Some(Instant::now());
                    return None;
                }
                let k = self.layers.len().saturating_sub(1);
                if self.layers.len() <= d.layers || !crate::ui_test::loaded(self.layer_session(k)) {
                    return None;
                }
                self.set_active(k, ctx);
                (self.analysis.show, self.analysis.tab, self.analysis.focus) = (true, TAB, true);
                self.zeit.show_tasks = false;
                self.roi_edit.test_pointer = true;
                self.terrain_view.camera = Camera::isometric();
                self.set_date(0);
                next(st, d, "the terrain on a series of 3 dates");
            }
            461 => {
                if d.phase == 0 {
                    if self.shown_analysis_tab() != TAB {
                        let why = self.analysis_tab_unavailable(TAB);
                        return fail(&format!("the Terrain tab is not there: {why:?}"));
                    }
                    d.phase = 1;
                    d.wait = 10;
                    return None;
                }
                if d.phase == 1 {
                    if self.terrain_test_scene(ctx).is_some() {
                        return fail("an elevation was read before one was chosen");
                    }
                    self.terrain_test_choose(Source::File(d.dir.join("missing.tif")));
                    d.phase = 2;
                    return None;
                }
                if d.phase == 2 {
                    let e = self.terrain_test_error()?;
                    if !e.contains("does not exist") || self.terrain_test_scene(ctx).is_some() {
                        return fail(&format!("a file that is not there: {e}"));
                    }
                    println!("    a missing file: {e}");
                    self.terrain_test_choose(Source::File(d.dir.join("far.tif")));
                    d.phase = 3;
                    d.wait = 2;
                    return None;
                }
                if d.phase == 3 {
                    let e = self.terrain_test_error()?;
                    if e.contains("does not exist") || self.terrain_test_scene(ctx).is_some() {
                        return fail(&format!("a DEM elsewhere: {e}"));
                    }
                    println!("    a DEM elsewhere: {e}");
                    self.terrain_test_hold(true);
                    self.terrain_test_choose(Source::File(d.dir.join("dem.tif")));
                    d.phase = 4;
                    d.wait = 10;
                    return None;
                }
                if d.phase == 4 {
                    let (reading, at, _) = self.terrain_test_reading()?;
                    if !reading || self.terrain_test_error().is_some() {
                        return fail("no reading to cancel");
                    }
                    self.roi_edit.events.extend([
                        Event::PointerMoved(at),
                        press(at, PointerButton::Primary, true),
                        press(at, PointerButton::Primary, false),
                    ]);
                    d.phase = 5;
                    d.wait = 10;
                    return None;
                }
                if d.phase == 5 {
                    let (reading, _, chosen) = self.terrain_test_reading()?;
                    self.terrain_test_hold(false);
                    if reading || chosen || self.terrain_test_scene(ctx).is_some() {
                        return fail(&format!("Cancel: still reading {reading}, still chosen {chosen}"));
                    }
                    println!("    a reading cancelled");
                    self.terrain_test_choose(Source::File(d.dir.join("dem.tif")));
                    d.phase = 6;
                    return None;
                }
                if self.terrain_test_error().is_some() {
                    return fail("the error stayed after another choice");
                }
                let (x, [lo, hi], automatic) = self.terrain_test_scene(ctx)?;
                if !self.terrain_test_drawn() {
                    return None;
                }
                let numbers = self.terrain_test_numbers()?.1;
                let all = || (0..W * H).map(|i| elevation(i % W, i / W));
                let (min, max) = all().fold((f32::MAX, f32::MIN), |(a, b), v| (a.min(v), b.max(v)));
                if (lo, hi) != (min, max) || x != automatic {
                    return fail(&format!("elevation {lo} to {hi} (expected {min} to {max}), exaggeration {x}"));
                }
                let Some((r2, n)) = numbers.r2 else { return fail("no R2") };
                if (r2 - 1.0).abs() > 1e-6 || n != W * H || numbers.by_aspect.n.contains(&0) {
                    return fail(&format!("R2 {r2} over {n}, by aspect {:?}", numbers.by_aspect.n));
                }
                println!("    {lo:.0} to {hi:.0} m drawn {x:.1}x, R2 {r2:.3} over {n} pixels");
                next(st, d, "the DEM from a file, the values beside it");
            }
            462 => {
                let c = self.terrain_view.seen_canvas.center();
                match d.phase {
                    0 => {
                        self.roi_edit.events.extend([Event::PointerMoved(c), press(c, PointerButton::Primary, true)]);
                        d.phase = 1;
                        d.wait = 2;
                    }
                    1 => {
                        self.roi_edit.events.push(Event::PointerMoved(c + vec2(60.0, -30.0)));
                        d.phase = 2;
                        d.wait = 3;
                    }
                    2 => {
                        self.roi_edit.events.push(press(c + vec2(60.0, -30.0), PointerButton::Primary, false));
                        d.phase = 3;
                        d.wait = 3;
                    }
                    3 => {
                        let camera = self.terrain_view.camera;
                        let iso = Camera::isometric();
                        if camera.azimuth == iso.azimuth || camera.elevation >= iso.elevation {
                            return fail(&format!("a drag did not turn the surface: {camera:?}"));
                        }
                        // (egui counts clicks by time: the drag long past)
                        if st.since.is_some_and(|s| s.elapsed().as_secs_f64() < 1.0) {
                            return None;
                        }
                        println!("    turned to {:.0}, {:.0}", camera.azimuth, camera.elevation);
                        self.roi_edit.events.extend([
                            Event::PointerMoved(c),
                            press(c, PointerButton::Primary, true),
                            press(c, PointerButton::Primary, false),
                        ]);
                        d.phase = 4;
                    }
                    4 => {
                        self.roi_edit
                            .events
                            .extend([press(c, PointerButton::Primary, true), press(c, PointerButton::Primary, false)]);
                        d.phase = 5;
                        d.wait = 4;
                    }
                    5 => {
                        if self.terrain_view.camera != Camera::isometric() {
                            return fail("a double click did not reset the view");
                        }
                        self.terrain_view.apply("ex=3");
                        d.phase = 6;
                        d.wait = 3;
                    }
                    _ => {
                        let (x, ..) = self.terrain_test_scene(ctx)?;
                        if !self.terrain_test_drawn() {
                            return None;
                        }
                        if x != 3.0 {
                            return fail(&format!("the exaggeration is {x}, not 3"));
                        }
                        self.terrain_view.camera = Camera::top();
                        next(st, d, "turned, reset by a double click, drawn 3x");
                    }
                }
            }
            463 => {
                if !self.terrain_test_drawn() && d.phase != 3 {
                    return None;
                }
                let p = AT.1 * W + AT.0;
                let tip = |this: &State| this.terrain_view.seen_tip.clone();
                match d.phase {
                    0 => {
                        let (at, e) = self.terrain_test_point(ctx, AT.0, AT.1)?;
                        if e != elevation(AT.0, AT.1) {
                            return fail(&format!("the elevation at the point is {e}"));
                        }
                        d.point = [at.x, at.y];
                        self.roi_edit.events.push(Event::PointerMoved(at));
                        d.phase = 1;
                        d.wait = 4;
                    }
                    1 | 5 => {
                        let t = self.display.t;
                        let lines = tip(self);
                        let want = [
                            format!("col {}  row {}", AT.0, AT.1),
                            format!("elevation {:.0} m", elevation(AT.0, AT.1)),
                            format!("value {}", format_g(f64::from(value(t, AT.0, AT.1)), 6)),
                        ];
                        let slope = lines.iter().any(|l| l.starts_with("slope ") && l.contains("facing"));
                        if !slope || !want.iter().all(|w| lines.contains(w)) {
                            return fail(&format!("the pointer on pixel {p}: {lines:?}, expected {want:?}"));
                        }
                        println!("    hover: {}", lines.join(", "));
                        if d.phase == 1 {
                            d.phase = 2;
                        } else {
                            next(st, d, "hover, a pin from the menu, another date");
                        }
                    }
                    2 => {
                        self.roi_edit.events.extend([
                            Event::PointerMoved(point),
                            press(point, PointerButton::Secondary, true),
                            press(point, PointerButton::Secondary, false),
                        ]);
                        d.phase = 3;
                        d.wait = 6;
                    }
                    3 => {
                        let pin = self.terrain_view.seen_pin.center();
                        self.roi_edit.events.extend([
                            Event::PointerMoved(pin),
                            press(pin, PointerButton::Primary, true),
                            press(pin, PointerButton::Primary, false),
                        ]);
                        d.phase = 4;
                        d.wait = 4;
                    }
                    _ => {
                        if !self.series.pins.iter().any(|q| (q.x, q.y) == AT) {
                            return fail("\"Pin here\" made no pin");
                        }
                        self.clear_pins();
                        d.key = self.terrain_test_numbers()?.0;
                        self.set_date(2);
                        self.map.dirty = true;
                        self.roi_edit.events.push(Event::PointerMoved(point));
                        d.phase = 5;
                        d.wait = 8;
                        return None;
                    }
                }
                if d.phase == 5 && self.terrain_test_numbers().is_some_and(|n| n.0 == d.key) {
                    return fail("the date changed and the picture of the map did not");
                }
            }
            464 => {
                if d.phase == 0 {
                    self.open_inputs(vec![d.dir.join("classes.tif").to_string_lossy().into_owned()], true, ctx);
                    d.phase = 1;
                    st.since = Some(Instant::now());
                    return None;
                }
                if d.phase == 1 {
                    let k = self.layers.len() - 1;
                    if self.layers.len() < d.layers + 2 || !crate::ui_test::loaded(self.layer_session(k)) {
                        return None;
                    }
                    self.set_active(k, ctx);
                    d.phase = 2;
                    d.wait = 4;
                    return None;
                }
                if self.classes.state != ClassState::On || !self.terrain_test_drawn() {
                    return None;
                }
                let numbers = self.terrain_test_numbers()?.1;
                let bands = &numbers.bands;
                if bands.is_empty() {
                    return None;
                }
                if bands.len() != 5 || bands[0].class != 1 || bands[4].class != 3 || bands[4].share != 1.0 {
                    return fail(&format!("the classes by elevation: {bands:?}"));
                }
                println!("    classes by elevation: {:?}", bands.iter().map(|b| b.class).collect::<Vec<_>>());
                next(st, d, "the classes on the same DEM, remembered for their grid");
            }
            _ => {
                match d.phase {
                    0 => {
                        // (the panel closed: a single date has no other tab to go to)
                        self.analysis.show = false;
                        d.phase = 1;
                        d.wait = 4;
                        return None;
                    }
                    1 => {
                        if self.terrain_test_drawn() || self.terrain_test_numbers().is_some() {
                            return fail("the tab closed kept its picture");
                        }
                        self.analysis.show = true;
                        for k in (d.layers..self.layers.len()).rev() {
                            self.remove_layer(k, ctx);
                        }
                        if d.active < self.layers.len() && d.active != self.active {
                            self.set_active(d.active, ctx);
                        }
                        let _ = std::fs::remove_dir_all(&d.dir);
                    }
                    _ => {}
                }
                println!("[{:5.1} s] the tab closed, the layers and files removed", t0.elapsed().as_secs_f64());
                st.stage = 299;
            }
        }
        None
    }
}
