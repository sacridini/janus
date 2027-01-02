//! `--selftest-ui` stages 470-473: the cube's "Summary" card on data the test writes itself. 470 opens monthly values
//! of four years (a season, a rise, a gap and one spoilt date) with the card asked for. 471 checks its lines and
//! clicks the suspect date: the map goes there and the block shows anomalies. 472 opens yearly classes (a change for
//! good, an odd date), checks the lines and clicks the most common change: the block shows it. 473 removes the layers
//! and ends the test (299).

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use egui::{Event, PointerButton, Pos2, Rect, pos2};

use super::UiTest;
use crate::app::State;
use crate::classes::ClassState;
use crate::cube_quantity::View;

const W: usize = 40;
const H: usize = 30;
/// The date spoilt: May 2003.
const SPOILT: usize = 28;

#[derive(Default)]
struct Data {
    dir: PathBuf,
    layers: usize,
    active: usize,
    phase: u8,
    wait: usize,
}

static DATA: Mutex<Option<Data>> = Mutex::new(None);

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

/// The values' files and the classes' in `dir`.
fn write(dir: &Path) -> Result<[Vec<PathBuf>; 2], String> {
    let all = || (0..W * H).map(|i| (i % W, i / W));
    let mut values = Vec::new();
    for t in 0..48 {
        let path = dir.join(format!("summary_{}-{:02}-01.tif", 2001 + t / 12, 1 + t % 12));
        let season = 0.3 * (t as f32 % 12.0 / 12.0 * std::f32::consts::TAU).sin();
        let spoilt = if t == SPOILT { -0.6 } else { 0.0 };
        let data = all().map(|(x, y)| {
            let noise = 0.01 * (((t * 31 + x * 17 + y * 7) % 13) as f32 / 6.0 - 1.0);
            // (a corner without three months)
            if x < 10 && y < 10 && (6..9).contains(&t) {
                f32::NAN
            } else {
                0.5 + season + 0.04 * t as f32 / 12.0 + spoilt + noise
            }
        });
        create(&path, data.collect(), None)?;
        values.push(path);
    }
    let mut table = gdal::raster::ColorTable::new(gdal::raster::PaletteInterpretation::Rgba);
    for (k, [r, g, b]) in [[0, 0, 0], [40, 120, 40], [220, 180, 60], [150, 90, 60]].iter().enumerate() {
        table.set_color_entry(k as u16, &gdal::raster::ColorEntry::rgba(*r, *g, *b, 255));
    }
    let mut classes = Vec::new();
    for t in 0..8usize {
        let path = dir.join(format!("classes_{}-01-01.tif", 2001 + t));
        // the west half from 1 to 2 in 2006; in 2003 a square of 3, gone the year after
        let data = all().map(|(x, y)| match (x, y) {
            (30..36, 5..11) if t == 2 => 3u8,
            (..20, _) if t >= 5 => 2,
            _ => 1,
        });
        create(&path, data.collect(), Some(&table))?;
        classes.push(path);
    }
    Ok([values, classes])
}

/// The card is in the controls' column, which scrolls: the wheel over it brings `at` into the tab. True: it is there.
fn in_view(at: Rect, canvas: Rect, events: &mut Vec<Event>) -> bool {
    if at.bottom() <= canvas.bottom() && at.top() >= canvas.top() {
        return true;
    }
    let delta = egui::vec2(0.0, canvas.center().y - at.center().y);
    events.push(Event::PointerMoved(pos2(at.center().x, canvas.center().y)));
    events.push(Event::MouseWheel {
        unit: egui::MouseWheelUnit::Point,
        delta,
        phase: egui::TouchPhase::Move,
        modifiers: egui::Modifiers::NONE,
    });
    false
}

impl State {
    pub(super) fn test_summary(&mut self, st: &mut UiTest, t0: Instant, ctx: &egui::Context) -> Option<i32> {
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
        let click = |p: Pos2| {
            let press = |pressed| Event::PointerButton {
                pos: p,
                button: PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            };
            [Event::PointerMoved(p), press(true), press(false)]
        };
        match stage {
            470 | 472 => {
                let which = usize::from(stage == 472);
                if d.phase == 0 {
                    if stage == 470 {
                        let stamp = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map_or(0, |d| d.as_nanos());
                        d.dir = std::env::temp_dir().join(format!("janus-selftest-summary-{stamp}"));
                        let _ = std::fs::create_dir_all(&d.dir);
                        (d.layers, d.active) = (self.layers.len(), self.active);
                    }
                    let files = match write(&d.dir) {
                        Ok(f) => f,
                        Err(e) => return fail(&format!("the test's data could not be written: {e}")),
                    };
                    let names = files[which].iter().map(|f| f.to_string_lossy().into_owned()).collect();
                    self.open_inputs(names, true, ctx);
                    d.phase = 1;
                    st.since = Some(Instant::now());
                    return None;
                }
                let k = self.layers.len().saturating_sub(1);
                if self.layers.len() <= d.layers + which || !crate::ui_test::loaded(self.layer_session(k)) {
                    return None;
                }
                if d.phase == 1 {
                    self.set_active(k, ctx);
                    (self.analysis.show, self.analysis.tab, self.analysis.focus) = (true, crate::cube_view::TAB, true);
                    // (the values: the card asked for with its button, below)
                    self.cube_view.apply(if stage == 470 { "values" } else { "values,summary" });
                    self.zeit.show_tasks = false;
                    self.roi_edit.test_pointer = true;
                    self.set_date(0);
                    d.phase = 2;
                    d.wait = 10;
                    return None;
                }
                if stage == 470 {
                    next(st, d, "monthly values with the summary asked for");
                    return None;
                }
                if self.classes.state != ClassState::On || !self.cube_settled() {
                    return None;
                }
                let (lines, ms) = self.cube_test_summary()?;
                let line = |name: &str| lines.iter().find(|l| l.0 == name).map_or("", |l| l.1.as_str());
                if d.phase == 2 {
                    for l in lines.iter().filter(|_| d.wait == 0) {
                        println!("    {}: {}", l.0, l.1);
                    }
                    println!("    counted in {ms:.0} ms");
                    if !line("Changed").starts_with("53.0% of the pixels, mostly Class 1 -> Class 2")
                        || line("Undone") != "5.36% of the changes"
                        || !line("Valid").is_empty()
                        || line("Suspect dates") != "2006-01-01: 50.0% changed, 2003-01-01: Class 3 only then"
                    {
                        return fail("the lines of the classes");
                    }
                    let Some(&(_, at)) = self.cube_view.summary.seen_links.iter().filter(|l| l.0 == "Changed").nth(1)
                    else {
                        return fail("no link to the most common change");
                    };
                    if !in_view(at, self.cube_view.seen_canvas, &mut self.roi_edit.events) {
                        d.wait = 30;
                        return None;
                    }
                    self.roi_edit.events.extend(click(at.center()));
                    d.phase = 3;
                    d.wait = 8;
                    return None;
                }
                if self.cube_view.view != View::Change || self.cube_view.pair != [1, 2] {
                    return fail(&format!("the change clicked: {:?} {:?}", self.cube_view.view, self.cube_view.pair));
                }
                next(st, d, "classes: the most common change clicked");
            }
            471 => {
                if !self.cube_view.summary.on {
                    let button = self.cube_view.summary.seen;
                    if self.cube_settled() && button.is_positive() {
                        self.roi_edit.events.extend(click(button.center()));
                        d.wait = 5;
                    }
                    return None;
                }
                if !self.cube_settled() {
                    return None;
                }
                let (lines, ms) = self.cube_test_summary()?;
                let line = |name: &str| lines.iter().find(|l| l.0 == name).map_or("", |l| l.1.as_str());
                if d.phase == 0 {
                    for l in &lines {
                        println!("    {}: {}", l.0, l.1);
                    }
                    println!("    counted in {ms:.0} ms");
                    if !line("Dates").starts_with("48, 2001-01-01 to 2004-12-01")
                        || !line("Valid").starts_with("99.5%")
                        || line("Season").is_empty()
                        || !line("Trend").contains("100.0% of the pixels up")
                        || line("Suspect dates") != "2003-05-01"
                    {
                        return fail("the lines of the values");
                    }
                    let Some(&(_, at)) = self.cube_view.summary.seen_links.iter().find(|l| l.0 == "Suspect dates")
                    else {
                        return fail("no link to the suspect date");
                    };
                    if !in_view(at, self.cube_view.seen_canvas, &mut self.roi_edit.events) {
                        d.wait = 30;
                        return None;
                    }
                    self.roi_edit.events.extend(click(at.center()));
                    d.phase = 1;
                    d.wait = 8;
                    return None;
                }
                if self.display.t != SPOILT || self.cube_view.view != View::Anomaly {
                    return fail(&format!(
                        "the suspect date clicked: date {}, {:?}",
                        self.display.t, self.cube_view.view
                    ));
                }
                next(st, d, "values: the suspect date clicked");
            }
            _ => {
                if d.phase == 0 {
                    self.cube_view.summary.on = false;
                    (self.cube_view.view, self.cube_view.pair) = (View::Values, [-1; 2]);
                    self.analysis.show = false;
                    self.roi_edit.test_pointer = false;
                    for k in (d.layers..self.layers.len()).rev() {
                        self.remove_layer(k, ctx);
                    }
                    if d.active < self.layers.len() && d.active != self.active {
                        self.set_active(d.active, ctx);
                    }
                    let _ = std::fs::remove_dir_all(&d.dir);
                    self.analysis.show = false;
                }
                println!("[{:5.1} s] the summary's layers and files removed", t0.elapsed().as_secs_f64());
                // (then the cube of a stack, 490)
                (st.stage, st.since) = (490, Some(Instant::now()));
            }
        }
        None
    }
}
