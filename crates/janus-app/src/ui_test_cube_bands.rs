//! `--selftest-ui` stage 490: the bands of one image in the Cube tab, on a stack the test writes itself: four bands
//! of very different scales with the same pattern, one with a hole. The bands are plates, the first on top; seen
//! from above, cut at each band, they are the same picture (each in its own range, not one flat colour); a click on a
//! plate goes to its band; the views that compare dates and the filter are off; Gaps shows the hole alone. Then the
//! layer is removed and the test ends (299).

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use egui::{Event, PointerButton, Pos2};

use super::UiTest;
use crate::app::State;
use crate::cube_quantity::View;

const W: usize = 64;
const H: usize = 48;
/// Each band's name, and its values: the pattern (0 to 1) times the second, from the first.
const BANDS: [(&str, f32, f32); 4] =
    [("ndvi", -0.2, 1.0), ("elevation", 200.0, 1600.0), ("rain", 900.0, 1300.0), ("slope", 0.0, 45.0)];
/// The hole of the third band: columns and rows.
const HOLE: [usize; 4] = [20, 12, 40, 32];

#[derive(Default)]
struct Data {
    dir: PathBuf,
    layers: usize,
    active: usize,
    phase: u8,
    wait: usize,
    /// the picture from above of the first band
    first: Vec<u8>,
    band: usize,
}

static DATA: Mutex<Option<Data>> = Mutex::new(None);

fn write(path: &Path) -> Result<(), String> {
    use gdal::Metadata;
    let e = |e: gdal::errors::GdalError| format!("{}: {e}", path.display());
    let drv = gdal::DriverManager::get_driver_by_name("GTiff").map_err(e)?;
    let mut ds = drv.create_with_band_type::<f32, _>(path, W, H, BANDS.len()).map_err(e)?;
    ds.set_geo_transform(&[600000.0, 30.0, 0.0, 7500000.0, 0.0, -30.0]).map_err(e)?;
    let wkt = gdal::spatial_ref::SpatialRef::from_epsg(32723).and_then(|s| s.to_wkt()).map_err(e)?;
    ds.set_projection(&wkt).map_err(e)?;
    for (k, &(name, from, by)) in BANDS.iter().enumerate() {
        let data = (0..W * H).map(|i| {
            let (x, y) = (i % W, i / W);
            if k == 2 && (HOLE[0]..HOLE[2]).contains(&x) && (HOLE[1]..HOLE[3]).contains(&y) {
                f32::NAN
            } else {
                from + by * (x as f32 / (W - 1) as f32 + y as f32 / (H - 1) as f32) / 2.0
            }
        });
        let mut band = ds.rasterband(k + 1).map_err(e)?;
        band.set_description(name).map_err(e)?;
        band.set_no_data_value(Some(f64::NAN)).map_err(e)?;
        band.write((0, 0), (W, H), &mut gdal::raster::Buffer::new((W, H), data.collect())).map_err(e)?;
    }
    Ok(())
}

/// The share of the pixels that are not the picture's corner's colour (the background).
fn drawn(px: &[u8]) -> f64 {
    let pixels = px.as_chunks::<4>().0;
    let bg = pixels[0];
    pixels.iter().filter(|p| (0..3).any(|c| p[c].abs_diff(bg[c]) > 2)).count() as f64 / pixels.len() as f64
}

impl State {
    pub(super) fn test_cube_bands(&mut self, st: &mut UiTest, t0: Instant, ctx: &egui::Context) -> Option<i32> {
        let stage = st.stage;
        let fail = |what: &str| {
            println!("FAIL (stage {stage}): {what}");
            Some(1)
        };
        ctx.request_repaint();
        let mut guard = DATA.lock().unwrap();
        let d = guard.get_or_insert_with(Data::default);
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
        match d.phase {
            0 => {
                let stamp =
                    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
                d.dir = std::env::temp_dir().join(format!("janus-selftest-bands-{stamp}"));
                let _ = std::fs::create_dir_all(&d.dir);
                (d.layers, d.active) = (self.layers.len(), self.active);
                let path = d.dir.join("bands.tif");
                if let Err(e) = write(&path) {
                    return fail(&format!("the test's data could not be written: {e}"));
                }
                self.open_inputs(vec![path.to_string_lossy().into_owned()], true, ctx);
                d.phase = 1;
                st.since = Some(Instant::now());
            }
            1 => {
                let k = self.layers.len().saturating_sub(1);
                if self.layers.len() <= d.layers || !crate::ui_test::loaded(self.layer_session(k)) {
                    return None;
                }
                self.set_active(k, ctx);
                if !self.session.as_ref().is_some_and(|s| s.info.stack && s.info.t() == BANDS.len()) {
                    return None;
                }
                (self.analysis.show, self.analysis.tab, self.analysis.focus) = (true, crate::cube_view::TAB, true);
                // (asked for a view and a filter a stack does not have)
                self.cube_view.apply("anomaly,top,range=0:1");
                self.zeit.show_tasks = false;
                self.roi_edit.test_pointer = true;
                self.set_date(0);
                (d.phase, d.wait) = (2, 10);
            }
            2 => {
                let seen = self.cube_test_bands(ctx)?;
                // (the first band's plate on top: the last from the bottom)
                if !seen.plates || seen.axis != [3, 2, 1, 0] || seen.view != View::Values || seen.filtered {
                    return fail(&format!(
                        "the stack's block: plates {}, axis {:?}, {:?}, filtered {}",
                        seen.plates, seen.axis, seen.view, seen.filtered
                    ));
                }
                for (&(name, from, by), &[lo, hi]) in BANDS.iter().zip(&seen.ranges) {
                    let [a, b] = [(lo - from) / by, (hi - from) / by];
                    if !(0.0..0.2).contains(&a) || !(0.8..=1.0).contains(&b) {
                        return fail(&format!("the range of {name}: {lo} to {hi}"));
                    }
                }
                println!("    ranges {:?}", seen.ranges);
                self.cube_view.apply("values,cut");
                (d.phase, d.wait, d.band) = (3, 10, 0);
            }
            3 => {
                if self.display.t != d.band || self.cube_test_bands(ctx).is_none() {
                    return None;
                }
                let px = self.cube_test_picture()?;
                if d.band == 0 {
                    let mut colours: Vec<&[u8]> = px.chunks(4).collect();
                    colours.sort_unstable();
                    colours.dedup();
                    if colours.len() < 30 || drawn(&px) < 0.1 {
                        return fail(&format!("the first band's plate: {} colours", colours.len()));
                    }
                    d.first = px;
                } else if d.band != 2 {
                    let (a, b) = (d.first.as_chunks::<4>().0, px.as_chunks::<4>().0);
                    let other = a.iter().zip(b).filter(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) > 6)).count() as f64;
                    if a.len() != b.len() || other / a.len() as f64 > 0.02 {
                        return fail(&format!("band {} is not in the colours of band 1: {other} pixels", d.band + 1));
                    }
                }
                d.band += 1;
                if d.band < BANDS.len() {
                    self.set_date(d.band);
                    d.wait = 10;
                    return None;
                }
                println!("    each band from above in its own range");
                self.cube_view.apply("iso");
                self.cube_view.cut = false;
                self.set_date(0);
                (d.phase, d.wait) = (4, 10);
            }
            4 => {
                self.cube_test_bands(ctx)?;
                let (p, band) = self.cube_test_plate(ctx, self.display.t)?;
                let Some((_, _, lines)) = self.cube_test_voxel(ctx, p) else { return fail("no voxel") };
                if !lines.iter().any(|l| l == BANDS[band].0)
                    || !lines.iter().any(|l| l.starts_with("colours of this band: "))
                {
                    return fail(&format!("the voxel's lines: {lines:?}"));
                }
                d.band = band;
                self.roi_edit.events.extend(click(p));
                (d.phase, d.wait) = (5, 8);
            }
            5 => {
                if self.display.t != d.band {
                    return fail(&format!("the click on band {} gave {}", d.band + 1, self.display.t + 1));
                }
                self.cube_view.apply("gaps,top");
                (d.phase, d.wait) = (6, 10);
            }
            6 => {
                self.cube_test_bands(ctx)?;
                let (gaps, whole) = (drawn(&self.cube_test_picture()?), drawn(&d.first));
                // the hole's share of the image
                let hole = ((HOLE[2] - HOLE[0]) * (HOLE[3] - HOLE[1])) as f64 / (W * H) as f64;
                if (gaps / whole - hole).abs() > 0.03 {
                    return fail(&format!("Gaps draws {:.3} of the image, the hole is {hole:.3}", gaps / whole));
                }
                println!("    Gaps draws the hole alone");
                (self.cube_view.view, self.cube_view.cut) = (View::Values, false);
                self.cube_view.camera = janus_gpu::cube3d::Camera::isometric();
                self.analysis.show = false;
                self.roi_edit.test_pointer = false;
                for k in (d.layers..self.layers.len()).rev() {
                    self.remove_layer(k, ctx);
                }
                if d.active < self.layers.len() && d.active != self.active {
                    self.set_active(d.active, ctx);
                }
                let _ = std::fs::remove_dir_all(&d.dir);
                println!("[{:5.1} s] the bands of a stack as plates", t0.elapsed().as_secs_f64());
                st.stage = 299;
            }
            _ => {}
        }
        None
    }
}
