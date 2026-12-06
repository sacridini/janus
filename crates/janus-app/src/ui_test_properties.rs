//! `--selftest-ui` stage 422 (it runs in the chain after the ruler's 421, on the same series, with the same letters
//! as the rest): the layer properties (properties.rs). The active series' Properties are read (on a thread) and
//! their size, CRS and gdalinfo text ("Driver:") must be there; the same for the first vector layer, if one is
//! open; then the window is closed.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use super::UiTest;
use crate::app::State;

/// Where the stage is: the step and when the reading started.
static AT: Mutex<(usize, Option<Instant>)> = Mutex::new((0, None));

impl State {
    pub(super) fn test_properties(&mut self, st: &mut UiTest, t0: Instant, ctx: &egui::Context) -> Option<i32> {
        let stage = st.stage;
        let fail = |what: &str| {
            println!("FAIL (stage {stage}): {what}");
            Some(1)
        };
        let (step, started) = *AT.lock().unwrap();
        match step {
            0 | 2 => {
                egui::Popup::close_all(ctx);
                if step == 0 {
                    if self.session.is_none() || self.map_view_mode() {
                        return fail("a series should be active on its own map");
                    }
                    self.open_properties_active(ctx);
                } else {
                    self.open_properties_vector(0, ctx);
                }
                if !self.props.show
                    || !self.props.reading() && self.props.info().is_none() && self.props.error().is_none()
                {
                    return fail("Properties should open its window and start reading");
                }
                *AT.lock().unwrap() = (step + 1, Some(Instant::now()));
            }
            1 | 3 => {
                if self.props.reading() {
                    if started.is_some_and(|s| s.elapsed() > Duration::from_secs(60)) {
                        return fail("the properties were not read in 60 s");
                    }
                    return None;
                }
                if let Some(e) = self.props.error() {
                    return fail(&format!("the properties could not be read: {e}"));
                }
                let Some(i) = self.props.info() else { return fail("nothing was read") };
                let vector = step == 3;
                if i.vector != vector {
                    return fail("the properties are of another kind of layer");
                }
                let what = if vector { "vector layer" } else { "series" };
                if i.summary.size.is_none() && !vector {
                    return fail(&format!("the {what}'s size is missing"));
                }
                if i.summary.crs_wkt.is_empty() || i.crs.name.is_empty() {
                    return fail(&format!("the {what}'s CRS is missing"));
                }
                if !i.in_memory && !i.text.contains("Driver:") {
                    return fail(&format!("the {what}'s gdalinfo text lacks \"Driver:\""));
                }
                if vector && (i.summary.fields.is_empty() && i.summary.features.is_none()) {
                    return fail("the vector layer's fields and features are missing");
                }
                println!(
                    "[{:5.1} s] properties: the {what} read: driver {}, size {:?}, CRS {} ({}), {} bytes of text, {:?} on disk",
                    t0.elapsed().as_secs_f64(),
                    i.summary.driver,
                    i.summary.size,
                    i.crs.name,
                    i.crs.epsg,
                    i.text.len(),
                    i.disk_size
                );
                *AT.lock().unwrap() = (if vector || self.vectors.is_empty() { 4 } else { 2 }, None);
            }
            _ => {
                self.props.show = false;
                *AT.lock().unwrap() = (0, None);
                st.stage = 423; // the stretch modes (423), the detached windows' geometry (413-419), then 299
                st.since = Some(Instant::now());
                st.frames = 0;
            }
        }
        None
    }
}
