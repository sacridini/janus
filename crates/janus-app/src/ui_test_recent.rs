//! `--selftest-ui` stages 425-427 (they run in the chain after the coordinates' 424): File > Open recent (recent.rs).
//! Self-contained, as the recent list by then holds whatever the earlier stages opened: a raster is opened as File >
//! Open does and is the first recent file, as its absolute path; its entry opened again through the menu's function
//! adds a layer that loads and stays the only (first) entry; the layers the stage added are closed and the recent
//! files put back as they were (in memory: the self-test never saves the settings).

use std::time::Instant;

use super::{UiTest, loaded};
use crate::app::State;
use crate::recent::{absolute_input, recent_missing, recent_name};
use crate::settings::RecentEntry;

/// What the stages keep: the recent files, the layers and the active one before them, the entry expected.
#[derive(Default)]
pub struct RecentTest {
    saved: Vec<RecentEntry>,
    layers: usize,
    active: usize,
    entry: Option<RecentEntry>,
}

impl State {
    pub(super) fn test_recent(&mut self, st: &mut UiTest, t0: Instant, ctx: &egui::Context) -> Option<i32> {
        let stage = st.stage;
        let fail = |what: &str| {
            println!("FAIL (stage {stage}): {what}");
            Some(1)
        };
        egui::Popup::close_all(ctx);
        if stage == 425 {
            // a raster the self-test was started with (vector files and projects have their own places)
            let given = self
                .opts
                .inputs
                .iter()
                .find(|p| !janus_geo::vectors::is_vector_path(p) && !crate::project::is_project_file(p))
                .cloned();
            let Some(given) = given else {
                println!("[{:5.1} s] open recent: no raster input to open", t0.elapsed().as_secs_f64());
                return finish(st);
            };
            if self.opening.is_some() {
                return fail("nothing should be opening");
            }
            let r = &mut st.recent;
            r.saved = self.settings.s.recent_files.clone();
            (r.layers, r.active) = (self.layers.len(), self.active);
            r.entry = Some(RecentEntry { vector: false, inputs: vec![absolute_input(&given)] });
            // File > Open
            self.open_inputs(vec![given], true, ctx);
            st.stage = 426;
            st.since = Some(Instant::now());
            return None;
        }
        let (n, entry) = (st.recent.layers, st.recent.entry.clone()?);
        if self.opening.is_some() {
            return None;
        }
        let added = stage - 425;
        if self.layers.len() != n + added {
            return fail(&format!("stage {stage} should have {} layers, not {}", n + added, self.layers.len()));
        }
        if !loaded(self.session.as_ref()) {
            return None;
        }
        let list = &self.settings.s.recent_files;
        if list.first() != Some(&entry) {
            return fail(&format!("the first recent file should be {entry:?}: {:?}", list.first()));
        }
        if list.iter().filter(|e| e.same(&entry)).count() != 1 {
            return fail("the entry should be in the recent files once");
        }
        if let Some(p) = recent_missing(&entry) {
            return fail(&format!("the recent entry's file '{p}' was found missing"));
        }
        if stage == 426 {
            // the menu's click
            let top = list[0].clone();
            self.open_recent(&top, ctx);
            st.stage = 427;
            st.since = Some(Instant::now());
            return None;
        }
        // 427: the layers the stage added, closed
        for i in (n..self.layers.len()).rev() {
            self.remove_layer(i, ctx);
        }
        if self.active != st.recent.active && st.recent.active < self.layers.len() {
            self.set_active(st.recent.active, ctx);
        }
        self.settings.s.recent_files = std::mem::take(&mut st.recent.saved);
        println!(
            "[{:5.1} s] open recent: '{}' opened, then again from the list, closed",
            t0.elapsed().as_secs_f64(),
            recent_name(&entry)
        );
        finish(st)
    }
}

fn finish(st: &mut UiTest) -> Option<i32> {
    st.stage = 428; // a vector layer's style by attribute (ui_test_vstyle.rs), then 413 (the detached windows)
    st.since = Some(Instant::now());
    st.frames = 0;
    None
}
