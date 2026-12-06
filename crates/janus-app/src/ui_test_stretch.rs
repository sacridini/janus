//! `--selftest-ui` stage 423 (it runs in the chain after the layer properties' 422, on the same series, with the
//! same letters as the rest): the stretch modes (display.rs). In Value mode, min-max reaches past the default
//! range, 3 sigma is wider than 1 sigma, 10-90 % lies inside the default, and the default again gives the range
//! it started with; then, zoomed into a corner of the map, "Visible area" keeps a finite fixed range.

use std::time::Instant;

use super::UiTest;
use crate::app::State;
use crate::display::Stretch;
use janus_gpu::Mode;

impl State {
    pub(super) fn test_stretch(&mut self, st: &mut UiTest, t0: Instant, ctx: &egui::Context) -> Option<i32> {
        let stage = st.stage;
        let fail = |what: &str| {
            println!("FAIL (stage {stage}): {what}");
            Some(1)
        };
        egui::Popup::close_all(ctx);
        if self.session.is_none() || self.map_view_mode() {
            return fail("a series should be active on its own map");
        }
        let (mode0, stretch0, map0) = (self.display.mode, self.display.stretch, (self.map.center, self.map.scale));
        let v = Mode::Value as usize;
        let range0 = self.display.ranges[v];
        self.display.mode = Mode::Value;
        self.display.stretch = Stretch::default();
        self.display.ranges[v].manual = false;
        self.display.ranges[v].invalidate();
        // the range of Value mode under `stretch`, computed on the spot
        let range_of = |me: &mut State, stretch: Stretch| -> Option<(f32, f32)> {
            me.display.stretch = stretch;
            let s = me.session.as_ref()?;
            me.display.update(s);
            let r = me.display.ranges[v];
            (r.is_set() && !r.manual && r.lo.is_finite() && r.hi.is_finite()).then_some((r.lo, r.hi))
        };
        let Some((dlo, dhi)) = range_of(self, Stretch::default()) else {
            return fail("the default stretch gave no range of values");
        };
        let Some((mlo, mhi)) = range_of(self, Stretch::MinMax) else { return fail("min-max gave no range") };
        if !(mlo <= dlo && mhi >= dhi && (mlo, mhi) != (dlo, dhi)) {
            return fail(&format!("min-max {mlo}..{mhi} should reach past the default {dlo}..{dhi}"));
        }
        let Some((s1lo, s1hi)) = range_of(self, Stretch::Sigma(1.0)) else { return fail("1 sigma gave no range") };
        let Some((s3lo, s3hi)) = range_of(self, Stretch::Sigma(3.0)) else { return fail("3 sigma gave no range") };
        if s3hi - s3lo <= s1hi - s1lo {
            return fail(&format!("3 sigma {s3lo}..{s3hi} should be wider than 1 sigma {s1lo}..{s1hi}"));
        }
        let Some((plo, phi)) = range_of(self, Stretch::Percent { lo: 10.0, hi: 90.0 }) else {
            return fail("10-90 % gave no range");
        };
        if !(plo >= dlo && phi <= dhi) {
            return fail(&format!("10-90 % {plo}..{phi} should lie inside the default {dlo}..{dhi}"));
        }
        if range_of(self, Stretch::default()) != Some((dlo, dhi)) {
            return fail("the default stretch again should give the range it started with");
        }
        // zoomed into a corner of the overview
        let Some(ov) = self.session.as_ref().map(|s| (s.s.overview.w as f64, s.s.overview.h as f64)) else {
            return fail("no overview");
        };
        let canvas = self.map.canvas;
        if canvas[0] > 0.0 && canvas[1] > 0.0 {
            let scale = f64::from(canvas[0].max(canvas[1])) / (ov.0.min(ov.1) / 4.0).max(1.0);
            self.map.scale = scale;
            self.map.center = [f64::from(canvas[0]) / 2.0 / scale, f64::from(canvas[1]) / 2.0 / scale];
        }
        if !self.stretch_to_visible() {
            return fail("Visible area gave no range");
        }
        let r = self.display.ranges[v];
        if !(r.manual && r.lo.is_finite() && r.hi.is_finite() && r.hi > r.lo) {
            return fail(&format!(
                "Visible area should keep a finite fixed range, got {}..{} ({})",
                r.lo, r.hi, r.manual
            ));
        }
        println!(
            "[{:5.1} s] stretch: default {dlo:.4}..{dhi:.4}, min-max {mlo:.4}..{mhi:.4}, 1 sigma {s1lo:.4}..{s1hi:.4}, \
             3 sigma {s3lo:.4}..{s3hi:.4}, 10-90 % {plo:.4}..{phi:.4}, visible area {:.4}..{:.4}",
            t0.elapsed().as_secs_f64(),
            r.lo,
            r.hi
        );
        // back as it was
        (self.map.center, self.map.scale) = map0;
        self.display.stretch = stretch0;
        self.display.mode = mode0;
        self.display.ranges[v] = range0;
        self.display.ranges[v].manual = false;
        self.display.ranges[v].invalidate();
        self.map.dirty = true;
        st.stage = 413; // the detached windows' geometry (413-419, ui_test_calc_detach.rs), then 299
        st.since = Some(Instant::now());
        st.frames = 0;
        None
    }
}
