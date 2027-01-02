//! A range of its own for each date of the cube's values: of a stack of variables (the named bands of one image),
//! each band's, as the map stretches it; of a series with the Display panel's "Per-date range", each date's. One
//! range for bands of different units would leave most of them one flat colour.

use std::sync::Arc;

use janus_cache::Overview;
use janus_cube::multidim::format_g;

use super::*;
use crate::display::Stretch;

/// With this many bands of a stack or fewer each one is a plate of its own.
pub(super) const STACK_PLATES: usize = 12;

/// The values a date's range is taken from: as many as the map's (display.rs), so the colours are the same.
const RANGE_SAMPLE: usize = 2_000_000;

/// The ranges taken from the dates, and what they were taken from.
pub(super) type Taken = (u64, Vec<[f32; 2]>);

/// The automatic range of date `t` of the overview (0 to 1 without a value).
fn date_range(overview: &Overview, t: usize, stretch: Stretch) -> [f32; 2] {
    let Some(layer) = overview.layer(t).filter(|l| !l.is_empty()) else { return [0.0, 1.0] };
    let step = (layer.len() / RANGE_SAMPLE).max(1);
    let mut sample: Vec<f32> = layer.iter().skip(step / 2).step_by(step).copied().filter(|v| !v.is_nan()).collect();
    if sample.is_empty() {
        return [0.0, 1.0];
    }
    let (lo, hi) = stretch_range(Mode::Value, stretch, &mut sample);
    [lo, hi]
}

impl State {
    /// The range each date's values are coloured by, by date. None: one range for every date, as a series is usually
    /// shown; Some(None): the ranges are still being taken.
    pub(super) fn cube_own_ranges(&mut self, ctx: &egui::Context) -> Option<Option<Arc<Vec<[f32; 2]>>>> {
        let s = self.session.as_ref()?;
        let info = s.info.clone();
        let shown = self.display.ranges[Mode::Value as usize];
        // (a range typed for a series is for every date of it)
        if !info.stack && (!self.display.per_date_range || shown.manual) {
            return None;
        }
        let overview = &s.s.overview;
        let stretch = self.display.stretch;
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (info.id, overview.layers_done(), stretch.key()).hash(&mut h);
        let (key, t) = (h.finish(), info.t());
        let taken = self.cube_view.own_ranges.get(ctx, key, || {
            let overview = overview.clone();
            move || (key, (0..t).map(|d| date_range(&overview, d, stretch)).collect())
        });
        let Some(taken) = taken.filter(|r| r.0 == key) else { return Some(None) };
        let mut ranges = taken.1.clone();
        // what the map has for a band or for the date it shows
        if info.stack {
            for (range, typed) in ranges.iter_mut().zip(&self.display.band_ranges).filter(|(_, r)| r.manual) {
                *range = [typed.lo, typed.hi];
            }
        }
        let at = if info.stack { self.display.range_band } else { Some(self.display.t) };
        // (the map's range is of the values only while it shows them; one typed for a band stays with it)
        if let Some(range) = at.and_then(|d| ranges.get_mut(d))
            && shown.is_set()
            && (shown.manual || self.display.mode == Mode::Value)
        {
            *range = [shown.lo, shown.hi];
        }
        Some(Some(Arc::new(ranges)))
    }
}

/// The tooltip's line of the range the voxel's colour is from.
pub(super) fn range_line(info: &CubeInfo, ranges: &[[f32; 2]], date: usize) -> Option<String> {
    let [lo, hi] = *ranges.get(date)?;
    let whose = if info.stack { "band" } else { "date" };
    let (lo, hi) = (format_g(f64::from(lo), 4), format_g(f64::from(hi), 4));
    Some(format!("colours of this {whose}: {lo} to {hi}{}", unit(info)))
}

/// The labels of a stack's bands on the vertical axis: from the first band (the top) down, every so many where they
/// are closer than `least` slots.
pub(super) fn band_ticks(info: &CubeInfo, axis: &[Option<usize>], least: f64) -> Vec<(f64, String)> {
    let mut out: Vec<(f64, String)> = Vec::new();
    for (k, d) in axis.iter().enumerate().rev().filter_map(|(k, d)| Some((k, (*d)?))) {
        let at = k as f64 + 0.5;
        if out.last().is_none_or(|last| last.0 - at >= least) {
            out.push((at, info.layers[d].label.clone()));
        }
    }
    out
}

/// For the self-test: what the block of a stack is drawn with.
pub(crate) struct Seen {
    pub plates: bool,
    /// the dates on the axis, from the bottom
    pub axis: Vec<usize>,
    pub ranges: Vec<[f32; 2]>,
    pub view: View,
    pub filtered: bool,
}

impl State {
    /// For the self-test: the block of the tab as it is drawn, once it is whole.
    pub(crate) fn cube_test_bands(&mut self, ctx: &egui::Context) -> Option<Seen> {
        let scene = self.cube_scene(ctx)?;
        if !scene.ready || !self.cube_view.settled {
            return None;
        }
        Some(Seen {
            plates: scene.plates,
            axis: scene.axis.iter().flatten().copied().collect(),
            ranges: scene.own.as_deref().cloned().unwrap_or_default(),
            view: scene.view,
            filtered: scene.filter.is_some(),
        })
    }

    /// For the self-test: the pixels (RGBA) of the block's picture as it stands.
    pub(crate) fn cube_test_picture(&mut self) -> Option<Vec<u8>> {
        let slot = self.cube_view.front.filter(|f| f.full && self.cube_view.settled)?.slot;
        Some(self.gpu.as_mut()?.read_target(slot)?.2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stack(names: &[&str]) -> CubeInfo {
        let layer = |n: &&str| janus_cube::Layer { label: n.to_string(), ..Default::default() };
        CubeInfo { layers: names.iter().map(layer).collect(), stack: true, ..Default::default() }
    }

    #[test]
    fn the_bands_are_labelled_from_the_first_down() {
        let info = stack(&["ndvi", "slope", "rain"]);
        // (the first band's slot is the top one; two empty slots between plates)
        let axis = cube3d::plate_slots(&[(0, 3)], true, 2, 4);
        let all = band_ticks(&info, &axis, 1.0);
        let names: Vec<&str> = all.iter().map(|t| t.1.as_str()).collect();
        assert_eq!(names, ["ndvi", "slope", "rain"]);
        assert!(all.windows(2).all(|w| w[0].0 > w[1].0), "{all:?}");
        // too close for every one: the first is kept
        let thin = band_ticks(&info, &axis, 5.0);
        assert_eq!(thin.iter().map(|t| t.1.as_str()).collect::<Vec<_>>(), ["ndvi", "rain"]);
    }

    #[test]
    fn the_tooltip_says_the_range_of_the_band() {
        let info = stack(&["ndvi", "rain"]);
        let ranges = [[-0.25, 0.9], [120.0, 2400.0]];
        assert_eq!(range_line(&info, &ranges, 1).as_deref(), Some("colours of this band: 120 to 2400"));
        assert_eq!(range_line(&info, &ranges, 2), None);
    }
}
