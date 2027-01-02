//! "First time only" (a child of cube_view.rs): of each pixel, the voxel of the first date where what is asked for
//! holds (a value or an anomaly in the filter's range, a class shown, a change), coloured by its date. Which one that
//! is, pixel by pixel, is found off the interface's thread (cube3d::first_rows).

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use egui::Ui;
use janus_cache::Overview;
use janus_gpu::cube3d::{self, Crop, FirstTimes, Quantity};
use rayon::prelude::*;

use super::Scene;
use crate::analysis::percent;
use crate::app::State;
use crate::cube_quantity;
use crate::cube_values::ValuesJob;

/// The first times of a block, and what they were found in.
pub struct Found {
    pub of: Quantity,
    pub source: u64,
    pub times: FirstTimes,
}

/// What `first_times` looks for: what the scene is made of.
#[derive(Clone)]
pub struct Search {
    pub of: Quantity,
    pub slots: Vec<i32>,
    pub refs: Vec<i32>,
    pub pair: [i32; 2],
    /// the values in the filter (None: any)
    pub range: Option<[f32; 2]>,
    /// the classes' table, where the data are of classes
    pub classes: Option<Vec<u8>>,
    /// the block as it is cropped and cut
    pub part: Crop,
    /// each slot's place in the colormap, by its date
    pub hue: Vec<u8>,
    /// the valid dates in a row it has to hold for
    pub run: usize,
}

/// The most dates in a row that can be asked for.
const RUNS: usize = 12;

/// Whether "in a row" means anything for `of` (the change since the date before is gone at the next one), and the
/// dates asked for unless another number is chosen: one for classes, two for numbers, which one noisy date decides.
pub fn run_of(of: Quantity, classes: bool) -> (bool, usize) {
    match of {
        Quantity::SinceBefore => (false, 1),
        _ if classes => (true, 1),
        _ => (true, 2),
    }
}

/// The first time of each pixel of the overview, its rows side by side.
pub fn first_times(overview: &Overview, s: &Search) -> FirstTimes {
    let layers: Vec<&[f32]> = (0..overview.t).map(|t| overview.layer(t).unwrap_or(&[])).collect();
    let size = [overview.w, overview.h];
    let mut map = vec![cube3d::NO_FIRST; overview.w * overview.h];
    let pixels = map
        .par_chunks_mut(overview.w.max(1))
        .enumerate()
        .map(|(y, row)| {
            cube_quantity::with_voxels(size, &layers, &s.slots, &s.refs, s.of, s.pair, |v| {
                let table = s.classes.as_deref();
                cube3d::first_rows(v, s.of, s.range, table, s.part, &s.hue, s.run, y..y + 1, row)
            })
        })
        .sum();
    FirstTimes::new(map, pixels)
}

/// Each slot's place (0 to 255) between the first date and the last of the slots `shown`, and those two times.
pub fn hues(times: &[f64], axis: &[Option<usize>], shown: std::ops::Range<usize>) -> (Vec<u8>, [f64; 2]) {
    let of = |d: &Option<usize>| d.and_then(|d| times.get(d).copied());
    let inside = axis.get(shown).unwrap_or_default().iter().filter_map(of);
    let (a, b) = inside.fold((f64::MAX, f64::MIN), |(a, b), t| (a.min(t), b.max(t)));
    let (a, b) = if a <= b { (a, b) } else { (0.0, 0.0) };
    let place = |t: f64| ((t - a) / (b - a).max(1e-9) * 255.0).round().clamp(0.0, 255.0) as u8;
    (axis.iter().map(|d| of(d).map_or(0, place)).collect(), [a, b])
}

/// The first times of `search`, once found by `job` (the last ones of the same quantity until then).
pub fn found(
    job: &mut ValuesJob<Found>,
    ctx: &egui::Context,
    overview: &Arc<Overview>,
    search: Search,
    source: u64,
    key: impl Hash,
) -> Option<Arc<Found>> {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    key.hash(&mut h);
    (source, &search.slots, &search.refs, search.of, search.pair, &search.classes, &search.hue).hash(&mut h);
    (search.range.map(|r| r.map(f32::to_bits)), search.part, search.run).hash(&mut h);
    let found = job.get(ctx, h.finish(), || {
        let (overview, search) = (overview.clone(), search.clone());
        move || Found { of: search.of, source, times: first_times(&overview, &search) }
    });
    found.filter(|f| f.of == search.of && f.source == source && f.times.map.len() == overview.w * overview.h)
}

impl State {
    /// The box "First time only" with, once on, how many pixels got there and when.
    pub(super) fn cube_first_ui(&mut self, ui: &mut Ui, scene: &Scene) {
        let why = scene.no_first;
        let mut on = self.cube_view.first && why.is_none();
        let resp = ui
            .add_enabled(why.is_none(), egui::Checkbox::new(&mut on, "First time only"))
            .on_hover_text(
                "Of each pixel, the first date alone where it holds, coloured by its date: from above, a map of\n\
                 when. Grey: already there at the pixel's first date. The rest is hidden.",
            )
            .on_disabled_hover_text(why.unwrap_or_default());
        self.cube_view.seen_first = resp.rect;
        if resp.changed() {
            self.cube_view.first = on;
            ui.ctx().request_repaint();
        }
        if !on {
            return;
        }
        if let Some(mut run) = scene.run_field.then_some(scene.run) {
            ui.horizontal_wrapped(|ui| {
                ui.label("for");
                let field = egui::DragValue::new(&mut run).range(1..=RUNS).speed(0.05);
                let tip = "The pixel's valid dates it has to hold for, one after another: gaps neither count nor break\n\
                           it. The date shown is the first of them. A change of class: from a class that lasted\n\
                           as long to one that does, so that a date classified wrongly is no change.";
                if ui.add(field).on_hover_text(tip).changed() {
                    self.cube_view.runs[scene.of as usize] = Some(run);
                    ui.ctx().request_repaint();
                }
                ui.label(if run == 1 { "date" } else { "dates in a row" });
            });
        }
        let text = match &scene.first {
            Some(f) => {
                let (arrived, already, middle) = f.times.tally();
                let share = |n: u64| percent(n as f64 / f.times.pixels.max(1) as f64);
                let mut text = format!("{} of the pixels got there", share(arrived));
                if already > 0 {
                    text += &format!(", {} were already there", share(already));
                }
                if let Some(d) = middle.and_then(|z| scene.axis.get(z).copied().flatten()) {
                    text += &format!("; median date {}", scene.info.layers[d].label);
                }
                text
            }
            None => "counting...".to_string(),
        };
        ui.add(egui::Label::new(egui::RichText::new(text).weak()).wrap());
    }
}
