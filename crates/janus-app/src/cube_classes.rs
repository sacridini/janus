//! The 3D cube's list of classes (a child of cube_view.rs), in place of the histogram for categorical data. Its
//! boxes are the legend's visibility, so what is hidden here is hidden on the map too. Beside each class, its share
//! of the voxels with a value in the block: its columns, rows and dates, counted off the interface's thread.

use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};

use egui::{Color32, Rect, Sense, Ui, vec2};
use janus_cache::Overview;

use super::{Scene, detail};
use crate::analysis::percent;
use crate::app::State;
use crate::cube_values::ValuesJob;

/// The voxels read at most: of more, one in so many.
const MOST: usize = 20_000_000;

#[derive(Default)]
pub struct Classes {
    job: ValuesJob<Counts>,
    /// where the rows' boxes and names, and All, were drawn last (the self-test's pointer)
    pub seen: Vec<(i32, Rect, Rect)>,
    pub seen_all: Option<Rect>,
}

impl Classes {
    pub fn busy(&self) -> bool {
        self.job.busy()
    }

    /// The block takes other data: a count of the old one still under way is not waited for.
    pub fn forget(&mut self) {
        self.job = Default::default();
    }

    /// For the self-test: the share of class `value`, once counted.
    pub fn share(&self, value: i32) -> Option<f64> {
        self.job.ready().map(|c| c.share(value))
    }
}

/// The voxels of each class at each slot of the axis: a table of dates by classes.
#[derive(Debug, Default, PartialEq)]
pub struct Counts {
    /// by slot, bottom to top (empty: no date there, or outside the box)
    table: Vec<BTreeMap<i32, u64>>,
}

impl Counts {
    /// Over the dates of `layers`, each with its slot of an axis of `slots`, in the columns and rows of `area` (from,
    /// from, to, to) of layers `w` wide, one voxel in `step`.
    fn new<'a>(
        w: usize,
        slots: usize,
        layers: impl Iterator<Item = (usize, &'a [f32])>,
        [x0, y0, x1, y1]: [usize; 4],
        step: usize,
    ) -> Counts {
        let (across, pixels) = (x1 - x0, (x1 - x0) * (y1 - y0));
        let mut table = vec![BTreeMap::new(); slots];
        for (k, (slot, layer)) in layers.enumerate() {
            // (another start at each date, so the same pixels are not taken at every one)
            let start = k.wrapping_mul(7919) % step;
            for p in (start..pixels).step_by(step) {
                let v = layer[(y0 + p / across) * w + x0 + p % across];
                if v.is_finite() {
                    // (the class as the shaders take it)
                    *table[slot].entry((v + 0.5).floor() as i32).or_default() += 1;
                }
            }
        }
        Counts { table }
    }

    /// `dates`: (slot, date) of those counted.
    fn of_overview(overview: &Overview, slots: usize, dates: &[(usize, usize)], area: Option<[usize; 4]>) -> Counts {
        let area = area.unwrap_or([0, 0, overview.w, overview.h]);
        let total = (area[2] - area[0]) * (area[3] - area[1]) * dates.len();
        let layers = dates.iter().filter_map(|&(slot, t)| Some((slot, overview.layer(t)?)));
        Counts::new(overview.w, slots, layers, area, total.div_ceil(MOST).max(1))
    }

    /// The share of class `value` among the voxels with a value, over every date.
    fn share(&self, value: i32) -> f64 {
        let of: u64 = self.table.iter().filter_map(|c| c.get(&value)).sum();
        let all: u64 = self.table.iter().flat_map(BTreeMap::values).sum();
        of as f64 / all.max(1) as f64
    }
}

impl State {
    /// The list of the classes, `width` wide: shown or hidden by its box, a click on a name leaving that one alone
    /// (another, all again).
    pub(super) fn cube_classes_ui(&mut self, ui: &mut Ui, scene: &Scene, width: f32) {
        let Some(s) = &self.session else { return };
        let src = detail::source(s, &self.cube_full);
        let counts = if scene.complete {
            let area = scene.place.area(scene.voxels);
            // (the dates of the block as it is cropped and cut)
            let (lo, top) = (scene.place.crop.lo[2] as usize, scene.top() as usize);
            let dates: Vec<(usize, usize)> =
                (lo..top).filter_map(|k| Some((k, usize::try_from(scene.slots[k]).ok()?))).collect();
            let mut h = std::collections::hash_map::DefaultHasher::new();
            let slots = scene.slots.len();
            (scene.info.id, src.id, src.stats_gen, src.overview.layers_done(), slots, &dates, area).hash(&mut h);
            let overview = src.overview;
            self.cube_view.classes.job.get(ui.ctx(), h.finish(), || {
                let overview = overview.clone();
                move || Counts::of_overview(&overview, slots, &dates, area)
            })
        } else {
            None
        };

        let list = &self.classes.list;
        let shown: Vec<i32> = list.iter().filter(|c| c.visible).map(|c| c.value).collect();
        let mut set: Option<(Vec<i32>, bool)> = None;
        let mut only = None;
        let every = || list.iter().map(|c| c.value).collect::<Vec<_>>();
        ui.horizontal_wrapped(|ui| {
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
            ui.label("Classes");
            let all = ui
                .add_enabled(shown.len() < list.len(), egui::Button::new("All").small())
                .on_hover_text("Every class shown again, here and on the map");
            self.cube_view.classes.seen_all = Some(all.rect);
            if all.clicked() {
                set = Some((every(), true));
            }
            ui.weak(if counts.is_some() { "share of the voxels with a value" } else { "counting..." });
        });
        self.cube_view.classes.seen.clear();
        let line = ui.spacing().interact_size.y;
        // (a few rows in a low panel, more where it is tall)
        let height = crate::fit::scaled(ui, 110.0).max(0.45 * ui.clip_rect().height());
        ui.allocate_ui(vec2(width, height), |ui| {
            egui::ScrollArea::vertical().id_salt("cube classes").max_height(height).show(ui, |ui| {
                for c in list {
                    ui.horizontal(|ui| {
                        let mut visible = c.visible;
                        let tip = "Shown in the block and on the map";
                        let check = ui.checkbox(&mut visible, "").on_hover_text(tip);
                        if check.changed() {
                            set = Some((vec![c.value], visible));
                        }
                        let (swatch, _) = ui.allocate_exact_size(vec2(line * 0.7, line * 0.7), Sense::hover());
                        let [r, g, b] = c.color;
                        let color = Color32::from_rgb(r, g, b);
                        let color = if c.visible { color } else { color.gamma_multiply(0.3) };
                        ui.painter().rect_filled(swatch, 2.0, color);
                        let name = egui::RichText::new(&c.name);
                        let name = if c.visible { name } else { name.weak() };
                        let name = ui
                            .add(egui::Button::new(name).frame(false).truncate())
                            .on_hover_text(format!("{} ({})\nClick: this class alone; again: all", c.name, c.value));
                        if name.clicked() {
                            only = Some(c.value);
                        }
                        if let Some(counts) = &counts {
                            ui.weak(percent(counts.share(c.value)));
                        }
                        self.cube_view.classes.seen.push((c.value, check.rect, name.rect));
                    });
                }
            });
        });
        if let Some(value) = only {
            let alone = shown == [value];
            for v in every() {
                self.classes.set_visible(v, alone || v == value);
            }
            ui.ctx().request_repaint();
        }
        if let Some((values, visible)) = set {
            for v in values {
                self.classes.set_visible(v, visible);
            }
            ui.ctx().request_repaint();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_classes_of_a_crop_are_counted() {
        // 4 x 3 pixels, two dates: columns of classes 1 and 2, a gap, and a class 7 in one pixel of the second
        let first: Vec<f32> = (0..12).map(|p| if p % 4 < 2 { 1.0 } else { 2.0 }).collect();
        let mut second = first.clone();
        (second[0], second[5]) = (f32::NAN, 7.0);
        // (the dates at slots 1 and 3 of 4, as between plates)
        let layers = || [(1, first.as_slice()), (3, second.as_slice())].into_iter();
        let all = Counts::new(4, 4, layers(), [0, 0, 4, 3], 1);
        assert!(all.table[0].is_empty() && all.table[2].is_empty());
        assert_eq!(all.table[1], BTreeMap::from([(1, 6), (2, 6)]));
        assert_eq!(all.table[3], BTreeMap::from([(1, 4), (2, 6), (7, 1)]));
        assert_eq!(all.share(2), 12.0 / 23.0);
        assert_eq!(all.share(3), 0.0);
        // columns 1 and 2, rows 0 and 1: nothing outside them
        let cropped = Counts::new(4, 4, layers(), [1, 0, 3, 2], 1);
        assert_eq!((cropped.share(1), cropped.share(2), cropped.share(7)), (3.0 / 8.0, 4.0 / 8.0, 1.0 / 8.0));
        // one date
        let one = Counts::new(4, 4, layers().take(1), [0, 0, 1, 3], 1);
        assert_eq!(one.table[1], BTreeMap::from([(1, 3)]));
    }
}
