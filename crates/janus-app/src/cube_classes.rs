//! The 3D cube's list of classes (a child of cube_view.rs), in place of the histogram for categorical data. Its
//! boxes are the legend's visibility, so what is hidden here is hidden on the map too. Beside each class, its share
//! of the voxels with a value in the block: its columns, rows and dates, counted off the interface's thread. In
//! Change: from which class to which, the most common of them, and the share of the pixels that changed.

use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::ops::Range;

use egui::{Color32, Rect, Sense, Ui, vec2};
use janus_cache::Overview;
use janus_gpu::cube3d::{self, Quantity, Voxels};

use super::{Scene, detail};
use crate::analysis::percent;
use crate::app::State;
use crate::cube_quantity;
use crate::cube_values::ValuesJob;

/// The voxels read at most: of more, one in so many.
const MOST: usize = 20_000_000;

#[derive(Default)]
pub struct Classes {
    pub(super) job: ValuesJob<Counts>,
    pub(super) changes: ValuesJob<Changes>,
    /// where the rows' boxes and names, and All, were drawn last (the self-test's pointer)
    pub seen: Vec<(i32, Rect, Rect)>,
    pub seen_all: Option<Rect>,
}

impl Classes {
    pub fn busy(&self) -> bool {
        self.job.busy() || self.changes.busy()
    }

    /// The block takes other data: a count of the old one still under way is not waited for.
    pub fn forget(&mut self) {
        self.job = Default::default();
        self.changes = Default::default();
    }

    /// A count still under way that nothing shows any more is dropped: only its list would take it, and the block
    /// would never settle.
    pub fn hidden(&mut self, list: bool, changes: bool) {
        if !list && self.job.busy() {
            self.job = Default::default();
        }
        if !changes && self.changes.busy() {
            self.changes = Default::default();
        }
    }

    /// For the self-test: the share of the pixels that changed, and the changes from class `a` to `b`, once counted.
    pub fn changes_of(&self, [a, b]: [i32; 2]) -> Option<(f64, u64)> {
        let c = self.changes.ready()?;
        Some((c.share(), c.total((a, b))))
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
    pub(super) table: Vec<BTreeMap<i32, u64>>,
    /// the voxels each one counted stands for
    pub(super) step: usize,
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
        Counts { table, step }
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

/// The code of a class, as the shaders take it.
fn code(v: f32) -> i32 {
    (v + 0.5).floor() as i32
}

/// The changes of class at each date of the block, and how many pixels changed.
#[derive(Debug, Default)]
pub struct Changes {
    /// by slot, the voxels that changed, by (class before, class now)
    pub(super) by_slot: Vec<BTreeMap<(i32, i32), u64>>,
    /// by slot, the voxels with a value
    pub(super) valid: Vec<u64>,
    /// the pixels with a value at some date of the block, and those with a change of the pair asked for
    pixels: u64,
    changed: u64,
    /// the pixels each one counted stands for
    pub(super) step: usize,
}

/// Whether the change `(a, b)` is one from `pair[0]` to `pair[1]` (-1: any).
pub(super) fn asked(pair: [i32; 2], (a, b): (i32, i32)) -> bool {
    (pair[0] < 0 || pair[0] == a) && (pair[1] < 0 || pair[1] == b)
}

impl Changes {
    /// Over the dates of `voxels` in the slots `shown`, in the columns and rows of `area`, one pixel in `step` or
    /// so: what changes `of` finds, and of them those of `pair`.
    pub(super) fn new(voxels: &Voxels, of: Quantity, pair: [i32; 2], shown: Range<usize>, area: [usize; 4]) -> Changes {
        let pixels = (area[2] - area[0]) * (area[3] - area[1]);
        let step = (pixels * shown.len()).div_ceil(MOST).max(1);
        let slots = voxels.slots.len();
        let mut c =
            Changes { by_slot: vec![BTreeMap::new(); slots], valid: vec![0; slots], step, ..Default::default() };
        for p in cube_quantity::spread_in(voxels.w, area, pixels / step) {
            let (x, y) = (p % voxels.w, p / voxels.w);
            let (mut seen, mut changed) = (false, false);
            for z in shown.clone() {
                let Ok(date) = usize::try_from(voxels.slots[z]) else { continue };
                let v = voxels.layers[date].get(p).copied().unwrap_or(f32::NAN);
                if v.is_nan() {
                    continue;
                }
                seen = true;
                c.valid[z] += 1;
                let (before, _) = voxels.reference(of, x, y, z);
                if !before.is_nan() && code(before) != code(v) {
                    let change = (code(before), code(v));
                    *c.by_slot[z].entry(change).or_default() += 1;
                    changed |= asked(pair, change);
                }
            }
            c.pixels += u64::from(seen);
            c.changed += u64::from(changed);
        }
        c
    }

    /// The share of the pixels with a change asked for at some date.
    pub(super) fn share(&self) -> f64 {
        self.changed as f64 / self.pixels.max(1) as f64
    }

    /// The changes of `pair` (-1: any) over every date.
    pub(super) fn total(&self, pair: (i32, i32)) -> u64 {
        let pair = [pair.0, pair.1];
        self.by_slot.iter().flatten().filter(|(k, _)| asked(pair, **k)).map(|(_, n)| n).sum()
    }

    /// The changes of each pair over every date, the most common first.
    pub(super) fn ranked(&self) -> Vec<((i32, i32), u64)> {
        let mut all = BTreeMap::new();
        for (&k, &n) in self.by_slot.iter().flatten() {
            *all.entry(k).or_insert(0u64) += n;
        }
        let mut out: Vec<_> = all.into_iter().collect();
        out.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        out
    }
}

impl State {
    /// Change of classes: the lists From and To, the most common changes as buttons, the share of the pixels that
    /// changed, and whether the rest is hidden.
    pub(super) fn cube_changes_ui(&mut self, ui: &mut Ui, scene: &Scene, width: f32) {
        let Some(s) = &self.session else { return };
        let src = detail::source(s, &self.cube_full);
        let counts = if scene.complete {
            let (w, h) = (scene.voxels[0] as usize, scene.voxels[1] as usize);
            let area = scene.place.area(scene.voxels).unwrap_or([0, 0, w, h]);
            let shown = scene.place.crop.lo[2] as usize..scene.top() as usize;
            let (of, pair) = (scene.of, scene.pair);
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (scene.info.id, src.id, src.stats_gen, src.overview.layers_done(), &scene.slots, &scene.refs).hash(&mut h);
            (&shown, area, of, pair).hash(&mut h);
            let overview = src.overview;
            let (slots, refs) = (&scene.slots, &scene.refs);
            self.cube_view.classes.changes.get(ui.ctx(), h.finish(), || {
                let (overview, slots, refs) = (overview.clone(), slots.clone(), refs.clone());
                move || {
                    let layers: Vec<&[f32]> = (0..overview.t).map(|t| overview.layer(t).unwrap_or(&[])).collect();
                    let size = [overview.w, overview.h];
                    cube_quantity::with_voxels(size, &layers, &slots, &refs, of, [-1; 2], |voxels| {
                        Changes::new(voxels, of, pair, shown, area)
                    })
                }
            })
        } else {
            None
        };

        let list = &self.classes.list;
        let name = |v: i32| list.iter().find(|c| c.value == v).map_or_else(|| v.to_string(), |c| c.name.clone());
        let ranked = counts.as_ref().map(|c| c.ranked()).unwrap_or_default();
        let total: u64 = ranked.iter().map(|r| r.1).sum();
        let share = |n: u64| percent(n as f64 / total.max(1) as f64);
        let mut pair = self.cube_view.pair;
        let mut seen = [Rect::NOTHING; 3];
        ui.horizontal_wrapped(|ui| {
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
            for (side, label) in ["From", "To"].into_iter().enumerate() {
                // (the label with its list: a large font in the narrow column)
                crate::fit::wrap_before(ui, crate::fit::scaled(ui, 90.0 + 50.0));
                ui.label(label);
                let chosen = if pair[side] < 0 { "Any".to_string() } else { name(pair[side]) };
                let combo = egui::ComboBox::from_id_salt(("cube change", side))
                    .width(crate::fit::scaled(ui, 90.0))
                    .truncate()
                    .selected_text(chosen)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut pair[side], -1, "Any");
                        for c in list {
                            let n: u64 = ranked
                                .iter()
                                .filter(|(k, _)| if side == 0 { k.0 } else { k.1 } == c.value)
                                .map(|r| r.1)
                                .sum();
                            let text = format!("{}  {}", c.name, share(n));
                            ui.selectable_value(&mut pair[side], c.value, text);
                        }
                    });
                seen[side] = combo.response.rect;
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
            for (k, &((a, b), n)) in ranked.iter().take(3).enumerate() {
                let on = pair == [a, b];
                let text = format!("{} -> {} {}", name(a), name(b), share(n));
                let resp = ui
                    .add(egui::Button::selectable(on, text).small())
                    .on_hover_text("This change alone (again: any); its share of all the changes of class");
                if k == 0 {
                    seen[2] = resp.rect;
                }
                if resp.clicked() {
                    pair = if on { [-1; 2] } else { [a, b] };
                }
            }
        });
        let text = match &counts {
            Some(c) if pair == scene.pair => format!("{} of the pixels changed at least once", percent(c.share())),
            _ => "counting...".to_string(),
        };
        ui.set_max_width(width.max(100.0));
        ui.add(egui::Label::new(egui::RichText::new(text).weak()).wrap());
        let mut alone = !scene.dim;
        // (the first times are shown alone)
        let choose = egui::Checkbox::new(&mut alone, "Hide the others");
        let resp = ui.add_enabled(scene.first.is_none(), choose);
        if resp.on_hover_text("Else the voxels that did not change grey").changed() {
            self.cube_view.hide[scene.of as usize] = Some(alone);
            ui.ctx().request_repaint();
        }
        self.cube_view.seen_pair = seen;
        if pair != self.cube_view.pair {
            self.cube_view.pair = pair;
            ui.ctx().request_repaint();
        }
    }

    /// The tooltip's lines of a voxel of classes: its class (what it changed from), since when it is that class and
    /// what the pixel was before.
    pub(super) fn cube_describe_class(&self, scene: &Scene, hit: &cube3d::Hit) -> Vec<String> {
        let info = &scene.info;
        let Some(ov) = self.cube_source().map(|s| s.overview) else { return Vec::new() };
        let layers: Vec<&[f32]> = (0..info.t()).map(|t| ov.layer(t).unwrap_or(&[])).collect();
        let p = hit.y * ov.w + hit.x;
        let at = |d: usize| layers[d].get(p).copied().filter(|v| !v.is_nan()).map(code);
        let Some(now) = at(hit.date) else { return vec!["no data".to_string()] };
        let name = |v: i32| self.classes.name_of(v as f32);
        let mut lines = Vec::new();
        if scene.of.is_change() {
            let (size, slots, refs) = ([ov.w, ov.h], &scene.slots, &scene.refs);
            let (before, date) = cube_quantity::with_voxels(size, &layers, slots, refs, scene.of, [-1; 2], |voxels| {
                voxels.reference(scene.of, hit.x, hit.y, hit.z)
            });
            match date.filter(|_| !before.is_nan() && code(before) != now) {
                Some(d) => {
                    lines.push(format!("{} -> {} (from {})", name(code(before)), name(now), info.layers[d].label))
                }
                None => lines.push(format!("class {}, no change here", name(now))),
            }
        } else {
            lines.push(format!("class {}", name(now)));
        }
        // back through the pixel's dates, past gaps, to the class it was before
        let (mut since, mut was) = (hit.date, None);
        for d in (0..hit.date).rev() {
            match at(d) {
                Some(c) if c == now => since = d,
                Some(c) => {
                    was = Some(c);
                    break;
                }
                None => {}
            }
        }
        let mut line = format!("since {}", info.layers[since].label);
        let years = (info.layers[hit.date].time - info.layers[since].time) / (365.2425 * 86400.0);
        if info.time_is_date && years.round() >= 1.0 {
            line += &format!(" ({:.0} {})", years.round(), if years.round() == 1.0 { "year" } else { "years" });
        }
        match was {
            Some(c) => line += &format!(", before: {}", name(c)),
            None => line += ", the first date",
        }
        lines.push(line);
        lines
    }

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
    fn the_changes_are_counted_by_date() {
        // 3 pixels, 4 dates: 3 3 15 15; 3 gap 15 3; 24 in the first date alone
        let dates: [[f32; 3]; 4] =
            [[3.0, 3.0, 24.0], [3.0, f32::NAN, f32::NAN], [15.0, 15.0, f32::NAN], [15.0, 3.0, f32::NAN]];
        let layers: Vec<&[f32]> = dates.iter().map(|d| d.as_slice()).collect();
        let slots = [0, 1, 2, 3];
        let count = |of, refs: &[i32], pair, shown: Range<usize>| {
            let v = Voxels { w: 3, h: 1, slots: &slots, layers: &layers, refs, pair: [-1; 2], base: &|_, _| f32::NAN };
            Changes::new(&v, of, pair, shown, [0, 0, 3, 1])
        };
        let before = count(Quantity::ClassBefore, &[], [-1; 2], 0..4);
        assert_eq!(before.valid, [3, 1, 2, 2]);
        assert_eq!(before.by_slot[2], BTreeMap::from([((3, 15), 2)]));
        assert_eq!(before.by_slot[3], BTreeMap::from([((15, 3), 1)]));
        assert_eq!((before.total((-1, -1)), before.total((3, -1)), before.total((-1, 3))), (3, 2, 1));
        assert_eq!(before.share(), 2.0 / 3.0);
        assert_eq!(count(Quantity::ClassBefore, &[], [15, 3], 0..4).share(), 1.0 / 3.0);
        assert_eq!(before.ranked()[0], ((3, 15), 2));
        // since the first date: pixel 1 is back to its class at the last one
        let first = count(Quantity::ClassFirst, &[0; 4], [-1; 2], 0..4);
        assert_eq!(first.by_slot[3], BTreeMap::from([((3, 15), 1)]));
        // only the dates shown are counted
        assert_eq!(count(Quantity::ClassBefore, &[], [-1; 2], 0..2).total((-1, -1)), 0);
    }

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
