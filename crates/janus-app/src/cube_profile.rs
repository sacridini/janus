//! The 3D cube's time profile (cube_view.rs): a narrow chart beside the block, a row a slot from the bottom up in the
//! block's order, that says when something happened to the whole scene, which the block's sides (the image's border)
//! hardly show. A row is the scene's mean of what the view shows at that date; with a filter on, the share of the
//! date's values inside it; in Gaps, the share of the pixels missing. A click or a drag on it sets the date.
//!
//! The numbers are a sample of pixels spread over the image (cube_quantity::spread), taken off the interface's thread
//! and kept by date, so that a filter being dragged only counts them again.

use std::ops::Range;
use std::sync::Arc;
use std::sync::mpsc::Receiver;

use egui::{Align2, Color32, Rect, Sense, Shape, Stroke, TextStyle, Ui, pos2, vec2};
use janus_cache::Overview;
use janus_cube::CubeInfo;
use janus_cube::multidim::format_g;
use janus_gpu::cube3d::{PLATE_GAP, Quantity, WARM};
use janus_gpu::{Mode, colormaps};

use crate::analysis::percent;
use crate::cube_quantity;
use crate::cube_values::signed;
use crate::display::range_label;
use crate::theme;

/// The values taken at most, over every date: then the pixels at each date are these by the number of dates, within
/// the two limits below (with 4000 pixels and a spread of 0.1 the mean's standard error is 0.0016).
const VALUES: usize = 6_000_000;
const LEAST_PIXELS: usize = 4000;
const MOST_PIXELS: usize = 100_000;
/// A date with under this share of the sampled pixels valid is drawn faint and left out of the scale: a few pixels in
/// a clouded scene would make the longest bar.
const SPARSE: f64 = 0.05;

/// The sample: every date's values at the same pixels.
pub struct Samples {
    /// each slot's values (none for a slot without a date)
    slots: Vec<Vec<f32>>,
    /// each slot's sum, and whether it has a date
    sums: Vec<f64>,
    dated: Vec<bool>,
    /// the sampled pixels that have a value at some date
    ever: usize,
}

impl Samples {
    /// The quantity `of` at every slot of about `pixels` pixels spread over the image's `area` (columns and rows:
    /// from, from, to, to).
    pub fn take(
        [w, h]: [usize; 2],
        layers: &[&[f32]],
        slots: &[i32],
        refs: &[i32],
        of: Quantity,
        area: [usize; 4],
        pixels: usize,
    ) -> Samples {
        let mut values: Vec<Vec<f32>> = vec![Vec::new(); slots.len()];
        let mut ever = 0;
        cube_quantity::with_voxels([w, h], layers, slots, refs, of, [-1; 2], |voxels| {
            for p in cube_quantity::spread_in(w, area, pixels) {
                let (x, y) = (p % w, p / w);
                if !voxels.ever_valid(x, y) {
                    continue;
                }
                ever += 1;
                for (z, out) in values.iter_mut().enumerate() {
                    let v = voxels.quantity(of, x, y, z);
                    if v.is_finite() {
                        out.push(v);
                    }
                }
            }
        });
        let sums = values.iter().map(|v| v.iter().map(|&v| f64::from(v)).sum()).collect();
        Samples { sums, dated: slots.iter().map(|&t| t >= 0).collect(), slots: values, ever }
    }

    /// Each slot's number of values from `lo` to `hi`.
    pub fn inside(&self, [lo, hi]: [f32; 2]) -> Vec<usize> {
        self.slots.iter().map(|v| v.iter().filter(|&&v| v >= lo && v <= hi).count()).collect()
    }

    /// The rows of the chart, bottom up, of the slots `of`: `rows` of them, or one a slot where there are fewer
    /// slots. A row of several dates is their values taken together (as the block's sides average them).
    pub fn rows(&self, what: What, of: Range<usize>, rows: usize) -> Vec<Row> {
        let n = of.len();
        let rows = rows.clamp(1, n.max(1));
        (0..rows)
            .map(|r| {
                let (first, end) = (of.start + r * n / rows, of.start + (r + 1) * n / rows);
                let (mut count, mut dates, mut sum, mut inside) = (0usize, 0usize, 0.0, 0usize);
                for z in (first..end).filter(|&z| self.dated[z]) {
                    count += self.slots[z].len();
                    dates += 1;
                    sum += self.sums[z];
                    if let What::Share(counts) = what {
                        inside += counts[z];
                    }
                }
                let all = (dates * self.ever) as f64;
                let valid = if all > 0.0 { count as f64 / all } else { 0.0 };
                let value = match what {
                    What::Missing if dates > 0 && all > 0.0 => 1.0 - valid,
                    What::Mean if count > 0 => sum / count as f64,
                    What::Share(_) if count > 0 => inside as f64 / count as f64,
                    _ => f64::NAN,
                };
                let sparse = !matches!(what, What::Missing) && valid < SPARSE;
                Row { first, end, value, valid, sparse }
            })
            .collect()
    }
}

/// What a row's bar is.
#[derive(Clone, Copy)]
pub enum What<'a> {
    Mean,
    /// the share of the values inside the filter, from each slot's count of them (Samples::inside)
    Share(&'a [usize]),
    /// the share of the pixels without a value
    Missing,
}

/// A row of the chart: its slots (`first..end`), its bar's value (NaN: no bar) and the share of the sampled pixels
/// valid in it.
#[derive(Clone, Copy, Debug)]
pub struct Row {
    pub first: usize,
    pub end: usize,
    pub value: f64,
    pub valid: f64,
    pub sparse: bool,
}

/// The ends of the bars' scale: from the values of the rows that are not sparse (of all, if every one is). Means of
/// differences either side of 0; shares from 0; other means from 0, or from their least where one is below it, or,
/// all of them below 0 (a radar's dB), from a little under the least to the largest.
fn scale(rows: &[Row], differences: bool) -> [f64; 2] {
    let ends = |sparse: bool| {
        rows.iter()
            .filter(|r| r.value.is_finite() && (sparse || !r.sparse))
            .fold((0.0f64, 0.0f64), |(lo, hi), r| (lo.min(r.value), hi.max(r.value)))
    };
    let most = rows.iter().filter(|r| r.value.is_finite() && !r.sparse).map(|r| r.value).reduce(f64::max);
    let (mut lo, mut hi) = ends(false);
    if (lo, hi) == (0.0, 0.0) {
        (lo, hi) = ends(true);
    }
    if differences {
        let most = (-lo).max(hi);
        (lo, hi) = (-most, most);
    } else if let Some(most) = most.filter(|&m| m < 0.0 && lo < m) {
        (lo, hi) = (lo - 0.15 * (most - lo), most);
    }
    if hi - lo <= 0.0 {
        hi = lo + 1.0;
    }
    [lo, hi]
}

/// What the chart is drawn from, now.
pub struct Input<'a> {
    pub info: &'a CubeInfo,
    /// which of the data the overview is (cube_detail.rs)
    pub source: u64,
    pub overview: &'a Arc<Overview>,
    /// every date is read: nothing is taken before
    pub complete: bool,
    /// the slots and what the quantity needs of each (cube3d::Picture)
    pub slots: &'a [i32],
    pub refs: &'a [i32],
    pub of: Quantity,
    /// the date of each slot
    pub axis: &'a [Option<usize>],
    /// the slots of the crop: the chart's
    pub slots_shown: Range<usize>,
    /// the columns and rows of a cropped block (from, from, to, to)
    pub area: Option<[usize; 4]>,
    pub gaps: bool,
    pub filter: Option<[f32; 2]>,
    /// the map's colours and range (the values' bars)
    pub cmap: usize,
    pub range: [f32; 2],
    /// the slot of the date the map shows
    pub mark: Option<usize>,
}

/// The sample, taken or being taken, and the counts of the last filter.
#[derive(Default)]
pub struct Profile {
    /// what the sample was taken from, and its quantity
    key: u64,
    of: Quantity,
    rx: Option<Receiver<(Quantity, Samples)>>,
    ready: Option<(Quantity, Arc<Samples>)>,
    inside: Option<([u32; 2], Vec<usize>)>,
    /// where the bars were drawn last (the self-test's pointer)
    pub seen: Option<Rect>,
}

/// The chart's width: 56 points at the default font, larger with the text.
pub fn width(ui: &Ui) -> f32 {
    crate::fit::scaled(ui, 56.0).max(crate::fit::text_width(ui, "\u{b1}0.0000", TextStyle::Body) + 2.0)
}

impl Profile {
    fn take(&mut self, ctx: &egui::Context, input: &Input) {
        if let Some((of, samples)) = self.rx.as_ref().and_then(|rx| rx.try_recv().ok()) {
            self.ready = Some((of, Arc::new(samples)));
            self.rx = None;
            self.inside = None;
        }
        if !input.complete {
            return;
        }
        let key = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (input.info.id, input.source, input.overview.layers_done(), input.slots, input.refs, input.of, input.area)
                .hash(&mut h);
            h.finish()
        };
        // (one at a time: the latest asked for is taken when the one under way has answered)
        if (self.key == key && self.of == input.of) || self.rx.is_some() {
            return;
        }
        (self.key, self.of) = (key, input.of);
        let (overview, of, area) = (input.overview.clone(), input.of, input.area);
        let (slots, refs) = (input.slots.to_vec(), input.refs.to_vec());
        let (tx, rx) = std::sync::mpsc::channel();
        let (ctx, viewport) = (ctx.clone(), ctx.viewport_id());
        janus_gdal::thread::Builder::new()
            .name("cube profile".into())
            .spawn(move || {
                let layers: Vec<&[f32]> = (0..overview.t).map(|t| overview.layer(t).unwrap_or(&[])).collect();
                let dates = slots.iter().filter(|&&t| t >= 0).count().max(1);
                let pixels = (VALUES / dates).clamp(LEAST_PIXELS, MOST_PIXELS);
                let area = area.unwrap_or([0, 0, overview.w, overview.h]);
                let samples = Samples::take([overview.w, overview.h], &layers, &slots, &refs, of, area, pixels);
                let _ = tx.send((of, samples));
                ctx.request_repaint_of(viewport);
            })
            .expect("thread");
        self.rx = Some(rx);
    }

    /// The chart is not drawn (classes, a narrow room): a sample under way is let go, taken again when it is.
    pub fn hidden(&mut self) {
        if self.rx.take().is_some() {
            self.key = 0;
        }
    }

    /// A sample is being taken.
    pub fn busy(&self) -> bool {
        self.rx.is_some()
    }

    /// The chart in a room of `size`. Returns the height in slots (0 at the bottom) clicked or dragged at.
    pub fn show(&mut self, ui: &mut Ui, size: egui::Vec2, input: &Input) -> Option<f32> {
        let (room, resp) = ui.allocate_exact_size(size, Sense::click_and_drag());
        self.take(ui.ctx(), input);
        let font = TextStyle::Body.resolve(ui.style());
        let line = ui.text_style_height(&TextStyle::Body);
        let ink = ui.visuals().text_color();
        let title = match (input.gaps, input.filter) {
            (true, _) => "missing",
            (false, Some(_)) => "in the\nfilter",
            (false, None) if input.area.is_some() => "area\nmean",
            (false, None) => "scene\nmean",
        };
        let painter = ui.painter_at(room);
        painter.text(pos2(room.center().x, room.top()), Align2::CENTER_TOP, title, font.clone(), ink);
        let bars = Rect::from_min_max(
            pos2(room.left(), room.top() + 2.0 * line + 2.0),
            pos2(room.right(), room.bottom() - line - 2.0),
        );
        self.seen = Some(bars);
        let bg = theme::map_background().map(|v| (v * 255.0).round() as u8);
        painter.rect_filled(bars, 2.0, Color32::from_rgb(bg[0], bg[1], bg[2]));

        let all = input.slots.len();
        let shown = input.slots_shown.clone();
        let (from, n) = (shown.start as f32, shown.len());
        let y_of = |slot: f32| bars.bottom() - (slot - from) / n.max(1) as f32 * bars.height();
        let mut clicked = None;
        let height = |p: egui::Pos2| from + ((bars.bottom() - p.y) / bars.height().max(1.0)).clamp(0.0, 1.0) * n as f32;
        if (resp.clicked() || resp.dragged())
            && let Some(p) = resp.interact_pointer_pos()
        {
            clicked = Some(height(p));
        }
        if resp.hovered() || resp.dragged() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
        }

        // the sample of this quantity (an older one of another is not shown under this one's name)
        let samples = self.ready.as_ref().filter(|r| r.0 == input.of).map(|r| r.1.clone());
        let samples = samples.filter(|s| s.slots.len() == all);
        let differences = input.of != Quantity::Value && !input.gaps && input.filter.is_none();
        let mut rows = Vec::new();
        if let Some(samples) = &samples {
            let filter = input.filter.filter(|_| !input.gaps);
            if let Some(f) = filter
                && self.inside.as_ref().is_none_or(|c| c.0 != f.map(f32::to_bits))
            {
                self.inside = Some((f.map(f32::to_bits), samples.inside(f)));
            }
            let what = match (input.gaps, filter, &self.inside) {
                (true, ..) => What::Missing,
                (false, Some(_), Some((_, counts))) => What::Share(counts),
                _ => What::Mean,
            };
            let pixel_rows = (bars.height() * ui.ctx().pixels_per_point()).floor().max(1.0) as usize;
            rows = samples.rows(what, shown.clone(), pixel_rows);
        }
        let [lo, hi] = scale(&rows, differences);
        let lut = colormaps::all()[input.cmap].lut();
        let colour = |t: f64| {
            let c = lut[(t.clamp(0.0, 1.0) * 255.0).round() as usize];
            Color32::from_rgb(c[0], c[1], c[2])
        };
        let inner = bars.shrink2(vec2(1.0, 0.0));
        let x_of = |v: f64| inner.left() + ((v - lo) / (hi - lo)).clamp(0.0, 1.0) as f32 * inner.width();
        for r in &rows {
            if !r.value.is_finite() {
                continue;
            }
            let fill = if input.gaps {
                Color32::from_rgb(WARM[0], WARM[1], WARM[2])
            } else if input.filter.is_some() {
                theme::accent()
            } else if differences {
                // (away from the pale middle and from the dark ends, which the dark ground would hide: a scene's
                // mean is small beside a voxel's difference)
                let v = (r.value / hi).clamp(-1.0, 1.0);
                colour(0.5 + v.signum() * (0.14 + 0.2 * v.abs()))
            } else {
                let [a, b] = input.range.map(f64::from);
                colour((r.value - a) / (b - a).max(1e-30))
            };
            let fill = if r.sparse { fill.gamma_multiply(0.3) } else { fill };
            let (a, b) = if differences { (x_of(0.0), x_of(r.value)) } else { (inner.left(), x_of(r.value)) };
            // (on whole pixels, or the rows show faint lines between them)
            let ppp = ui.ctx().pixels_per_point();
            let snap = |y: f32| (y * ppp).round() / ppp;
            let (foot, head) = (snap(y_of(r.first as f32)), snap(y_of(r.end as f32)));
            painter.rect_filled(Rect::from_x_y_ranges(a.min(b)..=a.max(b), head..=foot), 0.0, fill);
        }
        if differences {
            let x = x_of(0.0);
            let zero = Stroke::new(1.0, Color32::from_white_alpha(110));
            painter.line_segment([pos2(x, bars.top()), pos2(x, bars.bottom())], zero);
        }

        // the map's date: the block's mark
        if let Some(slot) = input.mark.filter(|m| shown.contains(m)) {
            let y = y_of(slot as f32 + 0.5);
            let across = [pos2(bars.left(), y), pos2(bars.right(), y)];
            painter.line_segment(across, Stroke::new(3.0, Color32::from_black_alpha(200)));
            painter.line_segment(across, Stroke::new(1.0, Color32::WHITE));
            painter.add(Shape::convex_polygon(
                vec![pos2(bars.left() + 8.0, y), pos2(bars.left(), y - 5.0), pos2(bars.left(), y + 5.0)],
                theme::accent(),
                Stroke::new(1.0, Color32::from_black_alpha(200)),
            ));
        }

        let info = input.info;
        let number = |v: f64| {
            if input.gaps || input.filter.is_some() {
                percent(v)
            } else if input.of != Quantity::Value {
                signed(v)
            } else {
                range_label(Mode::Value, v as f32, info)
            }
        };
        // the scale's end, where it fits (two figures for a difference or a mean: the chart is narrow)
        let end = |v: f64| {
            if input.gaps || input.filter.is_some() {
                percent(v)
            } else if input.of != Quantity::Value {
                format_g(v, 2)
            } else {
                range_label(Mode::Value, v as f32, info)
            }
        };
        if !rows.is_empty() {
            let text = |s: String| painter.layout_no_wrap(s, font.clone(), ink);
            let end = text(if differences { format!("\u{b1}{}", end(hi)) } else { end(hi) });
            if end.size().x <= room.width() {
                let x = if differences { room.center().x - end.size().x / 2.0 } else { room.right() - end.size().x };
                painter.galley(pos2(x, bars.bottom() + 2.0), end, ink);
            }
        }

        if let Some(p) = resp.hover_pos()
            && bars.contains(p)
        {
            let mut z = (height(p) as usize).min(shown.end.saturating_sub(1));
            // (between two plates: the nearest date's)
            if input.slots.get(z) == Some(&PLATE_GAP) {
                let near = shown.clone().filter(|&k| input.axis[k].is_some()).min_by_key(|&k| k.abs_diff(z));
                z = near.unwrap_or(z);
            }
            let row = rows.iter().find(|r| r.first <= z && z < r.end);
            let (first, end) = row.map_or((z, z + 1), |r| (r.first, r.end));
            let mut dates = input.axis.get(first..end).unwrap_or(&[]).iter().flatten();
            let label = |d: usize| {
                if info.spectral { format!("{:.1} nm", info.layers[d].time) } else { info.layers[d].label.clone() }
            };
            let from = dates.next().copied();
            let to = dates.last().copied();
            let mut lines = Vec::new();
            match (from, to) {
                (Some(a), Some(b)) => lines.push(format!("{} to {}", label(a), label(b))),
                (Some(a), None) => lines.push(label(a)),
                _ => {}
            }
            match row {
                Some(r) if r.value.is_finite() => {
                    let what = if input.gaps {
                        "of the pixels missing"
                    } else if input.filter.is_some() {
                        "of the values in the filter"
                    } else {
                        if input.area.is_some() { "the area's mean" } else { "the scene's mean" }
                    };
                    lines.push(format!("{} {what}", number(r.value)));
                    if !input.gaps {
                        lines.push(format!("valid at {} of the sampled pixels", percent(r.valid)));
                    }
                    if r.sparse {
                        lines.push(format!("under {:.0} %: drawn faint, not in the scale", SPARSE * 100.0));
                    }
                }
                Some(_) => lines.push("nothing here".to_string()),
                None => lines.push("reading...".to_string()),
            }
            resp.on_hover_text_at_pointer(lines.join("\n"));
        }
        clicked
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 10 x 10 pixels, 4 slots: a date of 1s, a break, a date of 3s at half the pixels, a date with 2 valid pixels of
    /// 100. The last 20 pixels never have a value.
    fn samples() -> Samples {
        let layer = |f: &dyn Fn(usize) -> f32| (0..100).map(|p| if p < 80 { f(p) } else { f32::NAN }).collect();
        let layers: [Vec<f32>; 3] = [
            layer(&|_| 1.0),
            layer(&|p| if p < 40 { 3.0 } else { f32::NAN }),
            layer(&|p| if p < 2 { 100.0 } else { f32::NAN }),
        ];
        let layers: Vec<&[f32]> = layers.iter().map(Vec::as_slice).collect();
        Samples::take([10, 10], &layers, &[0, -1, 1, 2], &[], Quantity::Value, [0, 0, 10, 10], 100)
    }

    #[test]
    fn rows_weigh_their_dates_by_their_values() {
        let s = samples();
        assert_eq!(s.ever, 80);
        let rows = s.rows(What::Mean, 0..4, 100);
        assert_eq!(rows.len(), 4);
        assert_eq!((rows[0].value, rows[0].valid, rows[0].sparse), (1.0, 1.0, false));
        // a break: no bar
        assert!(rows[1].value.is_nan());
        assert_eq!((rows[2].value, rows[2].valid), (3.0, 0.5));
        // 2 of 80: sparse, and not what the scale is of
        assert!(rows[3].sparse);
        assert_eq!(scale(&rows, false), [0.0, 3.0]);
        assert_eq!(scale(&rows, true), [-3.0, 3.0]);
        // every mean below 0: the chart is of their differences, not of how far from 0 they are
        let db = |v: f64| Row { value: v, sparse: false, ..rows[0] };
        assert_eq!(scale(&[db(-20.0), db(-10.0)], false), [-21.5, -10.0]);
        assert_eq!(scale(&[db(-20.0), db(-20.0)], false), [-20.0, 0.0]);
        // two rows of two slots: 80 ones alone (the break has no date); 40 threes and 2 hundreds
        let rows = s.rows(What::Mean, 0..4, 2);
        assert_eq!((rows[0].first, rows[0].end, rows[0].value), (0, 2, 1.0));
        assert!((rows[1].value - (40.0 * 3.0 + 200.0) / 42.0).abs() < 1e-12);
        assert_eq!(rows[1].valid, 42.0 / 160.0);
        assert!(!rows[1].sparse);
        let missing = s.rows(What::Missing, 0..4, 4);
        assert_eq!((missing[0].value, missing[2].value, missing[3].value), (0.0, 0.5, 0.975));
        assert!(missing[1].value.is_nan() && !missing[3].sparse);
        // the slots of a crop alone
        let cropped = s.rows(What::Mean, 2..4, 100);
        assert_eq!((cropped.len(), cropped[0].first, cropped[0].value), (2, 2, 3.0));
    }

    #[test]
    fn the_share_inside_a_filter() {
        let s = samples();
        let inside = s.inside([2.0, 3.0]);
        assert_eq!(inside, [0, 0, 40, 0]);
        let rows = s.rows(What::Share(&inside), 0..4, 4);
        assert_eq!((rows[0].value, rows[2].value, rows[3].value), (0.0, 1.0, 0.0));
        let all = s.rows(What::Share(&inside), 0..4, 1);
        assert!((all[0].value - 40.0 / 122.0).abs() < 1e-12);
        // nothing inside anywhere: a scale still
        assert_eq!(scale(&s.rows(What::Share(&[0; 4]), 0..4, 4), false), [0.0, 1.0]);
    }
}
