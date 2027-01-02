//! The 3D cube's filter of values (cube_view.rs): the map's value highlight, chosen here too, over a small
//! histogram of every date's values. The values outside it are see-through in the block and dimmed on the map. The
//! histogram is made from a sample of the overview, off the interface's thread. The anomalies' and changes' filters
//! are the same control over a sample of their values (cube_quantity.rs).

use std::sync::Arc;
use std::sync::mpsc::Receiver;

use egui::{Color32, CursorIcon, Rect, Sense, Shape, Stroke, Ui, pos2, vec2};
use janus_cache::Overview;
use janus_cube::multidim::format_g;
use janus_gpu::{Mode, colormaps};

use crate::app::State;
use crate::display::range_label;
use crate::theme;

/// The values sampled at most: the share shown is then within a few tenths of a point.
pub const SAMPLE: usize = 1_000_000;
/// How near a handle the pointer takes it, points.
const GRAB: f32 = 7.0;

/// The values of every date shown: a sorted sample of them, its histogram and the ends.
pub struct Values {
    sorted: Vec<f32>,
    /// the values across the plot: the ends of the values, without the far tails
    domain: [f32; 2],
    /// the step the values are multiples of, where they are (8 bit data, a scaled integer)
    step: Option<f32>,
    /// the least and largest value of all (the statistics')
    span: [f32; 2],
}

impl Values {
    /// From the overview's dates in `dates`, whose values run over `span`: of the columns and rows of `area` (from,
    /// from, to, to; None: all).
    pub fn of(overview: &Overview, dates: &[usize], area: Option<[usize; 4]>, span: [f32; 2]) -> Values {
        let (w, [x0, y0, x1, y1]) = (overview.w, area.unwrap_or([0, 0, overview.w, overview.h]));
        let pixels = (x1 - x0) * (y1 - y0);
        let total = pixels * dates.len();
        let step = total.div_ceil(SAMPLE).max(1);
        let mut sorted = Vec::with_capacity((total / step).min(SAMPLE) + dates.len());
        for (k, layer) in dates.iter().filter_map(|&t| overview.layer(t)).enumerate() {
            // (another start at each date, so the same pixels are not taken at every one)
            let start = k.wrapping_mul(7919) % step;
            let taken = (start..pixels).step_by(step).map(|p| layer[(y0 + p / (x1 - x0)) * w + x0 + p % (x1 - x0)]);
            sorted.extend(taken.filter(|v| v.is_finite()));
        }
        sorted.sort_unstable_by(f32::total_cmp);
        Values::from_sorted(sorted, span)
    }

    /// From a sorted sample of values that run over `span`.
    pub fn from_sorted(sorted: Vec<f32>, span: [f32; 2]) -> Values {
        let at = |q: f64| sorted.get(((sorted.len().max(1) - 1) as f64 * q).round() as usize).copied();
        // the tails left out of the plot where they would squash the rest
        let (mut lo, mut hi) = (at(0.001).unwrap_or(span[0]), at(0.999).unwrap_or(span[1]));
        let near = 0.15 * (hi - lo);
        if lo - span[0] <= near {
            lo = span[0];
        }
        if span[1] - hi <= near {
            hi = span[1];
        }
        if hi.partial_cmp(&lo) != Some(std::cmp::Ordering::Greater) {
            hi = lo + (lo.abs() * 1e-6).max(1e-6);
        }
        let step = step_of(&sorted);
        Values { sorted, domain: [lo, hi], step, span }
    }

    /// The histogram's bars across the domain, about `columns` of them, as (from, to, count a unit): the values
    /// past the domain's ends go in the end bars. Values that are multiples of a step get bars a whole number of
    /// steps wide, so that none takes one value more than its neighbours.
    fn bars(&self, columns: usize) -> Vec<(f32, f32, f32)> {
        let [lo, hi] = self.domain;
        let mut width = (hi - lo) / columns.max(1) as f32;
        let mut first = lo;
        if let Some(step) = self.step.filter(|&s| s > width * 0.05) {
            width = (width / step).round().max(1.0) * step;
            // (the edges half way between two values)
            first = lo - 0.5 * step;
        }
        let n = (((hi - first) / width).ceil() as usize).clamp(1, 4 * columns.max(1));
        let below = |v: f32| self.sorted.partition_point(|&x| x < v);
        let mut start = 0;
        (0..n)
            .map(|c| {
                let (a, b) = (first + c as f32 * width, first + (c + 1) as f32 * width);
                let end = if c + 1 == n { self.sorted.len() } else { below(b) };
                let count = end.saturating_sub(start);
                start = end;
                (a, b, count as f32 / width)
            })
            .collect()
    }

    /// The share of the values from `lo` to `hi`.
    pub fn share(&self, [lo, hi]: [f32; 2]) -> f64 {
        let first = self.sorted.partition_point(|&v| v < lo);
        let end = self.sorted.partition_point(|&v| v <= hi);
        end.saturating_sub(first) as f64 / self.sorted.len().max(1) as f64
    }

    /// The value `q` of the way up the sorted sample (0 the least).
    pub fn quantile(&self, q: f64) -> f32 {
        self.sorted.get(((self.sorted.len().max(1) - 1) as f64 * q).round() as usize).copied().unwrap_or(0.0)
    }

    /// The least and largest value there can be.
    pub fn span(&self) -> [f32; 2] {
        self.span
    }

    /// The ends of the plot: the values', without the far tails.
    pub fn domain(&self) -> [f32; 2] {
        self.domain
    }

    /// The range chosen, None where it takes every value.
    fn chosen(&self, [lo, hi]: [f32; 2]) -> Option<[f32; 2]> {
        (lo > self.span[0] || hi < self.span[1]).then_some([lo, hi.max(lo)])
    }

    /// The range of the 2 % at the low end, or the `high` one.
    pub fn tail(&self, high: bool) -> Option<[f32; 2]> {
        let range = match high {
            false => [self.span[0], self.quantile(0.02)],
            true => [self.quantile(0.98), self.span[1]],
        };
        self.chosen(range)
    }

    /// The value at `f` (0 to 1) of the plot: its ends stand for the values' own.
    fn value_at(&self, f: f32) -> f32 {
        if f <= 0.0 {
            self.span[0]
        } else if f >= 1.0 {
            self.span[1]
        } else {
            self.domain[0] + f * (self.domain[1] - self.domain[0])
        }
    }

    fn place(&self, v: f32) -> f32 {
        ((v - self.domain[0]) / (self.domain[1] - self.domain[0])).clamp(0.0, 1.0)
    }
}

/// The step the sorted values are multiples of (counted from the least), if nearly all of them are: the least
/// difference between two of them, looked for where there are at most 4000 steps across them.
fn step_of(sorted: &[f32]) -> Option<f32> {
    let (&lo, &hi) = (sorted.first()?, sorted.last()?);
    let least = sorted.windows(2).map(|w| w[1] - w[0]).filter(|&d| d > (hi - lo) * 1e-6).fold(f32::MAX, f32::min);
    if least == f32::MAX || (hi - lo) / least > 4000.0 {
        return None;
    }
    let off = |v: f32| {
        let k = (v - lo) / least;
        (k - k.round()).abs()
    };
    let every = (sorted.len() / 2000).max(1);
    let checked = sorted.iter().step_by(every);
    let (n, far) = checked.fold((0, 0), |(n, far), &v| (n + 1, far + usize::from(off(v) > 0.05)));
    (far * 100 <= n).then_some(least)
}

/// The unit written after the numbers of a series: "dB" for a radar's powers in decibels.
pub fn unit(info: &janus_cube::CubeInfo) -> &'static str {
    if info.power_db() { " dB" } else { "" }
}

/// The values (or what else is counted over the dates), ready or being taken.
pub struct ValuesJob<T = Values> {
    /// what the values were taken from
    key: u64,
    rx: Option<Receiver<T>>,
    ready: Option<Arc<T>>,
}

impl<T> Default for ValuesJob<T> {
    fn default() -> Self {
        ValuesJob { key: 0, rx: None, ready: None }
    }
}

impl<T: Send + 'static> ValuesJob<T> {
    /// The values last taken.
    pub fn ready(&self) -> Option<&Arc<T>> {
        self.ready.as_ref()
    }

    /// Values are being taken.
    pub fn busy(&self) -> bool {
        self.rx.is_some()
    }

    /// The values that `take` takes, taken again when `key` changes (in a thread; the old ones stay until then).
    pub fn get<F: FnOnce() -> T + Send + 'static>(
        &mut self,
        ctx: &egui::Context,
        key: u64,
        take: impl FnOnce() -> F,
    ) -> Option<Arc<T>> {
        if let Some(v) = self.rx.as_ref().and_then(|rx| rx.try_recv().ok()) {
            self.ready = Some(Arc::new(v));
            self.rx = None;
        }
        if self.key != key {
            self.key = key;
            let (tx, rx) = std::sync::mpsc::channel();
            let (take, ctx) = (take(), ctx.clone());
            let viewport = ctx.viewport_id();
            janus_gdal::thread::Builder::new()
                .name("cube values".into())
                .spawn(move || {
                    let _ = tx.send(take());
                    ctx.request_repaint_of(viewport);
                })
                .expect("thread");
            self.rx = Some(rx);
        }
        self.ready.clone()
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Grip {
    Lo,
    Hi,
    Both,
}

/// What the control says and offers for what it filters.
pub struct FilterStyle {
    /// what the numbers are: "Values", "Anomalies", "Changes"
    pub what: &'static str,
    /// differences: written with their sign
    pub signed: bool,
    /// buttons for the strongest 2 % at each end, by the sample
    pub tails: Option<[&'static str; 2]>,
    /// the colours of the bars
    pub cmap: usize,
}

/// A number with its sign.
pub fn signed(v: f64) -> String {
    let text = format_g(v, 4);
    if v > 0.0 { format!("+{text}") } else { text }
}

/// What the control was asked to do.
#[derive(Clone, Copy, PartialEq)]
pub enum Asked {
    Nothing,
    /// a range, None: every value
    Range(Option<[f32; 2]>),
    /// the values outside the range hidden, else dimmed
    Hide(bool),
}

impl State {
    /// "Values from ... to ...", the histogram with its two handles, the share shown and Clear, `width` wide.
    /// `range`: the colormap's, for the bars' colours; `hidden`: the values outside the range see-through.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cube_values_ui(
        &mut self,
        ui: &mut Ui,
        values: &Values,
        filter: Option<[f32; 2]>,
        hidden: bool,
        range: [f32; 2],
        width: f32,
        style: &FilterStyle,
    ) -> Asked {
        let Some(info) = self.session.as_ref().map(|s| s.info.clone()) else { return Asked::Nothing };
        let mut asked = Asked::Nothing;
        let [lo, hi] = filter.unwrap_or(values.span);
        let db = unit(&info);
        let label = |v: f64| {
            let number = if style.signed { signed(v) } else { range_label(Mode::Value, v as f32, &info) };
            number + db
        };
        let speed = f64::from(values.domain[1] - values.domain[0]) / 400.0;
        let (mut a, mut b) = (lo, hi);
        ui.horizontal_wrapped(|ui| {
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
            let number = |ui: &mut Ui, v: &mut f32| {
                let parse = |s: &str| s.split_whitespace().next().and_then(|s| s.parse().ok());
                let drag = egui::DragValue::new(v).speed(speed).custom_formatter(|v, _| label(v)).custom_parser(parse);
                ui.add(drag).on_hover_text("Drag, or click and type").changed()
            };
            ui.label(format!("{} from", style.what));
            let lo_set = number(ui, &mut a);
            ui.label("to");
            let hi_set = number(ui, &mut b);
            if lo_set || hi_set {
                // (the one typed keeps its value, the other follows if passed)
                if lo_set {
                    b = b.max(a);
                } else {
                    a = a.min(b);
                }
                asked = Asked::Range(values.chosen([a, b]));
            }
        });

        let scale = crate::fit::scale_of(ui.ctx());
        let (rect, resp) = ui.allocate_exact_size(vec2(width, 40.0 * scale), Sense::click_and_drag());
        self.cube_view.seen_values = rect;
        let plot = rect.shrink2(vec2(5.0, 0.0));
        let x_of = |v: f32| plot.left() + values.place(v) * plot.width();
        let (xl, xh) = (x_of(lo), x_of(hi));
        let near = |x: f32| {
            let (dl, dh) = ((x - xl).abs(), (x - xh).abs());
            if dl.min(dh) <= GRAB {
                // (both on one spot: the side of the pointer says which)
                Some(if dl < dh || (dl == dh && x < xl) { Grip::Lo } else { Grip::Hi })
            } else if x > xl && x < xh && filter.is_some() {
                Some(Grip::Both)
            } else {
                None
            }
        };
        let id = resp.id.with("grip");
        if resp.drag_started()
            && let Some(p) = ui.input(|i| i.pointer.press_origin())
        {
            // outside the range: its nearer end jumps there
            let g = near(p.x).unwrap_or(if (p.x - xl).abs() < (p.x - xh).abs() { Grip::Lo } else { Grip::Hi });
            ui.data_mut(|d| d.insert_temp(id, (g, lo, hi, p.x)));
        }
        let held = ui.data(|d| d.get_temp::<(Grip, f32, f32, f32)>(id)).filter(|_| resp.dragged());
        if let (Some((g, lo0, hi0, x0)), Some(p)) = (held, resp.interact_pointer_pos()) {
            let f = (p.x - plot.left()) / plot.width();
            let next = match g {
                Grip::Lo => [values.value_at(f).min(hi0), hi0],
                Grip::Hi => [lo0, values.value_at(f).max(lo0)],
                Grip::Both => {
                    // both by what the pointer moved, the width kept, stopped at the ends
                    let (a, b) = (values.place(lo0), values.place(hi0));
                    let d = ((p.x - x0) / plot.width()).clamp(-a, 1.0 - b);
                    let end = |f: f32, v: f32| if d == 0.0 { v } else { values.value_at(f + d) };
                    [end(a, lo0), end(b, hi0)]
                }
            };
            if next != [lo, hi] {
                asked = Asked::Range(values.chosen(next));
            }
        }
        if resp.drag_stopped() {
            ui.data_mut(|d| d.remove::<(Grip, f32, f32, f32)>(id));
        }
        if resp.double_clicked() {
            asked = Asked::Range(None);
        }
        let hot = held.map(|h| h.0).or_else(|| resp.hover_pos().and_then(|p| near(p.x)));
        if resp.hovered() || resp.dragged() {
            ui.ctx().set_cursor_icon(match hot {
                Some(Grip::Lo | Grip::Hi) => CursorIcon::ResizeHorizontal,
                Some(Grip::Both) if resp.dragged() => CursorIcon::Grabbing,
                Some(Grip::Both) => CursorIcon::Grab,
                None => CursorIcon::ResizeHorizontal,
            });
        }

        // the bars, the height by the square root so that the tails are seen, in the map's colours where shown
        let painter = ui.painter_at(rect);
        let bg = theme::map_background().map(|v| (v * 255.0).round() as u8);
        painter.rect_filled(plot, 2.0, Color32::from_rgb(bg[0], bg[1], bg[2]));
        let bars = values.bars((plot.width().round() as usize).max(1));
        // (the tails heaped in the end bars do not set the height)
        let inner = bars.get(1..bars.len().saturating_sub(1)).unwrap_or(&[]);
        let most = inner.iter().map(|b| b.2).fold(0f32, f32::max).max(f32::MIN_POSITIVE);
        let lut = colormaps::all()[style.cmap].lut();
        let [d0, d1] = values.domain;
        let at = |v: f32| plot.left() + ((v - d0) / (d1 - d0)).clamp(0.0, 1.0) * plot.width();
        for &(a, b, density) in &bars {
            if density <= 0.0 {
                continue;
            }
            let v = 0.5 * (a + b);
            let h = (density / most).min(1.0).sqrt() * (plot.height() - 3.0);
            let colour = if filter.is_none_or(|_| v >= lo && v <= hi) {
                let t = ((v - range[0]) / (range[1] - range[0]).max(1e-30)).clamp(0.0, 1.0);
                let c = lut[(t * 255.0).round() as usize];
                Color32::from_rgb(c[0], c[1], c[2])
            } else {
                Color32::from_gray(80)
            };
            let bar = Rect::from_min_max(pos2(at(a), plot.bottom() - h), pos2(at(b), plot.bottom()));
            painter.rect_filled(bar, 0.0, colour);
        }
        // the handles
        for (x, grip) in [(xl, Grip::Lo), (xh, Grip::Hi)] {
            let on = hot == Some(grip) || hot == Some(Grip::Both);
            let colour = if on { theme::accent() } else { Color32::from_gray(235) };
            painter.line_segment([pos2(x, plot.top()), pos2(x, plot.bottom())], Stroke::new(3.0, Color32::BLACK));
            painter.line_segment([pos2(x, plot.top()), pos2(x, plot.bottom())], Stroke::new(1.5, colour));
            painter.add(Shape::convex_polygon(
                vec![pos2(x - 5.0, plot.top()), pos2(x + 5.0, plot.top()), pos2(x, plot.top() + 7.0 * scale)],
                colour,
                Stroke::new(1.0, Color32::BLACK),
            ));
        }
        let of = match style.signed {
            false => "Every date's values",
            true => "The values shown, at every date of a sample of pixels",
        };
        resp.on_hover_text(format!(
            "{of} (height: square root of the count). Drag a handle, or between them to move both;\n\
             double click: every value. What is outside is dimmed or see-through here (the values and the\n\
             anomaly from the mean: on the map too).",
        ));

        ui.horizontal_wrapped(|ui| {
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
            if let Some([low, high]) = style.tails {
                let tip = |end: &str| format!("The 2 % of the sample that are {end}, and only those, if hidden");
                let first = ui.small_button(low).on_hover_text(tip("the lowest"));
                self.cube_view.seen_tail = first.rect;
                if first.clicked() {
                    asked = Asked::Range(values.tail(false));
                }
                if ui.small_button(high).on_hover_text(tip("the highest")).clicked() {
                    asked = Asked::Range(values.tail(true));
                }
            }
            match filter {
                Some(r) => {
                    let share = values.share(r) * 100.0;
                    // (beside the two buttons there is less room)
                    let shown = if style.tails.is_some() { "shown" } else { "of the values shown" };
                    ui.colored_label(theme::accent(), format!("{share:.1} % {shown}"));
                    if ui.small_button("Clear").on_hover_text("Every value shown again").clicked() {
                        asked = Asked::Range(None);
                    }
                    let mut hide = hidden;
                    let tip = "The values outside the range see-through, else dimmed as on the map (the block whole:\n\
                               its sides say when, its top where). A long series starts dimmed.";
                    if ui.checkbox(&mut hide, "Hide the others").on_hover_text(tip).changed() {
                        asked = Asked::Hide(hide);
                    }
                }
                None => {
                    ui.weak("All values shown");
                }
            }
        });
        asked
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bars_of_stepped_values_are_even() {
        // 100 values, each as often as the next: bars of whole steps, all alike but the ends
        let sorted: Vec<f32> = (0..10_000).map(|i| (i / 100) as f32).collect();
        assert_eq!(step_of(&sorted), Some(1.0));
        let v = Values { sorted, domain: [0.0, 99.0], step: Some(1.0), span: [0.0, 99.0] };
        let bars = v.bars(40);
        assert!(bars[1..bars.len() - 2].iter().all(|b| (b.2 - 100.0).abs() < 1e-3), "{bars:?}");
        // a continuum has no step
        let sorted: Vec<f32> = (0..10_000).map(|i| (i as f32 / 10_000.0).powi(2)).collect();
        assert_eq!(step_of(&sorted), None);
    }

    #[test]
    fn the_share_and_the_ends() {
        let sorted: Vec<f32> = (0..1000).map(|i| i as f32 / 1000.0).collect();
        let v = Values { sorted, domain: [0.1, 0.9], step: None, span: [-5.0, 0.999] };
        assert_eq!(v.share([0.5, 2.0]), 0.5);
        assert_eq!(v.share([0.25, 0.4995]), 0.25);
        // a handle at an end of the plot stands for the end of the values
        assert_eq!((v.value_at(0.0), v.value_at(1.0)), (-5.0, 0.999));
        assert!((v.value_at(0.5) - 0.5).abs() < 1e-6);
        assert_eq!(v.chosen([-5.0, 0.999]), None);
        assert_eq!(v.chosen([0.2, 0.999]), Some([0.2, 0.999]));
    }
}
