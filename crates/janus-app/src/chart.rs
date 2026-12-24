//! The time series chart (src/app.cpp, uiSeries): the cursor's series (the overview's at once, the exact one when
//! read), the pins', the ROI's mean with its spread, and those of every other visible layer; in the chart's style,
//! as values, anomalies or z-scores, with trends; the current date as a line, a click or a drag picks the date. The
//! axis is a date axis: its marks fall on days, months or years (ImPlot's time axis), labelled as precisely as they
//! need.

use egui::{Color32, ComboBox, FontId, Ui};
use egui_plot::{
    Bar, BarChart, BoxElem, BoxPlot, BoxSpread, GridInput, GridMark, Line, MarkerShape, Plot, PlotPoints, Points, VLine,
};
use janus_cube::dates::{civil_from_days, days_from_civil};
use janus_cube::stats::{SeriesStats, cusum, month_of, monthly_climatology};

use crate::app::State;
use crate::chart_axis::{Affine, DualAxes, Look, median_gap};

const DAY: f64 = 86400.0;
const MONTH: f64 = 30.44 * DAY;
const YEAR: f64 = 365.2425 * DAY;

/// Marks of a date axis: the finest of days, months or years spaced enough for a label, and coarser ones.
pub fn time_marks(input: GridInput) -> Vec<GridMark> {
    let (a, b) = input.bounds;
    // egui asks for marks at least 8 points apart: the points of one value unit
    let per_point = input.base_step_size / 8.0;
    let steps: [(f64, u32); 16] = [
        (DAY, 0),
        (2.0 * DAY, 0),
        (7.0 * DAY, 0),
        (14.0 * DAY, 0),
        (MONTH, 1),
        (2.0 * MONTH, 2),
        (3.0 * MONTH, 3),
        (6.0 * MONTH, 6),
        (YEAR, 12),
        (2.0 * YEAR, 24),
        (5.0 * YEAR, 60),
        (10.0 * YEAR, 120),
        (20.0 * YEAR, 240),
        (50.0 * YEAR, 600),
        (100.0 * YEAR, 1200),
        (500.0 * YEAR, 6000),
    ];
    // the finest step whose labels (a year, a month or a day; ProggyClean's 7 points a character) fit apart, as
    // ImPlot's: every 2 years over 40 on a chart of 800 points
    let label = |months: u32| match months {
        0 => 10.0,
        m if m % 12 == 0 => 4.0,
        _ => 7.0,
    } * 7.0
        + 4.0;
    let i = steps.iter().position(|s| s.0 >= label(s.1) * per_point).unwrap_or(steps.len() - 1);
    let mut marks: Vec<GridMark> = Vec::new();
    // and the next coarser step whose marks are among these (a stronger line on some of them)
    let (s, m) = steps[i];
    let nested = |c: &&(f64, u32)| {
        if m == 0 { c.1 == 0 && (c.0 / s).fract() == 0.0 } else { c.1.is_multiple_of(m) }
    };
    let coarser = steps[i + 1..].iter().find(nested);
    for &(step, months) in std::iter::once(&steps[i]).chain(coarser) {
        let mut level = Vec::new();
        if months == 0 {
            let k = (step / DAY) as i64;
            let first = ((a / DAY).floor() as i64).div_euclid(k) * k;
            let mut d = first;
            while (d as f64) * DAY <= b && level.len() < 2000 {
                level.push(GridMark { value: d as f64 * DAY, step_size: step });
                d += k;
            }
        } else {
            let (y0, m0, _) = civil_from_days((a / DAY).floor() as i64);
            let mut idx = (i64::from(y0) * 12 + i64::from(m0) - 1).div_euclid(i64::from(months)) * i64::from(months);
            loop {
                let (y, m) = (idx.div_euclid(12) as i32, idx.rem_euclid(12) as u32 + 1);
                let v = days_from_civil(y, m, 1) as f64 * DAY;
                if v > b || level.len() >= 2000 {
                    break;
                }
                if v >= a {
                    level.push(GridMark { value: v, step_size: step });
                }
                idx += i64::from(months);
            }
        }
        // a coarser mark on a finer one: one mark, of the coarser step (one label)
        for m in level {
            match marks.iter_mut().find(|x| x.value == m.value) {
                Some(x) => x.step_size = m.step_size,
                None => marks.push(m),
            }
        }
    }
    marks
}

/// A date axis on `plot`: `time_marks`, labelled by `time_label` (all of them: the marks are already spaced for
/// their labels, which egui_plot would hide under 60 points), in `color` if given.
pub fn time_axis(plot: Plot<'_>, color: Option<Color32>) -> Plot<'_> {
    let mut axis = egui_plot::AxisHints::new_x().formatter(|m, _| time_label(m)).label_spacing(20.0..=21.0);
    if let Some(c) = color {
        axis = axis.tick_label_color(c);
    }
    plot.x_grid_spacer(time_marks).custom_x_axes(vec![axis])
}

/// A mark's label: a year, a month or a day, as fine as its step.
pub fn time_label(mark: GridMark) -> String {
    let (y, m, d) = civil_from_days((mark.value / DAY).round() as i64);
    if mark.step_size >= YEAR * 0.99 {
        format!("{y}")
    } else if mark.step_size >= MONTH * 0.99 {
        format!("{y}-{m:02}")
    } else {
        format!("{y}-{m:02}-{d:02}")
    }
}

/// The chart's options (the C++'s plotStyle_, plotValues_, trendKind_, yFromMap_, roiSpread_).
pub struct ChartOptions {
    /// 0 lines, 1 lines + markers, 2 markers, 3 stems, 4 stairs, 5 bars
    pub style: usize,
    /// 0 values, 1 anomaly (- the series' mean), 2 z-score, 3 seasonal anomaly (- the month's mean), 4 CUSUM of
    /// the anomalies (seasonal ones when dated)
    pub values: usize,
    /// 0 none, 1 OLS, 2 Sen
    pub trend: usize,
    /// the Y axis locked to the map's colour range
    pub y_from_map: bool,
    /// the ROI: 0 mean only, 1 + the p10-p90 band, 2 + a box plot per date, 3 + a fan (p10-p90, p25-p75, median),
    /// 4 + its values' density
    pub roi_spread: usize,
    /// a strip of the main series' values as colours under the chart (warming stripes)
    pub stripes: bool,
    /// a categorical layer's series: 0 steps + markers, 1 steps, 2 markers, 3 a block per date (CLASS_STYLES)
    pub class_style: usize,
    /// the right Y axis locked to the map's colour range of its layer
    pub y_from_map_right: bool,
    /// each layer's series (by its name): on the right axis, as bars, shifted by a lag (Series axes)
    pub looks: std::collections::HashMap<String, Look>,
    /// a radar series of several passes: a line per pass, each with its marker and line style
    pub per_pass: bool,
}

impl Default for ChartOptions {
    fn default() -> Self {
        ChartOptions {
            style: 1,
            values: 0,
            trend: 1,
            y_from_map: false,
            roi_spread: 1,
            stripes: true,
            class_style: 0,
            y_from_map_right: false,
            looks: Default::default(),
            per_pass: true,
        }
    }
}

impl ChartOptions {
    /// How a layer's series are drawn.
    pub fn look(&self, layer: &str) -> Look {
        self.looks.get(layer).cloned().unwrap_or_default()
    }

    /// Options as `--chart` gives them: style=N,values=N,trend=N,spread=N,stripes=0|1,classes=N (those out of range
    /// left);
    /// layers=0|1 (the active layer's series or every visible layer's) returned, the State's to set.
    pub fn set(&mut self, spec: &str) -> Option<i32> {
        let mut layers = None;
        for (k, v) in spec.split(',').filter_map(|kv| kv.split_once('=')) {
            let Ok(v) = v.trim().parse::<usize>() else { continue };
            match k.trim() {
                "style" if v < 6 => self.style = v,
                "values" if v < VALUES.len() => self.values = v,
                "trend" if v < 3 => self.trend = v,
                "spread" if v < 5 => self.roi_spread = v,
                "stripes" => self.stripes = v != 0,
                "classes" if v < CLASS_STYLES.len() => self.class_style = v,
                "layers" => layers = Some(i32::from(v != 0)),
                _ => {}
            }
        }
        layers
    }
}

/// A categorical layer's styles (ChartOptions::class_style): its classes are codes, so no line between them.
const CLASS_STYLES: [&str; 4] = ["Steps + markers", "Steps", "Markers", "Class blocks"];

/// One marker shape per layer (the other layers' series).
fn layer_marker(i: usize) -> MarkerShape {
    const M: [MarkerShape; 6] = [
        MarkerShape::Circle,
        MarkerShape::Square,
        MarkerShape::Diamond,
        MarkerShape::Up,
        MarkerShape::Down,
        MarkerShape::Cross,
    ];
    M[i % M.len()]
}

/// The line style of a pass: solid, dashed, dotted (the passes beyond them differ by their markers).
fn pass_style(k: usize) -> (egui_plot::LineStyle, &'static str) {
    match k % 3 {
        0 => (egui_plot::LineStyle::Solid, "solid"),
        1 => (egui_plot::LineStyle::dashed_dense(), "dashed"),
        _ => (egui_plot::LineStyle::dotted_dense(), "dotted"),
    }
}

/// A pass' name in the legend: the pass, and how it is told apart (its lines' style, its markers' shape).
fn pass_name(pass: &str, k: usize, lines: bool, markers: bool) -> String {
    const SHAPES: [&str; 6] = ["circles", "squares", "diamonds", "triangles up", "triangles down", "crosses"];
    let style = lines.then(|| pass_style(k).1);
    let shape = markers.then(|| SHAPES[k % SHAPES.len()]);
    format!("{pass} ({})", style.into_iter().chain(shape).collect::<Vec<_>>().join(", "))
}

/// The pass of each date of a series as its place in `names` (those it lacks added), None for a date of unknown pass;
/// None for a series without two passes.
pub(crate) fn pass_index(info: &janus_cube::CubeInfo, names: &mut Vec<String>) -> Option<Vec<Option<usize>>> {
    let passes = info.passes();
    if passes.is_empty() {
        return None;
    }
    let mut of = vec![None; info.t()];
    for (pass, dates) in passes {
        let k = names.iter().position(|n| *n == pass).unwrap_or_else(|| {
            names.push(pass);
            names.len() - 1
        });
        for t in dates {
            of[t] = Some(k);
        }
    }
    Some(of)
}

/// The lines of a series drawn one per pass: for each of the `n` passes, the pieces joining its own dates in each run
/// (one of its dates without a value breaks them; the other passes' dates do not).
fn split_passes(
    xs: &[f64],
    ys: &[f64],
    runs: &[(usize, usize)],
    of: &[Option<usize>],
    n: usize,
) -> Vec<Vec<Vec<[f64; 2]>>> {
    (0..n)
        .map(|k| {
            runs.iter()
                .flat_map(|&(b, e)| {
                    let own: Vec<usize> = (b..e.min(xs.len())).filter(|&t| of[t] == Some(k)).collect();
                    let x: Vec<f64> = own.iter().map(|&t| xs[t]).collect();
                    let y: Vec<f64> = own.iter().map(|&t| ys[t]).collect();
                    pieces(&x, &y, &[(0, x.len())])
                })
                .collect()
        })
        .collect()
}

/// A series drawn a line per pass, in one colour: the passes told apart by their markers and line styles, the dates of
/// unknown pass as points on their own, the passes hidden in the legend left out.
pub(crate) struct ByPass<'a> {
    pub of: &'a [Option<usize>],
    pub hidden: &'a [bool],
    pub runs: &'a [(usize, usize)],
    /// as ChartOptions::style: 0 lines, 1 lines + markers, 2 markers, 3 stems, 4 stairs
    pub style: usize,
    /// "Lines + markers": the markers drawn
    pub markers: bool,
    /// the stems' foot
    pub base: f64,
    /// the markers' ring (the chart's background)
    pub halo: Option<Color32>,
}

impl ByPass<'_> {
    pub fn draw(
        &self,
        plot: &mut egui_plot::PlotUi,
        name: &str,
        (xs, ys): (&[f64], &[f64]),
        color: Color32,
        (width, radius): (f32, f32),
    ) {
        let n = self.hidden.len();
        let valid: Vec<usize> = (0..xs.len().min(ys.len())).filter(|&t| ys[t].is_finite()).collect();
        let Some(&first) = valid.first() else { return };
        // the series' colour in the legend (a line of one point: nothing drawn)
        let point = PlotPoints::from(vec![[xs[first], ys[first]]]);
        plot.line(Line::new(name, point).color(color).width(width));
        let shown = |k: Option<usize>| k.is_some_and(|k| !self.hidden[k]);
        if self.style == 3 {
            for &t in valid.iter().filter(|&&t| shown(self.of[t])) {
                let stem = PlotPoints::from(vec![[xs[t], self.base], [xs[t], ys[t]]]);
                plot.line(Line::new(name, stem).color(color).width(width));
            }
        } else if self.style != 2 {
            for (k, own) in split_passes(xs, ys, self.runs, self.of, n).into_iter().enumerate() {
                if self.hidden[k] {
                    continue;
                }
                for mut piece in own {
                    if self.style == 4 {
                        // a value holds until the pass' next date
                        piece = piece
                            .iter()
                            .enumerate()
                            .flat_map(|(i, p)| [Some(*p), piece.get(i + 1).map(|q| [q[0], p[1]])])
                            .flatten()
                            .collect();
                    }
                    let line = Line::new(name, PlotPoints::from(piece)).color(color).width(width);
                    plot.line(line.style(pass_style(k).0));
                }
            }
        }
        if matches!(self.style, 2 | 3) || (self.style == 1 && self.markers) {
            for k in (0..n).filter(|&k| !self.hidden[k]) {
                let own: Vec<[f64; 2]> =
                    valid.iter().filter(|&&t| self.of[t] == Some(k)).map(|&t| [xs[t], ys[t]]).collect();
                if own.is_empty() {
                    continue;
                }
                let points = || Points::new(name, PlotPoints::from(own.clone())).shape(layer_marker(k));
                if let Some(halo) = self.halo {
                    plot.points(points().color(halo).radius(radius + 1.6));
                }
                plot.points(points().color(color).radius(radius + 0.2));
            }
        }
        let unknown: Vec<[f64; 2]> = valid.iter().filter(|&&t| self.of[t].is_none()).map(|&t| [xs[t], ys[t]]).collect();
        if !unknown.is_empty() {
            plot.points(Points::new(name, PlotPoints::from(unknown)).color(color).radius(radius).filled(false));
        }
    }
}

/// The legend's entries of the passes (in a neutral colour), and of the dates of unknown pass: each a point on a value
/// drawn (`at`), which shows nothing.
pub(crate) fn pass_legend(plot: &mut egui_plot::PlotUi, names: &[String], at: [f64; 2], color: Color32) {
    for name in names {
        plot.line(Line::new(name.as_str(), PlotPoints::from(vec![at])).color(color));
    }
}

/// The passes' names in a line at the top of a plot whose legend has no room for them, on its left or right.
pub(crate) fn pass_key(ui: &Ui, frame: egui::Rect, names: &[String], side: egui::Align) {
    if names.is_empty() {
        return;
    }
    let v = ui.visuals();
    let font = egui::TextStyle::Small.resolve(ui.style());
    let painter = ui.painter_at(frame);
    let galley = painter.layout(names.join("    "), font, v.text_color(), (frame.width() - 16.0).max(40.0));
    let size = galley.size() + egui::vec2(8.0, 4.0);
    let left = if side == egui::Align::RIGHT { frame.right() - size.x - 4.0 } else { frame.left() + 4.0 };
    let r = egui::Rect::from_min_size(egui::pos2(left, frame.top() + 2.0), size);
    painter.rect_filled(r, 3.0, v.extreme_bg_color.gamma_multiply(0.8));
    painter.galley(r.min + egui::vec2(4.0, 2.0), galley, v.text_color());
}

/// The legend's name of the dates of unknown pass.
pub(crate) const UNKNOWN_PASS: &str = "unknown pass (hollow points)";

/// The legend's names of the passes, and UNKNOWN_PASS when `unknown`.
pub(crate) fn pass_names(passes: &[String], lines: bool, markers: bool, unknown: bool) -> Vec<String> {
    let mut v: Vec<String> = passes.iter().enumerate().map(|(k, p)| pass_name(p, k, lines, markers)).collect();
    if unknown {
        v.push(UNKNOWN_PASS.into());
    }
    v
}

/// The "values" option's names (ChartOptions::values).
const VALUES: [&str; 5] =
    ["Values", "Anomaly (- mean)", "Standardized (z-score)", "Seasonal anomaly", "CUSUM of anomalies"];

/// How a series is shown: as stored, minus its mean, standardized, minus its calendar month's mean (the seasonal
/// cycle taken out), or the running sum of those anomalies (CUSUM: a change of slope is a change of level).
#[derive(Clone, Copy)]
pub(crate) struct AsShown {
    values: usize,
    mean: f64,
    std: f64,
    /// the mean of each calendar month (a dated series' seasonal anomaly and CUSUM)
    clim: Option<[f64; 12]>,
    /// the right axis' map into the left scale, for what is drawn (identity: the values as they are)
    map: Affine,
}

impl AsShown {
    /// `xs`: the series' times (Unix seconds when `dated`).
    pub fn new(values: usize, st: &SeriesStats, xs: &[f64], vals: &[f32], dated: bool) -> Self {
        let clim = (dated && values >= 3).then(|| monthly_climatology(xs, vals));
        AsShown { values, mean: st.mean, std: st.std, clim, map: Affine::IDENTITY }
    }

    /// The same, drawn through `map` (a series of the right axis): `at`, `series` and `trend` give plot values.
    pub fn drawn(mut self, map: Affine) -> Self {
        self.map = map;
        self
    }

    /// A value of the chart's scale into the plot's (a base, a level).
    fn level(&self, y: f64) -> f64 {
        self.map.fwd(y)
    }

    /// The anomaly of a value at time x: from its month's mean (the series' mean for a month without
    /// observations), or from the series' mean.
    fn anomaly(&self, v: f64, x: f64) -> f64 {
        match self.clim.map(|c| c[month_of(x)]) {
            Some(m) if m.is_finite() => v - m,
            _ => v - self.mean,
        }
    }

    /// A value at time x as shown; NaN with CUSUM (a running sum is of a series, not of a value: a model's curve
    /// or a percentile is not drawn).
    pub fn at(&self, v: f64, x: f64) -> f64 {
        self.map.fwd(self.raw(v, x))
    }

    fn raw(&self, v: f64, x: f64) -> f64 {
        match self.values {
            1 => v - self.mean,
            2 if self.std > 0.0 => (v - self.mean) / self.std,
            2 => 0.0,
            3 => self.anomaly(v, x),
            4 => f64::NAN,
            _ => v,
        }
    }

    /// A series as shown (`xs` its times).
    pub fn series(&self, xs: &[f64], vals: &[f32]) -> Vec<f64> {
        if self.values == 4 {
            let a: Vec<f64> = xs.iter().zip(vals).map(|(&x, &v)| self.anomaly(f64::from(v), x)).collect();
            return cusum(&a).into_iter().map(|y| self.map.fwd(y)).collect();
        }
        xs.iter().zip(vals).map(|(&x, &v)| self.at(f64::from(v), x)).collect()
    }

    /// A trend line's value: the anomalies' trend is the series' one less its mean; none of a CUSUM.
    fn trend(&self, v: f64) -> f64 {
        match self.values {
            3 => self.map.fwd(v - self.mean),
            4 => f64::NAN,
            _ => self.at(v, 0.0),
        }
    }

    /// Whether 0 is the series' level (stems and bars from 0, stripes symmetric about it), not its mean.
    fn relative(&self) -> bool {
        self.values != 0
    }
}

/// Each date's column on the chart (screen x): from halfway to the previous date to halfway to the next, the outer
/// ones as wide on both sides; at least a point wide.
pub(crate) fn date_columns(tr: &egui_plot::PlotTransform, xs: &[f64]) -> Vec<(f32, f32)> {
    let sx = |x: f64| tr.position_from_point(&egui_plot::PlotPoint::new(x, 0.0)).x;
    let n = xs.len();
    let mid = |t: usize| 0.5 * (sx(xs[t]) + sx(xs[t + 1]));
    let frame = tr.frame();
    (0..n)
        .map(|t| {
            let left = if t > 0 {
                mid(t - 1)
            } else if n > 1 {
                2.0 * sx(xs[0]) - mid(0)
            } else {
                frame.left()
            };
            let right = if t + 1 < n {
                mid(t)
            } else if n > 1 {
                2.0 * sx(xs[n - 1]) - mid(n - 2)
            } else {
                frame.right()
            };
            (left, right.max(left + 1.0))
        })
        .collect()
}

/// The smallest gap between consecutive dates (a box's or a bar's width), if any.
fn min_gap(xs: &[f64]) -> Option<f64> {
    let g = xs.windows(2).map(|w| w[1] - w[0]).filter(|g| *g > 0.0).fold(f64::INFINITY, f64::min);
    g.is_finite().then_some(g)
}

/// A band between `lo` and `hi` (shown values) in each run of dates where both are.
fn band(
    plot: &mut egui_plot::PlotUi,
    name: &str,
    xs: &[f64],
    lo: &[f64],
    hi: &[f64],
    runs: &[(usize, usize)],
    fill: Color32,
) {
    for &(rb, re) in runs {
        let idx: Vec<usize> = (rb..re.min(xs.len())).filter(|&t| lo[t].is_finite() && hi[t].is_finite()).collect();
        if idx.len() > 1 {
            let x: Vec<f64> = idx.iter().map(|&t| xs[t]).collect();
            let a: Vec<f64> = idx.iter().map(|&t| lo[t]).collect();
            let b: Vec<f64> = idx.iter().map(|&t| hi[t]).collect();
            plot.add(egui_plot::FilledArea::new(name, &x, &a, &b).fill_color(fill).stroke(egui::Stroke::NONE));
        }
    }
}

/// Points (x, y) of the valid values in each run of dates (a spectrum's pieces), a line not drawn across a gap.
fn pieces(xs: &[f64], ys: &[f64], runs: &[(usize, usize)]) -> Vec<Vec<[f64; 2]>> {
    let mut out = Vec::new();
    for &(b, e) in runs {
        let mut run = Vec::new();
        for t in b..e.min(xs.len()) {
            if !ys[t].is_finite() {
                if run.len() > 1 {
                    out.push(std::mem::take(&mut run));
                }
                run.clear();
            } else {
                run.push([xs[t], ys[t]]);
            }
        }
        if run.len() > 1 {
            out.push(run);
        }
    }
    out
}

struct Plotted<'a> {
    xs: &'a [f64],
    years: &'a [f64],
    runs: &'a [(usize, usize)],
    o: &'a ChartOptions,
    categorical: bool,
    spectral: bool,
    dated: bool,
    /// the bars' colours below and above the level (the map's anomaly colormap's ends)
    bars: (Color32, Color32),
    /// the series drawn as bars, side by side at each date, and the next one's place
    bar_slots: usize,
    bar_slot: std::cell::Cell<usize>,
    /// "Lines + markers": the markers drawn (the dates far enough apart for them), ringed in the chart's background
    markers: bool,
    halo: Color32,
    /// a categorical layer's classes: their values and colours, and a block's half height
    classes: Vec<(f64, Color32)>,
    class_h: f64,
    /// the active layer's series: through the right axis' map (identity on the left), at the dates shifted by a
    /// lag (the dates themselves otherwise), as bars from 0 whatever the chart's style, and what its legend names
    /// add
    map: Affine,
    draw_xs: Vec<f64>,
    bars_look: bool,
    suffix: String,
    /// the right axis' map when the chart has one (the layers whose look says right)
    right: Option<Affine>,
    /// the colour of the series of the right axis when there is only one of them (else each keeps its own)
    single_right: Option<Color32>,
    /// the active layer's dates' passes (None: not drawn a line per pass), and the other layers' by their index
    passes: Option<Vec<Option<usize>>>,
    other_passes: std::collections::HashMap<usize, Vec<Option<usize>>>,
    /// the passes' legend names (ByPass' indices), and which the legend hides
    pass_legend: Vec<String>,
    hidden_passes: Vec<bool>,
}

/// The colour of the one series on the right axis (and of the axis' numbers): a blue-violet, apart from the cursor's
/// white, the pins' colours and the ROI's yellow.
const RIGHT_COLOR: Color32 = Color32::from_rgb(110, 140, 255);

/// The index of the date nearest to `x`.
fn nearest_of(xs: &[f64], x: f64) -> usize {
    (0..xs.len()).min_by(|&a, &b| (xs[a] - x).abs().total_cmp(&(xs[b] - x).abs())).unwrap_or(0)
}

/// A class block's half height: a third of a class apart, at least a fortieth of the classes' span (codes far apart:
/// MapBiomas' 3 to 33).
fn class_block(list: &[crate::classes::ClassEntry]) -> f64 {
    let span = match (list.first(), list.last()) {
        (Some(a), Some(b)) => f64::from(b.value - a.value),
        _ => 0.0,
    };
    (span * 0.025).max(0.32)
}

impl Plotted<'_> {
    /// How a series of the active layer is shown (a class as it is).
    fn shown(&self, st: &SeriesStats, vals: &[f32]) -> AsShown {
        AsShown::new(if self.categorical { 0 } else { self.o.values }, st, self.xs, vals, self.dated)
    }

    /// The same as it is drawn: through the layer's axis.
    fn drawn(&self, st: &SeriesStats, vals: &[f32]) -> AsShown {
        self.shown(st, vals).drawn(self.map)
    }

    /// A legend name of the active layer's series.
    fn tag(&self, name: &str) -> String {
        format!("{name}{}", self.suffix)
    }

    /// A series in the chart's style, with its trend (same name: hidden together).
    /// `look`: its colour and line width.
    fn series(
        &self,
        plot: &mut egui_plot::PlotUi,
        name: &str,
        vals: &[f32],
        (st, sh): (&SeriesStats, &AsShown),
        (color, width): (Color32, f32),
        trend: bool,
    ) {
        let n = self.xs.len();
        if vals.len() != n {
            return;
        }
        // legible on the chart's background (the light themes darken the data colours)
        // the one series of the right axis in the axis' colour
        let color = if self.map != Affine::IDENTITY { self.single_right.unwrap_or(color) } else { color };
        let color = crate::theme::on_plot(color);
        let ys = sh.series(self.xs, vals);
        let xd = &self.draw_xs;
        let valid: Vec<[f64; 2]> = (0..n).filter(|&t| ys[t].is_finite()).map(|t| [xd[t], ys[t]]).collect();
        let stairs = |plot: &mut egui_plot::PlotUi| {
            // a value holds until the next date
            let mut pts = Vec::new();
            for (k, p) in valid.iter().enumerate() {
                pts.push(*p);
                if let Some(next) = valid.get(k + 1) {
                    pts.push([next[0], p[1]]);
                }
            }
            plot.line(Line::new(name, PlotPoints::from(pts)).color(color).width(width));
        };
        if self.categorical {
            // a class holds until the next date: steps, no trend; markers in their class's colour
            let class_colour = |v: f64| self.classes.iter().find(|c| c.0 == v).map_or(color, |c| c.1);
            let markers = |plot: &mut egui_plot::PlotUi, r: f32| {
                // the series' colour first (the legend's), each class's over it
                plot.points(Points::new(name, PlotPoints::from(valid.clone())).color(color).radius(r + 1.2));
                for &(v, c) in &self.classes {
                    let pts: Vec<[f64; 2]> = valid.iter().filter(|p| p[1] == v).copied().collect();
                    if !pts.is_empty() {
                        plot.points(Points::new(name, PlotPoints::from(pts)).color(c).radius(r));
                    }
                }
            };
            match self.o.class_style {
                1 => stairs(plot),
                2 => markers(plot, 3.5),
                3 => {
                    // a block per date in its class's colour, from it to the next date, the steps over them
                    let gap = min_gap(xd).unwrap_or(1.0);
                    stairs(plot);
                    for (k, p) in valid.iter().enumerate() {
                        let x1 = valid.get(k + 1).map_or(p[0] + gap, |q| q[0]);
                        let (y0, y1) = (p[1] - self.class_h, p[1] + self.class_h);
                        let block = vec![[p[0], y0], [x1, y0], [x1, y1], [p[0], y1]];
                        let c = class_colour(p[1]);
                        plot.polygon(
                            egui_plot::Polygon::new(name, PlotPoints::from(block))
                                .fill_color(c.gamma_multiply(0.85))
                                .stroke(egui::Stroke::new(1.0, c)),
                        );
                    }
                }
                _ => {
                    stairs(plot);
                    markers(plot, 2.8);
                }
            }
            return;
        }
        let lines = |plot: &mut egui_plot::PlotUi| {
            for piece in pieces(xd, &ys, self.runs) {
                plot.line(Line::new(name, PlotPoints::from(piece)).color(color).width(width));
            }
        };
        match if self.bars_look {
            6
        } else if self.passes.is_some() {
            7
        } else {
            self.o.style
        } {
            7 => ByPass {
                of: self.passes.as_deref().unwrap_or_default(),
                hidden: &self.hidden_passes,
                runs: self.runs,
                style: self.o.style,
                markers: self.markers,
                base: sh.level(if sh.relative() { 0.0 } else { st.mean }),
                halo: (self.o.style == 1).then_some(self.halo),
            }
            .draw(plot, name, (xd, &ys), color, (width, 2.6)),
            0 => lines(plot),
            1 => {
                lines(plot);
                if self.markers {
                    // after the lines: the legend takes the series' colour from its first item
                    plot.points(Points::new(name, PlotPoints::from(valid.clone())).color(self.halo).radius(4.0));
                    plot.points(Points::new(name, PlotPoints::from(valid)).color(color).radius(2.6));
                }
            }
            2 => plot.points(Points::new(name, PlotPoints::from(valid)).color(color).radius(3.5)),
            3 => {
                let base = sh.level(if sh.relative() { 0.0 } else { st.mean });
                for p in &valid {
                    plot.line(Line::new(name, PlotPoints::from(vec![[p[0], base], *p])).color(color).width(width));
                }
                plot.points(Points::new(name, PlotPoints::from(valid)).color(color).radius(2.5));
            }
            4 => stairs(plot),
            6 => {
                // bars from 0 in the series' colour (a rainfall total), side by side like the chart's bars
                let base = sh.level(0.0);
                let w = median_gap(xd).map_or(1.0, |g| g * 0.8) / self.bar_slots.max(1) as f64;
                let k = self.bar_slot.replace(self.bar_slot.get() + 1);
                let dx = w * (k as f64 + 0.5 - self.bar_slots.max(1) as f64 * 0.5);
                let bars = valid
                    .iter()
                    .map(|p| {
                        Bar::new(p[0] + dx, p[1] - base)
                            .base_offset(base)
                            .width(w)
                            .fill(color.gamma_multiply(0.5))
                            .stroke(egui::Stroke::new(0.5, color))
                    })
                    .collect();
                plot.bar_chart(BarChart::new(name, bars).color(color));
            }
            _ => {
                // bars from the level, coloured by side (a dry year, a wet one), the series' colour on their tops
                let base = sh.level(if sh.relative() { 0.0 } else { st.mean });
                let w = min_gap(xd).map_or(1.0, |g| g * 0.8) / self.bar_slots.max(1) as f64;
                let k = self.bar_slot.replace(self.bar_slot.get() + 1);
                let dx = w * (k as f64 + 0.5 - self.bar_slots.max(1) as f64 * 0.5);
                let valid: Vec<[f64; 2]> = valid.iter().map(|p| [p[0] + dx, p[1]]).collect();
                let (below, above) = self.bars;
                let bars = valid
                    .iter()
                    .map(|p| {
                        Bar::new(p[0], p[1] - base)
                            .base_offset(base)
                            .width(w)
                            .fill(if p[1] >= base { above } else { below }.gamma_multiply(0.8))
                            .stroke(egui::Stroke::NONE)
                    })
                    .collect();
                plot.bar_chart(BarChart::new(name, bars).color(color));
                plot.points(Points::new(name, PlotPoints::from(valid)).color(color).radius(1.8));
            }
        }
        if trend && self.o.trend != 0 && st.n >= 2 && !self.spectral && n >= 1 && self.o.values != 4 {
            let (a, b) =
                if self.o.trend == 1 { (st.ols_intercept, st.ols_slope) } else { (st.sen_intercept, st.sen_slope) };
            let y = |yr: f64| sh.trend(a + b * yr);
            let pts = vec![[xd[0], y(self.years[0])], [xd[n - 1], y(self.years[n - 1])]];
            // dashed: a model of the series, not data
            let c = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 190);
            plot.line(
                Line::new(name, PlotPoints::from(pts)).color(c).width(1.4).style(egui_plot::LineStyle::dashed_loose()),
            );
        }
    }
}

/// The legend's colour of the series `name` whose first item is not its line (a band under it): a line of one of
/// its points (nothing drawn; egui_plot leaves out an empty one).
fn legend_colour(plot: &mut egui_plot::PlotUi, name: &str, color: Color32, xs: &[f64], ys: &[f64]) {
    if let Some(t) = (0..xs.len().min(ys.len())).find(|&t| ys[t].is_finite()) {
        let point = PlotPoints::from(vec![[xs[t], ys[t]]]);
        plot.line(Line::new(name, point).color(crate::theme::on_plot(color)).width(2.0));
    }
}

/// A series at the date under the pointer (the chart's inspector): its colour, its name (the legend's), its value
/// as shown and at which x (another layer's own date), a line under it (the ROI's spread).
struct HoverRow {
    color: Color32,
    name: String,
    /// as shown (the series' own scale, whichever axis it is on)
    value: f64,
    /// where it is drawn: its date (shifted by a lag) and its value on the plot's scale
    x: f64,
    y_plot: f64,
    note: Option<String>,
}

/// The legend's names of the series (a hidden one is left out of the inspector and the area under it).
fn cursor_name(h: &crate::series::SeriesView) -> String {
    format!("Cursor ({}, {}){}{}", h.x, h.y, h.suffix(), if h.exact { "" } else { " approx." })
}

fn pin_name(p: &crate::series::SeriesView) -> String {
    format!("Pin {} ({}, {}){}{}", p.id, p.x, p.y, p.suffix(), if p.exact { "" } else { " approx." })
}

fn roi_name(r: &crate::series::RoiSeries) -> &'static str {
    if r.sampled() { "ROI mean (subsampled)" } else { "ROI mean" }
}

/// A value as the inspector writes it.
fn value_text(v: f64) -> String {
    if v.is_finite() { janus_cube::multidim::format_g(v, 5) } else { "no data".into() }
}

/// The Series axes menu's layers (name, hint) and lags (corr result, y's layer, lag).
type AxesRows = (Vec<(String, Option<String>)>, Vec<(String, String, crate::chart_axis::Lag)>);

/// The lowest and highest value as shown of a layer's series (the cursor's, the pins', the ROI's mean and its
/// spread), a layer drawn as bars reaching 0.
fn extent_of(
    o: &ChartOptions,
    values: usize,
    bars: bool,
    xs: &[f64],
    dated: bool,
    (hover, pins, roi): (
        Option<&crate::series::SeriesView>,
        &[crate::series::SeriesView],
        Option<&crate::series::RoiSeries>,
    ),
) -> Option<(f64, f64)> {
    let mut e: Option<(f64, f64)> = None;
    let add = |e: &mut Option<(f64, f64)>, y: f64| {
        if y.is_finite() {
            *e = Some(e.map_or((y, y), |(a, b)| (a.min(y), b.max(y))));
        }
    };
    for v in hover.into_iter().chain(pins) {
        if v.values.len() == xs.len() {
            for y in AsShown::new(values, &v.stats, xs, &v.values, dated).series(xs, &v.values) {
                add(&mut e, y);
            }
        }
    }
    if let Some(r) = roi.filter(|r| !r.mean.is_empty() && r.mean.len() == xs.len()) {
        let sh = AsShown::new(values, &r.stats, xs, &r.mean, dated);
        for y in sh.series(xs, &r.mean) {
            add(&mut e, y);
        }
        if values != 4 && r.p10.len() == xs.len() && r.p90.len() == xs.len() && (1..=3).contains(&o.roi_spread) {
            for (t, &x) in xs.iter().enumerate() {
                add(&mut e, sh.at(f64::from(r.p10[t]), x));
                add(&mut e, sh.at(f64::from(r.p90[t]), x));
            }
        }
        if values != 4 && o.roi_spread == 4 && r.q.len() == xs.len() {
            for (q, &x) in r.q.iter().zip(xs) {
                add(&mut e, sh.at(f64::from(q[0]), x));
                add(&mut e, sh.at(f64::from(q[40]), x));
            }
        }
    }
    if bars && e.is_some() {
        add(&mut e, 0.0);
    }
    e
}

impl State {
    /// The chart's series as CSV in the clipboard: the cursor's, the pins', the ROI's.
    fn copy_csv(&self, ctx: &egui::Context) {
        let Some(s) = &self.session else { return };
        let info = &s.info;
        let sr = &self.series;
        let mut csv = String::from(if info.spectral { "wavelength_nm" } else { "date" });
        // (a neighbourhood's mean says so: pin1_x_y_5x5_mean; no commas in a column's name)
        let tail = |v: &crate::series::SeriesView| {
            if v.window > 1 { format!("_{0}x{0}_mean", v.window) } else { String::new() }
        };
        if let Some(h) = &sr.hover {
            csv += &format!(",cursor_{}_{}{}", h.x, h.y, tail(h));
        }
        for p in &sr.pins {
            csv += &format!(",pin{}_{}_{}{}", p.id, p.x, p.y, tail(p));
        }
        let roi = !sr.roi.mean.is_empty();
        if roi {
            csv += ",roi_mean,roi_p10,roi_p90,roi_p25,roi_median,roi_p75"; // new columns at the end
        }
        let passes = !info.passes().is_empty();
        if passes {
            csv += ",pass";
        }
        csv += "\n";
        let add = |csv: &mut String, v: f32| {
            csv.push(',');
            if !v.is_nan() {
                csv.push_str(&janus_cube::multidim::format_g(f64::from(v), 7));
            }
        };
        for t in 0..info.t() {
            if info.spectral {
                csv += &janus_cube::multidim::format_g6(info.layers[t].time);
            } else {
                csv += &info.layers[t].label;
            }
            if let Some(h) = &sr.hover {
                add(&mut csv, h.values[t]);
            }
            for p in &sr.pins {
                add(&mut csv, p.values[t]);
            }
            if roi {
                let r = &sr.roi;
                for v in [&r.mean, &r.p10, &r.p90, &r.p25, &r.p50, &r.p75] {
                    add(&mut csv, v[t]);
                }
            }
            if passes {
                csv.push(',');
                csv += &info.layers[t].pass;
            }
            csv += "\n";
        }
        ctx.copy_text(csv);
    }

    /// The warming stripes under the chart: a colour per date of the main series (the cursor's, else the ROI's
    /// mean, else the last pin's), each from halfway to the previous date to halfway to the next, on the chart's
    /// time axis. Values in the map's colours and range; anomalies, z-scores and CUSUM in the anomaly colormap,
    /// symmetric about 0.
    /// The chart's main series: the cursor's, else the ROI's mean, else the last pin's (values, statistics, colour,
    /// the legend's name).
    fn main_series(&self) -> Option<(&[f32], &SeriesStats, Color32, String)> {
        let sr = &self.series;
        sr.hover
            .as_ref()
            .map(|h| (&h.values[..], &h.stats, h.color, cursor_name(h)))
            .or_else(|| {
                (!sr.roi.mean.is_empty())
                    .then(|| (&sr.roi.mean[..], &sr.roi.stats, crate::series::ROI_COLOR, roi_name(&sr.roi).to_string()))
            })
            .or_else(|| sr.pins.last().map(|p| (&p.values[..], &p.stats, p.color, pin_name(p))))
    }

    /// The area under the main series (its lines' styles): its colour fading to nothing at the chart's bottom, as
    /// one gradient over the chart's height (a mesh of two vertices a date).
    fn area_under(&self, pl: &Plotted<'_>, tr: &egui_plot::PlotTransform, hidden: &[egui::Id]) -> egui::Shape {
        let Some((vals, st, color, name)) = self.main_series() else { return egui::Shape::Noop };
        let name = pl.tag(&name);
        if pl.categorical
            || pl.o.style > 1
            || pl.bars_look
            || pl.passes.is_some()
            || vals.len() != pl.xs.len()
            || hidden.contains(&egui::Id::new(&name))
        {
            return egui::Shape::Noop;
        }
        // the ROI's mean with its spread: the band is its area
        if self.series.hover.is_none() && !self.series.roi.mean.is_empty() && pl.o.roi_spread > 0 {
            return egui::Shape::Noop;
        }
        let ys = pl.drawn(st, vals).series(pl.xs, vals);
        let frame = *tr.frame();
        let c = crate::theme::on_plot(color);
        let top = if crate::theme::modern() { 0.30 } else { 0.22 };
        let shade = |y: f32| {
            let a = top * ((frame.bottom() - y) / frame.height()).clamp(0.0, 1.0);
            Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), (a * 255.0) as u8)
        };
        let mut mesh = egui::Mesh::default();
        for piece in pieces(&pl.draw_xs, &ys, pl.runs) {
            let first = mesh.vertices.len() as u32;
            for (k, p) in piece.iter().enumerate() {
                let s = tr.position_from_point(&egui_plot::PlotPoint::new(p[0], p[1]));
                mesh.colored_vertex(s, shade(s.y));
                mesh.colored_vertex(egui::pos2(s.x, frame.bottom()), Color32::TRANSPARENT);
                if k > 0 {
                    let i = first + 2 * k as u32;
                    mesh.add_triangle(i - 2, i - 1, i);
                    mesh.add_triangle(i - 1, i + 1, i);
                }
            }
        }
        egui::Shape::mesh(mesh)
    }

    /// Each series at date `t` of the active layer (the pointer's x; another layer's at its own nearest date), as
    /// shown, those hidden in the legend left out.
    fn hover_rows(&self, pl: &Plotted<'_>, x: f64, hidden: &[egui::Id]) -> Vec<HoverRow> {
        let sr = &self.series;
        let mut rows = Vec::new();
        let class_name = |v: f64| self.classes.list.iter().find(|c| f64::from(c.value) == v).map(|c| c.name.clone());
        // the date of the series' own (shifted) dates nearest to the pointer
        let ta = nearest_of(&pl.draw_xs, x);
        let row = |rows: &mut Vec<HoverRow>, name: String, color: Color32, vals: &[f32], st: &SeriesStats| {
            let name = pl.tag(&name);
            if vals.len() != pl.xs.len() || hidden.contains(&egui::Id::new(&name)) {
                return;
            }
            if pl.passes.as_ref().and_then(|of| of[ta]).is_some_and(|k| pl.hidden_passes[k]) {
                return;
            }
            let value = pl.shown(st, vals).series(pl.xs, vals)[ta];
            let note = pl.categorical.then(|| class_name(value)).flatten();
            let color = if pl.map != Affine::IDENTITY { pl.single_right.unwrap_or(color) } else { color };
            rows.push(HoverRow { color, name, value, x: pl.draw_xs[ta], y_plot: pl.map.fwd(value), note });
        };
        if let Some(h) = &sr.hover {
            row(&mut rows, cursor_name(h), h.color, &h.values, &h.stats);
        }
        for p in &sr.pins {
            row(&mut rows, pin_name(p), p.color, &p.values, &p.stats);
        }
        let roi = &sr.roi;
        if !roi.mean.is_empty() && !pl.categorical {
            let before = rows.len();
            row(&mut rows, roi_name(roi).to_string(), crate::series::ROI_COLOR, &roi.mean, &roi.stats);
            // its spread, as the chart draws it
            if rows.len() > before && pl.o.roi_spread > 0 && pl.o.values != 4 && roi.p10.len() == pl.xs.len() {
                let sh = pl.shown(&roi.stats, &roi.mean);
                let (lo, hi) = (sh.at(f64::from(roi.p10[ta]), pl.xs[ta]), sh.at(f64::from(roi.p90[ta]), pl.xs[ta]));
                if lo.is_finite() && hi.is_finite() {
                    rows[before].note = Some(format!("p10 {}  p90 {}", value_text(lo), value_text(hi)));
                }
            }
        }
        if sr.chart_layers == 1 {
            for (li, l) in self.layers.iter().enumerate() {
                let Some(ls) = l.session.as_ref().filter(|_| li != self.active && l.visible) else { continue };
                let info = &ls.info;
                if info.t() == 0 || info.time_is_date != pl.dated || info.spectral != pl.spectral {
                    continue;
                }
                let lx: Vec<f64> = info.layers.iter().map(|l| l.time).collect();
                let look = pl.o.look(&l.name);
                let on_right = look.right && pl.right.is_some();
                let map = if on_right { pl.right.unwrap_or(Affine::IDENTITY) } else { Affine::IDENTITY };
                let suffix = look.suffix(on_right);
                let lxd = look.shift.as_ref().map_or_else(|| lx.clone(), |g| crate::chart_axis::shift_dates(&lx, g));
                let lt = nearest_of(&lxd, x);
                let values = if l.classes.on() { 0 } else { pl.o.values };
                let off = pl.other_passes.get(&li).and_then(|of| of[lt]).is_some_and(|k| pl.hidden_passes[k]);
                let mut other = |name: String, color: Color32, v: &[f32], st: &SeriesStats| {
                    if off {
                        return;
                    }
                    let name = format!("{name}{suffix}");
                    let color = if on_right { pl.single_right.unwrap_or(color) } else { color };
                    if v.len() == lx.len() && !hidden.contains(&egui::Id::new(&name)) {
                        let value = AsShown::new(values, st, &lx, v, info.time_is_date).series(&lx, v)[lt];
                        rows.push(HoverRow { color, name, value, x: lxd[lt], y_plot: map.fwd(value), note: None });
                    }
                };
                if let Some(h) = &l.series.hover {
                    other(
                        format!("Cursor [{}]{}{}", l.name, h.suffix(), if h.exact { "" } else { " approx." }),
                        h.color,
                        &h.values,
                        &h.stats,
                    );
                }
                for p in &l.series.pins {
                    let approx = if p.exact { "" } else { " approx." };
                    let name = format!("Pin {} [{}]{}{approx}", p.id, l.name, p.suffix());
                    other(name, p.color, &p.values, &p.stats);
                }
                let r = &l.series.roi;
                if !r.mean.is_empty() && !l.classes.on() {
                    let name = format!("ROI mean [{}]{}", l.name, if r.sampled() { " (subsampled)" } else { "" });
                    other(name, crate::series::ROI_COLOR, &r.mean, &r.stats);
                }
            }
        }
        rows
    }

    /// The inspector under the pointer: a dashed line at the nearest date, each series' value marked on it, and a
    /// card with the date and the values (in place of egui_plot's coordinates).
    fn inspector(
        &self,
        ui: &Ui,
        pl: &Plotted<'_>,
        tr: &egui_plot::PlotTransform,
        pointer: egui::Pos2,
        hidden: &[egui::Id],
    ) {
        let Some(s) = &self.session else { return };
        let frame = *tr.frame();
        let x = tr.value_from_position(pointer).x;
        let t = s.info.nearest_layer(x);
        let rows = self.hover_rows(pl, x, hidden);
        let v = ui.visuals();
        let screen = |x: f64, y: f64| tr.position_from_point(&egui_plot::PlotPoint::new(x, y));
        let painter = ui.painter_at(frame.expand(6.0));
        let gx = screen(pl.xs[t], 0.0).x;
        let guide = v.weak_text_color().gamma_multiply(0.8);
        painter.extend(egui::Shape::dashed_line(
            &[egui::pos2(gx, frame.top()), egui::pos2(gx, frame.bottom())],
            egui::Stroke::new(1.0, guide),
            4.0,
            3.0,
        ));
        let ring =
            if crate::theme::plot_fill() == Color32::TRANSPARENT { v.panel_fill } else { crate::theme::plot_fill() };
        for r in rows.iter().filter(|r| r.value.is_finite()) {
            let p = screen(r.x, r.y_plot);
            if frame.contains(p) {
                painter.circle(p, 4.5, crate::theme::on_plot(r.color), egui::Stroke::new(2.0, ring));
            }
        }
        // the card: the date, then a row a series (a dot, its name, its value on the right)
        let body = egui::TextStyle::Body.resolve(ui.style());
        let small = egui::TextStyle::Small.resolve(ui.style());
        let strong = crate::theme::strong_font(body.size);
        let mut date = if pl.dated || pl.spectral { s.info.layers[t].label.clone() } else { format!("date {}", t + 1) };
        if !s.info.passes().is_empty() && !s.info.layers[t].pass.is_empty() {
            date = format!("{date}  {}", s.info.layers[t].pass);
        }
        let lay = |text: String, font: FontId, color: Color32| ui.painter().layout_no_wrap(text, font, color);
        let head = lay(date, strong, v.strong_text_color());
        let text = v.text_color();
        let weak = v.weak_text_color();
        let lines: Vec<_> = rows
            .iter()
            .map(|r| {
                let value = r.note.clone().filter(|_| pl.categorical).unwrap_or_else(|| value_text(r.value));
                let note = r.note.clone().filter(|_| !pl.categorical).map(|n| lay(n, small.clone(), weak));
                (r.color, lay(r.name.clone(), body.clone(), weak), lay(value, body.clone(), text), note)
            })
            .collect();
        let (pad, dot, gap) = (10.0, 14.0, 18.0);
        let names = lines.iter().map(|l| l.1.size().x).fold(0.0, f32::max);
        let values = lines.iter().map(|l| l.2.size().x).fold(0.0, f32::max);
        let notes = lines.iter().filter_map(|l| l.3.as_ref()).map(|g| g.size().x).fold(0.0, f32::max);
        let row_h = body.size + 6.0;
        let w = (pad * 2.0 + dot + names + gap + values).max(pad * 2.0 + dot + notes).max(head.size().x + pad * 2.0);
        let h = pad * 2.0
            + head.size().y
            + if lines.is_empty() { 0.0 } else { 6.0 }
            + lines.iter().map(|l| row_h + l.3.as_ref().map_or(0.0, |g| g.size().y + 2.0)).sum::<f32>();
        let mut left = pointer.x + 18.0;
        if left + w > frame.right() {
            left = (pointer.x - 18.0 - w).max(frame.left());
        }
        let top = (pointer.y - h * 0.5).clamp(frame.top() + 4.0, (frame.bottom() - h - 4.0).max(frame.top() + 4.0));
        let card = egui::Rect::from_min_size(egui::pos2(left, top), egui::vec2(w, h));
        let layer = egui::LayerId::new(egui::Order::Tooltip, egui::Id::new("chart inspector"));
        let p = ui.ctx().layer_painter(layer);
        let corner = v.menu_corner_radius;
        p.add(v.popup_shadow.as_shape(card, corner));
        p.rect(card, corner, v.window_fill, v.window_stroke, egui::StrokeKind::Inside);
        let mut y = card.top() + pad;
        p.galley(egui::pos2(card.left() + pad, y), head.clone(), v.strong_text_color());
        y += head.size().y + 6.0;
        for (color, name, value, note) in lines {
            let mid = y + row_h * 0.5;
            p.circle_filled(egui::pos2(card.left() + pad + 4.0, mid), 4.0, crate::theme::on_plot(color));
            p.galley(egui::pos2(card.left() + pad + dot, mid - name.size().y * 0.5), name, weak);
            let vx = card.right() - pad - value.size().x;
            p.galley(egui::pos2(vx, mid - value.size().y * 0.5), value, text);
            y += row_h;
            if let Some(n) = note {
                p.galley(egui::pos2(card.left() + pad + dot, y - 2.0), n.clone(), weak);
                y += n.size().y + 2.0;
            }
        }
    }

    fn stripes_ui(&self, ui: &mut Ui, pl: &Plotted<'_>, tr: &egui_plot::PlotTransform, height: f32) {
        let (rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), height), egui::Sense::hover());
        let Some((vals, st, _, _)) = self.main_series().filter(|m| m.0.len() == pl.xs.len()) else { return };
        let sh = pl.shown(st, vals);
        let ys = sh.series(pl.xs, vals);
        let colour: Box<dyn Fn(f64) -> Color32> = if sh.relative() {
            let cm = &janus_gpu::colormaps::all()[self.display.cmap[janus_gpu::Mode::Anomaly as usize]];
            let a = ys.iter().filter(|y| y.is_finite()).fold(0f64, |m, y| m.max(y.abs()));
            Box::new(move |y| {
                let c = cm.sample(if a > 0.0 { (0.5 + 0.5 * y / a) as f32 } else { 0.5 });
                Color32::from_rgb(c[0], c[1], c[2])
            })
        } else {
            let cm = &janus_gpu::colormaps::all()[self.display.cmap[janus_gpu::Mode::Value as usize]];
            let r = self.display.ranges[janus_gpu::Mode::Value as usize];
            let (lo, span) = (f64::from(r.lo), f64::from(r.hi - r.lo));
            Box::new(move |y| {
                let c = cm.sample(if span > 0.0 { ((y - lo) / span).clamp(0.0, 1.0) as f32 } else { 0.5 });
                Color32::from_rgb(c[0], c[1], c[2])
            })
        };
        let frame = *tr.frame();
        let painter = ui.painter_at(egui::Rect::from_x_y_ranges(frame.x_range(), rect.y_range()));
        for (t, (left, right)) in date_columns(tr, pl.xs).into_iter().enumerate().filter(|(t, _)| ys[*t].is_finite()) {
            painter.rect_filled(egui::Rect::from_x_y_ranges(left..=right, rect.y_range()), 0.0, colour(ys[t]));
        }
        if let Some(p) = resp.hover_pos().filter(|p| frame.x_range().contains(p.x)) {
            let x = tr.value_from_position(p).x;
            let Some(s) = &self.session else { return };
            let t = s.info.nearest_layer(x);
            if ys[t].is_finite() {
                let mut date = s.info.layers[t].label.clone();
                if !s.info.passes().is_empty() && !s.info.layers[t].pass.is_empty() {
                    date = format!("{date}  {}", s.info.layers[t].pass);
                }
                resp.on_hover_text_at_pointer(format!("{}\n{}", date, janus_cube::multidim::format_g(ys[t], 4)));
            }
        }
    }

    /// The ROI's density at each date, under the series: its column split where its quantiles are (2.5 % of the
    /// pixels between two), the more opaque the closer they are (the denser the values). Two groups of pixels (a
    /// half cleared) show as two bright bands where the mean runs between them.
    fn roi_density(&self, pl: &Plotted<'_>, tr: &egui_plot::PlotTransform) -> Vec<egui::Shape> {
        let roi = &self.series.roi;
        if roi.q.len() != pl.xs.len() {
            return Vec::new();
        }
        let sh = pl.drawn(&roi.stats, &roi.mean);
        let sy = |x: f64, y: f64| tr.position_from_point(&egui_plot::PlotPoint::new(x, y)).y;
        // a column's cells (y top, y bottom, density), in screen points
        let cells: Vec<Vec<(f32, f32, f64)>> = roi
            .q
            .iter()
            .zip(pl.xs)
            .map(|(q, &x)| {
                let v: Vec<f64> = q.iter().map(|&v| sh.at(f64::from(v), x)).collect();
                if v.iter().any(|v| !v.is_finite()) {
                    return Vec::new();
                }
                v.windows(2)
                    .map(|w| {
                        let (a, b) = (sy(x, w[0]), sy(x, w[1]));
                        (b.min(a), a.max(b), 1.0 / f64::from((a - b).abs().max(0.5)))
                    })
                    .collect()
            })
            .collect();
        // opaque from the 90th percentile of the densities up (a column of equal values would be infinitely dense)
        let mut d: Vec<f64> = cells.iter().flatten().map(|c| c.2).collect();
        if d.is_empty() {
            return Vec::new();
        }
        let k = d.len() * 9 / 10;
        let top = *d.select_nth_unstable_by(k, f64::total_cmp).1;
        // light grey (darker on a light theme): the ROI's yellow mean stays legible over it
        let fill = crate::theme::on_plot(Color32::from_gray(225));
        let mut shapes = Vec::new();
        for ((left, right), col) in date_columns(tr, &pl.draw_xs).into_iter().zip(&cells) {
            for &(y0, y1, dens) in col {
                let a = (dens / top).clamp(0.0, 1.0).powf(0.7) as f32 * 0.85;
                let r = egui::Rect::from_x_y_ranges(left..=right, y0..=y1.max(y0 + 1.0));
                shapes.push(egui::Shape::rect_filled(r, 0.0, fill.gamma_multiply(a)));
            }
        }
        shapes
    }

    /// The Series axes menu's content: each layer (its name, and a hint when its range is over 10 times another
    /// shown layer's), and the lags of the calculator's corr() results whose y is an open layer (the result's
    /// name, y's, the lag).
    pub(crate) fn axes_menu_rows(&self, o: &ChartOptions, info: &janus_cube::CubeInfo, categorical: bool) -> AxesRows {
        let xs: Vec<f64> = info.layers.iter().map(|l| l.time).collect();
        let exts = self.layer_extents(o, &xs, info.time_is_date, info.spectral, categorical);
        let span = |e: &(f64, f64)| (e.1 - e.0).abs();
        let mut rows = Vec::new();
        let mut lags = Vec::new();
        for (i, l) in self.layers.iter().enumerate() {
            let Some(s) = self.layer_session(i).filter(|_| !l.canvas) else { continue };
            let mine = exts.iter().find(|e| e.0 == l.name);
            // over 10 times apart: the two series do not share an axis
            let hint = mine.and_then(|m| {
                exts.iter()
                    .filter(|e| e.0 != l.name && span(&e.1) > 0.0 && span(&m.1) > 0.0)
                    .find(|e| {
                        let r = span(&e.1) / span(&m.1);
                        !(0.1..=10.0).contains(&r)
                    })
                    .map(|e| {
                        format!(
                            "The ranges differ by more than 10 times ({}: {} to {}; {}: {} to {}): on a second axis \
                             both stay legible",
                            l.name,
                            value_text(m.1.0),
                            value_text(m.1.1),
                            e.0,
                            value_text(e.1.0),
                            value_text(e.1.1),
                        )
                    })
            });
            rows.push((l.name.clone(), hint));
            for c in crate::chart_axis::corr_lags_of(&s.info) {
                if let Some(y) = c.y_layer.filter(|y| self.layers.iter().any(|l| &l.name == y)) {
                    lags.push((l.name.clone(), y, c.lag));
                }
            }
        }
        (rows, lags)
    }

    /// Each layer's series' extent (lowest and highest value as shown) among those the chart draws: the active
    /// layer's, and with "All visible layers" the others'; the layer's name first. A layer drawn as bars reaches 0.
    pub(crate) fn layer_extents(
        &self,
        o: &ChartOptions,
        xs: &[f64],
        dated: bool,
        spectral: bool,
        categorical: bool,
    ) -> Vec<(String, (f64, f64))> {
        let mut out = Vec::new();
        let sr = &self.series;
        if let Some(l) = self.layers.get(self.active)
            && let Some(e) = extent_of(
                o,
                if categorical { 0 } else { o.values },
                o.look(&l.name).bars && !categorical,
                xs,
                dated,
                (sr.hover.as_ref(), &sr.pins, (!categorical).then_some(&sr.roi)),
            )
        {
            out.push((l.name.clone(), e));
        }
        if sr.chart_layers == 1 {
            for (li, l) in self.layers.iter().enumerate() {
                let Some(ls) = l.session.as_ref().filter(|_| li != self.active && l.visible) else { continue };
                let info = &ls.info;
                if info.t() == 0 || info.time_is_date != dated || info.spectral != spectral {
                    continue;
                }
                let lx: Vec<f64> = info.layers.iter().map(|l| l.time).collect();
                let values = if l.classes.on() { 0 } else { o.values };
                let roi = (!l.classes.on()).then_some(&l.series.roi);
                if let Some(e) = extent_of(
                    o,
                    values,
                    o.look(&l.name).bars,
                    &lx,
                    info.time_is_date,
                    (l.series.hover.as_ref(), &l.series.pins, roi),
                ) {
                    out.push((l.name.clone(), e));
                }
            }
        }
        out
    }

    /// The series on the right axis: the cursor's, the pins' and the ROI's of the layers whose look says right.
    fn right_series_count(&self, o: &ChartOptions) -> usize {
        let n = |sr: &crate::series::OtherSeries| {
            usize::from(sr.hover.is_some()) + sr.pins.len() + usize::from(!sr.roi.mean.is_empty())
        };
        let mut total = 0;
        if self.layers.get(self.active).is_some_and(|l| o.look(&l.name).right) {
            let sr = &self.series;
            total += usize::from(sr.hover.is_some()) + sr.pins.len() + usize::from(!sr.roi.mean.is_empty());
        }
        for (li, l) in self.layers.iter().enumerate() {
            if li != self.active && l.visible && o.look(&l.name).right && self.series.chart_layers == 1 {
                total += n(&l.series);
            }
        }
        total
    }

    /// The two axes of the chart when a layer is on the right and another on the left (or the left is the map's
    /// range): each side's range from its layers' series, or from the map's colour range (Y = map range); `height`
    /// (points) tells how many marks fit.
    pub(crate) fn dual_axes(&self, o: &ChartOptions, exts: &[(String, (f64, f64))], height: f32) -> Option<DualAxes> {
        let merge = |right: bool| {
            exts.iter().filter(|e| o.look(&e.0).right == right).map(|e| e.1).reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
        };
        let map_range = |name: &str| {
            let r = if self.layers.get(self.active).is_some_and(|l| l.name == name) {
                self.display.ranges[janus_gpu::Mode::Value as usize]
            } else {
                self.layers.iter().find(|l| l.name == name)?.disp.ranges[janus_gpu::Mode::Value as usize]
            };
            Some((f64::from(r.lo), f64::from(r.hi)))
        };
        let right_first = exts.iter().find(|e| o.look(&e.0).right)?;
        let right = if o.y_from_map_right && o.values == 0 { map_range(&right_first.0)? } else { merge(true)? };
        let left_first = exts.iter().find(|e| !o.look(&e.0).right);
        // the left needs a series of its own (else the right axis would stand alone: the one scale is the left's)
        let left = if o.y_from_map && o.values == 0 { map_range(&left_first?.0)? } else { merge(false)? };
        Some(crate::chart_axis::dual_axes(left, right, (height / 42.0) as usize))
    }

    pub fn series_ui(&mut self, ui: &mut Ui) {
        let Some(s) = &self.session else {
            ui.weak("Open a series and hover over the map.");
            return;
        };
        let info = s.info.clone();
        if info.stack {
            ui.weak(
                "A stack of variables: its bands are different variables (each in its own units), not a series to \
                 draw.\nThe value of every band at the cursor, the pins and the ROI is in Statistics.",
            );
            return;
        }
        let categorical = self.classes.on();

        // the chart's options (taken out while the toolbar has the State)
        let mut chart = std::mem::take(&mut self.chart);
        let axes_rows = (self.layers.len() > 1).then(|| self.axes_menu_rows(&chart, &info, categorical));
        let o = &mut chart;
        let mut chart_layers = self.series.chart_layers;
        let mut window = self.series.window;
        let (n_layers, has_roi, has_pins) =
            (self.layers.len(), self.series.roi_rect.is_some(), !self.series.pins.is_empty());
        let (mut clear_pins, mut clear_roi, mut copy) = (false, false, false);
        let (mut open_classes, mut save_figure) = (false, false);
        // a layer the chart draws has several passes
        let has_passes = !info.passes().is_empty()
            || chart_layers == 1
                && self.layers.iter().enumerate().any(|(i, l)| {
                    i != self.active && l.visible && l.session.as_ref().is_some_and(|s| !s.info.passes().is_empty())
                });
        ui.horizontal_wrapped(|ui| {
            // a button moves to the next row whole, its text never wrapped in a sliver of the row's end
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
            const STYLES: [&str; 6] = ["Lines", "Lines + markers", "Markers", "Stems", "Stairs", "Bars"];
            if categorical {
                ComboBox::from_id_salt("class style")
                    .width(crate::fit::scaled(ui, 130.0))
                    .selected_text(CLASS_STYLES[o.class_style])
                    .show_ui(ui, |ui| {
                        for (i, n) in CLASS_STYLES.iter().enumerate() {
                            ui.selectable_value(&mut o.class_style, i, *n);
                        }
                    })
                    .response
                    .on_hover_text(
                        "A categorical layer's series: its class at each date (the class holds until the next \
                         date), the markers and blocks in the classes' colours",
                    );
            } else {
            ComboBox::from_id_salt("style")
                .width(crate::fit::scaled(ui, 130.0))
                .selected_text(STYLES[o.style])
                .show_ui(ui, |ui| {
                    for (i, n) in STYLES.iter().enumerate() {
                        ui.selectable_value(&mut o.style, i, *n);
                    }
                })
                .response
                .on_hover_text(
                    "Bars: from the mean (from 0 for anomalies, z-scores and CUSUM), in the map's anomaly colours \
                     below and above it",
                );
            }
            let seasonal = info.time_is_date && !info.spectral;
            // classes are codes: no anomaly, trend or map range of them
            const FOR_CLASSES: &str = "Not for a categorical layer: its values are class codes (Display > \
                                       Categorical). Its classes over time: Classes over time...";
            // each box disabled on its own, on the next row when this one has no room for it (one group of them
            // ran past the panel: a wrapping row never moves a group down)
            crate::fit::wrap_before(ui, crate::fit::scaled(ui, 160.0));
            ui.add_enabled_ui(!categorical, |ui| {
            ComboBox::from_id_salt("values")
                .width(crate::fit::scaled(ui, 160.0))
                .selected_text(VALUES[o.values])
                .show_ui(ui, |ui| {
                    for (i, n) in VALUES.iter().enumerate() {
                        ui.add_enabled_ui(i != 3 || seasonal, |ui| ui.selectable_value(&mut o.values, i, *n));
                    }
                })
                .response
                .on_hover_text(
                    "Values: as stored in the raster\nAnomaly: each series minus its own mean (compares shape, not \
                     level)\nZ-score: (value - mean) / std (compares series of different scales)\nSeasonal anomaly: \
                     each value minus the mean of its calendar month over every year (the seasonal cycle taken \
                     out: a drought, an El Nino stand out)\nCUSUM: the running sum of the anomalies (seasonal ones \
                     for dated series); a change of slope marks a change of level, a slow degradation that the raw \
                     series hides in its noise",
                )
                .on_disabled_hover_text(FOR_CLASSES);
            });
            crate::fit::wrap_before(ui, crate::fit::scaled(ui, 110.0));
            ui.add_enabled_ui(!categorical, |ui| {
                let k = if categorical { 0 } else { crate::series::WINDOWS.iter().position(|&w| w == window).unwrap_or(0) };
                ComboBox::from_id_salt("series window")
                    .width(crate::fit::scaled(ui, 110.0))
                    .selected_text(crate::series::WINDOW_NAMES[k])
                    .show_ui(ui, |ui| {
                        for (&w, n) in crate::series::WINDOWS.iter().zip(crate::series::WINDOW_NAMES) {
                            ui.selectable_value(&mut window, w, n);
                        }
                    })
                    .response
                    .on_hover_text(
                        "The cursor's and the pins' series: of their pixel, or the mean of the 3 x 3, 5 x 5 or 7 x 7\n\
                         pixels around it (clipped at the image's edge, pixels without a value left out; decibels of\n\
                         a power averaged as linear power). Radar's speckle falls with the window, and detail smaller\n\
                         than it is lost. The pixels are the active layer's; another layer's series takes the same\n\
                         number of its own.",
                    )
                    .on_disabled_hover_text(FOR_CLASSES);
            });
            const TRENDS: [&str; 3] = ["No trend", "OLS trend", "Sen trend"];
            crate::fit::wrap_before(ui, crate::fit::scaled(ui, 110.0));
            ui.add_enabled_ui(!categorical, |ui| {
            ComboBox::from_id_salt("trend")
                .width(crate::fit::scaled(ui, 110.0))
                .selected_text(TRENDS[o.trend])
                .show_ui(ui, |ui| {
                    for (i, n) in TRENDS.iter().enumerate() {
                        ui.selectable_value(&mut o.trend, i, *n);
                    }
                })
                .response
                .on_hover_text(
                    "Trend line of each series (same color, thinner)\nOLS: least squares, sensitive to outliers\nSen: \
                     median of pairwise slopes, robust to outliers",
                )
                .on_disabled_hover_text(FOR_CLASSES);
            });
            ui.add_enabled(!categorical && o.values == 0, egui::Checkbox::new(&mut o.y_from_map, "Y = map range"))
                .on_hover_text("Locks the Y axis to the map's color range (compare without the axis jumping)")
                .on_disabled_hover_text(FOR_CLASSES);
            if categorical
                && ui
                    .button("Classes over time...")
                    .on_hover_text(
                        "Analysis > Classes: the share of each class at every date (stacked areas or lines), what \
                         became what between dates (a Sankey diagram) and the transitions' table",
                    )
                    .clicked()
            {
                open_classes = true;
            }
            ui.add_enabled(!categorical, egui::Checkbox::new(&mut o.stripes, "Stripes")).on_hover_text(
                "A strip of colours under the chart, one per date (warming stripes): the cursor's series (or the \
                 ROI's, or the last pin's) as the map colours it; anomalies, z-scores and CUSUM in the map's anomaly \
                 colours, symmetric about 0",
            );
            if has_passes {
                crate::fit::wrap_before(ui, crate::fit::scaled(ui, 130.0));
                ui.add_enabled(!categorical, egui::Checkbox::new(&mut o.per_pass, "One line per pass"))
                    .on_hover_text(
                        "A radar's passes (ascending or descending, the relative orbit) see the ground from different \
                         sides and angles: each pass' dates are joined among themselves only, told apart by the \
                         markers and line styles, so that the series does not zigzag between them",
                    )
                    .on_disabled_hover_text(FOR_CLASSES);
            }
            if n_layers > 1 {
                const LAYERS: [&str; 2] = ["Active layer", "All visible layers"];
                crate::fit::wrap_before(ui, crate::fit::scaled(ui, 140.0));
                ComboBox::from_id_salt("chart layers")
                    .width(crate::fit::scaled(ui, 140.0))
                    .selected_text(LAYERS[chart_layers as usize])
                    .show_ui(ui, |ui| {
                        for (i, n) in LAYERS.iter().enumerate() {
                            ui.selectable_value(&mut chart_layers, i as i32, *n);
                        }
                    })
                    .response
                    .on_hover_text(
                        "Series of the active layer only, or of every visible layer at the same\nplace (different \
                         marker per layer; other layers use their own dates)",
                    );
            }
            if let Some((rows, lags)) = &axes_rows {
                let shown_all = chart_layers == 1;
                ui.menu_button("Series axes", |ui| {
                    if !shown_all {
                        ui.weak("The layers' series are drawn with All visible layers.");
                    }
                    for (name, hint) in rows {
                        ui.strong(if name.chars().count() > 36 {
                            format!("{}...", name.chars().take(34).collect::<String>())
                        } else {
                            name.clone()
                        });
                        ui.horizontal(|ui| {
                            let look = o.looks.entry(name.clone()).or_default();
                            ui.add_enabled(!categorical, egui::Checkbox::new(&mut look.right, "Right axis"))
                                .on_hover_text(hint.clone().unwrap_or_else(|| {
                                    "Draws this layer's series against a second Y axis, on the right, with its own \
                                     range"
                                        .to_string()
                                }))
                                .on_disabled_hover_text(FOR_CLASSES);
                            ui.checkbox(&mut look.bars, "Bars")
                                .on_hover_text("Bars from 0 in the series' colour (a rainfall total), not lines");
                        });
                    }
                    if o.looks.values().any(|l| l.right) {
                        ui.separator();
                        let map_range = egui::Checkbox::new(&mut o.y_from_map_right, "Right axis = map range");
                        ui.add_enabled(o.values == 0, map_range)
                            .on_hover_text("Locks the right Y axis to the map's colour range of its layer");
                    }
                    for (result, y, lag) in lags {
                        ui.separator();
                        let on = o.looks.get(y).is_some_and(|l| l.shift.is_some());
                        let mut now = on;
                        ui.checkbox(&mut now, format!("Shift {y} by the lag ({})", lag.label())).on_hover_text(format!(
                            "{result} is corr(x, {y}, lag={}): y leads. Draws {y} forward by the lag, so that its \
                             peaks fall on the dates of the series they were correlated with",
                            lag.label()
                        ));
                        if now != on {
                            o.looks.entry(y.clone()).or_default().shift = now.then(|| lag.clone());
                        }
                    }
                });
            }
            if has_roi {
                const SPREAD: [&str; 5] = ["ROI: mean", "ROI: p10-p90", "ROI: box plot", "ROI: fan", "ROI: density"];
                crate::fit::wrap_before(ui, crate::fit::scaled(ui, 120.0));
                ComboBox::from_id_salt("roi spread")
                    .width(crate::fit::scaled(ui, 120.0))
                    .selected_text(SPREAD[o.roi_spread])
                    .show_ui(ui, |ui| {
                        for (i, n) in SPREAD.iter().enumerate() {
                            ui.selectable_value(&mut o.roi_spread, i, *n);
                        }
                    })
                    .response
                    .on_hover_text(
                        "Spread of the ROI's pixels at each date, around the mean:\np10-p90: a band between the 10th \
                         and 90th percentiles\nBox plot: a box from p25 to p75 with the median, whiskers to p10 and p90\n\
                         Fan: p10-p90 and p25-p75 as two bands, darker inside, and the median dashed (clearer than \
                         boxes over many dates)\nDensity: every pixel's value at each date as a shade, the brighter \
                         the more pixels there (shows the ROI splitting in two where the mean runs between)\n(none with \
                         CUSUM: a running sum is of the mean only)",
                    );
            }
            copy = ui.button("Copy CSV").on_hover_text("Copies the series (cursor, pins, ROI) to the clipboard").clicked();
            if ui
                .button("Save figure...")
                .on_hover_text("The chart as a PNG or an SVG for a paper: size in mm, dpi, font, light colours")
                .clicked()
            {
                save_figure = true;
            }
            self.copy_python_ui(ui);
            if has_pins {
                clear_pins = ui.button("Clear pins").clicked();
            }
            if has_roi {
                clear_roi = ui.button("Clear ROI").clicked();
            }
            ui.weak("(?)").on_hover_text(
                "Chart lines:\n  white ............. pixel under the cursor\n  colored ........... pins (same number \
                 and color as on the map)\n  yellow + band ..... ROI mean and p10-p90\n  thin, same color .. each \
                 series' trend (OLS or Sen)\n  orange vertical ... current date (drag or click to change)\n\nClick a \
                 legend entry to hide/show that series.\nPins: right click the pin on the map, Delete (last one)\nor \
                 the x in the statistics table removes them.",
            );
        });
        self.chart = chart;
        self.series.window = window;
        if copy {
            self.copy_csv(ui.ctx());
        }
        if clear_pins {
            self.clear_pins();
        }
        if clear_roi {
            self.clear_roi();
        }
        if open_classes {
            self.open_class_timeline();
        }
        if chart_layers != self.series.chart_layers {
            self.set_chart_layers(chart_layers);
        }
        if save_figure {
            self.open_figure(crate::figure_ui::Source::Chart);
        }
        let seen = crate::figure::mark(ui, crate::figure_ui::Source::Chart.key());
        let picked = self.series_plot(ui, false);
        seen.end(ui);
        if let Some(nt) = picked
            && nt != self.display.t
        {
            self.set_date(nt);
        }
    }

    /// The chart itself (the plot, the stripes, the inspector) in `ui`: on screen, or (`figure`) as a figure, which
    /// leaves out what is of the moment (the date's line and tag, the inspector). The date picked by a click or a drag
    /// on it, if any.
    pub(crate) fn series_plot(&self, ui: &mut Ui, figure: bool) -> Option<usize> {
        let s = self.session.as_ref()?;
        let info = s.info.clone();
        let n = info.t();
        let xs: Vec<f64> = info.layers.iter().map(|l| l.time).collect();
        let years = s.years.clone();
        let categorical = self.classes.on();
        let o = &self.chart;
        let dated = info.time_is_date;
        // the right axis: the layers whose look says right, fitted to the left's
        let active_name = self.layers.get(self.active).map(|l| l.name.clone()).unwrap_or_default();
        let exts = self.layer_extents(o, &xs, dated, info.spectral, categorical);
        let dual = if categorical { None } else { self.dual_axes(o, &exts, ui.available_height()) };
        let look = o.look(&active_name);
        let right_on = look.right && dual.is_some();
        let single_right = (dual.is_some() && self.right_series_count(o) == 1).then_some(RIGHT_COLOR);
        let active_map = if right_on { dual.map_or(Affine::IDENTITY, |d| d.map) } else { Affine::IDENTITY };
        // the axes' numbers and the grid in the weak text's colour, the grid's finer lines fainter; the values
        // under the pointer in the inspector (egui_plot's coordinates off)
        let weak = ui.visuals().weak_text_color();
        let mut y_axes = vec![egui_plot::AxisHints::new_y().tick_label_color(weak)];
        if let Some(d) = dual {
            let names = |right: bool| {
                let mut n: Vec<&str> =
                    exts.iter().filter(|e| o.look(&e.0).right == right).map(|e| e.0.as_str()).collect();
                n.dedup();
                let text = n.join(", ");
                let text = if text.chars().count() > 30 {
                    format!("{}...", text.chars().take(28).collect::<String>())
                } else {
                    text
                };
                let how = if o.values > 0 {
                    format!(" ({})", ["", "anomaly", "z-score", "seasonal anomaly", "CUSUM"][o.values])
                } else {
                    String::new()
                };
                format!("{text}{how}")
            };
            y_axes = vec![
                egui_plot::AxisHints::new_y()
                    .tick_label_color(weak)
                    .label(names(false))
                    .formatter(move |m, _| d.left.label(m.value)),
                egui_plot::AxisHints::new_y()
                    .placement(egui_plot::HPlacement::Right)
                    .tick_label_color(single_right.map_or(weak, crate::theme::on_plot))
                    .label(names(true))
                    .formatter(move |m, _| d.right_label(m.value)),
            ];
        }
        let mut plot = Plot::new(("series", info.id))
            .id(chart_plot_id(info.id))
            .allow_drag(false)
            .allow_scroll(false)
            .allow_boxed_zoom(false)
            .show_background(false)
            .show_x(false)
            .show_y(false)
            .grid_color(weak.gamma_multiply(0.55))
            .grid_fade(0.9)
            .custom_y_axes(y_axes);
        if let Some(d) = dual {
            // both axes on the same marks, the range from the first to the last of them (no margin below or above)
            let marks: Vec<GridMark> =
                d.left.values().into_iter().map(|value| GridMark { value, step_size: d.left.step }).collect();
            plot = plot
                .y_grid_spacer(move |_| marks.clone())
                .include_y(d.left.start)
                .include_y(d.left.end())
                .set_margin_fraction(egui::vec2(0.05, 0.0));
        }
        // the legend while it leaves the curves room (a short panel or a large font: the lines' colours say it)
        let entries = usize::from(self.series.hover.is_some())
            + self.series.pins.len()
            + usize::from(!self.series.roi.mean.is_empty())
            + self.zeit.chart_tools().len()
            + 1;
        let room = ui.available_height();
        let legend_on = crate::fit::legend_fits(ui, room, entries);
        if legend_on {
            plot = plot.legend(
                egui_plot::Legend::default()
                    .position(egui_plot::Corner::LeftTop)
                    .background_alpha(0.75)
                    // a series and its trend (thinner, fainter) are one entry, in the series' colour
                    .color_conflict_handling(egui_plot::ColorConflictHandling::PickFirst),
            );
        }
        if dated {
            plot = time_axis(plot, Some(weak));
        } else {
            plot = plot
                .custom_x_axes(vec![egui_plot::AxisHints::new_x().tick_label_color(weak)])
                .x_axis_label(if info.spectral { "wavelength (nm)" } else { "date (index)" });
        }
        if o.values > 0 && !categorical && dual.is_none() {
            plot = plot.y_axis_label(["", "anomaly", "z-score", "seasonal anomaly", "CUSUM"][o.values]);
        }
        // the stripes' strip under the chart
        const STRIP: f32 = 12.0;
        let stripes = o.stripes && !categorical;
        if stripes {
            plot = plot.height((ui.available_height() - STRIP - 4.0).max(40.0));
        }
        if o.y_from_map && o.values == 0 && !categorical && dual.is_none() {
            let r = self.display.ranges[janus_gpu::Mode::Value as usize];
            let m = f64::from(r.hi - r.lo) * 0.05;
            plot = plot
                .include_y(f64::from(r.lo) - m)
                .include_y(f64::from(r.hi) + m)
                .auto_bounds(egui::Vec2b::new(true, false))
                .default_y_bounds(f64::from(r.lo) - m, f64::from(r.hi) + m);
        }
        // the X axis from the first date to the last, no margin (after auto_bounds above, which would undo it); half
        // a box or a bar beyond each end, which would be cut in two
        if n > 1 {
            let half = if categorical {
                0.0
            } else if o.style == 5 || o.looks.values().any(|l| l.bars) {
                0.4
            } else if self.series.roi_rect.is_some() && o.roi_spread == 2 {
                0.3
            } else {
                0.0
            };
            let pad = min_gap(&xs).map_or(0.0, |g| g * half);
            plot = plot.default_x_bounds(xs[0] - pad, xs[n - 1] + pad);
        } else {
            plot = plot.include_x(xs[0] - 1.0).include_x(xs[0] + 1.0);
        }
        // nothing to draw yet (no cursor, pin or ROI): 0 to 1, as ImPlot's empty plot, not the date line's span
        let sr = &self.series;
        // the ROI's density: from its lowest values to its highest
        if o.roi_spread == 4 && !categorical && o.values != 4 && sr.roi.q.len() == n {
            let sh = AsShown::new(o.values, &sr.roi.stats, &xs, &sr.roi.mean, dated).drawn(active_map);
            let ends =
                sr.roi.q.iter().zip(&xs).flat_map(|(q, &x)| [sh.at(f64::from(q[0]), x), sh.at(f64::from(q[40]), x)]);
            for y in ends.filter(|y| y.is_finite()) {
                plot = plot.include_y(y);
            }
        }
        if sr.pins.is_empty() && sr.hover.as_ref().is_none_or(|h| h.values.is_empty()) && sr.roi.mean.is_empty() {
            plot = plot.include_y(0.0).include_y(1.0);
        }
        // categorical: one tick per class, named
        if categorical && !self.classes.list.is_empty() && self.classes.list.len() <= 40 {
            let classes: Vec<(f64, String)> =
                self.classes.list.iter().map(|c| (f64::from(c.value), c.name.clone())).collect();
            let marks = classes.clone();
            plot = plot
                .y_grid_spacer(move |_| {
                    // each mark as strong as it is far from its neighbours (codes far apart keep their names)
                    let gap = |k: usize| {
                        let d = |j: Option<&(f64, String)>| j.map_or(f64::INFINITY, |(v, _)| (v - marks[k].0).abs());
                        d(k.checked_sub(1).and_then(|j| marks.get(j))).min(d(marks.get(k + 1))).clamp(1.0, 1e6)
                    };
                    (0..marks.len()).map(|k| GridMark { value: marks[k].0, step_size: gap(k) }).collect()
                })
                .y_axis_formatter(move |m, _| {
                    classes.iter().find(|(v, _)| *v == m.value).map_or_else(String::new, |(_, n)| n.clone())
                });
        }
        // categorical: every class on the axis, whichever the series go through (the blocks' height beyond them)
        let class_h = class_block(&self.classes.list);
        if categorical && let (Some(lo), Some(hi)) = (self.classes.list.first(), self.classes.list.last()) {
            plot = plot.include_y(f64::from(lo.value) - 2.0 * class_h).include_y(f64::from(hi.value) + 2.0 * class_h);
        }
        let runs = janus_cube::spectral::plot_runs(&info);
        let colormap = |m: janus_gpu::Mode| &janus_gpu::colormaps::all()[self.display.cmap[m as usize]];
        let rgb = |c: [u8; 4]| crate::theme::on_plot(Color32::from_rgb(c[0], c[1], c[2]));
        let anomaly_cmap = colormap(janus_gpu::Mode::Anomaly);
        // a line per pass: the active layer's (not as bars, classes or a spectrum) and the other layers'
        let split = o.per_pass && !info.spectral;
        let mut pass_labels = Vec::new();
        let passes = (split && !categorical && o.style != 5 && !(look.bars))
            .then(|| pass_index(&info, &mut pass_labels))
            .flatten();
        let mut other_passes = std::collections::HashMap::new();
        if split && self.series.chart_layers == 1 {
            for (li, l) in self.layers.iter().enumerate() {
                let Some(ls) = l.session.as_ref().filter(|_| li != self.active && l.visible) else { continue };
                let same = ls.info.time_is_date == info.time_is_date && !ls.info.spectral;
                if same
                    && !l.classes.on()
                    && !o.look(&l.name).bars
                    && let Some(of) = pass_index(&ls.info, &mut pass_labels)
                {
                    other_passes.insert(li, of);
                }
            }
        }
        // a marker every 7 points at least (the chart's width less its Y axis)
        let markers = (ui.available_width() - 60.0) / n.max(1) as f32 >= 7.0;
        let unknown = passes.iter().chain(other_passes.values()).any(|of| of.contains(&None));
        let style = if passes.is_some() { o.style } else { 1 };
        let pass_legend_names = pass_names(
            &pass_labels,
            matches!(style, 0 | 1 | 4),
            style == 2 || style == 3 || (style == 1 && markers),
            unknown,
        );
        let pass_legend_names = if pass_labels.is_empty() { Vec::new() } else { pass_legend_names };
        // the passes in the legend when it has room for them too, else in a line of their own on the chart
        let passes_in_legend = legend_on && crate::fit::legend_fits(ui, room, entries + pass_legend_names.len());
        let pl = Plotted {
            xs: &xs,
            years: &years,
            runs: &runs,
            o,
            categorical,
            spectral: info.spectral,
            dated,
            bars: (rgb(anomaly_cmap.sample(0.12)), rgb(anomaly_cmap.sample(0.88))),
            bar_slots: usize::from(!self.series.roi.mean.is_empty() && !categorical)
                + self.series.pins.len()
                + usize::from(self.series.hover.is_some()),
            bar_slot: std::cell::Cell::new(0),
            markers,
            halo: if figure && crate::figure::active() {
                Color32::WHITE
            } else if crate::theme::plot_fill() == Color32::TRANSPARENT {
                ui.visuals().panel_fill
            } else {
                crate::theme::plot_fill()
            },
            classes: if categorical {
                let c = |c: [u8; 3]| crate::theme::on_plot(Color32::from_rgb(c[0], c[1], c[2]));
                self.classes.list.iter().map(|e| (f64::from(e.value), c(e.color))).collect()
            } else {
                vec![]
            },
            class_h,
            map: active_map,
            draw_xs: look.shift.as_ref().map_or_else(|| xs.clone(), |g| crate::chart_axis::shift_dates(&xs, g)),
            bars_look: look.bars && !categorical,
            suffix: look.suffix(right_on),
            right: dual.map(|d| d.map),
            single_right,
            passes,
            other_passes,
            pass_legend: pass_legend_names,
            hidden_passes: Vec::new(),
        };
        let t = self.display.t;
        let sr = &self.series;
        // under the series: the background and the season, the ROI's density, the area under the main series
        let background = ui.painter().add(egui::Shape::Noop);
        let density = ui.painter().add(egui::Shape::Noop);
        let area = ui.painter().add(egui::Shape::Noop);
        let orange = Color32::from_rgb(255, 153, 51);
        let yellow = |a: u8| Color32::from_rgba_unmultiplied(255, 209, 61, a);
        // the series hidden in the legend at the last frame: their tools' models are not drawn
        let hidden_id = egui::Id::new("chart hidden series");
        let was_hidden: Vec<egui::Id> = ui.data(|d| d.get_temp(hidden_id)).unwrap_or_default();
        let off = |name: &str| was_hidden.contains(&egui::Id::new(name));
        let mut pl = pl;
        pl.hidden_passes = pl.pass_legend.iter().take(pass_labels.len()).map(|n| passes_in_legend && off(n)).collect();
        let pl = pl;
        // (a tour of the guides may show a stretch of the years only)
        let stretch = self.shots.as_ref().and_then(|s| s.chart_years).map(|(a, b)| {
            let (a, b) = (info.x_from_decimal_year(a), info.x_from_decimal_year(b));
            a..=b
        });
        let text_color = ui.visuals().text_color();
        let response = plot.show(ui, |plot| {
            if let Some(r) = stretch {
                plot.set_plot_bounds_x(r);
            }
            let roi = &sr.roi;
            if !roi.mean.is_empty() && !categorical {
                let name_s = pl.tag(roi_name(roi));
                let name = name_s.as_str();
                let sh = pl.drawn(&roi.stats, &roi.mean);
                let roi_color = if right_on { single_right } else { None }.unwrap_or(crate::series::ROI_COLOR);
                legend_colour(plot, name, roi_color, &pl.draw_xs, &sh.series(&xs, &roi.mean));
                // the percentiles as the mean is shown (none with CUSUM)
                let f = |v: &[f32]| -> Vec<f64> { xs.iter().zip(v).map(|(&x, &p)| sh.at(f64::from(p), x)).collect() };
                // a line per pass: a band per pass too
                let spread = |plot: &mut egui_plot::PlotUi, lo: &[f64], hi: &[f64], fill: Color32| {
                    let Some(of) = &pl.passes else { return band(plot, name, &pl.draw_xs, lo, hi, &runs, fill) };
                    for k in (0..pl.hidden_passes.len()).filter(|&k| !pl.hidden_passes[k]) {
                        let own = |v: &[f64]| -> Vec<f64> {
                            v.iter().zip(of).map(|(&y, &p)| if p == Some(k) { y } else { f64::NAN }).collect()
                        };
                        band(plot, name, &pl.draw_xs, &own(lo), &own(hi), &runs, fill);
                    }
                };
                match o.roi_spread {
                    1 => spread(plot, &f(&roi.p10), &f(&roi.p90), yellow(46)),
                    3 => {
                        // a fan: the outer band, the inner one over it (darker), the median dashed
                        spread(plot, &f(&roi.p10), &f(&roi.p90), yellow(34));
                        spread(plot, &f(&roi.p25), &f(&roi.p75), yellow(58));
                        let median = crate::theme::on_plot(crate::series::ROI_COLOR);
                        let p50 = f(&roi.p50);
                        let medians = match &pl.passes {
                            Some(of) => split_passes(&pl.draw_xs, &p50, &runs, of, pl.hidden_passes.len())
                                .into_iter()
                                .zip(&pl.hidden_passes)
                                .filter(|(_, off)| !**off)
                                .flat_map(|(p, _)| p)
                                .collect(),
                            None => pieces(&pl.draw_xs, &p50, &runs),
                        };
                        for piece in medians {
                            plot.line(
                                Line::new(name, PlotPoints::from(piece))
                                    .color(median.gamma_multiply(0.8))
                                    .width(1.0)
                                    .style(egui_plot::LineStyle::dashed_dense()),
                            );
                        }
                    }
                    _ => {}
                }
                // the trend of a partially computed ROI would be misleading: wait for every date
                pl.series(plot, name, &roi.mean, (&roi.stats, &sh), (crate::series::ROI_COLOR, 2.0), roi.complete());
                crate::zeit::draw_fits(plot, off(name), &self.roi_fits(), &sh, &info);
                if o.roi_spread == 2 {
                    // a box per date: p25 to p75 with the median, whiskers to p10 and p90
                    let width = min_gap(&xs).map_or(0.6, |g| g * 0.6);
                    let (p10, p25, p50, p75, p90) = (f(&roi.p10), f(&roi.p25), f(&roi.p50), f(&roi.p75), f(&roi.p90));
                    let boxes: Vec<BoxElem> = (0..n)
                        .filter(|&t| p25[t].is_finite())
                        .map(|t| {
                            BoxElem::new(pl.draw_xs[t], BoxSpread::new(p10[t], p25[t], p50[t], p75[t], p90[t]))
                                .box_width(width)
                                .whisker_width(width * 0.5)
                                .fill(yellow(56))
                                .stroke(egui::Stroke::new(1.0, crate::series::ROI_COLOR))
                        })
                        .collect();
                    plot.box_plot(BoxPlot::new(name, boxes));
                }
            }
            for p in &sr.pins {
                let name = pl.tag(&pin_name(p));
                let sh = pl.drawn(&p.stats, &p.values);
                pl.series(plot, &name, &p.values, (&p.stats, &sh), (p.color, 1.5), true);
                let fits = self.zeit.fits_of(info.id, crate::zeit::Which::Pin(p.id), p.x, p.y);
                crate::zeit::draw_fits(plot, off(&name), &fits, &sh, &info);
                self.draw_eof_overlay(plot, &sh, (p.x, p.y), &p.values, &format!("at pin {}", p.id), p.color);
            }
            if let Some(h) = &sr.hover {
                let name = pl.tag(&cursor_name(h));
                let sh = pl.drawn(&h.stats, &h.values);
                pl.series(plot, &name, &h.values, (&h.stats, &sh), (h.color, 2.0), true);
                let fits = self.zeit.fits_of(info.id, crate::zeit::Which::Hover, h.x, h.y);
                crate::zeit::draw_fits(plot, off(&name), &fits, &sh, &info);
                self.draw_class_series(plot, &sh);
                self.draw_eof_overlay(plot, &sh, (h.x, h.y), &h.values, "at the cursor", h.color);
            }
            if sr.chart_layers == 1 {
                // the other visible layers: their own dates on the same axis, a marker shape per layer
                for (li, l) in self.layers.iter().enumerate() {
                    let Some(ls) = l.session.as_ref().filter(|_| li != self.active && l.visible) else { continue };
                    let li_info = &ls.info;
                    if li_info.time_is_date != info.time_is_date || li_info.spectral != info.spectral {
                        continue;
                    }
                    let lx: Vec<f64> = li_info.layers.iter().map(|l| l.time).collect();
                    let lruns = janus_cube::spectral::plot_runs(li_info);
                    let values = if l.classes.on() { 0 } else { o.values };
                    // its look: the right axis, bars, the dates shifted by a lag
                    let llook = o.look(&l.name);
                    let on_right = llook.right && dual.is_some();
                    let lmap = if on_right { dual.map_or(Affine::IDENTITY, |d| d.map) } else { Affine::IDENTITY };
                    let suffix = llook.suffix(on_right);
                    let lxd =
                        llook.shift.as_ref().map_or_else(|| lx.clone(), |g| crate::chart_axis::shift_dates(&lx, g));
                    let slots = usize::from(l.series.hover.is_some())
                        + l.series.pins.len()
                        + usize::from(!l.series.roi.mean.is_empty() && !l.classes.on());
                    let slot = std::cell::Cell::new(0usize);
                    let shown = |st: &SeriesStats, v: &[f32]| {
                        AsShown::new(values, st, &lx, v, li_info.time_is_date).drawn(lmap)
                    };
                    let other = |plot: &mut egui_plot::PlotUi,
                                 name: &str,
                                 v: &[f32],
                                 sh: &AsShown,
                                 color: Color32,
                                 width: f32| {
                        if v.len() != lx.len() {
                            return;
                        }
                        let ys = sh.series(&lx, v);
                        let color = crate::theme::on_plot(if on_right { single_right.unwrap_or(color) } else { color });
                        if llook.bars {
                            // bars from 0 in the series' colour, side by side with the layer's other series
                            let base = lmap.fwd(0.0);
                            let w = median_gap(&lxd).map_or(1.0, |g| g * 0.8) / slots.max(1) as f64;
                            let k = slot.replace(slot.get() + 1);
                            let dx = w * (k as f64 + 0.5 - slots.max(1) as f64 * 0.5);
                            let bars = (0..lx.len())
                                .filter(|&t| ys[t].is_finite())
                                .map(|t| {
                                    Bar::new(lxd[t] + dx, ys[t] - base)
                                        .base_offset(base)
                                        .width(w)
                                        .fill(color.gamma_multiply(0.5))
                                        .stroke(egui::Stroke::new(0.5, color))
                                })
                                .collect();
                            plot.bar_chart(BarChart::new(name, bars).color(color));
                            return;
                        }
                        let c = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 217);
                        // a line per pass: the pass' line style, the layer's markers still
                        let of = pl.other_passes.get(&li);
                        match of {
                            Some(of) => {
                                let split = split_passes(&lxd, &ys, &lruns, of, pl.hidden_passes.len());
                                for (k, own) in split.into_iter().enumerate().filter(|(k, _)| !pl.hidden_passes[*k]) {
                                    for piece in own {
                                        let line = Line::new(name, PlotPoints::from(piece)).color(c).width(width);
                                        plot.line(line.style(pass_style(k).0));
                                    }
                                }
                            }
                            None => {
                                for piece in pieces(&lxd, &ys, &lruns) {
                                    plot.line(Line::new(name, PlotPoints::from(piece)).color(c).width(width));
                                }
                            }
                        }
                        let off = |t: usize| of.and_then(|of| of[t]).is_some_and(|k| pl.hidden_passes[k]);
                        let pts: Vec<[f64; 2]> =
                            (0..lx.len()).filter(|&t| ys[t].is_finite() && !off(t)).map(|t| [lxd[t], ys[t]]).collect();
                        plot.points(
                            Points::new(name, PlotPoints::from(pts)).color(color).radius(3.0).shape(layer_marker(li)),
                        );
                    };
                    for p in &l.series.pins {
                        let approx = if p.exact { "" } else { " approx." };
                        let name = format!("Pin {} [{}]{}{approx}{suffix}", p.id, l.name, p.suffix());
                        let sh = shown(&p.stats, &p.values);
                        other(plot, &name, &p.values, &sh, p.color, 1.2);
                        let fits = self.zeit.fits_of(li_info.id, crate::zeit::Which::Pin(p.id), p.x, p.y);
                        crate::zeit::draw_fits(plot, off(&name), &fits, &sh, li_info);
                    }
                    if let Some(h) = &l.series.hover {
                        let approx = if h.exact { "" } else { " approx." };
                        let name = format!("Cursor [{}]{}{approx}{suffix}", l.name, h.suffix());
                        let sh = shown(&h.stats, &h.values);
                        other(plot, &name, &h.values, &sh, h.color, 1.6);
                        let fits = self.zeit.fits_of(li_info.id, crate::zeit::Which::Hover, h.x, h.y);
                        crate::zeit::draw_fits(plot, off(&name), &fits, &sh, li_info);
                    }
                    let r = &l.series.roi;
                    if !r.mean.is_empty() && !l.classes.on() {
                        let name =
                            format!("ROI mean [{}]{}{suffix}", l.name, if r.sampled() { " (subsampled)" } else { "" });
                        let sh = shown(&r.stats, &r.mean);
                        let roi_color = if on_right { single_right } else { None }.unwrap_or(crate::series::ROI_COLOR);
                        legend_colour(plot, &name, roi_color, &lxd, &sh.series(&lx, &r.mean));
                        if o.roi_spread > 0 && !llook.bars {
                            let f = |v: &[f32]| -> Vec<f64> {
                                lx.iter().zip(v).map(|(&x, &p)| sh.at(f64::from(p), x)).collect()
                            };
                            band(plot, &name, &lxd, &f(&r.p10), &f(&r.p90), &lruns, yellow(31));
                        }
                        other(plot, &name, &r.mean, &sh, crate::series::ROI_COLOR, 1.8);
                    }
                }
            }
            if passes_in_legend
                && !pl.pass_legend.is_empty()
                && let Some((vals, st, _, _)) = self.main_series().filter(|m| m.0.len() == n)
            {
                let ys = pl.drawn(st, vals).series(&xs, vals);
                if let Some(t) = ys.iter().position(|y| y.is_finite()) {
                    pass_legend(plot, &pl.pass_legend, [pl.draw_xs[t], ys[t]], text_color);
                }
            }
            // the date's line in a soft glow (after it: the legend takes the line's colour)
            if !figure {
                plot.vline(VLine::new("date", xs[t]).color(orange).width(1.5).allow_hover(false));
                plot.vline(VLine::new("date", xs[t]).color(orange.gamma_multiply(0.22)).width(6.0).allow_hover(false));
            }
            let primary = plot.response().is_pointer_button_down_on() && plot.ctx().input(|i| i.pointer.primary_down());
            primary.then(|| plot.pointer_coordinate()).flatten()
        });
        // the background and the season under the series; the date's tag on the axis
        let tr = &response.transform;
        let frame = *tr.frame();
        // the series hidden in the legend (by its items' ids, their names)
        let hidden: Vec<egui::Id> = egui_plot::PlotMemory::load(ui.ctx(), response.response.id)
            .map(|m| m.hidden_items.into_iter().collect())
            .unwrap_or_default();
        if hidden != was_hidden {
            ui.data_mut(|d| d.insert_temp(hidden_id, hidden.clone()));
            ui.ctx().request_repaint();
        }
        ui.painter().set(background, crate::season::chart_background(ui, tr, &self.display, &info));
        if self.chart.roi_spread == 4 && !categorical {
            let shapes = self.roi_density(&pl, tr);
            ui.painter().with_clip_rect(frame).set(density, egui::Shape::Vec(shapes));
        }
        ui.painter().with_clip_rect(frame).set(area, self.area_under(&pl, tr, &hidden));
        if !passes_in_legend {
            pass_key(ui, frame, &pl.pass_legend, egui::Align::RIGHT);
        }
        let x = tr.position_from_point(&egui_plot::PlotPoint::new(xs[t], tr.bounds().min()[1])).x;
        if !figure && (frame.left()..=frame.right()).contains(&x) {
            // the date's tag at the foot of its line
            let painter = ui.painter_at(frame.expand(1.0));
            let base = if crate::theme::modern() { 11.0 } else { 12.0 };
            let font = crate::theme::strong_font(crate::fit::scaled(ui, base));
            let galley = painter.layout_no_wrap(info.layers[t].label.clone(), font, Color32::BLACK);
            let r = egui::Rect::from_min_size(
                egui::pos2(x + 3.0, frame.bottom() - galley.size().y - 5.0),
                galley.size() + egui::vec2(8.0, 3.0),
            );
            painter.rect_filled(r, 3.0, orange);
            painter.galley(r.min + egui::vec2(4.0, 1.5), galley, Color32::BLACK);
        }
        if let Some(p) = response.response.hover_pos().filter(|p| !figure && frame.contains(*p)) {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
            self.inspector(ui, &pl, tr, p, &hidden);
        }
        if stripes {
            self.stripes_ui(ui, &pl, tr, STRIP);
        }
        // a click or a drag on the chart picks the nearest date
        response.inner.map(|p| info.nearest_layer(p.x))
    }
}

/// The chart's plot id: its own, not one made from the panel's place (the figure draws it in another context and
/// takes the legend's hidden series across).
pub(crate) fn chart_plot_id(info_id: u64) -> egui::Id {
    egui::Id::new(("series plot", info_id))
}

/// The series hidden in the legend of the chart `info_id`, copied from `main`'s memory to `ctx` (after a pass of the
/// figure, which has made the plot's memory there).
pub(crate) fn copy_hidden_series(main: &egui::Context, ctx: &egui::Context, info_id: u64) {
    let id = chart_plot_id(info_id);
    let Some(shown) = egui_plot::PlotMemory::load(main, id) else { return };
    if let Some(mut m) = egui_plot::PlotMemory::load(ctx, id) {
        m.hidden_items = shown.hidden_items.clone();
        m.store(ctx, id);
    }
    let hidden: Vec<egui::Id> = shown.hidden_items.into_iter().collect();
    ctx.data_mut(|d| d.insert_temp(egui::Id::new("chart hidden series"), hidden));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shown_values() {
        // monthly, 2009-2010 on the 15th: a cycle (the month) and +10 the second year
        let start = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
        let mut xs = Vec::new();
        for y in [2009, 2010] {
            xs.extend(start.iter().map(|s| (days_from_civil(y, 1, 1) + s + 14) as f64 * DAY));
        }
        let v: Vec<f32> = (0..24).map(|t| (t % 12) as f32 + if t >= 12 { 10.0 } else { 0.0 }).collect();
        let years: Vec<f64> = (0..24).map(|t| 2009.0 + t as f64 / 12.0).collect();
        let st = janus_cube::stats::series_stats(&years, &v, false);
        // the seasonal anomaly: the cycle gone, -5 then +5
        let a = AsShown::new(3, &st, &xs, &v, true).series(&xs, &v);
        assert!(a.iter().take(12).all(|&y| y == -5.0) && a.iter().skip(12).all(|&y| y == 5.0));
        // its running sum: down to -60 at the turn, back to 0; nothing of a single value
        let c = AsShown::new(4, &st, &xs, &v, true);
        let s = c.series(&xs, &v);
        assert_eq!((s[11], s[23]), (-60.0, 0.0));
        assert!(c.at(3.0, xs[0]).is_nan());
        // undated: from the series' mean
        let u = AsShown::new(3, &st, &xs, &v, false).series(&xs, &v);
        assert_eq!(u[0], -st.mean);
    }

    #[test]
    fn lines_per_pass() {
        let xs: Vec<f64> = (0..10).map(f64::from).collect();
        // two passes interleaved, a date of unknown pass (4), one without a value (6, of the first pass)
        let ys: Vec<f64> = (0..10).map(|t| if t == 6 { f64::NAN } else { f64::from(t) * 10.0 }).collect();
        let of: Vec<Option<usize>> = (0..10).map(|t| (t != 4).then_some(t % 2)).collect();
        let xy = |piece: &Vec<[f64; 2]>| piece.iter().map(|p| p[0] as usize).collect::<Vec<_>>();
        let split = split_passes(&xs, &ys, &[(0, 10)], &of, 2);
        assert_eq!(split.len(), 2);
        // the first pass (0, 2, 6, 8) is broken by its own missing date; 8 is alone and makes no line
        assert_eq!(split[0].iter().map(xy).collect::<Vec<_>>(), [vec![0, 2]]);
        // the second joins its dates over the others'
        assert_eq!(split[1].iter().map(xy).collect::<Vec<_>>(), [vec![1, 3, 5, 7, 9]]);
        // runs (a spectrum's pieces, a season's) break every pass
        let split = split_passes(&xs, &ys, &[(0, 4), (4, 10)], &of, 2);
        assert_eq!(split[1].iter().map(xy).collect::<Vec<_>>(), [vec![1, 3], vec![5, 7, 9]]);
        assert_eq!(split_passes(&xs, &ys, &[(0, 10)], &of, 3)[2], Vec::<Vec<[f64; 2]>>::new());
    }

    #[test]
    fn passes_of_the_layers() {
        let info = |passes: &[&str]| janus_cube::CubeInfo {
            layers: passes.iter().map(|p| janus_cube::Layer { pass: p.to_string(), ..Default::default() }).collect(),
            ..Default::default()
        };
        let mut names = Vec::new();
        assert_eq!(pass_index(&info(&["a", "a", ""]), &mut names), None);
        assert_eq!(pass_index(&info(&["a", "d", "d", ""]), &mut names), Some(vec![Some(1), Some(0), Some(0), None]));
        // another layer's passes: the same places for the same ones, the new ones after them
        assert_eq!(pass_index(&info(&["o", "a"]), &mut names), Some(vec![Some(2), Some(1)]));
        assert_eq!(names, ["d", "a", "o"]);
        assert_eq!(
            pass_names(&names[..2], true, true, true),
            ["d (solid, circles)", "a (dashed, squares)", UNKNOWN_PASS]
        );
        assert_eq!(pass_names(&names[..1], false, true, false), ["d (circles)"]);
    }

    #[test]
    fn years_and_months() {
        let a = days_from_civil(1985, 1, 1) as f64 * DAY;
        let b = days_from_civil(2025, 1, 1) as f64 * DAY;
        // 40 years over ~800 points (egui's 8 points = 0.3 year): a mark every 2 years, every 10 a stronger one
        let marks = time_marks(GridInput { bounds: (a, b), base_step_size: YEAR * 0.3 });
        let labels: Vec<String> = marks.iter().map(|m| time_label(*m)).collect();
        assert_eq!(labels.first().map(String::as_str), Some("1986"));
        assert_eq!(labels.len(), 20);
        assert_eq!(marks.iter().filter(|m| m.step_size >= 10.0 * YEAR).count(), 4);
        let marks = time_marks(GridInput { bounds: (a, a + 300.0 * DAY), base_step_size: 4.0 * DAY });
        assert!(marks.iter().any(|m| time_label(*m) == "1985-03"));
    }
}
