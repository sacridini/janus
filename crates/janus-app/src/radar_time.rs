//! Analysis > Radar: the two polarizations of a radar series (VV and VH, else HH and HV) through time, together, and
//! under them their ratio (or the dual-pol RVI), at the cursor, a pin or over the ROI. Both plots share the date axis.
//! A place of several pixels (a pin's neighbourhood, the ROI) takes each polarization's mean on the linear power
//! first, and every quantity is computed from those two means, so the co-polarized line is the main chart's series of
//! it in decibels (VVdB). The pixels the quality band masks are left out, as on the chart. A place's series is read on
//! a thread, the newest request only.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use egui::{Color32, Ui};
use egui_plot::{Legend, Line, MarkerShape, Plot, PlotPoints, Points, VLine};
use janus_cube::multidim::format_g;
use janus_cube::{CubeInfo, CubeReader, QaRule, with_thread_reader};
use janus_geo::plane;

use crate::app::State;
use crate::chart::{ByPass, pass_index, pass_key, pass_legend, pass_names};
use crate::composite::{RadarScale, radar_bands, radar_names};
use crate::theme;

/// The colours of the two polarizations (blue and reddish purple, apart for every colour vision) and of the lower plot.
const CO: Color32 = Color32::from_rgb(0, 130, 210);
const CROSS: Color32 = Color32::from_rgb(204, 100, 170);
const LOWER: Color32 = Color32::from_rgb(0, 158, 115);
const ORANGE: Color32 = Color32::from_rgb(255, 153, 51);

/// Over the network this many dates are read at once, as the chart's exact series.
const NETWORK_THREADS: usize = 12;
/// The side of a window sampled to tell the scale, and of the grid of windows over the scene.
const SAMPLE: usize = 64;
const SAMPLES: usize = 3;

/// Where the series are read: a pixel's neighbourhood (window 1: the pixel alone), or the ROI (its rectangle and
/// polygon, in the layer's pixels).
#[derive(Clone)]
pub(crate) enum Place {
    Window { x: usize, y: usize, window: usize },
    Roi([usize; 4], plane::Polygon),
}

/// What a series was read for: the series, the place and the quality rule.
#[derive(Clone, PartialEq, Debug)]
struct Key {
    cube: u64,
    x: usize,
    y: usize,
    window: usize,
    roi: u64,
    qa: (i32, i32),
}

struct Request {
    seq: u64,
    key: Key,
    info: Arc<CubeInfo>,
    place: Place,
    bands: [i32; 2],
}

/// The mean linear power of the two polarizations at every date (NaN where there is none or the date is not read yet).
struct Series {
    key: Key,
    scale: RadarScale,
    co: Vec<f64>,
    cross: Vec<f64>,
    done: bool,
}

/// The tab's state.
#[derive(Default)]
pub struct RadarTimeUi {
    source: String,
    /// the lower plot: 0 co/cross (dB), 1 cross/co (dB), 2 RVI
    pub lower: usize,
    series: Option<Series>,
    asked: Option<Key>,
    latest: Arc<AtomicU64>,
    tx: Option<Sender<Request>>,
    rx: Option<Receiver<Series>>,
}

/// A value as it is read (in decibels or linear) as a linear power; None without one: NaN, or a linear value that is
/// not positive (no decibels come from it, so the chart's series in decibels leaves it out too).
fn power(scale: RadarScale, v: f32) -> Option<f64> {
    let v = f64::from(v);
    match scale {
        _ if v.is_nan() => None,
        RadarScale::Decibels => Some(10f64.powf(v / 10.0)),
        _ => (v > 0.0 && v.is_finite()).then_some(v),
    }
}

/// The mean of the linear powers of `values`, NaN without any.
fn mean_power(scale: RadarScale, values: &[f32]) -> f64 {
    let (s, n) = values.iter().filter_map(|&v| power(scale, v)).fold((0.0, 0usize), |(s, n), p| (s + p, n + 1));
    if n == 0 { f64::NAN } else { s / n as f64 }
}

/// A linear power in decibels; NaN where it is not positive.
fn db(p: f64) -> f64 {
    if p > 0.0 { 10.0 * p.log10() } else { f64::NAN }
}

/// co/cross in decibels: the difference of their decibels.
fn ratio_db(co: f64, cross: f64) -> f64 {
    db(co) - db(cross)
}

/// The dual-polarization radar vegetation index, 4 cross / (co + cross), from linear powers.
fn rvi(co: f64, cross: f64) -> f64 {
    if co + cross > 0.0 { 4.0 * cross / (co + cross) } else { f64::NAN }
}

/// The lower plot's quantity from the two powers.
fn lower_value(lower: usize, co: f64, cross: f64) -> f64 {
    match lower {
        1 => ratio_db(cross, co),
        2 => rvi(co, cross),
        _ => ratio_db(co, cross),
    }
}

/// The scale of a series' two radar bands: known when the files are in decibels or the shown quantity is decibels of
/// linear values, else told from windows of the first, middle and last dates (one date of remote files).
fn scale_of_series(reader: &mut CubeReader, info: &CubeInfo, bands: [i32; 2]) -> RadarScale {
    if info.band_db {
        return RadarScale::Decibels;
    }
    if info.expr.as_ref().is_some_and(|e| e.power_db) {
        return RadarScale::Linear;
    }
    let mut dates = vec![0];
    if !(info.remote || info.network_sources) {
        dates.extend([info.t() / 2, info.t() - 1]);
        dates.dedup();
    }
    let (w, h) = (SAMPLE.min(info.width), SAMPLE.min(info.height));
    // each window in the middle of its ninth of the scene
    let start = |k: usize, side: usize, n: usize| ((2 * k + 1) * side / (2 * SAMPLES)).saturating_sub(n / 2);
    let mut values = Vec::new();
    let mut buf = vec![0f32; w * h];
    for t in dates {
        for k in 0..SAMPLES * SAMPLES {
            let x = start(k % SAMPLES, info.width, w).min(info.width - w);
            let y = start(k / SAMPLES, info.height, h).min(info.height - h);
            for &b in &bands {
                if reader.read_band_window(t, b, (x, y, w, h), &mut buf, (w, h)) {
                    values.extend_from_slice(&buf);
                }
            }
        }
    }
    RadarScale::of(&values).unwrap_or(RadarScale::Linear)
}

/// The window read, the size it is read at and the pixels kept (empty: all).
struct Grid {
    win: (usize, usize, usize, usize),
    size: (usize, usize),
    mask: Vec<bool>,
}

fn place_grid(info: &CubeInfo, place: &Place) -> Grid {
    match place {
        Place::Window { x, y, window } => {
            let r = janus_session::window_rect(*x, *y, *window, info.width, info.height);
            Grid { win: r, size: (r.2, r.3), mask: Vec::new() }
        }
        Place::Roi(rect, poly) => {
            let g = crate::roi::roi_grid(info.width, info.height, *rect, poly);
            Grid { win: (g.x0, g.y0, g.x1 - g.x0, g.y1 - g.y0), size: (g.bw, g.bh), mask: g.mask }
        }
    }
}

/// The two powers of date `t` over the place's grid (NaN when it cannot be read).
fn date_powers(
    reader: &mut CubeReader,
    t: usize,
    bands: [i32; 2],
    scale: RadarScale,
    Grid { win, size, mask }: &Grid,
    buf: &mut Vec<f32>,
) -> [f64; 2] {
    let n = size.0 * size.1;
    buf.resize(2 * n, 0.0);
    if !reader.read_bands_masked(t, &bands, *win, buf, *size) {
        return [f64::NAN; 2];
    }
    for part in buf.chunks_mut(n) {
        for (v, &keep) in part.iter_mut().zip(mask) {
            if !keep {
                *v = f32::NAN;
            }
        }
    }
    [mean_power(scale, &buf[..n]), mean_power(scale, &buf[n..])]
}

/// A place's two powers at every date, read with `reader` (over the network, several dates at once): `done(t, p)` for
/// each date as it comes. False when `stale` stopped it.
fn read_series(
    reader: &mut CubeReader,
    info: &Arc<CubeInfo>,
    place: &Place,
    bands: [i32; 2],
    scale: RadarScale,
    stale: &(dyn Fn() -> bool + Sync),
    mut done: impl FnMut(usize, [f64; 2]),
) -> bool {
    let grid = place_grid(info, place);
    let n = info.t();
    if info.network_sources && n > 1 {
        let next = AtomicUsize::new(0);
        let (tx, rx) = channel();
        janus_gdal::thread::scope(|sc| {
            for _ in 0..n.min(NETWORK_THREADS) {
                let (tx, next, grid) = (tx.clone(), &next, &grid);
                sc.spawn(move || {
                    let mut buf = Vec::new();
                    while !stale() {
                        let t = next.fetch_add(1, Ordering::Relaxed);
                        if t >= n {
                            break;
                        }
                        let p = with_thread_reader(info, |r| date_powers(r, t, bands, scale, grid, &mut buf));
                        if tx.send((t, p)).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(tx);
            for (t, p) in rx {
                done(t, p);
            }
        });
    } else {
        let mut buf = Vec::new();
        for t in 0..n {
            if stale() {
                break;
            }
            done(t, date_powers(reader, t, bands, scale, &grid, &mut buf));
        }
    }
    !stale()
}

/// The worker: the newest request in turn; the reader and the scale kept for the series.
fn worker(rx: Receiver<Request>, tx: Sender<Series>, latest: Arc<AtomicU64>, ctx: egui::Context) {
    let mut kept: Option<(u64, CubeReader, RadarScale)> = None;
    while let Ok(first) = rx.recv() {
        let r = rx.try_iter().last().unwrap_or(first);
        let stale = || latest.load(Ordering::Acquire) != r.seq;
        if kept.as_ref().is_none_or(|k| k.0 != r.info.id) {
            let mut reader = CubeReader::new(r.info.clone());
            let scale = scale_of_series(&mut reader, &r.info, r.bands);
            kept = Some((r.info.id, reader, scale));
        }
        let Some((_, reader, scale)) = &mut kept else { continue };
        let scale = *scale;
        let n = r.info.t();
        let (mut co, mut cross) = (vec![f64::NAN; n], vec![f64::NAN; n]);
        let mut shown = Instant::now();
        let send = |co: &[f64], cross: &[f64], done: bool| {
            let s = Series { key: r.key.clone(), scale, co: co.to_vec(), cross: cross.to_vec(), done };
            let _ = tx.send(s);
            ctx.request_repaint();
        };
        let ok = read_series(reader, &r.info, &r.place, r.bands, scale, &stale, |t, [a, b]| {
            (co[t], cross[t]) = (a, b);
            // a slow read shows the dates as they come
            if shown.elapsed() > Duration::from_millis(250) {
                shown = Instant::now();
                send(&co, &cross, false);
            }
        });
        if ok {
            send(&co, &cross, true);
        }
    }
}

/// The CSV of a series read: the date, both polarizations in decibels, their ratio and (unless the values are relative)
/// the RVI; `name` (cursor_x_y_5x5_mean, roi_mean) starts each column's name.
fn csv(info: &CubeInfo, s: &Series, names: &[String; 3], lower: usize, name: &str) -> String {
    let [co, cross, _] = names;
    let ratio = if lower == 1 { format!("{cross}/{co}") } else { format!("{co}/{cross}") };
    let with_rvi = s.scale != RadarScale::Relative;
    let mut out = format!("date,{name}_{co}_dB,{name}_{cross}_dB,{name}_{ratio}_dB");
    if with_rvi {
        out += &format!(",{name}_RVI");
    }
    let passes = !info.passes().is_empty();
    if passes {
        out += ",pass";
    }
    out += "\n";
    for (t, layer) in info.layers.iter().enumerate().take(s.co.len()) {
        let (a, b) = (s.co[t], s.cross[t]);
        out += &layer.label;
        let mut add = |v: f64| {
            out.push(',');
            if v.is_finite() {
                out += &format_g(v, 7);
            }
        };
        add(db(a));
        add(db(b));
        add(if lower == 1 { ratio_db(b, a) } else { ratio_db(a, b) });
        if with_rvi {
            add(rvi(a, b));
        }
        if passes {
            out.push(',');
            out += &layer.pass;
        }
        out += "\n";
    }
    out
}

/// A value in the tooltip.
fn text(v: f64) -> String {
    if v.is_finite() { format_g(v, 4) } else { "no data".into() }
}

impl State {
    /// The series asked for read (screenshots wait for it while Analysis > Radar is shown).
    pub(crate) fn radar_time_settled(&self) -> bool {
        let r = &self.radar_time;
        !(self.analysis.show && self.shown_analysis_tab() == 12)
            || r.asked.is_none()
            || r.series.as_ref().is_some_and(|s| s.done && Some(&s.key) == r.asked.as_ref())
    }

    /// Where the series can be read: the cursor, the pins, the ROI (id, label, CSV name, place).
    fn radar_places(&self) -> Vec<(String, String, String, Place)> {
        let tail = |w: usize| if w > 1 { format!("_{w}x{w}_mean") } else { String::new() };
        let mut places = Vec::new();
        if let Some(h) = &self.series.hover {
            let name = format!("Cursor ({}, {}){}", h.x, h.y, crate::series::window_suffix(h.window));
            let csv = format!("cursor_{}_{}{}", h.x, h.y, tail(h.window));
            places.push(("cursor".into(), name, csv, Place::Window { x: h.x, y: h.y, window: h.window }));
        }
        for p in &self.series.pins {
            let name = format!("Pin {} ({}, {}){}", p.id, p.x, p.y, crate::series::window_suffix(p.window));
            let csv = format!("pin{}_{}_{}{}", p.id, p.x, p.y, tail(p.window));
            places.push((format!("pin{}", p.id), name, csv, Place::Window { x: p.x, y: p.y, window: p.window }));
        }
        if let Some(r) = self.series.roi_rect {
            let place = Place::Roi(r, self.series.roi_poly.clone());
            places.push(("roi".into(), "ROI mean".into(), "roi_mean".into(), place));
        }
        places
    }

    /// The series of `place` asked for on the tab's thread, unless it is the one asked last: its key.
    fn radar_request(&mut self, info: &Arc<CubeInfo>, bands: [i32; 2], place: &Place, ctx: &egui::Context) -> Key {
        let qa = if info.sel.qa_band > 0 && info.sel.qa_rule != QaRule::None {
            (info.sel.qa_band, info.sel.qa_rule.code() | (info.sel.qa_mask.0 as i32) << 8)
        } else {
            (0, 0)
        };
        let (x, y, window, roi) = match place {
            Place::Window { x, y, window } => (*x, *y, *window, 0),
            Place::Roi(..) => (usize::MAX, usize::MAX, 1, self.series.roi_gen),
        };
        let key = Key { cube: info.id, x, y, window, roi, qa };
        let r = &mut self.radar_time;
        if let Some(rx) = &r.rx {
            while let Ok(s) = rx.try_recv() {
                r.series = Some(s);
            }
        }
        if r.asked.as_ref() == Some(&key) {
            return key;
        }
        if r.tx.is_none() {
            let (tx, rx) = channel();
            let (rtx, rrx) = channel();
            let (latest, c) = (r.latest.clone(), ctx.clone());
            janus_gdal::thread::Builder::new().name("radar".into()).spawn(move || worker(rx, rtx, latest, c)).ok();
            (r.tx, r.rx) = (Some(tx), Some(rrx));
        }
        if let Some(tx) = &r.tx {
            let seq = r.latest.fetch_add(1, Ordering::AcqRel) + 1;
            let _ = tx.send(Request { seq, key: key.clone(), info: info.clone(), place: place.clone(), bands });
        }
        r.asked = Some(key.clone());
        key
    }

    /// Analysis > Radar.
    pub(crate) fn radar_tab(&mut self, ui: &mut Ui) {
        let Some(info) = self.session.as_ref().map(|s| s.info.clone()) else { return };
        let Some([co_band, cross_band, _]) = radar_bands(&info) else {
            ui.weak("A radar series of two polarizations (VV and VH, or HH and HV).");
            return;
        };
        let names = radar_names(&info, [co_band, cross_band, co_band]);
        let sources = self.radar_places();
        if sources.is_empty() {
            ui.weak("Hover over the map, place a pin or draw an ROI.");
            return;
        }
        let relative =
            self.radar_time.series.as_ref().is_some_and(|s| s.key.cube == info.id && s.scale == RadarScale::Relative);
        let r = &mut self.radar_time;
        let src = sources.iter().position(|s| s.0 == r.source).unwrap_or(0);
        let lower_names = [
            format!("{}/{} (dB)", names[0], names[1]),
            format!("{}/{} (dB)", names[1], names[0]),
            "RVI (dual-pol)".to_string(),
        ];
        let lower = if relative && r.lower == 2 { 0 } else { r.lower.min(2) };
        let mean = match &sources[src].3 {
            Place::Window { window, .. } => *window > 1,
            Place::Roi(..) => true,
        };
        let mut copy = false;
        crate::figure::controls_wrapped(ui, |ui| {
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
            egui::ComboBox::from_id_salt("radar source")
                .width(ui.text_style_height(&egui::TextStyle::Body) * 13.0)
                .selected_text(&sources[src].1)
                .show_ui(ui, |ui| {
                    for s in &sources {
                        if ui.selectable_label(s.0 == sources[src].0, &s.1).clicked() {
                            r.source = s.0.clone();
                        }
                    }
                })
                .response
                .on_hover_text("Where the series are read (the cursor follows the mouse over the map)");
            egui::ComboBox::from_id_salt("radar lower")
                .width(ui.text_style_height(&egui::TextStyle::Body) * 9.0)
                .selected_text(&lower_names[lower])
                .show_ui(ui, |ui| {
                    for (k, n) in lower_names.iter().enumerate().filter(|(k, _)| !(relative && *k == 2)) {
                        let item = ui.selectable_label(k == lower, n);
                        let item = if k == 2 {
                            item.on_hover_text("4 cross / (co + cross), of the linear power (about 0 to 1)")
                        } else {
                            item
                        };
                        if item.clicked() {
                            r.lower = k;
                        }
                    }
                })
                .response
                .on_hover_text(
                    "The lower plot: the difference of the two polarizations in decibels, or the radar vegetation \
                     index, RVI = 4 cross / (co + cross) of the linear power",
                );
            if mean {
                ui.weak("means of linear power").on_hover_text(
                    "Each polarization is averaged over the pixels as linear power; decibels, the ratio and the RVI \
                     are computed from those means",
                );
            }
            copy =
                ui.button("Copy CSV").on_hover_text("The dates, both polarizations, the ratio and the RVI").clicked();
        });
        let key = self.radar_request(&info, [co_band, cross_band], &sources[src].3, ui.ctx());
        let Some(s) = self.radar_time.series.as_ref().filter(|s| s.key.cube == info.id && s.co.len() == info.t())
        else {
            ui.weak("Reading the series...");
            return;
        };
        if s.key != key || !s.done {
            crate::figure::chrome(ui, |ui| ui.weak("Reading the series here..."));
        }
        if copy && s.key == key {
            ui.ctx().copy_text(csv(&info, s, &names, lower, &sources[src].2));
        }
        if s.scale == RadarScale::Relative {
            ui.weak("Not linear backscatter or decibels (digital numbers?): decibels are relative, without the RVI.");
        }
        let lower = if s.scale == RadarScale::Relative && lower == 2 { 0 } else { lower };
        let at = (self.display.t, self.chart.per_pass);
        let pick = radar_plots(ui, &info, s, &names, lower, &lower_names[lower], at);
        if let Some(t) = pick {
            self.set_date(t);
        }
    }
}

/// The two plots, their date axes linked; the date clicked, if any.
fn radar_plots(
    ui: &mut Ui,
    info: &CubeInfo,
    s: &Series,
    names: &[String; 3],
    lower: usize,
    lower_name: &str,
    // the current date, and a line per pass (ChartOptions::per_pass)
    (date, per_pass): (usize, bool),
) -> Option<usize> {
    let xs: Vec<f64> = info.layers.iter().map(|l| l.time).collect();
    let figure = crate::figure::active();
    let gap = ui.spacing().item_spacing.y;
    let height = ui.available_height().max(ui.text_style_height(&egui::TextStyle::Body) * 8.0);
    let top = ((height - gap) * 0.65).floor();
    let bottom = height - gap - top;
    // wide enough for either plot's labels, so that the dates of both are in line
    let y_width = ui.text_style_height(&egui::TextStyle::Body) * 5.0;
    let group = egui::Id::new(("radar time", info.id));
    // (the dates with a value, each with its index)
    let points = |f: &dyn Fn(f64, f64) -> f64| -> Vec<(usize, [f64; 2])> {
        (0..s.co.len()).map(|t| (t, [xs[t], f(s.co[t], s.cross[t])])).filter(|p| p.1[1].is_finite()).collect()
    };
    // a line per pass, the passes hidden in the legend at the last frame left out
    let mut labels = Vec::new();
    let passes = pass_index(info, &mut labels).filter(|_| per_pass);
    let legend = match &passes {
        Some(of) => pass_names(&labels, true, true, of.contains(&None)),
        None => Vec::new(),
    };
    let hidden_id = egui::Id::new(("radar hidden passes", info.id));
    let hidden: Vec<bool> = ui.data(|d| d.get_temp(hidden_id)).unwrap_or_else(|| vec![false; labels.len()]);
    let draw =
        |plot: &mut egui_plot::PlotUi<'_>, name: &str, pts: Vec<(usize, [f64; 2])>, c: Color32, shape: MarkerShape| {
            let c = theme::on_plot(c);
            if let Some(of) = &passes {
                // a pass' dates joined as the line of a series without passes joins its own: over those without a value
                let of: Vec<Option<usize>> = pts.iter().map(|&(t, _)| of[t]).collect();
                let (x, y): (Vec<f64>, Vec<f64>) = pts.iter().map(|&(_, p)| (p[0], p[1])).unzip();
                let split = ByPass {
                    of: &of,
                    hidden: &hidden,
                    runs: &[(0, x.len())],
                    style: 1,
                    markers: true,
                    base: 0.0,
                    halo: None,
                };
                split.draw(plot, name, (&x, &y), c, (1.8, 3.0));
                return;
            }
            let pts: Vec<[f64; 2]> = pts.into_iter().map(|p| p.1).collect();
            plot.line(Line::new(name, PlotPoints::from(pts.clone())).color(c).width(1.8));
            plot.points(Points::new(name, PlotPoints::from(pts)).color(c).shape(shape).radius(3.0));
        };
    let new_plot = |id: &str, h: f32, y_label: &str| {
        let plot = Plot::new((id, info.id))
            .height(h)
            .show_background(false)
            .link_axis(group, [true, false])
            .link_cursor(group, [true, false])
            .y_axis_min_width(y_width)
            .y_axis_label(y_label.to_string())
            .show_x(false)
            .show_y(false);
        if info.time_is_date {
            crate::chart::time_axis(plot, None)
        } else {
            crate::figure::FigurePlot::x_title(plot, "date (index)")
        }
    };
    let mut pick = None;
    let mut hover = |r: egui_plot::PlotResponse<Option<egui_plot::PlotPoint>>| {
        let Some(p) = r.inner.filter(|_| r.response.hovered()) else { return };
        let t = info.nearest_layer(p.x).min(s.co.len() - 1);
        let (a, b) = (s.co[t], s.cross[t]);
        let mut date = info.layers[t].label.clone();
        if !info.passes().is_empty() && !info.layers[t].pass.is_empty() {
            date = format!("{date}  {}", info.layers[t].pass);
        }
        let mut tip = format!(
            "{}\n{}: {} dB\n{}: {} dB\n{}/{}: {} dB",
            date,
            names[0],
            text(db(a)),
            names[1],
            text(db(b)),
            names[0],
            names[1],
            text(ratio_db(a, b))
        );
        if s.scale != RadarScale::Relative {
            tip += &format!("\nRVI: {}", text(rvi(a, b)));
        }
        if r.response.clicked() {
            pick = Some(t);
        }
        r.response.on_hover_text(tip);
    };
    let current = |plot: &mut egui_plot::PlotUi<'_>| {
        if !figure {
            let x = xs[date.min(xs.len() - 1)];
            plot.vline(VLine::new("", x).color(theme::on_plot(ORANGE)).width(1.5).allow_hover(false));
        }
    };
    // the dates are labelled once, under the lower plot
    let top_plot = new_plot("radar db", top, "backscatter (dB)")
        .show_axes([false, true])
        .legend(Legend::default().follow_insertion_order(true));
    let text_color = ui.visuals().text_color();
    // the passes in the legend (after VV and VH) when the upper plot has room for them, else in a line of their own
    let in_legend = crate::fit::legend_fits(ui, top, 2 + legend.len());
    let r = top_plot.show(ui, |plot| {
        draw(plot, &names[0], points(&|a, _| db(a)), CO, MarkerShape::Circle);
        draw(plot, &names[1], points(&|_, b| db(b)), CROSS, MarkerShape::Diamond);
        if in_legend && let Some(&(_, at)) = points(&|a, _| db(a)).first() {
            pass_legend(plot, &legend, at, text_color);
        }
        current(plot);
        plot.pointer_coordinate()
    });
    if passes.is_some() && !in_legend {
        pass_key(ui, *r.transform.frame(), &legend, egui::Align::LEFT);
    }
    if passes.is_some() {
        let items = egui_plot::PlotMemory::load(ui.ctx(), r.response.id).map(|m| m.hidden_items).unwrap_or_default();
        let now: Vec<bool> =
            legend.iter().take(labels.len()).map(|n| in_legend && items.contains(&egui::Id::new(n))).collect();
        if now != hidden {
            ui.data_mut(|d| d.insert_temp(hidden_id, now));
            ui.ctx().request_repaint();
        }
    }
    hover(r);
    let y_label = if lower == 2 { "RVI" } else { lower_name };
    let r = new_plot("radar ratio", bottom, y_label).show(ui, |plot| {
        draw(plot, lower_name, points(&|a, b| lower_value(lower, a, b)), LOWER, MarkerShape::Square);
        current(plot);
        plot.pointer_coordinate()
    });
    hover(r);
    pick
}

#[cfg(test)]
mod tests {
    use super::*;
    use gdal::Metadata;
    use gdal::raster::Buffer;
    use janus_cube::{BandSelection, open_cube};
    use janus_session::{FullResMode, Session, SessionSettings};

    #[test]
    fn quantities() {
        use RadarScale::{Decibels, Linear};
        // from linear values: zeros, negative values and NaN are left out
        assert_eq!(mean_power(Linear, &[0.1, 0.3]), f64::from(0.1f32) / 2.0 + f64::from(0.3f32) / 2.0);
        assert_eq!(mean_power(Linear, &[0.2, 0.0, -1.0, f32::NAN]), f64::from(0.2f32));
        assert!(mean_power(Linear, &[f32::NAN, -1.0]).is_nan());
        assert!(db(mean_power(Linear, &[0.0, 0.0])).is_nan());
        assert!(db(-1.0).is_nan());
        // from decibels: averaged as power
        let m = mean_power(Decibels, &[-10.0, -20.0, f32::NAN]);
        assert!((m - 0.055).abs() < 1e-9 && (db(m) - 10.0 * 0.055f64.log10()).abs() < 1e-9);
        // co 0.1 (-10 dB), cross 0.01 (-20 dB)
        assert!((ratio_db(0.1, 0.01) - 10.0).abs() < 1e-12);
        assert!((lower_value(1, 0.1, 0.01) + 10.0).abs() < 1e-12);
        assert!((rvi(0.1, 0.01) - 4.0 * 0.01 / 0.11).abs() < 1e-12);
        assert!(ratio_db(0.1, 0.0).is_nan() && ratio_db(f64::NAN, 0.1).is_nan());
        assert!(rvi(0.0, 0.0).is_nan() && rvi(f64::NAN, 0.1).is_nan());
        assert_eq!(rvi(0.1, 0.0), 0.0);
    }

    const W: usize = 24;
    const H: usize = 20;
    const DATES: usize = 3;

    fn linear(band: usize, t: usize, x: usize, y: usize) -> f32 {
        // holes, a zero and a negative
        if (x * 3 + y * 5 + t + band).is_multiple_of(19) {
            return f32::NAN;
        }
        if (x, y) == (7, 8) {
            return 0.0;
        }
        if (x, y) == (8, 8) && band == 0 {
            return -0.5;
        }
        (if band == 0 { 0.08 } else { 0.02 }) * (1.0 + ((x * 7 + y * 11 + t * 5) % 13) as f32 * 0.15)
    }

    fn cloudy(t: usize, x: usize, y: usize) -> bool {
        (x + 2 * y + 3 * t).is_multiple_of(11)
    }

    /// Files of VV, VH (or HH, HV) and an Fmask band, in linear power or in decibels (NaN and -9999 no data).
    fn series(tag: &str, pols: [&str; 2], decibels: bool) -> (std::path::PathBuf, CubeInfo) {
        let dir = std::env::temp_dir().join(format!("janus-radartime-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let drv = gdal::DriverManager::get_driver_by_name("GTiff").unwrap();
        for t in 0..DATES {
            let path = dir.join(format!("s1_2020010{}.tif", t + 1));
            let mut d = drv.create_with_band_type::<f32, _>(&path, W, H, 3).unwrap();
            d.set_geo_transform(&[500000.0, 10.0, 0.0, 9000000.0, 0.0, -10.0]).unwrap();
            for b in 0..3 {
                let mut rb = d.rasterband(b + 1).unwrap();
                rb.set_description(["", "", "Fmask"][b]).unwrap();
                if b < 2 {
                    rb.set_description(pols[b]).unwrap();
                    rb.set_no_data_value(Some(-9999.0)).unwrap();
                }
                let v: Vec<f32> = (0..W * H)
                    .map(|i| {
                        let (x, y) = (i % W, i / W);
                        if b == 2 {
                            return if cloudy(t, x, y) { 4.0 } else { 0.0 };
                        }
                        let v = linear(b, t, x, y);
                        let v = if !decibels { v } else { 10.0 * v.log10() };
                        if v.is_nan() { -9999.0 } else { v }
                    })
                    .collect();
                rb.write((0, 0), (W, H), &mut Buffer::new((W, H), v)).unwrap();
            }
        }
        // linear files are chosen in decibels (the sample that would do it is put off by the negative value)
        let mut sel = BandSelection { qa_band: 3, qa_rule: QaRule::Fmask, ..Default::default() };
        if !decibels {
            let (name, formula) = (format!("{}dB", pols[0]), format!("10.0 * log10({})", pols[0]));
            sel.expr = janus_cube::calc::ExprId::intern(&name, &formula);
        }
        let info = open_cube(&[dir.to_string_lossy().into_owned()], &sel).unwrap();
        (dir, info)
    }

    /// The mean linear power of a band over pixels, computed directly.
    fn direct(band: usize, t: usize, pixels: &[(usize, usize)], decibels: bool) -> f64 {
        let v: Vec<f64> = pixels
            .iter()
            .filter(|&&(x, y)| !cloudy(t, x, y))
            .filter_map(|&(x, y)| {
                let v = f64::from(linear(band, t, x, y));
                // (in decibels the files hold 10 log10, as f32)
                if decibels {
                    let d = f64::from(10.0 * linear(band, t, x, y).log10());
                    d.is_finite().then(|| 10f64.powf(d / 10.0))
                } else {
                    (v > 0.0).then_some(v)
                }
            })
            .collect();
        if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 }
    }

    fn wait<T>(mut f: impl FnMut() -> Option<T>) -> T {
        let start = Instant::now();
        loop {
            if let Some(v) = f() {
                return v;
            }
            assert!(start.elapsed() < Duration::from_secs(60), "never read");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    fn close(a: f64, b: f64, what: &str) {
        assert!((a.is_nan() && b.is_nan()) || (a - b).abs() < 1e-4, "{what}: {a} vs {b}");
    }

    fn read(info: &Arc<CubeInfo>, place: &Place) -> (RadarScale, Vec<[f64; 2]>) {
        let [co, cross, _] = radar_bands(info).unwrap();
        let mut reader = CubeReader::new(info.clone());
        let scale = scale_of_series(&mut reader, info, [co, cross]);
        let mut out = vec![[f64::NAN; 2]; info.t()];
        assert!(read_series(&mut reader, info, place, [co, cross], scale, &|| false, |t, p| out[t] = p));
        (scale, out)
    }

    fn check(tag: &str, pols: [&str; 2], decibels: bool) {
        let (dir, info) = series(tag, pols, decibels);
        assert!(info.power_db(), "{tag}: {}", info.selection_text());
        assert_eq!(radar_names(&info, radar_bands(&info).unwrap())[..2], pols.map(String::from), "{tag}");
        let info = Arc::new(info);
        let settings = SessionSettings {
            cache_dir: dir.join("cache"),
            full_res: FullResMode::Off,
            threads: 4,
            ..Default::default()
        };
        let session = Session::new(info.clone(), &settings, Arc::new(|| {}));
        // a pixel, a 3 x 3 window (with the zero, the negative and clouds in it), a window at the edge
        for (x, y, window) in [(5, 5, 1), (7, 8, 3), (0, 0, 3), (W - 1, 10, 5)] {
            let (scale, got) = read(&info, &Place::Window { x, y, window });
            assert_eq!(scale, if decibels { RadarScale::Decibels } else { RadarScale::Linear });
            let (x0, y0, w, h) = janus_session::window_rect(x, y, window, W, H);
            let pixels: Vec<(usize, usize)> =
                (y0..y0 + h).flat_map(|py| (x0..x0 + w).map(move |px| (px, py))).collect();
            let id = session.request_series(x, y, window, false);
            let main = wait(|| session.take_series().into_iter().find(|r| r.id == id)).values;
            for (t, (got, &main)) in got.iter().zip(&main).enumerate() {
                let what = format!("{tag}: ({x}, {y}) window {window}, date {t}");
                close(got[0], direct(0, t, &pixels, decibels), &what);
                close(got[1], direct(1, t, &pixels, decibels), &what);
                // the chart's series of the co-polarized band in decibels
                close(db(got[0]), f64::from(main), &what);
            }
        }
        // the ROI: a rectangle, and a polygon
        let triangle: plane::Polygon = vec![vec![2.0, 2.0, 20.0, 4.0, 8.0, 17.0]];
        for poly in [Vec::new(), triangle] {
            let rect = [2, 2, 20, 17];
            let (_, got) = read(&info, &Place::Roi(rect, poly.clone()));
            let mask = crate::roi::pixel_mask(&poly);
            let mask_of = (!poly.is_empty()).then_some(&mask as janus_session::MaskOf<'_>);
            let roi = session.start_roi((rect[0], rect[1], rect[2], rect[3]), mask_of);
            wait(|| roi.complete().then_some(()));
            let pixels: Vec<(usize, usize)> = (rect[1]..rect[3])
                .flat_map(|y| (rect[0]..rect[2]).map(move |x| (x, y)))
                .filter(|&(x, y)| poly.is_empty() || plane::contains(&poly, x as f64 + 0.5, y as f64 + 0.5))
                .collect();
            for (t, (got, stats)) in got.iter().zip(&roi.per_t).enumerate() {
                let what = format!("{tag}: ROI {}, date {t}", poly.len());
                close(got[0], direct(0, t, &pixels, decibels), &what);
                close(got[1], direct(1, t, &pixels, decibels), &what);
                close(db(got[0]), f64::from(stats.get().unwrap().mean), &what);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn linear_series_equal_the_chart() {
        check("linear", ["VV", "VH"], false);
    }

    #[test]
    fn decibel_series_equal_the_chart() {
        check("db", ["VV", "VH"], true);
    }

    #[test]
    fn hh_hv() {
        check("hh", ["HH", "HV"], false);
    }

    #[test]
    fn not_for_optical_series() {
        let (dir, info) = series("optical", ["Red", "NIR"], false);
        assert_eq!(radar_bands(&info), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn csv_of_passes() {
        let (dir, mut info) = series("csvpass", ["VV", "VH"], false);
        (info.layers[0].pass, info.layers[1].pass) = ("descending 83".into(), "ascending 90".into());
        let key = Key { cube: info.id, x: 0, y: 0, window: 1, roi: 0, qa: (0, 0) };
        let s = Series { key, scale: RadarScale::Linear, co: vec![0.1; 3], cross: vec![0.01; 3], done: true };
        let names = ["VV".to_string(), "VH".to_string(), "VV/VH".to_string()];
        let c = csv(&info, &s, &names, 0, "p");
        let lines: Vec<&str> = c.lines().collect();
        assert!(lines[0].ends_with(",p_RVI,pass"), "{}", lines[0]);
        assert!(lines[1].ends_with(",descending 83"), "{}", lines[1]);
        assert!(lines[3].ends_with("0.3636364,"), "{}", lines[3]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn csv_columns() {
        let (dir, info) = series("csv", ["VV", "VH"], false);
        let key = Key { cube: info.id, x: 0, y: 0, window: 1, roi: 0, qa: (0, 0) };
        let s = Series {
            key,
            scale: RadarScale::Linear,
            co: vec![0.1, f64::NAN, 0.1],
            cross: vec![0.01, 0.01, 0.0],
            done: true,
        };
        let names = ["VV".to_string(), "VH".to_string(), "VV/VH".to_string()];
        let c = csv(&info, &s, &names, 0, "roi_mean");
        let lines: Vec<&str> = c.lines().collect();
        assert_eq!(lines[0], "date,roi_mean_VV_dB,roi_mean_VH_dB,roi_mean_VV/VH_dB,roi_mean_RVI");
        assert!(lines[1].ends_with(",-10,-20,10,0.3636364"), "{}", lines[1]);
        assert!(lines[2].ends_with(",,-20,,"), "{}", lines[2]);
        assert!(lines[3].ends_with(",-10,,,0"), "{}", lines[3]);
        let s = Series { scale: RadarScale::Relative, ..s };
        assert!(!csv(&info, &s, &names, 1, "p").lines().next().unwrap().contains("RVI"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
