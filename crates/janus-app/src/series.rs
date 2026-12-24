//! The series on the chart (src/app.cpp: pumpSeries, approxSeries, addPin, clearRoi, updateRoiSeries; app_layers.cpp:
//! the other layers' series): the pixel under the cursor, the pins, the ROI's statistics date by date, and the
//! same places on every other visible layer. A series is approximated from the overview at once and replaced by the
//! exact one once read (the cursor's after the mouse rests 0.12 s).

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use egui::Color32;
use janus_cube::stats::{SeriesStats, series_stats};
use janus_session::RoiData;

use crate::app::State;
use crate::session::Session;
use crate::theme;

/// A series shown on the chart: the cursor's or a pin's.
#[derive(Clone)]
pub struct SeriesView {
    /// pin number (stable: removing one does not renumber the others); 0 for the cursor
    pub id: u32,
    pub x: usize,
    pub y: usize,
    pub values: Vec<f32>,
    /// the side of the neighbourhood its values are the mean of (1: the pixel alone)
    pub window: usize,
    /// false: approximated from the overview (until the read finishes)
    pub exact: bool,
    pub stats: SeriesStats,
    pub color: Color32,
}

/// The sides of the neighbourhood a series can be the mean of.
pub const WINDOWS: [usize; 4] = [1, 3, 5, 7];

/// What the toolbar's choice of window calls them.
pub const WINDOW_NAMES: [&str; 4] = ["Pixel", "3 x 3 mean", "5 x 5 mean", "7 x 7 mean"];

/// What a series' name ends with: nothing for a pixel alone, ", 5 x 5 mean" for a neighbourhood's.
pub fn window_suffix(window: usize) -> String {
    if window > 1 { format!(", {window} x {window} mean") } else { String::new() }
}

/// What the name of something read at a series' pixel alone ends with, when the series is a neighbourhood's mean.
pub fn alone_suffix(window: usize) -> &'static str {
    if window > 1 { ", the pixel alone" } else { "" }
}

impl SeriesView {
    pub fn suffix(&self) -> String {
        window_suffix(self.window)
    }
}

/// The window a layer's series are read with: the one chosen, except where a mean of values means nothing (class
/// codes, a stack of different variables).
pub fn window_for(window: usize, categorical: bool, info: &janus_cube::CubeInfo) -> usize {
    if categorical || info.stack { 1 } else { window.max(1) }
}

/// Pins' colours: vivid against the colormaps and the dark background; no yellow (the ROI) and no orange (the
/// date's line).
pub fn pin_color(id: u32) -> Color32 {
    const COLORS: [[f32; 3]; 8] = [
        [1.00, 0.36, 0.42],
        [0.25, 0.80, 1.00],
        [0.76, 0.52, 1.00],
        [0.55, 0.95, 0.40],
        [1.00, 0.55, 0.85],
        [0.30, 1.00, 0.80],
        [1.00, 0.66, 0.52],
        [0.56, 0.70, 1.00],
    ];
    let c = COLORS[(id.max(1) as usize - 1) % COLORS.len()];
    Color32::from_rgb((c[0] * 255.0).round() as u8, (c[1] * 255.0).round() as u8, (c[2] * 255.0).round() as u8)
}

/// The ROI's yellow.
pub const ROI_COLOR: Color32 = Color32::from_rgb(255, 209, 61);

/// The series of a pixel from the overview: the dates on the GPU, the others NaN.
pub fn approx_series(s: &Session, x: usize, y: usize) -> Vec<f32> {
    let ov = &s.s.overview;
    let ox = (x * ov.w / s.info.width).min(ov.w - 1);
    let oy = (y * ov.h / s.info.height).min(ov.h - 1);
    (0..ov.t)
        .map(|t| if s.uploaded[t] { ov.layer(t).map_or(f32::NAN, |l| l[oy * ov.w + ox]) } else { f32::NAN })
        .collect()
}

/// The series of a pixel's neighbourhood from the overview: the mean of the overview pixels that fall in the window
/// (at least the one of the pixel), the power's rule of the exact one.
fn approx_window(s: &Session, x: usize, y: usize, window: usize) -> Vec<f32> {
    if window <= 1 {
        return approx_series(s, x, y);
    }
    let ov = &s.s.overview;
    let (w, h) = (s.info.width, s.info.height);
    let (x0, y0, ww, wh) = janus_session::window_rect(x, y, window, w, h);
    let at = |p: usize, full: usize, small: usize| (p * small / full).min(small - 1);
    let (ox0, ox1) = (at(x0, w, ov.w), at(x0 + ww - 1, w, ov.w));
    let (oy0, oy1) = (at(y0, h, ov.h), at(y0 + wh - 1, h, ov.h));
    let power_db = s.info.power_db();
    let mut buf = Vec::with_capacity((ox1 - ox0 + 1) * (oy1 - oy0 + 1));
    (0..ov.t)
        .map(|t| {
            let Some(l) = ov.layer(t).filter(|_| s.uploaded[t]) else { return f32::NAN };
            buf.clear();
            for oy in oy0..=oy1 {
                buf.extend_from_slice(&l[oy * ov.w + ox0..=oy * ov.w + ox1]);
            }
            janus_session::window_mean(&buf, power_db)
        })
        .collect()
}

fn view(s: &Session, id: u32, x: usize, y: usize, color: Color32, window: usize) -> SeriesView {
    let values = approx_window(s, x, y, window);
    let stats = series_stats(&s.years, &values, s.info.power_db());
    SeriesView { id, x, y, values, window, exact: false, stats, color }
}

/// The exact series of `v`, if read.
fn take_exact(s: &Session, v: &mut SeriesView) -> bool {
    if v.exact {
        return false;
    }
    let Some(r) = s.exact(v.x, v.y, v.window) else { return false };
    v.values = r.values;
    v.exact = true;
    v.stats = series_stats(&s.years, &v.values, s.info.power_db());
    true
}

/// The ROI's series: the mean and the percentiles of its pixels, date by date.
#[derive(Default)]
pub struct RoiSeries {
    pub data: Option<Arc<RoiData>>,
    /// dates done when last read (usize::MAX: not yet)
    seen: usize,
    pub mean: Vec<f32>,
    pub p10: Vec<f32>,
    pub p90: Vec<f32>,
    pub p25: Vec<f32>,
    pub p50: Vec<f32>,
    pub p75: Vec<f32>,
    /// [t] the quantiles every 2.5 % (the density of the ROI's values)
    pub q: Vec<[f32; janus_cube::stats::QUANTILES]>,
    pub stats: SeriesStats,
    /// the map's ROI generation it belongs to
    pub gen_: u64,
}

impl RoiSeries {
    fn start(data: Arc<RoiData>, gen_: u64) -> Self {
        RoiSeries { data: Some(data), seen: usize::MAX, gen_, ..Default::default() }
    }

    pub fn clear(&mut self) {
        if let Some(d) = &self.data {
            d.cancel.store(true, Ordering::Relaxed);
        }
        *self = RoiSeries { seen: usize::MAX, ..Default::default() };
    }

    /// The dates computed since the last call; whether any came.
    fn update(&mut self, years: &[f64], power_db: bool) -> bool {
        let Some(d) = &self.data else { return false };
        let done = d.done.load(Ordering::Acquire);
        if done == self.seen {
            return false;
        }
        self.seen = done;
        let n = d.per_t.len();
        for v in [&mut self.mean, &mut self.p10, &mut self.p90, &mut self.p25, &mut self.p50, &mut self.p75] {
            *v = vec![f32::NAN; n];
        }
        self.q = vec![[f32::NAN; janus_cube::stats::QUANTILES]; n];
        for (t, st) in d.per_t.iter().enumerate() {
            let Some(st) = st.get().filter(|st| st.n > 0) else { continue };
            self.mean[t] = st.mean;
            self.p10[t] = st.p10;
            self.p90[t] = st.p90;
            self.p25[t] = st.p25;
            self.p50[t] = st.p50;
            self.p75[t] = st.p75;
            self.q[t] = st.q;
        }
        // (each date's mean is a level already: a power's in decibels taken on the linear power)
        self.stats = series_stats(years, &self.mean, power_db);
        true
    }

    pub fn complete(&self) -> bool {
        self.data.as_ref().is_some_and(|d| d.complete())
    }

    pub fn sampled(&self) -> bool {
        self.data.as_ref().is_some_and(|d| d.sampled)
    }
}

/// The chart's and the map's series state (the C++'s hover_, pins_, roi_...).
pub struct SeriesState {
    /// the side of the neighbourhood the cursor's and the pins' series are the mean of (WINDOWS; 1: a pixel)
    pub window: usize,
    pub hover: Option<SeriesView>,
    /// the cursor moved: its exact series is asked for once it rests
    hover_since: Option<Instant>,
    /// overview dates its approximation had
    approx_layers: usize,
    pub pins: Vec<SeriesView>,
    /// the ROI rectangle in the active layer's pixels (x0, y0, x1, y1): the polygon's bounding box if it has one
    pub roi_rect: Option<[usize; 4]>,
    /// the ROI's polygon in the active layer's pixels (empty: the rectangle)
    pub roi_poly: janus_geo::plane::Polygon,
    /// R: a polygon being drawn
    pub poly: crate::roi::PolygonDraft,
    /// waiting for an HDD's overview
    pub roi_pending: bool,
    /// pins made while an HDD's overview was building: their series asked for once it is done
    pub pins_pending: bool,
    pub roi: RoiSeries,
    /// every new or cleared ROI
    pub roi_gen: u64,
    /// a Shift + drag being made: its corners (active pixels)
    pub roi_drag: Option<([f64; 2], [f64; 2])>,
    /// the chart: 0 the active layer only, 1 every visible layer
    pub chart_layers: i32,
    /// Pixel values is shown (in the chart's place): every visible layer's value followed too
    pub values_view: bool,
    /// the pointer was over a map's image at this frame (set by the maps, read and cleared once they are drawn)
    pub pointer_on_map: bool,
}

impl Default for SeriesState {
    fn default() -> Self {
        SeriesState {
            window: 1,
            hover: None,
            hover_since: None,
            approx_layers: 0,
            pins: Vec::new(),
            roi_rect: None,
            roi_poly: Vec::new(),
            poly: Default::default(),
            roi_pending: false,
            pins_pending: false,
            roi: RoiSeries { seen: usize::MAX, ..Default::default() },
            roi_gen: 1,
            roi_drag: None,
            chart_layers: 0,
            values_view: false,
            pointer_on_map: false,
        }
    }
}

/// A non-active layer's series at the same places.
#[derive(Default)]
pub struct OtherSeries {
    pub hover: Option<SeriesView>,
    pub pins: Vec<SeriesView>,
    pub roi: RoiSeries,
}

impl State {
    /// The cursor over the active layer's pixel (x, y): its series approximated now, read once it rests.
    pub fn set_hover(&mut self, at: Option<(usize, usize)>) {
        let Some(s) = &self.session else { return };
        let sr = &mut self.series;
        match at {
            None => {}
            Some((x, y)) if sr.hover.as_ref().is_some_and(|h| h.x == x && h.y == y) => {}
            Some((x, y)) => {
                let window = window_for(sr.window, self.classes.on(), &s.info);
                sr.hover = Some(view(s, 0, x, y, theme::cursor_series(), window));
                sr.approx_layers = s.s.overview.layers_done();
                sr.hover_since = Some(Instant::now());
                self.update_other_hover();
            }
        }
    }

    /// Once every map was drawn: the pointer off the maps (out of the image, of the map's panel or of the window)
    /// with pins made, the cursor's series goes, so the chart shows the pins alone (or with the ROI) and not the
    /// last pixel the pointer was on. With no pin the last pixel stays, something to look at. Not in a scripted run
    /// (the self-test puts the cursor with no pointer).
    pub(crate) fn end_frame_hover(&mut self) {
        let on_map = std::mem::take(&mut self.series.pointer_on_map);
        if on_map || self.opts.scripted() || self.series.pins.is_empty() || self.series.hover.is_none() {
            return;
        }
        self.series.hover = None;
        self.series.hover_since = None;
        for l in &mut self.layers {
            l.series.hover = None;
        }
    }

    pub fn add_pin(&mut self, x: usize, y: usize) {
        // the map in a vector layer's CRS: the canvas' pixels hold no series
        if self.map_view_mode() {
            return;
        }
        let Some(s) = self.session.as_ref().filter(|s| x < s.info.width && y < s.info.height) else { return };
        // the smallest number free: pin 1 deleted, the next one is pin 1 again
        let id = (1..).find(|&i| self.series.pins.iter().all(|p| p.id != i)).unwrap_or(1);
        // a number again free: not the class of the pin it was
        self.ml.pin_classes.remove(&id);
        let window = window_for(self.series.window, self.classes.on(), &s.info);
        let p = view(s, id, x, y, pin_color(id), window);
        if s.s.defer_random_reads() {
            self.series.pins_pending = true;
        } else {
            s.request_pin(x, y, window);
        }
        self.add_other_pins(&p);
        self.series.pins.push(p);
    }

    /// A pin dropped by a click: of the class new pins are given (Classification > Pins), if one.
    pub fn drop_pin(&mut self, x: usize, y: usize) {
        let before = self.series.pins.len();
        self.add_pin(x, y);
        let Some(id) = self.series.pins.last().map(|p| p.id).filter(|_| self.series.pins.len() > before) else {
            return;
        };
        // its verdict shown in the samples' summary
        self.ml.check.last_pin = Some(id);
        let class = self.ml.drop_class.trim().to_string();
        if !class.is_empty() {
            self.set_pin_class(id, &class);
        }
    }

    /// Pin `id` given a class ("": none), coloured by it when the pins are.
    pub fn set_pin_class(&mut self, id: u32, class: &str) {
        let class = class.trim();
        if class.is_empty() {
            self.ml.pin_classes.remove(&id);
        } else {
            self.ml.add_pin_class(class);
            self.ml.pin_classes.insert(id, class.to_string());
        }
        self.color_pins();
    }

    /// Each pin's colour: its class's (as the class map will show it) when the pins are coloured by class, else its
    /// own.
    pub fn color_pins(&mut self) {
        let ml = &self.ml;
        let color = |id: u32| match ml.pin_classes.get(&id) {
            Some(c) if ml.pins_by_class => ml.pin_class_list.iter().position(|k| k == c).map_or(pin_color(id), |k| {
                let [r, g, b] = ml.class_color(k, c);
                Color32::from_rgb(r, g, b)
            }),
            _ => pin_color(id),
        };
        for p in self.series.pins.iter_mut().chain(self.layers.iter_mut().flat_map(|l| l.series.pins.iter_mut())) {
            p.color = color(p.id);
        }
    }

    /// Pins put back (a project, an undo) with their classes and the classes' colours (in the list's order; an older
    /// project's none: the palette's by their place).
    pub fn restore_pins(&mut self, pins: &[[usize; 2]], classes: &[String], class_list: &[String], colors: &[[u8; 3]]) {
        self.ml.pin_class_list = class_list.to_vec();
        self.ml.class_colors = class_list
            .iter()
            .enumerate()
            .map(|(k, c)| (c.clone(), colors.get(k).copied().unwrap_or_else(|| crate::ml::class_color(k))))
            .collect();
        for (i, &[x, y]) in pins.iter().enumerate() {
            let before = self.series.pins.len();
            self.add_pin(x, y);
            if self.series.pins.len() > before
                && let (Some(id), Some(c)) = (self.series.pins.last().map(|p| p.id), classes.get(i))
                && !c.is_empty()
            {
                self.ml.pin_classes.insert(id, c.clone());
            }
        }
        self.color_pins();
    }

    pub fn remove_pin(&mut self, id: u32) {
        self.ml.pin_classes.remove(&id);
        self.series.pins.retain(|p| p.id != id);
        for l in &mut self.layers {
            l.series.pins.retain(|p| p.id != id);
        }
    }

    pub fn clear_pins(&mut self) {
        self.ml.pin_classes.clear();
        self.series.pins.clear();
        for l in &mut self.layers {
            l.series.pins.clear();
        }
    }

    /// The ROI gone (with every layer's).
    pub fn clear_roi(&mut self) {
        let sr = &mut self.series;
        sr.roi.clear();
        sr.roi_pending = false;
        sr.roi_rect = None;
        sr.roi_poly.clear();
        sr.roi_gen += 1;
        for l in &mut self.layers {
            l.series.roi.clear();
        }
        self.map.dirty = true;
    }

    /// A new ROI rectangle (active pixels, any corners): the active layer's statistics start (or wait for the HDD's
    /// overview); the other layers' follow.
    pub fn set_roi_rect(&mut self, r: [i64; 4]) {
        self.set_roi_shape(r, Vec::new());
    }

    /// A new ROI: its bounding box and polygon (empty: the rectangle).
    pub(crate) fn set_roi_shape(&mut self, r: [i64; 4], poly: janus_geo::plane::Polygon) {
        self.clear_roi();
        if self.map_view_mode() {
            return; // (the canvas' pixels are not the series')
        }
        let Some(s) = &self.session else { return };
        let (w, h) = (s.info.width as i64, s.info.height as i64);
        // clamped as Session::start_roi does
        let x0 = r[0].min(r[2]).clamp(0, w - 1);
        let y0 = r[1].min(r[3]).clamp(0, h - 1);
        let x1 = r[0].max(r[2]).clamp(x0 + 1, w);
        let y1 = r[1].max(r[3]).clamp(y0 + 1, h);
        let rect = [x0 as usize, y0 as usize, x1 as usize, y1 as usize];
        let sr = &mut self.series;
        sr.roi_rect = Some(rect);
        sr.roi_poly = poly;
        sr.roi_gen += 1;
        if s.s.defer_random_reads() {
            sr.roi_pending = true;
        } else {
            sr.roi = RoiSeries::start(crate::roi::start_roi(s, rect, &sr.roi_poly), sr.roi_gen);
        }
    }

    /// The other visible layers' series are followed at the cursor and the pins: on the chart ("All visible
    /// layers"), or in Pixel values.
    fn follows_others(&self) -> bool {
        self.series.chart_layers == 1 || self.series.values_view
    }

    /// The other layers' cursor series at the active layer's cursor pixel.
    fn update_other_hover(&mut self) {
        if !self.follows_others() {
            return;
        }
        let Some(h) = &self.series.hover else { return };
        let (x, y) = (h.x as f64 + 0.5, h.y as f64 + 0.5);
        let (active, window) = (self.active, self.series.window);
        for (i, l) in self.layers.iter_mut().enumerate() {
            let Some(s) = l.session.as_ref().filter(|_| i != active) else { continue };
            let Some((lx, ly)) = l.place.pixel(&s.info, x, y).filter(|_| l.visible) else {
                l.series.hover = None;
                continue;
            };
            if l.series.hover.as_ref().is_some_and(|h| h.x == lx && h.y == ly) {
                continue;
            }
            let window = window_for(window, l.classes.on(), &s.info);
            l.series.hover = Some(view(s, 0, lx, ly, theme::cursor_series(), window));
        }
    }

    /// The cursor as if it had rested (the tour): its exact series asked for now.
    pub fn rest_hover(&mut self) {
        self.series.hover_since = None;
        if let (Some(s), Some(h)) = (&self.session, &self.series.hover)
            && !s.s.defer_random_reads()
        {
            s.request_hover(h.x, h.y, h.window);
        }
        self.request_other_series(true);
    }

    /// A pin of the active layer on every other layer it falls on.
    fn add_other_pins(&mut self, pin: &SeriesView) {
        let (x, y) = (pin.x as f64 + 0.5, pin.y as f64 + 0.5);
        let active = self.active;
        let follow = self.follows_others();
        let window = self.series.window;
        for (i, l) in self.layers.iter_mut().enumerate() {
            let Some(s) = l.session.as_ref().filter(|_| i != active) else { continue };
            let Some((lx, ly)) = l.place.pixel(&s.info, x, y) else { continue };
            let window = window_for(window, l.classes.on(), &s.info);
            if !s.s.defer_random_reads() && l.visible && follow {
                s.request_pin(lx, ly, window);
            }
            l.series.pins.push(view(s, pin.id, lx, ly, pin.color, window));
        }
    }

    /// "All visible layers" turned on or off: the other layers' series at the cursor and the pins.
    pub fn set_chart_layers(&mut self, v: i32) {
        self.series.chart_layers = v;
        self.refollow_others();
    }

    /// Pixel values shown or not (in the chart's place: the active layer is not a series shown).
    fn sync_values_view(&mut self) {
        let want = !self.chart_shown();
        if want != self.series.values_view {
            self.series.values_view = want;
            self.refollow_others();
        }
    }

    /// The other layers' series at the cursor and the pins made again (followed or not).
    fn refollow_others(&mut self) {
        for l in &mut self.layers {
            l.series.hover = None;
            l.series.pins.clear();
        }
        if self.follows_others() {
            self.update_other_hover();
            let pins = self.series.pins.clone();
            for p in &pins {
                self.add_other_pins(p);
            }
            self.request_other_series(true);
        }
    }

    /// Exact reads for the other layers (after the same rest as the active one's).
    fn request_other_series(&mut self, hover: bool) {
        if !self.follows_others() {
            return;
        }
        for (i, l) in self.layers.iter_mut().enumerate() {
            let Some(s) = l.session.as_ref().filter(|s| i != self.active && l.visible && !s.s.defer_random_reads())
            else {
                continue;
            };
            if hover && let Some(h) = l.series.hover.as_ref().filter(|h| !h.exact) {
                s.request_hover(h.x, h.y, h.window);
            }
            for p in l.series.pins.iter().filter(|p| !p.exact) {
                s.request_pin(p.x, p.y, p.window);
            }
        }
    }

    /// The series whose window is not the one their layer is read with now (the choice changed, a layer became
    /// categorical) approximated and asked for again: the cursor's, the pins', the other layers'. Their fits go with
    /// the values they were made of.
    fn sync_window(&mut self) {
        let Some(s) = &self.session else { return };
        let chosen = self.series.window;
        let window = window_for(chosen, self.classes.on(), &s.info);
        let mut changed = false;
        let sr = &mut self.series;
        if let Some(h) = sr.hover.as_mut().filter(|h| h.window != window) {
            *h = view(s, 0, h.x, h.y, h.color, window);
            sr.approx_layers = s.s.overview.layers_done();
            sr.hover_since = Some(Instant::now());
            changed = true;
        }
        for p in sr.pins.iter_mut().filter(|p| p.window != window) {
            *p = view(s, p.id, p.x, p.y, p.color, window);
            if s.s.defer_random_reads() {
                sr.pins_pending = true;
            } else {
                s.request_pin(p.x, p.y, window);
            }
            changed = true;
        }
        let active = self.active;
        let mut others = false;
        for (i, l) in self.layers.iter_mut().enumerate() {
            let Some(s) = l.session.as_ref().filter(|_| i != active) else { continue };
            let window = window_for(chosen, l.classes.on(), &s.info);
            for v in l.series.hover.iter_mut().chain(&mut l.series.pins).filter(|v| v.window != window) {
                *v = view(s, v.id, v.x, v.y, v.color, window);
                others = true;
            }
        }
        if others {
            self.request_other_series(true);
        }
        if changed || others {
            self.zeit.forget_pixel_fits();
        }
    }

    /// Once per frame: exact series that came, the cursor's read once it rests, the ROI's dates.
    pub(crate) fn pump_series(&mut self, ctx: &egui::Context) {
        self.sync_values_view();
        self.sync_window();
        let Some(s) = &self.session else { return };
        s.collect_series(); // those read since the session's pump
        let sr = &mut self.series;
        if let Some(h) = &mut sr.hover {
            take_exact(s, h);
            // approximated again as the overview fills
            if !h.exact && s.s.overview.layers_done() != sr.approx_layers {
                sr.approx_layers = s.s.overview.layers_done();
                h.values = approx_window(s, h.x, h.y, h.window);
                h.stats = series_stats(&s.years, &h.values, s.info.power_db());
            }
        }
        for p in &mut sr.pins {
            take_exact(s, p);
        }
        let mut request_others = false;
        const REST: f64 = 0.12;
        if let Some(since) = sr.hover_since {
            let rested = since.elapsed().as_secs_f64();
            if rested >= REST {
                sr.hover_since = None;
                if let Some(h) = &sr.hover
                    && !s.s.defer_random_reads()
                {
                    s.request_hover(h.x, h.y, h.window);
                }
                request_others = true;
            } else {
                // a frame once the cursor has rested, though nothing else happens (egui draws on input only): the
                // exact series and the pixel tools' fits come without another event
                ctx.request_repaint_after(std::time::Duration::from_secs_f64(REST - rested));
            }
        }
        if !s.s.defer_random_reads() {
            // pins made while an HDD's overview was building, asked for once (a remote pixel's series takes seconds:
            // asking every frame queued hundreds of reads)
            if std::mem::take(&mut sr.pins_pending) {
                for p in sr.pins.iter().filter(|p| !p.exact && s.exact(p.x, p.y, p.window).is_none()) {
                    s.request_pin(p.x, p.y, p.window);
                }
            }
            if sr.roi_pending
                && let Some(r) = sr.roi_rect
            {
                sr.roi = RoiSeries::start(crate::roi::start_roi(s, r, &sr.roi_poly), sr.roi_gen);
                sr.roi_pending = false;
            }
        }
        sr.roi.update(&s.years, s.info.power_db());
        if request_others {
            self.request_other_series(true);
        }
        self.pump_other_series();
    }

    /// The other layers: their exact series, their ROI (with "All visible layers").
    fn pump_other_series(&mut self) {
        let (rect, gen_, all) = (self.series.roi_rect, self.series.roi_gen, self.series.chart_layers == 1);
        let active = self.active;
        // the ROI on each layer it starts on (a polygon there; empty: the rectangle, straight)
        let polys: Vec<Option<janus_geo::plane::Polygon>> = self
            .layers
            .iter()
            .enumerate()
            .map(|(i, l)| {
                let starts =
                    i != active && rect.is_some() && all && l.visible && l.place.aligned && l.series.roi.gen_ != gen_;
                starts.then(|| self.roi_on_layer(l))
            })
            .collect();
        let straight = self.series.roi_poly.is_empty();
        for (i, l) in self.layers.iter_mut().enumerate() {
            let Some(s) = l.session.as_ref().filter(|_| i != active) else { continue };
            if let Some(h) = &mut l.series.hover {
                take_exact(s, h);
            }
            for p in &mut l.series.pins {
                take_exact(s, p);
            }
            // the map's ROI on this layer: the pixels whose centres are inside it
            if let Some(r) = rect
                && all
                && l.visible
                && l.place.aligned
                && l.series.roi.gen_ != gen_
                && !s.s.defer_random_reads()
            {
                l.series.roi.clear();
                l.series.roi.gen_ = gen_;
                let poly = polys[i].clone().unwrap_or_default();
                let bx = if !poly.is_empty() {
                    janus_geo::plane::bounds(&poly)
                } else if l.place.reproj.is_some() || !straight {
                    None // nothing of it transforms onto this layer
                } else {
                    let (a, b) =
                        (l.place.to_layer(r[0] as f64, r[1] as f64), l.place.to_layer(r[2] as f64, r[3] as f64));
                    a.zip(b).map(|(a, b)| [a.0.min(b.0), a.1.min(b.1), a.0.max(b.0), a.1.max(b.1)])
                };
                if let Some(bx) = bx {
                    // pixels whose centres are inside: [ceil(b0 - 0.5), ceil(b1 - 0.5))
                    let lx0 = (bx[0] - 0.5).ceil().max(0.0) as usize;
                    let ly0 = (bx[1] - 0.5).ceil().max(0.0) as usize;
                    let lx1 = ((bx[2] - 0.5).ceil().max(0.0) as usize).min(s.info.width);
                    let ly1 = ((bx[3] - 0.5).ceil().max(0.0) as usize).min(s.info.height);
                    if lx1 > lx0 && ly1 > ly0 {
                        l.series.roi = RoiSeries::start(crate::roi::start_roi(s, [lx0, ly0, lx1, ly1], &poly), gen_);
                    }
                }
            }
            l.series.roi.update(&s.years, s.info.power_db());
        }
    }

    /// The pins carried to a new active layer's grid (their pixels there), read again.
    pub(crate) fn rebuild_pins(&mut self, at: Vec<(u32, Color32, usize, usize)>) {
        let Some(s) = &self.session else { return };
        let window = window_for(self.series.window, self.classes.on(), &s.info);
        self.series.pins = at
            .into_iter()
            .map(|(id, color, x, y)| {
                if !s.s.defer_random_reads() {
                    s.request_pin(x, y, window);
                }
                view(s, id, x, y, color, window)
            })
            .collect();
        self.series.pins_pending = s.s.defer_random_reads();
        for l in &mut self.layers {
            l.series.pins.clear();
            l.series.hover = None;
        }
        let pins = self.series.pins.clone();
        for p in &pins {
            self.add_other_pins(p);
        }
        self.series.hover = None;
    }
}
