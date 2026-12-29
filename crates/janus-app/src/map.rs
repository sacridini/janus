//! The map panel (src/app.cpp: uiMap, mapInput, drawMapMarks, renderMap): every layer drawn by the GPU into the
//! panel's target, shown as an image; the wheel zooms (smoothed, as the C++), a drag moves, a click drops a pin, the
//! right button removes one, Shift + drag draws an ROI; the cursor's pixel, the pins, the ROI, the colour bar and
//! the status are drawn over it. The map panels and the swipe (views.rs) share its view and its input.

use egui::{Align2, Color32, FontId, Pos2, Rect, Response, Sense, Stroke, Ui, pos2, vec2};
use janus_gpu::Mode;
use janus_session::ViewRect;

use crate::app::State;
use crate::display::range_label;
use crate::theme;
use janus_cube::multidim::format_g;

/// The closest zoom: screen points per source pixel (the C++'s 64; 256 was still a pixel too small on screen to
/// look at it and what lies over it, as in a GIS).
pub(crate) const MAX_ZOOM: f64 = 1024.0;

/// Vector layers alone go this many times closer: their canvas' pixels are a 2048th of their extent (4.5 km over
/// Europe: 4.5 m a screen point at MAX_ZOOM), not data. 8 times (8192 points a canvas pixel) keeps a feature as wide
/// as the whole layer within half a screen point (its points are float32 relative to its piece's centre:
/// vector_gpu.rs).
pub(crate) const VECTORS_ALONE_ZOOM: f64 = 8.0;

impl State {
    /// How much closer than MAX_ZOOM the map goes (on a canvas: VECTORS_ALONE_ZOOM, vector layers alone or in a
    /// vector layer's CRS over a series, where the series' pixels are reached through the finest layer's factor).
    pub(crate) fn zoom_factor(&self) -> f64 {
        if self.canvas_active() { VECTORS_ALONE_ZOOM } else { 1.0 }
    }
}

/// The C++'s wheel zoom: an exponential approach with this time constant (s).
const ZOOM_TAU: f64 = 0.06;

#[derive(Default)]
pub struct MapView {
    /// the overview pixel at the panel's centre
    pub center: [f64; 2],
    /// screen points per overview pixel
    pub scale: f64,
    target_scale: f64,
    /// where the wheel was turned: the screen point and the image point under it, kept together while zooming
    anchor: Option<(Pos2, [f64; 2])>,
    pub fit_pending: bool,
    /// moved or zoomed since the last fit (a layer made active keeps the view only then)
    pub touched: bool,
    /// the map's size on the screen (points), last frame
    pub canvas: [f32; 2],
    /// the main map's top left corner on the screen (points), last frame (the clips' pointer)
    pub canvas_min: [f32; 2],
    /// what the target holds: the mode, dates, range, colormap, the image's place and the tiles on the GPU
    drawn: Option<DrawKey>,
    pub dirty: bool,
    /// the view last drawn, in source pixels at target pixels per source pixel (what an RGB composite reads)
    pub last_view: Option<ViewRect>,
    /// the detail tiles' level drawn (0 = full resolution), None: the overview
    pub detail_level: Option<u32>,
    /// the main map was drawn again this frame: the panels and the swipe follow it
    pub redrawn: bool,
    /// the canvas the pointer is over this frame (0: the main map, else a panel's id), and the last frame's
    pub pointer_panel: Option<u32>,
    pub prev_pointer_panel: Option<u32>,
    /// an export's background (None: the map's)
    pub export_bg: Option<[f32; 4]>,
    /// an export without the vector layers
    pub export_no_vectors: bool,
    /// the active layer's CRS's area of use in its source pixels (west, north, east, south), for the layer of
    /// that id (None: none known)
    crs_extent: Option<(u64, Option<[f64; 4]>)>,
}

type DrawKey = (Mode, [i32; 3], [u32; 2], usize, [u32; 4], usize, Option<usize>, u64);

/// The map's background where there is no data (the C++'s, app.cpp renderMap).
pub(crate) const MAP_BACKGROUND: [f32; 4] = [0.10, 0.10, 0.115, 1.0];

impl MapView {
    pub fn fit(&mut self) {
        self.fit_pending = true;
        self.touched = false;
    }

    /// The map centred on an overview pixel at `scale` screen points per overview pixel.
    pub fn set_view(&mut self, center: [f64; 2], scale: f64) {
        self.center = center;
        self.scale = scale;
        self.target_scale = scale;
        self.anchor = None;
        self.fit_pending = false;
        self.dirty = true;
    }

    /// A point of the overview on a canvas centred like the main map.
    pub fn screen_of(&self, rect: Rect, ix: f64, iy: f64) -> Pos2 {
        Pos2::new(
            rect.center().x + ((ix - self.center[0]) * self.scale) as f32,
            rect.center().y + ((iy - self.center[1]) * self.scale) as f32,
        )
    }

    /// The overview's point under a screen point.
    pub fn image_at(&self, rect: Rect, p: Pos2) -> [f64; 2] {
        [
            self.center[0] + f64::from(p.x - rect.center().x) / self.scale,
            self.center[1] + f64::from(p.y - rect.center().y) / self.scale,
        ]
    }
}

/// The area of use of a series' CRS (PROJ's database: longitudes and latitudes), in the series' source pixels
/// (x0, y0, x1, y1): its edges and a grid inside it transformed to the CRS (a projection curves them), then to the
/// pixels by the inverse of the geotransform. None without georeferencing, or a CRS without an area.
pub(crate) fn crs_extent_px(info: &janus_cube::CubeInfo) -> Option<[f64; 4]> {
    use gdal::spatial_ref::{AxisMappingStrategy, CoordTransform, SpatialRef};
    let g = info.geo_transform?;
    let det = g[1] * g[5] - g[2] * g[4];
    if info.crs_wkt.is_empty() || det == 0.0 {
        return None;
    }
    let mut srs = SpatialRef::from_wkt(&info.crs_wkt).ok()?;
    let (mut w, mut s, mut e, mut n) = (0.0, 0.0, 0.0, 0.0);
    let ok =
        unsafe { gdal_sys::OSRGetAreaOfUse(srs.to_c_hsrs(), &mut w, &mut s, &mut e, &mut n, std::ptr::null_mut()) };
    if ok == 0 || w < -180.5 || e > 180.5 {
        return None;
    }
    if e < w {
        e += 360.0; // across the antimeridian
    }
    let mut wgs = SpatialRef::from_epsg(4326).ok()?;
    srs.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);
    wgs.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);
    let ct = CoordTransform::new(&wgs, &srs).ok()?;
    let k = 24;
    let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for i in 0..=k {
        for j in 0..=k {
            let lon = w + (e - w) * i as f64 / k as f64;
            let lat = s + (n - s) * j as f64 / k as f64;
            let (mut x, mut y, mut z) = ([if lon > 180.0 { lon - 360.0 } else { lon }], [lat], [0.0]);
            if ct.transform_coords(&mut x, &mut y, &mut z).is_err() || !x[0].is_finite() || !y[0].is_finite() {
                continue;
            }
            let (dx, dy) = (x[0] - g[0], y[0] - g[3]);
            let px = (g[5] * dx - g[2] * dy) / det;
            let py = (-g[4] * dx + g[1] * dy) / det;
            b = [b[0].min(px), b[1].min(py), b[2].max(px), b[3].max(py)];
        }
    }
    (b[0] < b[2] && b[1] < b[3]).then_some(b)
}

/// The active layer's source pixels per overview pixel, and their counts.
pub(crate) struct Grid {
    pub ow: f64,
    pub oh: f64,
    pub w: f64,
    pub h: f64,
    pub fx: f64,
    pub fy: f64,
}

impl State {
    /// How far the map goes, in the active layer's overview pixels: its CRS's area of use, the series and every
    /// other layer placed on it (all of it reachable; the image itself when nothing else is known).
    pub(crate) fn map_extent(&mut self, g: &Grid) -> [f64; 4] {
        let Some(info) = self.session.as_ref().map(|s| s.info.clone()) else { return [0.0, 0.0, g.ow, g.oh] };
        if self.map.crs_extent.as_ref().is_none_or(|c| c.0 != info.id) {
            self.map.crs_extent = Some((info.id, crs_extent_px(&info)));
        }
        let mut e = [0.0, 0.0, g.w, g.h];
        let mut add = |x: f64, y: f64| {
            if x.is_finite() && y.is_finite() {
                e = [e[0].min(x), e[1].min(y), e[2].max(x), e[3].max(y)];
            }
        };
        if let Some(c) = self.map.crs_extent.as_ref().and_then(|c| c.1) {
            add(c[0], c[1]);
            add(c[2], c[3]);
        }
        // the vector layers placed on this grid: one far from the series, or outside its CRS's area of use (a
        // country of another continent), is reached as well, by panning or by Zoom to layer
        let key = self.vector_place_key();
        for v in self.vectors.iter().filter(|v| v.placed_for == key) {
            if let Some(b) = v.pick.extent() {
                add(b[0], b[1]);
                add(b[2], b[3]);
            }
        }
        for (i, l) in self.layers.iter().enumerate() {
            let Some(li) = l.session.as_ref().map(|s| &s.info).filter(|_| i != self.active) else { continue };
            let (lw, lh) = (li.width as f64, li.height as f64);
            for k in 0..=8 {
                let f = k as f64 / 8.0;
                for (x, y) in [(f * lw, 0.0), (f * lw, lh), (0.0, f * lh), (lw, f * lh)] {
                    if let Some((ax, ay)) = l.place.to_active(x, y) {
                        add(ax, ay);
                    }
                }
            }
        }
        [e[0] / g.fx, e[1] / g.fy, e[2] / g.fx, e[3] / g.fy]
    }

    pub(crate) fn grid(&self) -> Option<Grid> {
        let s = self.session.as_ref()?;
        let (ow, oh) = (s.s.overview.w as f64, s.s.overview.h as f64);
        let (w, h) = (s.info.width as f64, s.info.height as f64);
        Some(Grid { ow, oh, w, h, fx: w / ow, fy: h / oh })
    }

    /// Multiplies the map target zoom scale by `factor`, clamped to the active zoom bounds.
    pub(crate) fn zoom_map_by(&mut self, factor: f64, ctx: &egui::Context) {
        let Some(g) = self.grid() else { return };
        let [cw, ch] = self.map.canvas;
        if cw <= 0.0 || ch <= 0.0 {
            return;
        }
        let ext = self.map_extent(&g);
        let finest = self.finest_layer(self.map.center[0] * g.fx, self.map.center[1] * g.fy) * self.zoom_factor();
        let fit = 0.98 * (f64::from(cw) / g.ow).min(f64::from(ch) / g.oh);
        let max_scale = MAX_ZOOM * g.ow / g.w * finest;
        let (ew, eh) = ((ext[2] - ext[0]).max(1e-9), (ext[3] - ext[1]).max(1e-9));
        let min_scale = (0.98 * (f64::from(cw) / ew).min(f64::from(ch) / eh)).min(fit);
        let top = max_scale.max(fit).max(if factor > 1.0 { self.map.target_scale } else { 0.0 });
        self.map.target_scale = (self.map.target_scale * factor).clamp(min_scale.min(max_scale), top);
        self.map.anchor = None;
        self.map.touched = true;
        self.map.dirty = true;
        ctx.request_repaint();
    }

    /// Sets the map zoom so one source pixel maps to one physical screen pixel (1:1 native resolution).
    pub(crate) fn zoom_map_native(&mut self, ctx: &egui::Context) {
        let Some(g) = self.grid() else { return };
        let [cw, ch] = self.map.canvas;
        if cw <= 0.0 || ch <= 0.0 {
            return;
        }
        let ext = self.map_extent(&g);
        let finest = self.finest_layer(self.map.center[0] * g.fx, self.map.center[1] * g.fy) * self.zoom_factor();
        let fit = 0.98 * (f64::from(cw) / g.ow).min(f64::from(ch) / g.oh);
        let max_scale = MAX_ZOOM * g.ow / g.w * finest;
        let (ew, eh) = ((ext[2] - ext[0]).max(1e-9), (ext[3] - ext[1]).max(1e-9));
        let min_scale = (0.98 * (f64::from(cw) / ew).min(f64::from(ch) / eh)).min(fit);
        let native = g.fx / f64::from(ctx.pixels_per_point()).max(1.0);
        self.map.target_scale = native.clamp(min_scale.min(max_scale), max_scale.max(fit));
        self.map.anchor = None;
        self.map.touched = true;
        self.map.dirty = true;
        ctx.request_repaint();
    }

    /// The pointer over a map canvas (the main map's or a panel's: they share the view, centred alike): the wheel
    /// zooms about the cursor, a drag pans, Shift + drag draws an ROI, a click drops a pin, the right button
    /// removes the one under the cursor, Delete the last one. Returns the source pixel under the cursor.
    pub(crate) fn canvas_input(&mut self, ui: &Ui, rect: Rect, resp: &Response, main: bool) -> Option<(usize, usize)> {
        let g = self.grid()?;
        let (ow, oh, w, h, fx, fy) = (g.ow, g.oh, g.w, g.h, g.fx, g.fy);
        // the map goes as far as the CRS's area of use and every layer, not only the image
        let ext = self.map_extent(&g);
        // and as close as the finest visible layer's pixels allow (a coarser active layer held the zoom back)
        let finest = self.finest_layer(self.map.center[0] * fx, self.map.center[1] * fy) * self.zoom_factor();
        // the lens: Alt + wheel sizes it, Ctrl + wheel steps its date (views.rs: swipe_input), not the map's zoom
        let lens = main && self.swipe.as_ref().is_some_and(|s| s.lens);
        let m = &mut self.map;
        if main {
            m.canvas = [rect.width(), rect.height()];
            m.canvas_min = [rect.min.x, rect.min.y];
        }
        // the whole image with a margin, as the C++'s fitView (of the main map's canvas)
        let [cw, ch] = if m.canvas[0] > 0.0 { m.canvas } else { [rect.width(), rect.height()] };
        let fit = 0.98 * (f64::from(cw) / ow).min(f64::from(ch) / oh);
        if m.fit_pending || m.scale <= 0.0 {
            m.center = [ow / 2.0, oh / 2.0];
            m.scale = fit;
            m.target_scale = fit;
            m.anchor = None;
            m.fit_pending = false;
        }
        // up to MAX_ZOOM screen points per source pixel (the finest layer's); down to the whole extent (F: the image)
        let max_scale = MAX_ZOOM * ow / w * finest;
        let (ew, eh) = ((ext[2] - ext[0]).max(1e-9), (ext[3] - ext[1]).max(1e-9));
        let min_scale = (0.98 * (f64::from(cw) / ew).min(f64::from(ch) / eh)).min(fit);
        if resp.hovered() {
            // the wheel's own steps (in points), smoothed here as the C++ smooths them
            // macOS: a trackpad's two fingers (precise deltas, in points) pan, as the C++'s gestures do; a pinch
            // zooms; a mouse wheel zooms everywhere
            let trackpad_pans = cfg!(target_os = "macos");
            let (scroll, pinch, pan) = ui.input(|i| {
                let mut pan = egui::Vec2::ZERO;
                let scroll: f32 = i
                    .raw
                    .events
                    .iter()
                    .filter_map(|e| match e {
                        egui::Event::MouseWheel { unit, delta, modifiers, .. }
                            if !modifiers.ctrl && !modifiers.command && !(lens && modifiers.alt) =>
                        {
                            match unit {
                                egui::MouseWheelUnit::Point if trackpad_pans => {
                                    pan += *delta;
                                    None
                                }
                                egui::MouseWheelUnit::Point => Some(delta.y),
                                egui::MouseWheelUnit::Line => Some(delta.y * 50.0),
                                egui::MouseWheelUnit::Page => Some(delta.y * rect.height()),
                            }
                        }
                        _ => None,
                    })
                    .sum();
                // Ctrl + wheel zooms as a pinch does (egui's zoom_delta), but over the lens it steps the date: a
                // pinch alone zooms then
                let pinch = if lens {
                    i.raw.events.iter().map(|e| if let egui::Event::Zoom(z) = e { *z } else { 1.0 }).product()
                } else {
                    i.zoom_delta()
                };
                (scroll, pinch, pan)
            });
            if pan != egui::Vec2::ZERO {
                m.center[0] -= f64::from(pan.x) / m.scale;
                m.center[1] -= f64::from(pan.y) / m.scale;
                m.touched = true;
                m.anchor = None;
            }
            if scroll != 0.0 || pinch != 1.0 {
                let factor = 1.25f64.powf(f64::from(scroll) / 50.0) * f64::from(pinch);
                m.touched = true;
                // a zoom closer than the limit (carried from another layer made active, a finer layer hidden) is not
                // pulled back by zooming in, only by zooming out
                let top = max_scale.max(fit).max(if factor > 1.0 { m.target_scale } else { 0.0 });
                m.target_scale = (m.target_scale * factor).clamp(min_scale.min(max_scale), top);
                if let Some(p) = resp.hover_pos() {
                    m.anchor = Some((p - rect.center().to_vec2(), m.image_at(rect, p)));
                }
            }
        }
        if main {
            // the zoom's approach, once a frame (the anchor relative to the canvas' centre: any panel's wheel)
            let dt = f64::from(ui.input(|i| i.stable_dt)).min(0.1);
            if (m.target_scale / m.scale).ln().abs() > 1e-4 {
                let k = 1.0 - (-dt / ZOOM_TAU).exp();
                m.scale *= (m.target_scale / m.scale).powf(k);
                if let Some((sp, ip)) = m.anchor {
                    m.center = [ip[0] - f64::from(sp.x) / m.scale, ip[1] - f64::from(sp.y) / m.scale];
                }
                ui.ctx().request_repaint();
            } else if m.scale != m.target_scale {
                m.scale = m.target_scale;
                if m.scale <= min_scale * 1.0001 {
                    // zoomed out to the whole extent: it ends centred
                    m.center = [(ext[0] + ext[2]) / 2.0, (ext[1] + ext[3]) / 2.0];
                }
            }
        }
        // the swipe's divider takes the drag (no pan, pin or ROI), and the minimap a press or a drag on it
        if main && (self.swipe_input(ui, rect, resp) || self.minimap_input(ui, rect, resp)) {
            return None;
        }
        let m = &mut self.map;
        let src_at = |m: &MapView, p: Pos2| -> [f64; 2] {
            let [ix, iy] = m.image_at(rect, p);
            [ix * fx, iy * fy]
        };
        let shift = ui.input(|i| i.modifiers.shift);
        // R: a polygon's vertices or a freehand outline (no pan, no pin)
        let at_pointer = resp.interact_pointer_pos().or(resp.hover_pos()).map(|p| src_at(m, p));
        // (not on the map in a vector layer's CRS: the series' ROI and transect are off there)
        let in_view = self.map_view_mode();
        let drawing = !in_view
            && (self.transect_input(ui, resp, at_pointer)
                || self.polygon_input(ui, resp, at_pointer)
                || self.roi_edit_input(ui, resp, at_pointer));
        let poly_on = self.series.poly.on || drawing;
        // U: the ruler takes the clicks (a drag still pans), also on the map in a vector layer's CRS
        let measuring = self.measure_input(ui, resp, rect, at_pointer, drawing);
        let m = &mut self.map;
        // Shift + drag: an ROI rectangle (no pan, no pin)
        if !drawing
            && !in_view
            && resp.drag_started_by(egui::PointerButton::Primary)
            && shift
            && let Some(p) = resp.interact_pointer_pos()
        {
            let a = src_at(m, p);
            self.series.roi_drag = Some((a, a));
        }
        if let Some((a, _)) = self.series.roi_drag.filter(|_| resp.is_pointer_button_down_on() || resp.drag_stopped()) {
            if let Some(p) = resp.interact_pointer_pos() {
                self.series.roi_drag = Some((a, src_at(m, p)));
            }
            if resp.drag_stopped() || !resp.is_pointer_button_down_on() {
                let (a, b) = self.series.roi_drag.take().unwrap();
                if (b[0] - a[0]).abs() >= 1.0 && (b[1] - a[1]).abs() >= 1.0 {
                    let r = [
                        a[0].min(b[0]).floor() as i64,
                        a[1].min(b[1]).floor() as i64,
                        a[0].max(b[0]).ceil() as i64,
                        a[1].max(b[1]).ceil() as i64,
                    ];
                    self.set_roi_rect(r);
                }
            }
            ui.ctx().request_repaint();
        } else if (!drawing && resp.dragged_by(egui::PointerButton::Primary))
            || resp.dragged_by(egui::PointerButton::Middle)
        {
            let d = resp.drag_delta();
            m.touched |= d != egui::Vec2::ZERO;
            m.center[0] -= f64::from(d.x) / m.scale;
            m.center[1] -= f64::from(d.y) / m.scale;
            m.anchor = None;
        }
        let m = &mut self.map;
        // the centre stays on the extent
        m.center = [m.center[0].clamp(ext[0], ext[2]), m.center[1].clamp(ext[1], ext[3])];
        // the pixel under the cursor
        let pointer = resp.hover_pos().map(|p| src_at(m, p));
        let inside =
            pointer.filter(|[x, y]| *x >= 0.0 && *y >= 0.0 && *x < w && *y < h).map(|[x, y]| (x as usize, y as usize));
        let view = (m.center, m.scale);
        self.series.pointer_on_map |= inside.is_some();
        if inside.is_some() && (!self.opts.scripted() || self.shots_clip_on()) {
            self.set_hover(inside);
        }
        // a click drops a pin; the right button removes the one under the cursor; Delete the last one
        // the feature of a vector layer under the cursor; Alt + click on a polygon: it becomes the ROI, on a line:
        // the transect follows it
        let alt = ui.input(|i| i.modifiers.alt);
        if resp.hovered() {
            self.hover_vector = match pointer {
                Some([x, y]) if !self.vectors.is_empty() && !drawing => self.vector_feature_at(x, y, 6.0),
                _ => None,
            };
            self.vector_tooltip(resp);
        }
        if resp.clicked()
            && alt
            && let Some([x, y]) = pointer
        {
            if let Some((li, i)) = self.vector_feature_at(x, y, 6.0)
                && !self.feature_as_roi(li, i)
            {
                self.feature_as_transect(li, i);
            }
        } else if resp.clicked() && !shift && !poly_on && !measuring {
            // on a canvas (vector layers alone, or a vector layer's CRS): its pixels hold no series to pin
            if let Some((x, y)) = inside.filter(|_| !self.canvas_active()) {
                self.drop_pin(x, y);
            }
            // the web maps that answer GetFeatureInfo asked what is there (on the layer or beyond it)
            if let Some([x, y]) = pointer {
                self.web_info_at(x, y, ui.ctx());
            }
        }
        let mut open_menu = false;
        if resp.secondary_clicked()
            && let Some(p) = resp.interact_pointer_pos()
        {
            let mv = MapView { center: view.0, scale: view.1, ..Default::default() };
            let near = self
                .series
                .pins
                .iter()
                .map(|pin| {
                    (pin.id, mv.screen_of(rect, (pin.x as f64 + 0.5) / fx, (pin.y as f64 + 0.5) / fy).distance(p))
                })
                .filter(|(_, d)| *d < 12.0)
                .min_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((id, _)) = near {
                self.remove_pin(id);
            } else if !poly_on {
                // the menu opens (below) on the point clicked: the feature under it, if any, and Copy coordinate
                let at = src_at(&self.map, p);
                let inside_at = Some(at)
                    .filter(|[x, y]| *x >= 0.0 && *y >= 0.0 && *x < w && *y < h)
                    .map(|[x, y]| (x as usize, y as usize));
                self.nav.coord_click = Some(self.click_point(at, inside_at));
                if let Some([x, y]) = pointer
                    && let Some((li, i)) = self.vector_feature_at(x, y, 6.0)
                {
                    self.feature_menu = Some((self.vectors[li].id, i));
                } else {
                    self.feature_menu = None;
                }
                // nothing to offer (no georeference, off the layer): no menu
                let empty =
                    self.nav.coord_click.as_ref().is_none_or(|c| crate::coord_menu::coordinate_entries(c).is_empty());
                if empty && self.feature_menu.is_none() {
                    self.nav.coord_click = None;
                } else {
                    open_menu = true;
                }
            }
        }
        self.feature_menu_ui(resp, open_menu);
        if resp.hovered()
            && !poly_on
            && !measuring
            && !self.canvas_active()
            && ui.input(|i| i.key_pressed(egui::Key::Delete) || i.key_pressed(egui::Key::Backspace))
            && let Some(id) = self.series.pins.last().map(|p| p.id)
        {
            self.remove_pin(id);
        }
        inside
    }

    /// The right-click menu of a vector feature on a map canvas: it opens at the pointer when `open` and stays open
    /// across frames on the feature remembered in `feature_menu` (not the one under the cursor now).
    fn feature_menu_ui(&mut self, resp: &Response, open: bool) {
        if self.feature_menu.is_none() && self.nav.coord_click.is_none() {
            return;
        }
        // the feature the menu is of, if any (a click on empty map has only Copy coordinate)
        let feature = match self.feature_menu {
            Some((id, i)) => {
                let Some(li) = self.vector_index(id).filter(|&li| i < self.vectors[li].data.features.len()) else {
                    // the layer or the feature vanished
                    (self.feature_menu, self.nav.coord_click) = (None, None);
                    egui::Popup::close_id(&resp.ctx, egui::Popup::default_response_id(resp));
                    return;
                };
                Some((id, i, li))
            }
            None => None,
        };
        let popup_id = egui::Popup::default_response_id(resp);
        if !open && !egui::Popup::is_id_open(&resp.ctx, popup_id) {
            // another canvas' menu, or closed
            if !egui::Popup::is_any_open(&resp.ctx) {
                (self.feature_menu, self.nav.coord_click) = (None, None);
            }
            return;
        }
        let cmd = if open { Some(egui::SetOpenCommand::Bool(true)) } else { None };
        let head = feature.map(|(_, i, li)| {
            let v = &self.vectors[li];
            (v.name.clone(), v.data.features[i].fid, v.data.features[i].kind)
        });
        let entries = self.nav.coord_click.as_ref().map(crate::coord_menu::coordinate_entries).unwrap_or_default();
        let raster = !self.canvas_active();
        let shown = egui::Popup::menu(resp).open_memory(cmd).at_pointer_fixed().show(|ui| {
            if let (Some((id, i, li)), Some((name, fid, kind))) = (feature, head) {
                ui.weak(format!("{name}: feature {fid}"));
                ui.separator();
                if ui.button("Show in attribute table").clicked() {
                    self.show_feature_in_table(id, i);
                }
                if ui.button("Zoom to feature").clicked() {
                    self.zoom_to_feature(li, i);
                }
                if raster && kind == janus_geo::vectors::Kind::Area && ui.button("Use as ROI").clicked() {
                    self.feature_as_roi(li, i);
                }
                if raster && kind == janus_geo::vectors::Kind::Line && ui.button("Follow as transect").clicked() {
                    self.feature_as_transect(li, i);
                }
                if !entries.is_empty() {
                    ui.separator();
                }
            }
            crate::coord_menu::copy_section(ui, &entries);
        });
        if shown.is_none() {
            (self.feature_menu, self.nav.coord_click) = (None, None);
        }
    }

    /// Over a map canvas: the outline of the pixel under the cursor (when large enough), or a cross where the cursor
    /// is on another canvas; the pins; the ROI.
    pub(crate) fn map_marks(&self, painter: &egui::Painter, rect: Rect, inside: Option<(usize, usize)>, panel: u32) {
        let Some(g) = self.grid() else { return };
        let m = &self.map;
        let at = |x: f64, y: f64| m.screen_of(rect, x / g.fx, y / g.fy);
        self.draw_atlas_marks(painter, &at); // under the marks
        // vector layers alone: the canvas under them has no pixels to point at
        let raster = !self.canvas_active();
        if let Some((x, y)) = inside.filter(|_| raster)
            && m.scale * g.ow / g.w >= 6.0
        {
            let r = Rect::from_min_max(at(x as f64, y as f64), at(x as f64 + 1.0, y as f64 + 1.0));
            painter.rect_stroke(r, 0.0, Stroke::new(1.0, Color32::from_white_alpha(200)), egui::StrokeKind::Middle);
        }
        if inside.is_none()
            && raster
            && let Some(h) = &self.series.hover
        {
            // the cursor is over another canvas: a cross at the same place here
            let c = at(h.x as f64 + 0.5, h.y as f64 + 0.5);
            if rect.contains(c) && self.map.prev_pointer_panel.is_some_and(|p| p != panel) {
                for (col, w) in [(Color32::from_black_alpha(200), 3.0), (Color32::from_white_alpha(230), 1.0)] {
                    let s = Stroke::new(w, col);
                    painter.line_segment([c - vec2(9.0, 0.0), c - vec2(3.0, 0.0)], s);
                    painter.line_segment([c + vec2(3.0, 0.0), c + vec2(9.0, 0.0)], s);
                    painter.line_segment([c - vec2(0.0, 9.0), c - vec2(0.0, 3.0)], s);
                    painter.line_segment([c + vec2(0.0, 3.0), c + vec2(0.0, 9.0)], s);
                }
            }
        }
        // pins that look like another class (Classification > Samples): a red ring around them
        let suspects = (self.ml.open && self.ml.source == 3)
            .then(|| self.ml.check.current().map(|r| r.suspect_pins()))
            .flatten()
            .unwrap_or_default();
        for pin in &self.series.pins {
            // the neighbourhood its series is the mean of, once it is larger than the marker's centre
            if pin.window > 1
                && raster
                && let Some(s) = &self.session
            {
                let (x0, y0, w, h) = janus_session::window_rect(pin.x, pin.y, pin.window, s.info.width, s.info.height);
                let r = Rect::from_two_pos(at(x0 as f64, y0 as f64), at((x0 + w) as f64, (y0 + h) as f64));
                if r.width().max(r.height()) > 6.0 {
                    painter.rect_stroke(r, 0.0, Stroke::new(1.5, pin.color), egui::StrokeKind::Middle);
                }
            }
            // a dark ring and a white one: visible over any colormap
            let c = at(pin.x as f64 + 0.5, pin.y as f64 + 0.5);
            if suspects.contains(&pin.id) {
                painter.circle_stroke(c, 12.0, Stroke::new(2.5, crate::theme::error()));
            }
            painter.circle_stroke(c, 8.5, Stroke::new(3.0, Color32::from_black_alpha(220)));
            painter.circle_filled(c, 6.5, pin.color);
            painter.circle_stroke(c, 6.5, Stroke::new(1.5, Color32::WHITE));
            let galley = painter.layout_no_wrap(pin.id.to_string(), body_font(painter), pin.color);
            let tp = c + vec2(11.0, -18.0);
            painter.rect_filled(
                Rect::from_min_max(tp - vec2(3.0, 1.0), tp + galley.size() + vec2(3.0, 1.0)),
                3.0,
                Color32::from_black_alpha(190),
            );
            painter.galley(tp, galley, pin.color);
        }
        self.draw_vector_marks(painter, rect, &at); // under the pins and the ROI
        self.draw_validation_marks(painter, &at);
        self.draw_roi_marks(painter, rect, &at);
        self.draw_preview_mark(painter, &at);
        self.draw_transect_marks(painter, rect, &at);
        self.draw_measure_marks(painter, rect, &at);
    }

    /// A colour bar at the bottom left of a canvas: the colormap and its range's ends; returns its top (its name goes
    /// above it, at any font size).
    pub(crate) fn colour_bar(painter: &egui::Painter, rect: Rect, cmap: usize, lo: String, hi: String) -> f32 {
        let cm = &janus_gpu::colormaps::all()[cmap];
        // the ends' labels under the bar, inside the canvas at any font size; the bar as wide as they need
        let font = body_font(painter);
        let width = |s: &str| painter.layout_no_wrap(s.to_string(), font.clone(), Color32::WHITE).size();
        let (wl, wh) = (width(&lo), width(&hi));
        let line = wl.y.max(wh.y);
        let b0 = rect.left_bottom() + vec2(10.0, -(line + 24.0));
        let bar = Rect::from_min_size(b0, vec2(220f32.max(wl.x + wh.x + 16.0), 10.0));
        for i in 0..48 {
            let c = cm.sample((i as f32 + 0.5) / 48.0);
            let x0 = bar.min.x + bar.width() * i as f32 / 48.0;
            let x1 = bar.min.x + bar.width() * (i + 1) as f32 / 48.0;
            let r = Rect::from_min_max(Pos2::new(x0, bar.min.y), Pos2::new(x1, bar.max.y));
            painter.rect_filled(r, 0.0, Color32::from_rgb(c[0], c[1], c[2]));
        }
        painter.rect_stroke(bar, 0.0, Stroke::new(1.0, Color32::BLACK), egui::StrokeKind::Outside);
        State::shadowed(painter, b0 + vec2(0.0, 12.0), Align2::LEFT_TOP, &lo);
        State::shadowed(painter, bar.right_top() + vec2(0.0, 12.0), Align2::RIGHT_TOP, &hi);
        bar.min.y
    }

    /// Classes in their colours at the bottom left of `rect` (where a colour bar goes), a square and its name each,
    /// in rows as wide as the canvas allows; returns the top of the rows.
    pub(crate) fn class_swatches(painter: &egui::Painter, rect: Rect, items: &[(Color32, &str)]) -> f32 {
        let font = body_font(painter);
        let line = painter.layout_no_wrap("Ag".into(), font.clone(), Color32::WHITE).size().y.max(12.0);
        let (x0, right) = (rect.min.x + 10.0, rect.max.x - 10.0);
        // place each first (wrapping rows), then draw them from the bottom up
        let mut rows: Vec<Vec<(Color32, &str, f32, f32)>> = vec![vec![]];
        let mut x = x0;
        for &(c, name) in items {
            let w = line + 6.0 + painter.layout_no_wrap(name.to_string(), font.clone(), Color32::WHITE).size().x;
            if x > x0 && x + w > right {
                rows.push(vec![]);
                x = x0;
            }
            rows.last_mut().unwrap().push((c, name, x, w));
            x += w + 14.0;
        }
        let bottom = rect.max.y - 14.0;
        let step = line + 6.0;
        for (k, row) in rows.iter().enumerate() {
            let y = bottom - step * (rows.len() - k) as f32;
            for &(c, name, x, _) in row {
                let sq = Rect::from_min_size(Pos2::new(x, y + 1.0), vec2(line - 2.0, line - 2.0));
                painter.rect_filled(sq, 2.0, c);
                painter.rect_stroke(sq, 2.0, Stroke::new(1.0, Color32::BLACK), egui::StrokeKind::Outside);
                State::shadowed(painter, Pos2::new(x + line + 4.0, y), Align2::LEFT_TOP, name);
            }
        }
        bottom - step * rows.len() as f32
    }

    /// A label over the map, light over a shadow: readable over any image.
    pub(crate) fn shadowed(painter: &egui::Painter, at: Pos2, align: Align2, text: &str) {
        let font = body_font(painter);
        painter.text(at + vec2(1.0, 1.0), align, text, font.clone(), Color32::from_black_alpha(200));
        painter.text(at, align, text, font, Color32::from_gray(230));
    }

    /// A title at the top left of a canvas, over a shadow.
    pub(crate) fn canvas_title(painter: &egui::Painter, rect: Rect, title: &str) {
        let font = body_font(painter);
        painter.text(rect.min + vec2(11.0, 9.0), Align2::LEFT_TOP, title, font.clone(), Color32::from_black_alpha(200));
        painter.text(rect.min + vec2(10.0, 8.0), Align2::LEFT_TOP, title, font, Color32::WHITE);
    }

    /// A map target's egui texture, made or updated when the target is (re)made at `size`.
    pub(crate) fn target_texture(&mut self, slot: i32, size: [u32; 2]) -> Option<(egui::TextureId, bool)> {
        let gpu = self.gpu.as_mut()?;
        let made = gpu.ensure_target(slot, size);
        let known = self.map_textures.get(&slot).copied();
        if made || known.is_none() {
            let t = gpu.target(slot)?;
            let rs = &self.render_state;
            let mut r = rs.renderer.write();
            let id = match known {
                Some(id) => {
                    r.update_egui_texture_from_wgpu_texture(&rs.device, &t.view, wgpu::FilterMode::Nearest, id);
                    id
                }
                None => r.register_native_texture(&rs.device, &t.view, wgpu::FilterMode::Nearest),
            };
            self.map_textures.insert(slot, id);
            return Some((id, true));
        }
        known.map(|id| (id, false))
    }

    pub fn map_ui(&mut self, ui: &mut Ui) {
        if self.session.is_none() {
            let (rect, _) = ui.allocate_exact_size(ui.available_size(), Sense::hover());
            let msg = match (&self.opening, &self.error) {
                (Some(o), _) if o.inputs.len() == 1 => format!("Opening {}...", o.inputs[0]),
                (Some(o), _) => format!("Opening {} inputs...", o.inputs.len()),
                (_, Some(e)) => e.clone(),
                _ => "Open a time series: File > Open (Ctrl+O), drop files/a folder onto the window\nor call it from \
                      the command line: jn <folder | series.tif | files_*.tif>"
                    .to_string(),
            };
            let painter = ui.painter_at(rect);
            painter.text(rect.center(), Align2::CENTER_CENTER, msg, body_font(&painter), theme::weak_text());
            return;
        }
        // vector layers alone (on a canvas): no dates, no values; a single image: no dates to step through, so no
        // time bar (it comes with a series of two dates or more)
        let vectors_only = self.canvas_active();
        if !vectors_only {
            if self.session.as_ref().is_some_and(|s| s.info.t() > 1) {
                self.time_bar(ui);
            } else {
                self.display.playing = false;
            }
            self.swipe_bar(ui);
        }
        // the canvas (what is under the cursor goes to the status bar at the foot of the window)
        let avail = ui.available_size();
        let (rect, resp) = ui.allocate_exact_size(vec2(avail.x.max(64.0), avail.y.max(64.0)), Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        if resp.hovered() {
            self.map.pointer_panel = Some(0);
        }
        let inside = self.canvas_input(ui, rect, &resp, true);
        let Some(g) = self.grid() else { return };

        // every layer drawn into the map's target, at the screen's pixels, the detail tiles over the active one
        let ppp = ui.ctx().pixels_per_point();
        let size = [(rect.width() * ppp).round() as u32, (rect.height() * ppp).round() as u32];
        let Some((texture, remade)) = self.target_texture(0, size) else { return };
        if remade {
            self.map.dirty = true;
        }
        self.render_map(0, size, [rect.width(), rect.height()], ppp);
        let (ow, w) = (g.ow, g.w);
        painter.image(texture, rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
        self.draw_swipe(ui, &painter, rect, ppp);
        self.map_marks(&painter, rect, inside, 0);
        self.goto_mark(&painter, rect);
        self.draw_minimap(&painter, rect, ppp);
        self.measure_box(ui, rect, resp.id, true);
        let m = &self.map;
        let s = self.session.as_ref().unwrap();

        // the title (date and mode), a wait, the overview's progress, the colour bar
        let (zoom, detail_level) = (m.scale * ow / w, m.detail_level);
        let info = &s.info;
        let d = &self.display;
        let n = info.t();
        let composite = self.composite.as_ref().filter(|c| c.on);
        let emb = self.embedding_map_info();
        let title = match (composite, &emb) {
            _ if vectors_only => "Vector layers".to_string(),
            (_, Some(e)) => e.0.clone(),
            (Some(c), None) => c.title(info, d.t),
            // (no series shown, only results: the date is not theirs)
            (None, None) if !self.layers.iter().any(|l| l.visible) => String::new(),
            (None, None) => self.map_title(),
        };
        State::canvas_title(&painter, rect, &title);
        let font = body_font(&painter);
        let up = |t: usize| s.uploaded.get(t).copied().unwrap_or(false);
        let wait = if vectors_only {
            String::new()
        } else if let Some(e) = &emb {
            e.2.clone()
        } else if let Some(c) = composite {
            if !c.error.is_empty() {
                format!("RGB composite: {}", c.error)
            } else if c.ready(d.t, n) {
                String::new()
            } else {
                "Reading the RGB composite of this date...".into()
            }
        } else if d.mode.needs_stats() && s.stats.is_none() {
            "Computing statistics: waiting for the complete overview...".into()
        } else if d.mode == Mode::Diff && d.diff_ref_date(d.t, n).is_none() {
            "The first date has no previous date".into()
        } else if d.mode == Mode::Composite {
            let (t0, t1) = d.temporal_window(info, d.t);
            if (t0..=t1).all(up) { String::new() } else { "Loading the dates of the composite...".into() }
        } else if matches!(d.mode, Mode::Similarity | Mode::Phase) && !(0..n).all(up) {
            "Reading the dates...".into()
        } else if d.mode == Mode::Similarity && d.sim.values.is_empty() {
            match d.sim.kind {
                0 => "Hover over the map: every pixel's series against the cursor's".into(),
                1 => "Place a pin: every pixel's series against the pin's".into(),
                _ => "Draw an ROI (Shift + drag): every pixel's series against its mean".into(),
            }
        } else if crate::display::time_dependent(d.mode)
            && (!up(if d.mode == Mode::Rgb { d.rgb[0] } else { d.t })
                || (d.mode == Mode::Diff && !d.diff_ref_date(d.t, n).is_some_and(up)))
        {
            "Loading this date...".into()
        } else {
            String::new()
        };
        if !wait.is_empty() {
            painter.text(rect.center(), Align2::CENTER_CENTER, wait, font.clone(), Color32::from_gray(220));
        }
        // a bar for each layer still being read: the active one's, and the others' (a calculator's result is computed
        // as it is read: its layer is listed before its values are there)
        let mut bars_loading = Vec::new();
        let ov = &s.s.overview;
        if !ov.complete() && !vectors_only {
            let what = if ov.from_cache() { " (cache)" } else { "" };
            let verb = if crate::calculator::is_calc_result(info) { "Computing" } else { "Building overview" };
            let (f, done) = ov.progress();
            bars_loading.push((format!("{verb} {done}{what}"), f));
        }
        for (i, l) in self.layers.iter().enumerate() {
            let Some(o) = l.session.as_ref().filter(|_| i != self.active && !l.canvas).map(|s| &s.s.overview) else {
                continue;
            };
            if !o.complete() {
                let verb = if crate::calculator::is_calc_result(&o.info) { "Computing" } else { "Loading" };
                let name: String = l.name.chars().take(22).collect();
                let (f, done) = o.progress();
                bars_loading.push((format!("{verb} {name} {done}"), f));
            }
        }
        for (k, (label, f)) in bars_loading.iter().enumerate() {
            let w = 300.0_f32.min(rect.width() - 20.0);
            let p0 = rect.min + vec2(rect.width() - w - 10.0, 10.0 + 22.0 * k as f32);
            painter.rect_filled(Rect::from_min_size(p0, vec2(w, 18.0)), 3.0, Color32::from_black_alpha(160));
            painter.rect_filled(
                Rect::from_min_size(p0, vec2(w * f, 18.0)),
                3.0,
                Color32::from_rgba_unmultiplied(70, 130, 220, 220),
            );
            painter.text(p0 + vec2(6.0, 2.0), Align2::LEFT_TOP, label, font.clone(), Color32::WHITE);
        }
        self.draw_embedding_notes(&painter, rect);
        let mut bars = 0;
        // a hidden active layer: neither its colours nor its values are what the map shows
        let active_shown = self.layers.get(self.active).is_some_and(|l| l.visible);
        if let Some((_, bar, _)) = &emb {
            if let Some((cmap, lo, hi)) = bar {
                State::colour_bar(&painter, rect, *cmap, format_g(f64::from(*lo), 3), format_g(f64::from(*hi), 3));
                bars = 1;
            }
        } else if active_shown && d.mode == Mode::Phase && composite.is_none() && !vectors_only {
            // the months' wheel, the cursor's peak marked
            let mark = inside.and_then(|(x, y)| {
                let p = (y * ov.h / info.height).min(ov.h - 1) * ov.w + (x * ov.w / info.width).min(ov.w - 1);
                d.phase_at(s, &d.gpu_times(s), p).map(|h| h[0])
            });
            let centre = rect.left_bottom() + vec2(56.0, -56.0);
            crate::phase::wheel(&painter, centre, 38.0, body_font(&painter), Color32::from_gray(230), mark);
            bars = 2;
        } else if active_shown
            && d.mode != Mode::Rgb
            && composite.is_none()
            && !vectors_only
            && !(self.classes.on() && d.mode == Mode::Value)
        {
            // (classes are drawn in their colours, listed in the Display panel: no colour bar)
            let range = d.ranges[d.mode as usize];
            let (lo, hi) = (range_label(d.mode, range.lo, info), range_label(d.mode, range.hi, info));
            State::colour_bar(&painter, rect, d.cmap[d.mode as usize], lo, hi);
            bars = 1;
        }
        // the topmost visible result map's, with its name, above it (app.cpp)
        if let Some(r) = self.zeit.results.iter().rfind(|r| r.visible && r.place.aligned) {
            let up = vec2(0.0, -44.0 * bars as f32);
            let at = Rect::from_min_max(rect.min, rect.max + up);
            if r.classes.is_empty() {
                let (lo, hi) = (format_g(f64::from(r.lo), 4), format_g(f64::from(r.hi), 4));
                let top = State::colour_bar(&painter, at, r.cmap, lo, hi);
                State::shadowed(&painter, Pos2::new(at.min.x + 10.0, top - 4.0), Align2::LEFT_BOTTOM, &r.name);
            } else {
                // a map of classes (an agreement, a classification): its classes in their colours, as exported
                let keys: Vec<[u8; 4]> = janus_gpu::colormaps::all()[r.cmap].keys().collect();
                let items: Vec<(Color32, &str)> = r
                    .classes
                    .iter()
                    .enumerate()
                    .map(|(k, c)| {
                        let v = keys.get(k % keys.len().max(1)).copied().unwrap_or([128, 128, 128, 255]);
                        (Color32::from_rgb(v[0], v[1], v[2]), c.as_str())
                    })
                    .collect();
                let top = State::class_swatches(&painter, at, &items);
                State::shadowed(&painter, Pos2::new(at.min.x + 10.0, top - 4.0), Align2::LEFT_BOTTOM, &r.name);
            }
        }

        // the status bar: the zoom, its detail, the pixel, its coordinates and what the map shows there
        let mut zoom_text = format!("zoom {:.1}%", zoom * 100.0);
        zoom_text += &match detail_level {
            Some(l) => format!(" (detail 1:{})", 1u32 << l),
            None => format!(" (overview 1:{:.1}{})", ov.factor, if ov.averaged() { ", mean" } else { "" }),
        };
        let mut status = String::new();
        let mut pixel = None;
        let geo = inside.and_then(|(x, y)| info.pixel_to_geo(x as f64 + 0.5, y as f64 + 0.5));
        if vectors_only {
            // the canvas' pixels mean nothing: only where it is
        } else if let Some((x, y)) = inside {
            pixel = Some((x, y));
            let p = (y * ov.h / info.height).min(ov.h - 1) * ov.w + (x * ov.w / info.width).min(ov.w - 1);
            let hover = self.series.hover.as_ref().filter(|h| h.x == x && h.y == y && d.t < h.values.len());
            // the cursor's series is a neighbourhood's mean when chosen: said after its value
            let approx =
                |h: &crate::series::SeriesView| format!("{}{}", h.suffix(), if h.exact { "" } else { "(approx.)" });
            let g = |v: f64| format_g(v, 6);
            if !active_shown {
                // hidden: the maps over it say what is there
            } else if let Some(c) = composite {
                status += &c.status_at(info, x as f64 + 0.5, y as f64 + 0.5, d.t);
            } else if d.mode == Mode::Composite {
                let (t0, t1) = d.temporal_window(info, d.t);
                status += &format!("  |  composite {} (overview)", g(f64::from(d.composite_at(s, p, t0, t1))));
            } else if d.mode == Mode::Similarity {
                let v = d.similarity_at(s, p);
                if !v.is_nan() {
                    status += &format!("  |  similarity {} (overview)", format_g(f64::from(v), 3));
                }
            } else if d.mode == Mode::Phase {
                status += &match d.phase_at(s, &d.gpu_times(s), p) {
                    Some([peak, amp, mean]) => format!(
                        "  |  peaks ~{}, amplitude {}, mean {} (overview)",
                        crate::phase::date_of(peak),
                        format_g(f64::from(amp), 3),
                        format_g(f64::from(mean), 3)
                    ),
                    None => "  |  no season (too few dates round the year)".into(),
                };
            } else if let (true, Some(st)) = (d.mode.needs_stats(), &s.stats) {
                // the quantity shown (mean, trend...) at the overview pixel under the cursor
                let (a, b) = (st.s0[p], st.s1[p]);
                let v = match d.mode {
                    Mode::Mean if info.power_db() => d.power_mean_at(s, p),
                    Mode::Mean => a[0],
                    Mode::Std => a[1],
                    Mode::Slope => a[2],
                    Mode::Min => b[0],
                    Mode::Max => b[1],
                    Mode::Amplitude => b[1] - b[0],
                    Mode::R2 => b[2],
                    _ => b[3],
                };
                if d.mode == Mode::Anomaly {
                    if let Some(h) = hover {
                        // (a neighbourhood's mean against its own mean, not the pixel's)
                        let mean = if h.window > 1 { h.stats.mean as f32 } else { a[0] };
                        status += &format!("  |  anomaly {}{}", g(f64::from(h.values[d.t] - mean)), h.suffix());
                    }
                } else if d.mode == Mode::DropDate {
                    let at = st.s2[p];
                    let when = if at.is_nan() { "none".to_string() } else { info.layers[at as usize].label.clone() };
                    status += &format!("  |  largest drop {when} ({})", format_g(f64::from(b[3]), 4));
                } else {
                    let unit = if d.mode == Mode::Slope { if info.time_is_date { "/yr" } else { "/step" } } else { "" };
                    status += &format!("  |  {} {}{unit}", crate::display::mode_name(d.mode), g(f64::from(v)));
                }
            } else if let (Mode::Diff, Some(h)) = (d.mode, hover) {
                if let Some(r) = d.diff_ref_date(d.t, n) {
                    status += &format!("  |  difference {} {}", g(f64::from(h.values[d.t] - h.values[r])), approx(h));
                }
            } else if let Some(h) = hover {
                if self.classes.on() {
                    status += &format!("  |  class {} {}", self.classes.name_of(h.values[d.t]), approx(h));
                } else {
                    status += &format!("  |  value {} {}", g(f64::from(h.values[d.t])), approx(h));
                }
            }
        }
        self.basemap_note(&painter, rect);
        if let Some((x, y)) = inside {
            status += &self.embedding_status_at(x, y);
            if !vectors_only {
                status += &self.result_status_at(x, y);
            }
        }
        if let Some(v) = self.vector_status(ui.input(|i| i.modifiers.alt)) {
            status += &v;
        }
        self.status.map = crate::status::MapStatus { zoom: zoom_text, pixel, geo, value: status, frame: self.frame };
    }

    /// Every layer drawn into the GPU target `slot` (C++ renderMap): `size` pixels showing the main map's view on
    /// a canvas of `canvas` points at `ppp` pixels per point, the basemap under them, the detail tiles over the
    /// active one. The main map's target (slot 0) is drawn again only when what it shows changed; another slot
    /// (the self-test's) always.
    pub(crate) fn render_map(&mut self, slot: i32, size: [u32; 2], canvas: [f32; 2], ppp: f32) {
        let Some(g) = self.grid() else { return };
        let (ow, oh, fx, fy) = (g.ow, g.oh, g.fx, g.fy);
        let rect = Rect::from_min_size(Pos2::ZERO, vec2(canvas[0], canvas[1]));
        // the detail tiles of the view: the visible part in source pixels, at screen pixels per source pixel
        let (v0, v1) = (self.map.image_at(rect, rect.min), self.map.image_at(rect, rect.max));
        let view = ViewRect {
            x0: v0[0] * fx,
            y0: v0[1] * fy,
            x1: v1[0] * fx,
            y1: v1[1] * fy,
            scale: self.map.scale * f64::from(ppp) / fx,
        };
        // the layers not active seen in it, with their own detail
        let seen_layers = self.layers_seen(&view, (g.w, g.h));
        // each layer's date of its embeddings
        let emb_dates: Vec<usize> = (0..self.layers.len()).map(|i| self.layer_date(i)).collect();
        let vector_sig = self.vector_gpu_sig();
        let Some(gpu) = self.gpu.as_mut() else { return };
        let m = &mut self.map;
        let Some(s) = self.session.as_mut() else { return };
        let to_px = |m: &MapView, x0: f64, y0: f64, x1: f64, y1: f64| -> [f32; 4] {
            let (a, b) = (m.screen_of(rect, x0, y0), m.screen_of(rect, x1, y1));
            [(a.x - rect.min.x) * ppp, (a.y - rect.min.y) * ppp, (b.x - rect.min.x) * ppp, (b.y - rect.min.y) * ppp]
        };
        let mut params = self.display.layer_params(s);
        if self.classes.on() && params.mode == Mode::Value {
            params.class_lut = self.classes.lut.clone();
        }
        let cmap = self.display.cmap[params.mode as usize];
        let mode = params.mode;
        let t = self.display.t;
        let ready = self.display.ready(s, &params);
        let vsig = vector_sig;
        if slot == 0 {
            m.last_view = Some(view);
        }
        // an RGB composite reads its own detail
        let composite = self.composite.as_ref().is_some_and(|c| c.on);
        let detail = matches!(mode, Mode::Value | Mode::Diff) && !s.s.defer_random_reads() && !composite;
        let prefetch = self.display.playing.then(|| (t + 1) % s.info.t());
        let detail = detail && self.display.detail && (mode != Mode::Diff || ready);
        let mut level = None;
        if detail {
            level = s.tiles.update(s.s.fg(), t, &view, prefetch);
            if mode == Mode::Diff {
                s.tiles.update(s.s.fg(), params.layers[1] as usize, &view, None);
            }
        }
        let key = (
            mode,
            params.layers,
            params.range.map(f32::to_bits),
            cmap,
            to_px(m, 0.0, 0.0, ow, oh).map(f32::to_bits),
            s.tiles.gpu_tiles(),
            params.class_lut.as_ref().map(|l| std::sync::Arc::as_ptr(l) as usize),
            vsig,
        );
        if slot == 0 {
            m.detail_level = level;
            m.redrawn = false;
        }
        if slot != 0 || m.dirty || m.drawn.as_ref() != Some(&key) {
            let bg = m.export_bg.unwrap_or_else(theme::map_background);
            let mut f = gpu.begin_map(slot, size, bg);
            // the basemap under the layers, in map space (the active layer's source pixels)
            self.basemap.draw(gpu, &mut f, &view, bg, |q| to_px(m, q[0] / fx, q[1] / fy, q[2] / fx, q[3] / fy));
            let to_map = |q: [f64; 4]| to_px(m, q[0] / fx, q[1] / fy, q[2] / fx, q[3] / fy);
            // the vector layers and the runs' maps in the series' order (order.rs): each drawn before the first
            // series above it
            let vv = janus_gpu::VectorView {
                a: [m.scale * f64::from(ppp) / fx, m.scale * f64::from(ppp) / fy],
                centre: [m.center[0] * fx, m.center[1] * fy],
                t0: [f64::from(canvas[0] * ppp) / 2.0, f64::from(canvas[1] * ppp) / 2.0],
            };
            let margin = 8.0 / vv.a[0].abs().max(1e-12);
            let seen = [view.x0 - margin, view.y0 - margin, view.x1 + margin, view.y1 + margin];
            let (mut vi, mut ri) = (0, 0);
            let no_vectors = m.export_no_vectors;
            let (vectors, results) = (&self.vectors, &self.zeit.results);
            let (webs, mut wi) = (&mut self.web.maps, 0);
            let mut drawn_under = |gpu: &mut janus_gpu::Gpu, f: &mut janus_gpu::MapFrame, z: u64| loop {
                // a map from a server (web_layers.rs) before a vector layer or a run's map above it
                if let Some(w) = webs.get_mut(wi).filter(|w| {
                    w.z < z && vectors.get(vi).is_none_or(|v| w.z < v.z) && results.get(ri).is_none_or(|r| w.z < r.z)
                }) {
                    crate::web_layers::draw_web_map(gpu, f, w, &view, &to_map);
                    wi += 1;
                    continue;
                }
                let v = vectors.get(vi).filter(|v| v.z < z);
                match (v, results.get(ri).filter(|r| r.z < z)) {
                    (Some(v), r) if r.is_none_or(|r| v.z < r.z) => {
                        if let Some(g) =
                            v.gpu.ready.as_ref().filter(|_| v.visible && !no_vectors && v.gpu.draws(v.placed_for))
                        {
                            g.draw(gpu, f, &vv, seen, ppp, v.vstyle.spec.fill_alpha());
                        }
                        vi += 1;
                    }
                    (_, Some(r)) => {
                        crate::zeit::draw_result(gpu, f, r, &to_map);
                        ri += 1;
                    }
                    _ => break,
                }
            };
            // every layer, bottom to top; the active one with its detail
            for li in 0..self.layers.len() {
                let t_emb = emb_dates.get(li).copied();
                let l = &mut self.layers[li];
                drawn_under(gpu, &mut f, l.z);
                if !l.place.aligned {
                    continue;
                }
                if !l.visible {
                    continue;
                }
                // its blend mode for its own draws; the maps its runs made over it as they are
                f.blend = l.blend;
                if let (Some(e), Some(te)) = (l.emb.as_ref().filter(|e| e.drawn()), t_emb) {
                    e.draw(te, &l.place, l.opacity, gpu, &mut f, &to_map);
                    f.blend = janus_gpu::Blend::Normal;
                    continue;
                }
                if li != self.active {
                    State::draw_layer(
                        l,
                        gpu,
                        &mut f,
                        &to_map,
                        seen_layers.get(li).is_some_and(|&s| s).then_some(&view),
                    );
                    f.blend = janus_gpu::Blend::Normal;
                    continue;
                }
                let alpha = l.opacity;
                if let Some(c) = self.composite.as_mut().filter(|c| c.on) {
                    // three bands as RGB, in detail when zoomed in
                    State::draw_composite(c, gpu, &mut f, t, s.info.t(), alpha, |w| {
                        to_px(m, w[0] / fx, w[1] / fy, w[2] / fx, w[3] / fy)
                    });
                } else if let (true, Some(cube)) = (ready, &s.cube) {
                    let tiles: Vec<_> = if !detail {
                        Vec::new()
                    } else if mode == Mode::Diff {
                        s.tiles
                            .visible_pairs(t, params.layers[1] as usize, &view)
                            .into_iter()
                            .map(|(a, b)| (a, Some(b)))
                            .collect()
                    } else {
                        s.tiles.visible(t, &view).into_iter().map(|a| (a, None)).collect()
                    };
                    let place =
                        |x: f64, y: f64, sw: f64, sh: f64| to_px(m, x / fx, y / fy, (x + sw) / fx, (y + sh) / fy);
                    let full = to_px(m, 0.0, 0.0, ow, oh);
                    // the overview and the tiles over it are a stack: each place shows the finest, blended once
                    f.begin_stack();
                    gpu.draw_cube(&mut f, cube, full, &params, cmap, alpha);
                    for (tile, reference) in tiles {
                        params.tile2 = reference.map(|r| r.tex.clone());
                        gpu.draw_tile(
                            &mut f,
                            cube,
                            &tile.tex,
                            place(tile.x, tile.y, tile.sw, tile.sh),
                            &params,
                            cmap,
                            alpha,
                        );
                    }
                    f.end_stack();
                }
                f.blend = janus_gpu::Blend::Normal;
            }
            // the vector layers and the maps over the top series
            drawn_under(gpu, &mut f, u64::MAX);
            gpu.end_map(f);
            if slot == 0 {
                m.drawn = Some(key);
                m.dirty = false;
                m.redrawn = true;
            }
        }
    }
}

/// The interface's text size (the map's labels follow the font size setting, as in the C++).
pub(crate) fn body_font(painter: &egui::Painter) -> FontId {
    let size = painter.ctx().style_of(painter.ctx().theme()).text_styles[&egui::TextStyle::Body].size;
    FontId::proportional(size)
}

impl State {
    /// The time bar over the map: the date before and after (in the season), playback and its speed, the date.
    fn time_bar(&mut self, ui: &mut Ui) {
        let Some(s) = &self.session else { return };
        let info = s.info.clone();
        let n = info.t();
        let d = &mut self.display;
        let (mut step, mut set) = (0i64, None);
        if info.stack {
            // a stack of variables: its bands by name, one at a time (no playback: they are not a sequence)
            d.playing = false;
            ui.horizontal(|ui| {
                if ui.button("<").on_hover_text("The band before").clicked() {
                    step = -1;
                }
                let w = (ui.text_style_height(&egui::TextStyle::Body) * 18.0).min(ui.available_width() - 80.0);
                egui::ComboBox::from_id_salt("stack band").width(w).selected_text(&info.layers[d.t].label).show_ui(
                    ui,
                    |ui| {
                        for (t, l) in info.layers.iter().enumerate() {
                            if ui.selectable_label(t == d.t, format!("{}  {}", t + 1, l.label)).clicked() {
                                set = Some(t);
                            }
                        }
                    },
                );
                if ui.button(">").on_hover_text("The band after").clicked() {
                    step = 1;
                }
                ui.weak(format!("band {}/{n}", d.t + 1));
            });
            if step != 0 {
                let t = (d.t as i64 + step).clamp(0, n as i64 - 1) as usize;
                self.set_date(t);
            } else if let Some(t) = set {
                self.set_date(t);
            }
            return;
        }
        let mut slider_rect = None;
        ui.horizontal(|ui| {
            if ui.button("<").clicked() {
                step = -1;
            }
            if ui
                .add_sized(
                    [crate::fit::scaled(ui, 60.0), crate::fit::button_height(ui)],
                    egui::Button::new(if d.playing { "Pause" } else { "Play" }),
                )
                .clicked()
            {
                d.playing = !d.playing;
            }
            if ui.button(">").clicked() {
                step = 1;
            }
            let mut t = d.t;
            let label = info.layers[d.t].label.clone();
            // room for the date, the speed and the count after it, at the font's size
            let k = ui.text_style_height(&egui::TextStyle::Body) / 13.0;
            ui.spacing_mut().slider_width = (ui.available_width() - 330.0 * k).max(120.0);
            let slider = ui.add(egui::Slider::new(&mut t, 0..=n - 1).show_value(false));
            if slider.changed() {
                set = Some(t);
            }
            slider_rect = Some(slider.rect);
            ui.label(label);
            ui.spacing_mut().slider_width = 100.0 * k;
            let unit = if info.spectral { "bands/s" } else { "dates/s" };
            ui.add(
                egui::Slider::new(&mut d.fps, 0.5..=30.0)
                    .logarithmic(true)
                    .fixed_decimals(1)
                    .suffix(format!(" {unit}")),
            );
            ui.weak(format!("{}/{n}", d.t + 1));
        });
        if let Some(r) = slider_rect
            && n >= 2
            && let Some(t) = self.availability_strip(ui, r)
        {
            set = Some(t);
        }
        if step != 0 {
            self.step_date(step);
        }
        if let Some(t) = set {
            self.set_date(t);
        }
    }

    /// Under the time slider, each date's share of valid pixels in view (no cloud, no gap; of the overview) as a
    /// bar under its place on the slider, the date shown marked. Returns the date clicked.
    fn availability_strip(&mut self, ui: &mut Ui, slider: Rect) -> Option<usize> {
        let s = self.session.as_ref()?;
        let n = s.info.t();
        let view = crate::mosaic::visible_overview(self)?;
        let id = egui::Id::new("availability strip");
        let mut key = (s.s.overview.layers_done() as u64).wrapping_add(s.info.id.wrapping_mul(1_000_003));
        for v in view {
            key = key.wrapping_mul(31).wrapping_add((v * 2.0).round() as u64);
        }
        type Strip = (u64, Vec<f32>, std::time::Instant);
        let old = ui.data(|d| d.get_temp::<Strip>(id));
        let shares = match old {
            Some((k, v, _)) if k == key => v,
            Some((_, v, at)) if at.elapsed().as_millis() < 250 => {
                // the map moving: made again at most 4 times a second
                ui.ctx().request_repaint_after(std::time::Duration::from_millis(60));
                v
            }
            _ => {
                let v: Vec<f32> = (0..n).map(|t| crate::mosaic::valid_share(s, view, t, 3000)).collect();
                ui.data_mut(|d| d.insert_temp(id, (key, v.clone(), std::time::Instant::now())));
                v
            }
        };
        if shares.len() != n {
            return None;
        }
        let h = 9.0;
        let (row, resp) = ui.allocate_exact_size(vec2(ui.available_width(), h), egui::Sense::click());
        // the slider's track: its ends inset by the handle's radius (egui's)
        let inset = slider.height() / 2.5;
        let (x0, x1) = (slider.left() + inset, slider.right() - inset);
        let x_of = |t: usize| x0 + (x1 - x0) * t as f32 / (n - 1) as f32;
        let bar_w = ((x1 - x0) / n as f32 - 0.5).clamp(1.0, 6.0);
        let painter = ui.painter_at(row);
        let v = ui.visuals();
        painter.rect_filled(Rect::from_x_y_ranges(x0 - 1.0..=x1 + 1.0, row.y_range()), 1.0, v.extreme_bg_color);
        let (good, poor) = (v.text_color().gamma_multiply(0.55), theme::error().gamma_multiply(0.8));
        for (t, &f) in shares.iter().enumerate() {
            if f.is_nan() {
                continue;
            }
            let x = x_of(t);
            let top = row.bottom() - (h * f).max(1.0);
            let c = if f < 0.5 { poor } else { good };
            painter.rect_filled(
                Rect::from_min_max(pos2(x - bar_w / 2.0, top), pos2(x + bar_w / 2.0, row.bottom())),
                0.0,
                c,
            );
        }
        let xt = x_of(self.display.t.min(n - 1));
        painter.rect_filled(
            Rect::from_min_max(pos2(xt - 1.0, row.top()), pos2(xt + 1.0, row.bottom())),
            0.0,
            theme::accent(),
        );
        // the date under the pointer
        let near = |p: Pos2| (((p.x - x0) / (x1 - x0)).clamp(0.0, 1.0) * (n - 1) as f32).round() as usize;
        let hover = resp.hover_pos().filter(|p| p.x >= x0 - 3.0 && p.x <= x1 + 3.0).map(near);
        let clicked = resp.clicked();
        if let Some(t) = hover {
            let f = shares[t];
            let what = if f.is_nan() {
                "not read yet".to_string()
            } else {
                format!("{:.0} % of the visible area valid", f * 100.0)
            };
            resp.on_hover_text(format!(
                "{}: {what}
Click: go to this date. Analysis > Dates: every date at once.",
                s.info.layers[t].label
            ));
        }
        hover.filter(|_| clicked)
    }

    /// What the map shows (app.cpp, the map's title): the dates of the RGB or the difference, the composite's
    /// window, the date and the mode, or the mode over the dates (and the season).
    pub(crate) fn map_title(&self) -> String {
        let (Some(s), d) = (&self.session, &self.display) else { return String::new() };
        let info = &s.info;
        let label = |t: usize| info.layers[t.min(info.t() - 1)].label.as_str();
        match d.mode {
            Mode::Rgb => format!("RGB: {} / {} / {}", label(d.rgb[0]), label(d.rgb[1]), label(d.rgb[2])),
            Mode::Diff => {
                format!("{} - {}  |  Difference", label(d.t), d.diff_ref_date(d.t, info.t()).map_or("(none)", label))
            }
            Mode::Composite => d.temporal_text(info, d.t),
            Mode::Similarity => self.similarity_text(),
            m if crate::display::time_dependent(m) => {
                format!("{}  |  {}", label(d.t), crate::display::mode_name_of(m, info))
            }
            m => format!(
                "{}  |  {} {}{}",
                crate::display::mode_name(m),
                info.t(),
                info.steps_noun(),
                if d.season.active(info) { format!("  |  {}", d.season.text()) } else { String::new() }
            ),
        }
    }
}
