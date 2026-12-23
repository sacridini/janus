//! The ruler: U measures on the map. Each click is a vertex (a drag still pans); the segment to the cursor is drawn
//! live, with the distance from the first vertex beside each one; from three vertices the polygon they close has its
//! area and perimeter too. The results sit in a box over the map, with a Copy button. Geodesic on the WGS 84
//! ellipsoid where the layer is georeferenced, in the layer's pixels where it is not. It needs no series (it works
//! on the map in a vector layer's CRS and over vector layers alone).

use egui::{Align2, Color32, Pos2, Rect, Response, Shape, Stroke, Ui, vec2};
use janus_geo::measure as geo;

use crate::app::State;
use crate::map::body_font;

/// The ruler's colour over the map.
const COLOR: Color32 = Color32::from_rgb(255, 196, 40);

/// What the ruler gives for the vertices clicked (and the cursor).
#[derive(Clone, Debug, PartialEq)]
pub struct Measurement {
    /// metres on the ellipsoid (true) or the layer's pixels (false)
    pub geodesic: bool,
    /// the distance along the line at each point, the first 0
    pub cum: Vec<f64>,
    /// the last segment's length
    pub segment: f64,
    /// the whole line's length
    pub total: f64,
    /// the closed polygon's perimeter and area (from three vertices)
    pub perimeter: Option<f64>,
    pub area: Option<f64>,
}

impl Measurement {
    /// `px`: the points in the layer's pixels; `geo`: the same points in longitude and latitude (None: the layer has
    /// no georeferencing: pixels); `ring`: the polygon they close is measured too.
    pub fn new(geo: Option<&[(f64, f64)]>, px: &[[f64; 2]], ring: bool) -> Self {
        let geo = geo.filter(|g| g.len() == px.len());
        let (cum, closed) = match geo {
            Some(g) => (geo::geodesic_cumulative(g), ring.then(|| geo::geodesic_ring(g))),
            None => (geo::planar_cumulative(px), ring.then(|| geo::planar_ring(px))),
        };
        let total = cum.last().copied().unwrap_or(0.0);
        let segment = match cum.len() {
            0 | 1 => 0.0,
            n => cum[n - 1] - cum[n - 2],
        };
        Measurement {
            geodesic: geo.is_some(),
            cum,
            segment,
            total,
            perimeter: closed.map(|c| c.0),
            area: closed.map(|c| c.1),
        }
    }

    /// A length in the units that fit it.
    pub fn distance_text(&self, v: f64) -> String {
        if self.geodesic { geo::format_distance(v) } else { geo::format_pixels(v) }
    }

    /// An area in the units that fit it.
    pub fn area_text(&self, v: f64) -> String {
        if self.geodesic { geo::format_area(v) } else { geo::format_pixels_area(v) }
    }

    /// The box's rows: what is measured and its value.
    pub fn rows(&self) -> Vec<(&'static str, String)> {
        let mut rows = vec![("Segment", self.distance_text(self.segment)), ("Total", self.distance_text(self.total))];
        if let Some(a) = self.area {
            rows.push(("Area", self.area_text(a)));
        }
        if let Some(p) = self.perimeter {
            rows.push(("Perimeter", self.distance_text(p)));
        }
        rows
    }

    /// What the box says about the units.
    pub fn units_note(&self) -> &'static str {
        if self.geodesic { "geodesic, WGS 84 ellipsoid" } else { "pixels (no georeferencing)" }
    }
}

/// The ruler's state.
#[derive(Default)]
pub struct MeasureDraft {
    /// U: measuring (clicks are vertices)
    pub on: bool,
    /// the vertices clicked, in the active layer's pixels
    pub vertices: Vec<[f64; 2]>,
    /// ended (double click, Enter): drawn until a click begins another
    pub done: bool,
    /// the cursor, in pixels, while it is over a canvas and the line is not ended
    live: Option<[f64; 2]>,
    live_on: Option<egui::Id>,
    /// the canvas the cursor was last over: it carries the results box
    panel: Option<egui::Id>,
    /// the layer the vertices belong to (cube id)
    cube: Option<u64>,
    /// the canvases seen while measuring (the self-test points at them)
    pub rects: Vec<(egui::Id, Rect)>,
    /// the points the result was made from, and the result
    key: Vec<[f64; 2]>,
    pub result: Option<Measurement>,
}

/// The vertices without the repeated ones: a double click is two clicks, and a click on the last vertex ends the
/// line. `k`: screen points per pixel; a vertex within a screen point of the one before is dropped.
pub fn dedupe_vertices(v: &[[f64; 2]], k: f64) -> Vec<[f64; 2]> {
    let mut out: Vec<[f64; 2]> = Vec::new();
    for &p in v {
        if out.last().is_none_or(|l| (p[0] - l[0]).hypot(p[1] - l[1]) * k > 1.0) {
            out.push(p);
        }
    }
    out
}

impl State {
    /// The ruler on or off. Turning it on stops what else takes the clicks (a transect, an ROI polygon or its
    /// vertices); the points of an earlier measurement are gone.
    pub fn set_measure(&mut self, on: bool) {
        let rects = std::mem::take(&mut self.measure.rects);
        self.measure = MeasureDraft { on, rects, ..Default::default() };
        if on {
            self.transect_draft.mode = false;
            self.transect_draft.vertices.clear();
            self.series.poly = Default::default();
            self.set_roi_edit(false);
        }
    }

    /// The points belong to the active layer's pixels: another layer (or the map in another CRS) starts again.
    fn measure_sync(&mut self) {
        let id = self.session.as_ref().map(|s| s.info.id);
        if self.measure.cube != id {
            let m = &mut self.measure;
            (m.vertices, m.done, m.live, m.live_on, m.key, m.result) =
                (Vec::new(), false, None, None, Vec::new(), None);
            m.cube = id;
        }
    }

    /// The points in longitude and latitude, by the path of the status bar's coordinates; None when the layer has no
    /// CRS or geotransform or a point cannot be taken there.
    fn measure_lon_lat(&mut self, px: &[[f64; 2]]) -> Option<Vec<(f64, f64)>> {
        let (g, has_crs) = self.session.as_ref().map(|s| (s.info.geo_transform, !s.info.crs_wkt.is_empty()))?;
        let g = g.filter(|_| has_crs)?;
        px.iter()
            .map(|p| self.status_lon_lat((g[0] + p[0] * g[1] + p[1] * g[2], g[3] + p[0] * g[4] + p[1] * g[5])))
            .collect()
    }

    /// The result for the vertices and the cursor, made again when they change.
    fn measure_refresh(&mut self) {
        let m = &self.measure;
        let clicked = m.vertices.len();
        let mut pts = m.vertices.clone();
        if let Some(l) = m.live.filter(|_| !m.done && clicked > 0) {
            pts.push(l);
        }
        if pts.len() < 2 {
            (self.measure.key, self.measure.result) = (Vec::new(), None);
            return;
        }
        if self.measure.key == pts && self.measure.result.is_some() {
            return;
        }
        let ll = self.measure_lon_lat(&pts);
        self.measure.result = Some(Measurement::new(ll.as_deref(), &pts, clicked >= 3));
        self.measure.key = pts;
    }

    /// Ends the line: its vertices without repeats; fewer than two and there is nothing to keep.
    pub fn finish_measure(&mut self) {
        let k = self.screen_per_px();
        let v = dedupe_vertices(&self.measure.vertices, k);
        let m = &mut self.measure;
        m.live = None;
        m.done = v.len() >= 2;
        m.vertices = if m.done { v } else { Vec::new() };
        self.measure_refresh();
    }

    /// U toggles the ruler; Esc leaves it; while it measures Enter ends the line and Backspace / Delete take the last
    /// vertex back. Another mode that takes the clicks (T, R) turned on stops it.
    pub(crate) fn measure_shortcuts(&mut self, ctx: &egui::Context) {
        use egui::Key;
        if self.measure.on && (self.transect_draft.mode || self.series.poly.on || self.roi_edit.on) {
            self.set_measure(false);
        }
        let toggle = self.kb_consume(ctx, crate::keybindings::Action::MeasureTool);
        let (enter, back, esc) = ctx.input(|i| {
            (
                i.key_pressed(Key::Enter),
                i.key_pressed(Key::Backspace) || i.key_pressed(Key::Delete),
                i.key_pressed(Key::Escape),
            )
        });
        if toggle {
            let on = !self.measure.on;
            self.set_measure(on);
        } else if esc && self.measure.on {
            self.set_measure(false);
        }
        if !self.measure.on {
            return;
        }
        self.measure_sync();
        if enter && !self.measure.done {
            self.finish_measure();
        }
        if back && !self.measure.vertices.is_empty() {
            self.measure.vertices.pop();
            self.measure.done = false;
            self.measure_refresh();
        }
    }

    /// On a map canvas while measuring: a click is a vertex (a double click, or one on the last vertex, ends the
    /// line; one after it begins another), the cursor is kept for the live segment. Returns whether the ruler is
    /// on (a click is not a pin's or a feature info's); `taken`: another tool has the pointer (a Ctrl + drag).
    pub(crate) fn measure_input(
        &mut self,
        ui: &Ui,
        resp: &Response,
        rect: Rect,
        p: Option<[f64; 2]>,
        taken: bool,
    ) -> bool {
        if !self.measure.on {
            return false;
        }
        self.measure_sync();
        let id = resp.id;
        match self.measure.rects.iter_mut().find(|r| r.0 == id) {
            Some(r) => r.1 = rect,
            None => self.measure.rects.push((id, rect)),
        }
        let (shift, alt, ctrl) = ui.input(|i| (i.modifiers.shift, i.modifiers.alt, i.modifiers.ctrl));
        let k = self.screen_per_px();
        if resp.hovered() {
            self.measure.panel = Some(id);
            if !taken && !ctrl {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
            }
            (self.measure.live, self.measure.live_on) = (p.filter(|_| !self.measure.done), Some(id));
        } else if self.measure.live_on == Some(id) {
            (self.measure.live, self.measure.live_on) = (None, None);
        }
        if resp.clicked()
            && !taken
            && !shift
            && !alt
            && !ctrl
            && let Some(p) = p
        {
            if self.measure.done {
                // a click after the end begins another measurement
                (self.measure.vertices, self.measure.done) = (Vec::new(), false);
            }
            let near_last = self.measure.vertices.last().is_some_and(|l| (p[0] - l[0]).hypot(p[1] - l[1]) * k <= 4.0);
            if !self.measure.vertices.is_empty() && (resp.double_clicked() || near_last) {
                self.finish_measure();
            } else {
                self.measure.vertices.push(p);
            }
        }
        self.measure_refresh();
        true
    }

    /// On a map canvas: the line, the polygon it closes, the distance at each vertex and the hint under the cursor.
    pub(crate) fn draw_measure_marks(&self, painter: &egui::Painter, rect: Rect, at: &dyn Fn(f64, f64) -> Pos2) {
        let d = &self.measure;
        if !d.on && d.vertices.is_empty() {
            return;
        }
        let hover = painter.ctx().pointer_hover_pos().filter(|p| rect.contains(*p));
        let mut pts = d.vertices.clone();
        if let Some(l) = d.live.filter(|_| !d.done && !d.vertices.is_empty()) {
            pts.push(l);
        }
        let s: Vec<Pos2> = pts.iter().map(|v| at(v[0], v[1])).collect();
        let dark = Color32::from_black_alpha(200);
        // the polygon: filled and closed (the closing edge dashed) from three vertices
        if d.vertices.len() >= 3 && s.len() >= 3 {
            let data: Vec<[f64; 2]> = s.iter().map(|p| [f64::from(p.x), f64::from(p.y)]).collect();
            let mut tris: Vec<u32> = Vec::new();
            earcut::Earcut::new().earcut(data.iter().copied(), &[], &mut tris);
            let fill = Color32::from_rgba_unmultiplied(COLOR.r(), COLOR.g(), COLOR.b(), 48);
            let vertices =
                s.iter().map(|&pos| egui::epaint::Vertex { pos, uv: egui::epaint::WHITE_UV, color: fill }).collect();
            painter.add(Shape::mesh(egui::Mesh { indices: tris, vertices, ..Default::default() }));
            let (a, b) = (*s.last().unwrap(), s[0]);
            let weak = Color32::from_rgba_unmultiplied(COLOR.r(), COLOR.g(), COLOR.b(), 150);
            painter.extend(Shape::dashed_line(&[a, b], Stroke::new(3.0, Color32::from_black_alpha(120)), 7.0, 5.0));
            painter.extend(Shape::dashed_line(&[a, b], Stroke::new(1.5, weak), 7.0, 5.0));
        }
        if s.len() >= 2 {
            painter.add(Shape::line(s.clone(), Stroke::new(4.0, dark)));
            painter.add(Shape::line(s.clone(), Stroke::new(2.0, COLOR)));
        }
        let res = d.result.as_ref();
        for (i, &c) in s.iter().enumerate() {
            painter.circle_filled(c, 4.0, COLOR);
            painter.circle_stroke(c, 4.0, Stroke::new(1.5, dark));
            // the distance along the line, beside each vertex after the first (the cursor's too)
            if i > 0
                && let Some(m) = res
                && let Some(&v) = m.cum.get(i)
            {
                State::shadowed(painter, c + vec2(8.0, -18.0), Align2::LEFT_TOP, &m.distance_text(v));
            }
        }
        if d.on
            && let Some(h) = hover
        {
            let hint: String = if d.vertices.is_empty() || d.done {
                let m_key = self.kb_label(crate::keybindings::Action::MeasureTool);
                if m_key.is_empty() {
                    "click: first point (drag pans); Esc: leave".to_string()
                } else {
                    format!("click: first point (drag pans); Esc or {m_key}: leave")
                }
            } else {
                "click: next point; double click / Enter: done; Backspace: undo; Esc: leave".to_string()
            };
            let p = h + vec2(16.0, 14.0);
            let font = body_font(painter);
            painter.text(p + vec2(1.0, 1.0), Align2::LEFT_TOP, &hint, font.clone(), dark);
            painter.text(p, Align2::LEFT_TOP, &hint, font, COLOR);
        }
    }

    /// The results box at the top left of the canvas the cursor was last over (the main map's before any): the
    /// segment, the total, the area and the perimeter, the units, and Copy.
    pub(crate) fn measure_box(&self, ui: &mut Ui, rect: Rect, id: egui::Id, main: bool) {
        let d = &self.measure;
        let mine = match d.panel {
            Some(p) => p == id,
            None => main,
        };
        let Some(m) = d.result.as_ref().filter(|_| d.on && mine) else { return };
        let area = Rect::from_min_size(rect.min + vec2(10.0, 34.0), vec2(280.0, 160.0));
        let mut child = ui.new_child(egui::UiBuilder::new().max_rect(area.intersect(rect)));
        egui::Frame::new().fill(Color32::from_black_alpha(190)).corner_radius(4.0).inner_margin(6.0).show(
            &mut child,
            |ui| {
                ui.set_max_width(260.0);
                egui::Grid::new(("measure box", id)).num_columns(2).spacing(vec2(10.0, 2.0)).show(ui, |ui| {
                    for (name, value) in m.rows() {
                        ui.label(egui::RichText::new(name).weak());
                        ui.label(egui::RichText::new(value).strong().color(COLOR));
                        ui.end_row();
                    }
                });
                ui.label(egui::RichText::new(m.units_note()).weak().small());
                if ui.small_button("Copy").on_hover_text("Copy these values as text").clicked() {
                    let text: Vec<String> = m.rows().into_iter().map(|(n, v)| format!("{n}: {v}")).collect();
                    ui.ctx().copy_text(format!("{}\n({})", text.join("\n"), m.units_note()));
                }
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_double_click_is_not_two_vertices() {
        let v = [[10.0, 10.0], [50.0, 10.0], [50.2, 10.1], [50.2, 40.0]];
        // 2 screen points per pixel: the third is 0.45 points from the second
        let d = dedupe_vertices(&v, 2.0);
        assert_eq!(d, vec![[10.0, 10.0], [50.0, 10.0], [50.2, 40.0]]);
        // zoomed in, they are apart
        assert_eq!(dedupe_vertices(&v, 20.0).len(), 4);
    }

    #[test]
    fn pixels_without_georeferencing() {
        let px = [[0.0, 0.0], [30.0, 0.0], [30.0, 40.0]];
        let m = Measurement::new(None, &px, true);
        assert!(!m.geodesic);
        assert_eq!(m.cum, vec![0.0, 30.0, 70.0]);
        assert_eq!((m.segment, m.total), (40.0, 70.0));
        assert!((m.area.unwrap() - 600.0).abs() < 1e-9 && (m.perimeter.unwrap() - 120.0).abs() < 1e-9);
        assert_eq!(m.rows()[2], ("Area", "600 px²".to_string()));
        assert_eq!(m.units_note(), "pixels (no georeferencing)");
        // two points: no polygon
        assert!(Measurement::new(None, &px[..2], false).area.is_none());
    }

    #[test]
    fn metres_on_the_ellipsoid() {
        let px = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]];
        let ll = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)];
        let m = Measurement::new(Some(&ll), &px, true);
        assert!(m.geodesic);
        assert!(m.total > 200_000.0 && m.area.unwrap() > 5.0e9);
        assert_eq!(m.rows().len(), 4);
        assert!(m.distance_text(m.segment).ends_with("km"));
        // points that do not match the pixels: pixels
        assert!(!Measurement::new(Some(&ll[..2]), &px, false).geodesic);
    }
}
