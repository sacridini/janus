//! `--selftest-ui` stages 440-446: Paste geometry (paste_ui.rs), on the series left open. A polygon in longitude and
//! latitude pasted as WKT becomes the ROI on the pixels it was made from, the same as GeoJSON gives the same ROI and
//! one undo takes it back; points become pins at their pixels (one off the image left out), taken back together by one
//! undo; a line becomes the transect; Add as layer makes a vector layer whose features read back; a text that is no
//! geometry gives a notice and no window. Everything is put back. Then 447.

use std::time::Instant;

use gdal::spatial_ref::{AxisMappingStrategy, CoordTransform, SpatialRef};
use janus_geo::plane;

use super::UiTest;
use crate::app::State;

/// What the stages share.
#[derive(Default)]
pub struct PasteTest {
    /// the pins (with their classes), the ROI, the transect and the view as they were
    pins: Vec<([usize; 2], String)>,
    roi: Option<([usize; 4], plane::Polygon)>,
    transect: Vec<[f64; 2]>,
    view: ([f64; 2], f64),
    /// pixels of the active layer: a rectangle's corners, the points, the line's ends
    square: [f64; 4],
    /// the ROI the WKT gave
    first: Option<([usize; 4], plane::Polygon)>,
    path: String,
    step: usize,
}

/// Longitude and latitude of pixels of the series, by a transformation of the test's own.
struct LonLat {
    info: std::sync::Arc<janus_cube::CubeInfo>,
    t: CoordTransform,
}

impl LonLat {
    fn new(info: std::sync::Arc<janus_cube::CubeInfo>) -> Result<LonLat, String> {
        let mut from = SpatialRef::from_wkt(&info.crs_wkt).map_err(|e| e.to_string())?;
        let mut to = SpatialRef::from_epsg(4326).map_err(|e| e.to_string())?;
        from.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);
        to.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);
        let t = CoordTransform::new(&from, &to).map_err(|e| e.to_string())?;
        Ok(LonLat { info, t })
    }

    fn at(&self, px: f64, py: f64) -> Result<(f64, f64), String> {
        let (x, y) = self.info.pixel_to_geo(px, py).ok_or("no georeferencing")?;
        let (mut xs, mut ys, mut zs) = ([x], [y], [0.0]);
        self.t.transform_coords(&mut xs, &mut ys, &mut zs).map_err(|e| e.to_string())?;
        Ok((xs[0], ys[0]))
    }

    /// The rectangle's ring, closed, as "lon lat" (WKT) or "[lon, lat]" (GeoJSON).
    fn ring(&self, r: [f64; 4], json: bool) -> Result<String, String> {
        let corners = [[r[0], r[1]], [r[2], r[1]], [r[2], r[3]], [r[0], r[3]], [r[0], r[1]]];
        let mut out = Vec::new();
        for c in corners {
            let (x, y) = self.at(c[0], c[1])?;
            out.push(if json { format!("[{x:.12}, {y:.12}]") } else { format!("{x:.12} {y:.12}") });
        }
        Ok(out.join(", "))
    }
}

fn paste(ctx: &egui::Context, text: String) {
    ctx.input_mut(|i| i.events.push(egui::Event::Paste(text)));
}

impl State {
    pub(super) fn test_paste(&mut self, st: &mut UiTest, t0: Instant, ctx: &egui::Context) -> Option<i32> {
        let stage = st.stage;
        let fail = |what: &str| {
            println!("FAIL (stage {stage}): {what}");
            Some(1)
        };
        let next = |st: &mut UiTest, done: &str| {
            println!("[{:5.1} s] {done}", t0.elapsed().as_secs_f64());
            st.stage += 1;
            st.since = Some(Instant::now());
        };
        ctx.request_repaint();
        let timed_out = st.since.is_some_and(|s| s.elapsed().as_secs() > 40);
        let Some(info) = self.session.as_ref().map(|s| s.info.clone()) else {
            return fail("a series should be open");
        };
        if !self.has_series() || self.map_view_mode() || info.crs_wkt.is_empty() || info.geo_transform.is_none() {
            return fail("the series should have a CRS");
        }
        let lonlat = match LonLat::new(info.clone()) {
            Ok(l) => l,
            Err(e) => return fail(&e),
        };
        let (w, h) = (info.width as f64, info.height as f64);
        // the window of a paste, its geometry placed
        macro_rules! pasted {
            () => {
                if !self.paste.open {
                    return fail("the pasted geometry should open the window");
                }
                self.paste_update();
                if let Err(e) = self.paste_placement() {
                    return fail(&e);
                }
                self.paste.open = false; // (as the buttons close it)
            };
        }
        match stage {
            440 => {
                let t = &mut st.paste;
                t.pins = self
                    .series
                    .pins
                    .iter()
                    .map(|p| ([p.x, p.y], self.ml.pin_classes.get(&p.id).cloned().unwrap_or_default()))
                    .collect();
                t.roi = self.series.roi_rect.map(|r| (r, self.series.roi_poly.clone()));
                t.transect = if self.transect.on { self.transect.pts.clone() } else { Vec::new() };
                t.view = (self.map.center, self.map.scale);
                t.square = [(w * 0.2).floor(), (h * 0.2).floor(), (w * 0.5).floor(), (h * 0.6).floor()];
                let ring = match lonlat.ring(t.square, false) {
                    Ok(r) => r,
                    Err(e) => return fail(&e),
                };
                self.clear_pins();
                self.clear_roi();
                self.clear_transect();
                self.clear_notices();
                self.record_undo();
                paste(ctx, format!("POLYGON (({ring}))"));
                next(st, "a polygon pasted as WKT");
            }
            441 => {
                pasted!();
                let placement = self.paste_placement().map(|p| p.on);
                if placement != Ok(Some(crate::paste_ui::On::Yes)) {
                    return fail(&format!("the polygon should be on the layer: {placement:?}"));
                }
                let a = self.paste_actions();
                if a.roi.is_err() || a.pins.is_ok() || a.transect.is_ok() || a.layer.is_err() {
                    return fail("a polygon: the ROI and a layer, not pins nor a transect");
                }
                if let Err(e) = self.paste_as_roi() {
                    return fail(&e);
                }
                let Some(rect) = self.series.roi_rect else { return fail("there should be an ROI") };
                let [x0, y0, x1, y1] = st.paste.square;
                let got = plane::mask(&self.series.roi_poly, 0.0, 0.0, w, h, info.width, info.height);
                let ring = vec![vec![x0, y0, x1, y0, x1, y1, x0, y1]];
                let want = plane::mask(&ring, 0.0, 0.0, w, h, info.width, info.height);
                let n = want.iter().filter(|&&m| m).count();
                let wrong = got.iter().zip(&want).filter(|(a, b)| a != b).count();
                println!("    ROI: box {rect:?}, {n} pixels, {wrong} not as written");
                if wrong != 0 || n == 0 {
                    return fail("the ROI should be the pixels the polygon was written from");
                }
                st.paste.first = Some((rect, self.series.roi_poly.clone()));
                next(st, "it is the ROI, on the pixels it was written from");
            }
            442 => {
                // (an undo is applied over a few frames)
                if st.paste.step == 0 {
                    self.undo(ctx);
                    st.paste.step = 1;
                    st.since = Some(Instant::now());
                    return None;
                }
                if self.undo.busy() {
                    return if timed_out { fail("the undo did not end") } else { None };
                }
                st.paste.step = 0;
                if self.series.roi_rect.is_some() {
                    return fail("one undo should take the pasted ROI back");
                }
                let ring = match lonlat.ring(st.paste.square, true) {
                    Ok(r) => r,
                    Err(e) => return fail(&e),
                };
                paste(
                    ctx,
                    format!(
                        "{{\"type\": \"Feature\", \"properties\": {{}}, \"geometry\": {{\"type\": \"Polygon\", \
                         \"coordinates\": [[{ring}]]}}}}"
                    ),
                );
                next(st, "undone; the same polygon pasted as GeoJSON");
            }
            443 => {
                pasted!();
                if let Err(e) = self.paste_as_roi() {
                    return fail(&e);
                }
                let got = self.series.roi_rect.map(|r| (r, self.series.roi_poly.clone()));
                if got != st.paste.first {
                    return fail("GeoJSON should give the same ROI as WKT");
                }
                self.clear_roi();
                self.record_undo();
                let [x0, y0, x1, y1] = st.paste.square;
                let mut pts = Vec::new();
                for (x, y) in [(x0, y0), (x1, y0), (x1, y1), (-w, -h)] {
                    match lonlat.at(x + 0.5, y + 0.5) {
                        Ok((lon, lat)) => pts.push(format!("({lon:.12} {lat:.12})")),
                        Err(e) => return fail(&e),
                    }
                }
                paste(ctx, format!("MULTIPOINT ({})", pts.join(", ")));
                next(st, "the same ROI; points pasted, one of them off the image");
            }
            444 if st.paste.step == 0 => {
                pasted!();
                let a = self.paste_actions();
                if a.pins.is_err() || a.roi.is_ok() {
                    return fail("points: pins, not the ROI");
                }
                if let Err(e) = self.paste_as_pins() {
                    return fail(&e);
                }
                let [x0, y0, x1, y1] = st.paste.square.map(|v| v as usize);
                let got: Vec<[usize; 2]> = self.series.pins.iter().map(|p| [p.x, p.y]).collect();
                if got != [[x0, y0], [x1, y0], [x1, y1]] {
                    return fail(&format!("pins at the three pixels on the image, got {got:?}"));
                }
                if !self.notice_titles().iter().any(|(t, _)| t == "Paste geometry") {
                    return fail("a notice should say that a point is off the image");
                }
                self.undo(ctx);
                st.paste.step = 1;
                st.since = Some(Instant::now());
            }
            444 => {
                if self.undo.busy() {
                    return if timed_out { fail("the undo did not end") } else { None };
                }
                st.paste.step = 0;
                if !self.series.pins.is_empty() {
                    return fail("one undo should take the pasted pins back together");
                }
                let [x0, y0, x1, y1] = st.paste.square;
                let (a, b) = match (lonlat.at(x0, y0), lonlat.at(x1, y1)) {
                    (Ok(a), Ok(b)) => (a, b),
                    _ => return fail("the line's ends"),
                };
                paste(ctx, format!("LINESTRING ({:.12} {:.12}, {:.12} {:.12})", a.0, a.1, b.0, b.1));
                next(st, "three pins, the point off the image left out, undone together; a line pasted");
            }
            445 => {
                pasted!();
                if self.paste_actions().transect.is_err() {
                    return fail("a line should make a transect");
                }
                if let Err(e) = self.paste_as_transect() {
                    return fail(&e);
                }
                let [x0, y0, x1, y1] = st.paste.square;
                let ends = self.transect.pts.first().zip(self.transect.pts.last());
                let worst =
                    ends.map_or(f64::MAX, |(a, b)| (a[0] - x0).hypot(a[1] - y0).max((b[0] - x1).hypot(b[1] - y1)));
                if !self.transect.on || worst > 0.01 {
                    return fail(&format!("the transect should go from corner to corner ({worst:.3} px off)"));
                }
                let ring = match lonlat.ring(st.paste.square, false) {
                    Ok(r) => r,
                    Err(e) => return fail(&e),
                };
                paste(ctx, format!("wkt_geom\tn\tname\nPolygon (({ring}))\t7\tplot\n"));
                st.paste.step = 0;
                next(st, "it is the transect; a row of QGIS's table pasted");
            }
            446 => match st.paste.step {
                0 => {
                    pasted!();
                    match self.paste_as_layer(ctx) {
                        Ok(p) => st.paste.path = p,
                        Err(e) => return fail(&e),
                    }
                    st.paste.step = 1;
                    st.since = Some(Instant::now());
                }
                1 => {
                    let layer = self.vectors.iter().position(|v| v.data.path == st.paste.path);
                    let Some(i) = layer.filter(|_| self.vector_loads.is_empty() && self.vectors_settled()) else {
                        return if timed_out { fail("the pasted layer did not open") } else { None };
                    };
                    let v = &self.vectors[i].data;
                    let values = janus_geo::vectors::attributes(v);
                    if v.areas != 1
                        || v.fields != ["n", "name"]
                        || values != Ok(vec![vec!["7".to_string(), "plot".to_string()]])
                    {
                        return fail(&format!("the layer's polygon and fields: {} {:?}", v.kind_text(), v.fields));
                    }
                    println!("    {}: {}, {}", self.vectors[i].name, v.kind_text(), v.crs_name);
                    self.remove_vector(i);
                    let _ = std::fs::remove_file(&st.paste.path);
                    self.clear_notices();
                    paste(ctx, "not a geometry at all".to_string());
                    st.paste.step = 2;
                }
                _ => {
                    if self.paste.open || !self.notice_titles().iter().any(|(t, _)| t == "Paste") {
                        return fail("other text: a notice, no window");
                    }
                    let t = std::mem::take(&mut st.paste);
                    self.clear_notices();
                    self.clear_pins();
                    let classes: Vec<String> = t.pins.iter().map(|p| p.1.clone()).collect();
                    let at: Vec<[usize; 2]> = t.pins.iter().map(|p| p.0).collect();
                    let list = self.ml.pin_class_list.clone();
                    let colors = self.ml.class_colors_of(&list);
                    self.restore_pins(&at, &classes, &list, &colors);
                    match t.roi {
                        Some((r, p)) => self.set_roi_shape(r.map(|v| v as i64), p),
                        None => self.clear_roi(),
                    }
                    self.clear_transect();
                    if !t.transect.is_empty() {
                        self.set_transect(t.transect);
                    }
                    self.map.set_view(t.view.0, t.view.1);
                    println!(
                        "[{:5.1} s] a layer with the polygon and its fields; other text only noticed",
                        t0.elapsed().as_secs_f64()
                    );
                    st.stage = 447; // Analysis > Cube's selection (447-449, ui_test_cube.rs), then 299
                    st.since = Some(Instant::now());
                }
            },
            _ => {}
        }
        None
    }
}
