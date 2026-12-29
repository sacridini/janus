//! Paste geometry (Ctrl+V over the map, Edit > Paste geometry...): WKT, GeoJSON or QGIS's table as text, without a
//! file made first. A small window says what it is and where it lands, and what to do with it: the ROI, a vector
//! layer, pins or the transect (janus_geo::paste reads it).

use std::sync::Arc;

use janus_geo::paste::{self, Pasted};
use janus_geo::plane::{self, Polygon, Ring};
use janus_geo::vectors::{Kind, Placer, VectorData};

use crate::app::State;
use crate::theme;

/// Points that can be dropped as pins at once: more are better as a layer.
const MAX_PINS: usize = 50;
/// A longer text is shown by its start only, read-only (egui lays a field's whole text out at every frame).
const LONG_TEXT: usize = 20_000;
const SHOWN_OF_LONG: usize = 2_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Crs {
    Stated,
    LonLat,
    Layer,
    Epsg,
}

/// What the preview was made from: placing again only when one of them changes.
#[derive(Clone, PartialEq)]
struct Key {
    crs: Crs,
    epsg: String,
    swap: bool,
    /// the active layer and its grid; whether the map is on the series
    grid: (u64, u64, bool),
}

/// Where the geometry is on the active layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum On {
    Yes,
    Partly,
    No,
}

/// The geometry placed: its CRS and, over a georeferenced series, its pixels.
pub(crate) struct Placement {
    pub data: Arc<Pasted>,
    pub vectors: VectorData,
    /// per feature, the parts in the active layer's pixels (None: no series to place on)
    pub px: Option<Vec<Polygon>>,
    pub on: Option<On>,
    /// the box of the placed vertices
    pub bbox: Option<[f64; 4]>,
}

struct Preview {
    key: Key,
    result: Result<Placement, String>,
    /// said beside Swap: the other way lands on the layer
    swap_hint: bool,
}

#[derive(Default)]
pub struct PasteUi {
    pub open: bool,
    pub(crate) text: String,
    focus: bool,
    /// the user's choice of CRS (None: the rule's)
    pub(crate) crs: Option<Crs>,
    pub(crate) epsg: String,
    pub(crate) swap: bool,
    /// None: the text changed
    parsed: Option<Result<Arc<Pasted>, String>>,
    /// whether its coordinates fit longitude and latitude, as written and swapped (read once: a long geometry)
    lon_lat: [bool; 2],
    preview: Option<Preview>,
    status: String,
}

/// What an action can do: Ok, or why not (shown on hover of its button).
type Can = Result<(), String>;

/// Which of the four actions apply.
pub(crate) struct Actions {
    pub roi: Can,
    pub layer: Can,
    pub pins: Can,
    pub transect: Can,
}

/// A line's parts with each edge split (a curve once reprojected): plane::densify closes rings, a line is open.
fn densify_line(r: &Ring, max_len: f64) -> Ring {
    let mut out = Ring::new();
    for s in r.windows(4).step_by(2) {
        let k = (((s[2] - s[0]).hypot(s[3] - s[1]) / max_len).ceil() as i64).max(1);
        for i in 0..k {
            let f = i as f64 / k as f64;
            out.extend([s[0] + (s[2] - s[0]) * f, s[1] + (s[3] - s[1]) * f]);
        }
    }
    out.extend_from_slice(&r[r.len().saturating_sub(2)..]);
    out
}

/// Edges split before a transformation to another CRS, about 16 pieces along the longer side of the box.
fn densified(parts: &Polygon, kind: Kind) -> Polygon {
    let b = plane::bounds(parts).unwrap_or_default();
    let step = (b[2] - b[0]).max(b[3] - b[1]) / 16.0;
    if step.is_nan() || step <= 0.0 {
        return parts.clone();
    }
    match kind {
        Kind::Area => plane::densify(parts, step),
        Kind::Line => parts.iter().map(|r| densify_line(r, step)).collect(),
        _ => parts.clone(),
    }
}

impl State {
    /// The window, with `text` (empty: a field to paste into).
    pub(crate) fn open_paste(&mut self, text: String) {
        let epsg = std::mem::take(&mut self.paste.epsg);
        self.paste = PasteUi { open: true, text, focus: true, epsg, ..Default::default() };
    }

    /// Ctrl+V with no text field: a geometry opens the window, anything else is said in a notice.
    pub(crate) fn paste_event(&mut self, ctx: &egui::Context) {
        let text = ctx.input_mut(|i| {
            let k = i.events.iter().position(|e| matches!(e, egui::Event::Paste(_)))?;
            match i.events.remove(k) {
                egui::Event::Paste(t) => Some(t),
                _ => None,
            }
        });
        let Some(text) = text else { return };
        if paste::looks_like_geometry(&text) {
            self.open_paste(text);
        } else {
            self.notify("Paste", "The clipboard has no WKT or GeoJSON", false);
        }
    }

    /// The CRS taken: the user's choice, else the text's, else longitude and latitude when every coordinate fits, else
    /// the active layer's.
    pub(crate) fn paste_crs(&self, p: &Pasted) -> Crs {
        if let Some(c) = self.paste.crs {
            return c;
        }
        // (a series without a CRS takes no longitudes: its own coordinates)
        let bare = self.session.as_ref().is_some_and(|s| s.info.crs_wkt.is_empty());
        if p.crs.is_some() {
            Crs::Stated
        } else if self.paste.lon_lat[usize::from(self.paste.swap)] && !bare {
            Crs::LonLat
        } else if self.session.is_some() {
            Crs::Layer
        } else {
            Crs::Epsg
        }
    }

    fn paste_wkt(&self, p: &Pasted, crs: Crs) -> Result<String, String> {
        match crs {
            Crs::Stated => p.crs.clone().ok_or_else(|| "the text states no CRS".into()),
            Crs::LonLat => Ok(paste::wgs84_wkt()),
            Crs::Layer => {
                self.session.as_ref().map(|s| s.info.crs_wkt.clone()).ok_or_else(|| "no layer is active".into())
            }
            Crs::Epsg => {
                let t = self.paste.epsg.trim();
                let t = t.strip_prefix("EPSG:").or_else(|| t.strip_prefix("epsg:")).unwrap_or(t).trim();
                if t.is_empty() {
                    return Err("type an EPSG code".into());
                }
                t.parse().ok().and_then(paste::epsg_wkt).ok_or_else(|| format!("EPSG:{t} does not exist"))
            }
        }
    }

    /// The geometry in `data` (in the CRS `wkt`) on the active layer's pixels, when there is a series to place it on.
    fn paste_place(&self, data: Arc<Pasted>, wkt: &str) -> Result<Placement, String> {
        let vectors = data.vector_data(wkt);
        let mut out = Placement { data, vectors, px: None, on: None, bbox: None };
        let Some(info) = self.session.as_ref().map(|s| s.info.clone()) else { return Ok(out) };
        if !self.has_series() || self.map_view_mode() {
            return Ok(out);
        }
        let placer = Placer::to_pixels(&out.vectors, &info.crs_wkt, info.geo_transform)?;
        let mut lost = false;
        let px: Vec<Polygon> = out
            .vectors
            .features
            .iter()
            .map(|f| {
                let parts = if placer.reprojects() { densified(&f.parts, f.kind) } else { f.parts.clone() };
                let placed = placer.placed(&parts);
                lost |= placed.iter().map(Vec::len).sum::<usize>() < parts.iter().map(Vec::len).sum::<usize>();
                placed
            })
            .collect();
        let mut bbox: Option<[f64; 4]> = None;
        for p in &px {
            if let Some(b) = plane::bounds(p).filter(|b| b[0] <= b[2]) {
                let a = bbox.unwrap_or(b);
                bbox = Some([a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]);
            }
        }
        let (w, h) = (info.width as f64, info.height as f64);
        out.on = Some(match bbox {
            None => On::No,
            Some(b) if b[2] < 0.0 || b[3] < 0.0 || b[0] >= w || b[1] >= h => On::No,
            Some(b) if !lost && b[0] >= 0.0 && b[1] >= 0.0 && b[2] <= w && b[3] <= h => On::Yes,
            Some(_) => On::Partly,
        });
        out.px = Some(px);
        out.bbox = bbox;
        Ok(out)
    }

    /// Reads the text and places it, only when something it depends on changed.
    pub(crate) fn paste_update(&mut self) {
        if self.paste.parsed.is_none() {
            let parsed = paste::parse(&self.paste.text).map(Arc::new);
            if let Ok(p) = &parsed {
                self.paste.lon_lat = [p.in_lon_lat_range(false), p.in_lon_lat_range(true)];
            }
            self.paste.parsed = Some(parsed);
            self.paste.preview = None;
            self.paste.status.clear();
        }
        let Some(Ok(parsed)) = self.paste.parsed.clone() else { return };
        let crs = self.paste_crs(&parsed);
        let grid = (
            self.session.as_ref().map_or(0, |s| s.info.id),
            self.vector_place_key(),
            self.has_series() && !self.map_view_mode(),
        );
        let key = Key { crs, epsg: self.paste.epsg.clone(), swap: self.paste.swap, grid };
        if self.paste.preview.as_ref().is_some_and(|p| p.key == key) {
            return;
        }
        let data = if self.paste.swap { Arc::new(parsed.swapped()) } else { parsed };
        let wkt = self.paste_wkt(&data, crs);
        let result = wkt.clone().and_then(|w| self.paste_place(data.clone(), &w));
        // off the layer as it is, on it the other way round: said, not done
        let off = match &result {
            Ok(p) => p.on == Some(On::No),
            Err(_) => false,
        };
        let swap_hint = off
            && wkt.ok().is_some_and(|w| {
                let other = Arc::new(data.swapped());
                self.paste_place(other, &w).is_ok_and(|p| p.on.is_some_and(|o| o != On::No))
            });
        self.paste.preview = Some(Preview { key, result, swap_hint });
    }

    /// The preview's placement, or why there is none.
    pub(crate) fn paste_placement(&self) -> Result<&Placement, String> {
        match (&self.paste.parsed, &self.paste.preview) {
            (Some(Err(e)), _) => Err(e.clone()),
            (_, Some(p)) => p.result.as_ref().map_err(String::clone),
            _ => Err("nothing pasted".into()),
        }
    }

    pub(crate) fn paste_actions(&self) -> Actions {
        let p = match self.paste_placement() {
            Ok(p) => p,
            Err(e) => {
                return Actions { roi: Err(e.clone()), layer: Err(e.clone()), pins: Err(e.clone()), transect: Err(e) };
            }
        };
        // what needs a series on the map
        let series: Can = if !self.has_series() {
            Err("open a series first".into())
        } else if self.map_view_mode() {
            Err("the map is in a vector layer's CRS".into())
        } else if p.px.is_none() {
            Err("open a series first".into())
        } else {
            Ok(())
        };
        let v = &p.vectors;
        let (points, lines, areas) = (v.points, v.lines, v.areas);
        let roi = series.clone().and_then(|()| {
            if areas > 0 && points == 0 && lines == 0 { Ok(()) } else { Err("only polygons can be the ROI".into()) }
        });
        let pins = series.clone().and_then(|()| {
            if !(points > 0 && lines == 0 && areas == 0) {
                Err("only points can be pins".into())
            } else if v.features.iter().map(|f| f.parts.len()).sum::<usize>() > MAX_PINS {
                Err(format!("more than {MAX_PINS} points: add them as a layer"))
            } else if self.paste_pin_pixels(p).0.is_empty() {
                Err("no point is on the layer".into())
            } else {
                Ok(())
            }
        });
        let transect = series.and_then(|()| {
            if lines == 1 && points == 0 && areas == 0 { Ok(()) } else { Err("one line makes a transect".into()) }
        });
        Actions { roi, layer: Ok(()), pins, transect }
    }

    /// The pixels of the points on the image, and how many are off it.
    fn paste_pin_pixels(&self, p: &Placement) -> (Vec<[usize; 2]>, usize) {
        let (Some(px), Some(s)) = (&p.px, &self.session) else { return (Vec::new(), 0) };
        let (w, h) = (s.info.width as f64, s.info.height as f64);
        let (mut on, mut off) = (Vec::new(), 0);
        for (f, parts) in p.vectors.features.iter().zip(px).filter(|(f, _)| f.kind == Kind::Point) {
            // a point the transformation lost has no coordinates
            off += f.parts.len() - parts.iter().filter(|r| r.len() >= 2).count();
            for r in parts.iter().filter(|r| r.len() >= 2) {
                if (0.0..w).contains(&r[0]) && (0.0..h).contains(&r[1]) {
                    on.push([r[0] as usize, r[1] as usize]);
                } else {
                    off += 1;
                }
            }
        }
        (on, off)
    }

    /// The polygons as the ROI (several united).
    pub(crate) fn paste_as_roi(&mut self) -> Result<(), String> {
        let p = self.paste_placement()?;
        let info = self.session.as_ref().map(|s| s.info.clone()).ok_or("open a series first")?;
        let rings = p.data.union_rings()?;
        let placer = Placer::to_pixels(&p.vectors, &info.crs_wkt, info.geo_transform)?;
        let rings = if placer.reprojects() { densified(&rings, Kind::Area) } else { rings };
        let mut poly = placer.placed(&rings);
        poly.retain(|r| r.len() >= 6);
        let bbox = p.bbox;
        if !self.set_roi_polygon(poly) {
            return Err("it covers no pixel of the layer".into());
        }
        self.paste_show(bbox);
        Ok(())
    }

    /// The points on the image as pins.
    pub(crate) fn paste_as_pins(&mut self) -> Result<(), String> {
        let p = self.paste_placement()?;
        let (on, off) = self.paste_pin_pixels(p);
        let bbox = p.bbox;
        for [x, y] in on {
            self.drop_pin(x, y);
        }
        if off > 0 {
            let what = if off == 1 { "point is" } else { "points are" };
            self.notify("Paste geometry", &format!("{off} {what} off the layer"), false);
        }
        self.paste_show(bbox);
        Ok(())
    }

    /// The line as the transect.
    pub(crate) fn paste_as_transect(&mut self) -> Result<(), String> {
        let p = self.paste_placement()?;
        let k = p.vectors.features.iter().position(|f| f.kind == Kind::Line).ok_or("there is no line")?;
        let parts = p.px.as_ref().ok_or("open a series first")?[k].clone();
        let bbox = p.bbox;
        if !self.transect_from_parts(&parts) {
            return Err("the line does not cross the layer".into());
        }
        self.paste_show(bbox);
        Ok(())
    }

    /// Everything written to a GeoPackage in the data folder and opened as a vector layer; its path.
    pub(crate) fn paste_as_layer(&mut self, ctx: &egui::Context) -> Result<String, String> {
        let p = self.paste_placement()?;
        let dir = crate::settings::app_data_dir().join("pasted");
        std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
        let stamp = crate::zeit::timestamp().replace('-', "_");
        let mut path = dir.join(format!("pasted_{stamp}.gpkg"));
        let mut n = 1;
        while path.exists() {
            n += 1;
            path = dir.join(format!("pasted_{stamp}_{n}.gpkg"));
        }
        let path = path.to_string_lossy().into_owned();
        paste::write(&path, &p.data, &p.vectors.crs_wkt)?;
        let bbox = p.bbox;
        self.add_vector_files(vec![path.clone()], ctx);
        self.paste_show(bbox);
        Ok(path)
    }

    /// The map moved to a box of the active layer's pixels that is not wholly in view.
    fn paste_show(&mut self, bbox: Option<[f64; 4]>) {
        let (Some(b), Some(g)) = (bbox, self.grid()) else { return };
        if !self.has_series() || self.map_view_mode() {
            return;
        }
        let k = self.zoom_factor();
        let m = &mut self.map;
        let c = [f64::from(m.canvas[0]), f64::from(m.canvas[1])];
        if c[0] <= 0.0 || c[1] <= 0.0 || m.scale <= 0.0 {
            return;
        }
        // in overview pixels
        let (x0, y0, x1, y1) = (b[0] / g.fx, b[1] / g.fy, b[2] / g.fx, b[3] / g.fy);
        let (hw, hh) = (c[0] / 2.0 / m.scale, c[1] / 2.0 / m.scale);
        if x0 >= m.center[0] - hw && x1 <= m.center[0] + hw && y0 >= m.center[1] - hh && y1 <= m.center[1] + hh {
            return;
        }
        let fit = 0.8 * (c[0] / (x1 - x0).max(1.0 / k)).min(c[1] / (y1 - y0).max(1.0 / k));
        let scale = m.scale.min(fit).max(1e-9);
        m.set_view([(x0 + x1) / 2.0, (y0 + y1) / 2.0], scale);
        m.touched = true;
    }

    /// Paste geometry's window.
    pub(crate) fn paste_window(&mut self, ctx: &egui::Context) {
        if !self.paste.open {
            return;
        }
        self.paste_update();
        let mut open = true;
        let mut esc = false;
        let (mut roi, mut layer, mut pins, mut transect) = (false, false, false, false);
        crate::panels::fitted_window("Paste geometry", ctx, 460.0).open(&mut open).collapsible(false).show(ctx, |ui| {
            crate::panels::fitted_body(ui, |ui| {
                esc = ui.input(|i| i.key_pressed(egui::Key::Escape));
                self.paste_text_ui(ui);
                self.paste_crs_ui(ui);
                self.paste_summary_ui(ui);
                if !self.paste.status.is_empty() {
                    ui.colored_label(theme::warning(), &self.paste.status);
                }
                ui.add_space(6.0);
                let a = self.paste_actions();
                // the coloured button: the first that applies, in this order
                let primary = [&a.roi, &a.pins, &a.transect, &a.layer].iter().position(|c| c.is_ok());
                ui.horizontal_wrapped(|ui| {
                    let button = |ui: &mut egui::Ui, k: usize, label: &str, can: &Can| {
                        let b =
                            if primary == Some(k) { theme::primary_button(label) } else { egui::Button::new(label) };
                        let r = ui.add_enabled(can.is_ok(), b);
                        match can {
                            Ok(()) => r.clicked(),
                            Err(why) => {
                                r.on_disabled_hover_text(why);
                                false
                            }
                        }
                    };
                    roi = button(ui, 0, "Use as ROI", &a.roi);
                    layer = button(ui, 3, "Add as layer", &a.layer);
                    pins = button(ui, 1, "Drop pins", &a.pins);
                    transect = button(ui, 2, "Use as transect", &a.transect);
                });
            })
        });
        let done = if roi {
            Some(self.paste_as_roi())
        } else if pins {
            Some(self.paste_as_pins())
        } else if transect {
            Some(self.paste_as_transect())
        } else if layer {
            Some(self.paste_as_layer(ctx).map(|_| ()))
        } else {
            None
        };
        match done {
            Some(Ok(())) => open = false,
            Some(Err(e)) => self.paste.status = e,
            None => {}
        }
        if esc {
            open = false;
        }
        self.paste.open = open && self.paste.open;
        if !self.paste.open {
            // the text and its geometry not kept
            self.paste.text = String::new();
            self.paste.parsed = None;
            self.paste.preview = None;
        }
    }

    fn paste_text_ui(&mut self, ui: &mut egui::Ui) {
        let rows = 6.0 * ui.text_style_height(&egui::TextStyle::Body) + 2.0 * ui.spacing().button_padding.y;
        if self.paste.text.len() > LONG_TEXT {
            let end = (0..=SHOWN_OF_LONG).rev().find(|&i| self.paste.text.is_char_boundary(i)).unwrap_or(0);
            egui::ScrollArea::vertical().id_salt("paste text").auto_shrink([false, true]).max_height(rows).show(
                ui,
                |ui| {
                    let mut start = &self.paste.text[..end];
                    ui.add(egui::TextEdit::multiline(&mut start).desired_rows(6).desired_width(f32::INFINITY));
                },
            );
            ui.horizontal(|ui| {
                ui.weak(format!("Only the start of {} KB is shown.", self.paste.text.len() / 1024));
                if ui.button("Clear").clicked() {
                    self.paste.text.clear();
                    self.paste.parsed = None;
                    self.paste.focus = true;
                }
            });
            return;
        }
        egui::ScrollArea::vertical().id_salt("paste text").auto_shrink([false, true]).max_height(rows).show(ui, |ui| {
            let r = ui.add(
                egui::TextEdit::multiline(&mut self.paste.text)
                    .hint_text("Paste WKT or GeoJSON here")
                    .desired_rows(6)
                    .desired_width(f32::INFINITY),
            );
            if std::mem::take(&mut self.paste.focus) {
                r.request_focus();
            }
            if r.changed() {
                self.paste.parsed = None;
            }
        });
    }

    fn paste_crs_ui(&mut self, ui: &mut egui::Ui) {
        // (the text may just have changed)
        self.paste_update();
        let Some(Ok(parsed)) = self.paste.parsed.clone() else { return };
        let crs = self.paste_crs(&parsed);
        let mut choices = Vec::new();
        if let Some(w) = &parsed.crs {
            choices.push((Crs::Stated, format!("Stated in the text ({})", paste::crs_label(w))));
        }
        choices.push((Crs::LonLat, "Longitude, latitude (WGS 84)".to_string()));
        if self.session.is_some() {
            let name = self.layers.get(self.active).map_or("", |l| l.name.as_str());
            choices.push((Crs::Layer, format!("The active layer's ({name})")));
        }
        choices.push((Crs::Epsg, "EPSG code".to_string()));
        let shown = choices.iter().find(|c| c.0 == crs).map_or(String::new(), |c| c.1.clone());
        ui.horizontal(|ui| {
            ui.label("CRS");
            let width = ui.available_width();
            egui::ComboBox::from_id_salt("paste crs").selected_text(shown).width(width).truncate().show_ui(ui, |ui| {
                for (c, label) in &choices {
                    if ui.selectable_label(*c == crs, label).clicked() {
                        self.paste.crs = Some(*c);
                    }
                }
            });
        });
        if crs == Crs::Epsg {
            ui.horizontal(|ui| {
                ui.label("EPSG:");
                let w = crate::fit::scaled(ui, 90.0);
                ui.add(egui::TextEdit::singleline(&mut self.paste.epsg).hint_text("32723").desired_width(w));
            });
        }
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut self.paste.swap, "Swap x and y")
                .on_hover_text("For text written as latitude, longitude: x is east, y north");
            if self.paste.preview.as_ref().is_some_and(|p| p.swap_hint) {
                let how = if self.paste.swap { "unchecked" } else { "swapped" };
                ui.colored_label(theme::warning(), format!("{how}, it lands on the layer"));
            }
        });
    }

    /// One line: what it is and where it lands, or what is wrong.
    fn paste_summary_ui(&mut self, ui: &mut egui::Ui) {
        // (the CRS or Swap may just have changed)
        self.paste_update();
        if self.paste.text.trim().is_empty() {
            ui.weak("Points, lines and polygons: WKT, GeoJSON, or rows copied from QGIS.");
            return;
        }
        match self.paste_placement() {
            Ok(p) => {
                let n = p.vectors.vertices;
                let vertices = if n == 1 { "vertex" } else { "vertices" };
                let on = match p.on {
                    Some(On::Yes) => ", on the layer",
                    Some(On::Partly) => ", partly off the layer",
                    Some(On::No) => ", off the layer",
                    None => "",
                };
                ui.weak(format!("{}, {n} {vertices}{on}", p.vectors.kind_text()));
            }
            Err(e) => {
                ui.colored_label(theme::warning(), e);
            }
        }
    }

    /// The window's button in the menus and the palette: empty, its field focused.
    pub(crate) fn paste_menu_item(&mut self, ui: &mut egui::Ui) {
        let keys = if cfg!(target_os = "macos") { "Cmd+V" } else { "Ctrl+V" };
        if ui
            .add(egui::Button::new("Paste geometry...").shortcut_text(keys))
            .on_hover_text("WKT or GeoJSON as the ROI, a vector layer, pins or the transect")
            .clicked()
        {
            ui.close();
            self.open_paste(String::new());
        }
    }
}
