//! A vector layer's style by attribute (its menu's Style...): one colour (as before), a colour per distinct value of a
//! column (Categorized) or a numeric column cut in classes with a colormap (Graduated). The classes themselves
//! (sorting, bounds, the Other bucket) are janus_geo::vector_style's; here: the column read on a thread when asked
//! (as the labels' is), the classes' colours, each feature's colour (given to the GPU like any per-feature colour),
//! the window that edits it, the legend in Layers and what a project and a saved style keep.
//!
//! Precedence: the colours a tool sets per feature (`VectorLayer::colors`: the validation sample, the folds, a
//! model's classes) are drawn instead of the style; else the style's; else the layer's colour. The style's colours
//! take the layer's colour's alpha.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError, channel};

use egui::{Color32, Ui, vec2};
use janus_geo::vector_style::{self as vs, Classes, Key, MAX_LISTED, Method};
use janus_geo::vectors::VectorData;
use janus_gpu::colormaps;
use serde::{Deserialize, Serialize};

use crate::app::State;
use crate::colormap_picker::{self, Offer};

/// Classes of a graduated style, at least and at most.
pub const MIN_CLASSES: usize = 2;
pub const MAX_CLASSES: usize = 12;
/// The legend's rows under a layer's row, at most.
const LEGEND_ROWS: usize = 12;
/// What no value is drawn in.
const NULL_COLOR: [u8; 3] = [110, 110, 110];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    /// the layer's colour
    #[default]
    Single,
    Categorized,
    Graduated,
}

impl Mode {
    pub fn name(self) -> &'static str {
        match self {
            Mode::Single => "single",
            Mode::Categorized => "categorized",
            Mode::Graduated => "graduated",
        }
    }

    fn parse(s: &str) -> Option<Mode> {
        [Mode::Single, Mode::Categorized, Mode::Graduated].into_iter().find(|m| m.name() == s)
    }
}

/// What a layer's style is: kept in the project and in a saved style.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StyleSpec {
    pub mode: Mode,
    /// the column (none: single)
    pub field: String,
    /// a graduated style's colormap, by name
    pub colormap: String,
    pub classes: usize,
    /// quantiles, else equal intervals
    pub quantile: bool,
    /// a categorized style's qualitative colormap, by name (none: Glasbey 32, the classes' colours by default)
    pub palette: String,
    /// the colours set by hand, by class: "v:" and the value, "o" (Other), "n" (no value), "c:" and a graduated class
    pub colors: Vec<(String, [u8; 3])>,
    /// whether the polygons are filled (with the colour of the layer or of each feature)
    pub fill: bool,
    /// the fills' opacity, 0 to 1
    pub fill_opacity: f32,
}

/// The opacity of the fills when they are first turned on.
pub const DEFAULT_FILL_OPACITY: f32 = 0.4;

impl Default for StyleSpec {
    fn default() -> Self {
        StyleSpec {
            mode: Mode::Single,
            field: String::new(),
            colormap: colormaps::all()[colormaps::VIRIDIS].name.to_string(),
            classes: 5,
            quantile: true,
            palette: String::new(),
            colors: Vec::new(),
            fill: false,
            fill_opacity: DEFAULT_FILL_OPACITY,
        }
    }
}

impl StyleSpec {
    /// The opacity the GPU draws the fills with (0: no fills).
    pub fn fill_alpha(&self) -> f32 {
        if self.fill { self.fill_opacity.clamp(0.0, 1.0) } else { 0.0 }
    }

    pub fn is_default(&self) -> bool {
        *self == StyleSpec::default()
    }

    /// Whether it colours by a column.
    pub fn on(&self) -> bool {
        self.mode != Mode::Single && !self.field.is_empty()
    }

    pub fn method(&self) -> Method {
        if self.quantile { Method::Quantile } else { Method::EqualInterval }
    }

    /// The colour set by hand for the class `key`.
    pub fn color_of(&self, key: &str) -> Option<[u8; 3]> {
        self.colors.iter().find(|c| c.0 == key).map(|c| c.1)
    }

    pub fn set_color(&mut self, key: &str, rgb: [u8; 3]) {
        match self.colors.iter_mut().find(|c| c.0 == key) {
            Some(c) => c.1 = rgb,
            None => self.colors.push((key.to_string(), rgb)),
        }
    }

    /// A categorized style's classes all recoloured with the qualitative colormap `cmap`.
    pub fn set_palette(&mut self, cmap: usize) {
        let name = colormaps::all()[cmap].name;
        self.palette = if name == "Glasbey 32" { String::new() } else { name.to_string() };
        self.colors.clear();
    }

    /// Whether `other` has other classes or other colours than the ones set by hand here (those are then dropped).
    pub fn classes_differ(&self, other: &StyleSpec) -> bool {
        self.mode != other.mode
            || self.field != other.field
            || (other.mode == Mode::Graduated
                && (self.colormap != other.colormap
                    || self.classes != other.classes
                    || self.quantile != other.quantile))
    }

    /// As fields of a style's text (style.rs): ";vmode=...;vfield=...;vcmap=...;vclasses=...;vmethod=...;vcolors=..."
    /// (nothing when it is single).
    pub fn to_text(&self) -> String {
        let fill = if self.fill {
            format!(";vfill={}", (self.fill_opacity.clamp(0.0, 1.0) * 100.0).round())
        } else {
            String::new()
        };
        if self.mode == Mode::Single {
            return fill;
        }
        let esc = crate::style::esc;
        let mut out = format!(
            ";vmode={};vfield={};vcmap={};vclasses={};vmethod={}",
            self.mode.name(),
            esc(&self.field),
            esc(&self.colormap),
            self.classes,
            if self.quantile { "quantile" } else { "equal" }
        );
        if !self.palette.is_empty() {
            out += &format!(";vpalette={}", esc(&self.palette));
        }
        if !self.colors.is_empty() {
            let list: Vec<String> = self
                .colors
                .iter()
                .map(|(k, c)| format!("{}:{}", esc(k), c.iter().map(|v| format!("{v:02x}")).collect::<String>()))
                .collect();
            out += &format!(";vcolors={}", list.join("|"));
        }
        out + &fill
    }

    /// Read back from a style's fields (`get`: a field's value); single when they are not there.
    pub fn from_fields(get: &dyn Fn(&str) -> Option<String>) -> StyleSpec {
        let mut d = StyleSpec::default();
        if let Some(p) = get("vfill").and_then(|f| f.parse::<f32>().ok()) {
            (d.fill, d.fill_opacity) = (true, (p / 100.0).clamp(0.0, 1.0));
        }
        let Some(mode) = get("vmode").as_deref().and_then(Mode::parse).filter(|m| *m != Mode::Single) else {
            return d;
        };
        let unesc = crate::style::unesc;
        let colors = get("vcolors")
            .map(|list| {
                list.split('|')
                    .filter_map(|c| {
                        let (k, h) = c.split_once(':')?;
                        let mut rgb = [0u8; 3];
                        for (i, v) in rgb.iter_mut().enumerate() {
                            *v = u8::from_str_radix(h.get(2 * i..2 * i + 2)?, 16).ok()?;
                        }
                        (h.len() == 6).then(|| (unesc(k), rgb))
                    })
                    .collect()
            })
            .unwrap_or_default();
        StyleSpec {
            mode,
            field: get("vfield").map(|f| unesc(&f)).unwrap_or_default(),
            colormap: get("vcmap").map(|c| unesc(&c)).unwrap_or(d.colormap),
            classes: get("vclasses").and_then(|c| c.parse().ok()).unwrap_or(d.classes).clamp(MIN_CLASSES, MAX_CLASSES),
            quantile: get("vmethod").as_deref() != Some("equal"),
            palette: get("vpalette").map(|p| unesc(&p)).unwrap_or_default(),
            colors,
            fill: d.fill,
            fill_opacity: d.fill_opacity,
        }
    }
}

/// The key a class' colour set by hand is kept under.
fn color_key(key: &Key, class: usize) -> String {
    match key {
        Key::Value(v) => format!("v:{v}"),
        Key::Range { .. } => format!("c:{class}"),
        Key::Null => "n".to_string(),
    }
}

/// The classes of `values` under `spec`.
pub fn classify(spec: &StyleSpec, values: &[String]) -> Classes {
    match spec.mode {
        Mode::Single => Classes::default(),
        Mode::Categorized => vs::categorize(values),
        Mode::Graduated => vs::graduate(values, spec.classes.clamp(MIN_CLASSES, MAX_CLASSES), spec.method()),
    }
}

/// The colormap a graduated style samples (a qualitative one, or none by that name: viridis).
pub fn colormap_of(spec: &StyleSpec) -> usize {
    colormaps::by_name(&spec.colormap).filter(|&i| !colormaps::all()[i].qualitative).unwrap_or(colormaps::VIRIDIS)
}

/// The qualitative colormap of a categorized style (none, or none by that name: Glasbey 32).
pub fn palette_of(spec: &StyleSpec) -> usize {
    colormaps::by_name(&spec.palette)
        .filter(|&i| colormaps::all()[i].qualitative)
        .unwrap_or_else(|| colormaps::for_classes(usize::MAX))
}

/// Each class' colour: the one set by hand, else a categorical colour (by order), or a colormap's (by order along
/// it); grey for no value. Every distinct value has a colour (they repeat past the palette).
pub fn class_colors(spec: &StyleSpec, classes: &Classes) -> Vec<[u8; 3]> {
    let ranges = classes.keys.iter().filter(|k| matches!(k, Key::Range { .. })).count();
    let cm = &colormaps::all()[colormap_of(spec)];
    let palette = &colormaps::all()[palette_of(spec)];
    classes
        .keys
        .iter()
        .enumerate()
        .map(|(k, key)| {
            spec.color_of(&color_key(key, k)).unwrap_or_else(|| match key {
                Key::Value(_) => {
                    let [r, g, b, _] = palette.color(k);
                    [r, g, b]
                }
                Key::Range { .. } => {
                    let t = if ranges <= 1 { 0.5 } else { k as f32 / (ranges - 1) as f32 };
                    let c = cm.sample(t);
                    [c[0], c[1], c[2]]
                }
                Key::Null => NULL_COLOR,
            })
        })
        .collect()
}

/// Each feature's colour, with `alpha`.
pub fn feature_colors(classes: &Classes, colors: &[[u8; 3]], alpha: u8) -> Vec<Color32> {
    let lut: Vec<Color32> = colors.iter().map(|c| Color32::from_rgba_unmultiplied(c[0], c[1], c[2], alpha)).collect();
    classes.of.iter().map(|&k| lut.get(k as usize).copied().unwrap_or(Color32::GRAY)).collect()
}

/// What decides the classes: the style's, and the column's values.
#[derive(Clone, Debug, PartialEq)]
struct ClassKey {
    mode: Mode,
    field: String,
    classes: usize,
    quantile: bool,
    values: usize,
}

/// What decides the colours: the colormap, the colours set by hand, the alpha.
type LookKey = (String, String, Vec<(String, [u8; 3])>, u8);

struct Computed {
    key: ClassKey,
    classes: Classes,
    look: Option<LookKey>,
}

/// A column read: its name, the layer's data it is of, its values.
struct Column {
    field: String,
    data: usize,
    values: Arc<Vec<String>>,
}

/// A column being read: its name, the data, the values when read, the flag that cancels it.
type Reading = (String, usize, Receiver<Result<Vec<String>, String>>, Arc<AtomicBool>);

/// A class as the table and the legend list it.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassRow {
    /// the key its colour is kept under
    pub key: String,
    pub label: String,
    pub color: [u8; 3],
    pub count: usize,
}

/// A layer's style at work: the spec, the column read, the classes made of it and each feature's colour.
#[derive(Default)]
pub struct StyleState {
    pub spec: StyleSpec,
    column: Option<Column>,
    reading: Option<Reading>,
    pub error: String,
    classes: Option<Computed>,
    class_colors: Vec<[u8; 3]>,
    colors: Vec<Color32>,
}

impl Drop for StyleState {
    fn drop(&mut self) {
        self.stop_reading();
    }
}

impl StyleState {
    fn stop_reading(&mut self) {
        if let Some((_, _, _, cancel)) = self.reading.take() {
            cancel.store(true, Ordering::Relaxed);
        }
    }

    /// A new style (its column read again if it changed).
    pub fn set_spec(&mut self, spec: StyleSpec) {
        if spec != self.spec {
            self.spec = spec;
            self.error.clear();
        }
    }

    /// Each feature's colour under the style (empty: single, or not ready).
    pub fn colors(&self) -> &[Color32] {
        &self.colors
    }

    pub fn reading(&self) -> bool {
        self.reading.is_some()
    }

    /// The distinct values of a categorized column.
    pub fn distinct(&self) -> usize {
        self.classes.as_ref().map_or(0, |c| c.classes.distinct)
    }

    /// How many classes there are.
    pub fn class_count(&self) -> usize {
        self.classes.as_ref().filter(|c| c.look.is_some()).map_or(0, |c| c.classes.keys.len())
    }

    /// The first `limit` classes, with their colours and counts, and the Null class after them when it is past the
    /// limit (none until the column is read). Only these rows are built: a column can have thousands of values.
    pub fn rows(&self, limit: usize) -> Vec<ClassRow> {
        let Some(c) = self.classes.as_ref().filter(|c| c.look.is_some()) else { return Vec::new() };
        let keys = &c.classes.keys;
        let last = keys.len().checked_sub(1).filter(|&l| l >= limit && keys[l] == Key::Null);
        keys.iter()
            .enumerate()
            .take(limit)
            .chain(last.map(|l| (l, &keys[l])))
            .map(|(k, key)| ClassRow {
                key: color_key(key, k),
                label: key.label(),
                color: self.class_colors.get(k).copied().unwrap_or(NULL_COLOR),
                count: c.classes.counts.get(k).copied().unwrap_or(0),
            })
            .collect()
    }

    /// Set the classes' values from the column (tests, and the thread's answer): the colours follow on the next pump.
    #[cfg(test)]
    fn set_column(&mut self, data: usize, values: Vec<String>) {
        self.column = Some(Column { field: self.spec.field.clone(), data, values: Arc::new(values) });
    }

    /// The column read on a thread as the style asks (`table`: the layer's, when read), the classes and the colours
    /// made once it is there (`alpha`: the layer's colour's); whether the map should be drawn again.
    pub fn pump(
        &mut self,
        data: &Arc<VectorData>,
        table: Option<Arc<Vec<Vec<String>>>>,
        alpha: u8,
        ctx: &egui::Context,
    ) -> bool {
        if !self.spec.on() {
            self.stop_reading();
            self.classes = None;
            self.class_colors.clear();
            return !std::mem::take(&mut self.colors).is_empty();
        }
        let ptr = Arc::as_ptr(data) as usize;
        let mut changed = false;
        if let Some((field, p, rx, _)) = &self.reading {
            let (field, p) = (field.clone(), *p);
            match rx.try_recv() {
                Ok(r) => {
                    self.reading = None;
                    match r {
                        Ok(v) => {
                            self.column = Some(Column { field, data: p, values: Arc::new(v) });
                            self.error.clear();
                        }
                        Err(e) => self.error = e,
                    }
                    changed = true;
                }
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => self.reading = None,
            }
        }
        let field = self.spec.field.clone();
        let have = self.column.as_ref().is_some_and(|c| c.field == field && c.data == ptr);
        let asked = self.reading.as_ref().is_some_and(|r| r.0 == field && r.1 == ptr);
        if !have && !asked && self.error.is_empty() {
            match data.fields.iter().position(|f| *f == field) {
                None => self.error = format!("no column {field} in this layer"),
                Some(k) => {
                    if let Some(t) = table {
                        let v = t.iter().map(|r| r.get(k).cloned().unwrap_or_default()).collect();
                        self.column = Some(Column { field: field.clone(), data: ptr, values: Arc::new(v) });
                        changed = true;
                    } else {
                        let (tx, rx) = channel();
                        let cancel = Arc::new(AtomicBool::new(false));
                        let (d, c, ctx) = (data.clone(), cancel.clone(), ctx.clone());
                        janus_gdal::thread::Builder::new()
                            .name("vector-style".into())
                            .spawn(move || {
                                let _ = tx.send(janus_geo::vectors::read_field(&d, k, &c));
                                ctx.request_repaint();
                            })
                            .ok();
                        self.stop_reading();
                        self.reading = Some((field.clone(), ptr, rx, cancel));
                    }
                }
            }
        }
        let Some(col) = self.column.as_ref().filter(|c| c.field == field && c.data == ptr) else {
            self.classes = None;
            self.class_colors.clear();
            return !std::mem::take(&mut self.colors).is_empty() || changed;
        };
        let values = col.values.clone();
        let key = ClassKey {
            mode: self.spec.mode,
            field,
            classes: self.spec.classes,
            quantile: self.spec.quantile,
            values: Arc::as_ptr(&values) as usize,
        };
        if self.classes.as_ref().is_none_or(|c| c.key != key) {
            self.classes = Some(Computed { key, classes: classify(&self.spec, &values), look: None });
            changed = true;
        }
        let look: LookKey = (self.spec.colormap.clone(), self.spec.palette.clone(), self.spec.colors.clone(), alpha);
        if let Some(c) = self.classes.as_mut()
            && c.look.as_ref() != Some(&look)
        {
            self.class_colors = class_colors(&self.spec, &c.classes);
            self.colors = feature_colors(&c.classes, &self.class_colors, alpha);
            c.look = Some(look);
            changed = true;
        }
        changed
    }
}

/// A class' swatch: a small filled square with an outline.
fn swatch(ui: &mut Ui, color: [u8; 3]) {
    let s = crate::fit::em(ui);
    let (r, _) = ui.allocate_exact_size(vec2(s, s * 0.8), egui::Sense::hover());
    ui.painter().rect_filled(r, 2.0, Color32::from_rgb(color[0], color[1], color[2]));
    ui.painter().rect_stroke(r, 2.0, egui::Stroke::new(1.0, Color32::from_black_alpha(160)), egui::StrokeKind::Inside);
}

/// The classes of a style under a layer's row in Layers: a swatch, the value or range and its count a row, at most
/// LEGEND_ROWS of them.
pub(crate) fn legend_ui(ui: &mut Ui, state: &StyleState) {
    let rows = state.rows(LEGEND_ROWS);
    if rows.is_empty() {
        if state.reading() {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.weak("reading the column...");
            });
        } else if !state.error.is_empty() {
            ui.colored_label(crate::theme::warning(), &state.error);
        }
        return;
    }
    for r in &rows {
        ui.horizontal(|ui| {
            swatch(ui, r.color);
            crate::fit::truncated(ui, egui::Label::new(format!("{} ({})", r.label, r.count)));
        });
    }
    if state.class_count() > rows.len() {
        ui.weak(format!("... {} more", state.class_count() - rows.len()));
    }
}

/// The window that edits a layer's style.
#[derive(Default)]
pub struct StyleUi {
    pub show: bool,
    pub layer: u32,
}

impl State {
    /// Every layer's column read and its classes and colours made, as its style asks.
    pub(crate) fn pump_vector_styles(&mut self, ctx: &egui::Context) {
        let mut dirty = false;
        for v in &mut self.vectors {
            let (table, alpha) = (v.table(), v.color.a());
            dirty |= v.vstyle.pump(&v.data, table, alpha, ctx);
        }
        if dirty {
            self.map.dirty = true;
        }
    }

    pub(crate) fn open_vector_style(&mut self, id: u32) {
        self.vstyle_ui = StyleUi { show: true, layer: id };
    }

    /// The window of a vector layer's style.
    pub(crate) fn vector_style_window(&mut self, ctx: &egui::Context) {
        if !self.vstyle_ui.show {
            return;
        }
        let Some(vi) = self.vector_index(self.vstyle_ui.layer) else {
            self.vstyle_ui.show = false;
            return;
        };
        let mut open = true;
        let title = format!("Style: {}", self.vectors[vi].name);
        crate::panels::fitted_window(title, ctx, 380.0)
            .id(egui::Id::new("vector style window"))
            .open(&mut open)
            .show(ctx, |ui| crate::panels::fitted_body(ui, |ui| self.vector_style_ui(ui, vi)));
        self.vstyle_ui.show = open;
    }

    fn vector_style_ui(&mut self, ui: &mut Ui, vi: usize) {
        let v = &mut self.vectors[vi];
        let before = v.vstyle.spec.clone();
        let mut spec = before.clone();
        let fields: Vec<String> = v.data.fields.clone();
        let external = !v.colors.is_empty();
        ui.horizontal_wrapped(|ui| {
            for (m, label) in
                [(Mode::Single, "Single"), (Mode::Categorized, "Categorized"), (Mode::Graduated, "Graduated")]
            {
                crate::fit::wrap_before(ui, crate::fit::button_width(ui, label));
                ui.selectable_value(&mut spec.mode, m, label);
            }
        });
        if spec.mode != Mode::Single && spec.field.is_empty() {
            spec.field = fields.first().cloned().unwrap_or_default();
        }
        if external {
            ui.weak("A tool sets this layer's colours feature by feature: they are drawn instead of the style.");
        }
        let mut dirty = false;
        match spec.mode {
            Mode::Single => {
                ui.horizontal(|ui| {
                    ui.label("Colour");
                    let mut c = v.color;
                    if ui.color_edit_button_srgba(&mut c).changed() {
                        v.color = c;
                        dirty = true;
                    }
                });
                ui.weak("One colour for the whole layer. Categorized: a colour per value of a column.\nGraduated: a numeric column cut in classes.");
            }
            _ => {
                if fields.is_empty() {
                    ui.weak("This layer has no columns.");
                }
                ui.horizontal_wrapped(|ui| {
                    ui.label("Column");
                    let w = crate::fit::combo_width(ui, fields.iter().map(String::as_str));
                    egui::ComboBox::from_id_salt("vector style field")
                        .width(w)
                        .selected_text(spec.field.clone())
                        .show_ui(ui, |ui| {
                            for f in &fields {
                                ui.selectable_value(&mut spec.field, f.clone(), f);
                            }
                        });
                });
                if spec.mode == Mode::Graduated {
                    let width = ui.available_width();
                    let cm = colormap_picker::button(
                        ui,
                        "vector style colormaps",
                        colormap_of(&spec),
                        Offer::Continuous,
                        width,
                    )
                    .unwrap_or_else(|| colormap_of(&spec));
                    spec.colormap = colormaps::all()[cm].name.to_string();
                    ui.horizontal_wrapped(|ui| {
                        ui.label("Classes");
                        ui.add(egui::DragValue::new(&mut spec.classes).range(MIN_CLASSES..=MAX_CLASSES));
                        crate::fit::wrap_before(ui, crate::fit::combo_width(ui, ["Equal interval", "Quantile"]));
                        egui::ComboBox::from_id_salt("vector style method")
                            .width(crate::fit::combo_width(ui, ["Equal interval", "Quantile"]))
                            .selected_text(if spec.quantile { "Quantile" } else { "Equal interval" })
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut spec.quantile, false, "Equal interval");
                                ui.selectable_value(&mut spec.quantile, true, "Quantile");
                            })
                            .response
                            .on_hover_text("Equal interval: the range split in equal parts. Quantile: about as many features in each class");
                    });
                }
                if before.classes_differ(&spec) {
                    spec.colors.clear();
                }
                // the classes of the style as it stands
                let st = &v.vstyle;
                let rows = st.rows(MAX_LISTED);
                if rows.is_empty() {
                    if st.reading() {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label("reading the column...");
                        });
                    } else if !st.error.is_empty() {
                        ui.colored_label(crate::theme::warning(), &st.error);
                    }
                } else {
                    if st.distinct() > MAX_LISTED {
                        ui.weak(format!(
                            "{} values, each with its own colour (colours repeat); the first {MAX_LISTED} are listed here.",
                            st.distinct()
                        ));
                    }
                    if spec.mode == Mode::Graduated && rows.iter().all(|r| r.key == "n") {
                        ui.colored_label(crate::theme::warning(), "No value of this column is a number.");
                    }
                    let max_w = (ui.available_width() - crate::fit::scaled(ui, 90.0)).max(crate::fit::scaled(ui, 80.0));
                    if spec.mode == Mode::Categorized {
                        let width = crate::fit::scaled(ui, 180.0);
                        let now = palette_of(&spec);
                        ui.horizontal(|ui| {
                            ui.label("Palette");
                            if let Some(k) =
                                colormap_picker::button(ui, "vector style palette", now, Offer::Palettes, width)
                            {
                                spec.set_palette(k);
                            }
                        });
                    }
                    egui::Grid::new("vector style classes").num_columns(3).spacing([8.0, 3.0]).striped(true).show(
                        ui,
                        |ui| {
                            for r in &rows {
                                let mut c = r.color;
                                if ui.color_edit_button_srgb(&mut c).changed() {
                                    spec.set_color(&r.key, c);
                                }
                                crate::fit::cell(ui, &r.label, max_w);
                                ui.weak(r.count.to_string());
                                ui.end_row();
                            }
                        },
                    );
                    if !spec.colors.is_empty() && ui.button("Reset colours").clicked() {
                        spec.colors.clear();
                    }
                }
            }
        }
        ui.separator();
        ui.checkbox(&mut spec.fill, "Fill polygons")
            .on_hover_text("Fill the polygons with their colour (the layer's, or each feature's by the style). Lines and points are not filled");
        if spec.fill {
            ui.horizontal(|ui| {
                ui.label("Opacity");
                let mut pct = (spec.fill_opacity * 100.0).round();
                if ui.add(egui::Slider::new(&mut pct, 0.0..=100.0).suffix("%").integer()).changed() {
                    spec.fill_opacity = pct / 100.0;
                }
            });
            if v.gpu.filling() {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.weak("Filling the polygons...");
                });
            }
        }
        if spec != before {
            v.vstyle.set_spec(spec);
            dirty = true;
        }
        if dirty {
            self.map.dirty = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    fn cat(field: &str) -> StyleSpec {
        StyleSpec { mode: Mode::Categorized, field: field.into(), ..Default::default() }
    }

    #[test]
    fn a_palette_recolours_a_categorized_style() {
        let mut spec = StyleSpec { mode: Mode::Categorized, field: "use".into(), ..Default::default() };
        let c = classify(&spec, &text(&["a", "b", "c"]));
        assert_eq!(class_colors(&spec, &c)[1], crate::ml::class_color(1));
        spec.set_color("v:a", [9, 9, 9]);
        let dark = colormaps::by_name("Dark2").unwrap();
        spec.set_palette(dark);
        let [r, g, b, _] = colormaps::all()[dark].color(0);
        assert_eq!(class_colors(&spec, &c)[0], [r, g, b]);
        // kept in a style's text, and back to the default
        let t = spec.to_text();
        let get = |k: &str| t.split(';').filter_map(|p| p.split_once('=')).find(|f| f.0 == k).map(|f| f.1.to_string());
        assert_eq!(StyleSpec::from_fields(&get), spec);
        spec.set_palette(colormaps::by_name("Glasbey 32").unwrap());
        assert!(spec.palette.is_empty() && !spec.to_text().contains("vpalette"));
    }

    #[test]
    fn categorized_colors_per_feature() {
        let spec = cat("use");
        let c = classify(&spec, &text(&["road", "pasture", "", "road"]));
        let colors = class_colors(&spec, &c);
        assert_eq!(colors.len(), 3);
        assert_eq!(colors[0], crate::ml::class_color(0));
        assert_eq!(colors[2], NULL_COLOR);
        let f = feature_colors(&c, &colors, 255);
        let at = |k: usize| Color32::from_rgb(colors[k][0], colors[k][1], colors[k][2]);
        assert_eq!(f, vec![at(1), at(0), at(2), at(1)]);
        // a colour set by hand, and the layer's alpha
        let mut spec = spec;
        spec.set_color("v:road", [1, 2, 3]);
        let colors = class_colors(&spec, &c);
        assert_eq!(colors[1], [1, 2, 3]);
        assert_eq!(feature_colors(&c, &colors, 128)[0].a(), 128);
    }

    #[test]
    fn graduated_colors_follow_the_colormap() {
        let spec = StyleSpec { mode: Mode::Graduated, field: "n".into(), classes: 3, ..Default::default() };
        let c = classify(&spec, &text(&["1", "2", "3", "4", "5", "6", "7", "8", "9", ""]));
        assert_eq!(c.counts, vec![3, 3, 3, 1]);
        let colors = class_colors(&spec, &c);
        let cm = &colormaps::all()[colormaps::VIRIDIS];
        for (k, t) in [0.0, 0.5, 1.0].into_iter().enumerate() {
            let s = cm.sample(t);
            assert_eq!(colors[k], [s[0], s[1], s[2]]);
        }
        assert_eq!(colors[3], NULL_COLOR);
        // a qualitative colormap falls back to viridis
        let spec = StyleSpec { colormap: "Deep".into(), ..spec };
        assert_eq!(colormap_of(&spec), colormaps::VIRIDIS);
    }

    #[test]
    fn many_values_each_get_a_colour() {
        let ctx = egui::Context::default();
        let data = Arc::new(VectorData { fields: vec!["use".into()], ..Default::default() });
        let mut vals: Vec<String> = (0..100).map(|i| format!("v{i:03}")).collect();
        vals.push(String::new());
        let mut st = StyleState::default();
        st.set_spec(cat("use"));
        st.set_column(Arc::as_ptr(&data) as usize, vals);
        assert!(st.pump(&data, None, 255, &ctx));
        assert_eq!(st.class_count(), 101);
        assert_eq!(st.distinct(), 100);
        assert_eq!(st.colors().len(), 101);
        assert!(st.colors().iter().all(|c| *c != Color32::GRAY && *c != Color32::from_rgb(190, 190, 190)));
        // the table is capped, the Null row kept
        let rows = st.rows(MAX_LISTED);
        assert_eq!(rows.len(), MAX_LISTED + 1);
        assert_eq!(rows[MAX_LISTED - 1].label, format!("v{:03}", MAX_LISTED - 1));
        assert_eq!(rows[MAX_LISTED].key, "n");
        assert_eq!(st.rows(1000).len(), 101);
    }

    #[test]
    fn pump_makes_classes_and_colors_from_a_column() {
        let ctx = egui::Context::default();
        let data = Arc::new(VectorData { fields: vec!["use".into()], ..Default::default() });
        let mut st = StyleState::default();
        // single: nothing
        assert!(!st.pump(&data, None, 255, &ctx));
        assert!(st.colors().is_empty());
        st.set_spec(cat("use"));
        st.set_column(Arc::as_ptr(&data) as usize, text(&["a", "b", "a"]));
        assert!(st.pump(&data, None, 255, &ctx));
        let rows = st.rows(MAX_LISTED);
        assert_eq!(rows.iter().map(|r| (r.label.as_str(), r.count)).collect::<Vec<_>>(), vec![("a", 2), ("b", 1)]);
        assert_eq!(st.colors().len(), 3);
        assert_eq!(st.colors()[0], st.colors()[2]);
        assert_ne!(st.colors()[0], st.colors()[1]);
        // nothing changed: nothing to redraw
        assert!(!st.pump(&data, None, 255, &ctx));
        // another alpha: the colours again
        assert!(st.pump(&data, None, 100, &ctx));
        assert_eq!(st.colors()[0].a(), 100);
        // back to single
        st.set_spec(StyleSpec::default());
        assert!(st.pump(&data, None, 255, &ctx));
        assert!(st.colors().is_empty() && st.rows(MAX_LISTED).is_empty());
    }

    #[test]
    fn style_text_round_trip() {
        let mut spec = StyleSpec {
            mode: Mode::Graduated,
            field: "área; ha".into(),
            colormap: "Plasma".into(),
            classes: 7,
            quantile: false,
            palette: String::new(),
            colors: Vec::new(),
            fill: true,
            fill_opacity: 0.65,
        };
        spec.set_color("c:2", [10, 20, 30]);
        spec.set_color("v:a|b:c", [255, 0, 1]);
        let text = spec.to_text();
        let fields: Vec<(String, String)> =
            text.split(';').filter_map(|p| p.split_once('=').map(|(a, b)| (a.to_string(), b.to_string()))).collect();
        let get = |k: &str| fields.iter().find(|f| f.0 == k).map(|f| f.1.clone());
        assert_eq!(StyleSpec::from_fields(&get), spec);
        // single: nothing in the text, single back
        assert_eq!(StyleSpec::default().to_text(), "");
        assert!(StyleSpec::from_fields(&|_| None).is_default());
    }

    #[test]
    fn fill_round_trips_in_every_form() {
        let get_of = |text: &str| {
            let fields: Vec<(String, String)> = text
                .split(';')
                .filter_map(|p| p.split_once('=').map(|(a, b)| (a.to_string(), b.to_string())))
                .collect();
            move |k: &str| fields.iter().find(|f| f.0 == k).map(|f| f.1.clone())
        };
        // single with a fill: only the fill is in the text
        let single = StyleSpec { fill: true, fill_opacity: 0.25, ..Default::default() };
        assert_eq!(single.to_text(), ";vfill=25");
        assert_eq!(StyleSpec::from_fields(&get_of(&single.to_text())), single);
        assert_eq!(single.fill_alpha(), 0.25);
        // no fill: nothing, and no fill drawn whatever the opacity
        let off = StyleSpec { fill: false, fill_opacity: 0.9, ..Default::default() };
        assert_eq!(off.to_text(), "");
        assert_eq!(off.fill_alpha(), 0.0);
        // by a column
        let cat = StyleSpec { fill: true, fill_opacity: 0.7, ..cat("use") };
        assert_eq!(StyleSpec::from_fields(&get_of(&cat.to_text())), cat);
        // a style saved before fills: not filled
        assert!(!StyleSpec::from_fields(&get_of(&cat.to_text().replace(";vfill=70", ""))).fill);
        // the project: kept, and a project from before fills reads as not filled
        let e = crate::project::VectorEntry { by_field: single.clone(), ..Default::default() };
        let json = serde_json::to_string(&e).unwrap();
        assert_eq!(serde_json::from_str::<crate::project::VectorEntry>(&json).unwrap(), e);
        let old: crate::project::VectorEntry = serde_json::from_str(
            r#"{"layer": "x", "visible": true, "by_field": {"mode": "categorized", "field": "u"}}"#,
        )
        .unwrap();
        assert!(!old.by_field.fill && old.by_field.fill_opacity == DEFAULT_FILL_OPACITY);
    }

    #[test]
    fn kept_in_the_project() {
        let spec = StyleSpec { mode: Mode::Categorized, field: "use".into(), ..Default::default() };
        let e = crate::project::VectorEntry { by_field: spec, ..Default::default() };
        let text = serde_json::to_string(&e).unwrap();
        assert_eq!(serde_json::from_str::<crate::project::VectorEntry>(&text).unwrap(), e);
        // a project saved before styles by attribute: single
        let old: crate::project::VectorEntry = serde_json::from_str(r#"{"layer": "x", "visible": true}"#).unwrap();
        assert!(old.by_field.is_default());
        // a default style is left out of the file
        assert!(!serde_json::to_string(&old).unwrap().contains("by_field"));
    }
}
