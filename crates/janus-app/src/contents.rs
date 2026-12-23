//! The Layers panel as a table of contents: what the map draws, top of the list on top, series, the maps the runs
//! made and vector layers in one order (order.rs). Sections that fold, a row a layer (visibility, a swatch, its name,
//! a short detail, a menu), the details of a layer when it is unfolded (its dates, a map's colours), every action in
//! the row's menu (right click, or its "..." button): make it active, opacity, move, export, close. Any row is
//! dragged onto another to reorder; a filter by name keeps a long list usable.

use std::collections::HashSet;

use egui::{Align, Color32, Layout, Rect, Response, RichText, Sense, Shape, Stroke, Ui, vec2};
use janus_geo::vectors::write_vector_table;

use crate::app::State;
use crate::order::Item;
use crate::split::step_input;
use crate::theme;

/// A layer's row in the selection: a series by its cube's id, a vector layer or a run's map by its id.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Sel {
    Series(u64),
    Vector(u32),
    Result(u32),
}

/// Saved visibility snapshot used to restore layers after exiting solo mode.
pub(crate) struct SoloSnapshot {
    series: Vec<(u64, bool)>,
    vectors: Vec<(u32, bool)>,
    results: Vec<(u32, bool)>,
}

/// The panel's own state: the filter, the rows unfolded, the rows selected.
#[derive(Default)]
pub struct ContentsUi {
    pub filter: String,
    /// rows unfolded (by key: "s" + cube id, "r" + a result's file); `folded`: the ones folded by hand
    expanded: HashSet<String>,
    folded: HashSet<String>,
    /// rows selected (a click; Ctrl + click adds or takes one, Shift + click a run of them): Delete or Ctrl+D closes
    /// them; `anchor`: where a run starts
    pub(crate) selected: HashSet<Sel>,
    anchor: Option<Sel>,
    /// the basemap's row clicked last (the layers' selection emptied): Space shows / hides the basemap
    pub(crate) basemap_selected: bool,
    /// the layers' rows as last drawn, top to bottom (Shift + click's run), and the ones being drawn
    pub(crate) order: Vec<Sel>,
    drawing: Vec<Sel>,
    /// the last click was on the list: Delete and Ctrl+D are its keys
    pub(crate) focused: bool,
    /// the rows being drawn are a group's: indented
    pub(crate) indent: f32,
    /// a layer's style copied (Copy style), pasted on others
    pub(crate) style_clip: Option<crate::style::LayerStyle>,
    /// the name a style is saved under (its menu's field); a group being renamed
    style_name: String,
    group_name: Option<(u32, String)>,
    /// each series' rows as drawn (its row and its dates'): a date let go outside them leaves the series
    step_areas: Vec<(u64, Rect)>,
    /// the date (band) shown changed by the up and down keys: its row is scrolled to
    scroll_step: bool,
    /// the row the up and down keys moved to: scrolled to when drawn
    scroll_to: Option<Sel>,
    /// Previous layer visibility state saved before soloing.
    pub(crate) solo_restore: Option<SoloSnapshot>,
}

/// The row next to `cur` in the list (`dir` 1: below, -1: above), none past an end; with `cur` not on the list, the
/// first row going down, the last going up.
pub(crate) fn next_row(order: &[Sel], cur: Option<Sel>, dir: i64) -> Option<Sel> {
    match cur.and_then(|c| order.iter().position(|&x| x == c)) {
        Some(k) if dir > 0 => order.get(k + 1).copied(),
        Some(k) => k.checked_sub(1).map(|k| order[k]),
        None if dir > 0 => order.first().copied(),
        None => order.last().copied(),
    }
}

/// A series' row unfolded from the start: a stack's bands (what it holds).
fn unfolded_at_first(info: &janus_cube::CubeInfo) -> bool {
    info.stack && info.t() <= 16
}

/// The id of the last active row drawn in Layers (the self-test gives it the focus).
pub(crate) fn active_row_id(ctx: &egui::Context) -> Option<egui::Id> {
    ctx.data(|d| d.get_temp(egui::Id::new("active row id")))
}

impl ContentsUi {
    /// A click on a layer's row, with the keys held: the selection as a file manager's.
    pub(crate) fn click(&mut self, s: Sel, m: egui::Modifiers) {
        self.focused = true;
        self.basemap_selected = false;
        if m.shift
            && let Some(a) = self.anchor
            && let (Some(i), Some(j)) =
                (self.order.iter().position(|&x| x == a), self.order.iter().position(|&x| x == s))
        {
            if !m.command {
                self.selected.clear();
            }
            self.selected.extend(self.order[i.min(j)..=i.max(j)].iter().copied());
            return;
        }
        if !m.command {
            self.selected.clear();
            self.selected.insert(s);
        } else if !self.selected.remove(&s) {
            self.selected.insert(s);
        }
        self.anchor = Some(s);
    }

    /// The row's Close item: the selection when the row is in it with others (how many), else the row alone.
    fn closes_selection(&self, s: Sel) -> Option<usize> {
        (self.selected.len() > 1 && self.selected.contains(&s)).then_some(self.selected.len())
    }

    /// The row `me` just drawn, scrolled into view if the up and down keys moved to it.
    fn scroll_if_moved_to(&mut self, me: Sel, row: &Response) {
        if self.scroll_to == Some(me) {
            self.scroll_to = None;
            row.scroll_to_me(None);
        }
    }

    fn is_open(&self, key: &str, default: bool) -> bool {
        if default { !self.folded.contains(key) } else { self.expanded.contains(key) }
    }

    fn toggle(&mut self, key: &str, default: bool) {
        let set = if default { &mut self.folded } else { &mut self.expanded };
        if !set.remove(key) {
            set.insert(key.to_string());
        }
    }

    pub(crate) fn shows(&self, name: &str) -> bool {
        let f = self.filter.trim();
        f.is_empty() || name.to_lowercase().contains(&f.to_lowercase())
    }
}

/// What a row shows at its left: a small picture of the layer.
pub(crate) enum Swatch {
    /// a colormap's ramp
    Ramp(usize),
    /// a series: a stack of frames, the front one in its colormap (none: drawn as red, green and blue)
    Stack(Option<usize>),
    /// a vector layer: its kind of geometry in its colour
    Vector { color: Color32, points: bool, lines: bool, areas: bool },
    /// the basemap: tiles of a map
    Basemap,
    /// a group of layers: a folder
    Group,
}

/// A row's content.
pub(crate) struct Row<'a> {
    pub name: &'a str,
    /// the second line, in the weak colour
    pub detail: String,
    /// on the right of the name (the date shown)
    pub badge: String,
    pub active: bool,
    /// in the selection (outlined)
    pub selected: bool,
    pub warn: Option<String>,
    pub indent: f32,
    pub swatch: Swatch,
    /// Some(unfolded) when it unfolds
    pub fold: Option<bool>,
}

/// What a row's widgets did: the row (click, drag, right click), visibility, folding, the menu's button.
pub(crate) struct RowOut {
    pub row: Response,
    pub visible_changed: bool,
    pub fold_clicked: bool,
    pub more: Response,
}

fn paint_swatch(ui: &Ui, rect: Rect, s: &Swatch, dim: bool) {
    let p = ui.painter();
    let v = ui.visuals();
    let border = Stroke::new(1.0, v.widgets.noninteractive.bg_stroke.color);
    let fade = |c: Color32| if dim { c.gamma_multiply(0.4) } else { c };
    let ramp = |rect: Rect, k: usize| {
        let cm = &janus_gpu::colormaps::all()[k];
        let n = 8;
        for i in 0..n {
            let [r, g, b, _] = cm.sample((i as f32 + 0.5) / n as f32);
            let x0 = rect.left() + rect.width() * i as f32 / n as f32;
            let x1 = rect.left() + rect.width() * (i + 1) as f32 / n as f32;
            p.rect_filled(Rect::from_x_y_ranges(x0..=x1, rect.y_range()), 0.0, fade(Color32::from_rgb(r, g, b)));
        }
    };
    match s {
        Swatch::Ramp(k) => {
            ramp(rect, *k);
            p.rect_stroke(rect, 0.0, border, egui::StrokeKind::Inside);
        }
        Swatch::Stack(cmap) => {
            // two frames behind the front one: a stack of dates
            let front = Rect::from_min_max(rect.min + vec2(0.0, 4.0), rect.max - vec2(4.0, 0.0));
            for k in [2.0, 1.0] {
                let r = front.translate(vec2(2.0 * k, -2.0 * k));
                p.rect_filled(r, 1.0, v.extreme_bg_color);
                p.rect_stroke(r, 1.0, Stroke::new(1.0, fade(v.weak_text_color())), egui::StrokeKind::Inside);
            }
            match cmap {
                Some(k) => ramp(front, *k),
                None => {
                    let w = front.width() / 3.0;
                    for (i, c) in [(200, 70, 60), (80, 170, 90), (70, 110, 210)].into_iter().enumerate() {
                        let x0 = front.left() + w * i as f32;
                        let r = Rect::from_x_y_ranges(x0..=x0 + w, front.y_range());
                        p.rect_filled(r, 0.0, fade(Color32::from_rgb(c.0, c.1, c.2)));
                    }
                }
            }
            let edge = Stroke::new(1.0, fade(v.text_color().gamma_multiply(0.8)));
            p.rect_stroke(front, 1.0, edge, egui::StrokeKind::Inside);
        }
        Swatch::Vector { color, points, lines, areas } => {
            let c = fade(*color);
            p.rect_filled(rect, 2.0, v.extreme_bg_color);
            p.rect_stroke(rect, 2.0, border, egui::StrokeKind::Inside);
            let r = rect.shrink(4.0);
            let at = |x: f32, y: f32| r.lerp_inside(vec2(x, y));
            if *areas {
                let pts = vec![at(0.1, 0.35), at(0.55, 0.0), at(1.0, 0.45), at(0.7, 1.0), at(0.15, 0.9)];
                p.add(Shape::convex_polygon(pts, c.gamma_multiply(0.45), Stroke::new(1.2, c)));
            } else if *lines {
                let pts = vec![at(0.0, 0.85), at(0.3, 0.3), at(0.6, 0.7), at(1.0, 0.1)];
                p.add(Shape::line(pts, Stroke::new(1.6, c)));
            } else if *points {
                for (x, y) in [(0.15, 0.7), (0.5, 0.25), (0.85, 0.65)] {
                    p.circle_filled(at(x, y), 2.2, c);
                }
            }
        }
        Swatch::Group => {
            let c = fade(v.text_color().gamma_multiply(0.75));
            let body = Rect::from_min_max(rect.min + vec2(1.0, 4.0), rect.max - vec2(1.0, 1.0));
            let tab = Rect::from_min_size(rect.min + vec2(1.0, 1.0), vec2(rect.width() * 0.4, 5.0));
            p.rect_filled(tab, 1.5, c.gamma_multiply(0.5));
            p.rect_filled(body, 2.0, c.gamma_multiply(0.35));
            p.rect_stroke(body, 2.0, Stroke::new(1.0, c), egui::StrokeKind::Inside);
        }
        Swatch::Basemap => {
            // a map's tiles: land, a river, the tiles' edges
            p.rect_filled(rect, 2.0, fade(Color32::from_rgb(86, 120, 92)));
            let at = |x: f32, y: f32| rect.lerp_inside(vec2(x, y));
            let river = vec![at(0.0, 0.3), at(0.35, 0.55), at(0.6, 0.4), at(1.0, 0.75)];
            p.add(Shape::line(river, Stroke::new(2.0, fade(Color32::from_rgb(110, 160, 205)))));
            let grid = Stroke::new(1.0, Color32::from_white_alpha(if dim { 25 } else { 60 }));
            p.vline(rect.center().x, rect.y_range(), grid);
            p.hline(rect.x_range(), rect.center().y, grid);
            p.rect_stroke(rect, 2.0, border, egui::StrokeKind::Inside);
        }
    }
}

/// Visibility as an eye: open when shown, shut when hidden.
fn paint_eye(ui: &Ui, c: egui::Pos2, open: bool, color: Color32) {
    let p = ui.painter();
    let (w, h) = (6.5, 4.0);
    let arc = |sign: f32| -> Vec<egui::Pos2> {
        (0..=10)
            .map(|k| {
                let t = k as f32 / 5.0 - 1.0;
                egui::pos2(c.x + t * w, c.y + sign * h * (1.0 - t * t))
            })
            .collect()
    };
    let stroke = Stroke::new(1.3, color);
    if open {
        p.add(Shape::line(arc(-1.0), stroke));
        p.add(Shape::line(arc(1.0), stroke));
        p.circle_filled(c, 2.0, color);
    } else {
        // shut: the lower lid and its lashes
        let lid = arc(1.0);
        for k in [2, 5, 8] {
            let a = lid[k];
            p.line_segment([a, a + vec2((k as f32 - 5.0) * 0.4, 2.5)], stroke);
        }
        p.add(Shape::line(lid, stroke));
    }
}

/// One row of the contents, as an image editor's layer: [eye] [fold] [picture] name (badge) [!] [...], its detail
/// under the name. The menu's button shows on the row under the pointer and on the active one.
pub(crate) fn row(ui: &mut Ui, visible: Option<&mut bool>, r: &Row) -> RowOut {
    let body = egui::TextStyle::Body.resolve(ui.style());
    let small = egui::TextStyle::Small.resolve(ui.style());
    let (line, line_small) = (ui.fonts_mut(|f| f.row_height(&body)), ui.fonts_mut(|f| f.row_height(&small)));
    let two = !r.detail.is_empty();
    let h = if two { line + line_small + 12.0 } else { (line + 12.0).max(ui.spacing().interact_size.y + 4.0) };
    let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width(), h), Sense::click_and_drag());
    let v = ui.visuals().clone();
    let id = resp.id;
    if r.active {
        ui.ctx().data_mut(|d| d.insert_temp(egui::Id::new("active row id"), id));
    }
    let shown = visible.as_ref().is_none_or(|v| **v);
    // the background: the active row and the selected ones tinted, a bar of the accent at the active one's left, the
    // selected ones outlined; the row under the pointer lighter
    if r.active || r.selected {
        ui.painter().rect_filled(rect, 3.0, v.selection.bg_fill.gamma_multiply(0.30));
    } else if resp.hovered() || resp.context_menu_opened() {
        ui.painter().rect_filled(rect, 3.0, v.widgets.hovered.weak_bg_fill.gamma_multiply(0.55));
    }
    if r.selected {
        let edge = Stroke::new(1.0, theme::accent().gamma_multiply(0.8));
        ui.painter().rect_stroke(rect, 3.0, edge, egui::StrokeKind::Inside);
    }
    if r.active {
        ui.painter().rect_filled(Rect::from_min_size(rect.min, vec2(3.0, rect.height())), 1.0, theme::accent());
    }
    let mut out = RowOut { row: resp.clone(), visible_changed: false, fold_clicked: false, more: resp.clone() };
    let mid = rect.center().y;
    let mut x = rect.left() + 6.0 + r.indent;
    // the eye
    if let Some(vis) = visible {
        let eye = Rect::from_center_size(egui::pos2(x + 9.0, mid), vec2(20.0, 20.0));
        let e = ui.interact(eye, id.with("eye"), Sense::click());
        let base = if *vis { v.text_color() } else { v.weak_text_color().gamma_multiply(0.6) };
        let c = if e.hovered() { v.strong_text_color() } else { base };
        paint_eye(ui, eye.center(), *vis, c);
        if e.on_hover_text(if *vis { "Hide" } else { "Show" }).clicked() {
            *vis = !*vis;
            out.visible_changed = true;
        }
    }
    x += 22.0;
    // the fold
    if let Some(open) = r.fold {
        let ar = Rect::from_center_size(egui::pos2(x + 5.0, mid), vec2(12.0, 18.0));
        let a = ui.interact(ar, id.with("fold"), Sense::click());
        let c = if a.hovered() { v.strong_text_color() } else { v.weak_text_color() };
        let m = ar.center();
        let pts = if open {
            vec![m + vec2(-3.5, -1.5), m + vec2(3.5, -1.5), m + vec2(0.0, 2.5)]
        } else {
            vec![m + vec2(-1.5, -3.5), m + vec2(2.5, 0.0), m + vec2(-1.5, 3.5)]
        };
        ui.painter().add(Shape::convex_polygon(pts, c, Stroke::NONE));
        out.fold_clicked = a.on_hover_text(if open { "Fold" } else { "Unfold" }).clicked();
    }
    x += 14.0;
    // the picture
    let ph = (h - 12.0).clamp(16.0, 24.0);
    let pic = Rect::from_min_size(egui::pos2(x, mid - ph * 0.5), vec2(ph * 1.35, ph));
    paint_swatch(ui, pic, &r.swatch, !shown);
    x = pic.right() + 8.0;
    // right: the menu's button, a warning, the badge
    let mut right = rect.right() - 4.0;
    let dots = Rect::from_min_max(egui::pos2(right - 20.0, rect.top() + 2.0), egui::pos2(right, rect.bottom() - 2.0));
    let more = ui.interact(dots, id.with("more"), Sense::click());
    let menu_open = egui::Popup::is_id_open(ui.ctx(), egui::Popup::default_response_id(&more));
    if r.active || resp.hovered() || more.hovered() || menu_open || resp.context_menu_opened() {
        let dc = if more.hovered() || menu_open { v.strong_text_color() } else { v.weak_text_color() };
        if more.hovered() {
            ui.painter().rect_filled(dots.shrink2(vec2(0.0, 3.0)), 3.0, v.widgets.hovered.weak_bg_fill);
        }
        for k in -1..=1 {
            ui.painter().circle_filled(dots.center() + vec2(k as f32 * 4.0, 0.0), 1.4, dc);
        }
    }
    out.more = more.on_hover_text("More (or right click the row)");
    right = dots.left() - 2.0;
    let name_y = if two { rect.top() + 6.0 } else { mid - line * 0.5 };
    if let Some(w) = &r.warn {
        let c = egui::pos2(right - 7.0, name_y + line * 0.5);
        let tri = vec![c + vec2(0.0, -6.0), c + vec2(6.0, 5.0), c + vec2(-6.0, 5.0)];
        ui.painter().add(Shape::convex_polygon(tri, theme::warning(), Stroke::NONE));
        ui.painter().text(c + vec2(0.0, 1.0), egui::Align2::CENTER_CENTER, "!", small.clone(), v.panel_fill);
        ui.interact(Rect::from_center_size(c, vec2(14.0, 14.0)), id.with("warn"), Sense::hover()).on_hover_text(w);
        right -= 16.0;
    }
    let text = |s: &str, font: &egui::FontId, color: Color32, width: f32| {
        let mut job = egui::text::LayoutJob::single_section(
            s.to_string(),
            egui::TextFormat { font_id: font.clone(), color, ..Default::default() },
        );
        job.wrap = egui::text::TextWrapping::truncate_at_width(width.max(8.0));
        ui.fonts_mut(|f| f.layout_job(job))
    };
    if !r.badge.is_empty() {
        let g = text(&r.badge, &small, v.weak_text_color(), crate::fit::scaled(ui, 90.0));
        // where it leaves the name three ems at least (a narrow panel, a large font: the name first)
        if right - g.size().x - 6.0 - x >= 3.0 * body.size {
            let at = egui::pos2(right - g.size().x, name_y + (line - g.size().y) * 0.5 + 1.0);
            right = at.x - 6.0;
            ui.painter().galley(at, g, v.weak_text_color());
        }
    }
    // the name, strong on the active row, faint on a hidden one; its detail under it
    let name_c = if r.active {
        v.strong_text_color()
    } else if shown {
        v.text_color()
    } else {
        v.weak_text_color()
    };
    let font = if r.active { theme::strong_font(body.size) } else { body.clone() };
    // a name or a detail cut short (a narrow panel, a large font): the whole on hover, before the row's own tip
    let mut cut = vec![];
    let g = text(r.name, &font, name_c, right - x);
    if g.elided {
        cut.push(r.name);
    }
    ui.painter().galley(egui::pos2(x, name_y), g, name_c);
    if two {
        let g = text(&r.detail, &small, v.weak_text_color(), rect.right() - 8.0 - x);
        if g.elided {
            cut.push(&r.detail);
        }
        ui.painter().galley(egui::pos2(x, name_y + line + 1.0), g, v.weak_text_color());
    }
    if !cut.is_empty() {
        for t in &cut {
            crate::layout_audit::cut_on_purpose(t);
        }
        out.row = out.row.on_hover_text(cut.join("\n"));
    }
    out
}

/// A row being dragged: its place in the drawing order.
struct Dragged(usize);

/// A series' date (band) being dragged out of it: the series' cube id, the date, its name.
struct DraggedStep {
    id: u64,
    t: usize,
    label: String,
}

/// What the panel asks for, done after it is drawn.
pub(crate) enum Act {
    Activate(usize),
    Remove(usize),
    /// the rows selected
    RemoveSelected,
    /// from, to: places in the drawing order (bottom to top); Drop: dragged onto the row at `to` (its group joined)
    Move(usize, usize),
    Drop(usize, usize),
    CopyStyle(Sel),
    PasteStyle(Sel),
    /// a saved style given to the row (and the others selected), saved from it, deleted
    ApplySaved(Sel, String),
    SaveStyle(Sel, String),
    DeleteSaved(String),
    GroupSelected,
    LeaveGroup(Sel),
    Ungroup(u32),
    /// to the top (true) or the bottom
    MoveGroup(u32, bool),
    GroupVisible(u32, bool),
    SelectGroup(u32),
    CloseGroup(u32),
    Export(usize, usize),
    Fit(usize),
    SaveResult(usize),
    SaveRun(usize),
    RemoveResult(usize),
    /// a run's map shown, every other one hidden
    SoloResult(usize),
    Polygonize(Sel),
    Areas(u32),
    Rasterize(u32),
    Zonal(u32),
    Profiles(u32),
    RemoveVector(usize),
    ExtractVector(u32),
    Interpret(u32),
    ZoomVector(usize),
    /// the properties window (properties.rs): of a series (its place), a map a run made (its place), a vector layer
    PropertiesSeries(usize),
    PropertiesResult(usize),
    PropertiesVector(usize),
    /// the window of a vector layer's style by attribute (vector_style.rs)
    StyleVector(u32),
    /// the map drawn in a vector layer's CRS, and back to the series' (canvas_layer.rs)
    UseVectorCrs(usize),
    BackToSeriesCrs,
    ExportVector(usize),
    /// a vector layer's selection (vector_select.rs)
    ZoomSelection(usize),
    ExportSelected(usize),
    ClearSelection(usize),
    AttributeTable(u32),
    /// a series' date, a stack's band: shown on the map (the layer made active and visible)
    ShowStep(usize, usize),
    HideLayer(usize),
    /// shown, then the export dialog of that kind
    ExportStep(usize, usize, usize),
    OpenStep(usize, usize),
    /// a series' date (by the series' cube id) dragged out of it: a layer of its own, the series without it
    Detach(u64, usize),
    /// every date of the series a layer of its own, in a group
    Split(u64),
    /// a run's provenance (its folder, or a file in it): the window, run again, its Python, the folder
    Provenance(String),
    RunAgain(String),
    CopyRunPython(String),
    OpenFolder(String),
}

/// A date's or a band's export menu: label, the export dialog's kind (what the map shows at that date).
const STEP_EXPORTS: [(&str, usize); 3] =
    [("Values as GeoTIFF...", 2), ("Map as PNG...", 1), ("Rendered view as GeoTIFF...", 3)];

/// The export menu's items: label, the export dialog's kind.
const EXPORTS: [(&str, usize); 4] = [
    ("Map as PNG...", 1),
    ("Values as GeoTIFF...", 2),
    ("Rendered view as GeoTIFF...", 3),
    ("Animation (GIF, MP4, WebM)...", 5),
];

impl State {
    /// Returns the single selected layer, or the active series when nothing is selected.
    fn single_or_active_sel(&self) -> Option<Sel> {
        if self.contents.selected.len() == 1 {
            return self.contents.selected.iter().copied().next();
        }
        if !self.contents.selected.is_empty() {
            return None;
        }
        let l = self.layers.get(self.active)?;
        if l.canvas {
            return None;
        }
        self.layer_session(self.active).map(|s| Sel::Series(s.info.id))
    }

    /// Toggles solo visibility on the selected layer(s) (or the active series), restoring previous visibility on repeat.
    pub(crate) fn solo_layer(&mut self) {
        let targets: HashSet<Sel> = if !self.contents.selected.is_empty() {
            self.contents.selected.iter().copied().collect()
        } else if let Some(l) = self.layers.get(self.active)
            && !l.canvas
            && let Some(s) = self.layer_session(self.active)
        {
            HashSet::from([Sel::Series(s.info.id)])
        } else {
            return;
        };
        let mut all_targets_vis = true;
        let mut all_others_hid = true;
        for (i, l) in self.layers.iter().enumerate() {
            if l.canvas {
                continue;
            }
            let Some(s) = self.layer_session(i) else { continue };
            if targets.contains(&Sel::Series(s.info.id)) {
                all_targets_vis &= l.visible;
            } else {
                all_others_hid &= !l.visible;
            }
        }
        for v in &self.vectors {
            if targets.contains(&Sel::Vector(v.id)) {
                all_targets_vis &= v.visible;
            } else {
                all_others_hid &= !v.visible;
            }
        }
        for r in &self.zeit.results {
            if targets.contains(&Sel::Result(r.id)) {
                all_targets_vis &= r.visible;
            } else {
                all_others_hid &= !r.visible;
            }
        }
        if all_targets_vis && all_others_hid {
            if let Some(snap) = self.contents.solo_restore.take() {
                for i in 0..self.layers.len() {
                    if self.layers[i].canvas {
                        continue;
                    }
                    let Some(id) = self.layer_session(i).map(|s| s.info.id) else { continue };
                    if let Some(&(_, vis)) = snap.series.iter().find(|&&(sid, _)| sid == id) {
                        self.layers[i].visible = vis;
                    }
                }
                for v in &mut self.vectors {
                    if let Some(&(_, vis)) = snap.vectors.iter().find(|&&(vid, _)| vid == v.id) {
                        v.visible = vis;
                    }
                }
                for r in &mut self.zeit.results {
                    if let Some(&(_, vis)) = snap.results.iter().find(|&&(rid, _)| rid == r.id) {
                        r.visible = vis;
                    }
                }
            } else {
                for l in &mut self.layers {
                    if !l.canvas {
                        l.visible = true;
                    }
                }
                for v in &mut self.vectors {
                    v.visible = true;
                }
                for r in &mut self.zeit.results {
                    r.visible = true;
                }
            }
        } else {
            let mut series = Vec::new();
            for i in 0..self.layers.len() {
                if self.layers[i].canvas {
                    continue;
                }
                let Some(id) = self.layer_session(i).map(|s| s.info.id) else { continue };
                series.push((id, self.layers[i].visible));
                self.layers[i].visible = targets.contains(&Sel::Series(id));
            }
            let mut vectors = Vec::new();
            for v in &mut self.vectors {
                vectors.push((v.id, v.visible));
                v.visible = targets.contains(&Sel::Vector(v.id));
            }
            let mut results = Vec::new();
            for r in &mut self.zeit.results {
                results.push((r.id, r.visible));
                r.visible = targets.contains(&Sel::Result(r.id));
            }
            self.contents.solo_restore = Some(SoloSnapshot { series, vectors, results });
        }
        self.map.dirty = true;
    }

    /// Moves the single selected layer (or active series) visually up (`dir < 0`) or down (`dir > 0`) in the stack.
    pub(crate) fn move_selected_layer(&mut self, dir: i64) {
        let Some(target) = self.single_or_active_sel() else { return };
        let o = self.draw_order();
        let Some(from) = o.iter().position(|&it| self.sel_of(it) == Some(target)) else { return };
        // `draw_order()` is bottom-to-top, so visually UP (`dir < 0`) moves toward higher indices.
        let to = if dir < 0 {
            if from + 1 >= o.len() {
                return;
            }
            from + 1
        } else if dir > 0 {
            let Some(prev) = from.checked_sub(1) else { return };
            prev
        } else {
            return;
        };
        if matches!(o[to], Item::Series(i) if self.layers[i].canvas) {
            return;
        }
        self.move_in_order(from, to);
        self.map.dirty = true;
    }

    /// Opens the Properties dialog for the single selected layer, or the active series as a fallback.
    pub(crate) fn open_selected_properties(&mut self, ctx: &egui::Context) {
        match self.single_or_active_sel() {
            Some(Sel::Series(id)) => {
                if let Some(i) =
                    (0..self.layers.len()).find(|&i| self.layer_session(i).is_some_and(|s| s.info.id == id))
                {
                    self.open_properties_series(i, ctx);
                }
            }
            Some(Sel::Vector(id)) => {
                if let Some(i) = self.vectors.iter().position(|v| v.id == id) {
                    self.open_properties_vector(i, ctx);
                }
            }
            Some(Sel::Result(id)) => {
                if let Some(k) = self.zeit.results.iter().position(|r| r.id == id) {
                    self.open_properties_result(k, ctx);
                }
            }
            None if self.session.is_some() => self.open_properties_active(ctx),
            None => {}
        }
    }

    /// Zooms the map to the selected vector or series layer, or fits the active map.
    pub(crate) fn zoom_to_selected_layer(&mut self, ctx: &egui::Context) {
        let sel = self.contents.selected.iter().copied().next().or_else(|| self.single_or_active_sel());
        match sel {
            Some(Sel::Vector(id)) => {
                if let Some(i) = self.vectors.iter().position(|v| v.id == id) {
                    self.zoom_to_vector(i);
                }
            }
            Some(Sel::Series(id)) => {
                if let Some(i) =
                    (0..self.layers.len()).find(|&i| self.layer_session(i).is_some_and(|s| s.info.id == id))
                {
                    if i != self.active {
                        self.set_active(i, ctx);
                    }
                    self.map.fit();
                }
            }
            _ if self.session.is_some() => self.map.fit(),
            _ => {}
        }
    }

    /// Copies the style of the single selected layer (or active series) to the style clipboard.
    pub(crate) fn copy_selected_style(&mut self) {
        if let Some(sel) = self.single_or_active_sel() {
            self.contents.style_clip = self.style_of(sel);
        }
    }

    /// Pastes the copied style onto the selected layer(s), or onto the active series when nothing is selected.
    pub(crate) fn paste_selected_style(&mut self) {
        let Some(st) = self.contents.style_clip.clone() else { return };
        let target = self.contents.selected.iter().copied().next().or_else(|| self.single_or_active_sel());
        if let Some(sel) = target {
            self.paste_style(sel, &st);
        }
    }

    /// The Layers tab.
    pub(crate) fn contents_ui(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        let mut acts = vec![];
        self.contents_toolbar(ui);
        self.opacity_strip(ui);
        let total = self.layers.iter().filter(|l| !l.canvas).count()
            + self.vectors.len()
            + self.zeit.results.len()
            + self.web.maps.len();
        let remove_all = self.kb_all(crate::keybindings::Action::RemoveLayer);
        let remove_hint =
            if remove_all.is_empty() { String::new() } else { format!(" {remove_all} closes the ones selected.") };
        // the list: series and vector layers in one drawing order, the basemap under them all
        ui.horizontal(|ui| {
            let hdr = list_header(ui, "Layers", &total.to_string()).on_hover_text(format!(
                "Top of the list = drawn on top, series and vector layers alike: drag a row onto another to \
                 reorder.\nClick a series to make it active; the eye shows or hides a layer. Ctrl + click, Shift + \
                 click: select several;{remove_hint}\nAlt + click a polygon on the map: it \
                 becomes the ROI; a line: the transect."
            ));
            let _ = hdr;
            if self.contents.focused {
                let rm = self.kb_label(crate::keybindings::Action::RemoveLayer);
                let up = self.kb_label(crate::keybindings::Action::MoveLayerUp);
                let dn = self.kb_label(crate::keybindings::Action::MoveLayerDown);
                let mut parts = Vec::new();
                if !rm.is_empty() {
                    parts.push(format!("{rm} removes selected layer(s)"));
                }
                if !up.is_empty() && !dn.is_empty() {
                    parts.push(format!("{up}/{dn} reorders"));
                } else {
                    if !up.is_empty() {
                        parts.push(format!("{up} moves up"));
                    }
                    if !dn.is_empty() {
                        parts.push(format!("{dn} moves down"));
                    }
                }
                let tip = if parts.is_empty() {
                    "Layers list focused".to_string()
                } else {
                    format!("Layers list focused: {}", parts.join(", "))
                };
                egui::Frame::new()
                    .fill(theme::accent().gamma_multiply(0.16))
                    .stroke(Stroke::new(1.0, theme::accent()))
                    .corner_radius(3)
                    .inner_margin(egui::Margin::symmetric(5, 1))
                    .show(ui, |ui| {
                        ui.label(RichText::new("Focused").small().color(theme::accent()));
                    })
                    .response
                    .on_hover_text(tip);
            }
        });
        if self.map_view_mode() {
            ui.horizontal(|ui| {
                ui.weak("The map is in a vector layer's CRS.");
                if ui.small_button("Back to the series' CRS").clicked() {
                    acts.push(Act::BackToSeriesCrs);
                }
            });
        }
        let v = ui.visuals();
        let list = egui::Frame::new()
            .fill(v.extreme_bg_color)
            .stroke(v.widgets.noninteractive.bg_stroke)
            .corner_radius(4)
            .inner_margin(2)
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.spacing_mut().item_spacing.y = 1.0;
                if total == 0 && self.vector_loads.is_empty() && self.opening.is_none() {
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        ui.add_space(8.0);
                        ui.add(
                            egui::Label::new(
                                RichText::new("No layers yet: + Add, File > Open, or drop files on the window.").weak(),
                            )
                            .wrap(),
                        );
                    });
                    ui.add_space(8.0);
                }
                self.layer_rows(ui, &mut acts);
                self.basemap_row(ui);
            })
            .response
            .rect;
        // a click elsewhere: Delete and Ctrl+D go back to the map (its pins) and the other panels
        if ui.input(|i| i.pointer.any_pressed() && i.pointer.interact_pos().is_some_and(|p| !list.contains(p))) {
            self.contents.focused = false;
        }
        self.drag_step_out(&ctx, &mut acts);
        ui.add_space(6.0);
        egui::CollapsingHeader::new(RichText::new("Add embeddings").strong())
            .id_salt("emb dl layers")
            .show(ui, |ui| self.embedding_download_ui(ui))
            .header_response
            .on_hover_text("Foundation-model embeddings (AlphaEarth, TESSERA) of the visible area,\ndownloaded and added as a layer");

        for a in acts {
            match a {
                Act::Activate(i) => self.set_active(i, &ctx),
                Act::Remove(i) => self.remove_layer(i, &ctx),
                Act::RemoveSelected => self.remove_selected(&ctx),
                Act::Move(from, to) | Act::Drop(from, to) => {
                    let o = self.draw_order();
                    let moved = o.get(from).and_then(|&it| self.sel_of(it));
                    let target = o.get(to).and_then(|&it| self.sel_of(it));
                    self.move_in_order(from, to);
                    if let Some(m) = moved {
                        self.regroup_moved(m, target, matches!(a, Act::Drop(..)));
                    }
                }
                Act::CopyStyle(s) => self.contents.style_clip = self.style_of(s),
                Act::PasteStyle(s) => {
                    if let Some(st) = self.contents.style_clip.clone() {
                        self.paste_style(s, &st);
                    }
                }
                Act::ApplySaved(s, name) => {
                    if let Some((_, st)) = self.saved_styles_for(s).into_iter().find(|x| x.0 == name) {
                        self.paste_style(s, &st);
                    }
                }
                Act::SaveStyle(s, name) => {
                    if let Some(st) = self.style_of(s) {
                        self.save_style(&name, &st);
                    }
                }
                Act::DeleteSaved(name) => self.delete_saved_style(&name),
                Act::GroupSelected => {
                    self.group_selected();
                }
                Act::LeaveGroup(s) => self.set_group(s, None),
                Act::Ungroup(g) => self.ungroup(g),
                Act::MoveGroup(g, top) => self.move_group(g, top),
                Act::GroupVisible(g, v) => self.set_group_visible(g, v),
                Act::SelectGroup(g) => self.select_group(g),
                Act::CloseGroup(g) => {
                    self.select_group(g);
                    self.remove_selected(&ctx);
                }
                Act::Export(i, kind) => {
                    if i != self.active {
                        self.set_active(i, &ctx);
                    }
                    self.open_export(kind);
                }
                Act::Fit(i) => {
                    if i != self.active {
                        self.set_active(i, &ctx);
                    }
                    self.map.fit();
                }
                Act::SaveResult(k) => self.save_result(k, &ctx),
                Act::Polygonize(sel) => self.open_polygonize(sel),
                Act::Areas(id) => self.open_areas(Some(id)),
                Act::Rasterize(id) => self.open_rasterize(id),
                Act::Zonal(id) => self.open_zonal(id),
                Act::Profiles(id) => self.open_profiles(id),
                Act::SaveRun(k) => self.open_save_run(k),
                Act::RemoveResult(k) => {
                    if k < self.zeit.results.len() {
                        self.zeit.results.remove(k);
                        self.map.dirty = true;
                    }
                }
                Act::SoloResult(k) => {
                    for (i, r) in self.zeit.results.iter_mut().enumerate() {
                        r.visible = i == k;
                    }
                    self.map.dirty = true;
                }
                Act::RemoveVector(i) => {
                    self.remove_vector(i);
                    self.map.dirty = true;
                }
                Act::ExtractVector(id) => self.open_extract(id),
                Act::Interpret(id) => self.start_interpretation(id),
                Act::ZoomVector(i) => self.zoom_to_vector(i),
                Act::PropertiesSeries(i) => self.open_properties_series(i, &ctx),
                Act::PropertiesResult(k) => self.open_properties_result(k, &ctx),
                Act::PropertiesVector(i) => self.open_properties_vector(i, &ctx),
                Act::StyleVector(id) => self.open_vector_style(id),
                Act::UseVectorCrs(i) => self.use_vector_crs(i, &ctx),
                Act::BackToSeriesCrs => self.leave_map_view(&ctx),
                Act::ExportVector(i) => self.export_vector(i),
                Act::ZoomSelection(i) => self.zoom_to_selection(i),
                Act::ExportSelected(i) => self.export_selected(i),
                Act::ClearSelection(i) => self.clear_selection(i),
                Act::AttributeTable(id) => self.open_attribute_table(id),
                Act::ShowStep(i, t) => self.show_step(i, t, &ctx),
                Act::HideLayer(i) => {
                    self.layers[i].visible = false;
                    self.map.dirty = true;
                }
                Act::ExportStep(i, t, kind) => {
                    self.show_step(i, t, &ctx);
                    self.open_export(kind);
                }
                Act::OpenStep(i, t) => self.open_step_as_layer(i, t, &ctx),
                Act::Detach(id, t) => self.detach_step(id, t),
                Act::Split(id) => self.split_series(id),
                Act::Provenance(p) => self.show_provenance(&p),
                Act::RunAgain(p) => {
                    match crate::provenance::find(&p).map(|d| crate::provenance::Provenance::read(&d)) {
                        Some(Ok(prov)) => self.run_again(&prov),
                        Some(Err(e)) => self.error_popup = Some(e),
                        None => {}
                    }
                }
                Act::CopyRunPython(p) => {
                    if let Err(e) = self.open_run_python(&p) {
                        self.error_popup = Some(e);
                    }
                }
                Act::OpenFolder(p) => crate::platform::open_in_explorer(&p),
            }
        }
    }

    /// + Add, and the filter once the list is long.
    fn contents_toolbar(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        let has = !self.layers.is_empty();
        ui.horizontal(|ui| {
            ui.menu_button("+ Add", |ui| {
                ui.weak("A series (as a new layer)");
                if ui.button("Files...").clicked()
                    && let Some(files) = rfd::FileDialog::new().pick_files()
                {
                    self.open_inputs(files.iter().map(|f| f.to_string_lossy().into_owned()).collect(), has, &ctx);
                }
                if ui.button("Folder (a file per date)...").clicked()
                    && let Some(dir) = rfd::FileDialog::new().pick_folder()
                {
                    self.open_inputs(vec![dir.to_string_lossy().into_owned()], has, &ctx);
                }
                if ui.button("URL (COG, S3, GCS)...").clicked() {
                    self.open_url_dialog(has);
                    ui.close();
                }
                ui.separator();
                if ui
                    .button("Vector file...")
                    .on_hover_text("GeoJSON, Shapefile, GeoPackage, KML, CSV of points (x/lon, y/lat columns)...")
                    .clicked()
                    && let Some(files) = rfd::FileDialog::new().pick_files()
                {
                    self.add_vector_files_recent(
                        files.iter().map(|f| f.to_string_lossy().into_owned()).collect(),
                        &ctx,
                    );
                }
                if ui.button("Web layer (WMS, WFS, OGC API)...").clicked() {
                    self.open_web_dialog();
                    ui.close();
                }
            });
            let n = self.layers.len() + self.vectors.len() + self.zeit.results.len();
            if n >= 5 || !self.contents.filter.is_empty() {
                ui.add(
                    egui::TextEdit::singleline(&mut self.contents.filter)
                        .hint_text("Filter by name")
                        .desired_width(f32::INFINITY),
                );
            }
        });
        if self.opening.is_some() {
            ui.weak("opening...");
        }
        if !self.vector_loads.is_empty() {
            ui.weak(format!("reading {} vector file(s)...", self.vector_loads.len()));
        }
        ui.add_space(2.0);
    }

    /// The active layer's opacity above the list (an image editor's Opacity).
    fn opacity_strip(&mut self, ui: &mut Ui) {
        if self.session.is_none() {
            return;
        }
        let Some(l) = self.layers.get_mut(self.active).filter(|l| !l.canvas) else { return };
        // wrapped: in a narrow panel or at a large font the slider goes to a line of its own
        ui.horizontal_wrapped(|ui| {
            let blend = l.blend;
            let combo = crate::fit::combo_width(ui, janus_gpu::Blend::ALL.iter().map(|b| b.name()));
            egui::ComboBox::from_id_salt("blend strip")
                .width(combo)
                .selected_text(blend.name())
                .show_ui(ui, |ui| {
                    for b in janus_gpu::Blend::ALL {
                        if ui.selectable_value(&mut l.blend, b, b.name()).changed() {
                            self.map.dirty = true;
                        }
                    }
                })
                .response
                .on_hover_text(format!("{}: how it combines with the layers under it", l.name));
            ui.label(RichText::new("Opacity").weak());
            // the value's box ("100 %", at least a field's width) and the gap before it take what the slider does not
            let value =
                crate::fit::button_width(ui, "100 %").max(ui.spacing().interact_size.x) + ui.spacing().item_spacing.x;
            let em = crate::fit::em(ui);
            // (what is left of this line: a wrapping layout's available width is a whole line's)
            if ui.available_size_before_wrap().x - value < 4.0 * em {
                ui.end_row();
            }
            ui.spacing_mut().slider_width = (ui.available_size_before_wrap().x - value).max(4.0 * em);
            let slider = egui::Slider::new(&mut l.opacity, 0.0..=1.0)
                .custom_formatter(|v, _| format!("{:.0} %", v * 100.0))
                .custom_parser(|s| s.trim().trim_end_matches('%').trim().parse::<f64>().ok().map(|v| v / 100.0));
            if ui.add(slider).on_hover_text(format!("{}: its opacity on the map", l.name)).changed() {
                self.map.dirty = true;
            }
        });
        ui.add_space(2.0);
    }

    /// The basemap as the list's last row (it is under every layer): the eye shows or hides it, its source and
    /// opacity unfold under it (a click on the row unfolds it too).
    fn basemap_row(&mut self, ui: &mut Ui) {
        let key = "basemap";
        let open = self.contents.is_open(key, false);
        let presets = janus_geo::basemap::presets();
        let bm = &mut self.basemap.ui;
        let none = bm.source == "none";
        let source = match bm.source.as_str() {
            "none" => "None: nothing under the layers".to_string(),
            "custom" => "Custom XYZ URL".to_string(),
            id => presets.iter().find(|p| p.id == id).map_or("None".into(), |p| p.name.clone()),
        };
        let r = Row {
            name: "Basemap",
            detail: source,
            badge: if none || bm.on { String::new() } else { "hidden".into() },
            active: false,
            selected: self.contents.basemap_selected,
            warn: None,
            indent: 0.0,
            swatch: Swatch::Basemap,
            fold: Some(open),
        };
        let mut on = bm.on;
        let out = ui.push_id("basemap row", |ui| row(ui, (!none).then_some(&mut on), &r)).inner;
        if out.visible_changed {
            self.basemap.ui.on = on;
            self.map.dirty = true;
        }
        let row_r = out.row.on_hover_text("Satellite imagery or a map under every layer");
        let mut menu = |ui: &mut Ui| {
            let bm = &mut self.basemap.ui;
            if ui
                .add_enabled(!none, egui::Slider::new(&mut bm.opacity, 0.0..=1.0).text("opacity").fixed_decimals(2))
                .changed()
            {
                self.map.dirty = true;
            }
            if ui.button(if open { "Hide its settings" } else { "Source and settings..." }).clicked() {
                self.contents.toggle(key, false);
                ui.close();
            }
        };
        row_r.context_menu(&mut menu);
        egui::Popup::menu(&out.more).show(&mut menu);
        if row_r.clicked() || row_r.secondary_clicked() {
            // selected alone: Space shows / hides it
            self.contents.selected.clear();
            self.contents.basemap_selected = true;
            self.contents.focused = true;
        }
        if out.fold_clicked || row_r.clicked() {
            self.contents.toggle(key, false);
        }
        if self.contents.is_open(key, false) {
            ui.push_id("basemap settings", |ui| {
                egui::Frame::new().inner_margin(egui::Margin { left: 42, right: 6, top: 2, bottom: 6 }).show(
                    ui,
                    |ui| {
                        ui.spacing_mut().item_spacing.y = 4.0;
                        self.basemap_ui(ui);
                    },
                );
            });
        }
    }

    /// Every layer's row, top to bottom (the canvas of vector layers alone is not listed).
    fn layer_rows(&mut self, ui: &mut Ui, acts: &mut Vec<Act>) {
        let order = self.draw_order();
        self.contents.drawing.clear();
        self.contents.step_areas.clear();
        if !order.is_empty() {
            // the canvas stays at the bottom
            let lo = usize::from(matches!(order.first(), Some(Item::Series(i)) if self.layers[*i].canvas));
            let top = order.len() - 1;
            let sels: Vec<Option<Sel>> = order.iter().map(|&it| self.sel_of(it)).collect();
            self.tidy_groups(&sels.iter().flatten().copied().collect::<Vec<_>>());
            let groups: Vec<Option<u32>> = sels.iter().map(|s| s.and_then(|s| self.group_of(s))).collect();
            // a group's row over each run of its layers, its layers indented under it (none when it is folded)
            let mut run: Option<(u32, bool)> = None;
            for pos in (0..order.len()).rev() {
                let g = groups[pos];
                if g != run.map(|r| r.0) {
                    run = g.map(|g| {
                        let n = (0..=pos).rev().take_while(|&k| groups[k] == Some(g)).count();
                        (g, self.group_row(ui, g, n, pos, acts))
                    });
                }
                if run.is_some_and(|r| !r.1) {
                    continue;
                }
                self.contents.indent = if run.is_some() { 14.0 } else { 0.0 };
                match order[pos] {
                    Item::Series(i) => self.series_row(ui, i, (pos, lo, top), acts),
                    Item::Vector(li) => self.vector_row(ui, li, (pos, lo, top), acts),
                    Item::Result(k) => self.result_row(ui, k, (pos, lo, top), acts),
                    Item::Web(k) => self.web_row(ui, k, (pos, lo, top), acts),
                }
            }
            self.contents.indent = 0.0;
        }
        // the selection: the rows on the list (a layer closed, or filtered out, leaves it)
        let c = &mut self.contents;
        c.order = std::mem::take(&mut c.drawing);
        c.selected.retain(|s| c.order.contains(s));
        if c.anchor.is_some_and(|a| !c.order.contains(&a)) {
            c.anchor = None;
        }
    }

    /// The layers selected on the list closed, series and vector layers alike (Delete, Ctrl+D, a row's menu).
    pub(crate) fn remove_selected(&mut self, ctx: &egui::Context) {
        let sel = std::mem::take(&mut self.contents.selected);
        self.contents.anchor = None;
        if sel.is_empty() {
            return;
        }
        let series: Vec<usize> = (0..self.layers.len())
            .filter(|&i| {
                !self.layers[i].canvas && self.layer_session(i).is_some_and(|s| sel.contains(&Sel::Series(s.info.id)))
            })
            .collect();
        let vectors: Vec<usize> =
            (0..self.vectors.len()).filter(|&i| sel.contains(&Sel::Vector(self.vectors[i].id))).collect();
        self.zeit.results.retain(|r| !sel.contains(&Sel::Result(r.id)));
        // from the last, the places of the others kept
        for &i in vectors.iter().rev() {
            self.remove_vector(i);
        }
        for &i in series.iter().rev() {
            self.remove_layer(i, ctx);
        }
        self.map.dirty = true;
    }

    fn vector_row(&mut self, ui: &mut Ui, li: usize, place: (usize, usize, usize), acts: &mut Vec<Act>) {
        // the map in a vector layer's CRS: what works on the series is off, with the reason
        let blocked = self.series_blocked();
        let has = self.session.is_some() && blocked.is_none();
        let dis = |r: egui::Response| match &blocked {
            Some(b) => r.on_disabled_hover_text(b.clone()),
            None => r,
        };
        let pos = place.0;
        let name = self.vectors[li].name.clone();
        if !self.contents.shows(&name) {
            return;
        }
        let interpreting = self.labels.vector == Some(self.vectors[li].id);
        let crs_blocked = self.map_crs_blocked(li);
        let in_view = self.map_view_mode();
        let extra = self.row_extras(Sel::Vector(self.vectors[li].id));
        // styled by a column: its classes unfold under the row (from the start); none while a tool colours the
        // features (they are drawn in its colours)
        let legend = self.vectors[li].vstyle.spec.on() && self.vectors[li].colors.is_empty();
        let key = format!("v{}", self.vectors[li].id);
        let open = self.contents.is_open(&key, true);
        let remove_all = self.kb_all(crate::keybindings::Action::RemoveLayer);
        let remove_key = self.kb_label(crate::keybindings::Action::RemoveLayer);
        let mut fold_clicked = false;
        let v = &mut self.vectors[li];
        let d = v.data.clone();
        let warn = if !v.why.is_empty() {
            Some(v.why.clone())
        } else if v.off_map {
            Some("nothing of it over the active layer".to_string())
        } else {
            None
        };
        let id = v.id;
        let me = Sel::Vector(id);
        self.contents.drawing.push(me);
        let selected = self.contents.selected.contains(&me);
        let closes = self.contents.closes_selection(me);
        let contents = &mut self.contents;
        let indent = contents.indent;
        ui.push_id(("vector", id), |ui| {
            let r = Row {
                name: &name,
                detail: if v.placing.is_some() { "placing...".into() } else { d.kind_text() },
                badge: if interpreting { "interpreting".into() } else { String::new() },
                active: interpreting,
                selected,
                warn,
                indent,
                swatch: Swatch::Vector { color: v.color, points: d.points > 0, lines: d.lines > 0, areas: d.areas > 0 },
                fold: legend.then_some(open),
            };
            let out = row(ui, Some(&mut v.visible), &r);
            if out.visible_changed {
                self.map.dirty = true;
            }
            fold_clicked = out.fold_clicked;
            let tip = |ui: &mut Ui| {
                ui.label(&d.path);
                ui.label(format!("{}, {} vertices, read in {:.0} ms", d.kind_text(), d.vertices, d.load_ms));
                ui.label(format!(
                    "CRS: {}{}",
                    if d.crs_name.is_empty() { "none (read as the raster's)" } else { &d.crs_name },
                    if d.lon_lat_assumed { " (none in the file: longitudes and latitudes)" } else { "" }
                ));
                if !d.fields.is_empty() {
                    let mut f = d.fields.iter().take(12).cloned().collect::<Vec<_>>().join(", ");
                    if d.fields.len() > 12 {
                        f += ", ...";
                    }
                    ui.label(format!("Fields: {f}"));
                }
                if d.truncated {
                    ui.colored_label(theme::warning(), "Read up to the vertex limit: the rest is left out.");
                }
                if remove_all.is_empty() {
                    ui.weak("Click: select it (Ctrl, Shift: several).");
                } else {
                    ui.weak(format!("Click: select it (Ctrl, Shift: several). {remove_all}: close the ones selected."));
                }
            };
            let out_row = out.row.on_hover_ui(tip);
            contents.scroll_if_moved_to(me, &out_row);
            select_on_click(ui, &out_row, &out.more, me, contents);
            drag_to_reorder(ui, &out_row, pos, acts);
            let style_name = &mut contents.style_name;
            let mut menu = |ui: &mut Ui| {
                let mut c = v.color;
                ui.horizontal(|ui| {
                    ui.label("Colour");
                    if ui.color_edit_button_srgba(&mut c).changed() {
                        v.color = c;
                        self.map.dirty = true;
                    }
                });
                if ui
                    .button("Style...")
                    .on_hover_text("A colour per value of a column, or a numeric column in classes")
                    .clicked()
                {
                    acts.push(Act::StyleVector(id));
                    ui.close();
                }
                self.map.dirty |= crate::vector_labels::labels_menu(ui, v);
                style_menu(ui, me, &extra, style_name, acts);
                ui.separator();
                if ui
                    .button("Attribute table")
                    .on_hover_text("Its features' fields, read from the file now (a filter, sorting, zoom to a row)")
                    .clicked()
                {
                    acts.push(Act::AttributeTable(id));
                    ui.close();
                }
                if dis(ui.add_enabled(has, egui::Button::new("Interpret (label) its features..."))).clicked() {
                    acts.push(Act::Interpret(id));
                    ui.close();
                }
                if dis(ui.add_enabled(has && v.why.is_empty(), egui::Button::new("Extract series to CSV...")))
                    .on_hover_text("The series of every feature (a point's pixel, a polygon's mean)")
                    .clicked()
                {
                    acts.push(Act::ExtractVector(id));
                    ui.close();
                }
                if dis(ui.add_enabled(has, egui::Button::new("Rasterize on the series' grid...")))
                    .on_hover_text(
                        "A mask, the features' numbers or an attribute (a text as classes) on the active series' grid",
                    )
                    .clicked()
                {
                    acts.push(Act::Rasterize(id));
                    ui.close();
                }
                if dis(ui.add_enabled(has, egui::Button::new("Zonal statistics over time...")))
                    .on_hover_text(
                        "Each feature's statistics, or the area of each class, at every date of the active series",
                    )
                    .clicked()
                {
                    acts.push(Act::Zonal(id));
                    ui.close();
                }
                if v.data.lines > 0
                    && dis(ui.add_enabled(has, egui::Button::new("Profiles of every line...")))
                        .on_hover_text("Each line sampled along its length at every date of the active series (a CSV)")
                        .clicked()
                {
                    acts.push(Act::Profiles(id));
                    ui.close();
                }
                if ui.add_enabled(!v.px.is_empty(), egui::Button::new("Zoom to it")).clicked() {
                    acts.push(Act::ZoomVector(li));
                    ui.close();
                }
                if !v.selection.is_empty() {
                    ui.separator();
                    ui.weak(format!("{} features selected", v.selection.len()));
                    if ui.add_enabled(!v.px.is_empty(), egui::Button::new("Zoom to selection")).clicked() {
                        acts.push(Act::ZoomSelection(li));
                        ui.close();
                    }
                    if ui.button("Export selected...").on_hover_text("GeoPackage, GeoJSON, Shapefile or CSV").clicked()
                    {
                        acts.push(Act::ExportSelected(li));
                        ui.close();
                    }
                    if ui.button("Clear selection").clicked() {
                        acts.push(Act::ClearSelection(li));
                        ui.close();
                    }
                    ui.separator();
                }
                if ui
                    .button("Properties...")
                    .on_hover_text("The file, its CRS, extent and fields, as ogrinfo says")
                    .clicked()
                {
                    acts.push(Act::PropertiesVector(li));
                    ui.close();
                }
                let crs_item = ui
                    .add_enabled(crs_blocked.is_none(), egui::Button::new("Use this layer's CRS for the map"))
                    .on_hover_text(match crs_blocked {
                        Some(why) => format!("The map drawn in this layer's CRS, the series open under it: {why}"),
                        None => "The map drawn in this layer's CRS, the series open under it (as a GIS's project \
                                 CRS from a layer)"
                            .to_string(),
                    });
                if crs_item.clicked() {
                    acts.push(Act::UseVectorCrs(li));
                    ui.close();
                }
                if in_view
                    && ui
                        .button("Back to the series' CRS")
                        .on_hover_text("The map on the series' grid again (the series that was active)")
                        .clicked()
                {
                    acts.push(Act::BackToSeriesCrs);
                    ui.close();
                }
                move_menu(ui, place, acts);
                group_items(ui, me, &extra, acts);
                ui.separator();
                if ui.button("Export as...").on_hover_text("GeoPackage, GeoJSON, Shapefile or CSV").clicked() {
                    acts.push(Act::ExportVector(li));
                    ui.close();
                }
                ui.separator();
                close_item(ui, "Remove", &remove_key, closes, Act::RemoveVector(li), acts);
            };
            out_row.context_menu(&mut menu);
            egui::Popup::menu(&out.more).show(&mut menu);
            if out_row.double_clicked() && !v.px.is_empty() {
                acts.push(Act::ZoomVector(li));
            }
            if legend && open {
                ui.indent("vector classes", |ui| {
                    ui.horizontal(|ui| {
                        ui.add_space(16.0 + indent);
                        ui.vertical(|ui| crate::vector_style::legend_ui(ui, &v.vstyle));
                    });
                });
            }
        });
        if fold_clicked {
            self.contents.toggle(&key, true);
        }
    }

    fn series_row(&mut self, ui: &mut Ui, i: usize, place: (usize, usize, usize), acts: &mut Vec<Act>) {
        let pos = place.0;
        let is_active = i == self.active;
        let info = if is_active {
            self.session.as_ref().map(|s| s.info.clone())
        } else {
            self.layers[i].session.as_ref().map(|s| s.info.clone())
        };
        let Some(info) = info else { return };
        if self.layers[i].canvas {
            return;
        }
        let name = self.layers[i].name.clone();
        if !self.contents.shows(&name) {
            return;
        }
        let key = format!("s{}", info.id);
        let unfolded = unfolded_at_first(&info);
        let open = self.contents.is_open(&key, unfolded);
        let t = if is_active { self.display.t } else { self.layers[i].disp.t };
        let date = info.layers.get(t.min(info.t().saturating_sub(1))).map_or(String::new(), |l| l.label.clone());
        let loading = if is_active {
            self.session.as_ref().map(|s| &s.s.overview)
        } else {
            self.layers[i].session.as_ref().map(|s| &s.s.overview)
        }
        .filter(|o| !o.complete())
        .map(|o| format!("loading {}", o.progress().1));
        // its picture in the colours the map draws it with (red, green and blue for a composite of three dates)
        let d = if is_active { &self.display } else { &self.layers[i].disp };
        let cmap = (d.mode != janus_gpu::Mode::Rgb).then(|| d.cmap[d.mode as usize]);
        let what = info.steps_noun();
        let detail = loading.clone().unwrap_or_else(|| {
            let n = info.t();
            if n > 1 {
                format!("{n} {what}, {} .. {}", info.layers[0].label, info.layers[n - 1].label)
            } else {
                format!("{} x {} px", info.width, info.height)
            }
        });
        let remove_all = self.kb_all(crate::keybindings::Action::RemoveLayer);
        let remove_key = self.kb_label(crate::keybindings::Action::RemoveLayer);
        let me = Sel::Series(info.id);
        self.contents.drawing.push(me);
        let selected = self.contents.selected.contains(&me);
        let closes = self.contents.closes_selection(me);
        let extra = self.row_extras(me);
        let indent = self.contents.indent;
        let splittable = crate::split::splittable(&info);
        let mut row_rect = Rect::NOTHING;
        let l = &mut self.layers[i];
        ui.push_id(("series", i), |ui| {
            let r = Row {
                name: &name,
                detail,
                badge: if loading.is_some() || info.t() < 2 { String::new() } else { date.clone() },
                active: is_active,
                selected,
                warn: (!l.place.note.is_empty()).then(|| l.place.note.clone()),
                indent,
                swatch: Swatch::Stack(cmap),
                fold: (info.t() > 1).then_some(open),
            };
            let out = row(ui, Some(&mut l.visible), &r);
            row_rect = out.row.rect;
            if out.visible_changed {
                self.map.dirty = true;
            }
            if out.fold_clicked {
                self.contents.toggle(&key, unfolded);
            }
            drag_to_reorder(ui, &out.row, pos, acts);
            let mut tip = format!(
                "{}\n{}, {} x {} px, {} dates ({} .. {})\nCRS: {}",
                if l.inputs.len() == 1 { &l.inputs[0] } else { &info.first_path },
                info.description,
                info.width,
                info.height,
                info.t(),
                info.layers[0].label,
                info.layers[info.t() - 1].label,
                if info.crs_authority.is_empty() { &info.crs_name } else { &info.crs_authority }
            );
            if let Some((r, _)) = l.place.reproj.as_ref().filter(|_| !is_active) {
                tip += &if r.same_crs {
                    "\nA rotated grid, placed on the map's".to_string()
                } else {
                    format!("\nReprojected from {}", r.crs_text)
                };
                tip += &format!(
                    " through a grid of {} x {} points (interpolation error up to {} of\nits pixels); cursor, \
                     pins and ROI use the exact transformation (PROJ).",
                    r.grid_w,
                    r.grid_h,
                    janus_cube::multidim::format_g(r.grid_error, 2),
                );
            }
            tip += "\n\nClick: make it active. Double click: zoom to it. Drag: reorder.\nCtrl + click, Shift + click: \
                    select several.";
            if !remove_all.is_empty() {
                tip += &format!(" {remove_all}: close the ones selected.");
            }
            let out_row = out.row.on_hover_text(tip);
            self.contents.scroll_if_moved_to(me, &out_row);
            select_on_click(ui, &out_row, &out.more, me, &mut self.contents);
            // Ctrl or Shift: the selection alone
            if out_row.clicked() && !is_active && !ui.input(|i| i.modifiers.command || i.modifiers.shift) {
                acts.push(Act::Activate(i));
            }
            if out_row.double_clicked() {
                acts.push(Act::Fit(i));
            }
            let mut menu = |ui: &mut Ui| {
                if ui.add_enabled(!is_active, egui::Button::new("Make active")).clicked() {
                    acts.push(Act::Activate(i));
                    ui.close();
                }
                if ui.button("Zoom to it").clicked() {
                    acts.push(Act::Fit(i));
                    ui.close();
                }
                if ui
                    .button("Properties...")
                    .on_hover_text("The file, grid, CRS, bands and metadata, as gdalinfo says")
                    .clicked()
                {
                    acts.push(Act::PropertiesSeries(i));
                    ui.close();
                }
                if ui.add(egui::Slider::new(&mut l.opacity, 0.0..=1.0).text("opacity").fixed_decimals(2)).changed() {
                    self.map.dirty = true;
                }
                if blend_menu(ui, &mut l.blend) {
                    self.map.dirty = true;
                }
                style_menu(ui, me, &extra, &mut self.contents.style_name, acts);
                ui.separator();
                move_menu(ui, place, acts);
                group_items(ui, me, &extra, acts);
                if ui
                    .add_enabled(splittable, egui::Button::new("Split into layers"))
                    .on_hover_text(format!(
                        "Each {} a layer of its own, with this one's colours, in a group named after it (to show \
                         several at once); this layer closed once they are open.\nOne alone: unfold the layer and \
                         drag a {} out of it.",
                        if info.stack || info.spectral { "band" } else { "date" },
                        if info.stack || info.spectral { "band" } else { "date" },
                    ))
                    .clicked()
                {
                    acts.push(Act::Split(info.id));
                    ui.close();
                }
                if ui
                    .add_enabled(!info.multidim && !info.remote, egui::Button::new("Polygonize..."))
                    .on_hover_text("The date shown's patches (a class or change map) as polygons in a GeoPackage")
                    .clicked()
                {
                    acts.push(Act::Polygonize(me));
                    ui.close();
                }
                ui.menu_button("Export", |ui| {
                    for (label, kind) in EXPORTS {
                        if ui.button(label).clicked() {
                            acts.push(Act::Export(i, kind));
                            ui.close();
                        }
                    }
                });
                if let Some(dir) = l.inputs.first().and_then(|p| crate::provenance::find(p)) {
                    ui.separator();
                    provenance_items(ui, &dir.to_string_lossy(), acts);
                }
                ui.separator();
                close_item(ui, "Close", &remove_key, closes, Act::Remove(i), acts);
            };
            out_row.context_menu(&mut menu);
            egui::Popup::menu(&out.more).show(&mut menu);
        });
        // unfolded: its dates (a stack's bands)
        if open && info.t() > 1 {
            row_rect = row_rect.union(self.step_rows(ui, i, &info, is_active, acts));
        }
        self.contents.step_areas.push((info.id, row_rect));
    }

    /// An unfolded series' dates, or a stack's bands, a row each: the map shows one at a time, the one whose eye is
    /// open (a click on the row or its eye shows it, the eye of the one shown hides the layer); its menu exports it
    /// alone or opens it as a layer of its own, and a date dragged out leaves the series. Where they are drawn.
    fn step_rows(
        &mut self,
        ui: &mut Ui,
        i: usize,
        info: &janus_cube::CubeInfo,
        is_active: bool,
        acts: &mut Vec<Act>,
    ) -> Rect {
        let d = if is_active { &self.display } else { &self.layers[i].disp };
        let (t_now, cmap) = (d.t, d.cmap[janus_gpu::Mode::Value as usize]);
        let layer_visible = self.layers[i].visible;
        let noun = if info.stack || info.spectral { "band" } else { "date" };
        let all = self.contents.shows(&self.layers[i].name);
        let scroll = is_active && std::mem::take(&mut self.contents.scroll_step);
        let row_h = ui.text_style_height(&egui::TextStyle::Body) + 14.0;
        egui::ScrollArea::vertical()
            .id_salt(("steps", info.id))
            .max_height(row_h * 10.0)
            .auto_shrink([false, true])
            .show(ui, |ui| {
                for (t, l) in info.layers.iter().enumerate() {
                    if !all && !self.contents.shows(&l.label) {
                        continue;
                    }
                    let can_open = step_input(info, t).is_some();
                    let detachable = can_open && crate::split::inputs_without(info, t).is_some();
                    let mut shown = layer_visible && t == t_now;
                    let r = Row {
                        name: &l.label,
                        detail: String::new(),
                        badge: if info.stack { format!("{}", t + 1) } else { String::new() },
                        active: is_active && t == t_now,
                        selected: false,
                        warn: None,
                        indent: 18.0,
                        swatch: Swatch::Ramp(cmap),
                        fold: None,
                    };
                    ui.push_id(("step", i, t), |ui| {
                        let out = row(ui, Some(&mut shown), &r);
                        if out.visible_changed {
                            acts.push(if shown { Act::ShowStep(i, t) } else { Act::HideLayer(i) });
                        }
                        let resp = out.row.on_hover_text(format!(
                            "{} {} of {}: {}\nClick, or its eye: shown on the map (one {noun} at a time).\nIts menu: \
                             export it alone, or open it as a layer of its own.{}",
                            if info.stack || info.spectral { "Band" } else { "Date" },
                            t + 1,
                            info.t(),
                            l.label,
                            if detachable {
                                format!(
                                    "\nDrag it out of the series: a layer of its own, the series without this {noun}."
                                )
                            } else {
                                String::new()
                            }
                        ));
                        if scroll && t == t_now {
                            resp.scroll_to_me(None);
                        }
                        if resp.clicked() && !(is_active && t == t_now && layer_visible) {
                            acts.push(Act::ShowStep(i, t));
                        }
                        let mut menu = |ui: &mut Ui| {
                            if ui.button("Show on the map").clicked() {
                                acts.push(Act::ShowStep(i, t));
                                ui.close();
                            }
                            ui.menu_button(format!("Export this {noun}"), |ui| {
                                for (label, kind) in STEP_EXPORTS {
                                    if ui.button(label).clicked() {
                                        acts.push(Act::ExportStep(i, t, kind));
                                        ui.close();
                                    }
                                }
                            });
                            if ui
                                .add_enabled(can_open, egui::Button::new("Open as a layer of its own"))
                                .on_hover_text(format!("This {noun} alone, as a new layer (an image of one {noun})"))
                                .clicked()
                            {
                                acts.push(Act::OpenStep(i, t));
                                ui.close();
                            }
                        };
                        resp.context_menu(&mut menu);
                        egui::Popup::menu(&out.more).show(&mut menu);
                        // dragged out of the series: it leaves it (contents_ui sees where it is let go)
                        if detachable && resp.drag_started() {
                            resp.dnd_set_drag_payload(DraggedStep { id: info.id, t, label: l.label.clone() });
                        }
                    });
                }
            })
            .inner_rect
    }

    /// The active series' row in Layers unfolded (its dates or bands listed).
    pub(crate) fn active_unfolded(&self) -> bool {
        self.session
            .as_ref()
            .is_some_and(|s| self.contents.is_open(&format!("s{}", s.info.id), unfolded_at_first(&s.info)))
    }

    /// Tab unfolds and folds the active series' dates (a stack's bands) in Layers; up and down walk the list as it is
    /// drawn (see `step_list`).
    pub(crate) fn step_shortcuts(&mut self, ctx: &egui::Context) {
        use crate::keybindings::Action;
        if let Some(info) = self.session.as_ref().map(|s| s.info.clone())
            && info.t() >= 2
            && self.layers.get(self.active).is_some_and(|l| !l.canvas)
            && self.kb_consume(ctx, Action::ToggleSeriesFold)
        {
            self.contents.toggle(&format!("s{}", info.id), unfolded_at_first(&info));
        }
        if self.palette.open {
            return;
        }
        let up = self.kb_consume(ctx, Action::PrevLayer);
        let down = self.kb_consume(ctx, Action::NextLayer);
        if up != down {
            self.step_list(if down { 1 } else { -1 }, ctx);
        }
    }

    /// Up (-1) and down (1) move one row in Layers, as drawn: on the active series unfolded, its dates first (the
    /// layer shown, as a click on a date), then the row above or below. A row is what a plain click on it does: the
    /// layer selected alone, a series made active too. Group headers, web maps and the basemap are not visited (a
    /// click on them selects no layer), nor the rows of a folded group or a filter hides. No wrap at the ends.
    fn step_list(&mut self, dir: i64, ctx: &egui::Context) {
        let active = self
            .session
            .as_ref()
            .filter(|_| self.layers.get(self.active).is_some_and(|l| !l.canvas))
            .map(|s| Sel::Series(s.info.id));
        // the row now: the one selected alone (a series only if it is the active one), else the active series
        let c = &self.contents;
        let cur = (c.selected.len() == 1)
            .then(|| c.selected.iter().next().copied())
            .flatten()
            .filter(|s| !matches!(s, Sel::Series(_)) || Some(*s) == active)
            .or(active);
        if cur.is_some()
            && cur == active
            && let Some(info) = self.session.as_ref().map(|s| s.info.clone())
            && info.t() >= 2
            && self.active_unfolded()
        {
            let (n, t0) = (info.t() as i64, self.display.t as i64);
            let t = self.display.step_date(&info, self.display.t, dir);
            // a step that wraps round (or leaves the dates) is the end of them: on to the next row
            if (dir > 0 && t > t0 && t < n) || (dir < 0 && t < t0 && t >= 0) {
                self.set_date(t as usize);
                self.layers[self.active].visible = true;
                self.map.dirty = true;
                self.contents.scroll_step = true;
                return;
            }
        }
        let Some(next) = next_row(&self.contents.order, cur, dir) else { return };
        self.contents.click(next, egui::Modifiers::NONE);
        self.contents.scroll_to = Some(next);
        if matches!(next, Sel::Series(_))
            && let Some(i) = (0..self.layers.len()).find(|&i| self.sel_of(Item::Series(i)) == Some(next))
            && i != self.active
        {
            self.set_active(i, ctx);
        }
        self.map.dirty = true;
    }

    /// A series' date being dragged: what letting it go does, by the pointer; let go outside the series' rows, it
    /// leaves the series (anywhere else: the list, the map), Escape or let go on them, nothing.
    fn drag_step_out(&mut self, ctx: &egui::Context, acts: &mut Vec<Act>) {
        let Some(p) = egui::DragAndDrop::payload::<DraggedStep>(ctx) else { return };
        let Some(at) = ctx.pointer_latest_pos() else { return };
        let inside = self.contents.step_areas.iter().any(|(id, r)| *id == p.id && r.contains(at));
        if ctx.input(|i| i.pointer.any_released()) {
            egui::DragAndDrop::clear_payload(ctx);
            if !inside {
                acts.push(Act::Detach(p.id, p.t));
            }
            return;
        }
        let text = if inside {
            format!("{}: drag it out of the series", p.label)
        } else {
            format!("Let go: {} a layer of its own", p.label)
        };
        let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Tooltip, egui::Id::new("detach a date")));
        let style = ctx.global_style();
        let galley = painter.layout_no_wrap(
            text,
            egui::TextStyle::Body.resolve(&style),
            if inside { style.visuals.weak_text_color() } else { style.visuals.strong_text_color() },
        );
        let r = Rect::from_min_size(at + vec2(14.0, 10.0), galley.size() + vec2(12.0, 6.0));
        painter.rect(
            r,
            4.0,
            style.visuals.window_fill,
            Stroke::new(1.0, if inside { style.visuals.window_stroke.color } else { theme::accent() }),
            egui::StrokeKind::Inside,
        );
        painter.galley(r.min + vec2(6.0, 3.0), galley, Color32::WHITE);
        ctx.set_cursor_icon(egui::CursorIcon::Grabbing);
    }

    /// Layer i shown at date (band) t: made active and visible.
    fn show_step(&mut self, i: usize, t: usize, ctx: &egui::Context) {
        if i != self.active {
            self.set_active(i, ctx);
        }
        self.set_date(t);
        self.layers[i].visible = true;
        self.map.dirty = true;
    }

    /// Date (band) t of layer i opened as a layer of its own, named after both.
    fn open_step_as_layer(&mut self, i: usize, t: usize, ctx: &egui::Context) {
        let info = if i == self.active {
            self.session.as_ref().map(|s| s.info.clone())
        } else {
            self.layers[i].session.as_ref().map(|s| s.info.clone())
        };
        let Some((input, sel)) = info.as_ref().and_then(|info| step_input(info, t)) else { return };
        if self.opening.is_some() {
            return;
        }
        let mut o = crate::session::Opening::start_with(vec![input], true, sel, ctx);
        o.name = info.map(|info| format!("{} [{}]", self.layers[i].name, info.layers[t].label));
        self.opening = Some(o);
    }

    /// A map a run made: a layer of its own (its eye, its place in the order, its group), the series it was computed
    /// on only named; unfolded, its colours. A click selects it, and the Pixel values panel describes it.
    fn result_row(&mut self, ui: &mut Ui, k: usize, place: (usize, usize, usize), acts: &mut Vec<Act>) {
        let pos = place.0;
        if !self.contents.shows(&self.zeit.results[k].name) && !self.contents.shows(&self.zeit.results[k].source) {
            return;
        }
        let me = Sel::Result(self.zeit.results[k].id);
        self.contents.drawing.push(me);
        let selected = self.contents.selected.contains(&me);
        let closes = self.contents.closes_selection(me);
        let extra = self.row_extras(me);
        let key = format!("r{}", self.zeit.results[k].path);
        let open = self.contents.is_open(&key, false);
        let indent = self.contents.indent;
        let many = self.zeit.results.len() > 1;
        let remove_all = self.kb_all(crate::keybindings::Action::RemoveLayer);
        let remove_key = self.kb_label(crate::keybindings::Action::RemoveLayer);
        let r = &mut self.zeit.results[k];
        let mut fold_clicked = false;
        ui.push_id(("result", r.id), |ui| {
            let what = if r.classes.is_empty() { r.unit.clone() } else { format!("{} classes", r.classes.len()) };
            let row_def = Row {
                name: &r.name,
                detail: match (what.is_empty(), r.source.is_empty()) {
                    (_, true) => what,
                    (true, false) => format!("of {}", r.source),
                    (false, false) => format!("{what}, of {}", r.source),
                },
                badge: if r.preview { "preview".into() } else { String::new() },
                active: false,
                selected,
                warn: (!r.place.note.is_empty()).then(|| r.place.note.clone()),
                indent,
                swatch: Swatch::Ramp(r.cmap),
                fold: Some(open),
            };
            let out = row(ui, Some(&mut r.visible), &row_def);
            if out.visible_changed {
                self.map.dirty = true;
            }
            fold_clicked = out.fold_clicked;
            let out_row = out.row.on_hover_text(if remove_all.is_empty() {
                format!(
                    "{}\nComputed on {}: a layer of its own (hiding or closing that series leaves it).\nClick: select it \
                     (its values and histogram in Pixel values). Drag: reorder.",
                    r.path,
                    if r.source.is_empty() { "a series" } else { &r.source }
                )
            } else {
                format!(
                    "{}\nComputed on {}: a layer of its own (hiding or closing that series leaves it).\nClick: select it \
                     (its values and histogram in Pixel values). Drag: reorder. {remove_all}: remove the ones \
                     selected (the files stay on disk).",
                    r.path,
                    if r.source.is_empty() { "a series" } else { &r.source }
                )
            });
            self.contents.scroll_if_moved_to(me, &out_row);
            select_on_click(ui, &out_row, &out.more, me, &mut self.contents);
            drag_to_reorder(ui, &out_row, pos, acts);
            let mut menu = |ui: &mut Ui| {
                if ui.add(egui::Slider::new(&mut r.opacity, 0.0..=1.0).text("opacity").fixed_decimals(2)).changed() {
                    self.map.dirty = true;
                }
                if ui
                    .add_enabled(many, egui::Button::new("Show only this map"))
                    .on_hover_text("Every other map of the runs hidden")
                    .clicked()
                {
                    acts.push(Act::SoloResult(k));
                    ui.close();
                }
                ui.separator();
                move_menu(ui, place, acts);
                group_items(ui, me, &extra, acts);
                ui.separator();
                if ui.button("Properties...").on_hover_text("Its file when saved, else its grid").clicked() {
                    acts.push(Act::PropertiesResult(k));
                    ui.close();
                }
                if ui.button("Save as GeoTIFF...").clicked() {
                    acts.push(Act::SaveResult(k));
                    ui.close();
                }
                if ui.button("Save all outputs of its run...").clicked() {
                    acts.push(Act::SaveRun(k));
                    ui.close();
                }
                if ui
                    .button("Polygonize...")
                    .on_hover_text("Its patches as polygons (value, class, area in ha...) in a GeoPackage")
                    .clicked()
                {
                    acts.push(Act::Polygonize(me));
                    ui.close();
                }
                if ui
                    .button("Area by value...")
                    .on_hover_text(
                        "The area (ha, km², %) of each value or class, a map of years by year (Analysis > Areas)",
                    )
                    .clicked()
                {
                    acts.push(Act::Areas(r.id));
                    ui.close();
                }
                ui.separator();
                provenance_items(ui, &r.run, acts);
                ui.separator();
                close_item(ui, "Remove from the map", &remove_key, closes, Act::RemoveResult(k), acts);
            };
            out_row.context_menu(&mut menu);
            egui::Popup::menu(&out.more).show(&mut menu);
            if !open {
                return;
            }
            ui.indent("result details", |ui| {
                ui.add_space(0.0);
                ui.horizontal(|ui| {
                    ui.add_space(16.0 + indent);
                    ui.vertical(|ui| crate::zeit::result_details_ui(ui, r, &mut self.map.dirty));
                });
            });
        });
        if fold_clicked {
            self.contents.toggle(&key, false);
        }
    }

    /// A vector layer written as GeoPackage, GeoJSON, Shapefile or CSV (by the extension chosen).
    fn export_vector(&mut self, li: usize) {
        let Some(v) = self.vectors.get(li) else { return };
        let stem =
            std::path::Path::new(&v.data.path).file_stem().map_or("layer".into(), |s| s.to_string_lossy().into_owned());
        let Some(to) = rfd::FileDialog::new()
            .add_filter("GeoPackage", &["gpkg"])
            .add_filter("GeoJSON", &["geojson"])
            .add_filter("Shapefile", &["shp"])
            .add_filter("CSV (lon, lat and the fields)", &["csv"])
            .set_file_name(format!("{stem}.gpkg"))
            .save_file()
        else {
            return;
        };
        let path = to.to_string_lossy().into_owned();
        if let Err(e) = write_vector_table(&path, &v.data, &[], &|_, _| String::new()) {
            self.error_popup = Some(e);
        }
    }
}

/// A result's provenance items (provenance.rs), for the run in folder `run`: shown only when it has one.
fn provenance_items(ui: &mut Ui, run: &str, acts: &mut Vec<Act>) {
    let has = !run.is_empty() && std::path::Path::new(run).join(crate::provenance::FILE).is_file();
    let tip = "Made by a Janus before 1.6, or not by a run: no provenance.json in its folder";
    let mut item = |label: &str, hover: &str, act: Act| {
        let b = ui.add_enabled(has, egui::Button::new(label));
        if if has { b.on_hover_text(hover) } else { b.on_disabled_hover_text(tip) }.clicked() {
            acts.push(act);
            ui.close();
        }
    };
    item(
        "Provenance...",
        "The tool, versions, when and how long, the series read, the scope, the parameters, the files written",
        Act::Provenance(run.to_string()),
    );
    item(
        "Run again with these parameters...",
        "The tool's window with the run's parameters and scope",
        Act::RunAgain(run.to_string()),
    );
    item(
        "Python of the run...",
        "The run's Python in the history's editor: read it, copy it, save it as a .py or a notebook",
        Act::CopyRunPython(run.to_string()),
    );
    if ui.button("Open folder").on_hover_text(run).clicked() {
        acts.push(Act::OpenFolder(run.to_string()));
        ui.close();
    }
}

/// A list's title, small and in capitals, with `right` (a count) at its end.
fn list_header(ui: &mut Ui, title: &str, right: &str) -> Response {
    ui.horizontal(|ui| {
        ui.add_space(2.0);
        ui.label(RichText::new(title.to_uppercase()).small().strong().color(ui.visuals().weak_text_color()));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.add_space(4.0);
            ui.label(RichText::new(right).small().weak());
        });
    })
    .response
}

/// A click on a layer's row selects it (Ctrl: adds or takes it, Shift: the run from the last one clicked); a right
/// click, or its menu's button, on a row out of the selection selects it alone.
fn select_on_click(ui: &Ui, row: &Response, more: &Response, me: Sel, contents: &mut ContentsUi) {
    if row.clicked() {
        contents.click(me, ui.input(|i| i.modifiers));
    } else if (row.secondary_clicked() || more.clicked()) && !contents.selected.contains(&me) {
        contents.click(me, egui::Modifiers::NONE);
    }
}

/// A row's Close (Remove) item with its active keybinding: the selection when the row is in it with others.
fn close_item(ui: &mut Ui, label: &str, key: &str, closes: Option<usize>, alone: Act, acts: &mut Vec<Act>) {
    let text = closes.map_or(label.to_string(), |n| format!("{label} the {n} selected"));
    if ui.add(egui::Button::new(text).shortcut_text(key)).clicked() {
        acts.push(if closes.is_some() { Act::RemoveSelected } else { alone });
        ui.close();
    }
}

/// A row dragged onto another: moved to its place in the drawing order (a line shows where it goes).
pub(crate) fn drag_to_reorder(ui: &Ui, row: &Response, pos: usize, acts: &mut Vec<Act>) {
    if row.drag_started() {
        row.dnd_set_drag_payload(Dragged(pos));
    }
    if let Some(from) = row.dnd_hover_payload::<Dragged>()
        && from.0 != pos
    {
        let y = if from.0 < pos { row.rect.top() } else { row.rect.bottom() };
        ui.painter().hline(row.rect.x_range(), y, Stroke::new(2.0, theme::accent()));
    }
    if let Some(from) = row.dnd_release_payload::<Dragged>() {
        acts.push(Act::Move(from.0, pos));
    }
}

/// What a row's menu needs of the panel beyond its layer: the style copied (if this kind of layer takes it), the
/// saved styles it takes, how many layers a paste or a group takes, its group.
struct RowExtras {
    paste: bool,
    saved: Vec<String>,
    targets: usize,
    group: Option<u32>,
}

impl State {
    fn row_extras(&self, me: Sel) -> RowExtras {
        use crate::style::LayerStyle;
        let c = &self.contents;
        let fits = |st: &LayerStyle| {
            matches!((me, st), (Sel::Series(_), LayerStyle::Series(_)) | (Sel::Vector(_), LayerStyle::Vector(_)))
        };
        RowExtras {
            paste: c.style_clip.as_ref().is_some_and(fits),
            saved: self.saved_styles_for(me).into_iter().map(|s| s.0).collect(),
            targets: if c.selected.contains(&me) { c.selected.len().max(1) } else { 1 },
            group: self.group_of(me),
        }
    }

    /// Group `g`'s row over its `n` layers (the top one at `pos` in the drawing order): its eye shows or hides
    /// them all, its fold hides their rows, a click selects them, a row dropped on it joins it; whether it is
    /// unfolded.
    fn group_row(&mut self, ui: &mut Ui, g: u32, n: usize, pos: usize, acts: &mut Vec<Act>) -> bool {
        let Some(name) = self.groups.iter().find(|x| x.id == g).map(|x| x.name.clone()) else { return true };
        let key = format!("g{g}");
        let open = self.contents.is_open(&key, true);
        let mut visible = self.group_visible(g);
        let layers = format!("{n} layer{}", if n == 1 { "" } else { "s" });
        ui.push_id(("group", g), |ui| {
            let r = Row {
                name: &name,
                detail: String::new(),
                badge: layers.clone(),
                active: false,
                selected: false,
                warn: None,
                indent: 0.0,
                swatch: Swatch::Group,
                fold: Some(open),
            };
            let out = row(ui, Some(&mut visible), &r);
            if out.visible_changed {
                acts.push(Act::GroupVisible(g, visible));
            }
            if out.fold_clicked {
                self.contents.toggle(&key, true);
            }
            let out_row = out.row.on_hover_text(
                "A group: its eye shows or hides its layers, its arrow folds them.\nClick: select its layers. Drop a \
                 row on it: the layer joins the group.",
            );
            if out_row.clicked() {
                acts.push(Act::SelectGroup(g));
            }
            if out_row.double_clicked() {
                self.contents.toggle(&key, true);
            }
            if let Some(from) = out_row.dnd_hover_payload::<Dragged>()
                && from.0 != pos
            {
                ui.painter().hline(out_row.rect.x_range(), out_row.rect.bottom(), Stroke::new(2.0, theme::accent()));
            }
            if let Some(from) = out_row.dnd_release_payload::<Dragged>() {
                acts.push(Act::Drop(from.0, pos));
            }
            let groups = &mut self.groups;
            let renaming = &mut self.contents.group_name;
            let mut menu = |ui: &mut Ui| {
                let text = renaming.get_or_insert_with(|| (g, name.clone()));
                if text.0 != g {
                    *text = (g, name.clone());
                }
                ui.horizontal(|ui| {
                    ui.label("Name");
                    let r =
                        ui.add(egui::TextEdit::singleline(&mut text.1).desired_width(crate::fit::scaled(ui, 140.0)));
                    if r.changed()
                        && !text.1.trim().is_empty()
                        && let Some(gr) = groups.iter_mut().find(|x| x.id == g)
                    {
                        gr.name = text.1.trim().to_string();
                    }
                });
                if ui.button("Select its layers").clicked() {
                    acts.push(Act::SelectGroup(g));
                    ui.close();
                }
                ui.menu_button("Move", |ui| {
                    for (label, top) in [("To the top", true), ("To the bottom", false)] {
                        if ui.button(label).clicked() {
                            acts.push(Act::MoveGroup(g, top));
                            ui.close();
                        }
                    }
                });
                ui.separator();
                if ui.button("Ungroup").on_hover_text("The layers stay where they are").clicked() {
                    acts.push(Act::Ungroup(g));
                    ui.close();
                }
                if ui.button(format!("Close its {layers}")).clicked() {
                    acts.push(Act::CloseGroup(g));
                    ui.close();
                }
            };
            out_row.context_menu(&mut menu);
            egui::Popup::menu(&out.more).show(&mut menu);
        });
        open
    }
}

/// A series' Blend submenu; whether the mode changed.
fn blend_menu(ui: &mut Ui, blend: &mut janus_gpu::Blend) -> bool {
    let mut changed = false;
    ui.menu_button(format!("Blend: {}", blend.name()), |ui| {
        for b in janus_gpu::Blend::ALL {
            changed |= ui.radio_value(blend, b, b.name()).changed();
        }
    })
    .response
    .on_hover_text(
        "How its colours combine with the layers under it: Multiply darkens by them, Screen lightens,\nAdd sums, \
         Darken and Lighten keep the darker or the lighter (with its opacity)",
    );
    changed
}

/// A row's Style submenu: copy its style, paste the one copied (on the layers selected), the saved styles, save
/// its own under a name.
fn style_menu(ui: &mut Ui, me: Sel, x: &RowExtras, name: &mut String, acts: &mut Vec<Act>) {
    ui.menu_button("Style", |ui| {
        if ui.button("Copy style").on_hover_text("Its colours, range, mode, opacity, blend and classes").clicked() {
            acts.push(Act::CopyStyle(me));
            ui.close();
        }
        let paste =
            if x.targets > 1 { format!("Paste style on the {} selected", x.targets) } else { "Paste style".into() };
        if ui.add_enabled(x.paste, egui::Button::new(paste)).clicked() {
            acts.push(Act::PasteStyle(me));
            ui.close();
        }
        ui.separator();
        if x.saved.is_empty() {
            ui.weak("No saved styles");
        }
        for s in &x.saved {
            ui.horizontal(|ui| {
                if ui.button(s).on_hover_text("Give it this saved style").clicked() {
                    acts.push(Act::ApplySaved(me, s.clone()));
                    ui.close();
                }
                if ui.small_button("x").on_hover_text("Delete this saved style").clicked() {
                    acts.push(Act::DeleteSaved(s.clone()));
                }
            });
        }
        ui.separator();
        ui.horizontal(|ui| {
            let r =
                ui.add(egui::TextEdit::singleline(name).hint_text("name").desired_width(crate::fit::scaled(ui, 110.0)));
            let enter = r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            if (ui.add_enabled(!name.trim().is_empty(), egui::Button::new("Save style")).clicked() || enter)
                && !name.trim().is_empty()
            {
                acts.push(Act::SaveStyle(me, std::mem::take(name).trim().to_string()));
                ui.close();
            }
        });
    });
}

/// A row's group items: the layers selected made a group, or the row out of its group.
fn group_items(ui: &mut Ui, me: Sel, x: &RowExtras, acts: &mut Vec<Act>) {
    let n = x.targets;
    let label = if n > 1 { format!("Group the {n} selected") } else { "Make a group of it".to_string() };
    if ui.button(label).on_hover_text("Next to each other in the drawing order, under a row of their own").clicked() {
        acts.push(Act::GroupSelected);
        ui.close();
    }
    if x.group.is_some() && ui.button("Out of its group").clicked() {
        acts.push(Act::LeaveGroup(me));
        ui.close();
    }
}

/// A row's Move menu: `place` is its place in the drawing order, the lowest a layer can go and the top.
pub(crate) fn move_menu(ui: &mut Ui, place: (usize, usize, usize), acts: &mut Vec<Act>) {
    let (pos, lo, top) = place;
    ui.menu_button("Move", |ui| {
        for (label, ok, to) in [
            ("To the top", pos < top, top),
            ("Up", pos < top, pos + 1),
            ("Down", pos > lo, pos.saturating_sub(1)),
            ("To the bottom", pos > lo, lo),
        ] {
            if ui.add_enabled(ok, egui::Button::new(label)).clicked() {
                acts.push(Act::Move(pos, to));
                ui.close();
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::Modifiers;

    /// The list's selection as a file manager's: a click, Ctrl + click, Shift + click (a run from the last click).
    #[test]
    fn selection_by_clicks() {
        let rows = [Sel::Series(1), Sel::Vector(7), Sel::Series(2), Sel::Series(3)];
        let mut c = ContentsUi { order: rows.to_vec(), ..Default::default() };
        let sel = |c: &ContentsUi| rows.iter().filter(|r| c.selected.contains(r)).copied().collect::<Vec<_>>();
        c.click(rows[1], Modifiers::NONE);
        assert!(c.focused);
        assert_eq!(sel(&c), [rows[1]]);
        c.click(rows[3], Modifiers::COMMAND);
        assert_eq!(sel(&c), [rows[1], rows[3]]);
        c.click(rows[1], Modifiers::COMMAND);
        assert_eq!(sel(&c), [rows[3]]);
        // the run from the last one clicked (rows[1], taken off) to this one
        c.click(rows[3], Modifiers::SHIFT);
        assert_eq!(sel(&c), [rows[1], rows[2], rows[3]]);
        c.click(rows[0], Modifiers::NONE);
        c.click(rows[2], Modifiers::SHIFT);
        assert_eq!(sel(&c), [rows[0], rows[1], rows[2]]);
        assert_eq!(c.closes_selection(rows[1]), Some(3));
        assert_eq!(c.closes_selection(rows[3]), None);
    }

    /// Up and down on the list: the row above or below, none past an end, the ends for a row not on it.
    #[test]
    fn next_row_walks_the_list() {
        let rows = [Sel::Series(1), Sel::Vector(2), Sel::Result(3)];
        assert_eq!(next_row(&rows, Some(rows[0]), 1), Some(rows[1]));
        assert_eq!(next_row(&rows, Some(rows[1]), -1), Some(rows[0]));
        assert_eq!(next_row(&rows, Some(rows[2]), 1), None);
        assert_eq!(next_row(&rows, Some(rows[0]), -1), None);
        assert_eq!(next_row(&rows, Some(Sel::Vector(9)), 1), Some(rows[0]));
        assert_eq!(next_row(&rows, None, -1), Some(rows[2]));
        assert_eq!(next_row(&[], None, 1), None);
    }
}
