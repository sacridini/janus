//! Beside the 3D cube of classes (a child of cube_view.rs), where a series of numbers has its time profile: each
//! class's area at every date of the block, a stacked bar a date, in the legend's colours. In Change, the area that
//! changed at each date, in the new classes' colours. The counts are the list's (cube_classes.rs).

use egui::{Align2, Color32, Rect, Sense, Stroke, TextStyle, Ui, pos2, vec2};
use janus_cube::CubeInfo;

use super::{Scene, classes, geographic};
use crate::analysis::percent;
use crate::app::State;
use crate::theme;

/// A slot of the block: its classes' voxels, and those with a value.
type Bar = (usize, Vec<(i32, u64)>, u64);

/// The chart's width: 90 points at the default font, larger with the text.
pub fn width(ui: &Ui) -> f32 {
    crate::fit::scaled(ui, 90.0)
}

/// The ground one pixel of the image covers (square metres), at the middle row of `window` (x, y, w, h); None
/// without a CRS to tell.
fn pixel_m2(info: &CubeInfo, window: [usize; 4]) -> Option<f64> {
    let g = info.geo_transform?;
    if info.crs_wkt.is_empty() {
        return None;
    }
    if geographic(&info.crs_wkt) {
        let radius: f64 = 6371007.181;
        let row = window[1] as f64 + window[3] as f64 / 2.0;
        let latitude = (g[3] + g[5] * row).to_radians();
        Some(radius.powi(2) * (g[1].to_radians() * g[5].to_radians()).abs() * latitude.cos().abs())
    } else {
        let srs = gdal::spatial_ref::SpatialRef::from_wkt(&info.crs_wkt).ok()?;
        Some((g[1] * g[5] - g[2] * g[4]).abs() * srs.linear_units().powi(2))
    }
}

/// "123 ha" or "12.3 km2".
fn area_text(m2: f64) -> String {
    if m2 < 1e6 {
        format!("{} ha", crate::validation::fmt_area(m2 / 1e4))
    } else {
        format!("{} km\u{b2}", crate::validation::fmt_area(m2 / 1e6))
    }
}

impl State {
    /// The chart in a room of `size`: a click or a drag on it is the program's date.
    pub(super) fn cube_area_chart(&mut self, ui: &mut Ui, size: egui::Vec2, scene: &Scene) {
        let (room, resp) = ui.allocate_exact_size(size, Sense::click_and_drag());
        let change = scene.of.is_change();
        let font = TextStyle::Body.resolve(ui.style());
        let line = ui.text_style_height(&TextStyle::Body);
        let ink = ui.visuals().text_color();
        let painter = ui.painter_at(room);
        let title = if change { "area\nchanged" } else { "area by\nclass" };
        painter.text(pos2(room.center().x, room.top()), Align2::CENTER_TOP, title, font.clone(), ink);
        let bars = Rect::from_min_max(
            pos2(room.left(), room.top() + 2.0 * line + 2.0),
            pos2(room.right(), room.bottom() - line - 2.0),
        );
        self.cube_view.seen_areas = bars;
        let bg = theme::map_background().map(|v| (v * 255.0).round() as u8);
        painter.rect_filled(bars, 2.0, Color32::from_rgb(bg[0], bg[1], bg[2]));
        let from = scene.place.crop.lo[2] as usize;
        let n = (scene.place.crop.hi[2] as usize - from).max(1);
        let y_of = |slot: f32| bars.bottom() - (slot - from as f32) / n as f32 * bars.height();

        // per slot: the classes' voxels, in the legend's order, and the voxels with a value
        let list = &self.classes.list;
        let kept = |value: i32| list.iter().any(|c| c.value == value && c.visible);
        let (counts, changes) = (self.cube_view.classes.job.ready(), self.cube_view.classes.changes.ready());
        let mut dates: Vec<Bar> = Vec::new();
        let mut step = 1;
        for z in (from..from + n).filter(|&z| scene.axis[z].is_some()) {
            let (parts, valid): (Vec<(i32, u64)>, u64) = if change {
                let Some(c) = changes.filter(|c| c.by_slot.len() == scene.slots.len()) else { break };
                step = c.step;
                let now = list.iter().map(|e| {
                    let of = c.by_slot[z].iter().filter(|(k, _)| k.1 == e.value && classes::asked(scene.pair, **k));
                    (e.value, of.map(|(_, n)| n).sum())
                });
                (now.collect(), c.valid[z])
            } else {
                let Some(c) = counts.filter(|c| c.table.len() == scene.slots.len()) else { break };
                step = c.step;
                let now = list.iter().map(|e| (e.value, c.table[z].get(&e.value).copied().unwrap_or(0)));
                (now.collect(), c.table[z].values().sum())
            };
            dates.push((z, parts.into_iter().filter(|&(v, n)| n > 0 && kept(v)).collect(), valid));
        }
        // the whole width: every value at a date, or the largest change
        let share = |n: u64, valid: u64| n as f64 / valid.max(1) as f64;
        let most = if change {
            let of_date = |d: &Bar| share(d.1.iter().map(|p| p.1).sum(), d.2);
            dates.iter().map(of_date).fold(0.0, f64::max).max(1e-9)
        } else {
            1.0
        };
        let ppp = ui.ctx().pixels_per_point();
        let snap = |y: f32| (y * ppp).round() / ppp;
        let inner = bars.shrink2(vec2(1.0, 0.0));
        let x_of = |v: f64| inner.left() + (v / most).clamp(0.0, 1.0) as f32 * inner.width();
        for (z, parts, valid) in &dates {
            let (foot, head) = (snap(y_of(*z as f32)), snap(y_of(*z as f32 + 1.0)));
            let mut sum = 0.0;
            for &(value, count) in parts {
                let Some(c) = list.iter().find(|c| c.value == value) else { continue };
                let next = sum + share(count, *valid);
                let [r, g, b] = c.color;
                let x = x_of(sum)..=x_of(next);
                painter.rect_filled(Rect::from_x_y_ranges(x, head..=foot), 0.0, Color32::from_rgb(r, g, b));
                sum = next;
            }
        }
        if let Some(slot) = scene.mark.filter(|&m| m >= from && m < from + n) {
            let y = y_of(slot as f32 + 0.5);
            let across = [pos2(bars.left(), y), pos2(bars.right(), y)];
            painter.line_segment(across, Stroke::new(3.0, Color32::from_black_alpha(200)));
            painter.line_segment(across, Stroke::new(1.0, Color32::WHITE));
        }
        if change && !dates.is_empty() {
            let text = painter.layout_no_wrap(percent(most), font, ink);
            painter.galley(pos2(room.right() - text.size().x, bars.bottom() + 2.0), text, ink);
        }

        if resp.hovered() || resp.dragged() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
        }
        let slot_at = |p: egui::Pos2| from as f32 + ((bars.bottom() - p.y) / bars.height().max(1.0)) * n as f32;
        let nearest = |z: f32| {
            let z = (z.max(0.0) as usize).clamp(from, from + n - 1);
            (from..from + n).filter(|&k| scene.axis[k].is_some()).min_by_key(|&k| k.abs_diff(z))
        };
        if (resp.clicked() || resp.dragged())
            && let Some(p) = resp.interact_pointer_pos()
            && let Some(date) = nearest(slot_at(p)).and_then(|k| scene.axis[k])
        {
            self.cube_go_to(ui.ctx(), date);
        }
        let Some(p) = resp.hover_pos().filter(|&p| bars.contains(p)) else { return };
        let Some((k, d)) = nearest(slot_at(p)).and_then(|k| Some((k, scene.axis[k]?))) else { return };
        let mut lines = vec![scene.info.layers[d].label.clone()];
        if let Some((_, parts, valid)) = dates.iter().find(|x| x.0 == k) {
            // the class under the pointer: where its bar ends
            let mut sum = 0.0;
            let under = parts.iter().find(|&&(_, count)| {
                sum += share(count, *valid);
                x_of(sum) >= p.x
            });
            let total: u64 = parts.iter().map(|p| p.1).sum();
            let (what, count) = match under {
                Some(&(value, count)) => (self.classes.name_of(value as f32), count),
                None if change => ("changed in all".to_string(), total),
                None => ("shown in all".to_string(), total),
            };
            lines.push(if change && under.is_some() { format!("changed to {what}") } else { what });
            let mut text = format!("{} of the area with a value", percent(share(count, *valid)));
            let window = scene.grid.window;
            let [w, h, _] = scene.voxels.map(f64::from);
            if let Some(m2) = pixel_m2(&scene.info, window) {
                let voxel = m2 * window[2] as f64 / w * (window[3] as f64 / h);
                text += &format!(", {}", area_text(count as f64 * step as f64 * voxel));
            }
            lines.push(text);
        } else {
            lines.push("counting...".to_string());
        }
        resp.on_hover_text_at_pointer(lines.join("\n"));
    }
}
