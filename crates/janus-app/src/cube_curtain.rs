//! The 3D cube's curtain (a child of cube_view.rs): the map's transect as a wall in the block, over the image of the
//! date shown, to see what happens through time along a line on the ground (cube3d.rs draws it).

use std::time::Duration;

use egui::{Align2, Color32, Pos2, Rect, Shape, Stroke, Ui, vec2};
use janus_cube::CubeInfo;
use janus_gpu::cube3d::MAX_WALL;

use super::Scene;
use super::place::Grid;
use crate::app::State;
use crate::map::body_font;
use crate::transect::{LINE, Transect, clip_segment};

pub struct Curtain {
    /// asked for (without a transect the block stays whole)
    pub on: bool,
    /// where the button was drawn last (the self-test's pointer)
    pub seen: Rect,
}

impl Default for Curtain {
    fn default() -> Self {
        Curtain { on: false, seen: Rect::NOTHING }
    }
}

/// The transect of the image `info`, its vertices in the voxels of `grid` and few enough to be drawn; None without one.
pub fn line(transect: &Transect, info: &CubeInfo, grid: Grid) -> Option<Vec<[f32; 2]>> {
    if !transect.on || transect.cube != info.id || transect.pts.len() < 2 {
        return None;
    }
    let points: Vec<[f32; 2]> = transect.pts.iter().map(|p| grid.point(*p)).collect();
    Some(simplified(points, MAX_WALL))
}

/// The line with `most` stretches at most (Douglas-Peucker, the tolerance growing until it fits), its ends kept.
fn simplified(points: Vec<[f32; 2]>, most: usize) -> Vec<[f32; 2]> {
    let mut out = points.clone();
    let mut tolerance = 0.25f32;
    while out.len() > most + 1 {
        out = douglas_peucker(&points, tolerance);
        tolerance *= 1.5;
    }
    out
}

fn douglas_peucker(points: &[[f32; 2]], tolerance: f32) -> Vec<[f32; 2]> {
    let n = points.len();
    let mut keep = vec![false; n];
    (keep[0], keep[n - 1]) = (true, true);
    let mut open = vec![(0, n - 1)];
    while let Some((i, j)) = open.pop() {
        let (a, b) = (points[i], points[j]);
        let e = [b[0] - a[0], b[1] - a[1]];
        let square = e[0] * e[0] + e[1] * e[1];
        // the distance to the segment (a loop's ends may meet)
        let far = |p: [f32; 2]| {
            let s = (((p[0] - a[0]) * e[0] + (p[1] - a[1]) * e[1]) / square.max(1e-12)).clamp(0.0, 1.0);
            (p[0] - a[0] - e[0] * s).hypot(p[1] - a[1] - e[1] * s)
        };
        let worst = (i + 1..j).map(|k| (k, far(points[k]))).max_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((k, distance)) = worst
            && distance > tolerance
        {
            keep[k] = true;
            open.extend([(i, k), (k, j)]);
        }
    }
    points.iter().zip(keep).filter_map(|(&p, keep)| keep.then_some(p)).collect()
}

/// The line at the foot of the wall with its ends named as on the map (from above, where the wall is not seen, all
/// there is of it), and the date shown across the wall.
pub(super) fn draw_line(painter: &egui::Painter, scene: &Scene, at: &dyn Fn([f32; 3]) -> Pos2) {
    let Some(wall) = &scene.wall else { return };
    let (lo, hi) = (scene.place.crop.lo.map(|v| v as f32), scene.place.crop.hi.map(|v| v as f32));
    let along = |z: f32, width: f32, color: Color32| {
        for ends in wall.windows(2) {
            // (what of it is in the crop)
            let [mut a, mut b] = [ends[0], ends[1]].map(|p| [f64::from(p[0] - lo[0]), f64::from(p[1] - lo[1])]);
            if !clip_segment(&mut a, &mut b, f64::from(hi[0] - lo[0]), f64::from(hi[1] - lo[1])) {
                continue;
            }
            let s = [a, b].map(|p| at([p[0] as f32 + lo[0], p[1] as f32 + lo[1], z]));
            painter.add(Shape::line(s.to_vec(), Stroke::new(width + 1.5, Color32::from_black_alpha(160))));
            painter.add(Shape::line(s.to_vec(), Stroke::new(width, color)));
        }
    };
    along(lo[2], 1.5, LINE);
    let top = scene.top() as f32;
    if let Some(z) = scene.mark.map(|m| m as f32 + 0.5).filter(|&z| z > lo[2] && z < top) {
        along(z, 1.5, Color32::WHITE);
    }
    let font = body_font(painter);
    for (p, name) in [(wall.first(), "A"), (wall.last(), "B")] {
        let Some(p) = p.filter(|p| (0..2).all(|k| p[k] >= lo[k] && p[k] <= hi[k])) else { continue };
        let p = at([p[0], p[1], lo[2]]);
        painter.circle_filled(p, 3.5, LINE);
        painter.circle_stroke(p, 3.5, Stroke::new(1.0, Color32::from_black_alpha(220)));
        // (under the point, or over it where the room ends)
        let below = p.y + 6.0 + 1.3 * font.size <= painter.clip_rect().bottom();
        let (align, by) = if below { (Align2::CENTER_TOP, 6.0) } else { (Align2::CENTER_BOTTOM, -5.0) };
        painter.text(p + vec2(0.0, by), align, name, font.clone(), Color32::from_black_alpha(220));
        painter.text(p + vec2(-1.0, by - 1.0), align, name, font.clone(), LINE);
    }
}

impl State {
    /// A transect was made while the cube is looked at: its panel, which opens in front, goes behind the cube's.
    pub(crate) fn cube_stays_in_front(&mut self) {
        let seen = self.cube_view.drawn.is_some_and(|d| d.elapsed() < Duration::from_millis(500));
        if seen && self.analysis.show && !self.cube_view.own_window {
            self.analysis.focus = true;
        }
    }

    /// The curtain's button, among what is shown.
    pub(super) fn cube_curtain_controls(&mut self, ui: &mut Ui, info: Option<&CubeInfo>) {
        let has = info.is_some_and(|i| line(&self.transect, i, Grid::whole(i.width, i.height, [1; 2])).is_some());
        let stack = info.is_some_and(|i| i.stack);
        let curtain = &mut self.cube_view.curtain;
        let mut on = curtain.on && has;
        let button = ui
            .add_enabled_ui(has, |ui| ui.toggle_value(&mut on, "Curtain"))
            .inner
            .on_hover_text(if stack {
                "The map's transect as a wall in the block: the bands along that line. The image of the band\n\
                 shown is on the floor, seen from above."
            } else {
                "The map's transect as a wall in the block: what happens along that line through time. The image\n\
                 of the date shown is on the floor, seen from above."
            })
            .on_disabled_hover_text("No transect: Ctrl + drag on the map draws one");
        curtain.seen = button.rect;
        if button.changed() {
            curtain.on = on;
        }
    }

    /// For the self-test: whether the block is drawn as a curtain.
    pub(crate) fn cube_test_walled(&mut self, ctx: &egui::Context) -> Option<bool> {
        Some(self.cube_scene(ctx)?.wall.is_some())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use janus_gpu::cube3d::{self, Paint, Quantity, Show, Surface, Voxels};

    #[test]
    fn a_long_line_is_simplified() {
        // a wavy line of 1000 vertices
        let points: Vec<[f32; 2]> = (0..1000).map(|i| [i as f32 * 0.5, (i as f32 * 0.1).sin() * 20.0]).collect();
        let out = simplified(points.clone(), MAX_WALL);
        assert!(out.len() <= MAX_WALL + 1 && out.len() > 2, "{}", out.len());
        assert_eq!((out[0], out[out.len() - 1]), (points[0], points[999]));
        // a short one as it is
        assert_eq!(simplified(points[..9].to_vec(), MAX_WALL), &points[..9]);
        // closed, and of one point over and over
        let round: Vec<[f32; 2]> =
            (0..=200).map(|i| (i as f32 * std::f32::consts::TAU / 200.0).sin_cos()).map(|(s, c)| [s, c]).collect();
        assert!(simplified(round, 4).len() <= 5);
        assert!(simplified(vec![[1.0, 1.0]; 100], 4).len() <= 5);
    }

    #[test]
    fn a_point_of_the_wall_gives_its_voxel() {
        // 10 x 8 pixels, 4 dates: each value says where it is
        let layers: Vec<Vec<f32>> = (0..4).map(|t| (0..80).map(|p| (t * 100 + p) as f32).collect()).collect();
        let layers: Vec<&[f32]> = layers.iter().map(Vec::as_slice).collect();
        let slots = [0, 1, 2, 3];
        let voxels =
            Voxels { w: 10, h: 8, slots: &slots, layers: &layers, refs: &[], pair: [-1; 2], base: &|_, _| f32::NAN };
        let lut = [[0u8; 4]; 256];
        // a line of the image's pixels 0.5 to 9.5 along row 3.5, an overview of the same size
        let wall = [[0.5, 3.5], [9.5, 3.5]];
        let paint = Paint {
            show: Show::Values,
            of: Quantity::Value,
            range: [0.0, 1.0],
            lut: &lut,
            classes: None,
            rgb: None,
            bg: [0.0; 4],
            cut: None,
            crop: None,
            filter: None,
            dim: false,
            wall: Some(&wall),
            floor: Some(2),
            first: None,
            ranges: None,
        };
        // from the south, level: the point at column 6, slot 2
        let hit = cube3d::walk(&voxels, &paint, [6.25, 20.0, 2.5], [1e-6, -1.0, 1e-6]).unwrap();
        assert_eq!((hit.x, hit.y, hit.z, hit.date, hit.value), (6, 3, 2, 2, 236.0));
        assert!(matches!(hit.surface, Surface::Wall { stretch: 0, along } if (along - 5.75).abs() < 1e-3));
        // beside the line, level: nothing; from above, the floor's image of the date given
        assert!(cube3d::walk(&voxels, &paint, [20.0, 20.0, 2.5], [1e-6, -1.0, 1e-6]).is_none());
        let hit = cube3d::walk(&voxels, &paint, [2.5, 6.5, 10.0], [1e-6, 1e-6, -1.0]).unwrap();
        assert_eq!((hit.x, hit.y, hit.date, hit.value, hit.surface), (2, 6, 2, 262.0, Surface::Floor));
    }
}
