//! The date (or band) the map shows, marked on the 3D cube (cube_view.rs): an outline around its slice, and on the
//! rightmost vertical edge (the axis' labels are on the leftmost) a grip with its label. Both can be dragged.

use egui::{Align2, Color32, FontId, Painter, Pos2, Rect, Shape, Stroke, pos2, vec2};
use janus_cube::CubeInfo;
use janus_gpu::cube3d::{Crop, Projection};

use crate::theme;

/// A slot this tall or more, points, is outlined above and below; a thinner one by one line.
const THICK: f32 = 7.0;
/// How near the outline the pointer takes it, points.
const GRAB: f32 = 5.0;

pub struct Mark {
    /// the outline on the faces seen, and on those behind
    front: Vec<[Pos2; 2]>,
    back: Vec<[Pos2; 2]>,
    /// where the grip touches the edge
    tip: Pos2,
    /// the label's box
    label: Rect,
    text: String,
    font: FontId,
    /// points a slot takes up the screen (0 or less from straight above: nothing to drag along)
    pub per_slot: f32,
}

/// The mark of the date in slot `slot` of the box `crop`, `cut`: the block is cut at it (the outline is its top).
#[allow(clippy::too_many_arguments)]
pub fn mark(
    painter: &Painter,
    info: &CubeInfo,
    date: usize,
    slot: usize,
    cut: bool,
    crop: &Crop,
    projection: &Projection,
    rect: Rect,
) -> Mark {
    let k = vec2(projection.image[0] / rect.width().max(1.0), projection.image[1] / rect.height().max(1.0));
    let at = |v: [f32; 3]| {
        let p = projection.project(v);
        pos2(rect.min.x + p[0] / k.x, rect.min.y + p[1] / k.y)
    };
    let (lo, hi) = (crop.lo.map(|v| v as f32), crop.hi.map(|v| v as f32));
    let (_, _, forward) = projection.camera.basis();
    // the ground's corners (bit 0 east, bit 1 south); the rightmost, of two in line the nearer
    let corner = |c: usize| [if c & 1 == 1 { hi[0] } else { lo[0] }, if c & 2 == 2 { hi[1] } else { lo[1] }];
    let depth = |c: usize| {
        let p = projection.shape.world([corner(c)[0], corner(c)[1], 0.0]);
        p[0] * forward[0] + p[1] * forward[1] + p[2] * forward[2]
    };
    let x_of = |c: usize| at([corner(c)[0], corner(c)[1], 0.0]).x.round();
    let right = (0..4).max_by(|&a, &b| x_of(a).total_cmp(&x_of(b)).then(depth(b).total_cmp(&depth(a)))).unwrap_or(1);
    let on_edge = |z: f32| at([corner(right)[0], corner(right)[1], z]);
    let per_slot = (on_edge(lo[2]).y - on_edge(hi[2]).y) / (hi[2] - lo[2]).max(1.0);
    let s = slot as f32;
    let heights: &[f32] = if per_slot >= THICK {
        &[s, s + 1.0]
    } else if cut {
        &[s + 1.0]
    } else {
        &[s + 0.5]
    };
    // the four sides: their corners and their normals
    let sides = [(0, 2, [-1.0, 0.0]), (1, 3, [1.0, 0.0]), (0, 1, [0.0, 1.0]), (2, 3, [0.0, -1.0])];
    let (mut front, mut back) = (Vec::new(), Vec::new());
    for &z in heights {
        for (a, b, normal) in sides {
            let segment = [at([corner(a)[0], corner(a)[1], z]), at([corner(b)[0], corner(b)[1], z])];
            let seen = normal[0] * forward[0] + normal[1] * forward[1] < -1e-4;
            // (from straight above no side is seen: the whole outline then; cut there, it is the top face's)
            if seen || (cut && z == s + 1.0 && forward[2] < -1e-4) || forward[0].hypot(forward[1]) < 0.02 {
                front.push(segment);
            } else {
                back.push(segment);
            }
        }
    }
    let tip = on_edge(if cut { s + 1.0 } else { s + 0.5 });
    let text =
        if info.spectral { format!("{:.1} nm", info.layers[date].time) } else { info.layers[date].label.clone() };
    let font = crate::map::body_font(painter);
    let size = painter.layout_no_wrap(text.clone(), font.clone(), Color32::WHITE).size() + vec2(10.0, 4.0);
    let min = pos2(
        (tip.x + 9.0).min(rect.max.x - size.x - 1.0).max(rect.min.x),
        (tip.y - size.y / 2.0).min(rect.max.y - size.y).max(rect.min.y),
    );
    Mark { front, back, tip, label: Rect::from_min_size(min, size), text, font, per_slot }
}

fn distance(p: Pos2, [a, b]: [Pos2; 2]) -> f32 {
    let d = b - a;
    let t = if d.length_sq() > 0.0 { ((p - a).dot(d) / d.length_sq()).clamp(0.0, 1.0) } else { 0.0 };
    (a + d * t - p).length()
}

impl Mark {
    /// The outline faint all around and not the pointer's (a curtain has the date across its wall); the grip stays.
    pub fn quiet(mut self) -> Mark {
        self.back.append(&mut self.front);
        self
    }

    /// The label's box.
    pub fn label(&self) -> Rect {
        self.label
    }

    /// Whether the pointer at `p` takes the grip, the label or the outline.
    pub fn takes(&self, p: Pos2) -> bool {
        self.label.expand(3.0).contains(p)
            || (p - self.tip).length() <= 11.0
            || self.front.iter().any(|&s| distance(p, s) <= GRAB)
    }

    /// `hot`: under the pointer or being dragged.
    pub fn draw(&self, painter: &Painter, hot: bool) {
        let accent = theme::accent();
        let width = if hot { 3.0 } else { 2.0 };
        for s in &self.back {
            painter.line_segment(*s, Stroke::new(1.0, Color32::from_white_alpha(70)));
        }
        for s in &self.front {
            painter.line_segment(*s, Stroke::new(width + 2.0, Color32::from_black_alpha(200)));
        }
        for s in &self.front {
            painter.line_segment(*s, Stroke::new(width, Color32::WHITE));
        }
        let tip = self.tip + vec2(1.0, 0.0);
        let base = self.label.left().max(tip.x + 6.0);
        painter.add(Shape::convex_polygon(
            vec![tip, pos2(base + 1.0, tip.y - 7.0), pos2(base + 1.0, tip.y + 7.0)],
            accent,
            Stroke::new(1.0, Color32::from_black_alpha(200)),
        ));
        painter.rect_filled(self.label, 4.0, accent);
        if hot {
            let line = Stroke::new(1.5, Color32::WHITE);
            painter.rect_stroke(self.label, 4.0, line, egui::StrokeKind::Outside);
        }
        painter.text(self.label.center(), Align2::CENTER_CENTER, &self.text, self.font.clone(), theme::text_on(accent));
    }
}
