//! Vector layers drawn by the GPU (janus-gpu's vector pipelines), as a GIS draws large layers: the geometry
//! uploaded once, nothing per frame but a transform and the ranges in view.
//!
//! - Levels of detail: each feature's rings simplified (Douglas-Peucker) at tolerances doubling from a fraction of
//!   a source pixel; a frame draws the coarsest level whose tolerance stays under half a pixel of the target, so a
//!   country's municipalities zoomed out draw a few hundred thousand points, and every point zoomed in.
//! - Pieces: the features in the order of a Morton curve over their centres, cut into pieces of at most
//!   PIECE_POINTS points; each piece's points relative to its centre (float32 keeps its precision zoomed in, the
//!   centres given to the shader in two floats). A level is one buffer, its pieces one after the other: the pieces
//!   in view, near each other along the curve, make a few runs, a draw call each.
//! - Fills (when the layer is filled): each feature's triangles, tessellated by lyon with the even-odd rule (holes
//!   and islands told by nesting, whatever way the rings turn; rings crossing each other add points of their own,
//!   after the lines' points, that only the triangles use).
//! - Dots: a ring smaller than a level's tolerance is a point of that level, drawn as a square as wide as a line
//!   (one instance instead of the three of a line of two equal points and its break: a state's CAR zoomed out is
//!   mostly dots).
//!
//! Made on a thread (in parallel over the pieces) from the layer as placed on the active layer's grid; drawn into
//! the map's frame in the drawing order of the layers (order.rs). Picking and the highlighted feature stay on the
//! CPU (vectors.rs).

use std::ops::Range;
use std::sync::Arc;
use std::sync::mpsc::Receiver;

use janus_geo::plane::Polygon;
use janus_geo::vectors::Kind;
use janus_gpu::{Gpu, MapFrame, VectorFeatures, VectorGeometry, VectorKind, VectorPoint, VectorStyle, VectorView};
use lyon_tessellation::path::Path;
use lyon_tessellation::{
    FillGeometryBuilder, FillOptions, FillTessellator, FillVertex, GeometryBuilder, GeometryBuilderError, VertexId,
    VertexSource,
};
use rayon::prelude::*;

/// Points of a piece, at most (at full detail).
const PIECE_POINTS: usize = 1 << 14;
/// The finest simplified level's tolerance, in source pixels (the others double it).
const FIRST_TOLERANCE: f64 = 1.0 / 32.0;

/// A level of a layer: its points (the pieces one after the other), its fills' triangles, each piece's ranges of
/// both.
#[derive(Default)]
struct Level {
    pts: Vec<VectorPoint>,
    tris: Vec<u32>,
    ranges: Vec<Range<u32>>,
    tri_ranges: Vec<Range<u32>>,
    /// the rings smaller than its tolerance, a point each
    dots: Vec<VectorPoint>,
    dot_ranges: Vec<Range<u32>>,
}

/// A layer's geometry made for the GPU.
pub struct Built {
    pub key: u64,
    tols: Vec<f64>,
    bboxes: Vec<[f64; 4]>,
    origins: Vec<[f64; 2]>,
    piece_of: Vec<u32>,
    levels: Vec<Level>,
    /// the point features
    points: Level,
    /// whether the areas have their triangles
    pub filled: bool,
    pub ms: f64,
}

/// A level on the GPU: its geometry, each piece's ranges of points and of triangles; its dots and each piece's
/// range of them.
type GpuLevel = (VectorGeometry, Vec<Range<u32>>, Vec<Range<u32>>, Option<(VectorGeometry, Vec<Range<u32>>)>);

/// A layer on the GPU.
pub struct VectorGpu {
    pub key: u64,
    tols: Vec<f64>,
    bboxes: Vec<[f64; 4]>,
    levels: Vec<GpuLevel>,
    points: Option<(VectorGeometry, Vec<Range<u32>>)>,
    features: VectorFeatures,
    colors_hash: u64,
    /// whether it was built with the areas' triangles
    pub filled: bool,
    pub bytes: usize,
    /// points of each level
    pub level_points: Vec<usize>,
    pub build_ms: f64,
}

/// Douglas-Peucker of an open polyline at every tolerance at once: into `keep2`, each point's largest tolerance
/// (squared) at which it is kept (the ends: always). The splits do not depend on the tolerance (a segment splits
/// at its farthest point), so at a tolerance t a point is kept when every split leading to it is beyond t: its
/// value is the least of them.
fn dp_tolerances(p: &[[f64; 2]], keep2: &mut [f64]) {
    let n = p.len();
    if n == 0 {
        return;
    }
    keep2[0] = f64::INFINITY;
    keep2[n - 1] = f64::INFINITY;
    let mut stack = vec![(0usize, n - 1, f64::INFINITY)];
    while let Some((a, b, cap)) = stack.pop() {
        if b <= a + 1 {
            continue;
        }
        let (ax, ay) = (p[a][0], p[a][1]);
        let (dx, dy) = (p[b][0] - ax, p[b][1] - ay);
        let len2 = dx * dx + dy * dy;
        let (mut best, mut at) = (-1.0, a);
        for (i, q) in p.iter().enumerate().take(b).skip(a + 1) {
            let (qx, qy) = (q[0] - ax, q[1] - ay);
            let d2 = if len2 > 0.0 {
                let c = qx * dy - qy * dx;
                c * c / len2
            } else {
                qx * qx + qy * qy
            };
            if d2 > best {
                (best, at) = (d2, i);
            }
        }
        let v = best.min(cap);
        keep2[at] = v;
        stack.push((a, at, v));
        stack.push((at, b, v));
    }
}

/// A ring ready to be simplified at any tolerance: its points (a closed one closed again), the tolerance (squared)
/// up to which Douglas-Peucker keeps each one, its box's longer side.
struct Simplified {
    pts: Vec<[f64; 2]>,
    keep2: Vec<f64>,
    size: f64,
    closed: bool,
}

impl Simplified {
    /// A ring (x, y pairs); a closed one split at the point farthest from its first: two open halves.
    fn new(r: &[f64], closed: bool) -> Self {
        let mut pts: Vec<[f64; 2]> = r.as_chunks::<2>().0.to_vec();
        let (mut x0, mut y0, mut x1, mut y1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for q in &pts {
            (x0, y0, x1, y1) = (x0.min(q[0]), y0.min(q[1]), x1.max(q[0]), y1.max(q[1]));
        }
        let mut keep2 = vec![0.0; pts.len() + 1];
        if closed && !pts.is_empty() {
            let far = (0..pts.len())
                .max_by(|&a, &b| {
                    let d = |i: usize| (pts[i][0] - pts[0][0]).powi(2) + (pts[i][1] - pts[0][1]).powi(2);
                    d(a).total_cmp(&d(b))
                })
                .unwrap_or(0);
            if pts.first() != pts.last() {
                pts.push(pts[0]);
            }
            dp_tolerances(&pts[..=far], &mut keep2[..=far]);
            dp_tolerances(&pts[far..], &mut keep2[far..pts.len()]);
        } else {
            dp_tolerances(&pts, &mut keep2[..pts.len()]);
        }
        keep2.truncate(pts.len());
        Simplified { pts, keep2, size: (x1 - x0).max(y1 - y0), closed }
    }

    /// How many points a level of tolerance `tol` has of it (with its break; a dot: one).
    fn count(&self, tol: f64) -> usize {
        let p = &self.pts;
        if p.is_empty() {
            0
        } else if tol <= 0.0 {
            p.len() + 1
        } else if self.size < tol {
            1
        } else {
            let t2 = tol * tol;
            let n = if self.closed { p.len() - 1 } else { p.len() };
            self.keep2[..n].iter().filter(|k| **k > t2).count() + usize::from(self.closed) + 1
        }
    }

    /// Its points at `tol` (0: as it is), into `out`: closed again for a closed one; smaller than the tolerance,
    /// its first point twice (a dot). False if it has none.
    fn at(&self, tol: f64, out: &mut impl FnMut([f64; 2])) -> bool {
        let p = &self.pts;
        if p.is_empty() {
            return false;
        }
        if tol <= 0.0 {
            p.iter().for_each(|q| out(*q));
        } else if self.size < tol {
            out(p[0]);
            out(p[0]);
        } else {
            let t2 = tol * tol;
            let n = if self.closed { p.len() - 1 } else { p.len() };
            p[..n].iter().zip(&self.keep2).filter(|(_, k)| **k > t2).for_each(|(q, _)| out(*q));
            if self.closed {
                out(p[0]);
            }
        }
        true
    }
}

/// The mark of a triangle index that is one of the extra points (the crossings of rings, which the tessellation
/// adds): its index there, until the piece's line points are known.
const EXTRA: u32 = 1 << 31;

/// What lyon's tessellation of a feature is written to: the triangles as indices of the piece's points, a vertex at
/// a ring's point being that point, any other (a crossing) one more extra point.
struct FillOut<'a> {
    /// each lyon endpoint's index in the piece's points
    ends: &'a [u32],
    feature: u32,
    tris: &'a mut Vec<u32>,
    extras: &'a mut Vec<VectorPoint>,
}

impl GeometryBuilder for FillOut<'_> {
    fn add_triangle(&mut self, a: VertexId, b: VertexId, c: VertexId) {
        self.tris.extend([a.0, b.0, c.0]);
    }
}

impl FillGeometryBuilder for FillOut<'_> {
    fn add_fill_vertex(&mut self, v: FillVertex) -> Result<VertexId, GeometryBuilderError> {
        for s in v.sources() {
            if let VertexSource::Endpoint { id } = s
                && let Some(&i) = self.ends.get(id.to_usize())
            {
                return Ok(VertexId(i));
            }
        }
        let p = v.position();
        self.extras.push(VectorPoint { x: p.x, y: p.y, f: self.feature });
        Ok(VertexId(EXTRA | (self.extras.len() as u32 - 1)))
    }
}

/// The triangles of a feature's rings, even-odd (a ring inside an odd number of others is a hole, whatever way it
/// turns; crossing rings are cut at their crossings): `spans` each ring's (first point, count) in `pts`, appended to
/// `tris` as indices of `pts`, or of `extras` (the points added, marked EXTRA) for the crossings. A feature that
/// cannot be tessellated is left without triangles.
fn fill_rings(
    tess: &mut FillTessellator,
    pts: &[VectorPoint],
    spans: &[(usize, usize)],
    feature: u32,
    tris: &mut Vec<u32>,
    extras: &mut Vec<VectorPoint>,
) {
    let mut ends: Vec<u32> = Vec::new();
    let mut path = Path::builder();
    for &(start, n) in spans {
        // the closing point left out (the sub-path is closed)
        let ring = &pts[start..start + n];
        let m = if n > 1 && ring[0].x == ring[n - 1].x && ring[0].y == ring[n - 1].y { n - 1 } else { n };
        let ring = &ring[..m];
        // three distinct points at least
        let xy = |q: &VectorPoint| (q.x, q.y);
        let second = ring.iter().map(xy).find(|&q| q != xy(&ring[0]));
        if m < 3 || !second.is_some_and(|b| ring.iter().map(xy).any(|q| q != xy(&ring[0]) && q != b)) {
            continue;
        }
        for (j, q) in ring.iter().enumerate() {
            let at = lyon_tessellation::math::point(q.x, q.y);
            if j == 0 {
                path.begin(at);
            } else {
                path.line_to(at);
            }
            ends.push((start + j) as u32);
        }
        // closing a sub-path makes an endpoint of its own (the first point again)
        ends.push(start as u32);
        path.end(true);
    }
    if ends.is_empty() {
        return;
    }
    let (t0, e0) = (tris.len(), extras.len());
    let mut out = FillOut { ends: &ends, feature, tris, extras };
    // with the ids: a vertex then names the endpoint it is
    let path = path.build();
    if tess.tessellate_with_ids(path.id_iter(), &path, None, &FillOptions::even_odd(), &mut out).is_err() {
        tris.truncate(t0);
        extras.truncate(e0);
    }
}

/// A 2-D Morton code of a point in [0, 1)^2 (16 bits each axis).
fn morton(x: f64, y: f64) -> u64 {
    let q = |v: f64| ((v.clamp(0.0, 1.0) * 65535.0) as u64) & 0xffff;
    let spread = |mut v: u64| {
        v = (v | (v << 8)) & 0x00ff_00ff;
        v = (v | (v << 4)) & 0x0f0f_0f0f;
        v = (v | (v << 2)) & 0x3333_3333;
        (v | (v << 1)) & 0x5555_5555
    };
    spread(q(x)) | (spread(q(y)) << 1)
}

/// A layer's pieces and levels (in parallel over the pieces): `px` its features' rings in the active layer's
/// pixels, `fill` with the areas' triangles.
pub fn build(px: &[Polygon], kinds: &[Kind], fill: bool, key: u64) -> Built {
    let t0 = std::time::Instant::now();
    let boxes: Vec<Option<[f64; 4]>> = px.par_iter().map(|p| janus_geo::plane::bounds(p)).collect();
    let mut all = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for b in boxes.iter().flatten() {
        all = [all[0].min(b[0]), all[1].min(b[1]), all[2].max(b[2]), all[3].max(b[3])];
    }
    let span = (all[2] - all[0]).max(all[3] - all[1]).max(1e-9);
    // tolerances: 0 (as it is), then doubling until a level is as coarse as a 512-pixel view of the whole layer
    let mut tols = vec![0.0];
    let mut t = FIRST_TOLERANCE;
    while t < span / 512.0 && tols.len() < 32 {
        tols.push(t);
        t *= 2.0;
    }
    // the features along a Morton curve, cut into pieces
    let mut order: Vec<usize> = (0..px.len()).filter(|&i| boxes[i].is_some() && kinds[i] != Kind::None).collect();
    order.sort_by_cached_key(|&i| {
        let b = boxes[i].unwrap();
        morton(((b[0] + b[2]) / 2.0 - all[0]) / span, ((b[1] + b[3]) / 2.0 - all[1]) / span)
    });
    let mut pieces_of: Vec<Vec<usize>> = vec![];
    let mut count = PIECE_POINTS;
    for &i in &order {
        let k: usize = px[i].iter().map(|r| r.len() / 2 + 2).sum();
        if count + k > PIECE_POINTS && count > 0 {
            pieces_of.push(vec![]);
            count = 0;
        }
        pieces_of.last_mut().unwrap().push(i);
        count += k;
    }
    let mut piece_of = vec![0u32; px.len()];
    for (k, feats) in pieces_of.iter().enumerate() {
        for &i in feats {
            piece_of[i] = k as u32;
        }
    }
    // each piece's rings: Douglas-Peucker once, every level then a filter of it
    let simplify = |feats: &[usize]| -> Vec<(usize, Vec<Simplified>)> {
        feats
            .iter()
            .filter(|&&i| matches!(kinds[i], Kind::Line | Kind::Area))
            .map(|&i| (i, px[i].iter().map(|r| Simplified::new(r, kinds[i] == Kind::Area)).collect()))
            .collect()
    };
    // a level kept only if it has at most 60% of the points of the finer one kept (a frame then draws at most
    // twice the detail it needs; levels nearly as large as the one before them cost memory for nothing): counted
    // first on a sample of the pieces (every k-th of them, along the curve: all over the layer), so that only the
    // levels kept are made (made all, the levels of a state's CAR took 1.4 GB more while it was built)
    let stride = (pieces_of.len() / 256).max(1);
    let totals = pieces_of
        .par_iter()
        .step_by(stride)
        .map(|feats| {
            let shapes = simplify(feats);
            tols.iter()
                .map(|&tol| shapes.iter().flat_map(|(_, s)| s).map(|r| r.count(tol)).sum::<usize>())
                .collect::<Vec<usize>>()
        })
        .reduce(|| vec![0; tols.len()], |a, b| a.iter().zip(&b).map(|(x, y)| x + y).collect());
    let mut keep = vec![false; tols.len()];
    let mut last = usize::MAX;
    for (l, &n) in totals.iter().enumerate() {
        if l == 0 || n as f64 <= 0.6 * last as f64 {
            (keep[l], last) = (true, n);
        }
    }
    let tols: Vec<f64> = tols.iter().zip(&keep).filter(|(_, k)| **k).map(|(t, _)| *t).collect();
    // each piece: its box, origin, point features and levels
    // a level: its points (the lines', then the extra points of the fills), how many are the lines', its triangles
    // and its dots
    type PieceLevel = (Vec<VectorPoint>, usize, Vec<u32>, Vec<VectorPoint>);
    type Piece = ([f64; 4], [f64; 2], Vec<VectorPoint>, Vec<PieceLevel>);
    let make = |feats: &Vec<usize>| -> Piece {
        let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        for &i in feats {
            let c = boxes[i].unwrap();
            b = [b[0].min(c[0]), b[1].min(c[1]), b[2].max(c[2]), b[3].max(c[3])];
        }
        let origin = [(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0];
        let rel = |q: [f64; 2], f: usize| VectorPoint {
            x: (q[0] - origin[0]) as f32,
            y: (q[1] - origin[1]) as f32,
            f: f as u32,
        };
        let mut points = vec![];
        for &i in feats.iter().filter(|&&i| kinds[i] == Kind::Point) {
            points.extend(px[i].iter().filter(|r| r.len() >= 2).map(|r| rel([r[0], r[1]], i)));
        }
        let shapes = simplify(feats);
        let mut levels = Vec::with_capacity(tols.len());
        let mut spans: Vec<(usize, usize)> = Vec::new();
        let mut tess = FillTessellator::new();
        for &tol in &tols {
            let (mut pts, mut tris, mut dots, mut extras) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for (i, s) in &shapes {
                let filled = fill && kinds[*i] == Kind::Area;
                // each ring a line of its own: a break after it
                spans.clear();
                for r in s {
                    if tol > 0.0 && r.size < tol {
                        if let Some(&q) = r.pts.first() {
                            dots.push(rel(q, *i));
                        }
                        continue;
                    }
                    let start = pts.len();
                    if !r.at(tol, &mut |q| pts.push(rel(q, *i))) {
                        continue;
                    }
                    spans.push((start, pts.len() - start));
                    pts.push(VectorPoint::BREAK);
                }
                if filled {
                    fill_rings(&mut tess, &pts, &spans, *i as u32, &mut tris, &mut extras);
                }
            }
            // the extra points after the lines' (the lines' range stops before them)
            let lines = pts.len();
            for t in tris.iter_mut().filter(|t| **t & EXTRA != 0) {
                *t = (*t & !EXTRA) + lines as u32;
            }
            pts.extend(extras);
            levels.push((pts, lines, tris, dots));
        }
        (b, origin, points, levels)
    };
    // the pieces made a batch at a time (in parallel) and put one after the other, level by level: a batch's
    // buffers given back before the next is made
    let mut levels: Vec<Level> = (0..tols.len()).map(|_| Level::default()).collect();
    let mut points = Level::default();
    let (mut bboxes, mut origins) = (Vec::with_capacity(pieces_of.len()), Vec::with_capacity(pieces_of.len()));
    for batch in pieces_of.chunks(rayon::current_num_threads().max(1) * 4) {
        let made: Vec<Piece> = batch.par_iter().map(make).collect();
        for (b, o, pp, ls) in made {
            bboxes.push(b);
            origins.push(o);
            let s = points.pts.len() as u32;
            points.pts.extend(pp);
            points.ranges.push(s..points.pts.len() as u32);
            for (l, (pts, lines, tris, dots)) in levels.iter_mut().zip(ls) {
                let (s, ts, ds) = (l.pts.len() as u32, l.tris.len() as u32, l.dots.len() as u32);
                l.tris.extend(tris.iter().map(|t| t + s));
                l.pts.extend(pts);
                l.dots.extend(dots);
                l.ranges.push(s..s + lines as u32);
                l.tri_ranges.push(ts..l.tris.len() as u32);
                l.dot_ranges.push(ds..l.dots.len() as u32);
            }
        }
    }
    // at their size (grown by doubling)
    for l in &mut levels {
        l.pts.shrink_to_fit();
        l.tris.shrink_to_fit();
        l.dots.shrink_to_fit();
    }
    Built {
        key,
        tols,
        bboxes,
        origins,
        piece_of,
        levels,
        points,
        filled: fill,
        ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

impl Built {
    /// Its size on the CPU (the vectors' capacities).
    pub fn bytes(&self) -> usize {
        use std::mem::size_of;
        let level = |l: &Level| {
            l.pts.capacity() * size_of::<VectorPoint>()
                + l.dots.capacity() * size_of::<VectorPoint>()
                + l.tris.capacity() * 4
                + (l.ranges.capacity() + l.tri_ranges.capacity() + l.dot_ranges.capacity()) * 8
        };
        self.levels.iter().map(level).sum::<usize>()
            + level(&self.points)
            + (self.bboxes.capacity() * 32 + self.origins.capacity() * 16 + self.piece_of.capacity() * 4)
    }
}

/// A colour as the shader reads it (RGBA bytes, red in the low byte).
pub fn pack(c: egui::Color32) -> u32 {
    let [r, g, b, a] = c.to_srgba_unmultiplied();
    u32::from_le_bytes([r, g, b, a])
}

/// The runs of consecutive pieces in `view`, as ranges of `ranges` (each piece's).
fn runs(bboxes: &[[f64; 4]], view: [f64; 4], ranges: &[Range<u32>]) -> Vec<Range<u32>> {
    let mut out: Vec<Range<u32>> = Vec::new();
    let mut last = usize::MAX;
    for (k, b) in bboxes.iter().enumerate() {
        if b[2] < view[0] || b[0] > view[2] || b[3] < view[1] || b[1] > view[3] {
            continue;
        }
        let r = ranges[k].clone();
        // one run while the ranges follow each other (a piece's lines stop before the extra points of its fills)
        match out.last_mut() {
            Some(o) if last + 1 == k && o.end == r.start => o.end = r.end,
            _ => out.push(r),
        }
        last = k;
    }
    out
}

impl VectorGpu {
    /// The built layer on the GPU, its features' colours `colors` (`sig` their signature).
    pub fn upload(gpu: &Gpu, b: Built, colors: &[u32], sig: u64) -> VectorGpu {
        let features = gpu.create_vector_features(colors, &b.piece_of, &b.origins);
        let mut bytes = features.bytes;
        let level_points = b.levels.iter().map(|l| l.pts.len() + l.dots.len()).collect();
        let levels = b
            .levels
            .into_iter()
            .map(|l| {
                let g = gpu.upload_vector_geometry(&l.pts, &l.tris, &features);
                bytes += g.bytes;
                let dots = (!l.dots.is_empty()).then(|| {
                    let d = gpu.upload_vector_geometry(&l.dots, &[], &features);
                    bytes += d.bytes;
                    (d, l.dot_ranges)
                });
                (g, l.ranges, l.tri_ranges, dots)
            })
            .collect();
        let points = (!b.points.pts.is_empty()).then(|| {
            let g = gpu.upload_vector_geometry(&b.points.pts, &[], &features);
            bytes += g.bytes;
            (g, b.points.ranges)
        });
        VectorGpu {
            key: b.key,
            tols: b.tols,
            bboxes: b.bboxes,
            levels,
            points,
            features,
            colors_hash: sig,
            filled: b.filled,
            bytes,
            level_points,
            build_ms: b.ms,
        }
    }

    /// The features' colours again, when they changed (`sig` their signature: labels, a class column).
    pub fn set_colors(&mut self, gpu: &Gpu, colors: &[u32], sig: u64) -> bool {
        if sig == self.colors_hash {
            return false;
        }
        gpu.write_vector_colors(&self.features, colors);
        self.colors_hash = sig;
        true
    }

    /// The layer drawn: `view` where (target pixel = a * (source pixel - centre) + t0), `seen` the source pixels in
    /// view; `ppp` target pixels per screen point; `fill` its fills' opacity (0: none). The level drawn.
    pub fn draw(&self, gpu: &Gpu, f: &mut MapFrame, view: &VectorView, seen: [f64; 4], ppp: f32, fill: f32) -> usize {
        // the coarsest level within half a target pixel
        let allowed = 0.5 / view.a[0].abs().max(1e-12);
        let level = self.tols.iter().rposition(|&t| t <= allowed).unwrap_or(0);
        let dark = [0.0, 0.0, 0.0, 170.0 / 255.0];
        if let Some((g, ranges, tri_ranges, dots)) = self.levels.get(level) {
            if fill > 0.0 && self.filled {
                let style = VectorStyle { width: 0.0, halo: 0.0, halo_color: dark, alpha: fill };
                gpu.draw_vector(f, g, VectorKind::Fill, runs(&self.bboxes, seen, tri_ranges), view, &style);
            }
            let style = VectorStyle { width: ppp, halo: ppp, halo_color: dark, alpha: 1.0 };
            if let Some((d, ranges)) = dots {
                // squares as wide as the lines (a line of two equal points draws one)
                let square = VectorKind::Points { round: false };
                gpu.draw_vector(f, d, square, runs(&self.bboxes, seen, ranges), view, &style);
            }
            gpu.draw_vector(f, g, VectorKind::Lines, runs(&self.bboxes, seen, ranges), view, &style);
        }
        if let Some((g, ranges)) = &self.points {
            let style = VectorStyle { width: 8.0 * ppp, halo: 1.5 * ppp, halo_color: dark, alpha: 1.0 };
            gpu.draw_vector(f, g, VectorKind::Points { round: true }, runs(&self.bboxes, seen, ranges), view, &style);
        }
        level
    }
}

/// A build under way: the layer's placement it is for and its result.
pub struct Job {
    pub key: u64,
    /// whether it builds the areas' triangles
    pub fill: bool,
    pub rx: Receiver<Built>,
}

/// Starts building a layer for the GPU on a thread.
pub fn start(px: Arc<Vec<Polygon>>, kinds: Vec<Kind>, fill: bool, key: u64, wake: impl Fn() + Send + 'static) -> Job {
    let (tx, rx) = std::sync::mpsc::channel();
    janus_gdal::thread::Builder::new()
        .name("vector-gpu".into())
        .spawn(move || {
            let built = build(&px, &kinds, fill, key);
            // what the build freed (pieces, simplified rings: several times the result) given back to the system
            crate::vectors::give_back();
            let _ = tx.send(built);
            wake();
        })
        .ok();
    Job { key, fill, rx }
}

/// A vector layer's GPU side: its geometry being built, or built for a placement.
#[derive(Default)]
pub struct LayerGpu {
    pub job: Option<Job>,
    pub ready: Option<VectorGpu>,
    /// its colours' signature, and the packed colours for it
    colors_sig: u64,
    colors: Vec<u32>,
}

impl LayerGpu {
    /// The colours last made for the GPU, packed (a feature each; the self-test).
    pub fn packed_colors(&self) -> &[u32] {
        &self.colors
    }

    /// Whether the GPU draws this placement of the layer (the CPU then draws only its highlighted feature).
    pub fn draws(&self, placed_for: u64) -> bool {
        self.ready.as_ref().is_some_and(|g| g.key == placed_for)
    }

    /// Whether the layer has to be built (again) for this placement: it is not drawn, or fills are asked for and
    /// what is drawn has no triangles; and no build under way is already for it. (Once built with fills, a layer
    /// keeps them when they are turned off: turning them on again costs nothing.)
    pub fn needs_build(&self, placed_for: u64, fill: bool) -> bool {
        let built = self.ready.as_ref().is_some_and(|g| g.key == placed_for && (g.filled || !fill));
        !built && self.job.as_ref().is_none_or(|j| j.key != placed_for || (fill && !j.fill))
    }

    /// Whether a build with the fills is under way, and what is ready (if anything) has none.
    pub fn filling(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.fill) && !self.ready.as_ref().is_some_and(|g| g.filled)
    }

    /// The GPU's build of the layer has the triangles of the areas (the self-test).
    pub fn has_fill_triangles(&self) -> bool {
        self.ready.as_ref().is_some_and(|g| g.filled && g.levels.iter().any(|l| l.2.iter().any(|r| !r.is_empty())))
    }
}

/// A cheap signature of a layer's colours.
fn colors_sig(c: egui::Color32, per: &[egui::Color32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ u64::from(pack(c));
    for x in per {
        h = (h ^ u64::from(pack(*x))).wrapping_mul(0x0100_0000_01b3);
    }
    h ^ per.len() as u64
}

impl crate::app::State {
    /// Each placed vector layer built for the GPU (on a thread), uploaded once built; its colours kept up to date.
    pub(crate) fn pump_vector_gpu(&mut self, ctx: &egui::Context) {
        let Some(gpu) = self.gpu.as_ref() else { return };
        let measure = self.opts.measure_vectors;
        for v in &mut self.vectors {
            let key = v.placed_for;
            if v.px.is_empty() || key == 0 {
                v.gpu = LayerGpu::default();
                continue;
            }
            let per = v.feature_colors();
            let sig = colors_sig(v.color, per);
            if sig != v.gpu.colors_sig || v.gpu.colors.len() != v.data.features.len() {
                let packed = (0..v.data.features.len()).map(|i| pack(per.get(i).copied().unwrap_or(v.color))).collect();
                v.gpu.colors = packed;
                v.gpu.colors_sig = sig;
            }
            if let Some(job) = &v.gpu.job {
                match job.rx.try_recv() {
                    Ok(b) => {
                        v.gpu.job = None;
                        if b.key == key {
                            let before = measure.then(crate::measure_vectors::process_memory_mb);
                            if measure {
                                println!("  built: {:.0} MB on the CPU", b.bytes() as f64 / 1048576.0);
                            }
                            let t = std::time::Instant::now();
                            v.gpu.ready = Some(VectorGpu::upload(gpu, b, &v.gpu.colors, sig));
                            // the build's buffers, freed here, given back
                            crate::vectors::give_back();
                            if let Some(m0) = before {
                                // --measure-vectors: what the upload costs
                                gpu.finish();
                                let m1 = crate::measure_vectors::process_memory_mb();
                                println!(
                                    "  uploaded in {:.0} ms: {:.0} MB before (peak {:.0}), {:.0} MB after (peak {:.0})",
                                    t.elapsed().as_secs_f64() * 1e3,
                                    m0.0,
                                    m0.1,
                                    m1.0,
                                    m1.1
                                );
                                if let Some((a, r)) = gpu.allocator_mb() {
                                    println!("  the GPU's allocator: {a:.0} MB allocated, {r:.0} MB reserved");
                                }
                            }
                            self.map.dirty = true;
                        }
                    }
                    Err(std::sync::mpsc::TryRecvError::Empty) => {}
                    Err(_) => v.gpu.job = None,
                }
            }
            let fill = v.vstyle.spec.fill;
            if v.gpu.needs_build(key, fill) {
                let kinds = v.data.features.iter().map(|f| f.kind).collect();
                if measure {
                    let m = crate::measure_vectors::process_memory_mb();
                    println!("  GPU build started: {:.0} MB (peak {:.0})", m.0, m.1);
                }
                let c = ctx.clone();
                v.gpu.job = Some(start(v.px.clone(), kinds, fill, key, move || c.request_repaint()));
            }
            if let Some(g) = v.gpu.ready.as_mut()
                && g.set_colors(gpu, &v.gpu.colors, sig)
            {
                self.map.dirty = true;
            }
        }
    }

    /// What the GPU draws of the vector layers, as a signature (the map is drawn again when it changes).
    pub(crate) fn vector_gpu_sig(&self) -> u64 {
        let mut h = 0u64;
        for v in &self.vectors {
            let on = v.visible && v.gpu.draws(v.placed_for);
            h = h.wrapping_mul(31).wrapping_add(u64::from(v.id) * 2 + u64::from(on));
            if let Some(g) = v.gpu.ready.as_ref().filter(|_| on) {
                h = h.wrapping_mul(31).wrapping_add(g.key ^ g.colors_hash);
                let fill = if g.filled { v.vstyle.spec.fill_alpha() } else { 0.0 };
                h = h.wrapping_mul(31).wrapping_add(u64::from(fill.to_bits()));
            }
        }
        h
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Douglas-Peucker at one tolerance, directly (the ends kept).
    fn dp(p: &[[f64; 2]], tol: f64) -> Vec<[f64; 2]> {
        let mut keep = vec![false; p.len()];
        keep[0] = true;
        keep[p.len() - 1] = true;
        let mut stack = vec![(0usize, p.len() - 1)];
        while let Some((a, b)) = stack.pop() {
            if b <= a + 1 {
                continue;
            }
            let (dx, dy) = (p[b][0] - p[a][0], p[b][1] - p[a][1]);
            let len2 = dx * dx + dy * dy;
            let (mut best, mut at) = (-1.0, a);
            for (i, q) in p.iter().enumerate().take(b).skip(a + 1) {
                let (qx, qy) = (q[0] - p[a][0], q[1] - p[a][1]);
                let d2 = if len2 > 0.0 { (qx * dy - qy * dx).powi(2) / len2 } else { qx * qx + qy * qy };
                if d2 > best {
                    (best, at) = (d2, i);
                }
            }
            if best > tol * tol {
                keep[at] = true;
                stack.push((a, at));
                stack.push((at, b));
            }
        }
        p.iter().zip(&keep).filter(|(_, k)| **k).map(|(q, _)| *q).collect()
    }

    #[test]
    fn rings_smaller_than_a_level_are_its_dots() {
        // a square of 2000 pixels (32 points on each side) and 300 squares of a fifth of a pixel along it
        let mut big = Vec::new();
        for k in 0..128 {
            let t = k as f64 / 32.0;
            let (x, y) = match k / 32 {
                0 => (t * 2000.0, 0.0),
                1 => (2000.0, (t - 1.0) * 2000.0),
                2 => ((3.0 - t) * 2000.0, 2000.0),
                _ => (0.0, (4.0 - t) * 2000.0),
            };
            big.extend([x, y]);
        }
        let mut px: Vec<Polygon> = vec![vec![big]];
        for k in 0..300 {
            let x = 10.0 + 6.0 * k as f64;
            px.push(vec![vec![x, 50.0, x + 0.2, 50.0, x + 0.2, 50.2, x, 50.2]]);
        }
        let kinds = vec![Kind::Area; px.len()];
        let b = build(&px, &kinds, false, 1);
        let total = |l: &Level| l.pts.len() + l.dots.len();
        // as it is: every ring a line (its points, closed, and a break)
        assert_eq!((b.levels[0].pts.len(), b.levels[0].dots.len()), (129 + 1 + 300 * 6, 0));
        // the coarsest: the large square's corners, each small one a dot
        let last = b.levels.last().unwrap();
        assert_eq!((last.pts.len(), last.dots.len()), (5 + 1, 300));
        assert!(b.levels.windows(2).all(|w| total(&w[1]) < total(&w[0])));
        assert_eq!(last.dot_ranges.iter().map(|r| r.len()).sum::<usize>(), 300);
    }

    /// The triangles of `rings` (closed, one feature) and the extra points: (the points of the rings one after the
    /// other, the triangles as indices of them and then of the extras, the extras).
    fn tessellated(rings: &[Vec<[f64; 2]>]) -> (Vec<VectorPoint>, Vec<u32>, Vec<VectorPoint>) {
        let (mut pts, mut spans) = (Vec::new(), Vec::new());
        for r in rings {
            spans.push((pts.len(), r.len()));
            pts.extend(r.iter().map(|q| VectorPoint { x: q[0] as f32, y: q[1] as f32, f: 0 }));
            pts.push(VectorPoint::BREAK);
        }
        let (mut tris, mut extras) = (Vec::new(), Vec::new());
        fill_rings(&mut FillTessellator::new(), &pts, &spans, 0, &mut tris, &mut extras);
        let n = pts.len() as u32;
        let tris = tris.into_iter().map(|t| if t & EXTRA != 0 { (t & !EXTRA) + n } else { t }).collect();
        (pts, tris, extras)
    }

    /// The area the triangles of `rings` cover.
    fn filled_area(rings: &[Vec<[f64; 2]>]) -> f64 {
        let (pts, tris, extras) = tessellated(rings);
        let all: Vec<VectorPoint> = pts.into_iter().chain(extras).collect();
        assert!(tris.iter().all(|&t| (t as usize) < all.len()));
        tris.chunks(3)
            .map(|t| {
                let [a, b, c] = [t[0], t[1], t[2]].map(|i| all[i as usize]);
                ((b.x - a.x) as f64 * (c.y - a.y) as f64 - (c.x - a.x) as f64 * (b.y - a.y) as f64).abs() / 2.0
            })
            .sum()
    }

    #[test]
    fn holes_are_left_out_whatever_way_they_turn() {
        let square = |x0: f64, y0: f64, s: f64| vec![[x0, y0], [x0 + s, y0], [x0 + s, y0 + s], [x0, y0 + s], [x0, y0]];
        let reversed = |mut r: Vec<[f64; 2]>| {
            r.reverse();
            r
        };
        // a hole turning the outer ring's way (GeoJSON written by hand, some GeoPackages) or the other way
        assert!((filled_area(&[square(0.0, 0.0, 10.0), square(3.0, 3.0, 4.0)]) - 84.0).abs() < 1e-9);
        assert!((filled_area(&[square(0.0, 0.0, 10.0), reversed(square(3.0, 3.0, 4.0))]) - 84.0).abs() < 1e-9);
        // an island in the hole is filled; two polygons side by side, both filled
        let island = [square(0.0, 0.0, 10.0), square(2.0, 2.0, 6.0), square(4.0, 4.0, 2.0)];
        assert!((filled_area(&island) - (100.0 - 36.0 + 4.0)).abs() < 1e-9);
        assert!((filled_area(&[square(0.0, 0.0, 2.0), reversed(square(5.0, 0.0, 3.0))]) - 13.0).abs() < 1e-9);
    }

    #[test]
    fn a_polygon_with_thousands_of_holes_is_filled_at_once() {
        let square = |x0: f64, y0: f64, s: f64| vec![[x0, y0], [x0 + s, y0], [x0 + s, y0 + s], [x0, y0 + s], [x0, y0]];
        // 2000 holes of 1 x 1 in 100 columns of 20 rows, one pixel apart, none touching
        let mut rings = vec![square(0.0, 0.0, 202.0)];
        rings.extend((0..2000).map(|k| square(2.0 * (k % 100) as f64 + 1.0, 2.0 * (k / 100) as f64 + 1.0, 1.0)));
        let (_, _, extras) = tessellated(&rings);
        assert!(extras.is_empty());
        assert!((filled_area(&rings) - (202.0 * 202.0 - 2000.0)).abs() < 1e-6);
    }

    #[test]
    fn runs_join_only_ranges_that_follow_each_other() {
        let boxes = [[0.0, 0.0, 1.0, 1.0], [1.0, 0.0, 2.0, 1.0], [2.0, 0.0, 3.0, 1.0]];
        let all = [0.0, 0.0, 3.0, 1.0];
        // the triangles: one run; the lines, with the extra points of the first piece's fills between: two
        assert_eq!(runs(&boxes, all, &[0..6, 6..9, 9..12]), vec![0..12]);
        assert_eq!(runs(&boxes, all, &[0..5, 8..12, 12..20]), vec![0..5, 8..20]);
        // a piece out of view breaks a run
        assert_eq!(runs(&boxes, [0.0, 0.0, 0.5, 1.0], &[0..6, 6..9, 9..12]), vec![0..6]);
    }

    #[test]
    fn crossing_rings_add_points_the_lines_do_not_draw() {
        // two squares of one feature overlapping: the crossings are points of their own, the overlap a hole (even-odd)
        let rings = [
            vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]],
            vec![[5.0, 5.0], [15.0, 5.0], [15.0, 15.0], [5.0, 15.0], [5.0, 5.0]],
        ];
        let (pts, tris, extras) = tessellated(&rings);
        assert!(!extras.is_empty());
        assert!(tris.iter().all(|&t| (t as usize) < pts.len() + extras.len()));
        assert!((filled_area(&rings) - (200.0 - 2.0 * 25.0)).abs() < 1e-6);
        // built: the lines' ranges stop before the extra points
        let px: Vec<Polygon> = vec![rings.iter().map(|r| r.iter().flatten().copied().collect()).collect()];
        let b = build(&px, &[Kind::Area], true, 1);
        for l in &b.levels {
            let drawn: u32 = l.ranges.iter().map(|r| r.end - r.start).sum();
            assert_eq!(drawn as usize, 2 * (5 + 1));
            assert!(l.pts.len() > drawn as usize);
            assert!(l.tris.iter().all(|&t| (t as usize) < l.pts.len()));
            assert!(l.tris.iter().any(|&t| t >= drawn));
        }
    }

    #[test]
    fn only_a_filled_build_has_triangles() {
        let square = vec![vec![0.0, 0.0, 10.0, 0.0, 10.0, 10.0, 0.0, 10.0, 0.0, 0.0]];
        let px: Vec<Polygon> = vec![square];
        let tris = |b: &Built| b.levels.iter().map(|l| l.tris.len()).sum::<usize>();
        let plain = build(&px, &[Kind::Area], false, 1);
        assert!(!plain.filled && tris(&plain) == 0);
        let filled = build(&px, &[Kind::Area], true, 1);
        assert!(filled.filled && tris(&filled) == 6 * filled.levels.len());
    }

    #[test]
    fn every_tolerance_at_once_is_douglas_peucker() {
        // a random walk (a xorshift's steps), open
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let (mut x, mut y, mut r) = (0.0, 0.0, Vec::new());
        for _ in 0..3000 {
            (x, y) = (x + rnd(), y + rnd());
            r.extend([x, y]);
        }
        let pts: Vec<[f64; 2]> = r.as_chunks::<2>().0.to_vec();
        let s = Simplified::new(&r, false);
        for tol in [1.0 / 32.0, 0.1, 0.5, 2.0, 8.0] {
            let mut got = Vec::new();
            s.at(tol, &mut |q| got.push(q));
            assert_eq!(got, dp(&pts, tol), "tolerance {tol}");
        }
        let mut all = Vec::new();
        s.at(0.0, &mut |q| all.push(q));
        assert_eq!(all, pts);
    }
}
