//! The terrain of Analysis > Terrain: the image the map draws laid over an elevation model, as a regular mesh raised
//! by the heights (terrain.wgsl, no vertex buffer: the heights are a texture), with grey sides down to the lowest
//! height and the base, seen by the cube's orthographic camera (cube3d::Camera) with a depth buffer. The first part
//! is free of wgpu: the box, the mesh's vertices and normals, the light, the pointer's ray against the same mesh
//! and the same picture on the CPU (the tests).
//!
//! Coordinates as the cube's: column east, row south (both in the pixels of the grid of the heights) and z from 0
//! (the lowest height) to 1 (the highest).

use wgpu::util::DeviceExt;

use crate::cube3d::{Camera, Projection, Shape};
use crate::{Gpu, TARGET_FORMAT, buffer_entry, tex_entry};

/// The most cells of the mesh along its longer side: still, and while the camera moves.
pub const STILL_CELLS: u32 = 1023;
pub const MOVING_CELLS: u32 = 384;
/// The least height of the box, as a share of the longer side of the ground: a flat terrain keeps a side (the
/// camera's rays are in the box's voxels).
const LEAST_HEIGHT: f32 = 2e-3;
/// The light of the relief: from the northwest, above.
const LIGHT: [f32; 3] = [-0.470_360_4, 0.470_360_4, 0.746_505_3];
const LIGHT_GAIN: f32 = 0.5;
const LIGHT_RANGE: [f32; 2] = [0.6, 1.15];
/// The grey of the sides and of the base.
const GREY: f32 = 0.36;
/// The light of each side: north, south, west, east, then the base.
const SIDE_LIGHT: [f32; 5] = [0.90, 0.75, 0.85, 0.70, 0.60];

/// The cells of the mesh over a grid of `grid` pixels: one a pixel, the longer side `most` at most.
pub fn mesh_cells(grid: [u32; 2], most: u32) -> [u32; 2] {
    let k = (f64::from(most) / f64::from(grid[0].max(grid[1]).max(1))).min(1.0);
    grid.map(|n| ((f64::from(n) * k).round() as u32).clamp(1, most.max(1)))
}

/// The box of the terrain: the grid's `ground` (its width and height) and the `relief` (highest less lowest), all
/// in metres, the heights drawn `exaggeration` times.
pub fn shape(grid: [u32; 2], ground: [f64; 2], relief: f64, exaggeration: f32) -> Shape {
    let long = ground[0].max(ground[1]).max(1e-30);
    let x = (ground[0] / long).max(0.02) as f32;
    let y = (ground[1] / long).max(0.02) as f32;
    let z = (relief.max(0.0) * f64::from(exaggeration.max(0.0)) / long) as f32;
    Shape { voxels: [grid[0], grid[1], 1], size: [x, y, z.clamp(LEAST_HEIGHT, 20.0)] }
}

/// The share of the target the box takes at zoom 1, in the direction that limits it (6 % of margin on each side).
pub const FIT: f32 = 0.88;

/// The view of the terrain's box, and what the camera's zoom was multiplied by. At zoom 1 the box fits the target
/// with FIT at this elevation whatever the azimuth: its widest and tallest turns are the ones fitted, so turning does
/// not change the size, and the size follows the elevation continuously.
pub fn view(camera: &Camera, shape: &Shape, image: [f32; 2]) -> (Projection, f32) {
    let across = 0.5 * shape.size[0].hypot(shape.size[1]).max(1e-6);
    let (se, ce) = camera.elevation.to_radians().sin_cos();
    let up = (across * se.abs() + 0.5 * shape.size[2] * ce.abs()).max(1e-6);
    let wanted = FIT * (image[0].max(1.0) / (2.0 * across)).min(image[1].max(1.0) / (2.0 * up));
    // (the cube's camera with its own margins, zoomed to ours)
    let unit = Projection::new(&Camera { zoom: 1.0, ..*camera }, shape, image);
    let k = wanted / unit.ppu;
    (Projection::new(&Camera { zoom: camera.zoom * k, ..*camera }, shape, image), k)
}

/// The heights on the grid, scaled to 0 (the lowest) .. 1 (the highest), none missing.
#[derive(Clone, Copy)]
pub struct Field<'a> {
    pub w: usize,
    pub h: usize,
    pub z: &'a [f32],
}

impl Field<'_> {
    /// The height at a point of the grid, bilinear between the pixels' centres.
    pub fn at(&self, col: f32, row: f32) -> f32 {
        let x = (col - 0.5).clamp(0.0, (self.w - 1) as f32);
        let y = (row - 0.5).clamp(0.0, (self.h - 1) as f32);
        let (x0, y0) = (x as usize, y as usize);
        let (x1, y1) = ((x0 + 1).min(self.w - 1), (y0 + 1).min(self.h - 1));
        let (fx, fy) = (x - x0 as f32, y - y0 as f32);
        let v = |x: usize, y: usize| self.z[y * self.w + x];
        let top = v(x0, y0) + (v(x1, y0) - v(x0, y0)) * fx;
        let bottom = v(x0, y1) + (v(x1, y1) - v(x0, y1)) * fx;
        top + (bottom - top) * fy
    }

    /// Vertex (i, j) of a mesh of `cells`: column, row, z.
    pub fn vertex(&self, cells: [u32; 2], i: u32, j: u32) -> [f32; 3] {
        let col = i as f32 * self.w as f32 / cells[0] as f32;
        let row = j as f32 * self.h as f32 / cells[1] as f32;
        [col, row, self.at(col, row)]
    }

    /// The normal at a vertex, in the world (x east, y north, z up), from the vertices beside it.
    pub fn normal(&self, cells: [u32; 2], i: u32, j: u32, shape: &Shape) -> [f32; 3] {
        let voxel = shape.voxel_size();
        let (i0, i1) = (i.saturating_sub(1), (i + 1).min(cells[0]));
        let (j0, j1) = (j.saturating_sub(1), (j + 1).min(cells[1]));
        let (a, b) = (self.vertex(cells, i0, j), self.vertex(cells, i1, j));
        let (c, d) = (self.vertex(cells, i, j0), self.vertex(cells, i, j1));
        let east = (b[2] - a[2]) * voxel[2] / ((b[0] - a[0]) * voxel[0]).max(1e-30);
        // (rows grow southwards)
        let north = -(d[2] - c[2]) * voxel[2] / ((d[1] - c[1]) * voxel[1]).max(1e-30);
        unit([-east, -north, 1.0])
    }
}

fn unit(v: [f32; 3]) -> [f32; 3] {
    let n = dot(v, v).sqrt().max(1e-30);
    v.map(|x| x / n)
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|k| a[k] - b[k])
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// The light of a surface of this normal: flat ground keeps the map's colour.
pub fn shade(normal: [f32; 3]) -> f32 {
    let n = unit(normal);
    (1.0 + LIGHT_GAIN * (dot(n, LIGHT) - LIGHT[2])).clamp(LIGHT_RANGE[0], LIGHT_RANGE[1])
}

/// What a ray meets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    /// along the ray (Projection::origin and d)
    pub t: f32,
    /// column, row and z of the point
    pub at: [f32; 3],
    /// None: the surface; Some: a side (0 north, 1 south, 2 west, 3 east) or the base (4)
    pub side: Option<u8>,
    /// the surface's normal there (up for the sides)
    pub normal: [f32; 3],
}

/// The grid's pixel at a point (column, row), within the grid.
fn pixel_of(f: &Field, col: f32, row: f32) -> (usize, usize) {
    ((col.max(0.0) as usize).min(f.w - 1), (row.max(0.0) as usize).min(f.h - 1))
}

/// The nearest point of the mesh where the ray from `o` (voxels) along `d` meets a pixel that is there (`opaque`:
/// the image has a colour at it), as the GPU draws it.
pub fn cast(
    f: &Field,
    cells: [u32; 2],
    shape: &Shape,
    o: [f32; 3],
    d: [f32; 3],
    opaque: &dyn Fn(usize, usize) -> bool,
) -> Option<Hit> {
    let mut best: Option<Hit> = None;
    let size = [f.w as f32, f.h as f32];
    let mut take = |hit: Hit| {
        if best.is_none_or(|b| hit.t < b.t) {
            best = Some(hit);
        }
    };
    // the sides and the base
    for side in 0..5u8 {
        let (axis, plane) = match side {
            0 => (1, 0.0),
            1 => (1, size[1]),
            2 => (0, 0.0),
            3 => (0, size[0]),
            _ => (2, 0.0),
        };
        if d[axis].abs() < 1e-5 * d.iter().fold(0f32, |m, v| m.max(v.abs())) {
            continue;
        }
        let t = (plane - o[axis]) / d[axis];
        let at: [f32; 3] = std::array::from_fn(|k| o[k] + d[k] * t);
        let inside = (0..2).all(|k| at[k] >= -1e-4 && at[k] <= size[k] + 1e-4);
        if !inside {
            continue;
        }
        if side < 4 {
            let along = 1 - axis;
            let n = cells[along];
            let s = (at[along] / size[along] * n as f32).clamp(0.0, n as f32);
            let k = (s as u32).min(n - 1);
            let edge = |k: u32| {
                let (i, j) = match side {
                    0 => (k, 0),
                    1 => (k, cells[1]),
                    2 => (0, k),
                    _ => (cells[0], k),
                };
                f.vertex(cells, i, j)[2]
            };
            let top = edge(k) + (edge(k + 1) - edge(k)) * (s - k as f32);
            if at[2] < -1e-5 || at[2] > top {
                continue;
            }
        }
        let (x, y) = pixel_of(f, at[0], at[1]);
        if opaque(x, y) {
            take(Hit { t, at, side: Some(side), normal: [0.0, 0.0, 1.0] });
        }
    }
    // the surface: the cells under the ray, in the order it passes them
    let step = [size[0] / cells[0] as f32, size[1] / cells[1] as f32];
    let (mut t0, mut t1) = (f32::MIN, f32::MAX);
    for k in 0..3 {
        let hi = if k < 2 { size[k] } else { 1.0 };
        if d[k] != 0.0 {
            let (a, b) = ((0.0 - o[k]) / d[k], (hi - o[k]) / d[k]);
            // (the vertical slab a little wider: the surface may be at 0 or 1)
            let pad = if k == 2 { 1e-3 / d[k].abs() } else { 0.0 };
            t0 = t0.max(a.min(b) - pad);
            t1 = t1.min(a.max(b) + pad);
        } else if o[k] < 0.0 || o[k] > hi {
            return best;
        }
    }
    if t0 > t1 {
        return best;
    }
    let start: [f32; 2] = std::array::from_fn(|k| o[k] + d[k] * t0);
    let mut cell: [i64; 2] =
        std::array::from_fn(|k| ((start[k] / step[k]).floor() as i64).clamp(0, i64::from(cells[k]) - 1));
    let mut enter = t0;
    loop {
        if best.is_some_and(|b| b.t < enter - 1e-6 * enter.abs()) {
            break;
        }
        let (i, j) = (cell[0] as u32, cell[1] as u32);
        let corner = |di: u32, dj: u32| (i + di, j + dj);
        let mut found: Option<Hit> = None;
        // the two triangles of the cell, as the index buffer makes them
        for tri in [[corner(0, 0), corner(0, 1), corner(1, 0)], [corner(1, 0), corner(0, 1), corner(1, 1)]] {
            let v = tri.map(|(i, j)| f.vertex(cells, i, j));
            let (e1, e2) = (sub(v[1], v[0]), sub(v[2], v[0]));
            let p = cross(d, e2);
            let det = dot(e1, p);
            if det.abs() < 1e-12 {
                continue;
            }
            let s = sub(o, v[0]);
            let u = dot(s, p) / det;
            let q = cross(s, e1);
            let w = dot(d, q) / det;
            if u < -1e-5 || w < -1e-5 || u + w > 1.0 + 1e-5 {
                continue;
            }
            let t = dot(e2, q) / det;
            let at: [f32; 3] = std::array::from_fn(|k| o[k] + d[k] * t);
            let (x, y) = pixel_of(f, at[0], at[1]);
            if !opaque(x, y) || found.is_some_and(|h| h.t <= t) {
                continue;
            }
            let n = tri.map(|(i, j)| f.normal(cells, i, j, shape));
            let normal = std::array::from_fn(|k| n[0][k] * (1.0 - u - w) + n[1][k] * u + n[2][k] * w);
            found = Some(Hit { t, at, side: None, normal });
        }
        if let Some(hit) = found
            && best.is_none_or(|b| hit.t < b.t)
        {
            best = Some(hit);
        }
        // the next cell
        let next: [f32; 2] = std::array::from_fn(|k| {
            if d[k] == 0.0 { f32::MAX } else { ((cell[k] + i64::from(d[k] > 0.0)) as f32 * step[k] - o[k]) / d[k] }
        });
        let k = usize::from(next[1] < next[0]);
        if next[k] > t1 {
            break;
        }
        enter = next[k];
        cell[k] += if d[k] > 0.0 { 1 } else { -1 };
        if cell[k] < 0 || cell[k] >= i64::from(cells[k]) {
            break;
        }
    }
    best
}

/// The picture on the CPU as the shader draws it (RGBA, rows from the top), the reference of the tests. `image`:
/// the map's colour of each pixel of the grid (alpha 0: nothing there).
pub fn render(
    f: &Field,
    cells: [u32; 2],
    p: &Projection,
    image: &dyn Fn(usize, usize) -> [u8; 4],
    shading: bool,
    bg: [f32; 4],
) -> Vec<u8> {
    let (w, h) = (p.image[0] as usize, p.image[1] as usize);
    let mut out = Vec::with_capacity(w * h * 4);
    let opaque = |x: usize, y: usize| image(x, y)[3] >= 128;
    for py in 0..h {
        for px in 0..w {
            let hit = cast(f, cells, &p.shape, p.origin([px as f32 + 0.5, py as f32 + 0.5]), p.d, &opaque);
            let colour = match hit {
                None => bg,
                Some(hit) => match hit.side {
                    Some(side) => {
                        let v = GREY * SIDE_LIGHT[usize::from(side)];
                        [v, v, v, 1.0]
                    }
                    None => {
                        let (x, y) = pixel_of(f, hit.at[0], hit.at[1]);
                        let c = image(x, y);
                        let light = if shading { shade(hit.normal) } else { 1.0 };
                        let c = [c[0], c[1], c[2]].map(|v| (f32::from(v) / 255.0 * light).min(1.0));
                        [c[0], c[1], c[2], 1.0]
                    }
                },
            };
            out.extend(colour.map(|v| (v * 255.0).round() as u8));
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------
// The GPU
// ---------------------------------------------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    /// the screen's right, up and forward, in the world
    right: [f32; 4],
    up: [f32; 4],
    forward: [f32; 4],
    /// a voxel's size in the world; w: the radius (the depth's scale)
    voxel: [f32; 4],
    /// pixels a world unit, the picture's size, 1: shaded
    view: [f32; 4],
    /// the camera's pan
    pan: [f32; 4],
    /// the grid, the cells
    grid: [u32; 4],
}

/// The mesh's triangles, as the shader numbers its vertices: the surface's ((cells + 1) along each side), then the
/// sides' (a top and a bottom vertex at each step of north, south, west and east), then the base's four.
fn indices(cells: [u32; 2]) -> Vec<u32> {
    let [cx, cy] = cells;
    let row = cx + 1;
    let mut out = Vec::with_capacity((cx * cy * 6 + (cx + cy) * 12 + 6) as usize);
    for j in 0..cy {
        for i in 0..cx {
            let a = j * row + i;
            out.extend([a, a + row, a + 1, a + 1, a + row, a + row + 1]);
        }
    }
    let mut first = row * (cy + 1);
    for n in [cx, cx, cy, cy] {
        for k in 0..n {
            let a = first + 2 * k;
            out.extend([a, a + 1, a + 2, a + 2, a + 1, a + 3]);
        }
        first += 2 * (n + 1);
    }
    out.extend([first, first + 1, first + 2, first + 2, first + 1, first + 3]);
    out
}

/// The terrain's pipeline and what it keeps on the GPU.
pub struct Renderer {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    uniform: wgpu::Buffer,
    /// the heights, and the key they were uploaded with
    heights: Option<(u64, [u32; 2], wgpu::TextureView)>,
    mesh: Option<([u32; 2], wgpu::Buffer, u32)>,
}

/// What one picture of the terrain is drawn from.
pub struct Picture<'a> {
    pub camera: Camera,
    pub shape: Shape,
    pub cells: [u32; 2],
    /// the map's picture of the grid (a target of the grid's size, its alpha 0 where there is nothing)
    pub image_slot: i32,
    pub shading: bool,
    pub bg: [f32; 4],
    /// the heights' key and values (uploaded when the key is another)
    pub heights_key: u64,
    pub heights: Field<'a>,
}

impl Renderer {
    /// From the device alone, for a thread of its own.
    pub fn for_device(d: &wgpu::Device) -> Renderer {
        let both = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let d2 = wgpu::TextureViewDimension::D2;
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("terrain"),
            entries: &[
                buffer_entry(0, both, wgpu::BufferBindingType::Uniform, false),
                tex_entry(1, both, d2, false),
                tex_entry(2, wgpu::ShaderStages::FRAGMENT, d2, false),
            ],
        });
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("terrain"),
            source: wgpu::ShaderSource::Wgsl(include_str!("terrain.wgsl").into()),
        });
        let pipeline_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("terrain"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("terrain"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: crate::DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: TARGET_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let uniform = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain"),
            size: size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Renderer { pipeline, layout, uniform, heights: None, mesh: None }
    }

    /// The heights and the mesh let go (the tab closed).
    pub fn release(&mut self) {
        self.heights = None;
        self.mesh = None;
    }

    /// Draws the picture into target `slot` of `size` pixels (made if needed). False: nothing submitted (no image).
    pub fn draw(&mut self, gpu: &mut Gpu, slot: i32, size: [u32; 2], p: &Picture) -> bool {
        let grid = [p.heights.w as u32, p.heights.h as u32];
        gpu.ensure_target(slot, size);
        let d = &gpu.device;
        if self.heights.as_ref().is_none_or(|h| h.0 != p.heights_key || h.1 != grid) {
            let extent = wgpu::Extent3d { width: grid[0], height: grid[1], depth_or_array_layers: 1 };
            let texture = d.create_texture_with_data(
                &gpu.queue,
                &wgpu::TextureDescriptor {
                    label: Some("terrain heights"),
                    size: extent,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::R32Float,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                bytemuck::cast_slice(p.heights.z),
            );
            self.heights = Some((p.heights_key, grid, texture.create_view(&Default::default())));
        }
        if self.mesh.as_ref().is_none_or(|m| m.0 != p.cells) {
            let list = indices(p.cells);
            let buffer = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("terrain mesh"),
                contents: bytemuck::cast_slice(&list),
                usage: wgpu::BufferUsages::INDEX,
            });
            self.mesh = Some((p.cells, buffer, list.len() as u32));
        }
        let (Some((_, _, heights)), Some((_, mesh, count))) = (&self.heights, &self.mesh) else { return false };
        let Some(image) = gpu.targets.get(&p.image_slot).filter(|t| t.size == grid) else { return false };
        let Some(target) = gpu.targets.get(&slot) else { return false };
        let size = target.size.map(|v| v as f32);
        let projection = Projection::new(&p.camera, &p.shape, size);
        let (right, up, forward) = p.camera.basis();
        let wide = |v: [f32; 3], w: f32| [v[0], v[1], v[2], w];
        let params = Params {
            right: wide(right, 0.0),
            up: wide(up, 0.0),
            forward: wide(forward, 0.0),
            voxel: wide(p.shape.voxel_size(), p.shape.radius()),
            view: [projection.ppu, size[0], size[1], f32::from(u8::from(p.shading))],
            pan: [p.camera.pan[0], p.camera.pan[1], 0.0, 0.0],
            grid: [grid[0], grid[1], p.cells[0], p.cells[1]],
        };
        gpu.queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&params));
        let tv = wgpu::BindingResource::TextureView;
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("terrain"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: tv(heights) },
                wgpu::BindGroupEntry { binding: 2, resource: tv(&image.view) },
            ],
        });
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("terrain"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: f64::from(p.bg[0]),
                            g: f64::from(p.bg[1]),
                            b: f64::from(p.bg[2]),
                            a: f64::from(p.bg[3]),
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &target.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0), store: wgpu::StoreOp::Discard }),
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.set_index_buffer(mesh.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..*count, 0, 0..1);
        }
        gpu.queue.submit([enc.finish()]);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mesh_keeps_its_shape_within_the_most_cells() {
        assert_eq!(mesh_cells([100, 60], 1023), [100, 60]);
        assert_eq!(mesh_cells([4000, 2000], 1000), [1000, 500]);
        assert_eq!(mesh_cells([1, 1], 1023), [1, 1]);
        // every index names a vertex: (cells + 1) squared, the sides' pairs and the base's four
        let list = indices([3, 2]);
        let vertices = 4 * 3 + 2 * (4 + 4 + 3 + 3) + 4;
        assert_eq!(list.len(), 3 * 2 * 6 + 2 * (3 + 2) * 6 + 6);
        assert_eq!(list.iter().max(), Some(&(vertices as u32 - 1)));
    }

    #[test]
    fn a_ray_from_above_meets_the_slope_at_its_height() {
        // rising eastwards from 0 to 1 over 8 pixels
        let z: Vec<f32> = (0..8 * 4).map(|i| (i % 8) as f32 / 7.0).collect();
        let f = Field { w: 8, h: 4, z: &z };
        let s = shape([8, 4], [800.0, 400.0], 100.0, 1.0);
        let hit = cast(&f, [8, 4], &s, [4.0, 2.0, 5.0], [1e-7, 1e-7, -1.0], &|_, _| true).unwrap();
        assert_eq!(hit.side, None);
        assert!((hit.at[2] - f.at(4.0, 2.0)).abs() < 1e-5 && (hit.at[2] - 0.5).abs() < 1e-5, "{hit:?}");
        // the slope faces west, towards the light's side, so brighter than flat ground
        assert!(hit.normal[0] < 0.0 && shade(hit.normal) > 1.0, "{:?}", hit.normal);
        assert_eq!(shade([0.0, 0.0, 1.0]), 1.0);
        // nothing where the image has nothing
        assert_eq!(cast(&f, [8, 4], &s, [4.0, 2.0, 5.0], [1e-7, 1e-7, -1.0], &|x, _| x != 4), None);
    }
}
