// The terrain (terrain.rs): a regular mesh over the grid of the heights, its vertices made here from their numbers
// (no vertex buffer), raised by the heights' texture, in the map's colours (a picture of the grid, alpha 0 where
// there is nothing). Then the grey sides down to the lowest height, and the base.

struct Params {
    right: vec4<f32>,
    up: vec4<f32>,
    forward: vec4<f32>,
    voxel: vec4<f32>,      // a voxel's size in the world; w: the box's radius
    view: vec4<f32>,       // pixels a world unit, the picture's width and height, 1: shaded
    pan: vec4<f32>,
    grid: vec4<u32>,       // the grid's size, the cells of the mesh
};

@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var heights: texture_2d<f32>;
@group(0) @binding(2) var image: texture_2d<f32>;

const LIGHT = vec3<f32>(-0.4703604, 0.4703604, 0.7465053);

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) at: vec2<f32>,                        // column and row of the grid
    @location(1) normal: vec3<f32>,
    @location(2) @interpolate(flat) side: u32,         // 0 the surface; 1-4 north, south, west, east; 5 the base
};

// Bilinear between the pixels' centres (Field::at).
fn height(col: f32, row: f32) -> f32 {
    let size = vec2<i32>(u.grid.xy);
    let p = clamp(vec2<f32>(col, row) - 0.5, vec2<f32>(0.0), vec2<f32>(size - 1));
    let a = vec2<i32>(p);
    let b = min(a + 1, size - 1);
    let f = p - vec2<f32>(a);
    let v0 = textureLoad(heights, a, 0).r;
    let v1 = textureLoad(heights, vec2<i32>(b.x, a.y), 0).r;
    let v2 = textureLoad(heights, vec2<i32>(a.x, b.y), 0).r;
    let v3 = textureLoad(heights, b, 0).r;
    let top = v0 + (v1 - v0) * f.x;
    let bottom = v2 + (v3 - v2) * f.x;
    return top + (bottom - top) * f.y;
}

// Vertex (i, j) of the mesh: column, row, z.
fn vertex(i: u32, j: u32) -> vec3<f32> {
    let col = f32(i) * f32(u.grid.x) / f32(u.grid.z);
    let row = f32(j) * f32(u.grid.y) / f32(u.grid.w);
    return vec3<f32>(col, row, height(col, row));
}

fn normal_at(i: u32, j: u32) -> vec3<f32> {
    let i0 = max(i, 1u) - 1u;
    let i1 = min(i + 1u, u.grid.z);
    let j0 = max(j, 1u) - 1u;
    let j1 = min(j + 1u, u.grid.w);
    let a = vertex(i0, j);
    let b = vertex(i1, j);
    let c = vertex(i, j0);
    let d = vertex(i, j1);
    let east = (b.z - a.z) * u.voxel.z / max((b.x - a.x) * u.voxel.x, 1e-30);
    let north = -(d.z - c.z) * u.voxel.z / max((d.y - c.y) * u.voxel.y, 1e-30);
    return normalize(vec3<f32>(-east, -north, 1.0));
}

// A point (column, row, z) on the screen, the nearer the smaller its depth.
fn screen(v: vec3<f32>) -> vec4<f32> {
    let w = vec3<f32>(
        (v.x - f32(u.grid.x) / 2.0) * u.voxel.x,
        (f32(u.grid.y) / 2.0 - v.y) * u.voxel.y,
        (v.z - 0.5) * u.voxel.z);
    let x = (dot(w, u.right.xyz) - u.pan.x) * u.view.x * 2.0 / u.view.y;
    let y = (dot(w, u.up.xyz) - u.pan.y) * u.view.x * 2.0 / u.view.z;
    let depth = 0.5 + dot(w, u.forward.xyz) / (2.02 * u.voxel.w);
    return vec4<f32>(x, y, depth, 1.0);
}

@vertex
fn vs(@builtin(vertex_index) index: u32) -> VOut {
    let row = u.grid.z + 1u;
    let surface = row * (u.grid.w + 1u);
    var o: VOut;
    o.normal = vec3<f32>(0.0, 0.0, 1.0);
    var v: vec3<f32>;
    if (index < surface) {
        let i = index % row;
        let j = index / row;
        v = vertex(i, j);
        o.normal = normal_at(i, j);
        o.side = 0u;
    } else {
        var k = index - surface;
        var side = 0u;
        var counts = array<u32, 4>(u.grid.z, u.grid.z, u.grid.w, u.grid.w);
        while (side < 4u && k >= 2u * (counts[side] + 1u)) {
            k -= 2u * (counts[side] + 1u);
            side++;
        }
        if (side == 4u) {
            v = vec3<f32>(f32(k & 1u) * f32(u.grid.x), f32(k >> 1u) * f32(u.grid.y), 0.0);
        } else {
            let step = k / 2u;
            var ij = vec2<u32>(step, 0u);
            if (side == 1u) { ij = vec2<u32>(step, u.grid.w); }
            if (side == 2u) { ij = vec2<u32>(0u, step); }
            if (side == 3u) { ij = vec2<u32>(u.grid.z, step); }
            v = vertex(ij.x, ij.y);
            if ((k & 1u) == 1u) { v.z = 0.0; }
        }
        o.side = side + 1u;
    }
    o.at = v.xy;
    o.pos = screen(v);
    return o;
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
    let size = vec2<i32>(u.grid.xy);
    let p = clamp(vec2<i32>(floor(in.at)), vec2<i32>(0), size - 1);
    let c = textureLoad(image, p, 0);
    if (c.a < 0.5) { discard; }
    if (in.side != 0u) {
        var light = array<f32, 5>(0.90, 0.75, 0.85, 0.70, 0.60);
        return vec4<f32>(vec3<f32>(0.36 * light[in.side - 1u]), 1.0);
    }
    var shade = 1.0;
    if (u.view.w > 0.5) {
        shade = clamp(1.0 + 0.5 * (dot(normalize(in.normal), LIGHT) - LIGHT.z), 0.6, 1.15);
    }
    return vec4<f32>(min(c.rgb * shade, vec3<f32>(1.0)), 1.0);
}
