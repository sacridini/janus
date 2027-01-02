// The 3D cube (cube3d.rs): the series or the spectrum as an opaque block, x the columns, y the rows, z the slots
// of the time (or wavelength) axis, bottom to top. One triangle covers the target; each fragment walks an
// orthographic ray through the grid voxel by voxel (Amanatides and Woo) to the first voxel that is shown, reading
// the map's own texture of the dates. A voxel shows its value, or the value less a reference (an anomaly, a
// change: quantity_at). Bricks with nothing to show are crossed in one step. With a curtain there is no block: each
// ray meets the planes of a line's stretches, and the floor under them (curtain). The CPU's walk and colours
// (cube3d.rs) are the same operations in the same order.

struct Params {
    o: vec4<f32>,      // the ray's origin at the target's pixel (0, 0), in voxels
    dx: vec4<f32>,     // what a pixel to the right adds to it
    dy: vec4<f32>,     // what a pixel down adds to it
    d: vec4<f32>,      // the rays' direction (all parallel), no component 0
    size: vec4<u32>,   // columns, rows, slots; w the bits of a NaN
    rgb: vec4<i32>,    // the top face's composite: three dates; w 1: on
    range: vec4<f32>,  // x, y the colormap's range; z, w the composite's
    bg: vec4<f32>,
    flags: vec4<u32>,  // x 0 values, 1 gaps; y classes; z bricks; w rays a pixel along each side
    shown: vec4<f32>,  // x, y the values shown; z, w the same in the bricks' steps
    // x cut; y the filter: 0 none, 1 the others hidden, 2 dimmed; z the quantity: 0 the value, 1 less its month's
    // mean, 2 less the pixel's mean, 3 less a date's, 4 less the one before; of classes, the class where it changed:
    // 5 since the date before, 6 since the first
    more: vec4<u32>,
    lo: vec4<u32>,     // the box as it is cropped and cut: its first voxel
    hi: vec4<u32>,     // and the one past its last
    // the curtain: x its stretches, y 1: on; z the floor's slot from 1 (0: no floor); w 1: the first times alone
    wall: vec4<u32>,
    ground: vec4<f32>, // x, y a voxel's size on the ground
    // the changes of class: x from, y to (-1: any); z 0: not changes, 1: the changes alone, 2: the rest grey
    pair: vec4<i32>,
    stretches: array<vec4<f32>, 64>, // the ends of the curtain's stretches, in voxels
};

@group(0) @binding(0) var<uniform> u: Params;
@group(0) @binding(1) var cube: texture_2d_array<f32>;
@group(0) @binding(2) var stats0: texture_2d<f32>;
// per slot, bottom to top: x its date (-1: nothing there, a break of the spectrum, a date not read or out of the
// season; -2: the space between two plates, not counted in looking back and casting no shadow); y what the
// quantity needs: the calendar month (0 to 11), the date compared with (-1: none) or the lowest slot looked at; z, w
// the bits of its date's own range, where each date has one (OWN_RANGES)
@group(0) @binding(3) var<storage, read> slots: array<vec4<i32>>;
// per brick of 4 x 4 x 4 voxels: x, y its least and largest value in 255 steps of the cube's range (rounded
// outwards); z has nodata, w has a value
@group(0) @binding(4) var bricks: texture_3d<f32>;
@group(0) @binding(5) var cmap: texture_2d<f32>;
@group(0) @binding(6) var cmap_sampler: sampler;
@group(0) @binding(7) var class_lut: texture_2d<f32>;
// per pixel, the mean of each calendar month's values (a layer each): cube3d_means.wgsl
@group(0) @binding(8) var means: texture_2d_array<f32>;
// "First time only", per pixel: all bits set for none, else the slot, its date's place in the colormap in bits 16
// to 23 and bit 24 where it was already there (FirstTimes)
@group(0) @binding(9) var firsts: texture_2d<u32>;

// What the picture is of, fixed when the pipeline is made (Variant in cube3d.rs): Direct3D's FXC compiler writes every
// function out at each of its calls, and one program for all of it took it 12 s; what a variant does not use is left
// out of it.
override CURTAIN: bool = false;
override FIRST: bool = false;
override GAPS: bool = false;
override CLASSES: bool = false;
// each slot's values are coloured by the slot's own range
override OWN_RANGES: bool = false;
override QUANTITY: u32 = 0u;

const BRICK: vec3<i32> = vec3<i32>(4, 4, 4);
// the light of a slab's top seen through the break above it
const SHADOW: f32 = 0.35;
// the light of what is seen through the holes of the date the block is cut at
const CUT_SHADOW: f32 = 0.45;
// with this many slots or fewer a darker line parts them on the side faces (once a slot is 4 pixels or more)
const LINE_SLOTS: u32 = 12u;
const LINE_LIGHT: f32 = 0.55;
// the light of the image on the floor under a curtain
const FLOOR_LIGHT: f32 = 0.55;
// the light grey of a pixel already there at its first date
const ALREADY: f32 = 0.55;
const WARM: vec3<f32> = vec3<f32>(0.90980392, 0.50196078, 0.17254902);

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let c = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(c * 2.0 - 1.0, 0.0, 1.0);
}

// NaN by its bits: compilers may fold x != x away.
fn is_nan(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u;
}

fn value_at(p: vec2<i32>, lay: i32) -> f32 {
    return textureLoad(cube, p, lay, 0).r;
}

fn class_color(v: f32) -> vec4<f32> {
    let c = i32(floor(v + 0.5));
    let n = i32(textureDimensions(class_lut).x);
    if (c >= 0 && c < n) {
        return textureLoad(class_lut, vec2<i32>(c, 0), 0);
    }
    return vec4<f32>(0.5, 0.5, 0.5, 1.0);
}

// What the voxel at pixel `p`, slot `z`, shows: its value, or the value less its reference. NaN: nothing (no value,
// or no reference).
fn quantity_at(p: vec2<i32>, z: i32) -> f32 {
    let s = slots[z];
    if (s.x < 0) {
        return bitcast<f32>(u.size.w);
    }
    let v = value_at(p, s.x);
    let what = QUANTITY;
    if (what == 0u || is_nan(v)) {
        return v;
    }
    var r = bitcast<f32>(u.size.w);
    if (what == 1u) {
        r = textureLoad(means, p, s.y, 0).r;
    } else if (what == 2u) {
        r = textureLoad(stats0, p, 0).x;
    } else if (what == 3u) {
        if (s.y >= 0) {
            r = value_at(p, s.y);
        }
    } else if (what == 6u) {
        // the pixel's first valid value from the lowest slot up
        for (var k = min(s.y, z); k <= z; k++) {
            let lay = slots[k].x;
            if (lay >= 0) {
                let first = value_at(p, lay);
                if (!is_nan(first)) {
                    r = first;
                    break;
                }
            }
        }
    } else {
        // the pixel's valid value before, past gaps
        var left = 8;
        for (var k = z - 1; k >= 0 && left > 0; k--) {
            let lay = slots[k].x;
            if (lay != -2) {
                left--;
            }
            if (lay >= 0) {
                let before = value_at(p, lay);
                if (!is_nan(before)) {
                    r = before;
                    break;
                }
            }
        }
    }
    if (is_nan(r)) {
        return r;
    }
    if (what >= 5u) {
        let was = i32(floor(r + 0.5));
        let now = i32(floor(v + 0.5));
        if (was == now || (u.pair.x >= 0 && was != u.pair.x) || (u.pair.y >= 0 && now != u.pair.y)) {
            return bitcast<f32>(u.size.w);
        }
        return v;
    }
    return v - r;
}

// Whether the (valid) value is in the filter's range.
fn passes(v: f32) -> bool {
    return u.more.y == 0u || (v >= u.shown.x && v <= u.shown.y);
}

// A colour dimmed to a dark grey, as the map draws a value outside the highlight (display.wgsl, `dimmed`).
fn dimmed(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(0.06 + 0.3 * dot(c, vec3<f32>(0.299, 0.587, 0.114)));
}

// A value of slot `z` put where the colormap's range (u.range) has it: as it is, unless each date has a range of its
// own. The filter looks at the value before this.
fn scaled(v: f32, z: i32) -> f32 {
    if (!OWN_RANGES) {
        return v;
    }
    let s = slots[z];
    let lo = bitcast<f32>(s.z);
    let hi = bitcast<f32>(s.w);
    return u.range.x + (v - lo) / (hi - lo) * (u.range.y - u.range.x);
}

fn map_color(v: f32) -> vec3<f32> {
    let t = norm(v, u.range.x, u.range.y);
    return textureSampleLevel(cmap, cmap_sampler, vec2<f32>(t * (255.0 / 256.0) + 0.5 / 256.0, 0.5), 0.0).rgb;
}

// Whether the voxel is shown.
fn solid(cell: vec3<i32>) -> bool {
    let lay = slots[cell.z].x;
    if (lay < 0) {
        return false;
    }
    if (GAPS) {
        // a gap of a pixel that has a value at some date
        return is_nan(value_at(cell.xy, lay)) && textureLoad(stats0, cell.xy, 0).w > 0.0;
    }
    // (the map says which: a lasting change may not be one from the date before)
    if (FIRST) {
        return (textureLoad(firsts, cell.xy, 0).x & 0xffffu) == u32(cell.z) && !is_nan(value_at(cell.xy, lay));
    }
    var v = quantity_at(cell.xy, cell.z);
    if (is_nan(v) && u.pair.z == 2) {
        v = value_at(cell.xy, lay);
    }
    if (is_nan(v)) {
        return false;
    }
    if (CLASSES) {
        return class_color(v).a != 0.0;
    }
    return u.more.y != 1u || passes(v);
}

fn norm(v: f32, lo: f32, hi: f32) -> f32 {
    return clamp((v - lo) / (hi - lo), 0.0, 1.0);
}

// The top at its colour (as the map's), the other faces a little darker, the hue kept.
fn face_shade(axis: i32, dz: f32) -> f32 {
    if (axis == 2) {
        return select(0.70, 1.0, dz < 0.0);
    }
    if (axis == 0) {
        return 0.80;
    }
    return 0.90;
}

// A gap's light: full on a face of the box; inside it, seen through voxels with values, dim and dimmer with
// depth.
fn gap_light(depth: f32) -> f32 {
    if (depth > 1e-4) {
        return 0.22 + 0.30 * exp(-depth * 8.0);
    }
    return 1.0;
}

// The light of a value shown inside a filtered block, `depth` in; more of it for anomalies and changes, whose
// colormap's ends are dark themselves.
fn filtered_light(depth: f32) -> f32 {
    if (QUANTITY == 0u) {
        return 0.45 + 0.40 * exp(-depth * 8.0);
    }
    return 0.75 + 0.25 * exp(-depth * 8.0);
}

// The colour of `v` where what a pixel covers has the mean `all` and this share of it in the filter's range.
fn ramp(v: f32, share: f32, all: f32) -> vec3<f32> {
    var colour = map_color(v);
    if (u.more.y == 2u && share < 1.0) {
        // (by the square root of the share: a few inside are still seen, and look far from all inside)
        colour = mix(dimmed(map_color(all)), colour, sqrt(share));
    }
    return colour;
}

// Whether the boundary under slot `line` parts a plate from the space between two.
fn parts_plates(line: i32) -> bool {
    return slots[line].x == -2 || slots[line - 1].x == -2;
}

// A class's colour in the light `light`; grey where the voxel is not one of the changes asked for (`v` NaN).
fn class_light(v: f32, cell: vec3<i32>, light: f32) -> vec3<f32> {
    if (u.pair.z != 0 && is_nan(v)) {
        return dimmed(class_color(value_at(cell.xy, slots[cell.z].x)).rgb) * light;
    }
    return class_color(v).rgb * light;
}

// The colour of a voxel of the first times: its date's in the colormap.
fn first_color(p: vec2<i32>) -> vec3<f32> {
    let word = textureLoad(firsts, p, 0).x;
    if ((word >> 24u) != 0u) {
        return vec3<f32>(ALREADY);
    }
    let t = f32((word >> 16u) & 0xffu) / 255.0;
    return textureSampleLevel(cmap, cmap_sampler, vec2<f32>(t * (255.0 / 256.0) + 0.5 / 256.0, 0.5), 0.0).rgb;
}

// The colour of a shown voxel entered through a face across `axis`, `inward` inside the box, at the height `at`
// (slots from the bottom).
fn voxel_color(cell: vec3<i32>, axis: i32, inward: f32, at: f32) -> vec3<f32> {
    let d = u.d.xyz;
    // a plate's own face, met from the space beside it: lit as a face of the box, however far inside it is
    var depth = inward;
    let beside = cell.z + select(-1, 1, d.z < 0.0);
    if (axis == 2 && beside >= i32(u.lo.z) && beside < i32(u.hi.z)) {
        if (slots[beside].x == -2) {
            depth = 0.0;
        }
    }
    var shade = face_shade(axis, d.z);
    // on a side face, what a pixel covers of it: slots up it, columns (rows) along it
    var tall = 0.0;
    var wide = 0.0;
    if (axis != 2) {
        // (the face's own axis, x or y; no vector is indexed by a variable anywhere here: Direct3D's FXC
        // compiler refuses that inside loops)
        let across = select(vec3<f32>(u.dx.y, u.dy.y, d.y), vec3<f32>(u.dx.x, u.dy.x, d.x), axis == 0);
        let side = select(vec3<f32>(u.dx.x, u.dy.x, d.x), vec3<f32>(u.dx.y, u.dy.y, d.y), axis == 0);
        tall = max(abs(u.dx.z - d.z * across.x / across.z), abs(u.dy.z - d.z * across.y / across.z));
        wide = max(abs(side.x - side.z * across.x / across.z), abs(side.y - side.z * across.y / across.z));
        if (u.hi.z - u.lo.z <= LINE_SLOTS && tall < 0.25) {
            let line = floor(at + 0.5);
            if (line >= f32(u.lo.z) + 1.0 && line <= f32(u.hi.z) - 1.0 && abs(at - line) < 0.5 * tall) {
                if (!parts_plates(i32(line))) {
                    shade *= LINE_LIGHT;
                }
            }
        }
    }
    if (GAPS) {
        return WARM * shade * gap_light(depth);
    }
    // (the first times: the date's colour in the face's light alone, so that from above they are a map of when)
    if (FIRST) {
        return first_color(cell.xy) * shade;
    }
    // the top of the slab under a break (an empty slot), or what the holes of the date cut at show: in shadow
    var light = shade;
    if (depth > 1e-4) {
        var under = false;
        if (axis == 2 && cell.z + 1 < i32(u.hi.z)) {
            under = slots[cell.z + 1].x < 0;
        }
        if (under) {
            light = shade * SHADOW;
        } else if (u.more.y == 1u || u.pair.z == 1) {
            light = shade * filtered_light(depth);
        } else if (axis == 2 && u.more.x == 1u) {
            light = shade * CUT_SHADOW;
        }
    }
    var v = quantity_at(cell.xy, cell.z);
    if (CLASSES) {
        return class_light(v, cell, light);
    }
    // where the others are dimmed: how much of what the pixel covers is in the range, and the mean of all of it
    var share = select(0.0, 1.0, passes(v));
    v = scaled(v, cell.z);
    var all = v;
    if (axis != 2) {
        // where several dates fall within a pixel (and, once still, several columns): their mean around the hit,
        // so that dense series neither shimmer nor streak. The rays of a pixel share it between them.
        let n = f32(u.flags.w);
        let count = i32(min(tall / n + 0.5, 16.0 / n));
        var cols = 1;
        if (u.flags.w > 1u) {
            cols = i32(clamp(wide / n + 0.5, 1.0, 4.0));
        }
        if (count >= 2 || cols >= 2) {
            let dates = max(count, 1);
            let first = cell.z - dates / 2;
            let column = select(cell.x, cell.y, axis == 0);
            // (within the box: the side of a cropped one averages nothing outside it)
            let low = select(i32(u.lo.x), i32(u.lo.y), axis == 0);
            let high = select(i32(u.hi.x), i32(u.hi.y), axis == 0);
            let left = column - cols / 2;
            var sum = 0.0;
            var found = 0.0;
            var sum_all = 0.0;
            var found_all = 0.0;
            for (var k = 0; k < dates; k++) {
                let z = first + k;
                if (z < i32(u.lo.z) || z >= i32(u.hi.z)) { continue; }
                if (slots[z].x < 0) { continue; }
                for (var c = 0; c < cols; c++) {
                    let i = left + c;
                    if (i < low || i >= high) { continue; }
                    let x = quantity_at(select(vec2<i32>(i, cell.y), vec2<i32>(cell.x, i), axis == 0), z);
                    if (is_nan(x)) { continue; }
                    let y = scaled(x, z);
                    sum_all += y;
                    found_all += 1.0;
                    if (!passes(x)) { continue; }
                    sum += y;
                    found += 1.0;
                }
            }
            if (found > 0.0) {
                v = sum / found;
            }
            if (found_all > 0.0) {
                share = found / found_all;
                all = sum_all / found_all;
            }
        }
    }
    return ramp(v, share, all) * light;
}

// Whether the voxel walk would have crossed the boundary `plane` of axis `b` before it crosses, at `te`, one of
// axis `a` (ties go to the lower axis).
fn crossed(plane: i32, o: f32, inv: f32, te: f32, b: i32, a: i32) -> bool {
    let t = (f32(plane) - o) * inv;
    return t < te || (t == te && b < a);
}

// The cell along axis `b`, within a brick's lo..hi, that the voxel walk would be in at `te`: the floor of the
// point, moved by one where rounding put it on the wrong side of a boundary.
fn cell_at(o: f32, d: f32, inv: f32, te: f32, lo: i32, hi: i32, b: i32, a: i32) -> i32 {
    var c = clamp(i32(floor(o + d * te)), lo, hi - 1);
    if (d > 0.0) {
        if (c < hi - 1 && crossed(c + 1, o, inv, te, b, a)) {
            c += 1;
        } else if (c > lo && !crossed(c, o, inv, te, b, a)) {
            c -= 1;
        }
    } else {
        if (c > lo && crossed(c, o, inv, te, b, a)) {
            c -= 1;
        } else if (c < hi - 1 && !crossed(c + 1, o, inv, te, b, a)) {
            c += 1;
        }
    }
    return c;
}

// The axis of the first boundary met: the least of the three, ties to the lower axis.
fn first_axis(t: vec3<f32>) -> i32 {
    if (t.x <= t.y && t.x <= t.z) {
        return 0;
    }
    if (t.y <= t.z) {
        return 1;
    }
    return 2;
}

fn one_axis(a: i32) -> vec3<bool> {
    return vec3<i32>(a) == vec3<i32>(0, 1, 2);
}

fn cross2(a: vec2<f32>, b: vec2<f32>) -> f32 {
    return a.x * b.y - a.y * b.x;
}

// The colour of a shown voxel on the curtain's wall: on stretch `k`, `along` voxels from its first vertex, at the
// height `at`. One light a stretch, by the way it faces.
fn wall_color(cell: vec3<i32>, k: i32, along: f32, at: f32) -> vec3<f32> {
    let d = u.d.xyz;
    let ends = u.stretches[k];
    let a = ends.xy;
    let e = ends.zw - ends.xy;
    let len = length(e);
    let normal = vec2<f32>(e.y * u.ground.y, e.x * u.ground.x);
    var shade = 0.80 + 0.20 * abs(normal.y) / length(normal);
    // what a pixel covers of the wall: slots up it, voxels along it
    let denom = cross2(d.xy, e);
    let tall = max(abs(u.dx.z - d.z * cross2(u.dx.xy, e) / denom), abs(u.dy.z - d.z * cross2(u.dy.xy, e) / denom));
    let wide = max(abs(cross2(u.dx.xy, d.xy) * len / denom), abs(cross2(u.dy.xy, d.xy) * len / denom));
    if (u.hi.z - u.lo.z <= LINE_SLOTS && tall < 0.25) {
        let line = floor(at + 0.5);
        if (line >= f32(u.lo.z) + 1.0 && line <= f32(u.hi.z) - 1.0 && abs(at - line) < 0.5 * tall) {
            if (!parts_plates(i32(line))) {
                shade *= LINE_LIGHT;
            }
        }
    }
    if (GAPS) {
        return WARM * shade;
    }
    if (FIRST) {
        return first_color(cell.xy) * shade;
    }
    var v = quantity_at(cell.xy, cell.z);
    if (CLASSES) {
        return class_light(v, cell, shade);
    }
    // the mean of the dates within the pixel, and once still of the voxels along the stretch (as on a side face)
    var share = select(0.0, 1.0, passes(v));
    v = scaled(v, cell.z);
    var all = v;
    let n = f32(u.flags.w);
    let count = i32(min(tall / n + 0.5, 16.0 / n));
    var cols = 1;
    if (u.flags.w > 1u) {
        cols = i32(clamp(wide / n + 0.5, 1.0, 4.0));
    }
    if (count >= 2 || cols >= 2) {
        let dates = max(count, 1);
        let first = cell.z - dates / 2;
        var sum = 0.0;
        var found = 0.0;
        var sum_all = 0.0;
        var found_all = 0.0;
        for (var j = 0; j < dates; j++) {
            let z = first + j;
            if (z < i32(u.lo.z) || z >= i32(u.hi.z)) { continue; }
            if (slots[z].x < 0) { continue; }
            for (var c = 0; c < cols; c++) {
                let on = along + f32(c - cols / 2);
                if (on < 0.0 || on > len) { continue; }
                let p = floor(a + e * (on / len));
                if (any(p < vec2<f32>(u.lo.xy)) || any(p >= vec2<f32>(u.hi.xy))) { continue; }
                let x = quantity_at(vec2<i32>(p), z);
                if (is_nan(x)) { continue; }
                let y = scaled(x, z);
                sum_all += y;
                found_all += 1.0;
                if (!passes(x)) { continue; }
                sum += y;
                found += 1.0;
            }
        }
        if (found > 0.0) {
            v = sum / found;
        }
        if (found_all > 0.0) {
            share = found / found_all;
            all = sum_all / found_all;
        }
    }
    return ramp(v, share, all) * shade;
}

// The curtain: the nearest point of the wall where the ray from `o` meets a voxel shown, else the floor under it.
fn curtain(o: vec3<f32>) -> vec4<f32> {
    let d = u.d.xyz;
    let lo = vec3<f32>(u.lo.xyz);
    let hi = vec3<f32>(u.hi.xyz);
    let first = vec3<i32>(u.lo.xyz);
    let last = vec3<i32>(u.hi.xyz);
    let most = max(abs(d.x), max(abs(d.y), abs(d.z)));
    var best = 0.0;
    var stretch = -1;
    var cell = vec3<i32>(0);
    var along = 0.0;
    var height = 0.0;
    for (var k = 0; k < i32(u.wall.x); k++) {
        let ends = u.stretches[k];
        let a = ends.xy;
        let e = ends.zw - ends.xy;
        let len = length(e);
        let denom = cross2(d.xy, e);
        // (seen edge on, as from straight above, it is not there)
        if (abs(denom) <= 1e-5 * len * most) { continue; }
        let q = a - o.xy;
        let t = cross2(q, e) / denom;
        var s = cross2(q, d.xy) / denom;
        if (t <= 0.0 || s < -1e-4 || s > 1.0 + 1e-4 || (stretch >= 0 && t >= best)) { continue; }
        s = clamp(s, 0.0, 1.0);
        // (from the stretch's own numbers: a line along a column stays in it)
        let at = vec3<f32>(a + e * s, o.z + d.z * t);
        if (any(at < lo - 1e-3) || any(at > hi + 1e-3)) { continue; }
        let here = clamp(vec3<i32>(floor(at)), first, last - 1);
        if (solid(here)) {
            best = t;
            stretch = k;
            cell = here;
            along = s * len;
            height = at.z;
        }
    }
    if (stretch >= 0) {
        return vec4<f32>(wall_color(cell, stretch, along, height), 1.0);
    }
    // the floor, from above
    if (u.wall.z == 0u || d.z >= 0.0) {
        return vec4<f32>(0.0);
    }
    let z = i32(u.wall.z) - 1;
    let t = (lo.z - o.z) / d.z;
    let at = o.xy + d.xy * t;
    if (any(at < lo.xy) || any(at >= hi.xy)) {
        return vec4<f32>(0.0);
    }
    let p = clamp(vec2<i32>(floor(at)), first.xy, last.xy - 1);
    let lay = slots[z].x;
    if (lay < 0) {
        return vec4<f32>(0.0);
    }
    // (under the gaps, the image's values)
    var v = value_at(p, lay);
    if (!GAPS && u.pair.z == 0) {
        v = quantity_at(p, z);
    }
    if (is_nan(v)) {
        return vec4<f32>(0.0);
    }
    if (CLASSES) {
        let c = class_color(v);
        if (c.a == 0.0) {
            return vec4<f32>(0.0);
        }
        return vec4<f32>(c.rgb * FLOOR_LIGHT, 1.0);
    }
    return vec4<f32>(map_color(scaled(v, z)) * FLOOR_LIGHT, 1.0);
}

// The first times: a pixel has one voxel at most, so the ray goes column by column (a series of hundreds of dates
// would take hundreds of steps down each one) and looks only at that voxel: the walk's own, met at the same face.
// `t0` to `t1` is the ray inside the box, `start` its first voxel.
fn first_trace(o: vec3<f32>, t0: f32, t1: f32, start: vec2<i32>) -> vec4<f32> {
    let d = u.d.xyz;
    let inv = vec3<f32>(1.0) / d;
    let first = vec3<i32>(u.lo.xyz);
    let last = vec3<i32>(u.hi.xyz);
    let forward = d > vec3<f32>(0.0);
    let stp = select(vec3<i32>(-1), vec3<i32>(1), forward);
    let off = select(vec3<f32>(0.0), vec3<f32>(1.0), forward);
    let back = select(vec3<f32>(1.0), vec3<f32>(0.0), forward);
    var column = start;
    let limit = last.x - first.x + last.y - first.y + 3;
    for (var it = 0; it < limit; it++) {
        let z = i32(textureLoad(firsts, column, 0).x & 0xffffu);
        if (z >= first.z && z < last.z) {
            let cell = vec3<i32>(column, z);
            let tin = (vec3<f32>(cell) + back - o) * inv;
            let tout = (vec3<f32>(cell) + off - o) * inv;
            let into = max(max(tin.x, tin.y), tin.z);
            if (max(into, t0) < min(min(tout.x, tout.y), min(tout.z, t1)) && solid(cell)) {
                // (the walk's order at a tie: the higher axis is crossed last)
                var axis = 0;
                if (tin.y >= tin.x) {
                    axis = 1;
                }
                if (tin.z >= max(tin.x, tin.y)) {
                    axis = 2;
                }
                return vec4<f32>(voxel_color(cell, axis, max(into - t0, 0.0), o.z + d.z * into), 1.0);
            }
        }
        let t = (vec2<f32>(column) + off.xy - o.xy) * inv.xy;
        if (min(t.x, t.y) >= t1) {
            break;
        }
        if (t.x <= t.y) {
            column.x += stp.x;
        } else {
            column.y += stp.y;
        }
        if (any(column < first.xy) || any(column >= last.xy)) {
            break;
        }
    }
    return vec4<f32>(0.0);
}

// The colour the ray from `o` meets (a: 1), or nothing (a: 0).
fn trace(o: vec3<f32>) -> vec4<f32> {
    if (CURTAIN) {
        return curtain(o);
    }
    let d = u.d.xyz;
    let inv = vec3<f32>(1.0) / d;
    let first = vec3<i32>(u.lo.xyz);
    let last = vec3<i32>(u.hi.xyz);
    let forward = d > vec3<f32>(0.0);
    let tn = (select(vec3<f32>(last), vec3<f32>(first), forward) - o) * inv;
    let tf = (select(vec3<f32>(first), vec3<f32>(last), forward) - o) * inv;
    let t0 = max(max(tn.x, tn.y), max(tn.z, 0.0));
    let t1 = min(min(tf.x, tf.y), tf.z);
    if (!(t0 < t1)) {
        return vec4<f32>(0.0);
    }
    var axis = 2;
    if (tn.x >= tn.y && tn.x >= tn.z) {
        axis = 0;
    } else if (tn.y >= tn.z) {
        axis = 1;
    }
    var cell = clamp(vec3<i32>(floor(o + d * t0)), first, last - 1);
    cell = select(cell, select(last - 1, first, forward), one_axis(axis));
    if (FIRST && !GAPS) {
        return first_trace(o, t0, t1, cell.xy);
    }
    // the top face of a spectrum: its composite
    if (u.rgb.w == 1 && !GAPS && axis == 2 && d.z < 0.0) {
        let r = value_at(cell.xy, u.rgb.x);
        let g = value_at(cell.xy, u.rgb.y);
        let b = value_at(cell.xy, u.rgb.z);
        if (!(is_nan(r) || is_nan(g) || is_nan(b))) {
            let lo = u.range.z;
            let hi = u.range.w;
            return vec4<f32>(norm(r, lo, hi), norm(g, lo, hi), norm(b, lo, hi), 1.0);
        }
    }
    let stp = select(vec3<i32>(-1), vec3<i32>(1), forward);
    let off = select(vec3<f32>(0.0), vec3<f32>(1.0), forward);
    var checked = vec3<i32>(-1);
    let size = last - first;
    let limit = size.x + size.y + size.z + 3;
    // (the voxel met is coloured after the loop: within it, Windows' software adapter, WARP, reads the slots of
    // another one)
    var met = false;
    for (var it = 0; it < limit; it++) {
        if (u.flags.z == 1u) {
            let brick = cell / BRICK;
            if (any(brick != checked)) {
                let info = textureLoad(bricks, brick, 0);
                var has = select(info.w, info.z, GAPS);
                // none of its values in the filter's range (the ends of the steps are open: a value past the
                // range the bricks were made with is kept there)
                if (u.more.y == 1u) {
                    let least = info.x * 255.0;
                    let most = info.y * 255.0;
                    if ((least > 0.5 && least > u.shown.w) || (most < 254.5 && most < u.shown.z)) {
                        has = 0.0;
                    }
                }
                if (has == 0.0) {
                    // across the brick (what the box has of it) in one step, into the cell the voxel walk would reach
                    let lo = max(brick * BRICK, first);
                    let hi = min(brick * BRICK + BRICK, last);
                    let bt = (vec3<f32>(select(lo, hi, forward)) - o) * inv;
                    let a = first_axis(bt);
                    let te = min(min(bt.x, bt.y), bt.z);
                    let within = vec3<i32>(
                        cell_at(o.x, d.x, inv.x, te, lo.x, hi.x, 0, a),
                        cell_at(o.y, d.y, inv.y, te, lo.y, hi.y, 1, a),
                        cell_at(o.z, d.z, inv.z, te, lo.z, hi.z, 2, a),
                    );
                    cell = select(within, select(lo - 1, hi, forward), one_axis(a));
                    if (any(cell < first) || any(cell >= last)) {
                        break;
                    }
                    axis = a;
                    continue;
                }
                checked = brick;
            }
        }
        if (solid(cell)) {
            met = true;
            break;
        }
        let a = first_axis((vec3<f32>(cell) + off - o) * inv);
        cell = select(cell, cell + stp, one_axis(a));
        if (any(cell < first) || any(cell >= last)) {
            break;
        }
        axis = a;
    }
    if (!met) {
        return vec4<f32>(0.0);
    }
    let tin = (vec3<f32>(cell) + select(vec3<f32>(1.0), vec3<f32>(0.0), forward) - o) * inv;
    let into = max(max(tin.x, tin.y), tin.z);
    return vec4<f32>(voxel_color(cell, axis, max(into - t0, 0.0), o.z + d.z * into), 1.0);
}

@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let n = i32(u.flags.w);
    var sum = vec3<f32>(0.0);
    var met = 0.0;
    for (var j = 0; j < n; j++) {
        for (var i = 0; i < n; i++) {
            let p = pos.xy + (vec2<f32>(f32(i), f32(j)) + 0.5) / f32(n) - 0.5;
            let o = u.o.xyz + u.dx.xyz * p.x + u.dy.xyz * p.y;
            let c = trace(o);
            sum += select(u.bg.rgb, c.rgb, c.a > 0.0);
            met += c.a;
        }
    }
    // premultiplied, as egui reads it: over a see-through background the block stays opaque
    return vec4<f32>(sum / f32(n * n), mix(u.bg.a, 1.0, met / f32(n * n)));
}
