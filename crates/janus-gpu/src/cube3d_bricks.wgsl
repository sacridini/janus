// The bricks of the 3D cube (cube3d.rs): for each block of 4 x 4 x 4 voxels, whether it holds any gap (nodata of a
// pixel that has a value at some date; z) and any value (w), and the least and largest of its values (x, y) in
// 255 steps of the cube's range, so that the walk crosses in one step those with nothing to show, filtered or not.
// A brick an invocation; empty slots hold neither. The values are the ones the block shows (cube3d.wgsl's
// quantity_at): anomalies and changes have bricks of their own. Made a slab of brick layers a submission (cube3d.rs), so that a
// slow GPU is never busy long with one.

@group(0) @binding(0) var cube: texture_2d_array<f32>;
@group(0) @binding(1) var<storage, read> slots: array<vec2<i32>>;
@group(0) @binding(2) var out: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(3) var stats0: texture_2d<f32>;
struct Slab {
    // x: the slab's first layer of bricks, y: how many, z: the quantity, w: the bits of a NaN
    layers: vec4<u32>,
    // x, y: the values' range over every date; z, w: the bits of the change of class asked for, from and to (-1: any)
    range: vec4<f32>,
};
@group(0) @binding(4) var<uniform> slab: Slab;
@group(0) @binding(5) var means: texture_2d_array<f32>;

// NaN by its bits: compilers may fold x != x away.
fn is_nan(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u;
}

// The value `v` of pixel `p` at slot `z` as the block shows it (cube3d.wgsl, quantity_at): NaN without a reference.
fn shown(p: vec2<u32>, z: u32, v: f32) -> f32 {
    let what = slab.layers.z;
    if (what == 0u || is_nan(v)) {
        return v;
    }
    let s = slots[z];
    var r = bitcast<f32>(slab.layers.w);
    if (what == 1u) {
        r = textureLoad(means, p, s.y, 0).r;
    } else if (what == 2u) {
        r = textureLoad(stats0, p, 0).x;
    } else if (what == 3u) {
        if (s.y >= 0) {
            r = textureLoad(cube, p, s.y, 0).r;
        }
    } else if (what == 6u) {
        for (var k = min(s.y, i32(z)); k <= i32(z); k++) {
            let lay = slots[k].x;
            if (lay >= 0) {
                let first = textureLoad(cube, p, lay, 0).r;
                if (!is_nan(first)) {
                    r = first;
                    break;
                }
            }
        }
    } else {
        // (the slots between plates not counted)
        var left = 8;
        for (var k = i32(z) - 1; k >= 0 && left > 0; k--) {
            let lay = slots[k].x;
            if (lay != -2) {
                left--;
            }
            if (lay >= 0) {
                let before = textureLoad(cube, p, lay, 0).r;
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
        let before = i32(floor(r + 0.5));
        let after = i32(floor(v + 0.5));
        let first = bitcast<i32>(slab.range.z);
        let second = bitcast<i32>(slab.range.w);
        if (before == after || (first >= 0 && before != first) || (second >= 0 && after != second)) {
            return bitcast<f32>(slab.layers.w);
        }
        return v;
    }
    return v - r;
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let count = textureDimensions(out);
    let brick = vec3<u32>(id.xy, id.z + slab.layers.x);
    if (brick.x >= count.x || brick.y >= count.y || brick.z >= count.z || id.z >= slab.layers.y) {
        return;
    }
    let size = vec3<u32>(textureDimensions(cube), arrayLength(&slots));
    let lo = brick * vec3<u32>(4u, 4u, 4u);
    let hi = min(lo + vec3<u32>(4u, 4u, 4u), size);
    var nodata = 0.0;
    var valid = 0.0;
    var least = 3.0e38;
    var most = -3.0e38;
    for (var z = lo.z; z < hi.z; z++) {
        let lay = slots[z].x;
        if (lay < 0) { continue; }
        for (var y = lo.y; y < hi.y; y++) {
            for (var x = lo.x; x < hi.x; x++) {
                let v = textureLoad(cube, vec2<u32>(x, y), lay, 0).r;
                if (is_nan(v)) {
                    // as the walk's `solid`: a pixel with no value at any date is not a gap
                    if (textureLoad(stats0, vec2<u32>(x, y), 0).w > 0.0) {
                        nodata = 1.0;
                    }
                } else {
                    let q = shown(vec2<u32>(x, y), z, v);
                    if (!is_nan(q)) {
                        valid = 1.0;
                        least = min(least, q);
                        most = max(most, q);
                    }
                }
            }
        }
    }
    // in steps of the cube's range, a step outwards: never more narrow than the values
    let width = slab.range.y - slab.range.x;
    var low = 0.0;
    var high = 0.0;
    if (valid == 1.0) {
        low = clamp(floor((least - slab.range.x) / width * 255.0) - 1.0, 0.0, 255.0);
        high = clamp(ceil((most - slab.range.x) / width * 255.0) + 1.0, 0.0, 255.0);
    }
    textureStore(out, brick, vec4<f32>(low / 255.0, high / 255.0, nodata, valid));
}
