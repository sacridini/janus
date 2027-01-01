// The bricks of the 3D cube (cube3d.rs): for each block of 4 x 4 x 4 voxels, whether it holds any gap (nodata of a
// pixel that has a value at some date; z) and any value (w), and the least and largest of its values (x, y) in
// 255 steps of the cube's range, so that the walk crosses in one step those with nothing to show, filtered or not.
// A brick an invocation; empty slots hold neither. Made a slab of brick layers a submission (cube3d.rs), so that a
// slow GPU is never busy long with one.

@group(0) @binding(0) var cube: texture_2d_array<f32>;
@group(0) @binding(1) var<storage, read> slots: array<i32>;
@group(0) @binding(2) var out: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(3) var stats0: texture_2d<f32>;
struct Slab {
    // x: the slab's first layer of bricks, y: how many
    layers: vec4<u32>,
    // x, y: the values' range over every date
    range: vec4<f32>,
};
@group(0) @binding(4) var<uniform> slab: Slab;

// NaN by its bits: compilers may fold x != x away.
fn is_nan(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u;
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
        let lay = slots[z];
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
                    valid = 1.0;
                    least = min(least, v);
                    most = max(most, v);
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
