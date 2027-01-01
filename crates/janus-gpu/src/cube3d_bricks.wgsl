// The bricks of the 3D cube (cube3d.rs): for each block of 8 x 8 x 4 voxels, its smallest and largest value and
// whether it holds any gap (nodata of a pixel that has a value at some date) and any value, so that the walk crosses in one step those with nothing to show.
// A brick an invocation; empty slots hold neither.

@group(0) @binding(0) var cube: texture_2d_array<f32>;
@group(0) @binding(1) var<storage, read> slots: array<i32>;
@group(0) @binding(2) var out: texture_storage_3d<rgba32float, write>;
@group(0) @binding(3) var stats0: texture_2d<f32>;

// NaN by its bits: compilers may fold x != x away.
fn is_nan(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u;
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let count = textureDimensions(out);
    if (id.x >= count.x || id.y >= count.y || id.z >= count.z) {
        return;
    }
    let size = vec3<u32>(textureDimensions(cube), arrayLength(&slots));
    let lo = id * vec3<u32>(8u, 8u, 4u);
    let hi = min(lo + vec3<u32>(8u, 8u, 4u), size);
    var mn = 3.0e38;
    var mx = -3.0e38;
    var nodata = 0.0;
    var valid = 0.0;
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
                    mn = min(mn, v);
                    mx = max(mx, v);
                }
            }
        }
    }
    textureStore(out, id, vec4<f32>(mn, mx, nodata, valid));
}
