// The 3D cube's monthly means (cube3d.rs): per pixel, the mean of the values of each calendar month over every
// year, a layer a month, for the anomaly from the same time of year. NaN where a month has no value. Made a band of
// rows a submission, so that a slow GPU is never busy long with one.

@group(0) @binding(0) var cube: texture_2d_array<f32>;
// 13 places in this buffer (where each month's dates start, and the end), then the dates by month
@group(0) @binding(1) var<storage, read> months: array<i32>;
@group(0) @binding(2) var out: texture_storage_2d_array<r32float, write>;
struct Band {
    // x: the first row, y: how many, z: the bits of a NaN
    rows: vec4<u32>,
};
@group(0) @binding(3) var<uniform> band: Band;

// NaN by its bits: compilers may fold x != x away.
fn is_nan(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(out);
    let p = vec2<u32>(id.x, id.y + band.rows.x);
    if (p.x >= size.x || p.y >= size.y || id.y >= band.rows.y) {
        return;
    }
    for (var m = 0; m < 12; m++) {
        var sum = 0.0;
        var n = 0.0;
        for (var i = months[m]; i < months[m + 1]; i++) {
            let v = textureLoad(cube, p, months[i], 0).r;
            if (!is_nan(v)) {
                sum += v;
                n += 1.0;
            }
        }
        var mean = bitcast<f32>(band.rows.z);
        if (n > 0.0) {
            mean = sum / n;
        }
        textureStore(out, p, m, vec4<f32>(mean, 0.0, 0.0, 0.0));
    }
}
