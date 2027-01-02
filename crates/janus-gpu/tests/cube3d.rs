//! The 3D cube without a window: the shader's picture against the CPU's walk from several angles, with and without
//! bricks, cropped, cut at a date and filtered by value (the others hidden or dimmed), its anomalies and changes, and its
//! colours against the map's.

use janus_gpu::cube3d::{self, Camera, Crop, Paint, Picture, Projection, Quantity, Renderer, Shape, Show, Voxels};
use janus_gpu::{CLASS_LUT_SIZE, Gpu, GpuCube, LayerParams, Mode, colormaps};

/// One test on the GPU at a time (as tests/gpu.rs).
static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn device() -> Option<(std::sync::MutexGuard<'static, ()>, wgpu::Device, wgpu::Queue, wgpu::Backend)> {
    let one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
    // the program's backend on Windows: Direct3D 12's compiler (FXC) refuses shaders the others take
    if cfg!(windows) && std::env::var_os("WGPU_BACKEND").is_none() {
        descriptor.backends = wgpu::Backends::DX12;
    }
    let instance = wgpu::Instance::new(descriptor);
    // (JANUS_TEST_SOFTWARE=1: the system's software adapter, which is what the CI's machines have)
    let options = wgpu::RequestAdapterOptions {
        force_fallback_adapter: std::env::var_os("JANUS_TEST_SOFTWARE").is_some(),
        ..Default::default()
    };
    let adapter = pollster::block_on(instance.request_adapter(&options)).ok()?;
    let limits = janus_gpu::required_limits(&adapter);
    let (d, q) = pollster::block_on(
        adapter.request_device(&wgpu::DeviceDescriptor { required_limits: limits, ..Default::default() }),
    )
    .ok()?;
    Some((one, d, q, adapter.get_info().backend))
}

const W: usize = 24;
const H: usize = 18;
const BG: [f32; 4] = [0.10, 0.10, 0.115, 1.0];

/// A corner never valid, a block of gaps in the middle dates, scattered nodata, values elsewhere.
fn value(t: usize, x: usize, y: usize) -> f32 {
    if (x < 5 && y < 5) || ((4..7).contains(&t) && (8..17).contains(&x)) || (x + 2 * y + 3 * t).is_multiple_of(13) {
        f32::NAN
    } else {
        ((x * 3 + y * 5 + t * 11) % 97) as f32 / 97.0
    }
}

fn class(t: usize, x: usize, y: usize) -> f32 {
    let v = value(t, x, y);
    if v.is_nan() { v } else { ((x / 6 + y / 5 + t / 4) % 4) as f32 }
}

/// A slope over space and time, with the same nodata: bricks whose values a filter leaves out.
fn slope(t: usize, x: usize, y: usize) -> f32 {
    if value(t, x, y).is_nan() { f32::NAN } else { (x + y + t) as f32 / (W + H + 12) as f32 }
}

/// The least and largest value of the layers.
fn span_of(layers: &[Vec<f32>]) -> [f32; 2] {
    let all = layers.iter().flatten().copied().filter(|v| !v.is_nan());
    all.fold([f32::MAX, f32::MIN], |[lo, hi], v| [lo.min(v), hi.max(v)])
}

fn cube(gpu: &Gpu, [w, h, t]: [usize; 3], of: fn(usize, usize, usize) -> f32) -> (GpuCube, Vec<Vec<f32>>) {
    let times: Vec<f32> = (0..t).map(|i| i as f32).collect();
    let mut c = gpu.create_cube(w as u32, h as u32, t as u32, &times);
    let layers: Vec<Vec<f32>> = (0..t).map(|i| (0..w * h).map(|p| of(i, p % w, p / w)).collect()).collect();
    for (i, l) in layers.iter().enumerate() {
        c.upload_layer(i as u32, l);
    }
    gpu.compute_stats_async(&c, || {}).wait().unwrap();
    (c, layers)
}

fn slots(runs: &[(usize, usize)], first_on_top: bool) -> Vec<i32> {
    cube3d::axis_slots(runs, first_on_top, 2).into_iter().map(|s| s.map_or(-1, |t| t as i32)).collect()
}

/// The share of pixels whose colour differs by more than 3 in a channel.
fn differing(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (pa, pb) = (a.as_chunks::<4>().0, b.as_chunks::<4>().0);
    let n = pa.iter().zip(pb).filter(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) > 3)).count();
    n as f64 / (a.len() / 4) as f64
}

const ANGLES: [(f32, f32); 6] =
    [(135.0, 35.3), (180.0, 90.0), (200.0, 12.0), (90.0, 0.0), (320.0, -30.0), (45.0, 60.0)];

#[test]
fn the_shader_draws_what_the_cpu_walks() {
    let Some((_one, device, queue, backend)) = device() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let mut gpu = Gpu::new(&device, &queue);
    gpu.set_backend(backend);
    let mut renderer = Renderer::new(&gpu);
    let lut = colormaps::all()[colormaps::VIRIDIS].lut();
    // class 2 hidden
    let mut table = [128u8, 128, 128, 255].repeat(CLASS_LUT_SIZE as usize);
    for (k, c) in [[200u8, 30, 30, 255], [30, 200, 30, 255], [30, 30, 200, 0], [220, 220, 40, 255]].iter().enumerate() {
        table[k * 4..k * 4 + 4].copy_from_slice(c);
    }
    let classes = gpu.create_class_lut(&table);

    // (voxels, values, categorical, spectrum, image): 12 dates have lines between their slices; then many dates
    // and many columns in few pixels (their means on the sides), and values that run with space and time
    type Case = ([usize; 3], fn(usize, usize, usize) -> f32, bool, bool, [u32; 2]);
    let cases: [Case; 6] = [
        ([W, H, 12], value, false, false, [240, 180]),
        ([W, H, 12], class, true, false, [240, 180]),
        ([W, H, 12], value, false, true, [240, 180]),
        ([W, H, 160], value, false, false, [80, 60]),
        ([8 * W, 8 * H, 40], value, false, false, [80, 60]),
        ([W, H, 12], slope, false, false, [160, 120]),
    ];
    for (k, ([w, h, t], of, categorical, spectrum, image)) in cases.into_iter().enumerate() {
        let (c, layers) = cube(&gpu, [w, h, t], of);
        let runs = [(0, t / 3), (t / 3, t)];
        let slots = if spectrum { slots(&runs, true) } else { slots(&[(0, t)], false) };
        let refs: Vec<&[f32]> = layers.iter().map(Vec::as_slice).collect();
        let voxels = Voxels { w, h, slots: &slots, layers: &refs, refs: &[], pair: [-1; 2], base: &|_, _| f32::NAN };
        let shape = Shape::new([w as u32, h as u32, slots.len() as u32], [240.0, 180.0], 0.7);
        let range = if categorical { [0.0, 3.0] } else { [0.0, 1.0] };
        let span = span_of(&layers);
        let rgb = spectrum.then_some(([t - 1, t / 2, 0], [0.0, 0.8]));
        // as it is; cut at a date; only some values, the others hidden or dimmed; both
        let cut = Some(slots.len() as u32 * 2 / 3);
        let filter = Some([0.55, 0.8]);
        for (cut, filter, dim) in [
            (None, None, false),
            (cut, None, false),
            (None, filter, false),
            (cut, filter, false),
            (None, filter, true),
            (cut, filter, true),
        ] {
            // (the dense cases: filtered and cut together is enough of them)
            if (k == 3 || k == 4) && (cut.is_some() != filter.is_some()) {
                continue;
            }
            for show in [Show::Values, Show::Gaps] {
                let classes_table = categorical.then_some(table.as_slice());
                let of = Quantity::Value;
                let paint = Paint {
                    show,
                    of,
                    range,
                    lut: &lut,
                    classes: classes_table,
                    rgb,
                    bg: BG,
                    cut,
                    crop: None,
                    filter,
                    dim,
                    wall: None,
                    floor: None,
                    first: None,
                    ranges: None,
                };
                for (az, el) in ANGLES {
                    for rays in [1, 2] {
                        let camera = Camera::looking_from(az, el);
                        let projection = Projection::new(&camera, &shape, image.map(|v| v as f32));
                        let mut picture = Picture {
                            projection,
                            slots: &slots,
                            show,
                            of: Quantity::Value,
                            refs: &[],
                            pair: [-1; 2],
                            range,
                            cmap: colormaps::VIRIDIS,
                            classes: categorical.then_some(&classes),
                            rgb,
                            bg: BG,
                            cut,
                            crop: None,
                            filter,
                            dim,
                            wall: None,
                            floor: None,
                            first: None,
                            ranges: None,
                            span,
                            rays,
                            bricks: false,
                        };
                        renderer.draw(&mut gpu, 0, image, &c, &picture);
                        let (_, _, plain) = gpu.read_target(0).unwrap();
                        picture.bricks = true;
                        renderer.draw(&mut gpu, 0, image, &c, &picture);
                        let (_, _, skipped) = gpu.read_target(0).unwrap();
                        let what = format!(
                            "{w} x {h} x {t}, classes {categorical}, spectrum {spectrum}, cut {cut:?}, filter \
                             {filter:?}, dim {dim}, {show:?}, {az}/{el}, {rays}"
                        );
                        assert!(
                            plain == skipped,
                            "bricks changed the picture: {what}, {}",
                            differing(&plain, &skipped)
                        );
                        let cpu = cube3d::render(&voxels, &paint, &projection, rays);
                        let share = differing(&plain, &cpu);
                        assert!(share < 0.01, "GPU and CPU differ in {:.2} % of the pixels: {what}", share * 100.0);
                    }
                }
            }
        }
    }
}

#[test]
fn the_top_has_the_map_colours() {
    let Some((_one, device, queue, backend)) = device() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let mut gpu = Gpu::new(&device, &queue);
    gpu.set_backend(backend);
    let mut renderer = Renderer::new(&gpu);
    let t = 5;
    let (c, _) = cube(&gpu, [W, H, t], value);
    let slots = slots(&[(0, t)], false);
    for cmap in [colormaps::VIRIDIS, colormaps::BRBG] {
        let range = [0.1, 0.9];
        // the newest date, and cut at an older one: its image is the top
        let shown = if cmap == colormaps::VIRIDIS { t - 1 } else { 2 };
        let cut = (shown != t - 1).then_some(shown as u32 + 1);
        let top = cut.unwrap_or(t as u32);
        let mut f = gpu.begin_map(1, [W as u32, H as u32], [0.0; 4]);
        let p = LayerParams::new(Mode::Value, [shown as i32, 0, 0], range);
        gpu.draw_cube(&mut f, &c, [0.0, 0.0, W as f32, H as f32], &p, cmap, 1.0);
        gpu.end_map(f);
        let (_, _, map) = gpu.read_target(1).unwrap();
        let image = [480u32, 360];
        let shape = Shape::new([W as u32, H as u32, t as u32], [240.0, 180.0], 0.7);
        let projection = Projection::new(&Camera::top(), &shape, image.map(|v| v as f32));
        let picture = Picture {
            projection,
            slots: &slots,
            show: Show::Values,
            of: Quantity::Value,
            refs: &[],
            pair: [-1; 2],
            range,
            cmap,
            classes: None,
            rgb: None,
            bg: BG,
            cut,
            crop: None,
            filter: None,
            dim: false,
            wall: None,
            floor: None,
            first: None,
            ranges: None,
            span: [0.0, 1.0],
            rays: 1,
            bricks: true,
        };
        renderer.draw(&mut gpu, 0, image, &c, &picture);
        let (_, _, cube_px) = gpu.read_target(0).unwrap();
        for y in 0..H {
            for x in 0..W {
                let want = &map[(y * W + x) * 4..][..4];
                if want[3] == 0 {
                    continue; // nodata at the top: older dates seen through
                }
                let at = projection.project([x as f32 + 0.5, y as f32 + 0.5, top as f32]);
                let got = &cube_px[(at[1] as usize * image[0] as usize + at[0] as usize) * 4..][..3];
                assert!((0..3).all(|k| got[k].abs_diff(want[k]) <= 2), "({x}, {y}): {got:?} vs {want:?}");
            }
        }
    }
}

/// The still picture drawn in bands, and with bricks made a layer at a time, is the one drawn at once.
#[test]
fn bands_and_slabs_give_the_same_picture() {
    let Some((_one, device, queue, backend)) = device() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let mut gpu = Gpu::new(&device, &queue);
    gpu.set_backend(backend);
    let t = 40;
    let (c, layers) = cube(&gpu, [W, H, t], value);
    let slots = slots(&[(0, t)], false);
    let shape = Shape::new([W as u32, H as u32, t as u32], [240.0, 180.0], 0.7);
    let image = [240u32, 180];
    let span = span_of(&layers);
    for (show, cut, filter, dim) in [
        (Show::Values, None, None, false),
        (Show::Gaps, None, None, false),
        (Show::Values, Some(25), Some([0.55, 0.8]), false),
        (Show::Values, Some(25), Some([0.55, 0.8]), true),
    ] {
        let picture = Picture {
            projection: Projection::new(&Camera::isometric(), &shape, image.map(|v| v as f32)),
            slots: &slots,
            show,
            of: Quantity::Value,
            refs: &[],
            pair: [-1; 2],
            range: [0.0, 1.0],
            cmap: colormaps::VIRIDIS,
            classes: None,
            rgb: None,
            bg: BG,
            cut,
            crop: None,
            filter,
            dim,
            wall: None,
            floor: None,
            first: None,
            ranges: None,
            span,
            rays: 2,
            bricks: true,
        };
        let mut whole = Renderer::new(&gpu);
        whole.draw(&mut gpu, 0, image, &c, &picture);
        let (_, _, want) = gpu.read_target(0).unwrap();
        let mut pieces = Renderer::new(&gpu);
        let mut slabs = 0;
        while pieces.make_bricks(&gpu, &c, &picture, 1) > 0 {
            slabs += 1;
        }
        // (none on OpenGL)
        assert!(slabs == 0 || slabs == t.div_ceil(cube3d::BRICK[2] as usize), "{slabs}");
        assert!(pieces.bricks_ready(&gpu, &c, &picture));
        for first in (0..image[1]).step_by(37) {
            assert!(pieces.draw_rows(&mut gpu, 1, image, &c, &picture, Some(first..first + 37)));
        }
        let (_, _, got) = gpu.read_target(1).unwrap();
        assert!(want == got, "{show:?}: {} of the pixels differ", differing(&want, &got));
    }
}

/// Four years of months: a season, a drought in the third year's summer, a step up from date 30, each pixel its own
/// level, and the gaps of `value`.
fn seasonal(t: usize, x: usize, y: usize) -> f32 {
    if value(t, x, y).is_nan() {
        return f32::NAN;
    }
    let season = (t % 12) as f32 / 12.0 * std::f32::consts::TAU;
    let drought = if t / 12 == 2 && (4..8).contains(&(t % 12)) { -0.3 } else { 0.0 };
    let step = if t >= 30 { 0.15 } else { 0.0 };
    0.5 + 0.2 * season.sin() + drought + step + ((x * 7 + y * 13 + t * 3) % 11) as f32 / 200.0
}

/// What the quantity needs per slot: the month, or the date a year (12 dates) before.
fn needs(of: Quantity, slots: &[i32]) -> Vec<i32> {
    slots
        .iter()
        .map(|&t| match of {
            Quantity::FromMonth if t >= 0 => t % 12,
            Quantity::SinceSlot if t >= 12 && slots.contains(&(t - 12)) => t - 12,
            _ => -1,
        })
        .collect()
}

/// The mean of a pixel's values of the dates of the slots that `take` takes, summed in the dates' order.
fn mean_of(layers: &[Vec<f32>], slots: &[i32], p: usize, take: impl Fn(usize) -> bool) -> f32 {
    let (mut sum, mut n) = (0.0f32, 0.0f32);
    for (t, layer) in layers.iter().enumerate() {
        if take(t) && slots.contains(&(t as i32)) && !layer[p].is_nan() {
            sum += layer[p];
            n += 1.0;
        }
    }
    if n > 0.0 { sum / n } else { f32::NAN }
}

const QUANTITIES: [Quantity; 4] = [Quantity::FromMonth, Quantity::FromMean, Quantity::SinceSlot, Quantity::SinceBefore];

#[test]
fn anomalies_and_changes_are_the_same_on_both() {
    let Some((_one, device, queue, backend)) = device() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let mut gpu = Gpu::new(&device, &queue);
    gpu.set_backend(backend);
    let mut renderer = Renderer::new(&gpu);
    let lut = colormaps::all()[colormaps::BRBG].lut();
    // few dates in many pixels, and many dates in few (their means on the sides)
    for (w, h, t, image) in [(W, H, 48usize, [240u32, 180]), (W, H, 160, [80, 60]), (8 * W, 8 * H, 48, [80, 60])] {
        let (c, layers) = cube(&gpu, [w, h, t], seasonal);
        // a break in the axis: the value before is looked for across it
        let slots = slots(&[(0, 20), (20, t)], false);
        let refs: Vec<&[f32]> = layers.iter().map(Vec::as_slice).collect();
        let shape = Shape::new([w as u32, h as u32, slots.len() as u32], [240.0, 180.0], 0.7);
        for of in QUANTITIES {
            let needed = needs(of, &slots);
            let base =
                |p: usize, month: usize| mean_of(&layers, &slots, p, |t| of == Quantity::FromMean || t % 12 == month);
            let voxels = Voxels { w, h, slots: &slots, layers: &refs, refs: &needed, pair: [-1; 2], base: &base };
            let range = [-0.3, 0.3];
            let cut = Some(slots.len() as u32 * 3 / 4);
            let filter = Some([-1.0, -0.1]);
            for (cut, filter, dim) in
                [(None, None, false), (cut, None, false), (None, filter, false), (cut, filter, true)]
            {
                // (the dense cases: plain and filtered are enough of them)
                if t != 48 && cut.is_some() {
                    continue;
                }
                let paint = Paint {
                    show: Show::Values,
                    of,
                    range,
                    lut: &lut,
                    classes: None,
                    rgb: None,
                    bg: BG,
                    cut,
                    crop: None,
                    filter,
                    dim,
                    wall: None,
                    floor: None,
                    first: None,
                    ranges: None,
                };
                for (az, el) in ANGLES {
                    for rays in [1, 2] {
                        let projection =
                            Projection::new(&Camera::looking_from(az, el), &shape, image.map(|v| v as f32));
                        let mut picture = Picture {
                            projection,
                            slots: &slots,
                            show: Show::Values,
                            of,
                            refs: &needed,
                            pair: [-1; 2],
                            range,
                            cmap: colormaps::BRBG,
                            classes: None,
                            rgb: None,
                            bg: BG,
                            cut,
                            crop: None,
                            filter,
                            dim,
                            wall: None,
                            floor: None,
                            first: None,
                            ranges: None,
                            span: [-0.6, 0.6],
                            rays,
                            bricks: false,
                        };
                        renderer.draw(&mut gpu, 0, image, &c, &picture);
                        let (_, _, plain) = gpu.read_target(0).unwrap();
                        picture.bricks = true;
                        renderer.draw(&mut gpu, 0, image, &c, &picture);
                        let (_, _, skipped) = gpu.read_target(0).unwrap();
                        let what = format!(
                            "{w} x {h} x {t}, {of:?}, cut {cut:?}, filter {filter:?}, dim {dim}, {az}/{el}, {rays}"
                        );
                        assert!(
                            plain == skipped,
                            "bricks changed the picture: {what}, {}",
                            differing(&plain, &skipped)
                        );
                        let cpu = cube3d::render(&voxels, &paint, &projection, rays);
                        let share = differing(&plain, &cpu);
                        assert!(share < 0.01, "GPU and CPU differ in {:.2} % of the pixels: {what}", share * 100.0);
                    }
                }
            }
        }
    }
}

/// The monthly means and the bricks made a few rows and a layer at a time give the picture made at once.
#[test]
fn means_in_bands_give_the_same_picture() {
    let Some((_one, device, queue, backend)) = device() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let mut gpu = Gpu::new(&device, &queue);
    gpu.set_backend(backend);
    let (w, h, t) = (3 * W, 3 * H, 48);
    let (c, _) = cube(&gpu, [w, h, t], seasonal);
    let slots = slots(&[(0, t)], false);
    let months = needs(Quantity::FromMonth, &slots);
    let shape = Shape::new([w as u32, h as u32, t as u32], [240.0, 180.0], 0.7);
    let image = [240u32, 180];
    let picture = Picture {
        projection: Projection::new(&Camera::isometric(), &shape, image.map(|v| v as f32)),
        slots: &slots,
        show: Show::Values,
        of: Quantity::FromMonth,
        refs: &months,
        pair: [-1; 2],
        range: [-0.3, 0.3],
        cmap: colormaps::BRBG,
        classes: None,
        rgb: None,
        bg: BG,
        cut: None,
        crop: None,
        filter: Some([-1.0, -0.1]),
        dim: false,
        wall: None,
        floor: None,
        first: None,
        ranges: None,
        span: [-0.6, 0.6],
        rays: 2,
        bricks: true,
    };
    let mut whole = Renderer::new(&gpu);
    whole.draw(&mut gpu, 0, image, &c, &picture);
    let (_, _, want) = gpu.read_target(0).unwrap();
    let mut pieces = Renderer::new(&gpu);
    // nothing to draw before the means, and no bricks of them
    assert!(!pieces.means_ready(&c, &picture));
    assert!(!pieces.draw_rows(&mut gpu, 1, image, &c, &picture, None));
    assert_eq!(pieces.make_bricks(&gpu, &c, &picture, 1), 0);
    let mut bands = 0;
    while pieces.make_means(&gpu, &c, &slots, &months, 1) > 0 {
        bands += 1;
    }
    assert_eq!(bands, h.div_ceil(8));
    assert!(pieces.means_ready(&c, &picture));
    while pieces.make_bricks(&gpu, &c, &picture, 1) > 0 {}
    assert!(pieces.bytes() >= w * h * 12 * 4);
    assert!(pieces.draw_rows(&mut gpu, 1, image, &c, &picture, None));
    let (_, _, got) = gpu.read_target(1).unwrap();
    assert!(want == got, "{} of the pixels differ", differing(&want, &got));
    pieces.drop_means();
    assert!(!pieces.means_ready(&c, &picture));
}

/// A cropped box: along each axis, a voxel thick, with the cut (above, inside and under the box), with values left
/// out, and with an anomaly and a change whose references lie outside it; framed on the box and in its place.
#[test]
fn a_cropped_box_is_the_same_on_both() {
    let Some((_one, device, queue, backend)) = device() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let mut gpu = Gpu::new(&device, &queue);
    gpu.set_backend(backend);
    let mut renderer = Renderer::new(&gpu);
    let lut = colormaps::all()[colormaps::BRBG].lut();
    let (w, h, t) = (2 * W, 2 * H, 48);
    let (c, layers) = cube(&gpu, [w, h, t], seasonal);
    let slots = slots(&[(0, 20), (20, t)], false);
    let n = slots.len() as u32;
    let voxels_of = [w as u32, h as u32, n];
    let refs: Vec<&[f32]> = layers.iter().map(Vec::as_slice).collect();
    let (w, h) = (w as u32, h as u32);
    let boxes = [
        Crop { lo: [7, 0, 0], hi: [30, h, n] },
        Crop { lo: [0, 9, 0], hi: [w, 23, n] },
        Crop { lo: [0, 0, 25], hi: [w, h, 41] },
        Crop { lo: [11, 0, 0], hi: [12, h, n] },
        Crop { lo: [0, 17, 0], hi: [w, 18, n] },
        Crop { lo: [0, 0, 30], hi: [w, h, 31] },
        Crop { lo: [13, 6, 28], hi: [35, 27, 44] },
        Crop { lo: [13, 6, 16], hi: [14, 7, 17] },
    ];
    let image = [160u32, 120];
    let ground = [240.0, 180.0];
    let mut drawn = 0;
    for of in [Quantity::Value, Quantity::FromMonth, Quantity::FromMean, Quantity::SinceSlot, Quantity::SinceBefore] {
        let needed = needs(of, &slots);
        let base =
            |p: usize, month: usize| mean_of(&layers, &slots, p, |t| of == Quantity::FromMean || t % 12 == month);
        let voxels = Voxels {
            w: w as usize,
            h: h as usize,
            slots: &slots,
            layers: &refs,
            refs: &needed,
            pair: [-1; 2],
            base: &base,
        };
        let (range, span, filter) = if of == Quantity::Value {
            ([0.0, 1.2], span_of(&layers), Some([0.75, 1.5]))
        } else {
            ([-0.3, 0.3], [-0.6, 0.6], Some([-1.0, -0.1]))
        };
        for (k, crop) in boxes.into_iter().enumerate() {
            let cuts = [None, Some(crop.hi[2] + 3), Some((crop.lo[2] + crop.hi[2]).div_ceil(2)), Some(1)];
            for (cut, filter, dim) in [
                (cuts[0], None, false),
                (cuts[1], None, false),
                (cuts[2], None, false),
                (cuts[3], None, false),
                (None, filter, false),
                (cuts[2], filter, true),
            ] {
                for show in [Show::Values, Show::Gaps] {
                    // (the gaps take no notice of the quantity nor the filter)
                    if show == Show::Gaps && (of != Quantity::Value || filter.is_some()) {
                        continue;
                    }
                    let paint = Paint {
                        show,
                        of,
                        range,
                        lut: &lut,
                        classes: None,
                        rgb: None,
                        bg: BG,
                        cut,
                        crop: Some(crop),
                        filter,
                        dim,
                        wall: None,
                        floor: None,
                        first: None,
                        ranges: None,
                    };
                    // in the whole box's place, and framed on the cropped one
                    for framed in [false, true] {
                        for (az, el) in ANGLES {
                            let camera = Camera::looking_from(az, el);
                            let size = image.map(|v| v as f32);
                            let projection = if framed {
                                let shape = Shape::framing(voxels_of, ground, 0.7, &crop);
                                Projection::framed(&camera, &shape, size, crop)
                            } else {
                                Projection::new(&camera, &Shape::new(voxels_of, ground, 0.7), size)
                            };
                            let rays = if (k + az as usize).is_multiple_of(2) { 1 } else { 2 };
                            let mut picture = Picture {
                                projection,
                                slots: &slots,
                                show,
                                of,
                                refs: &needed,
                                pair: [-1; 2],
                                range,
                                cmap: colormaps::BRBG,
                                classes: None,
                                rgb: None,
                                bg: BG,
                                cut,
                                crop: Some(crop),
                                filter,
                                dim,
                                wall: None,
                                floor: None,
                                first: None,
                                ranges: None,
                                span,
                                rays,
                                bricks: false,
                            };
                            renderer.draw(&mut gpu, 0, image, &c, &picture);
                            let (_, _, plain) = gpu.read_target(0).unwrap();
                            picture.bricks = true;
                            renderer.draw(&mut gpu, 0, image, &c, &picture);
                            let (_, _, skipped) = gpu.read_target(0).unwrap();
                            let what = format!(
                                "{of:?}, {crop:?}, cut {cut:?}, filter {filter:?}, dim {dim}, {show:?}, framed \
                                 {framed}, {az}/{el}, {rays}"
                            );
                            assert!(
                                plain == skipped,
                                "bricks changed the picture: {what}, {}",
                                differing(&plain, &skipped)
                            );
                            let cpu = cube3d::render(&voxels, &paint, &projection, rays);
                            let share = differing(&plain, &cpu);
                            assert!(share < 0.01, "GPU and CPU differ in {:.2} % of the pixels: {what}", share * 100.0);
                            drawn += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(drawn > 1000, "{drawn}");
}

/// A curtain: lines across, along a column, along a row and folded on itself, cut, cropped, with values left out, the
/// gaps, classes, an anomaly and a change, and many dates and voxels in few pixels (their means on the wall).
#[test]
fn a_curtain_is_the_same_on_both() {
    let Some((_one, device, queue, backend)) = device() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let mut gpu = Gpu::new(&device, &queue);
    gpu.set_backend(backend);
    let mut renderer = Renderer::new(&gpu);
    let lut = colormaps::all()[colormaps::BRBG].lut();
    let mut table = [128u8, 128, 128, 255].repeat(CLASS_LUT_SIZE as usize);
    for (k, c) in [[200u8, 30, 30, 255], [30, 200, 30, 255], [30, 30, 200, 0], [220, 220, 40, 255]].iter().enumerate() {
        table[k * 4..k * 4 + 4].copy_from_slice(c);
    }
    let classes = gpu.create_class_lut(&table);
    type Case = ([usize; 3], fn(usize, usize, usize) -> f32, bool, [u32; 2]);
    let cases: [Case; 4] = [
        ([2 * W, 2 * H, 12], value, false, [160, 120]),
        ([2 * W, 2 * H, 12], class, true, [160, 120]),
        ([2 * W, 2 * H, 48], seasonal, false, [160, 120]),
        ([8 * W, 8 * H, 160], value, false, [80, 60]),
    ];
    let mut walls_seen = 0;
    for (case, ([w, h, t], of_value, categorical, image)) in cases.into_iter().enumerate() {
        let (c, layers) = cube(&gpu, [w, h, t], of_value);
        let slots = slots(&[(0, t / 2), (t / 2, t)], false);
        let n = slots.len() as u32;
        let refs: Vec<&[f32]> = layers.iter().map(Vec::as_slice).collect();
        let (fw, fh) = (w as f32, h as f32);
        let walls: [Vec<[f32; 2]>; 4] = [
            vec![[0.05 * fw, 0.1 * fh], [0.94 * fw, 0.9 * fh]],
            vec![[(w / 3) as f32, 0.0], [(w / 3) as f32, fh]],
            vec![[0.0, (h / 2) as f32 + 0.5], [fw, (h / 2) as f32 + 0.5]],
            vec![[0.1 * fw, 0.15 * fh], [0.85 * fw, 0.3 * fh], [0.15 * fw, 0.6 * fh], [0.9 * fw, 0.85 * fh]],
        ];
        let shape = Shape::new([w as u32, h as u32, n], [240.0, 180.0], 0.7);
        let crop = Crop { lo: [w as u32 / 5, h as u32 / 4, 2], hi: [4 * w as u32 / 5, 7 * h as u32 / 8, n - 1] };
        let quantities: &[Quantity] =
            if case == 2 { &[Quantity::Value, Quantity::FromMonth, Quantity::SinceBefore] } else { &[Quantity::Value] };
        for &of in quantities {
            let needed = needs(of, &slots);
            let base =
                |p: usize, month: usize| mean_of(&layers, &slots, p, |t| of == Quantity::FromMean || t % 12 == month);
            let voxels = Voxels { w, h, slots: &slots, layers: &refs, refs: &needed, pair: [-1; 2], base: &base };
            let (range, span, filter) = if categorical {
                ([0.0, 3.0], [0.0, 3.0], None)
            } else if of == Quantity::Value {
                ([0.0, 1.0], span_of(&layers), Some([0.55, 0.8]))
            } else {
                ([-0.3, 0.3], [-0.6, 0.6], Some([-1.0, -0.1]))
            };
            // plain; cut; cropped; hidden; dimmed; the gaps
            let ways = [
                (Show::Values, None, None, None, false),
                (Show::Values, Some(n * 2 / 3), None, None, false),
                (Show::Values, None, Some(crop), None, false),
                (Show::Values, None, None, filter, false),
                (Show::Values, Some(n * 2 / 3), Some(crop), filter, true),
                (Show::Gaps, None, None, None, false),
            ];
            for (k, (show, cut, crop, filter, dim)) in ways.into_iter().enumerate() {
                if show == Show::Gaps && of != Quantity::Value {
                    continue;
                }
                for (j, wall) in walls.iter().enumerate() {
                    // (the dense case: fewer of them)
                    if case == 3 && (j % 2 == 1 || k % 2 == 1) {
                        continue;
                    }
                    let floor = slots.iter().rev().find_map(|&t| usize::try_from(t).ok());
                    let paint = Paint {
                        show,
                        of,
                        range,
                        lut: &lut,
                        classes: categorical.then_some(table.as_slice()),
                        rgb: None,
                        bg: BG,
                        cut,
                        crop,
                        filter,
                        dim,
                        wall: Some(wall),
                        floor,
                        first: None,
                        ranges: None,
                    };
                    for (a, (az, el)) in ANGLES.into_iter().enumerate() {
                        let rays = if (a + j + k).is_multiple_of(2) { 1 } else { 2 };
                        let projection =
                            Projection::new(&Camera::looking_from(az, el), &shape, image.map(|v| v as f32));
                        let picture = Picture {
                            projection,
                            slots: &slots,
                            show,
                            of,
                            refs: &needed,
                            pair: [-1; 2],
                            range,
                            cmap: colormaps::BRBG,
                            classes: categorical.then_some(&classes),
                            rgb: None,
                            bg: BG,
                            cut,
                            crop,
                            filter,
                            dim,
                            wall: Some(wall),
                            floor,
                            first: None,
                            ranges: None,
                            span,
                            rays,
                            bricks: true,
                        };
                        renderer.draw(&mut gpu, 0, image, &c, &picture);
                        let (_, _, gpu_px) = gpu.read_target(0).unwrap();
                        let cpu = cube3d::render(&voxels, &paint, &projection, rays);
                        let share = differing(&gpu_px, &cpu);
                        assert!(
                            share < 0.01,
                            "GPU and CPU differ in {:.2} % of the pixels: {w} x {h} x {t}, classes {categorical}, \
                             {of:?}, wall {j}, cut {cut:?}, {crop:?}, filter {filter:?}, dim {dim}, {show:?}, \
                             {az}/{el}, {rays}",
                            share * 100.0
                        );
                        // something of it drawn (but for the gaps' wall seen edge on)
                        let blank: Vec<u8> = cpu.chunks(4).flat_map(|_| cpu[..4].to_vec()).collect();
                        walls_seen += usize::from(differing(&cpu, &blank) > 0.02);
                    }
                }
            }
        }
    }
    assert!(walls_seen > 400, "{walls_seen}");
}

/// The slots of a block of plates, as the shader reads them: PLATE_GAP between two dates.
fn plates(runs: &[(usize, usize)], first_on_top: bool) -> Vec<i32> {
    let axis = cube3d::plate_slots(runs, first_on_top, 2, 4);
    axis.into_iter().map(|s| s.map_or(cube3d::PLATE_GAP, |t| t as i32)).collect()
}

/// The change since the date before is the block's with the dates parted into plates: the slots between them are not
/// counted in looking back (pixels whose gaps are long, and a date that is not there).
#[test]
fn the_date_before_is_the_same_with_plates() {
    let (w, h, t) = (W, H, 24);
    // (gaps of up to 11 dates in a pixel: past the 8 looked back)
    let of = |t: usize, x: usize, y: usize| {
        if x > 0 && (1..1 + (x + y) % 12).contains(&(t % 13)) { f32::NAN } else { (t * 3 + x) as f32 }
    };
    let layers: Vec<Vec<f32>> = (0..t).map(|i| (0..w * h).map(|p| of(i, p % w, p / w)).collect()).collect();
    let refs: Vec<&[f32]> = layers.iter().map(Vec::as_slice).collect();
    let mut solid = slots(&[(0, t)], false);
    let mut parted = plates(&[(0, t)], false);
    for list in [&mut solid, &mut parted] {
        *list.iter_mut().find(|s| **s == 15).unwrap() = -1;
    }
    let block = |slots| Voxels { w, h, slots, layers: &refs, refs: &[], pair: [-1; 2], base: &|_, _| f32::NAN };
    let (a, b) = (block(&solid), block(&parted));
    let (mut some, mut none) = (0, 0);
    for (z, &date) in solid.iter().enumerate().filter(|(_, d)| **d >= 0) {
        let there = parted.iter().position(|&d| d == date).unwrap();
        for (x, y) in (0..w).flat_map(|x| (0..h).map(move |y| (x, y))) {
            let one = a.quantity(Quantity::SinceBefore, x, y, z);
            let other = b.quantity(Quantity::SinceBefore, x, y, there);
            assert!(one.to_bits() == other.to_bits(), "date {date} at {x},{y}: {one} and {other}");
            if one.is_nan() { none += 1 } else { some += 1 }
        }
    }
    assert!(some > 1000 && none > 100, "{some} {none}");
}

/// Plates: the dates parted by empty slots, cut at one, cropped with the box's faces between two, with values left
/// out, the gaps, classes, a spectrum with its break, the curtain.
#[test]
fn plates_are_the_same_on_both() {
    let Some((_one, device, queue, backend)) = device() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let mut gpu = Gpu::new(&device, &queue);
    gpu.set_backend(backend);
    let mut renderer = Renderer::new(&gpu);
    let lut = colormaps::all()[colormaps::BRBG].lut();
    let mut table = [128u8, 128, 128, 255].repeat(CLASS_LUT_SIZE as usize);
    for (k, c) in [[200u8, 30, 30, 255], [30, 200, 30, 255], [30, 30, 200, 0], [220, 220, 40, 255]].iter().enumerate() {
        table[k * 4..k * 4 + 4].copy_from_slice(c);
    }
    let classes = gpu.create_class_lut(&table);
    type Case = ([usize; 3], fn(usize, usize, usize) -> f32, bool, bool);
    let cases: [Case; 4] = [
        ([2 * W, 2 * H, 12], value, false, false),
        ([2 * W, 2 * H, 3], value, false, false),
        ([2 * W, 2 * H, 12], class, true, false),
        ([2 * W, 2 * H, 12], value, false, true),
    ];
    let image = [200u32, 150];
    let mut drawn = 0;
    for ([w, h, t], of_value, categorical, spectrum) in cases {
        let (c, layers) = cube(&gpu, [w, h, t], of_value);
        let slots = if spectrum { plates(&[(0, t / 3), (t / 3, t)], true) } else { plates(&[(0, t)], false) };
        let n = slots.len() as u32;
        let refs: Vec<&[f32]> = layers.iter().map(Vec::as_slice).collect();
        let voxels = Voxels { w, h, slots: &slots, layers: &refs, refs: &[], pair: [-1; 2], base: &|_, _| f32::NAN };
        let means = |p: usize, _: usize| mean_of(&layers, &slots, p, |_| true);
        let (w, h) = (w as u32, h as u32);
        let shape = Shape::new([w, h, n], [240.0, 180.0], 1.2);
        let span = span_of(&layers);
        let wall = [[2.0, 3.0], [w as f32 - 4.0, h as f32 - 2.0]];
        let rgb = spectrum.then_some(([t - 1, t / 2, 0], [0.0, 0.8]));
        // (from and to the spaces between plates)
        let crop = Crop { lo: [w / 5, 0, 1], hi: [w, h, n.saturating_sub(2).max(2)] };
        let quantities: &[Quantity] = if categorical || spectrum {
            &[Quantity::Value]
        } else {
            &[Quantity::Value, Quantity::FromMean, Quantity::SinceBefore]
        };
        for &of in quantities {
            let voxels = Voxels { pair: [-1; 2], base: &means, ..voxels };
            let (range, span, filter) = if categorical {
                ([0.0, 3.0], [0.0, 3.0], None)
            } else if of == Quantity::Value {
                ([0.0, 1.0], span, Some([0.55, 0.8]))
            } else {
                ([-0.5, 0.5], [-1.0, 1.0], Some([-1.0, -0.1]))
            };
            let ways = [
                (Show::Values, None, None, None, false, false),
                (Show::Values, Some(n / 2 + 1), None, None, false, false),
                (Show::Values, None, Some(crop), None, false, false),
                (Show::Values, Some(n / 2 + 1), Some(crop), filter, false, false),
                (Show::Values, None, None, filter, true, false),
                (Show::Gaps, None, None, None, false, false),
                (Show::Gaps, Some(n / 2 + 1), Some(crop), None, false, false),
                (Show::Values, None, None, None, false, true),
            ];
            for (show, cut, crop, filter, dim, curtain) in ways {
                if show == Show::Gaps && of != Quantity::Value {
                    continue;
                }
                let floor = curtain.then(|| slots.iter().rev().find_map(|&t| usize::try_from(t).ok())).flatten();
                let paint = Paint {
                    show,
                    of,
                    range,
                    lut: &lut,
                    classes: categorical.then_some(table.as_slice()),
                    rgb,
                    bg: BG,
                    cut,
                    crop,
                    filter,
                    dim,
                    wall: curtain.then_some(wall.as_slice()),
                    floor,
                    first: None,
                    ranges: None,
                };
                for (az, el) in ANGLES {
                    for rays in [1, 2] {
                        let camera = Camera::looking_from(az, el);
                        let projection = Projection::new(&camera, &shape, image.map(|v| v as f32));
                        let mut picture = Picture {
                            projection,
                            slots: &slots,
                            show,
                            of,
                            refs: &[],
                            pair: [-1; 2],
                            range,
                            cmap: colormaps::BRBG,
                            classes: categorical.then_some(&classes),
                            rgb,
                            bg: BG,
                            cut,
                            crop,
                            filter,
                            dim,
                            wall: paint.wall,
                            floor,
                            first: None,
                            ranges: None,
                            span,
                            rays,
                            bricks: false,
                        };
                        renderer.draw(&mut gpu, 0, image, &c, &picture);
                        let (_, _, plain) = gpu.read_target(0).unwrap();
                        picture.bricks = true;
                        renderer.draw(&mut gpu, 0, image, &c, &picture);
                        let (_, _, skipped) = gpu.read_target(0).unwrap();
                        let what = format!(
                            "{t} dates, classes {categorical}, spectrum {spectrum}, {of:?}, cut {cut:?}, {crop:?}, \
                             filter {filter:?}, dim {dim}, {show:?}, curtain {curtain}, {az}/{el}, {rays}"
                        );
                        assert!(
                            plain == skipped,
                            "bricks changed the picture: {what}, {}",
                            differing(&plain, &skipped)
                        );
                        let cpu = cube3d::render(&voxels, &paint, &projection, rays);
                        let share = differing(&plain, &cpu);
                        assert!(share < 0.01, "GPU and CPU differ in {:.2} % of the pixels: {what}", share * 100.0);
                        drawn += 1;
                    }
                }
            }
        }
    }
    assert!(drawn > 500, "{drawn}");
}

/// The top of a plate under others is lit as the top one's: no shadow of a break, no dimming with depth.
#[test]
fn every_plate_is_lit_as_a_face() {
    let (w, h) = (8usize, 8usize);
    let layer = vec![0.5f32; w * h];
    let none = vec![f32::NAN; w * h];
    let slots = plates(&[(0, 3)], false);
    let lut = colormaps::all()[colormaps::VIRIDIS].lut();
    let shape = Shape::new([w as u32, h as u32, slots.len() as u32], [1.0, 1.0], 1.0);
    let p = Projection::new(&Camera::top(), &shape, [80.0, 80.0]);
    for (filter, cut) in [(None, None), (Some([0.0, 1.0]), None), (None, Some(slots.len() as u32))] {
        let paint = Paint {
            show: Show::Values,
            of: Quantity::Value,
            range: [0.0, 1.0],
            lut: &lut,
            classes: None,
            rgb: None,
            bg: BG,
            cut,
            crop: None,
            filter,
            dim: false,
            wall: None,
            floor: None,
            first: None,
            ranges: None,
        };
        // the colour of the box's middle seen from above, and the date it is of
        let colour = |top: &[f32]| {
            let refs: Vec<&[f32]> = vec![&layer, &layer, top];
            let voxels =
                Voxels { w, h, slots: &slots, layers: &refs, refs: &[], pair: [-1; 2], base: &|_, _| f32::NAN };
            let hit = cube3d::walk(&voxels, &paint, p.origin([40.5, 40.5]), p.d).unwrap();
            (hit.date, cube3d::color(&voxels, &paint, &p, &hit, 1))
        };
        let (on_top, upper) = colour(&layer);
        // without the top plate's values, the one under it, seen through the space above it
        let (under, lower) = colour(&none);
        assert_eq!((on_top, under), (2, 1));
        assert_eq!(lower, upper, "{filter:?} {cut:?}");
    }
}

/// Classes are codes, never averaged: with many dates and voxels in a pixel, on the block's faces and on the
/// curtain's wall, every ray takes the colour of one class. An average of two codes would be a third code, here
/// magenta.
#[test]
fn classes_are_never_mixed() {
    let Some((_one, device, queue, backend)) = device() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let mut gpu = Gpu::new(&device, &queue);
    gpu.set_backend(backend);
    let mut renderer = Renderer::new(&gpu);
    let lut = colormaps::all()[colormaps::VIRIDIS].lut();
    // sparse codes, as a land cover's
    const CODES: [(usize, [u8; 3]); 4] = [(3, [0, 200, 0]), (15, [200, 200, 0]), (24, [200, 0, 0]), (39, [0, 0, 200])];
    let mut table = [200u8, 0, 200, 255].repeat(CLASS_LUT_SIZE as usize);
    for (code, [r, g, b]) in CODES {
        table[code * 4..code * 4 + 3].copy_from_slice(&[r, g, b]);
    }
    let classes = gpu.create_class_lut(&table);
    fn code(t: usize, x: usize, y: usize) -> f32 {
        [3.0, 15.0, 24.0, 39.0][(t * 7 + x * 3 + y * 5 + t * x) % 4]
    }
    let (w, h, t) = (8 * W, 8 * H, 160);
    let (c, layers) = cube(&gpu, [w, h, t], code);
    let slots = slots(&[(0, t)], false);
    let refs: Vec<&[f32]> = layers.iter().map(Vec::as_slice).collect();
    let voxels = Voxels { w, h, slots: &slots, layers: &refs, refs: &[], pair: [-1; 2], base: &|_, _| f32::NAN };
    let shape = Shape::new([w as u32, h as u32, t as u32], [240.0, 180.0], 0.7);
    let image = [80u32, 60];
    let wall = [[3.0, 5.0], [w as f32 - 2.0, h as f32 - 9.0]];
    let mut seen = 0;
    for curtain in [false, true] {
        let paint = Paint {
            show: Show::Values,
            of: Quantity::Value,
            range: [0.0, 40.0],
            lut: &lut,
            classes: Some(&table),
            rgb: None,
            bg: BG,
            cut: None,
            crop: None,
            filter: None,
            dim: false,
            wall: curtain.then_some(wall.as_slice()),
            floor: None,
            first: None,
            ranges: None,
        };
        for (az, el) in ANGLES {
            let projection = Projection::new(&Camera::looking_from(az, el), &shape, image.map(|v| v as f32));
            // (one ray a pixel: a pixel is a ray's colour)
            let picture = Picture {
                projection,
                slots: &slots,
                show: Show::Values,
                of: Quantity::Value,
                refs: &[],
                pair: [-1; 2],
                range: paint.range,
                cmap: colormaps::VIRIDIS,
                classes: Some(&classes),
                rgb: None,
                bg: BG,
                cut: None,
                crop: None,
                filter: None,
                dim: false,
                wall: paint.wall,
                floor: None,
                first: None,
                ranges: None,
                span: [3.0, 39.0],
                rays: 1,
                bricks: true,
            };
            renderer.draw(&mut gpu, 0, image, &c, &picture);
            let (_, _, px) = gpu.read_target(0).unwrap();
            let cpu = cube3d::render(&voxels, &paint, &projection, 1);
            assert!(differing(&px, &cpu) < 0.01, "GPU and CPU differ, curtain {curtain}, {az}/{el}");
            let bg: [u8; 3] = std::array::from_fn(|k| (BG[k] * 255.0).round() as u8);
            for p in px.chunks(4).filter(|p| (0..3).any(|k| p[k].abs_diff(bg[k]) > 2)) {
                // a class's colour in some light: the same channels, in the same proportion
                let most = f32::from(*p[..3].iter().max().unwrap());
                let of_a_class = CODES.iter().any(|(_, color)| {
                    (0..3).all(|k| (f32::from(p[k]) - f32::from(color[k]) / 200.0 * most).abs() <= 2.0)
                });
                assert!(of_a_class, "a colour of no class {:?}, curtain {curtain}, {az}/{el}", &p[..3]);
                seen += 1;
            }
        }
    }
    assert!(seen > 5000, "{seen}");
}

#[test]
fn a_crop_within_the_data() {
    let voxels = [10, 8, 5];
    assert_eq!(Crop::whole(voxels).clamped(voxels), Crop::whole(voxels));
    let c = Crop { lo: [3, 9, 2], hi: [99, 99, 2] }.clamped(voxels);
    assert_eq!(c, Crop { lo: [3, 7, 2], hi: [10, 8, 3] });
    assert_eq!(c.size(), [7, 1, 1]);
}

/// Land cover that changes in patches, with gaps: some at the first dates, some longer than the value before is
/// looked for.
fn cover(t: usize, x: usize, y: usize) -> f32 {
    if (x < 4 && y < 4) || (x < 8 && t < 3) || ((2..14).contains(&t) && (30..34).contains(&x)) {
        return f32::NAN;
    }
    if (x + 3 * y + 5 * t).is_multiple_of(29) {
        return f32::NAN;
    }
    ((x / 7 + (t + y) / 6 + t / 9) % 4) as f32
}

/// The changes of class, since the date before and since the first date shown, any and from one class to another,
/// alone and with the rest grey, cut, cropped, with plates and on a curtain.
#[test]
fn the_changes_of_class_are_the_same_on_both() {
    let Some((_one, device, queue, backend)) = device() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let mut gpu = Gpu::new(&device, &queue);
    gpu.set_backend(backend);
    let mut renderer = Renderer::new(&gpu);
    let lut = colormaps::all()[colormaps::VIRIDIS].lut();
    // class 2 hidden
    let mut table = [128u8, 128, 128, 255].repeat(CLASS_LUT_SIZE as usize);
    for (k, c) in [[200u8, 30, 30, 255], [30, 200, 30, 255], [30, 30, 200, 0], [220, 220, 40, 255]].iter().enumerate() {
        table[k * 4..k * 4 + 4].copy_from_slice(c);
    }
    let classes = gpu.create_class_lut(&table);
    let (w, h, t) = (2 * W, 2 * H, 24);
    let (c, layers) = cube(&gpu, [w, h, t], cover);
    let refs: Vec<&[f32]> = layers.iter().map(Vec::as_slice).collect();
    // a block (some dates out of season), and the same dates as plates
    let block: Vec<i32> = slots(&[(0, t)], false).into_iter().map(|d| if d == 11 { -1 } else { d }).collect();
    let mut drawn = 0;
    let wall = [[2.0, 3.0], [w as f32 - 3.0, h as f32 - 5.0], [4.0, h as f32 - 2.0]];
    for slots in [block, plates(&[(0, t)], false)] {
        let n = slots.len() as u32;
        let shape = Shape::new([w as u32, h as u32, n], [240.0, 180.0], 0.7);
        let crop = Crop { lo: [3, 2, 4], hi: [w as u32 - 5, h as u32 - 1, n - 2] };
        for of in [Quantity::ClassBefore, Quantity::ClassFirst] {
            for (crop, cut, curtain) in [
                (None, None, false),
                (Some(crop), None, false),
                (None, Some(n * 2 / 3), false),
                (Some(crop), None, true),
            ] {
                let lowest = crop.map_or(0, |c: Crop| c.lo[2] as i32);
                let needed = if of == Quantity::ClassFirst { vec![lowest; slots.len()] } else { Vec::new() };
                for pair in [[-1, -1], [0, 3], [1, -1]] {
                    for dim in [false, true] {
                        let voxels =
                            Voxels { w, h, slots: &slots, layers: &refs, refs: &needed, pair, base: &|_, _| f32::NAN };
                        let paint = Paint {
                            show: Show::Values,
                            of,
                            range: [0.0, 3.0],
                            lut: &lut,
                            classes: Some(&table),
                            rgb: None,
                            bg: BG,
                            cut,
                            crop,
                            filter: None,
                            dim,
                            wall: curtain.then_some(wall.as_slice()),
                            floor: curtain.then_some(5),
                            first: None,
                            ranges: None,
                        };
                        for (k, (az, el)) in ANGLES.into_iter().enumerate() {
                            let camera = Camera::looking_from(az, el);
                            let projection = Projection::new(&camera, &shape, [160.0, 120.0]);
                            let mut picture = Picture {
                                projection,
                                slots: &slots,
                                show: Show::Values,
                                of,
                                refs: &needed,
                                pair,
                                range: paint.range,
                                cmap: colormaps::VIRIDIS,
                                classes: Some(&classes),
                                rgb: None,
                                bg: BG,
                                cut,
                                crop,
                                filter: None,
                                dim,
                                wall: paint.wall,
                                floor: paint.floor,
                                first: None,
                                ranges: None,
                                span: [0.0, 3.0],
                                rays: 1 + (k as u32 & 1),
                                bricks: false,
                            };
                            renderer.draw(&mut gpu, 0, [160, 120], &c, &picture);
                            let (_, _, plain) = gpu.read_target(0).unwrap();
                            picture.bricks = true;
                            renderer.draw(&mut gpu, 0, [160, 120], &c, &picture);
                            let (_, _, skipped) = gpu.read_target(0).unwrap();
                            let what = format!(
                                "{of:?}, {pair:?}, crop {crop:?}, cut {cut:?}, curtain {curtain}, dim {dim}, \
                                 {n} slots, {az}/{el}"
                            );
                            assert!(
                                plain == skipped,
                                "bricks changed the picture: {what}, {}",
                                differing(&plain, &skipped)
                            );
                            let cpu = cube3d::render(&voxels, &paint, &projection, picture.rays);
                            let share = differing(&plain, &cpu);
                            assert!(share < 0.01, "GPU and CPU differ in {:.2} % of the pixels: {what}", share * 100.0);
                            drawn += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(drawn > 500, "{drawn}");
}

/// "First time only": a value in a range, an anomaly past a limit, a class shown and a change of class, each pixel's
/// first, alone, coloured by date: whole, cropped, cut, with plates and on a curtain, as the CPU's walk draws them.
#[test]
fn the_first_times_are_the_same_on_both() {
    let Some((_one, device, queue, backend)) = device() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let mut gpu = Gpu::new(&device, &queue);
    gpu.set_backend(backend);
    let mut renderer = Renderer::new(&gpu);
    let lut = colormaps::all()[colormaps::VIRIDIS].lut();
    // class 2 and class 0 hidden
    let mut table = [128u8, 128, 128, 255].repeat(CLASS_LUT_SIZE as usize);
    for (k, c) in [[200u8, 30, 30, 0], [30, 200, 30, 255], [30, 30, 200, 0], [220, 220, 40, 255]].iter().enumerate() {
        table[k * 4..k * 4 + 4].copy_from_slice(c);
    }
    let classes = gpu.create_class_lut(&table);
    let (w, h, t) = (2 * W, 2 * H, 24);
    let (values, value_layers) = cube(&gpu, [w, h, t], value);
    let (cover_cube, cover_layers) = cube(&gpu, [w, h, t], cover);
    let wall = [[2.0, 3.0], [w as f32 - 3.0, h as f32 - 5.0], [4.0, h as f32 - 2.0]];
    let block: Vec<i32> = slots(&[(0, t)], false).into_iter().map(|d| if d == 11 { -1 } else { d }).collect();
    let (mut drawn, mut there) = (0, [0u64; 2]);
    for slots in [block, plates(&[(0, t)], false)] {
        let n = slots.len() as u32;
        let shape = Shape::new([w as u32, h as u32, n], [240.0, 180.0], 0.7);
        let crop = Crop { lo: [3, 2, 4], hi: [w as u32 - 5, h as u32 - 1, n - 2] };
        let hue: Vec<u8> = (0..n).map(|z| (z * 255 / (n - 1)) as u8).collect();
        // the quantity, the filter, whether of classes
        let cases = [
            (Quantity::Value, Some([0.6, 0.8]), false),
            (Quantity::FromMean, Some([0.2, 1.0]), false),
            (Quantity::Value, None, true),
            (Quantity::ClassBefore, None, true),
        ];
        for (of, filter, categorical) in cases {
            let (c, layers) = if categorical { (&cover_cube, &cover_layers) } else { (&values, &value_layers) };
            let refs: Vec<&[f32]> = layers.iter().map(Vec::as_slice).collect();
            let mean = |p: usize, _: usize| {
                let all = slots.iter().filter_map(|&t| usize::try_from(t).ok()).map(|t| refs[t][p]);
                let (sum, k) = all.filter(|v| !v.is_nan()).fold((0.0f32, 0.0f32), |(s, k), v| (s + v, k + 1.0));
                sum / k
            };
            for (crop, cut, curtain) in [
                (None, None, false),
                (Some(crop), None, false),
                (None, Some(n * 2 / 3), false),
                (Some(crop), None, true),
            ] {
                let voxels = Voxels { w, h, slots: &slots, layers: &refs, refs: &[], pair: [-1; 2], base: &mean };
                let mut part = crop.unwrap_or(Crop::whole([w as u32, h as u32, n]));
                part.hi[2] = part.hi[2].min(cut.unwrap_or(n));
                let mut map = vec![cube3d::NO_FIRST; w * h];
                let table = categorical.then_some(table.as_slice());
                let run = if categorical { 2 } else { 1 };
                let pixels = cube3d::first_rows(&voxels, of, filter, table, part, &hue, run, 0..h, &mut map);
                let first = cube3d::FirstTimes::new(map, pixels);
                let (arrived, already, _) = first.tally();
                there[0] += arrived;
                there[1] += already;
                let paint = Paint {
                    show: Show::Values,
                    of,
                    range: [0.0, 1.0],
                    lut: &lut,
                    classes: table,
                    rgb: None,
                    bg: BG,
                    cut,
                    crop,
                    filter,
                    dim: false,
                    wall: curtain.then_some(wall.as_slice()),
                    floor: curtain.then_some(5),
                    first: Some(&first),
                    ranges: None,
                };
                for (k, (az, el)) in ANGLES.into_iter().enumerate() {
                    let camera = Camera::looking_from(az, el);
                    let projection = Projection::new(&camera, &shape, [160.0, 120.0]);
                    let mut picture = Picture {
                        projection,
                        slots: &slots,
                        show: Show::Values,
                        of,
                        refs: &[],
                        pair: [-1; 2],
                        range: paint.range,
                        cmap: colormaps::VIRIDIS,
                        classes: categorical.then_some(&classes),
                        rgb: None,
                        bg: BG,
                        cut,
                        crop,
                        filter,
                        dim: false,
                        wall: paint.wall,
                        floor: paint.floor,
                        first: Some(&first),
                        ranges: None,
                        span: [0.0, if categorical { 3.0 } else { 1.0 }],
                        rays: 1 + (k as u32 & 1),
                        bricks: false,
                    };
                    renderer.draw(&mut gpu, 0, [160, 120], c, &picture);
                    let (_, _, plain) = gpu.read_target(0).unwrap();
                    picture.bricks = true;
                    renderer.draw(&mut gpu, 0, [160, 120], c, &picture);
                    let (_, _, skipped) = gpu.read_target(0).unwrap();
                    let what = format!("{of:?}, {filter:?}, crop {crop:?}, cut {cut:?}, curtain {curtain}, {n} slots");
                    assert!(plain == skipped, "bricks changed the picture: {what}, {az}/{el}");
                    let cpu = cube3d::render(&voxels, &paint, &projection, picture.rays);
                    let share = differing(&plain, &cpu);
                    assert!(share < 0.01, "GPU and CPU differ in {:.2} %: {what}, {az}/{el}", share * 100.0);
                    drawn += 1;
                }
            }
        }
    }
    assert!(drawn == 192 && there[0] > 1000 && there[1] > 100, "{drawn}, {there:?}");
}

/// Each date with a range of its own (a stack's bands, "Per-date range"): dates of very different scales.
#[test]
fn a_range_a_date_is_the_same_on_both() {
    let Some((_one, device, queue, backend)) = device() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let mut gpu = Gpu::new(&device, &queue);
    gpu.set_backend(backend);
    let mut renderer = Renderer::new(&gpu);
    let lut = colormaps::all()[colormaps::VIRIDIS].lut();
    // scales from hundredths to thousands, some of them below 0
    fn scale(t: usize) -> (f32, f32) {
        [(-0.5, 0.01), (0.0, 1.0), (100.0, 50.0), (-3000.0, 4000.0), (5.0, 0.5), (1e4, 2e3)][t % 6]
    }
    fn banded(t: usize, x: usize, y: usize) -> f32 {
        let (from, by) = scale(t);
        from + by * value(t, x, y)
    }
    let mut drawn = 0;
    // a few dates (lines between them, plates too), and many dates and voxels in a pixel (means across dates)
    for ([w, h, t], image) in [([W, H, 6], [240u32, 180]), ([8 * W, 8 * H, 60], [80, 60])] {
        let (c, layers) = cube(&gpu, [w, h, t], banded);
        let ranges: Vec<[f32; 2]> = (0..t).map(|d| (scale(d).0, scale(d).0 + scale(d).1)).map(Into::into).collect();
        let refs: Vec<&[f32]> = layers.iter().map(Vec::as_slice).collect();
        let span = span_of(&layers);
        let wall = [[3.0, 5.0], [w as f32 - 2.0, h as f32 - 5.0]];
        for plated in [false, true] {
            let slots = if plated { plates(&[(0, t)], true) } else { slots(&[(0, t)], true) };
            if plated && t > 6 {
                continue;
            }
            let voxels =
                Voxels { w, h, slots: &slots, layers: &refs, refs: &[], pair: [-1; 2], base: &|_, _| f32::NAN };
            let shape = Shape::new([w as u32, h as u32, slots.len() as u32], [240.0, 180.0], 0.7);
            let cut = Some(slots.len() as u32 * 2 / 3);
            // (the filter's values are the data's own, whatever the colours')
            let filter = Some([0.2, 60.0]);
            for (cut, filter, dim, curtain) in [
                (None, None, false, false),
                (cut, None, false, false),
                (None, filter, false, false),
                (None, filter, true, false),
                (None, None, false, true),
            ] {
                let paint = Paint {
                    show: Show::Values,
                    of: Quantity::Value,
                    range: [0.0, 1.0],
                    lut: &lut,
                    classes: None,
                    rgb: None,
                    bg: BG,
                    cut,
                    crop: None,
                    filter,
                    dim,
                    wall: curtain.then_some(wall.as_slice()),
                    floor: curtain.then_some(1),
                    first: None,
                    ranges: Some(&ranges),
                };
                for (az, el) in ANGLES {
                    for rays in [1, 2] {
                        let projection =
                            Projection::new(&Camera::looking_from(az, el), &shape, image.map(|v| v as f32));
                        let picture = Picture {
                            projection,
                            slots: &slots,
                            show: paint.show,
                            of: paint.of,
                            refs: &[],
                            pair: [-1; 2],
                            range: paint.range,
                            cmap: colormaps::VIRIDIS,
                            classes: None,
                            rgb: None,
                            bg: BG,
                            cut,
                            crop: None,
                            filter,
                            dim,
                            wall: paint.wall,
                            floor: paint.floor,
                            first: None,
                            ranges: paint.ranges,
                            span,
                            rays,
                            bricks: true,
                        };
                        renderer.draw(&mut gpu, 0, image, &c, &picture);
                        let (_, _, px) = gpu.read_target(0).unwrap();
                        let cpu = cube3d::render(&voxels, &paint, &projection, rays);
                        let share = differing(&px, &cpu);
                        let what = format!("{t} dates, plates {plated}, cut {cut:?}, filter {filter:?} {dim}");
                        assert!(share < 0.01, "{:.2} % differ: {what}, curtain {curtain}, {az}/{el}", share * 100.0);
                        // and one range for all is another picture
                        if filter.is_none() && (az, el) == ANGLES[0] && rays == 1 {
                            let one = cube3d::render(&voxels, &Paint { ranges: None, ..paint }, &projection, rays);
                            assert!(differing(&cpu, &one) > 0.01, "{what}, curtain {curtain}");
                        }
                        drawn += 1;
                    }
                }
            }
        }
    }
    assert!(drawn > 150, "{drawn}");
}

/// How long the pipelines take to compile, each variant alone: run by hand (--ignored --nocapture).
#[test]
#[ignore = "a measure"]
fn the_time_to_compile() {
    use janus_gpu::cube3d::{Renderer, Variant};
    let Some((_guard, device, _queue, backend)) = device() else { return };
    let start = std::time::Instant::now();
    let renderer = Renderer::for_device(&device);
    println!("{backend:?}: the bricks and the means {:.0} ms", start.elapsed().as_secs_f64() * 1000.0);
    let start = std::time::Instant::now();
    let _ = janus_gpu::terrain::Renderer::for_device(&device);
    println!("{:6.0} ms  Terrain's", start.elapsed().as_secs_f64() * 1000.0);
    for v in [Variant::views(false, false), Variant::views(true, false), Variant::views(false, true)].concat() {
        let start = std::time::Instant::now();
        let _ = renderer.compiler().compile(v);
        println!("{:6.0} ms  {v:?}", start.elapsed().as_secs_f64() * 1000.0);
    }
}
