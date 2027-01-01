//! The 3D cube without a window: the shader's picture against the CPU's walk from several angles, with and without
//! bricks, cut at a date and filtered by value (the others hidden or dimmed), and its colours against the map's.

use janus_gpu::cube3d::{self, Camera, Paint, Picture, Projection, Renderer, Shape, Show, Voxels};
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
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).ok()?;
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
        let voxels = Voxels { w, h, slots: &slots, layers: &refs };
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
                let paint = Paint { show, range, lut: &lut, classes: classes_table, rgb, bg: BG, cut, filter, dim };
                for (az, el) in ANGLES {
                    for rays in [1, 2] {
                        let camera = Camera::looking_from(az, el);
                        let projection = Projection::new(&camera, &shape, image.map(|v| v as f32));
                        let mut picture = Picture {
                            projection,
                            slots: &slots,
                            show,
                            range,
                            cmap: colormaps::VIRIDIS,
                            classes: categorical.then_some(&classes),
                            rgb,
                            bg: BG,
                            cut,
                            filter,
                            dim,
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
            range,
            cmap,
            classes: None,
            rgb: None,
            bg: BG,
            cut,
            filter: None,
            dim: false,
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
            range: [0.0, 1.0],
            cmap: colormaps::VIRIDIS,
            classes: None,
            rgb: None,
            bg: BG,
            cut,
            filter,
            dim,
            span,
            rays: 2,
            bricks: true,
        };
        let mut whole = Renderer::new(&gpu);
        whole.draw(&mut gpu, 0, image, &c, &picture);
        let (_, _, want) = gpu.read_target(0).unwrap();
        let mut pieces = Renderer::new(&gpu);
        let mut slabs = 0;
        while pieces.make_bricks(&gpu, &c, &slots, span, 1) > 0 {
            slabs += 1;
        }
        // (none on OpenGL)
        assert!(slabs == 0 || slabs == t.div_ceil(cube3d::BRICK[2] as usize), "{slabs}");
        assert!(pieces.bricks_ready(&gpu, &c, &slots, span));
        for first in (0..image[1]).step_by(37) {
            assert!(pieces.draw_rows(&mut gpu, 1, image, &c, &picture, Some(first..first + 37)));
        }
        let (_, _, got) = gpu.read_target(1).unwrap();
        assert!(want == got, "{show:?}: {} of the pixels differ", differing(&want, &got));
    }
}
