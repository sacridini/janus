//! The terrain without a window: the shader's picture against the CPU's rays on the same mesh (a tilted plane and a
//! pyramid, from several angles, shaded or not, with holes in the image), the pointer's point, and its top against the
//! map's colours.

use janus_gpu::cube3d::{Camera, Projection};
use janus_gpu::terrain::{self, Field, Picture, Renderer};
use janus_gpu::{Gpu, LayerParams, Mode, colormaps};

/// One test on the GPU at a time (as tests/gpu.rs).
static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn device() -> Option<(std::sync::MutexGuard<'static, ()>, wgpu::Device, wgpu::Queue, wgpu::Backend)> {
    let one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
    // the program's backend on Windows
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

const W: usize = 40;
const H: usize = 30;
const BG: [f32; 4] = [0.10, 0.10, 0.115, 1.0];
/// The targets: the image of the map and the picture.
const IMAGE: i32 = 90;
const OUT: i32 = 91;

/// A plane rising to the east and the north.
fn plane(x: usize, y: usize) -> f32 {
    (x as f32 / (W - 1) as f32 * 0.6) + ((H - 1 - y) as f32 / (H - 1) as f32 * 0.4)
}

/// A pyramid with its top in the middle.
fn pyramid(x: usize, y: usize) -> f32 {
    let (dx, dy) = ((x as f32 + 0.5) / W as f32 - 0.5, (y as f32 + 0.5) / H as f32 - 0.5);
    (1.0 - 2.0 * dx.abs().max(dy.abs())).max(0.0)
}

/// Blocks of colour, a hole in the middle left and a strip along the south edge without data.
fn image(x: usize, y: usize) -> [u8; 4] {
    if (6..12).contains(&x) && (10..18).contains(&y) || (y >= H - 2 && x < W / 3) {
        return [0, 0, 0, 0];
    }
    let c = [(x / 5) % 2, (y / 5) % 2, (x / 5 + y / 5) % 3];
    [60 + 150 * c[0] as u8, 60 + 150 * c[1] as u8, 50 + 60 * c[2] as u8, 255]
}

fn map_of(gpu: &mut Gpu, of: impl Fn(usize, usize) -> [u8; 4]) {
    let rgba: Vec<u8> = (0..W * H).flat_map(|p| of(p % W, p / W)).collect();
    let tex = gpu.create_image(W as u32, H as u32, &rgba);
    let mut f = gpu.begin_map(IMAGE, [W as u32, H as u32], [0.0; 4]);
    gpu.draw_image(&mut f, &tex, [0.0, 0.0, W as f32, H as f32], 1.0, None, true);
    gpu.end_map(f);
}

/// The share of pixels whose colour differs by more than 3 in a channel.
fn differing(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (pa, pb) = (a.as_chunks::<4>().0, b.as_chunks::<4>().0);
    let n = pa.iter().zip(pb).filter(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) > 3)).count();
    n as f64 / (a.len() / 4) as f64
}

#[test]
fn the_shader_draws_what_the_cpu_casts() {
    let Some((_one, device, queue, backend)) = device() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let mut gpu = Gpu::new(&device, &queue);
    gpu.set_backend(backend);
    let mut renderer = Renderer::for_device(&device);
    map_of(&mut gpu, image);
    let size = [320u32, 240];
    let mut worst = 0.0f64;
    for (key, shapes) in [plane as fn(usize, usize) -> f32, pyramid].into_iter().enumerate() {
        let z: Vec<f32> = (0..W * H).map(|p| shapes(p % W, p / W)).collect();
        let field = Field { w: W, h: H, z: &z };
        // a mesh of a cell a pixel, and a coarse one
        for cells in [[W as u32, H as u32], [13, 9]] {
            let shape = terrain::shape([W as u32, H as u32], [1200.0, 900.0], 300.0, 1.0);
            for (az, el) in [(135.0, 35.3), (180.0, 90.0), (200.0, 15.0), (90.0, 2.0), (320.0, 55.0)] {
                for shading in [false, true] {
                    let camera = Camera::looking_from(az, el);
                    let picture = Picture {
                        camera,
                        shape,
                        cells,
                        image_slot: IMAGE,
                        shading,
                        bg: BG,
                        heights_key: key as u64,
                        heights: field,
                    };
                    assert!(renderer.draw(&mut gpu, OUT, size, &picture));
                    let (_, _, got) = gpu.read_target(OUT).unwrap();
                    let projection = Projection::new(&camera, &shape, size.map(|v| v as f32));
                    let expected = terrain::render(&field, cells, &projection, &image, shading, BG);
                    let off = differing(&got, &expected);
                    worst = worst.max(off);
                    if off > 0.02 && std::env::var_os("JANUS_TERRAIN_DUMP").is_some() {
                        let dir = std::env::var("JANUS_TERRAIN_DUMP").unwrap();
                        std::fs::write(format!("{dir}/{key}_{}_{az}_{el}_{shading}.gpu", cells[0]), &got).unwrap();
                        std::fs::write(format!("{dir}/{key}_{}_{az}_{el}_{shading}.cpu", cells[0]), &expected).unwrap();
                    }
                    // (the edges of triangles and of the image's blocks may fall either side)
                    assert!(off < 0.02, "shape {key} cells {cells:?} az {az} el {el} shading {shading}: {off}");
                }
            }
        }
    }
    println!("{backend:?}: at most {:.3} % of the pixels differ", 100.0 * worst);
}

#[test]
fn the_pointer_meets_the_point_it_is_on() {
    let z: Vec<f32> = (0..W * H).map(|p| pyramid(p % W, p / W)).collect();
    let field = Field { w: W, h: H, z: &z };
    let cells = [W as u32, H as u32];
    let shape = terrain::shape([W as u32, H as u32], [1200.0, 900.0], 300.0, 1.0);
    let all = |_: usize, _: usize| true;
    for (az, el) in [(135.0, 35.3), (180.0, 90.0), (30.0, 50.0)] {
        let p = Projection::new(&Camera::looking_from(az, el), &shape, [640.0, 480.0]);
        // points of the slopes facing the camera (from straight above, any)
        for (i, j) in [(10u32, 20u32), (20, 15), (31, 8), (25, 25)] {
            let v = field.vertex(cells, i, j);
            let at = p.project(v);
            let hit = terrain::cast(&field, cells, &shape, p.origin(at), p.d, &all).unwrap();
            let seen = p.project(hit.at);
            assert!((seen[0] - at[0]).abs() < 0.05 && (seen[1] - at[1]).abs() < 0.05, "{at:?} {seen:?}");
            // the point itself, or one nearer that hides it
            let same = (hit.at[0] - v[0]).abs() < 0.05 && (hit.at[1] - v[1]).abs() < 0.05;
            if el == 90.0 {
                assert!(same, "from above: {v:?} {:?}", hit.at);
            }
        }
        // beside the box there is nothing
        assert_eq!(terrain::cast(&field, cells, &shape, p.origin([1.0, 1.0]), p.d, &all), None);
    }
}

#[test]
fn the_top_is_the_maps_colours() {
    let Some((_one, device, queue, backend)) = device() else {
        eprintln!("no GPU adapter: skipped");
        return;
    };
    let mut gpu = Gpu::new(&device, &queue);
    gpu.set_backend(backend);
    let mut renderer = Renderer::for_device(&device);
    // a cube through a colormap, as the map draws the series
    let values: Vec<f32> = (0..W * H).map(|p| if p % 17 == 0 { f32::NAN } else { (p % W + p / W) as f32 }).collect();
    let mut cube = gpu.create_cube(W as u32, H as u32, 1, &[0.0]);
    cube.upload_layer(0, &values);
    let params = LayerParams::new(Mode::Value, [0, 0, 0], [0.0, 68.0]);
    let mut f = gpu.begin_map(IMAGE, [W as u32, H as u32], [0.0; 4]);
    gpu.draw_cube(&mut f, &cube, [0.0, 0.0, W as f32, H as f32], &params, colormaps::VIRIDIS, 1.0);
    gpu.end_map(f);
    let (_, _, map) = gpu.read_target(IMAGE).unwrap();
    // flat ground: shading changes nothing
    let z = vec![0.0f32; W * H];
    let field = Field { w: W, h: H, z: &z };
    let shape = terrain::shape([W as u32, H as u32], [1200.0, 900.0], 0.0, 1.0);
    let size = [800u32, 600];
    let camera = Camera::top();
    let picture = Picture {
        camera,
        shape,
        cells: [W as u32, H as u32],
        image_slot: IMAGE,
        shading: true,
        bg: BG,
        heights_key: 7,
        heights: field,
    };
    assert!(renderer.draw(&mut gpu, OUT, size, &picture));
    let (_, _, got) = gpu.read_target(OUT).unwrap();
    let p = Projection::new(&camera, &shape, size.map(|v| v as f32));
    let mut compared = 0;
    for y in 0..H {
        for x in 0..W {
            let at = p.project([x as f32 + 0.5, y as f32 + 0.5, 0.0]);
            let k = (at[1] as usize * size[0] as usize + at[0] as usize) * 4;
            let want = &map[(y * W + x) * 4..][..4];
            let bg = BG.map(|v| (v * 255.0).round() as u8);
            let want = if want[3] == 0 { &bg[..3] } else { &want[..3] };
            assert!((0..3).all(|c| got[k + c].abs_diff(want[c]) <= 1), "({x}, {y}): {:?} {want:?}", &got[k..k + 3]);
            compared += 1;
        }
    }
    assert_eq!(compared, W * H);
}

#[test]
fn the_box_fits_the_target_at_any_angle() {
    let shape = terrain::shape([W as u32, H as u32], [1200.0, 900.0], 300.0, 2.0);
    let corners: Vec<[f32; 3]> =
        (0..8).map(|k| [(k & 1) * W as i32, ((k >> 1) & 1) * H as i32, (k >> 2) & 1].map(|v| v as f32)).collect();
    for image in [[900.0f32, 300.0], [300.0, 900.0]] {
        for el in [0.0, 20.0, 35.3, 60.0, 90.0] {
            let mut most = [0f32; 2];
            let mut scales = Vec::new();
            for az in 0..360 {
                let camera = Camera::looking_from(az as f32, el);
                let (p, k) = terrain::view(&camera, &shape, image);
                assert!((p.camera.zoom - k).abs() < 1e-6);
                scales.push(p.ppu);
                for c in &corners {
                    let at = p.project(*c);
                    for a in 0..2 {
                        most[a] = most[a].max((at[a] / image[a] - 0.5).abs() * 2.0);
                    }
                }
            }
            // inside with the margin, and touching it in one direction at the worst azimuth
            let widest = most[0].max(most[1]);
            assert!(widest < terrain::FIT + 1e-3 && widest > terrain::FIT - 1e-2, "{image:?} el {el}: {most:?}");
            assert!(scales.iter().all(|s| (s - scales[0]).abs() < 1e-3 * scales[0]));
        }
    }
}

/// How long a frame of 1920 x 1080 takes, still and turning (`--ignored --nocapture`; a number to read, not a check).
#[test]
#[ignore]
fn how_long_a_frame_takes() {
    let Some((_one, device, queue, backend)) = device() else { return };
    let mut gpu = Gpu::new(&device, &queue);
    gpu.set_backend(backend);
    let mut renderer = Renderer::for_device(&device);
    let (w, h) = (2000usize, 2000usize);
    let z: Vec<f32> = (0..w * h).map(|p| ((p % w) as f32 * 0.02).sin() * ((p / w) as f32 * 0.015).cos()).collect();
    let field = Field { w, h, z: &z };
    let rgba = vec![180u8; w * h * 4];
    let tex = gpu.create_image(w as u32, h as u32, &rgba);
    let mut f = gpu.begin_map(IMAGE, [w as u32, h as u32], [0.0; 4]);
    gpu.draw_image(&mut f, &tex, [0.0, 0.0, w as f32, h as f32], 1.0, None, true);
    gpu.end_map(f);
    let shape = terrain::shape([w as u32, h as u32], [60000.0, 60000.0], 1500.0, 5.0);
    let size = [1920u32, 1080];
    for (name, most) in [("still", terrain::STILL_CELLS), ("turning", terrain::MOVING_CELLS)] {
        let cells = terrain::mesh_cells([w as u32, h as u32], most);
        let mut times = Vec::new();
        for k in 0..31 {
            let picture = Picture {
                camera: Camera::looking_from(135.0 + k as f32, 35.0),
                shape,
                cells,
                image_slot: IMAGE,
                shading: true,
                bg: BG,
                heights_key: 1,
                heights: field,
            };
            let start = std::time::Instant::now();
            assert!(renderer.draw(&mut gpu, OUT, size, &picture));
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            // (the first one also uploads the heights and the indices)
            if k > 0 {
                times.push(start.elapsed().as_secs_f64() * 1000.0);
            }
        }
        times.sort_by(f64::total_cmp);
        println!("{backend:?} {name} {cells:?}: median {:.2} ms, worst {:.2} ms", times[15], times[29]);
    }
}
