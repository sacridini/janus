//! "Export" of Analysis > Cube and > Terrain: the block or the relief as the tab shows it, as a PNG or an animation
//! (GIF, MP4, WebM). The run, owned by State and advanced once a frame like the map's animation:
//!   - set per frame of the plan: the camera's azimuth (a turn), the program's date and the cut at it (dates);
//!     camera, date and cut are put back at the end, also on cancel and on error;
//!   - the picture: the tab's own submission at the export's size into a target of its own, one submission at a time
//!     (means, bricks, then bands of rows, each timed), the next sent once the GPU is through with the last; then
//!     the target read back. Whether the tab is painted does not matter (it draws nothing of its own meanwhile);
//!   - around and over it, on the CPU: a strip with the date and the layer's name, a column with the colour scale or
//!     the classes, and the tab's marks, drawn by egui in a context of its own;
//!   - the frames go to the map's animation's encoder thread (a PNG is a sequence of one frame).
//!
//! Terrain's part is terrain_export.rs.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use egui::{Color32, Rect, Ui, pos2, vec2};
use janus_gpu::cube_quality;
use janus_gpu::cube3d::{Camera, Picture, Projection, Quantity, Show, Started, Timing};

use super::{Scene, draw_caption, draw_marks, scale_of, still_picture};
use crate::animation::{Encoding, FrameQueue};
use crate::app::State;
use crate::exports::{ExportJob, ExportState};
use crate::figure::Overlay;
use crate::theme;

/// The target the exported picture is drawn in.
pub(crate) const EXPORT_SLOT: i32 = 85;
/// The longest wait for what a frame needs (s).
const FRAME_WAIT_S: f64 = 120.0;
/// A frame of a fixed size is this many points high: the text follows the output's size, not the screen's.
const FRAME_PT: f32 = 600.0;
const SIZES: [[u32; 2]; 3] = [[1280, 720], [1920, 1080], [1080, 1080]];
pub(crate) const MOTIONS: [&str; 3] = ["Turn", "Dates", "Turn and dates"];

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) enum Of {
    #[default]
    Cube,
    Terrain,
}

#[derive(Clone, Copy)]
pub(crate) struct Options {
    pub animation: bool,
    /// as on screen x1, x2, then SIZES; the picture's and the animation's
    pub png_size: usize,
    pub anim_size: usize,
    /// 0 the map's (dark), 1 white
    pub background: usize,
    /// 0 turn, 1 dates, 2 both
    pub motion: usize,
    pub seconds: f32,
    pub fps: f32,
    /// 0 GIF, 1 MP4, 2 WebM
    pub format: usize,
    pub dither: bool,
    pub legend: bool,
    pub title: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            animation: false,
            png_size: 1,
            anim_size: 2,
            background: 0,
            motion: 0,
            seconds: 8.0,
            fps: 15.0,
            format: 0,
            dither: false,
            legend: true,
            title: true,
        }
    }
}

/// A frame of the plan: the degrees the camera is turned by from where it was, and the date (None: as it is).
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct Frame {
    pub turn: f32,
    pub date: Option<usize>,
}

/// The frames of `motion` (MOTIONS) for about `frames` frames over `dates` (in time's order). With no more dates than
/// frames each date is held for the same number of them (which may shorten the animation); with more, evenly spaced
/// dates are taken, the first and the last among them. A turn is whole and does not repeat its first view.
pub(crate) fn plan(motion: usize, frames: usize, dates: &[usize]) -> Vec<Frame> {
    let frames = frames.max(1);
    let m = dates.len();
    let dated = motion > 0 && m > 0;
    let n = if dated && m <= frames { m * (frames / m) } else { frames };
    (0..n)
        .map(|k| {
            let turn = if motion == 1 { 0.0 } else { 360.0 * k as f32 / n as f32 };
            let date = dated.then(|| {
                if m <= frames {
                    dates[k / (n / m)]
                } else {
                    let at = k as f64 * (m - 1) as f64 / (n - 1).max(1) as f64;
                    dates[at.round() as usize]
                }
            });
            Frame { turn, date }
        })
        .collect()
}

/// The classes or the colour scale beside the picture.
pub(crate) enum Legend {
    None,
    Scale { cmap: usize, lo: f64, hi: f64, label: Box<dyn Fn(f64) -> String> },
    Classes(Vec<(String, [u8; 3])>),
}

/// The colours of what is drawn over the picture, on the dark background and on the white one.
#[derive(Clone, Copy)]
pub(crate) struct Ink {
    pub line: Color32,
    pub text: Color32,
    /// what is behind the lines and letters, opaque
    pub shadow: Color32,
}

impl Ink {
    pub const SCREEN: Ink =
        Ink { line: Color32::from_gray(215), text: Color32::from_gray(235), shadow: Color32::BLACK };
    pub const PAPER: Ink = Ink { line: Color32::from_gray(60), text: Color32::from_gray(20), shadow: Color32::WHITE };

    pub fn shade(&self, alpha: u8) -> Color32 {
        let [r, g, b, _] = self.shadow.to_array();
        Color32::from_rgba_unmultiplied(r, g, b, alpha)
    }
}

/// Where the picture stands in the frame (pixels), and the frame's pixels per point.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Layout {
    pub size: [usize; 2],
    /// x, y, width, height
    pub block: [usize; 4],
    pub ppp: f32,
}

impl Layout {
    pub fn block_size(&self) -> [u32; 2] {
        [self.block[2] as u32, self.block[3] as u32]
    }

    /// The picture's place in the overlay, in points.
    pub fn block_rect(&self) -> Rect {
        let [x, y, w, h] = self.block.map(|v| v as f32 / self.ppp);
        Rect::from_min_size(pos2(x, y), vec2(w, h))
    }

    /// `choice`: Options::png_size or anim_size; `screen`: the tab's picture in pixels and the screen's pixels per
    /// point; `head`, `side`: the strip above and the column beside, in points.
    pub fn new(choice: usize, screen: ([u32; 2], f32), head: f32, side: f32, most: u32) -> Layout {
        if choice < 2 {
            let k = choice as u32 + 1;
            let ppp = screen.1 * k as f32;
            let [w, h] = screen.0.map(|v| ((v * k).min(most) as usize).max(16));
            let (head, side) = ((head * ppp).round() as usize, (side * ppp).round() as usize);
            return Layout { size: [w + side, h + head], block: [0, head, w, h], ppp };
        }
        let [w, h] = SIZES[(choice - 2).min(2)].map(|v| v as usize);
        let ppp = (h as f32).min(0.75 * w as f32) / FRAME_PT;
        let head = ((head * ppp).round() as usize).min(h / 3);
        let side = ((side * ppp).round() as usize).min(w * 2 / 5);
        Layout { size: [w, h], block: [0, head, w - side, h - head], ppp }
    }
}

/// `over` (premultiplied) over `frame`.
fn blend(frame: &mut [u8], over: &[u8]) {
    for (f, o) in frame.as_chunks_mut::<4>().0.iter_mut().zip(over.as_chunks::<4>().0) {
        let a = u32::from(o[3]);
        if a == 0 {
            continue;
        }
        for c in 0..3 {
            f[c] = (u32::from(o[c]) + (u32::from(f[c]) * (255 - a) + 127) / 255).min(255) as u8;
        }
        f[3] = 255;
    }
}

/// The picture of a frame under way.
#[derive(Default)]
pub(crate) struct Drawing {
    pub timing: Option<Timing>,
    /// the rows drawn, and the last band's rows and ms
    pub next_row: u32,
    pub last: Option<(u32, f64)>,
    pub banding: bool,
}

impl Drawing {
    /// Times what was submitted after `started`, the interface woken once the GPU is through with it.
    pub fn time(&mut self, gpu: &janus_gpu::Gpu, started: Started, ctx: &egui::Context) {
        let ctx = ctx.clone();
        self.timing = Some(Timing::new(gpu, started, 1.0, move || ctx.request_repaint()));
    }
}

pub(crate) enum Step {
    Wait(&'static str),
    Failed(String),
    /// the picture's pixels, read back
    Drawn(Vec<u8>),
}

/// The camera, date and cut as they were.
struct Saved {
    camera: Camera,
    date: usize,
    cut: bool,
}

/// Times of the run (ms, summed over the frames drawn).
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Times {
    pub drawn: usize,
    /// from the frame's setting to its last submission done
    pub draw: f64,
    pub read: f64,
    pub overlay: f64,
    /// the frame filled, the picture and the overlay put into it
    pub compose: f64,
    pub total: f64,
}

/// The last frame composed, for the self-test.
pub(crate) struct Seen {
    pub layout: Layout,
    /// the overlay's alpha
    pub alpha: Vec<u8>,
}

pub(crate) struct Run {
    of: Of,
    o: Options,
    frames: Vec<Frame>,
    next: usize,
    cube: u64,
    layout: Layout,
    saved: Saved,
    queue: Arc<FrameQueue>,
    pub job: Arc<ExportJob>,
    overlay: Overlay,
    /// the overlay last drawn and what of
    drawn: Option<(u64, Vec<u8>)>,
    /// the frame composed last, and its plan's
    last: Option<(Frame, Vec<u8>)>,
    drawing: Drawing,
    /// since `next` was begun
    since: Option<Instant>,
    started: Instant,
    status: &'static str,
}

#[derive(Default)]
pub struct ExportUi {
    pub(crate) o: Options,
    /// the dialog's, while it is open
    pub(crate) dialog: Option<Of>,
    pub(crate) path: String,
    pub(crate) run: Option<Run>,
    pub(crate) times: Times,
    /// the cube's picture of the frame, for what is drawn over it
    cube: Option<(Scene, Projection)>,
    pub(crate) seen: Option<Seen>,
    /// where the tab's button was drawn last (the self-test's pointer)
    pub(crate) seen_button: Option<Rect>,
}

impl ExportUi {
    /// The tab of `of` is being exported: it submits nothing of its own.
    pub(crate) fn running(&self, of: Of) -> bool {
        self.run.as_ref().is_some_and(|r| r.of == of)
    }

    pub(crate) fn frame(&self) -> Option<usize> {
        self.run.as_ref().map(|r| r.next)
    }

    /// The button of both tabs; true when clicked.
    pub(crate) fn button(&mut self, ui: &mut Ui, of: Of, ready: bool) -> bool {
        let r = ui
            .add_enabled(ready, egui::Button::new("Export"))
            .on_hover_text("This view as a picture (PNG) or an animation: a turn, or the dates one after another");
        self.seen_button = Some(r.rect);
        if r.clicked() {
            self.dialog = Some(of);
            self.path.clear();
        }
        r.clicked()
    }
}

/// The path with the extension of what is to be written in place of another of them.
fn with_extension(path: &mut String, ext: &str) {
    if let Some(dot) = path.rfind('.').filter(|&d| path.rfind(['/', '\\']).is_none_or(|s| d > s))
        && ["png", "gif", "mp4", "webm"].contains(&path[dot + 1..].to_ascii_lowercase().as_str())
    {
        path.truncate(dot);
    }
    if !path.is_empty() {
        *path += &format!(".{ext}");
    }
}

impl State {
    /// The dates of the motion, in time's order, and the screen's picture (pixels, pixels per point).
    fn export_subject(&mut self, of: Of, ctx: &egui::Context) -> Option<(Vec<usize>, [u32; 2])> {
        let info = self.session.as_ref()?.info.clone();
        let dates = match of {
            Of::Cube => self.cube_export_dates(ctx)?,
            // (a mean or a trend over the relief is the same at every date)
            Of::Terrain if !crate::animation::time_dependent(self.display.mode) => Vec::new(),
            Of::Terrain => (0..info.t()).filter(|&t| self.display.season.contains(&info, t)).collect(),
        };
        let dates = if info.spectral || info.stack { Vec::new() } else { dates };
        let canvas = match of {
            Of::Cube => self.cube_view.seen_canvas,
            Of::Terrain => self.terrain_view.seen_canvas,
        };
        let size = if canvas.is_positive() { canvas.size() } else { vec2(640.0, 480.0) };
        let px = size * ctx.pixels_per_point();
        Some((dates, [px.x.round() as u32, px.y.round() as u32]))
    }

    fn export_plan(o: &Options, dates: &[usize]) -> Vec<Frame> {
        if !o.animation {
            return vec![Frame { turn: 0.0, date: None }];
        }
        let motion = if dates.len() < 2 { 0 } else { o.motion };
        plan(motion, (o.seconds * o.fps).round() as usize, dates)
    }

    fn export_legend(&mut self, of: Of, ctx: &egui::Context) -> Legend {
        match of {
            Of::Cube => self.cube_export_legend(ctx),
            Of::Terrain => self.terrain_export_legend(),
        }
    }

    /// The strip above and the column beside the picture (points).
    fn export_room(&self, ctx: &egui::Context, o: &Options, dated: bool, legend: &Legend) -> (f32, f32) {
        let font = egui::TextStyle::Body.resolve(&ctx.global_style());
        let width = |s: &str| ctx.fonts_mut(|f| f.layout_no_wrap(s.to_string(), font.clone(), Color32::WHITE).size().x);
        let head = if dated {
            font.size * 2.4
        } else if o.title {
            font.size * 1.9
        } else {
            0.0
        };
        let side = match legend {
            _ if !o.legend => 0.0,
            Legend::None => 0.0,
            Legend::Scale { lo, hi, label, .. } => width(&label(*lo)).max(width(&label(*hi))) + 36.0,
            Legend::Classes(list) => {
                let longest = list.iter().map(|c| width(&c.0)).fold(0.0, f32::max);
                (longest + font.size * 2.0 + 14.0).min(font.size * 17.0)
            }
        };
        (head, side)
    }

    /// The export of `of` to `path` started, with the options of `self.cube_export.o`.
    pub(crate) fn start_cube_export(&mut self, of: Of, path: String, ctx: &egui::Context) -> Option<Arc<ExportJob>> {
        if self.cube_export.run.is_some() || self.anim.run.is_some() {
            return None;
        }
        let o = self.cube_export.o;
        let (dates, screen) = self.export_subject(of, ctx)?;
        let frames = Self::export_plan(&o, &dates);
        let legend = self.export_legend(of, ctx);
        let dated = frames[0].date.is_some();
        let (head, side) = self.export_room(ctx, &o, dated, &legend);
        let most = self.render_state.device.limits().max_texture_dimension_2d.min(8192);
        let choice = if o.animation { o.anim_size } else { o.png_size };
        let layout = Layout::new(choice, (screen, ctx.pixels_per_point()), head, side, most);
        let [w, h] = layout.size;
        let format = if o.animation { o.format.min(2) } else { 3 };
        let what = match of {
            Of::Cube => "Cube",
            Of::Terrain => "Terrain",
        };
        let names = ["GIF", "MP4", "WebM", "PNG"];
        let title = if o.animation {
            format!("{what} as {}, {} frames of {w} x {h} px", names[format], frames.len())
        } else {
            format!("{what} as PNG, {w} x {h} px")
        };
        let cube = self.session.as_ref()?.info.id;
        let saved = Saved {
            camera: match of {
                Of::Cube => self.cube_view.camera,
                Of::Terrain => self.terrain_view.camera,
            },
            date: self.display.t,
            cut: self.cube_view.cut,
        };
        self.display.playing = false;
        let overlay = Overlay::new(ctx, vec2(w as f32, h as f32) / layout.ppp, layout.ppp, [w, h]);
        let encoding = Encoding { w, h, fps: o.fps, format, dither: o.dither, total: frames.len() };
        let (queue, job) = self.start_encoder(title, path, encoding, ctx);
        self.cube_export.times = Times::default();
        self.cube_export.seen = None;
        self.cube_export.run = Some(Run {
            of,
            o,
            frames,
            next: 0,
            cube,
            layout,
            saved,
            queue,
            job: job.clone(),
            overlay,
            drawn: None,
            last: None,
            drawing: Drawing::default(),
            since: None,
            started: Instant::now(),
            status: "Loading...",
        });
        ctx.request_repaint();
        Some(job)
    }

    fn end_cube_export(&mut self, mut run: Run, why: &str) {
        run.queue.close(why);
        run.drawing = Drawing::default();
        self.cube_export.times.total = run.started.elapsed().as_secs_f64() * 1000.0;
        match run.of {
            Of::Cube => {
                self.cube_view.camera = run.saved.camera;
                self.cube_view.cut = run.saved.cut;
            }
            Of::Terrain => self.terrain_view.camera = run.saved.camera,
        }
        if self.session.as_ref().is_some_and(|s| s.info.id == run.cube) {
            self.set_date(run.saved.date);
        }
        if let Some(gpu) = &mut self.gpu {
            gpu.release_target(EXPORT_SLOT);
        }
        self.map.dirty = true;
    }

    /// Once a frame: the export taken as far as the GPU and the encoder let it.
    pub(crate) fn pump_cube_export(&mut self, ctx: &egui::Context) {
        let Some(mut run) = self.cube_export.run.take() else { return };
        if run.job.cancelled() || run.job.state() != ExportState::Running {
            return self.end_cube_export(run, "");
        }
        if self.session.as_ref().is_none_or(|s| s.info.id != run.cube) {
            return self.end_cube_export(run, "the active layer changed during the export");
        }
        ctx.request_repaint();
        while run.next < run.frames.len() {
            if run.queue.full() {
                run.status = "Encoding...";
                break;
            }
            let frame = run.frames[run.next];
            // (a date held: the same frame again)
            if let Some((_, pixels)) = run.last.as_ref().filter(|l| l.0 == frame) {
                run.queue.push(pixels.clone());
                run.next += 1;
                continue;
            }
            let mut camera = run.saved.camera;
            camera.azimuth = (camera.azimuth + frame.turn).rem_euclid(360.0);
            match run.of {
                Of::Cube => {
                    self.cube_view.camera = camera;
                    if frame.date.is_some() {
                        self.cube_view.cut = true;
                    }
                }
                Of::Terrain => self.terrain_view.camera = camera,
            }
            if let Some(date) = frame.date
                && date != self.display.t
            {
                self.set_date(date);
                self.map.dirty = true;
            }
            let since = *run.since.get_or_insert_with(Instant::now);
            let bg = export_background(run.o.background);
            let step = match run.of {
                Of::Cube => self.cube_export_draw(ctx, &mut run.drawing, run.layout.block_size(), bg),
                Of::Terrain => self.terrain_export_draw(ctx, &mut run.drawing, run.layout.block_size(), bg),
            };
            match step {
                Step::Wait(status) => {
                    run.status = status;
                    if since.elapsed().as_secs_f64() > FRAME_WAIT_S {
                        return self.end_cube_export(run, "what the frame needs did not arrive");
                    }
                    break;
                }
                Step::Failed(why) => return self.end_cube_export(run, &why),
                Step::Drawn(picture) => {
                    let pixels = self.compose_export(ctx, &mut run, frame, &picture, bg);
                    run.queue.push(pixels.clone());
                    run.last = Some((frame, pixels));
                    run.next += 1;
                    run.since = None;
                    run.drawing = Drawing::default();
                }
            }
        }
        if run.next >= run.frames.len() {
            return self.end_cube_export(run, "");
        }
        self.cube_export.run = Some(run);
    }

    /// The frame: the background, the picture in its place, the overlay over them.
    fn compose_export(
        &mut self,
        ctx: &egui::Context,
        run: &mut Run,
        frame: Frame,
        picture: &[u8],
        bg: [f32; 4],
    ) -> Vec<u8> {
        let since = run.since.map_or(0.0, |s| s.elapsed().as_secs_f64() * 1000.0);
        let start = Instant::now();
        let layout = run.layout;
        let ([w, h], [bx, by, bw, bh]) = (layout.size, layout.block);
        let fill = bg.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8);
        let mut pixels = fill.repeat(w * h);
        for y in 0..bh {
            let at = ((by + y) * w + bx) * 4;
            pixels[at..at + bw * 4].copy_from_slice(&picture[y * bw * 4..(y + 1) * bw * 4]);
        }
        let overlay_start = Instant::now();
        // what the overlay shows: it is drawn again only where that changes
        let key = {
            use std::hash::{Hash, Hasher};
            let mut k = std::collections::hash_map::DefaultHasher::new();
            (frame.turn.to_bits(), frame.date, self.display.t).hash(&mut k);
            k.finish()
        };
        if run.drawn.as_ref().is_none_or(|d| d.0 != key) {
            let legend = if run.o.legend { self.export_legend(run.of, ctx) } else { Legend::None };
            let ink = if run.o.background == 1 { Ink::PAPER } else { Ink::SCREEN };
            let date = frame.date.and_then(|d| Some(self.session.as_ref()?.info.layers[d].label.clone()));
            let title = run.o.title.then(|| self.layers.get(self.active).map(|l| l.name.clone())).flatten();
            let of = run.of;
            let overlay = &mut run.overlay;
            let pixels = overlay.draw(&mut |ui| {
                ui.visuals_mut().override_text_color = Some(ink.text);
                match of {
                    Of::Cube => self.cube_export_marks(ui, &layout, &ink),
                    Of::Terrain => self.terrain_export_marks(ui, &layout, &ink),
                }
                head_and_legend(ui, &layout, date.as_deref(), title.as_deref(), &legend);
            });
            run.drawn = Some((key, pixels));
        }
        let overlay_ms = overlay_start.elapsed().as_secs_f64() * 1000.0;
        let over = &run.drawn.as_ref().expect("just drawn").1;
        blend(&mut pixels, over);
        self.cube_export.seen = Some(Seen { layout, alpha: over.iter().skip(3).step_by(4).copied().collect() });
        let t = &mut self.cube_export.times;
        t.drawn += 1;
        t.draw += since;
        t.overlay += overlay_ms;
        t.compose += start.elapsed().as_secs_f64() * 1000.0 - overlay_ms;
        pixels
    }

    /// The picture of EXPORT_SLOT, once drawn.
    pub(crate) fn read_export(&mut self, size: [u32; 2]) -> Step {
        let start = Instant::now();
        let Some(read) = self.gpu.as_ref().and_then(|g| g.read_target(EXPORT_SLOT)) else {
            return Step::Failed("the picture could not be read back from the GPU".into());
        };
        if [read.0, read.1] != size {
            return Step::Failed("the picture has another size than the export's".into());
        }
        self.cube_export.times.read += start.elapsed().as_secs_f64() * 1000.0;
        Step::Drawn(read.2)
    }

    /// The export dialog, and while it runs its progress.
    pub(crate) fn cube_export_dialog(&mut self, ctx: &egui::Context) {
        if let Some(r) = &self.cube_export.run {
            let k = r.next.min(r.frames.len() - 1);
            let mut text = format!("Frame {} of {}", k + 1, r.frames.len());
            if let (Some(d), Some(s)) = (r.frames[k].date, &self.session) {
                text += &format!(": {}", s.info.layers[d].label);
            }
            let (next, total, status, job) = (r.next, r.frames.len(), r.status, r.job.clone());
            let encoded = self.anim.stats.frames.load(Ordering::Relaxed);
            let note = "The view stays as it is until the last frame is drawn.";
            crate::animation::progress_modal(ctx, "Exporting", &text, status, [next, total, encoded], note, &job);
            return;
        }
        let Some(of) = self.cube_export.dialog else { return };
        let mut o = self.cube_export.o;
        let Some((dates, screen)) = self.export_subject(of, ctx) else {
            self.cube_export.dialog = None;
            return;
        };
        if o.animation && dates.len() < 2 {
            o.motion = 0;
        }
        let frames = Self::export_plan(&o, &dates);
        let dated = frames[0].date.is_some();
        let legend = self.export_legend(of, ctx);
        let (head, side) = self.export_room(ctx, &o, dated, &legend);
        let most = self.render_state.device.limits().max_texture_dimension_2d.min(8192);
        let ffmpeg = self.find_ffmpeg();
        let ext = |o: &Options| if o.animation { crate::animation::anim_ext(o.format) } else { "png" };
        if self.cube_export.path.is_empty() {
            let name = self.layers.get(self.active).map_or("janus".to_string(), |l| crate::exports::sanitize(&l.name));
            let what = if of == Of::Cube { "cube" } else { "terrain" };
            let folder = self.export_folder();
            self.cube_export.path =
                std::path::Path::new(&folder).join(format!("{name}_{what}.{}", ext(&o))).to_string_lossy().into_owned();
        }
        let mut path = self.cube_export.path.clone();
        let (mut save, mut cancel, mut browse) = (false, false, false);
        let modal = crate::panels::modal(egui::Id::new("cube export dialog"), "Export").show(ctx, |ui| {
            ui.heading(if of == Of::Cube { "Export the cube" } else { "Export the terrain" });
            let old = ext(&o);
            ui.horizontal(|ui| {
                ui.radio_value(&mut o.animation, false, "Picture (PNG)");
                ui.radio_value(&mut o.animation, true, "Animation");
            });
            let w = ui.text_style_height(&egui::TextStyle::Body) * 18.0;
            ui.spacing_mut().slider_width = w;
            let named = |choice: usize| {
                let [w, h] = Layout::new(choice, (screen, ctx.pixels_per_point()), head, side, most).size;
                match choice {
                    0 => format!("As on screen ({w} x {h} px)"),
                    1 => format!("As on screen x2 ({w} x {h} px)"),
                    _ => format!("{w} x {h} px"),
                }
            };
            let size = if o.animation { &mut o.anim_size } else { &mut o.png_size };
            egui::ComboBox::from_label("Size").width(w).selected_text(named(*size)).show_ui(ui, |ui| {
                for k in 0..5 {
                    ui.selectable_value(size, k, named(k));
                }
            });
            let grounds = ["Map's (dark)", "White"];
            egui::ComboBox::from_label("Background").width(w).selected_text(grounds[o.background.min(1)]).show_ui(
                ui,
                |ui| {
                    for (k, b) in grounds.iter().enumerate() {
                        ui.selectable_value(&mut o.background, k, *b);
                    }
                },
            );
            if o.animation {
                egui::ComboBox::from_label("Motion").width(w).selected_text(MOTIONS[o.motion.min(2)]).show_ui(
                    ui,
                    |ui| {
                        for (k, m) in MOTIONS.iter().enumerate() {
                            ui.add_enabled_ui(k == 0 || dates.len() > 1, |ui| {
                                ui.selectable_value(&mut o.motion, k, *m)
                            })
                            .response
                            .on_disabled_hover_text("Needs two dates, and a map that changes with them");
                        }
                    },
                );
                ui.add(egui::Slider::new(&mut o.seconds, 1.0..=60.0).logarithmic(true).suffix(" s").text("Duration"));
                ui.add(egui::Slider::new(&mut o.fps, 1.0..=30.0).fixed_decimals(0).text("Frames a second"));
                let n = frames.len();
                ui.weak(format!("{n} frame{}, {:.1} s", if n == 1 { "" } else { "s" }, n as f32 / o.fps.max(0.1)));
                if dated {
                    let mut seen: Vec<usize> = frames.iter().filter_map(|f| f.date).collect();
                    seen.dedup();
                    let each = if of == Of::Cube { "the block cut at each" } else { "the map's image of each" };
                    ui.weak(format!("{} of {} dates, {each}", seen.len(), dates.len()));
                }
                crate::animation::format_choice(ui, &mut o.format, w, &ffmpeg);
                if o.format == 0 {
                    ui.checkbox(&mut o.dither, "Dither (GIF)");
                }
            }
            ui.checkbox(&mut o.legend, "Legend (colour scale or classes)");
            ui.checkbox(&mut o.title, "The layer's name as title");
            if ext(&o) != old {
                with_extension(&mut path, ext(&o));
            }
            crate::panels::section(ui, "Save to");
            ui.horizontal(|ui| {
                ui.add(egui::TextEdit::singleline(&mut path).desired_width(crate::fit::path_width(ui, 34.0)));
                browse = ui.button("Browse...").clicked();
            });
            let target = self.target_of(&path, ext(&o));
            let t = std::path::Path::new(&target);
            let mut can = true;
            if target.is_empty() || !t.parent().is_some_and(|p| p.is_dir()) || t.is_dir() {
                ui.colored_label(theme::warning(), "Choose a file in a folder that exists.");
                can = false;
            } else if t.exists() {
                ui.colored_label(theme::warning(), "The file exists and will be replaced.");
            }
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                save = ui.add_enabled(can, theme::primary_button("Export").min_size(vec2(120.0, 0.0))).clicked();
                cancel = ui.add(egui::Button::new("Cancel").min_size(vec2(120.0, 0.0))).clicked();
            });
            target
        });
        if browse && let Some(p) = self.ask_save_path("Export", "cube", "Export", ext(&o), "") {
            path = p;
        }
        self.cube_export.o = o;
        self.cube_export.path = path;
        if cancel || modal.should_close() {
            self.cube_export.dialog = None;
        } else if save {
            let target = modal.inner;
            self.cube_export.dialog = None;
            self.remember_export_folder(&target);
            self.start_cube_export(of, target, ctx);
        }
    }
}

/// The cube's part: its dates, its picture drawn a submission at a time, its legend and marks.
impl State {
    /// The dates the block shows now, in time's order.
    fn cube_export_dates(&mut self, ctx: &egui::Context) -> Option<Vec<usize>> {
        let scene = self.cube_scene(ctx)?;
        let c = scene.place.crop;
        let info = &scene.info;
        let mut dates: Vec<usize> = (c.lo[2]..c.hi[2])
            .filter_map(|k| scene.axis[k as usize])
            .filter(|&t| self.display.season.contains(info, t))
            .collect();
        dates.sort_unstable();
        Some(dates)
    }

    /// The block of the frame set, `size` pixels, taken one submission further (as cube_submit makes the still
    /// picture).
    fn cube_export_draw(&mut self, ctx: &egui::Context, drawing: &mut Drawing, size: [u32; 2], bg: [f32; 4]) -> Step {
        // (a submission of the tab's still under way is waited out)
        self.cube_collect();
        if self.cube_view.job.is_some() || drawing.timing.as_ref().is_some_and(|t| t.ms().is_none()) {
            return Step::Wait("Drawing...");
        }
        if let Some(ms) = drawing.timing.take().and_then(|t| t.ms())
            && drawing.banding
        {
            drawing.last = drawing.last.map(|(rows, _)| (rows, ms));
        }
        let Some(scene) = self.cube_scene(ctx) else { return Step::Wait("Loading...") };
        let view = &self.cube_view;
        let counting = view.firsts.busy() || view.values[scene.of as usize].busy();
        if !scene.complete || !scene.ready || counting || !self.cube_full_settled() {
            return Step::Wait("Counting the values...");
        }
        let Some(src) = self.cube_source() else { return Step::Wait("Loading...") };
        if src.stats.is_none() {
            return Step::Wait("Counting the statistics...");
        }
        self.cube_prepare(ctx, Some(scene.variant()));
        let cube = self.session.as_ref().and_then(|s| super::detail::source(s, &self.cube_full).cube);
        let (Some(gpu), Some(cube)) = (self.gpu.as_mut(), cube) else { return Step::Wait("Loading...") };
        let view = &mut self.cube_view;
        let Some(renderer) = view.renderer.as_mut() else { return Step::Wait("Preparing the cube...") };
        if !renderer.has(scene.variant()) {
            return Step::Wait("Preparing the cube...");
        }
        let projection = scene.projection(&view.camera, scene.height, size.map(|v| v as f32));
        let still = still_picture(&scene, projection, bg);
        if drawing.next_row == 0 {
            if !renderer.means_ready(cube, &still) {
                let (start, voxels) = (Started::new(gpu), view.means_quality.slab_voxels());
                if renderer.make_means(gpu, cube, &scene.slots, &scene.refs, voxels) > 0 {
                    drawing.time(gpu, start, ctx);
                }
                return Step::Wait("Drawing...");
            }
            if !renderer.bricks_ready(gpu, cube, &still) {
                let (start, voxels) = (Started::new(gpu), view.quality.slab_voxels());
                if renderer.make_bricks(gpu, cube, &still, voxels) > 0 {
                    drawing.time(gpu, start, ctx);
                    return Step::Wait("Drawing...");
                }
            }
        }
        if drawing.next_row >= size[1] {
            self.cube_export.cube = Some((scene, projection));
            return self.read_export(size);
        }
        let bricks = renderer.bricks_ready(gpu, cube, &still);
        let filtered = (scene.filter.is_some() || scene.of.is_change() || scene.first.is_some()) && !scene.dim;
        let kind = match &scene.wall {
            Some(_) => cube_quality::CURTAIN,
            None => cube_quality::view(scene.show == Show::Gaps, filtered, bricks),
        };
        let rest = size[1] - drawing.next_row;
        let rows = view.quality.band_rows(kind, [size[0] * 4, size[1]], rest, drawing.last);
        let band = drawing.next_row..drawing.next_row + rows.clamp(1, rest);
        gpu.ensure_target(EXPORT_SLOT, size);
        let picture = Picture { bricks, ..still };
        let start = Started::new(gpu);
        if !renderer.draw_rows(gpu, EXPORT_SLOT, size, cube, &picture, Some(band.clone())) {
            return Step::Failed("the cube could not be drawn".into());
        }
        (drawing.next_row, drawing.last, drawing.banding) = (band.end, Some((band.end - band.start, 0.0)), true);
        drawing.time(gpu, start, ctx);
        Step::Wait("Drawing...")
    }

    /// For the self-test: the tab's picture as it stays.
    pub(crate) fn cube_test_front(&self) -> Option<(u32, u32, Vec<u8>)> {
        let front = self.cube_view.front.filter(|f| f.full)?;
        self.gpu.as_ref()?.read_target(front.slot)
    }

    /// As beside the block in the tab: the scale of the values (of the first times: of their dates), else the classes
    /// shown.
    fn cube_export_legend(&mut self, ctx: &egui::Context) -> Legend {
        let Some(scene) = self.cube_scene(ctx) else { return Legend::None };
        if scene.show != Show::Values {
            return Legend::None;
        }
        let dated = scene.first.is_some();
        if scene.classes.is_some() && !dated {
            let shown = self.classes.list.iter().filter(|c| c.visible);
            return Legend::Classes(shown.map(|c| (c.name.clone(), c.color)).collect());
        }
        // (with a range a date there is no one scale)
        if !scene.ready || scene.own.is_some() {
            return Legend::None;
        }
        let ([lo, hi], label) = scale_of(&scene);
        let cmap = scene.first_cmap.unwrap_or(scene.cmap);
        Legend::Scale { cmap, lo, hi, label: Box::new(label) }
    }

    /// The edges, the dates, north, the caption, the curtain's line and the pins, over the block in `layout`.
    fn cube_export_marks(&mut self, ui: &mut Ui, layout: &Layout, ink: &Ink) {
        let Some((scene, projection)) = &self.cube_export.cube else { return };
        let rect = layout.block_rect();
        let painter = ui.painter_at(rect);
        let ppp = layout.ppp;
        let at = |v: [f32; 3]| {
            let p = projection.project(v);
            pos2(rect.min.x + p[0] / ppp, rect.min.y + p[1] / ppp)
        };
        draw_marks(&painter, scene, projection, scene.show, &at, None, ink);
        if scene.of != Quantity::Value {
            draw_caption(&painter, scene, rect, &at, ink);
        }
        super::curtain::draw_line(&painter, scene, &at);
        super::place::draw_pins(&painter, &self.cube_pin_marks(scene, projection, rect));
    }
}

/// The frame's and the picture's background, opaque.
fn export_background(choice: usize) -> [f32; 4] {
    if choice == 1 {
        return [1.0; 4];
    }
    let bg = theme::map_background();
    if bg[3] < 1.0 { [0.1, 0.1, 0.11, 1.0] } else { bg }
}

/// The date and the title in the strip above the picture, the scale or the classes in the column beside it.
fn head_and_legend(ui: &mut Ui, layout: &Layout, date: Option<&str>, title: Option<&str>, legend: &Legend) {
    let whole = vec2(layout.size[0] as f32, layout.size[1] as f32) / layout.ppp;
    let block = layout.block_rect();
    let font = egui::TextStyle::Body.resolve(ui.style());
    let color = ui.visuals().text_color();
    let painter = ui.painter().clone();
    let line = |text: &str, font: egui::FontId, color: Color32, width: f32| {
        let mut job = egui::text::LayoutJob::simple_singleline(text.to_string(), font, color);
        job.wrap = egui::text::TextWrapping::truncate_at_width(width.max(1.0));
        painter.layout_job(job)
    };
    if block.min.y > 0.0 {
        let mut x = 8.0;
        if let Some(date) = date {
            let g = line(date, theme::strong_font(font.size * 1.8), color, whole.x * 0.6);
            let wide = g.size().x;
            painter.galley(pos2(x, (block.min.y - g.size().y) / 2.0), g, color);
            x += wide + font.size * 1.5;
        }
        if let Some(title) = title {
            let g = line(title, font.clone(), color.gamma_multiply(0.8), whole.x - x - 8.0);
            painter.galley(pos2(x, (block.min.y - g.size().y) / 2.0), g, color);
        }
    }
    let side = whole.x - block.max.x;
    if side < 8.0 {
        return;
    }
    let column = Rect::from_min_max(pos2(block.max.x, block.min.y + 6.0), pos2(whole.x, whole.y - 6.0));
    match legend {
        Legend::None => {}
        Legend::Scale { cmap, lo, hi, label } => {
            let height = (column.height() * 0.8).min(420.0);
            let top = column.center().y - height / 2.0;
            let at = Rect::from_min_size(pos2(column.min.x + 4.0, top), vec2(side - 4.0, height));
            ui.scope_builder(egui::UiBuilder::new().max_rect(at), |ui| {
                crate::analysis::colour_scale(ui, height, *cmap, *lo, *hi, label);
            });
        }
        Legend::Classes(list) => {
            let row = font.size * 1.45;
            let most = ((column.height() / row) as usize).max(1);
            // (the last line says how many do not fit)
            let shown = if list.len() > most { most - 1 } else { list.len() };
            let lines = shown + usize::from(shown < list.len());
            let mut y = column.center().y - row * lines as f32 / 2.0;
            for (name, [r, g, b]) in &list[..shown] {
                let swatch = Rect::from_min_size(pos2(column.min.x + 4.0, y + 0.2 * row), vec2(font.size, 0.65 * row));
                painter.rect_filled(swatch, 2.0, Color32::from_rgb(*r, *g, *b));
                let x = swatch.max.x + 6.0;
                let g = line(name, font.clone(), color, whole.x - x - 4.0);
                painter.galley(pos2(x, y + (row - g.size().y) / 2.0), g, color);
                y += row;
            }
            if shown < list.len() {
                let more = format!("+{}", list.len() - shown);
                painter.text(pos2(column.min.x + 4.0, y), egui::Align2::LEFT_TOP, more, font.clone(), color);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_frames_of_a_turn_and_of_the_dates() {
        let turn = plan(0, 8, &[0, 1, 2]);
        assert_eq!(turn.len(), 8);
        // the last view is not the first again: the step back to it is the others'
        assert_eq!(turn[7].turn, 315.0);
        assert!(turn.iter().all(|f| f.date.is_none()));
        // fewer dates than frames: each held for as long
        let held: Vec<usize> = plan(1, 10, &[3, 4, 7]).iter().filter_map(|f| f.date).collect();
        assert_eq!(held, [3, 3, 3, 4, 4, 4, 7, 7, 7]);
        // more: evenly spaced, the first and the last among them, none twice
        let dates: Vec<usize> = (0..100).collect();
        let taken: Vec<usize> = plan(1, 10, &dates).iter().filter_map(|f| f.date).collect();
        assert_eq!(taken, [0, 11, 22, 33, 44, 55, 66, 77, 88, 99]);
        let both = plan(2, 10, &[3, 4, 7]);
        assert_eq!((both.len(), both[3].date), (9, Some(4)));
        assert_eq!(both[3].turn, 120.0);
        // without dates a motion of dates is its frames, undated
        assert!(plan(1, 5, &[]).iter().all(|f| f.date.is_none()));
    }

    #[test]
    fn the_layout_keeps_the_picture_out_of_the_text() {
        let l = Layout::new(0, ([400, 300], 1.0), 20.0, 80.0, 8192);
        assert_eq!((l.size, l.block), ([480, 320], [0, 20, 400, 300]));
        let l = Layout::new(2, ([400, 300], 1.0), 30.0, 100.0, 8192);
        assert_eq!((l.size, l.block), ([1280, 720], [0, 36, 1160, 684]));
    }

    #[test]
    fn the_extension_follows_what_is_written() {
        let mut p = "C:\\a.b\\cube.png".to_string();
        with_extension(&mut p, "gif");
        assert_eq!(p, "C:\\a.b\\cube.gif");
        let mut p = "/a.b/cube".to_string();
        with_extension(&mut p, "png");
        assert_eq!(p, "/a.b/cube.png");
    }
}
