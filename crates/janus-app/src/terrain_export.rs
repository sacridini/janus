//! Terrain's part of "Export" (cube_export.rs): the relief with the map's image of the frame's date drawn into the
//! export's target, the map's colour scale or classes, the ground's outline and north.

use egui::{Ui, vec2};
use janus_gpu::Mode;
use janus_gpu::cube3d::Started;
use janus_gpu::terrain::{self, Picture};

use super::draw_marks;
use crate::app::State;
use crate::cube_view::export::{Drawing, EXPORT_SLOT, Ink, Layout, Legend, Step};
use crate::display::range_label;

impl State {
    /// The relief of the frame set, `size` pixels, taken one step further.
    pub(crate) fn terrain_export_draw(
        &mut self,
        ctx: &egui::Context,
        drawing: &mut Drawing,
        size: [u32; 2],
        bg: [f32; 4],
    ) -> Step {
        if let Some(timing) = &drawing.timing {
            // (drawn and through the GPU: read back)
            return if timing.ms().is_some() { self.read_export(size) } else { Step::Wait("Drawing...") };
        }
        let Some(scene) = self.terrain_scene(ctx) else { return Step::Wait("Reading the elevation model...") };
        self.terrain_prepare(ctx);
        if self.terrain_view.renderer.is_none() {
            return Step::Wait("Preparing the terrain...");
        }
        self.terrain_image(&scene);
        if !self.terrain_view.image_ready {
            return Step::Wait("Loading the image...");
        }
        let (projection, _) = scene.view(&self.terrain_view.camera, size.map(|v| v as f32));
        let Some(gpu) = self.gpu.as_mut() else { return Step::Wait("Loading...") };
        let view = &mut self.terrain_view;
        let Some(renderer) = &mut view.renderer else { return Step::Wait("Preparing the terrain...") };
        let picture = Picture {
            camera: projection.camera,
            shape: projection.shape,
            cells: terrain::mesh_cells(scene.size(), terrain::STILL_CELLS),
            image_slot: super::IMAGE_SLOT,
            shading: view.shading,
            bg,
            heights_key: scene.dem.id,
            heights: scene.field(),
        };
        let start = Started::new(gpu);
        if !renderer.draw(gpu, EXPORT_SLOT, size, &picture) {
            return Step::Failed("the terrain could not be drawn".into());
        }
        drawing.time(gpu, start, ctx);
        view.export_scene = Some((scene, projection));
        Step::Wait("Drawing...")
    }

    /// The map's: its colour scale, else its classes shown; none of three bands as colour.
    pub(crate) fn terrain_export_legend(&mut self) -> Legend {
        let Some(s) = &self.session else { return Legend::None };
        if self.composite.as_ref().is_some_and(|c| c.on) {
            return Legend::None;
        }
        let mode = self.display.mode;
        if self.classes.on() && mode == Mode::Value {
            let shown = self.classes.list.iter().filter(|c| c.visible);
            return Legend::Classes(shown.map(|c| (c.name.clone(), c.color)).collect());
        }
        let r = self.display.ranges[mode as usize];
        if mode == Mode::Rgb || !r.is_set() {
            return Legend::None;
        }
        let info = s.info.clone();
        let label = Box::new(move |v: f64| range_label(mode, v as f32, &info));
        Legend::Scale { cmap: self.display.cmap[mode as usize], lo: r.lo.into(), hi: r.hi.into(), label }
    }

    pub(crate) fn terrain_export_marks(&mut self, ui: &mut Ui, layout: &Layout, ink: &Ink) {
        let Some((scene, projection)) = &self.terrain_view.export_scene else { return };
        let rect = layout.block_rect();
        let painter = ui.painter_at(rect);
        let k = vec2(layout.ppp, layout.ppp);
        draw_marks(&painter, scene, projection, rect, k, ink);
        self.terrain_pins(&painter, scene, projection, rect, k);
    }
}
