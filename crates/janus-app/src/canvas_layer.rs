//! A map without a series: when only vector layers are open, the map stands on a "canvas" of their own, an empty
//! raster (one Byte band, no data everywhere) in the vectors' CRS over their extent, opened as a hidden layer.
//! Everything the map does on a series then works for the vectors alone: placing them, zooming out to the CRS's
//! extent, the basemap, exports. The canvas goes as soon as a series is opened (the map then stands on it) or the
//! last vector layer is removed.

use std::path::PathBuf;

use crate::app::State;

/// The canvas' longer side, in pixels.
const SIDE: usize = 2048;

/// The folder of the canvases.
fn dir() -> PathBuf {
    crate::settings::app_data_dir().join("canvas")
}

/// Whether a layer's files are a canvas.
pub fn is_canvas(inputs: &[String]) -> bool {
    let d = dir();
    inputs.len() == 1 && std::path::Path::new(&inputs[0]).parent().is_some_and(|p| p == d)
}

/// The empty raster under vectors: their bounding box (in their CRS, or longitudes and latitudes when they have
/// none) with a tenth of it around, square pixels.
fn write_canvas(bbox: [f64; 4], crs_wkt: &str, n: u64) -> Result<String, String> {
    let [x0, y0, x1, y1] = bbox;
    // a point or a line along an axis: a small area around it
    let geographic =
        crs_wkt.is_empty() || gdal::spatial_ref::SpatialRef::from_wkt(crs_wkt).is_ok_and(|s| s.is_geographic());
    let least = if geographic { 0.01 } else { 1000.0 };
    let (w, h) = ((x1 - x0).max(least), (y1 - y0).max(least));
    let (cx, cy) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0);
    let (w, h) = (w * 1.2, h * 1.2);
    let res = w.max(h) / SIDE as f64;
    let (pw, ph) = (((w / res).ceil() as usize).max(1), ((h / res).ceil() as usize).max(1));
    let _ = std::fs::create_dir_all(dir());
    let path = dir().join(format!("map_{n}.tif"));
    let drv = gdal::DriverManager::get_driver_by_name("GTiff").map_err(|e| e.to_string())?;
    let opts = gdal::raster::RasterCreationOptions::from_iter(["COMPRESS=DEFLATE", "TILED=YES", "SPARSE_OK=TRUE"]);
    let mut ds = drv.create_with_band_type_with_options::<u8, _>(&path, pw, ph, 1, &opts).map_err(|e| e.to_string())?;
    ds.set_geo_transform(&[cx - pw as f64 * res / 2.0, res, 0.0, cy + ph as f64 * res / 2.0, 0.0, -res])
        .map_err(|e| e.to_string())?;
    let wkt = if crs_wkt.is_empty() {
        gdal::spatial_ref::SpatialRef::from_epsg(4326).and_then(|s| s.to_wkt()).unwrap_or_default()
    } else {
        crs_wkt.to_string()
    };
    ds.set_projection(&wkt).map_err(|e| e.to_string())?;
    let mut band = ds.rasterband(1).map_err(|e| e.to_string())?;
    band.set_no_data_value(Some(0.0)).map_err(|e| e.to_string())?;
    Ok(path.to_string_lossy().into_owned())
}

/// What the map in a vector layer's CRS remembers to go back to the series: the layer whose CRS it is (a layer that
/// is closed ends it), the series that was active, its pins, its ROI and its transect (the canvas' grid has none of
/// them).
pub struct ViewBack {
    pub vector: u32,
    pub series: u64,
    pub pins: Vec<(u32, egui::Color32, usize, usize)>,
    /// the ROI's rectangle and polygon, in the series' pixels
    pub roi: Option<([usize; 4], janus_geo::plane::Polygon)>,
    /// the transect's vertices, in the series' pixels (none: no transect)
    pub transect: Vec<[f64; 2]>,
}

/// A vector layer's bounding box in its own coordinates (None: no geometry).
fn data_bbox(data: &janus_geo::vectors::VectorData) -> Option<[f64; 4]> {
    let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for f in &data.features {
        for ring in &f.parts {
            for p in ring.chunks(2) {
                if p.len() == 2 && p[0].is_finite() && p[1].is_finite() {
                    b = [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])];
                }
            }
        }
    }
    (b[0] <= b[2]).then_some(b)
}

/// Whether two CRSs (as WKT) are the same one.
fn same_wkt(a: &str, b: &str) -> bool {
    use gdal::spatial_ref::SpatialRef;
    match (SpatialRef::from_wkt(a), SpatialRef::from_wkt(b)) {
        (Ok(a), Ok(b)) => unsafe { gdal_sys::OSRIsSame(a.to_c_hsrs(), b.to_c_hsrs()) != 0 },
        _ => a == b,
    }
}

impl State {
    /// The canvas layer's index, if one is open.
    pub fn canvas_index(&self) -> Option<usize> {
        self.layers.iter().position(|l| l.canvas)
    }

    /// Whether the active layer is the canvas: the map's grid is an empty raster (its pixels mean nothing), under
    /// vector layers alone or in a vector layer's CRS over the series.
    pub fn canvas_active(&self) -> bool {
        self.layers.get(self.active).is_some_and(|l| l.canvas)
    }

    /// Whether a series is open (the canvas is not one).
    pub fn has_series(&self) -> bool {
        self.layers.iter().any(|l| !l.canvas)
    }

    /// Whether the map has vector layers only: the canvas is active and no series is open.
    pub fn vectors_only(&self) -> bool {
        self.canvas_active() && !self.has_series()
    }

    /// Whether the map is drawn in a vector layer's CRS over the series open: the canvas is active and a series
    /// is open ("Use this layer's CRS for the map").
    pub fn map_view_mode(&self) -> bool {
        self.canvas_active() && self.has_series()
    }

    /// Why vector layer `li`'s CRS cannot be the map's now (None: it can).
    pub(crate) fn map_crs_blocked(&self, li: usize) -> Option<&'static str> {
        let (Some(v), Some(info)) = (self.vectors.get(li), self.session.as_ref().map(|s| &s.info)) else {
            return Some("open a series first");
        };
        if self.opening.is_some() || self.view_enter.is_some() {
            return Some("a series is being opened");
        }
        if v.data.crs_wkt.is_empty() {
            return Some("it has no CRS");
        }
        if data_bbox(&v.data).is_none() {
            return Some("it has no geometry");
        }
        if !info.crs_wkt.is_empty() && same_wkt(&v.data.crs_wkt, &info.crs_wkt) {
            return Some("the map is already in its CRS");
        }
        None
    }

    /// The map drawn in vector layer `li`'s CRS: a canvas over its extent opened as the active layer, the series
    /// staying open under it (the canvas is read in the background: `enter_map_view` finishes it).
    pub fn use_vector_crs(&mut self, li: usize, ctx: &egui::Context) {
        if self.map_crs_blocked(li).is_some() {
            return;
        }
        // from one layer's CRS to another's: through the series' (one canvas at a time)
        if self.map_view_mode() {
            self.leave_map_view(ctx);
        }
        let Some(s) = self.session.as_ref().filter(|_| self.layers.get(self.active).is_some_and(|l| !l.canvas)) else {
            return;
        };
        let Some(b) = data_bbox(&self.vectors[li].data) else { return };
        let series = s.info.id;
        let pins = self.series.pins.iter().map(|p| (p.id, p.color, p.x, p.y)).collect();
        let roi = self.series.roi_rect.map(|r| (r, self.series.roi_poly.clone()));
        let transect = if self.transect.on { self.transect.pts.clone() } else { Vec::new() };
        self.canvas_count += 1;
        match write_canvas(b, &self.vectors[li].data.crs_wkt, self.canvas_count) {
            Ok(path) => {
                self.view_enter = Some(ViewBack { vector: self.vectors[li].id, series, pins, roi, transect });
                self.open_output(path, ctx);
            }
            Err(e) => self.error_popup = Some(format!("could not make a map in the layer's CRS: {e}")),
        }
    }

    /// The canvas arrived (finish_open made it active): the map is in the vector layer's CRS. Its view is the
    /// series' place kept when it lies over the canvas, else the whole layer.
    pub(crate) fn enter_map_view(&mut self) {
        self.view_back = self.view_enter.take();
        // what belongs to the series' grid (pins, ROI, transect, what is being drawn) is kept in view_back, not
        // carried over the canvas' pixels
        self.rebuild_pins(Vec::new());
        self.clear_roi();
        self.clear_transect();
        self.series.poly = Default::default();
        self.series.roi_drag = None;
        self.transect_draft = Default::default();
        self.set_roi_edit(false);
        let Some(s) = &self.session else { return };
        let (ow, oh) = (s.s.overview.w as f64, s.s.overview.h as f64);
        let [cx, cy] = self.map.center;
        if !self.map.fit_pending && !(cx >= 0.0 && cy >= 0.0 && cx <= ow && cy <= oh) {
            self.map.fit();
        }
        self.map.dirty = true;
    }

    /// Back to the series' CRS: the series that was active is made active again (when a series was made active
    /// already, that one stays), the canvas closed, the pins the canvas could not hold put back.
    pub(crate) fn leave_map_view(&mut self, ctx: &egui::Context) {
        let back = self.view_back.take();
        if self.canvas_active() {
            let target = back
                .as_ref()
                .and_then(|b| self.series_index(b.series))
                .or_else(|| (0..self.layers.len()).rev().find(|&i| !self.layers[i].canvas));
            if let Some(i) = target {
                self.set_active(i, ctx);
            }
        }
        if self.canvas_active() {
            return; // no series to go back to
        }
        if let Some(c) = self.canvas_index() {
            self.remove_layer(c, ctx);
        }
        if let Some(b) = back
            && self.session.as_ref().is_some_and(|s| s.info.id == b.series)
        {
            self.rebuild_pins(b.pins);
            if let Some((r, poly)) = b.roi {
                self.set_roi_shape(r.map(|v| v as i64), poly);
            }
            if b.transect.len() >= 2 {
                self.set_transect(b.transect);
            }
        }
        self.map.dirty = true;
    }

    /// The name of the vector layer whose CRS the map is in, and that CRS's name (None: the map is not in one).
    pub fn view_layer(&self) -> Option<(String, String)> {
        if !self.map_view_mode() {
            return None;
        }
        let name = self
            .view_back
            .as_ref()
            .and_then(|b| self.vector_index(b.vector))
            .map_or_else(|| "a vector layer".to_string(), |i| self.vectors[i].name.clone());
        let info = &self.session.as_ref()?.info;
        let crs = if info.crs_name.is_empty() { info.crs_authority.clone() } else { info.crs_name.clone() };
        Some((name, crs))
    }

    /// The status bar's label while the map is in a vector layer's CRS: which layer and CRS.
    pub fn status_view_label(&self) -> Option<String> {
        let (name, crs) = self.view_layer()?;
        Some(if crs.is_empty() { format!("Map CRS: {name}") } else { format!("Map CRS: {name} ({crs})") })
    }

    /// Why what works on the active series (tools, ROI, transect, pins, exports of its values) cannot be used now:
    /// the map is in a vector layer's CRS (None: it can, or there is no series at all).
    pub fn series_blocked(&self) -> Option<String> {
        let (name, _) = self.view_layer()?;
        Some(format!("the map is in {name}'s CRS: Back to the series' CRS to use it"))
    }

    /// The notice that takes the place of a series' panel in the map's CRS of a vector layer, with the way back.
    pub(crate) fn view_notice_ui(&mut self, ui: &mut egui::Ui) {
        let Some(why) = self.series_blocked() else { return };
        let mut why = why;
        if let Some(c) = why.get_mut(..1) {
            c.make_ascii_uppercase();
        }
        ui.weak(why);
        if ui.button("Back to the series' CRS").clicked() {
            let ctx = ui.ctx().clone();
            self.leave_map_view(&ctx);
        }
    }

    /// Whether a tool or panel of the series is open (hidden while the map is in a vector layer's CRS).
    fn series_windows_open(&self) -> bool {
        self.zeit.tools.values().any(|u| u.open)
            || self.ml.open
            || self.tsa.open
            || self.calc.show
            || self.reg.show
            || self.speckle.show
            || self.harmonize.show
            || self.warp.show
            || self.raster.show
            || self.zonal.show
            || self.profiles.show
            || self.poly.show
            || self.fields.show
            || self.tune.open
            || self.extract.open
            || self.roi_save.open
    }

    /// The windows of the series' tools, drawn unless the map is in a vector layer's CRS: then one notice takes
    /// their place (they come back with the series' CRS).
    pub(crate) fn series_tool_windows(&mut self, ctx: &egui::Context) {
        if !self.map_view_mode() {
            self.tool_windows(ctx);
            self.tune_window(ctx);
            self.ml_window(ctx);
            self.tsa_window(ctx);
            self.calculator_window(ctx);
            self.regularize_window(ctx);
            self.speckle_window(ctx);
            self.harmonize_window(ctx);
            self.polygonize_window(ctx);
            self.fields_window(ctx);
            self.warp_window(ctx);
            self.rasterize_window(ctx);
            self.zonal_window(ctx);
            self.profiles_window(ctx);
            self.roi_save_window(ctx);
            self.extract_window(ctx);
            return;
        }
        if self.series_windows_open() {
            egui::Window::new("Map in a vector layer's CRS")
                .id(egui::Id::new("map view notice"))
                .collapsible(false)
                .resizable(false)
                .pivot(egui::Align2::CENTER_CENTER)
                .default_pos(ctx.content_rect().center())
                .show(ctx, |ui| {
                    self.view_notice_ui(ui);
                    ui.weak("The tools that work on the series are hidden until then.");
                });
        }
    }

    /// Vector layers without a series: a canvas made under them; their last one removed: the canvas closed. In a
    /// vector layer's CRS over a series: the canvas goes with the layer, or as soon as a series is active.
    pub(crate) fn pump_canvas(&mut self, ctx: &egui::Context) {
        // the canvas of a CRS asked for did not come (the file could not be opened)
        if self.view_enter.is_some() && self.opening.is_none() {
            self.view_enter = None;
        }
        if self.vectors.is_empty() {
            if self.map_view_mode() {
                self.leave_map_view(ctx);
            } else if let Some(i) = self.canvas_index() {
                self.remove_layer(i, ctx);
            }
            return;
        }
        if let Some(c) = self.canvas_index()
            && c != self.active
            && self.has_series()
        {
            // a series made active: the map is in its CRS again
            self.leave_map_view(ctx);
            return;
        }
        // the layer whose CRS the map is in was closed
        if self.map_view_mode() && self.view_back.as_ref().is_some_and(|b| self.vector_index(b.vector).is_none()) {
            self.leave_map_view(ctx);
            return;
        }
        if !self.map_view_mode() {
            self.view_back = None;
        }
        if !self.layers.is_empty() || self.opening.is_some() || !self.pending_opens.is_empty() {
            return;
        }
        // their extent: in the first one's CRS (the others are placed on it as on a series)
        let first = &self.vectors[0].data;
        let Some(b) = data_bbox(first) else {
            return; // no geometry
        };
        self.canvas_count += 1;
        match write_canvas(b, &first.crs_wkt, self.canvas_count) {
            Ok(path) => {
                self.basemap.ui.on = self.basemap.ui.source != "none";
                self.open_output(path, ctx);
            }
            Err(e) => self.error_popup = Some(format!("could not make a map for the vector layers: {e}")),
        }
    }
}
