//! The application: its state, the dock of panels (the C++'s default layout, app.cpp dockDefaultLayout), panels
//! dragged out of the window into windows of their own (the C++'s ImGui viewports), the menu, the shortcuts and
//! the startup measurements.

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::time::Instant;

use eframe::egui_wgpu::RenderState;
use egui::{Id, Ui, ViewportBuilder, ViewportId, WidgetText};
use egui_dock::{DockArea, DockState, NodeIndex, SurfaceIndex, TabViewer};
use janus_gpu::Gpu;

use crate::crash;
use crate::display::Display;
use crate::map::MapView;
use crate::session::{Opening, Session};
use crate::theme;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Tab {
    Map,
    /// a map panel ("Map <id>")
    MapView(u32),
    Layers,
    Files,
    Display,
    TimeSeries,
    Statistics,
    Performance,
    /// while there is a transect, next to the time series
    Transect,
    /// while interpreting a vector layer, next to the statistics
    Interpretation,
    /// View > Analysis, next to the time series
    Analysis,
    /// with a layer of embeddings (or a spectrum's analysis), next to Display
    Embeddings,
    /// Validation > Validation panel, next to the statistics
    Validation,
    /// a vector layer's rows (its menu, or View > Attribute table), next to the time series (else below the map)
    Attributes,
    /// a Zeit tool (its index in the manifest), the tasks and the chips, in the dock of a tour of the guides
    /// (--shots)
    Tool(u16),
    Tasks,
    Chips,
    /// Tools > Deep learning, in the dock of a tour of the guides
    DeepLearning,
}

impl Tab {
    fn title(self) -> String {
        match self {
            Tab::MapView(id) => format!("Map {id}"),
            _ => self.name().to_string(),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Tab::Map | Tab::MapView(_) => "Map",
            Tab::Layers => "Layers",
            Tab::Files => "Files",
            Tab::Display => "Display",
            Tab::TimeSeries => "Time series",
            Tab::Statistics => "Statistics",
            Tab::Performance => "Performance",
            Tab::Transect => "Transect",
            Tab::Interpretation => "Interpretation",
            Tab::Analysis => "Analysis",
            Tab::Embeddings => "Embeddings",
            Tab::Validation => "Validation",
            Tab::Attributes => "Attribute table",
            Tab::Tool(i) => janus_zeit::manifest().tools.get(i as usize).map_or("Tool", |t| t.name.as_str()),
            Tab::Tasks => "Tasks",
            Tab::Chips => "Chips",
            Tab::DeepLearning => "Classification",
        }
    }
}

/// The C++'s default layout (app.cpp, dockDefaultLayout): Layers and Files above Display on the left (0.21; the
/// Performance panel, off by default, opens as a tab next to Display), the map in the centre, the time series and
/// the statistics below it (0.36; while a raster series is open: JanusApp::series_panels).
fn default_layout() -> DockState<Tab> {
    let mut d = DockState::new(vec![Tab::Map]);
    let s = d.main_surface_mut();
    let [map, left] = s.split_left(NodeIndex::root(), 0.21, vec![Tab::Layers, Tab::Files]);
    let [_, _] = s.split_below(left, 0.42, vec![Tab::Display]);
    let [_, bottom] = s.split_below(map, 0.64, vec![Tab::TimeSeries]);
    let [_, _] = s.split_right(bottom, 0.66, vec![Tab::Statistics]);
    d
}

/// The layout of the panels kept between sessions (the C++ keeps it in ImGui's ini): the main window's dock,
/// without the map panels (a session starts without them, as in the C++).
fn layout_path() -> std::path::PathBuf {
    crate::settings::app_data_dir().join("janus-rs-layout.json")
}

fn load_layout() -> Option<DockState<Tab>> {
    parse_layout(&std::fs::read_to_string(layout_path()).ok()?)
}

fn parse_layout(text: &str) -> Option<DockState<Tab>> {
    let mut d: DockState<Tab> = serde_json::from_str(text).ok()?;
    // a panel shown for a while kept by an older version (Performance): out, a session starts without it
    retain_tabs(&mut d, |t| !transient(t));
    // the panels always there, once (a layout from another version may lack one); the series panels may be out
    let all = [Tab::Map, Tab::Layers, Tab::Files, Tab::Display];
    all.iter().all(|t| d.find_tab(t).is_some()).then_some(d)
}

/// The panels shown for a while (a map panel, those of the menus, Performance), not kept in the layout.
fn transient(t: &Tab) -> bool {
    matches!(
        t,
        Tab::MapView(_)
            | Tab::Performance
            | Tab::Transect
            | Tab::Interpretation
            | Tab::Analysis
            | Tab::Embeddings
            | Tab::Validation
            | Tab::Attributes
            | Tab::Tool(_)
            | Tab::Tasks
            | Tab::Chips
            | Tab::DeepLearning
    )
}

/// The panels of a raster series: its chart and its statistics, in the dock while one is open.
fn series_panel(t: &Tab) -> bool {
    matches!(t, Tab::TimeSeries | Tab::Statistics)
}

/// The dock as kept: the transient panels left out.
fn layout_text(dock: &DockState<Tab>) -> Option<String> {
    serde_json::to_string(&filter_tabs(dock, |t| !transient(t))).ok()
}

/// Tabs taken out of the dock, each panel left on a tab it still has: egui_dock's own `retain_tabs` keeps a
/// panel's index of the tab in front, past its last tab once that one is out (Analysis in front of the time
/// series, kept without it: the panel came back empty).
fn retain_tabs(d: &mut DockState<Tab>, keep: impl Fn(&Tab) -> bool) {
    for (_, leaf) in d.iter_leaves_mut() {
        let a = leaf.active.0.min(leaf.tabs.len());
        let before = leaf.tabs[..a].iter().filter(|t| keep(t)).count();
        let left = leaf.tabs.iter().filter(|t| keep(t)).count();
        leaf.active = egui_dock::TabIndex(before.min(left.saturating_sub(1)));
    }
    d.retain_tabs(|t| keep(t));
}

/// A copy of the dock without some tabs (as `retain_tabs`).
fn filter_tabs(d: &DockState<Tab>, keep: impl Fn(&Tab) -> bool) -> DockState<Tab> {
    let mut d = d.clone();
    retain_tabs(&mut d, keep);
    d
}

/// The main window's dock as a text of its nodes (their splits and tabs, not their sizes on the screen nor the tab
/// in front): two docks of the same text have their panels in the same places.
fn dock_shape(d: &DockState<Tab>) -> String {
    use egui_dock::Node;
    let node = |n: &Node<Tab>| match n {
        Node::Empty => "-".to_string(),
        Node::Leaf(l) => format!("{:?}", l.tabs),
        Node::Vertical(s) => format!("V{:.4}", s.fraction),
        Node::Horizontal(s) => format!("H{:.4}", s.fraction),
    };
    let mut nodes: Vec<String> = d.main_surface().iter().map(node).collect();
    // the empty places a split left at the end of the tree's array: the same panels in the same places
    while nodes.last().is_some_and(|n| n == "-") {
        nodes.pop();
    }
    nodes.join(" ")
}

/// Where a panel was in the main window when it went to a window of its own: it goes back there.
#[derive(Clone, Debug)]
struct Home {
    /// the panels it shared a tab bar with, and its place among them
    mates: Vec<Tab>,
    index: usize,
    /// alone in its area: the panels of the area it was split from, its side of that split and the split's share
    /// of the left (top) side
    beside: Vec<Tab>,
    side: egui_dock::Split,
    fraction: f32,
}

/// The tabs of node `n` of `tree` and of the nodes under it.
fn subtree_tabs(tree: &egui_dock::Tree<Tab>, n: NodeIndex) -> Vec<Tab> {
    use egui_dock::Node;
    let (mut out, mut stack) = (Vec::new(), vec![n]);
    while let Some(n) = stack.pop() {
        if n.0 >= tree.len() {
            continue;
        }
        match &tree[n] {
            Node::Leaf(l) => out.extend(l.tabs.iter().copied()),
            Node::Horizontal(_) | Node::Vertical(_) => stack.extend([n.right(), n.left()]),
            Node::Empty => {}
        }
    }
    out
}

/// Where `tab` is in `tree` (the main window's, before it was taken out), `gone` the panels taken out with it.
fn home_of(tree: &egui_dock::Tree<Tab>, tab: Tab, gone: &[Tab]) -> Option<Home> {
    use egui_dock::{Node, Split};
    let (node, leaf) = tree.iter().enumerate().find_map(|(i, n)| match n {
        Node::Leaf(l) if l.tabs.contains(&tab) => Some((NodeIndex(i), l)),
        _ => None,
    })?;
    let mut home = Home {
        mates: leaf.tabs.iter().filter(|t| **t != tab && !gone.contains(t)).copied().collect(),
        index: leaf.tabs.iter().position(|t| *t == tab).unwrap_or(0),
        beside: Vec::new(),
        side: Split::Right,
        fraction: 0.5,
    };
    if let Some(parent) = node.parent() {
        let other = if node.is_left() { parent.right() } else { parent.left() };
        home.beside = subtree_tabs(tree, other).into_iter().filter(|t| !gone.contains(t)).collect();
        let (horizontal, fraction) = match &tree[parent] {
            Node::Horizontal(s) => (true, s.fraction),
            Node::Vertical(s) => (false, s.fraction),
            _ => (true, 0.5),
        };
        home.fraction = fraction;
        home.side = match (horizontal, node.is_left()) {
            (true, true) => Split::Left,
            (true, false) => Split::Right,
            (false, true) => Split::Above,
            (false, false) => Split::Below,
        };
    }
    Some(home)
}

/// Panel `tab` back in the main window: among the panels it shared a tab bar with, else split again from the area
/// it was split from (where they are now), else in the first area.
fn dock_back(dock: &mut DockState<Tab>, tab: Tab, home: Option<Home>) {
    use egui_dock::Node;
    if dock.find_tab(&tab).is_some() {
        return;
    }
    let main = |dock: &DockState<Tab>, t: &Tab| dock.find_tab(t).filter(|p| p.surface.is_main()).map(|p| p.node);
    if let Some(h) = home {
        if let Some(n) = h.mates.iter().find_map(|t| main(dock, t))
            && let Node::Leaf(l) = &mut dock.main_surface_mut()[n]
        {
            let at = h.index.min(l.tabs.len());
            l.tabs.insert(at, tab);
            l.active = egui_dock::TabIndex(at);
            return;
        }
        // the smallest area holding the panels it was beside
        let nodes: Vec<NodeIndex> = h.beside.iter().filter_map(|t| main(dock, t)).collect();
        if let Some(&first) = nodes.first() {
            let n = nodes.iter().fold(first, |mut a, &b| {
                let mut b = b;
                while a != b {
                    if a.0 > b.0 {
                        a = a.parent().unwrap_or(NodeIndex::root());
                    } else {
                        b = b.parent().unwrap_or(NodeIndex::root());
                    }
                }
                a
            });
            dock.main_surface_mut().split(n, h.side, h.fraction.clamp(0.05, 0.95), Node::leaf(tab));
            return;
        }
    }
    dock.push_to_first_leaf(tab);
}

/// `tab` in the dock: next to the first of `near` found in the main window, else below the map.
fn dock_near(dock: &mut DockState<Tab>, tab: Tab, near: &[Tab]) {
    if let Some(p) = near.iter().find_map(|t| dock.find_tab(t).filter(|p| p.surface.is_main())) {
        dock.set_focused_node_and_surface(p.node_path());
        dock.push_to_focused_leaf(tab);
        return;
    }
    match dock.find_tab(&Tab::Map).filter(|p| p.surface.is_main()) {
        Some(p) => {
            dock.main_surface_mut().split_below(p.node, 0.64, vec![tab]);
        }
        None => dock.push_to_first_leaf(tab),
    }
}

/// Options of the command line.
#[derive(Default, Clone)]
pub struct Options {
    pub inputs: Vec<String>,
    /// --band N: the band of each file when each file is one date (0: not given, the first)
    pub band: i32,
    /// --threads N: the processing threads of this run (None: Settings')
    pub threads: Option<usize>,
    /// --full-res off|hdd|all: the full-resolution cache of this run (None: Settings')
    pub full_res: Option<janus_session::FullResMode>,
    pub budget_mb: i64,
    pub measure_startup: bool,
    /// --crash-test panic|native: fails on purpose once the window is up (crash_ui.rs)
    pub crash_test: Option<String>,
    /// a PNG of the window once the series is ready, then exit
    pub screenshot: Option<PathBuf>,
    /// the map opened in a window of its own (to check detached panels); with --screenshot, both windows saved
    pub detach_map: bool,
    /// --settings: the Settings window open from the start (screenshots)
    pub settings_open: bool,
    /// --interface modern|classic[,THEME]: the interface (and its theme) of this run (screenshots)
    pub interface: Option<String>,
    /// the window maximized at the start (not for the tests and screenshots)
    pub maximize: bool,
    /// --profile-tour: the C++'s fixed tour of the series, timed stage by stage
    pub profile_tour: bool,
    /// the tour's timings as JSON
    pub tour_json: Option<PathBuf>,
    /// --dump-golden: the folder of the maps and statistics to compare with the C++'s
    pub dump_golden: Option<PathBuf>,
    /// --basemap: a basemap (a preset's id or an XYZ URL) shown once the series opens
    pub basemap: Option<String>,
    /// --selftest-composite: the RGB composite of a series with several bands per date against its files
    pub selftest_composite: bool,
    /// the overview's budget in bytes, for the tests (instead of budget_mb)
    pub budget_bytes: Option<i64>,
    /// --season: days of the year (start, end) of a season set once the series opens
    pub season: Option<(i32, i32)>,
    /// --layer: series added as layers once the first is open
    pub extra_layers: Vec<String>,
    /// --labels FIELD[,SIZE]: every vector layer labelled by FIELD (screenshots)
    pub labels: Option<String>,
    /// --map-view, --swipe: a map panel, the swipe, once every series is open (screenshots)
    pub map_view: bool,
    /// a validation project opened: its panel on this tab (0 Design ... 4 Report)
    pub validation_tab: Option<usize>,
    pub swipe: bool,
    /// --lens: the swipe as a lens; --minimap; --goto TEXT: Go to that place (screenshots)
    pub lens: bool,
    pub minimap: bool,
    pub goto: Option<String>,
    /// --pin, --roi: pins and an ROI once the series is open (screenshots)
    pub pins: Vec<(usize, usize)>,
    /// --pin X,Y,CLASS: pins dropped of a class (Classification > Samples)
    pub class_pins: Vec<(usize, usize, String)>,
    /// --view X,Y,S: the map centred on source pixel (X, Y) at S screen pixels per source pixel; --opacity: the
    /// active layer's (screenshots)
    pub view: Option<[f64; 3]>,
    pub opacity: Option<f32>,
    /// --blend MODE: the active layer's blend mode
    pub blend: Option<janus_gpu::Blend>,
    /// --date N: the date (or band) shown, from 1
    pub date: Option<usize>,
    pub roi: Option<[i64; 4]>,
    /// --roi with more than two corners: a polygon's vertices (x, y, ...)
    pub roi_polygon: Vec<f64>,
    /// --transect: its vertices (x, y, ...)
    pub transect: Vec<f64>,
    /// --analysis: the Analysis panel at this tab; after a comma, the tab's view (seasonal,M: its years from month
    /// M, 1 January; classes,flows)
    pub analysis: Option<usize>,
    pub analysis_view: String,
    /// --mode NAME[,OPT...]: what the map shows (similarity,shape,pin|roi: its measure and reference)
    pub mode: Option<String>,
    /// --chart K=V,...: the chart's options
    pub chart: Option<String>,
    /// --zeit TOOL: that Zeit tool fitted on the chart, its window open
    pub zeit_tool: Option<String>,
    /// --zeit-run: the --zeit tool run on the raster (its ROI if --roi, else the whole image) once the series is
    /// loaded
    pub zeit_run: bool,
    /// --zeit-param TOOL.ID=JSON|@FILE: a Zeit tool's parameter (repeatable)
    pub zeit_params: Vec<String>,
    /// --embedding-view VIEW: the embeddings' view (pca, similarity, change, direction, direction-like, classes: a
    /// class from each pin), the Embeddings panel open
    pub embedding_view: Option<String>,
    /// --stac CATALOG;COLLECTION;W,S,E,N;START;END[;CLOUD]: the Search STAC catalog window filled in and its search
    /// run (screenshots)
    pub stac: Option<String>,
    /// --stac-open: its series opened as a layer once found
    pub stac_open: bool,
    /// --stac-composite METHOD[;yearly][;mask=CLASSES]: its composite downloaded once found
    pub stac_composite: Option<String>,
    /// --expr TEXT|INDEX: the inputs opened showing an expression of their bands (or an index of the library)
    pub expr: Option<String>,
    /// --calc TEXT: the raster calculator open with this text (statements apart by ;)
    pub calc: Option<String>,
    /// --calc-run: and run once the layers are open
    pub calc_run: bool,
    /// --palette TEXT: the command palette open with TEXT typed
    pub palette: Option<String>,
    /// --window NAME,...: tool windows opened (and run, NAME-run) once the layers are open (screenshots)
    pub windows: Vec<String>,
    /// --selftest-reproject B F: F reprojected on B's grid
    pub selftest_reproject: bool,
    /// --selftest-multidim H/clim.nc: a NetCDF of two variables, its levels, opened in place
    pub selftest_multidim: bool,
    /// --selftest-ui A B [C D E]: the layers workflow on the test series
    pub selftest_ui: bool,
    /// --shots TOUR IN OUT: a guide's screenshots
    pub shots: Option<String>,
    pub shots_args: Vec<String>,
    /// --measure-vectors IN VEC...: the vector files measured over the series
    pub measure_vectors: bool,
    /// --measure-cube: the 3D cube's frames timed (cube_view.rs)
    pub measure_cube: bool,
    pub measure_vector_files: Vec<String>,
    /// --selftest-embeddings-ui DIR [OUT]
    pub selftest_embeddings_ui: bool,
    pub selftest_embeddings_out: Option<PathBuf>,
    /// --web-layer URL,LAYER[,...]: web layers added once the series is open (screenshots, web_layers.rs)
    pub web_layers: Vec<String>,
    /// --alerts SOURCE[,KEY=VALUE...]: a map of change against official alerts (screenshots, alerts_ui.rs)
    pub alerts: Vec<String>,
    /// --for-request (`janus open`, cli.rs): a window started to show a request of the inbox, so starting empty
    pub for_request: bool,
}

impl Options {
    /// A tour or a self-test drives the map: the pointer over the window is not the cursor.
    pub fn scripted(&self) -> bool {
        self.profile_tour
            || self.measure_vectors
            || self.measure_cube
            || self.selftest_embeddings_ui
            || self.dump_golden.is_some()
            || self.selftest_composite
            || self.selftest_reproject
            || self.selftest_ui
            || self.selftest_multidim
            || self.shots.is_some()
    }
}

/// The exit code of a tour or a test run in the window (main returns it once the window closed).
pub static EXIT_CODE: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

/// Times since the process started (ms), as the C++'s --measure-startup prints them.
#[derive(Default)]
pub struct Startup {
    pub gdal_ms: f64,
    pub window_ms: f64,
    pub first_frame_ms: Option<f64>,
    /// the map's pipelines, made after the first frame
    pub gpu_ms: Option<f64>,
}

/// The interface's CPU time per frame, the last few hundred frames.
#[derive(Default)]
pub struct Perf {
    ui_ms: VecDeque<f64>,
    pub last_cpu: Option<f32>,
}

impl Perf {
    fn push(&mut self, ms: f64) {
        if self.ui_ms.len() == 300 {
            self.ui_ms.pop_front();
        }
        self.ui_ms.push_back(ms);
    }

    pub fn summary(&self) -> Option<(f64, f64, f64)> {
        if self.ui_ms.is_empty() {
            return None;
        }
        let mut v: Vec<f64> = self.ui_ms.iter().copied().collect();
        v.sort_by(f64::total_cmp);
        let q = |p: f64| v[((v.len() - 1) as f64 * p) as usize];
        Some((q(0.5), q(0.95), *v.last().unwrap()))
    }
}

/// A change of the layout asked by the tests: a panel undocked, or the layout reset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutCmd {
    Scramble,
    Reset,
}

/// Where the tests find the panels: their dock nodes in the main window (None: not there), the windows of their
/// own, the Exports window's rectangle.
#[derive(Clone, Debug, Default)]
pub struct LayoutReport {
    pub display: Option<String>,
    pub layers: Option<String>,
    pub map: Option<String>,
    /// the chart and the statistics in the dock, the attribute table's node
    pub series_panels: bool,
    pub attributes: Option<String>,
    pub detached: usize,
    pub exports: Option<egui::Rect>,
}

pub struct State {
    pub opts: Options,
    t0: Instant,
    pub startup: Startup,
    pub render_state: RenderState,
    pub gpu: Option<Gpu>,
    gpu_rx: Option<std::sync::mpsc::Receiver<(Gpu, f64)>>,
    pub opening: Option<Opening>,
    /// the active layer's session (its entry in `layers` holds None)
    pub session: Option<Session>,
    /// every open series, bottom to top; the active one's state is in the members here
    pub layers: Vec<crate::layers::SeriesLayer>,
    pub active: usize,
    pub error: Option<String>,
    pub display: Display,
    /// the active layer's classes, if categorical
    pub classes: crate::classes::LayerClasses,
    pub map: MapView,
    /// the cursor's series, the pins, the ROI
    pub series: crate::series::SeriesState,
    /// the space-time transect and the one being drawn
    pub transect: crate::transect::Transect,
    pub transect_draft: crate::transect::TransectDraft,
    /// the ruler (U): distances and areas clicked on the map
    pub measure: crate::ruler::MeasureDraft,
    /// the layer properties window (properties.rs)
    pub props: crate::properties::PropsUi,
    /// the window of a vector layer's style by attribute (vector_style.rs)
    pub vstyle_ui: crate::vector_style::StyleUi,
    /// vector layers (drawn over every raster layer), the files being read, the feature under the cursor
    pub vectors: Vec<crate::vectors::VectorLayer>,
    pub vector_loads: crate::vectors::VectorLoads,
    /// --window's windows not opened yet (they wait for the layers; None: the series not ready yet)
    pub windows_pending: Option<Vec<String>>,
    /// what `janus mcp` asks this window to show
    pub inbox: crate::inbox::Inbox,
    pub next_vector_id: u32,
    pub hover_vector: Option<(usize, usize)>,
    /// the feature the map's right-click menu is on: the layer's id and the feature's index
    pub feature_menu: Option<(u32, usize)>,
    /// the Attribute table panel
    pub attr_table: crate::attributes::AttributeTableUi,
    /// the top of the drawing order (order.rs)
    pub next_z: u64,
    /// the Layers panel's groups (groups.rs) and the last group's id
    pub groups: Vec<crate::groups::LayerGroup>,
    pub next_group: u32,
    pub extract: crate::vectors::ExtractUi,
    /// the interpretation of a vector layer's features
    pub labels: crate::labels::Interpretation,
    /// files written in the background (Exports window)
    pub exports: Vec<std::sync::Arc<crate::exports::ExportJob>>,
    pub show_exports: bool,
    /// when the runs that ended did, by their status (the title bars' progress)
    pub run_ends: std::collections::HashMap<usize, Instant>,
    /// the dock to be arranged for interpreting (Validation > Interpretation layout; once, on the first
    /// interpretation of a run)
    pub(crate) want_interp_layout: bool,
    pub(crate) interp_layout_done: bool,
    /// the Chips panel is a tab of the dock (that layout), not a window
    pub(crate) chips_in_dock: bool,
    pub(crate) measure_vectors: crate::measure_vectors::MeasureVectors,
    /// the Analysis panel's state
    pub analysis: crate::analysis::AnalysisUi,
    /// the 3D cube's part of the image read at full resolution (cube_detail.rs)
    pub cube_full: crate::cube_view::Full,
    /// Analysis > Cube (cube_view.rs)
    pub cube_view: crate::cube_view::CubeView,
    /// Analysis > Terrain (terrain_view.rs)
    pub terrain_view: crate::terrain_view::TerrainView,
    /// the series and dates read the similarity's scale was taken from
    pub sim_scale_for: Option<(u64, usize)>,
    /// Analysis > Bands: a multiband series' bands over time
    pub bands: crate::bands_time::BandsUi,
    /// Analysis > Radar: the two polarizations and their ratio over time
    pub radar_time: crate::radar_time::RadarTimeUi,
    /// Analysis > Cycles: a series' wavelet scalogram
    pub cycles: crate::cycles::CyclesUi,
    /// Analysis > Atlas: every pixel's behaviour in a UMAP plane
    pub atlas: crate::atlas::AtlasUi,
    /// the Embeddings panel is shown
    pub show_embeddings: bool,
    pub(crate) embeddings_test: crate::embeddings_test::EmbeddingsTest,
    /// the validation: its design, its project, the Validation panel and the Chips window
    pub val: crate::validation::ValidationUi,
    /// Tools > Deep learning
    pub ml: crate::ml::MlUi,
    /// Tools > Time series analysis (FORCE)
    pub tsa: crate::tsa::TsaUi,
    /// Tools > Analysis-ready data (FORCE)
    pub ard: crate::ard::ArdUi,
    /// the Layers panel's filter and folded rows
    pub contents: crate::contents::ContentsUi,
    /// series to open as layers of their own, one after the other (one open at a time)
    pub pending_opens: Vec<Vec<String>>,
    /// a series split into layers, a date dragged out of it: the files opened, the series opened again or closed
    pub layer_jobs: crate::split::LayerJobs,
    /// the canvases made for vector layers alone (their files' numbers)
    pub canvas_count: u64,
    /// the map in a vector layer's CRS (canvas_layer.rs): asked for and waiting for its canvas, then what going back
    /// to the series needs
    pub view_enter: Option<crate::canvas_layer::ViewBack>,
    pub view_back: Option<crate::canvas_layer::ViewBack>,
    /// the export dialog and the animation being exported
    pub export: crate::export_map::ExportUi,
    /// the tests' layout command and the panels' places after it
    pub layout_cmd: Option<LayoutCmd>,
    pub layout_report: LayoutReport,
    pub anim: crate::animation::AnimationUi,
    /// "Export" of the cube and the terrain (cube_export.rs)
    pub cube_export: crate::cube_view::export::ExportUi,
    /// the embeddings download's choices, and the downloads under way
    pub emb_download: crate::emb_download::DownloadUi,
    pub emb_downloads: Vec<crate::emb_download::EmbDownload>,
    /// File > Search STAC catalog
    pub stac: crate::stac::StacUi,
    /// File > Climate data...
    pub climate: crate::climate::ClimateUi,
    /// Tools > Raster calculator
    pub calc: crate::calculator::CalcUi,
    /// Tools > Data preparation > Regularize series
    pub reg: crate::regularize_ui::RegUi,
    pub poly: crate::polygonize_ui::PolyUi,
    /// Tools > Classification & pattern recognition > Field delineation
    pub fields: crate::fields_ui::FieldsUi,
    pub areas: crate::areas_ui::AreaUi,
    pub warp: crate::warp_ui::WarpUi,
    pub raster: crate::rasterize_ui::RasterizeUi,
    pub zonal: crate::zonal_ui::ZonalUi,
    /// the ROI's vertices edited, the ROI saved as a vector; a line layer's profiles (roi_edit.rs, profiles_ui.rs)
    pub roi_edit: crate::roi_edit::RoiEdit,
    pub roi_save: crate::roi_edit::RoiSaveUi,
    pub profiles: crate::profiles_ui::ProfilesUi,
    pub build: crate::series_ui::BuildUi,
    pub vrt: crate::vrt_ui::VrtUi,
    pub save: crate::series_ui::SaveUi,
    pub speckle: crate::speckle_ui::SpeckleUi,
    pub harmonize: crate::harmonize_ui::HarmonizeUi,
    /// the status bar and the notices of tasks that end
    pub status: crate::status::StatusUi,
    /// the series (its `info.id`) whose bands' scales were already checked for a stack of variables
    scales_checked: Option<u64>,
    /// the command palette (Ctrl+K)
    pub palette: crate::palette::PaletteUi,
    /// Go to (Ctrl+G), saved views, the minimap
    pub nav: crate::navigation::NavUi,
    /// Paste geometry (Ctrl+V, paste_ui.rs)
    pub paste: crate::paste_ui::PasteUi,
    pub chart: crate::chart::ChartOptions,
    /// the Pixel values panel (in the chart's place while the active layer is not a series shown)
    pub values: crate::values::ValuesUi,
    /// the Provenance window, the runs whose provenance is written when they end
    pub prov: crate::provenance::ProvenanceUi,
    /// the processing history in Python and its window (history.rs)
    pub history: crate::history::HistoryUi,
    /// the project's file, whether it changed, the one being opened
    pub project: crate::project::ProjectUi,
    /// Ctrl+Z: the steps to undo and redo (undo.rs)
    pub undo: crate::undo::UndoUi,
    /// File > Open URL, the variable picker, the Display panel's variables
    pub open_ui: crate::open::OpenUi,
    /// the Files panel
    pub files: crate::files::FileBrowser,
    /// a message in a popup (an open that failed)
    pub error_popup: Option<String>,
    pub help_popup: bool,
    /// Help > About Janus; Help > Check for updates (and the check at the start)
    pub about_open: bool,
    pub update: crate::update::UpdateUi,
    /// Help > QGIS plugin... (qgis_plugin.rs)
    pub qgis: crate::qgis_plugin::QgisUi,
    /// the notice of a run that did not end normally (crash_ui.rs)
    pub crash_notice: crate::crash_ui::CrashNotice,
    /// Help > Welcome (welcome.rs)
    pub welcome: crate::welcome::WelcomeUi,
    /// Settings, kept between sessions
    pub settings: crate::settings::SettingsState,
    /// the map targets' egui textures (by slot)
    pub map_textures: std::collections::HashMap<i32, egui::TextureId>,
    /// the map panels, the next one's number, those to dock (and to close) this frame
    pub views: Vec<crate::views::ViewSetup>,
    pub next_view: u32,
    pub views_added: Vec<u32>,
    pub views_closed: Vec<u32>,
    /// the swipe (C), and its comparison when it was last turned off
    pub swipe: Option<crate::views::Swipe>,
    pub last_swipe: Option<crate::views::ViewSetup>,
    /// the Display panel's spectral index (among those the spectrum covers)
    pub spectral_index: usize,
    /// the Display panel's band selection being edited (for the cube id)
    pub band_sel: Option<(u64, janus_cube::BandSelection)>,
    pub perf: Perf,
    pub(crate) frame: u64,
    last_play: Option<Instant>,
    screenshot_asked: bool,
    /// --screenshot: when it started waiting, and the last time it said what for (after 30 s, every 30 s)
    screenshot_wait: Option<(Instant, f64)>,
    /// --roi set again once the --layer layers are open (one made active clears the ROI of the previous grid)
    cli_roi_again: bool,
    /// screenshots asked and not yet saved
    shots_pending: usize,
    pub(crate) tour: crate::tour::Tour,
    pub(crate) golden: crate::golden::Golden,
    pub basemap: crate::basemap::BasemapState,
    /// maps and features from servers (WMS, WMTS, WFS, OGC API): web_layers.rs
    pub web: crate::web_layers::WebState,
    /// official alerts against a map of change (Validation > Alerts): alerts_ui.rs
    pub alerts: crate::alerts_ui::AlertsUi,
    /// Tune on samples (a change tool's window): tune_ui.rs
    pub tune: crate::tune_ui::TuneUi,
    /// three bands of each date as RGB (series with several bands per date)
    pub composite: Option<crate::composite::BandComposite>,
    pub(crate) composite_test: crate::composite::SelfTest,
    pub(crate) reproject_test: crate::layers::ReprojectTest,
    /// Zeit's tools: their windows, the fits on the chart
    pub zeit: crate::zeit::ZeitUi,
    pub(crate) ui_test: crate::ui_test::UiTest,
    pub(crate) multidim_test: crate::open::MultidimTest,
    /// --shots: the tour of a guide
    pub(crate) shots: Option<Box<crate::shots::Shots>>,
}

/// What the menu or a key asks of the window's layout.
#[derive(Default)]
struct MenuAction {
    reset_layout: bool,
    toggle_performance: bool,
    toggle_zen_mode: bool,
    focus_layers: bool,
}

/// Formats a menu label with an optional active keybinding.
fn label_with_key(name: &str, key: &str) -> String {
    if key.is_empty() { name.to_string() } else { format!("{name} ({key})") }
}

/// A screenshot of a window, written as a PNG.
fn save_png(img: &egui::ColorImage, path: &std::path::Path) {
    let [w, h] = img.size;
    let rgba: Vec<u8> = img.pixels.iter().flat_map(|c| c.to_array()).collect();
    if let Err(e) = image::save_buffer(path, &rgba, w as u32, h as u32, image::ExtendedColorType::Rgba8) {
        eprintln!("{}: {e}", path.display());
    }
}

/// The screenshot of window `id`, if it arrived this frame.
fn screenshot_event(ui: &Ui, id: ViewportId) -> Option<std::sync::Arc<egui::ColorImage>> {
    ui.input(|i| {
        i.raw.events.iter().find_map(|e| match e {
            egui::Event::Screenshot { image, viewport_id, .. } if *viewport_id == id => Some(image.clone()),
            _ => None,
        })
    })
}

/// Panels dragged out of the main window: a window of their own each, with its own dock.
struct Detached {
    id: ViewportId,
    dock: DockState<Tab>,
    at: Option<egui::Pos2>,
}

pub struct JanusApp {
    pub(crate) dock: DockState<Tab>,
    /// the layout with the series panels, kept while they are out (no raster series open)
    series_layout: Option<DockState<Tab>>,
    /// Layout saved before entering Zen mode (map maximized).
    zen_layout: Option<DockState<Tab>>,
    /// the layout as kept, and when it was last compared with the dock
    layout_saved: String,
    layout_checked: Instant,
    windows: Vec<Detached>,
    window_count: u64,
    /// where the panels in windows of their own were in the main window (they go back there)
    homes: HashMap<Tab, Home>,
    /// Ctrl+Shift+R pressed in a window of its own: the layout reset at the next frame
    reset_from_window: bool,
    pub(crate) state: State,
}

struct Tabs<'a> {
    s: &'a mut State,
}

impl TabViewer for Tabs<'_> {
    type Tab = Tab;

    fn title(&mut self, tab: &mut Tab) -> WidgetText {
        // the chart's panel shows what the visible layers hold: a series, or the values of single maps
        if *tab == Tab::TimeSeries && !self.s.canvas_active() && !self.s.chart_shown() {
            return theme::tab_title("Pixel values".to_string());
        }
        theme::tab_title(tab.title())
    }

    fn id(&mut self, tab: &mut Tab) -> Id {
        Id::new(*tab)
    }

    fn context_menu(&mut self, _ui: &mut Ui, _tab: &mut Tab, _path: egui_dock::NodePath) {}

    fn is_closeable(&self, tab: &Tab) -> bool {
        matches!(
            tab,
            Tab::MapView(_)
                | Tab::Transect
                | Tab::Interpretation
                | Tab::Analysis
                | Tab::Embeddings
                | Tab::Validation
                | Tab::Attributes
        ) || (*tab == Tab::Chips && self.s.chips_in_dock)
    }

    fn on_close(&mut self, tab: &mut Tab) -> egui_dock::tab_viewer::OnCloseResponse {
        if let Tab::MapView(id) = tab {
            self.s.close_map_view(*id);
        }
        if *tab == Tab::Transect {
            self.s.clear_transect();
        }
        if *tab == Tab::Interpretation {
            self.s.labels.show = false;
        }
        if *tab == Tab::Analysis {
            self.s.analysis.show = false;
        }
        if *tab == Tab::Embeddings {
            self.s.show_embeddings = false;
        }
        if *tab == Tab::Validation {
            self.s.val.show = false;
        }
        if *tab == Tab::Attributes {
            self.s.attr_table.show = false;
        }
        if *tab == Tab::Chips {
            self.s.val.show_chips = false;
        }
        egui_dock::tab_viewer::OnCloseResponse::Close
    }

    fn ui(&mut self, ui: &mut Ui, tab: &mut Tab) {
        match tab {
            Tab::Map => self.s.map_ui(ui),
            Tab::MapView(id) => self.s.map_view_ui(ui, *id),
            // vector layers alone, or the map in a vector layer's CRS: no series active to chart
            Tab::TimeSeries | Tab::Transect if self.s.canvas_active() => {
                let painter = ui.painter_at(ui.max_rect());
                painter.text(
                    ui.max_rect().center(),
                    egui::Align2::CENTER_CENTER,
                    if self.s.map_view_mode() {
                        "The map is in a vector layer's CRS: go back to the series' CRS (Layers > the layer's menu) \
                         to chart its values"
                    } else {
                        "Vector layers only: open a raster series (File > Open) to chart its values"
                    },
                    crate::map::body_font(&painter),
                    crate::theme::weak_text(),
                );
            }
            // the map in a vector layer's CRS: what works on the series says why it does not
            Tab::Analysis | Tab::Embeddings | Tab::DeepLearning | Tab::Tool(_) | Tab::Statistics
                if self.s.map_view_mode() =>
            {
                self.s.view_notice_ui(ui);
            }
            Tab::TimeSeries if !self.s.chart_shown() => self.s.values_ui(ui),
            Tab::TimeSeries => self.s.series_ui(ui),
            Tab::Transect => {
                let seen = crate::figure::mark(ui, crate::figure_ui::Source::Transect.key());
                self.s.transect_ui(ui);
                seen.end(ui);
            }
            Tab::Analysis => self.s.analysis_ui(ui),
            Tab::Embeddings => {
                egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| self.s.embeddings_ui(ui));
            }
            Tab::Interpretation | Tab::Validation | Tab::Tool(_) | Tab::Tasks | Tab::DeepLearning => {
                let t = *tab;
                let mut area = egui::ScrollArea::vertical().auto_shrink(false);
                if let Some(y) = self.s.shots_scroll(t) {
                    area = area.vertical_scroll_offset(y);
                }
                let o = area.show(ui, |ui| match t {
                    Tab::Interpretation => self.s.interpretation_ui(ui),
                    Tab::Validation => self.s.validation_ui(ui),
                    Tab::Tasks => self.s.tasks_ui(ui),
                    Tab::DeepLearning => self.s.ml_ui(ui),
                    Tab::Tool(i) => {
                        if let Some(tool) = janus_zeit::manifest().tools.get(i as usize) {
                            self.s.tool_window(ui, tool);
                        }
                    }
                    _ => {}
                });
                // where the content ends (a tour's screenshot of the panel goes no lower), and how far it scrolls
                self.s.shots_content(
                    t,
                    o.inner_rect.min.y + o.content_size.y,
                    (o.content_size.y - o.inner_rect.height()).max(0.0),
                );
            }
            Tab::Chips => self.s.chips_ui(ui),
            Tab::Attributes => self.s.attribute_table_ui(ui),
            _ => {
                egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| match tab {
                    Tab::Layers => self.s.contents_ui(ui),
                    Tab::Display => self.s.display_ui(ui),
                    Tab::Files => self.s.files_ui(ui),
                    Tab::Statistics => self.s.statistics_ui(ui),
                    Tab::Performance => {
                        self.s.performance_ui(ui);
                        self.s.cache_perf_ui(ui);
                        self.s.basemap_perf_ui(ui);
                        self.s.performance_end_ui(ui);
                    }
                    _ => {}
                });
            }
        }
    }
}

impl JanusApp {
    pub fn new(cc: &eframe::CreationContext<'_>, opts: Options, t0: Instant, gdal_ms: f64) -> Self {
        let window_ms = t0.elapsed().as_secs_f64() * 1000.0;
        // the settings kept (the C++'s the first time): the theme and the font before the first frame
        // the screenshots of the guides in the default settings: the user's are neither read nor written
        let (mut settings, bm) = if opts.shots.is_some() { Default::default() } else { crate::settings::load() };
        if let Some(spec) = &opts.interface {
            settings.set_interface(spec);
        }
        settings.minimap |= opts.minimap;
        theme::load_fonts(&cc.egui_ctx);
        theme::apply(&cc.egui_ctx, settings.look(), settings.panel_opacity, settings.font_size);
        // the line of downloads: how many transfer at once, the interface woken when it moves
        crate::downloads::set_context(&cc.egui_ctx);
        crate::downloads::set_at_once(settings.downloads_at_once);
        let no_save = opts.scripted() || opts.screenshot.is_some() || opts.measure_startup;
        // what a crash report says of this run: the threads, the GPU; and, in a window of its own, the notice of the
        // last run that did not end (and this run's marker)
        crash::set_threads(match opts.threads.unwrap_or(settings.threads) {
            0 => janus_session::default_processing_threads(),
            n => n,
        });
        crash::log(&format!("Janus {} started", env!("CARGO_PKG_VERSION")));
        let crash_notice = if no_save { Default::default() } else { crate::crash_ui::CrashNotice::at_start() };
        let favorites = settings.favorites.clone();
        let render_state = cc.wgpu_render_state.clone().expect("Janus draws with wgpu");
        let adapter = render_state.adapter.get_info();
        crash::set_gpu(format!("{} {}", adapter.name, adapter.driver_info).trim(), &format!("{:?}", adapter.backend));
        // vector files (and validation projects) among the inputs become layers once the app is made
        // a project file among them is opened at the first frame (project.rs)
        let startup_project = opts.inputs.iter().find(|p| crate::project::is_project_file(p)).map(PathBuf::from);
        let (vector_inputs, rasters): (Vec<String>, Vec<String>) = opts
            .inputs
            .iter()
            .filter(|p| !crate::project::is_project_file(p))
            .cloned()
            .partition(|p| janus_geo::vectors::is_vector_path(p) && !std::path::Path::new(p).is_dir());
        let mut sel = janus_cube::BandSelection { band: opts.band.max(1), ..Default::default() };
        if let Some(e) = &opts.expr {
            // an index of the library by its name, else a text
            let name = janus_cube::calc::indices::find(e.trim()).map_or(String::new(), |i| i.name.clone());
            // not `chosen`: the quality band is still found by its name
            sel.expr = janus_cube::calc::ExprId::intern(&name, e.trim());
        }
        // (the files given on the command line count as opened by the user)
        let opening = (!rasters.is_empty()).then(|| {
            let mut o = Opening::start_with(rasters, false, sel, &cc.egui_ctx);
            o.recent = true;
            o
        });
        let detach = opts.detach_map;
        let scripted = opts.scripted() || opts.screenshot.is_some() || opts.measure_startup;
        let mut app = JanusApp {
            // the tests and screenshots in the C++'s default layout
            dock: if scripted { default_layout() } else { load_layout().unwrap_or_else(default_layout) },
            series_layout: None,
            zen_layout: None,
            layout_saved: String::new(),
            layout_checked: Instant::now(),
            windows: Vec::new(),
            homes: HashMap::new(),
            window_count: 0,
            reset_from_window: false,
            state: State {
                opts,
                t0,
                startup: Startup { gdal_ms, window_ms, ..Default::default() },
                render_state,
                gpu: None,
                gpu_rx: None,
                opening,
                session: None,
                layers: Vec::new(),
                active: 0,
                error: None,
                display: Display::default(),
                classes: Default::default(),
                map: MapView::default(),
                series: Default::default(),
                transect: Default::default(),
                transect_draft: Default::default(),
                measure: Default::default(),
                props: Default::default(),
                vstyle_ui: Default::default(),
                vectors: Vec::new(),
                vector_loads: Default::default(),
                windows_pending: None,
                inbox: Default::default(),
                next_vector_id: 1,
                hover_vector: None,
                feature_menu: None,
                attr_table: Default::default(),
                next_z: 0,
                groups: Vec::new(),
                next_group: 0,
                extract: Default::default(),
                labels: Default::default(),
                exports: Vec::new(),
                show_exports: false,
                run_ends: Default::default(),
                want_interp_layout: false,
                interp_layout_done: false,
                chips_in_dock: false,
                measure_vectors: Default::default(),
                // on from the start, a tab next to the time series
                analysis: crate::analysis::AnalysisUi::shown(),
                cube_full: Default::default(),
                cube_view: Default::default(),
                terrain_view: Default::default(),
                sim_scale_for: None,
                bands: Default::default(),
                radar_time: Default::default(),
                cycles: Default::default(),
                atlas: Default::default(),
                show_embeddings: false,
                embeddings_test: Default::default(),
                emb_download: Default::default(),
                emb_downloads: Vec::new(),
                stac: crate::stac::StacUi::from_settings(&settings),
                climate: Default::default(),
                calc: Default::default(),
                reg: Default::default(),
                poly: Default::default(),
                fields: Default::default(),
                areas: Default::default(),
                warp: Default::default(),
                raster: Default::default(),
                zonal: Default::default(),
                roi_edit: Default::default(),
                roi_save: Default::default(),
                profiles: Default::default(),
                build: Default::default(),
                vrt: Default::default(),
                save: Default::default(),
                speckle: Default::default(),
                harmonize: Default::default(),
                status: Default::default(),
                scales_checked: None,
                palette: Default::default(),
                nav: Default::default(),
                paste: Default::default(),
                val: Default::default(),
                ml: Default::default(),
                tsa: Default::default(),
                ard: Default::default(),
                contents: Default::default(),
                pending_opens: Vec::new(),
                layer_jobs: Default::default(),
                canvas_count: 0,
                view_enter: None,
                view_back: None,
                export: Default::default(),
                layout_cmd: None,
                layout_report: Default::default(),
                anim: Default::default(),
                cube_export: Default::default(),
                chart: Default::default(),
                values: Default::default(),
                prov: Default::default(),
                history: Default::default(),
                project: crate::project::ProjectUi::starting(startup_project),
                undo: Default::default(),
                band_sel: None,
                spectral_index: 0,
                map_textures: Default::default(),
                views: Vec::new(),
                next_view: 2,
                views_added: Vec::new(),
                views_closed: Vec::new(),
                swipe: None,
                last_swipe: None,
                open_ui: Default::default(),
                files: crate::files::FileBrowser::new(favorites),
                error_popup: None,
                help_popup: false,
                about_open: false,
                update: Default::default(),
                qgis: Default::default(),
                crash_notice,
                welcome: Default::default(),
                settings: crate::settings::SettingsState::new(settings, no_save),
                perf: Perf::default(),
                frame: 0,
                last_play: None,
                screenshot_asked: false,
                screenshot_wait: None,
                cli_roi_again: false,
                shots_pending: 0,
                tour: Default::default(),
                golden: Default::default(),
                basemap: Default::default(),
                web: Default::default(),
                alerts: Default::default(),
                tune: Default::default(),
                composite: None,
                composite_test: Default::default(),
                reproject_test: Default::default(),
                zeit: Default::default(),
                ui_test: Default::default(),
                multidim_test: Default::default(),
                shots: None,
            },
        };
        if app.state.opts.shots.is_none()
            && !app.state.settings.s.cdse_access_key.trim().is_empty()
            && !app.state.settings.s.cdse_secret_key.trim().is_empty()
        {
            let _ = janus_cube::stac::configure_cdse_s3(
                Some(&app.state.settings.s.cdse_access_key),
                Some(&app.state.settings.s.cdse_secret_key),
            );
        }
        if let Some(tour) = &app.state.opts.shots {
            app.state.shots = Some(Box::new(crate::shots::Shots::new(tour, &app.state.opts.shots_args)));
            if tour == "layout" {
                cc.egui_ctx.add_plugin(crate::layout_audit::LayoutAudit);
            }
        }
        if !vector_inputs.is_empty() {
            app.state.add_vector_files_recent(vector_inputs, &cc.egui_ctx);
        }
        // the basemap's setting (not whether it is shown: each session starts without it)
        let ui = &mut app.state.basemap.ui;
        ui.source = bm.source.unwrap_or(ui.source.clone());
        ui.opacity = bm.opacity.unwrap_or(ui.opacity);
        ui.url = bm.url.unwrap_or_default();
        ui.max_zoom = bm.max_zoom.unwrap_or(ui.max_zoom);
        ui.tile_size = bm.tile_size.unwrap_or(ui.tile_size);
        ui.attribution = bm.attribution.unwrap_or_default();
        crate::panels::set_inline_windows(
            &cc.egui_ctx,
            app.state.opts.shots.is_some() || app.state.opts.screenshot.is_some(),
        );
        crate::panels::set_window_icon(&cc.egui_ctx, crate::window_icon());
        if detach {
            app.detach_tab(Tab::Map);
        }
        app.state.settings.show |= app.state.opts.settings_open;
        if let Some(spec) = app.state.opts.stac.clone()
            && let Err(e) = app.state.stac.apply_option(&spec)
        {
            eprintln!("--stac: {e}");
        }
        app.state.stac.open_after = app.state.opts.stac_open;
        if let Some(spec) = app.state.opts.stac_composite.clone()
            && let Err(e) = app.state.stac.apply_composite_option(&spec)
        {
            eprintln!("--stac-composite: {e}");
        }
        // a test, a tour or a screenshot: a history of its own, not the user's
        if app.state.opts.scripted() || app.state.opts.screenshot.is_some() {
            let f = std::env::temp_dir().join(format!("janus-history-{}.jsonl", std::process::id()));
            let _ = std::fs::remove_file(&f);
            app.state.history.path = Some(f);
        }
        if let Some(text) = app.state.opts.palette.clone() {
            app.state.toggle_palette();
            app.state.palette.set_query(&text);
        }
        if let Some(text) = app.state.opts.calc.clone() {
            app.state.calc.text = text;
            app.state.calc.show = true;
            app.state.calc.run_pending = app.state.opts.calc_run;
        }
        app
    }

    /// The series panels (the chart and the statistics) in the dock while a raster series is open, out otherwise
    /// (nothing open, or vector layers alone): the layout with them kept meanwhile and given back as it was if
    /// nothing else moved, else the chart below the map (with the panels there) and the statistics at its right.
    fn series_panels(&mut self) {
        // a tour of the guides lays its panels out itself
        if self.state.shots.is_some() {
            return;
        }
        let want = self.state.layers.iter().any(|l| !l.canvas);
        let there = |app: &JanusApp, t: Tab| {
            app.dock.find_tab(&t).is_some() || app.windows.iter().any(|w| w.dock.find_tab(&t).is_some())
        };
        let (chart, stats) = (there(self, Tab::TimeSeries), there(self, Tab::Statistics));
        if !want {
            if chart || stats {
                if self.dock.find_tab(&Tab::TimeSeries).is_some() {
                    self.series_layout = Some(filter_tabs(&self.dock, |t| !transient(t)));
                }
                retain_tabs(&mut self.dock, |t| !series_panel(t));
                for w in &mut self.windows {
                    retain_tabs(&mut w.dock, |t| !series_panel(t));
                }
            }
            return;
        }
        if chart && stats {
            return;
        }
        if !chart
            && !stats
            && let Some(mut l) = self.series_layout.take()
            && dock_shape(&l.filter_tabs(|t| !series_panel(t))) == dock_shape(&self.dock)
        {
            // as they were, with the tabs in front that are now
            let front: std::collections::HashMap<Vec<Tab>, egui_dock::TabIndex> = self
                .dock
                .main_surface()
                .iter()
                .filter_map(|n| n.get_leaf())
                .map(|l| (l.tabs.clone(), l.active))
                .collect();
            for leaf in l.main_surface_mut().iter_mut().filter_map(|n| n.get_leaf_mut()) {
                if let Some(&a) = front.get(&leaf.tabs) {
                    leaf.active = a;
                }
            }
            self.dock = l;
        }
        let main = |d: &DockState<Tab>, t: Tab| d.find_tab(&t).filter(|p| p.surface.is_main());
        if !there(self, Tab::TimeSeries) {
            dock_near(&mut self.dock, Tab::TimeSeries, &[Tab::Attributes, Tab::Transect, Tab::Analysis]);
        }
        if !there(self, Tab::Statistics) {
            let near = [Tab::Interpretation, Tab::Validation];
            match main(&self.dock, Tab::TimeSeries) {
                Some(p) if near.iter().all(|&t| main(&self.dock, t).is_none()) => {
                    self.dock.main_surface_mut().split_right(p.node, 0.66, vec![Tab::Statistics]);
                }
                _ => dock_near(&mut self.dock, Tab::Statistics, &near),
            }
        }
    }

    /// The dock arranged for interpreting: the Interpretation panel in a column on the right (about 340 points),
    /// the Chips and the map side by side in the middle (60% and 40%), the time series under them, Layers, Files
    /// and Display on the left as ever.
    fn interpretation_layout(&mut self, ctx: &egui::Context) {
        let st = &mut self.state;
        st.labels.show = true;
        st.val.show_chips = true;
        st.chips_in_dock = true;
        let left = 0.17;
        let centre = (ctx.content_rect().width() * (1.0 - left)).max(700.0);
        let column = (1.0 - 340.0 / centre).clamp(0.5, 0.9);
        let mut right = vec![Tab::Interpretation];
        if st.val.show {
            right.push(Tab::Validation);
        }
        let mut d = DockState::new(vec![Tab::Map]);
        let s = d.main_surface_mut();
        let [mid, left_node] = s.split_left(NodeIndex::root(), left, vec![Tab::Layers, Tab::Files]);
        let [_, _] = s.split_below(left_node, 0.42, vec![Tab::Display]);
        let [mid, _] = s.split_right(mid, column, right);
        let [top, bottom] = s.split_below(mid, 0.64, vec![Tab::TimeSeries]);
        let [_, _] = s.split_right(bottom, 0.66, vec![Tab::Statistics]);
        let [_, _] = s.split_left(top, 0.6, vec![Tab::Chips]);
        self.dock = d;
        self.series_layout = None;
        self.homes.clear();
    }

    /// The layout to keep: with the series panels where they would come back.
    fn kept_layout(&self) -> &DockState<Tab> {
        let without = |d: &DockState<Tab>| dock_shape(&d.filter_tabs(|t| !series_panel(t) && !transient(t)));
        match &self.series_layout {
            Some(l) if self.dock.find_tab(&Tab::TimeSeries).is_none() && without(l) == without(&self.dock) => l,
            _ => &self.dock,
        }
    }

    /// A panel of the main window in a window of its own (--detach-map from the start; the cube's "Own window").
    fn detach_tab(&mut self, tab: Tab) {
        if let Some(path) = self.dock.find_tab(&tab).filter(|p| p.surface.is_main()) {
            if let Some(h) = home_of(self.dock.main_surface(), tab, &[]) {
                self.homes.insert(tab, h);
            }
            self.dock.remove_tab(path);
            self.window_count += 1;
            let id = ViewportId::from_hash_of(("janus window", self.window_count));
            self.windows.push(Detached { id, dock: DockState::new(vec![tab]), at: None });
        }
    }

    /// A "+" after the main map's tabs: another map panel, as Ctrl+T (egui_dock's add buttons would put one on
    /// every panel's tabs). Placed by the last tab's rect, read back by egui_dock's id for it; none when the tab bar
    /// has no room left for it.
    fn new_view_button(&mut self, ui: &mut Ui) {
        let Some(p) = self.dock.find_tab(&Tab::Map).filter(|p| p.surface.is_main()) else { return };
        let egui_dock::Node::Leaf(leaf) = &self.dock[p.surface][p.node] else { return };
        if leaf.tab_bar_hidden || leaf.collapsed || leaf.tabs.is_empty() {
            return;
        }
        let id =
            Id::new("main dock").with((p.surface, "surface")).with((p.node, "node")).with((leaf.tabs.len() - 1, "tab"));
        let Some(last) = ui.ctx().read_response(id) else { return };
        let h = last.rect.height();
        let rect = egui::Rect::from_min_size(egui::pos2(last.rect.right() + 2.0, last.rect.top()), egui::vec2(h, h));
        if rect.right() > leaf.rect.right() {
            return;
        }
        let has = self.state.session.is_some();
        let size = crate::fit::scaled(ui, 16.0);
        let r = ui
            .add_enabled_ui(has, |ui| ui.put(rect, egui::Button::new(egui::RichText::new("+").size(size)).frame(false)))
            .inner
            .on_hover_text("New map panel (Ctrl+T): another layer, or the same series at another date, side by side")
            .on_disabled_hover_text("New map panel (Ctrl+T), once a layer is open");
        if r.clicked() {
            self.state.new_map_view();
            ui.ctx().request_repaint();
        }
    }
}

impl State {
    /// Opens a series in the background; `add` keeps the open ones and adds it as a new layer. One open at a time.
    pub fn open_inputs(&mut self, inputs: Vec<String>, add: bool, ctx: &egui::Context) {
        crash::log(&format!("open {}", inputs.join(", ")));
        // a project file opens the project (and only it)
        if let Some(p) = inputs.iter().find(|p| crate::project::is_project_file(p)) {
            self.open_project(std::path::Path::new(p), ctx);
            return;
        }
        // vector files become vector layers
        let inputs = self.take_vector_inputs(inputs, ctx);
        if inputs.is_empty() || self.opening.is_some() {
            return;
        }
        self.error = None;
        let mut o = Opening::start(inputs, add && !self.layers.is_empty(), ctx);
        o.recent = true;
        self.opening = Some(o);
    }

    /// Opens what a tool made (its output, a map of the canvas) as a new layer, as `open_inputs` does, but not kept in
    /// File > Open recent.
    pub(crate) fn open_output(&mut self, path: String, ctx: &egui::Context) {
        let before = self.opening.is_some();
        self.open_inputs(vec![path], true, ctx);
        if !before && let Some(o) = self.opening.as_mut() {
            o.recent = false;
        }
    }

    /// Once the overview is complete, a one-file series of bands of very different scales (and no choice made by the
    /// user) is opened again as a stack of variables, each band with its own stretch. Runs once per series.
    fn check_band_scales(&mut self, ctx: &egui::Context) {
        if self.opening.is_some() {
            return;
        }
        let Some(s) = &self.session else { return };
        let info = &s.info;
        if self.scales_checked == Some(info.id) || info.sel.stack.is_some() || !s.s.overview.complete() {
            return;
        }
        let one_file = info.layers.iter().all(|l| l.path == info.layers[0].path);
        if info.t() < 2
            || !one_file
            || info.spectral
            || info.time_is_date
            || info.multidim
            || info.bands_per_date > 1
            || info.stack
        {
            return;
        }
        self.scales_checked = Some(info.id);
        let ov = &s.s.overview;
        let per_band: Vec<Vec<f32>> = (0..ov.t)
            .map(|t| {
                let d = ov.layer(t).unwrap_or(&[]);
                let step = (d.len() / crate::display::SCALE_SAMPLE).max(1);
                d.iter().step_by(step).copied().filter(|v| !v.is_nan()).collect()
            })
            .collect();
        if crate::display::bands_need_own_ranges(&per_band) {
            let sel = janus_cube::BandSelection { stack: Some(true), ..info.sel };
            let i = self.active;
            self.notify(
                "Stack of variables",
                "Bands of different scales: opened as a stack of variables (each band its own stretch); turn off \
                 A stack of variables in Display to read them as a series.",
                false,
            );
            self.reopen_layer(i, sel, ctx);
        }
    }

    /// Layer i's files again with another band selection, in place (finish_open replaces its session).
    pub fn reopen_layer(&mut self, i: usize, sel: janus_cube::BandSelection, ctx: &egui::Context) {
        let Some(inputs) = self.layers.get(i).map(|l| l.inputs.clone()) else { return };
        self.reopen_layer_inputs(i, inputs, sel, ctx);
    }

    /// --window: the tool windows asked for, once what they need is open (the series, a vector layer).
    pub(crate) fn apply_windows(&mut self, ctx: &egui::Context) {
        if self.windows_pending.as_ref().is_none_or(Vec::is_empty)
            || self.opening.is_some()
            || !self.vector_loads.is_empty()
        {
            return;
        }
        let Some(id) = self.session.as_ref().map(|s| s.info.id) else { return };
        // a map of classes: its classes' names and colours found first (the areas' chart takes them)
        if self.session.as_ref().is_some_and(|s| s.info.file_categorical) && self.classes.list.is_empty() {
            return;
        }
        let mut later = Vec::new();
        for w in self.windows_pending.take().unwrap_or_default() {
            let (name, run) = match w.strip_suffix("-run") {
                Some(n) => (n, true),
                None => (w.as_str(), false),
            };
            let vector = self.vectors.first().map(|v| v.id);
            match name {
                "regularize" => {
                    self.reg.show = true;
                    if run {
                        self.regularize_run(ctx);
                    }
                }
                "qgis" => self.qgis.show(),
                "speckle" => {
                    self.speckle.show = true;
                    if run {
                        self.speckle_run(ctx);
                    }
                }
                "harmonize" => {
                    self.harmonize.show = true;
                    if run {
                        self.harmonize_run(ctx);
                    }
                }
                "warp" => {
                    self.warp.show = true;
                    if run {
                        self.warp_run(ctx);
                    }
                }
                "build" => self.build.show = true,
                "vrt" => {
                    // with the active layer's files
                    let files = self.layers.get(self.active).map(|l| l.inputs.clone()).unwrap_or_default();
                    self.vrt_start(files);
                }
                "classification" => {
                    // the Random Forest on the pins, its samples' tab
                    (self.ml.open, self.ml.source, self.ml.arch, self.ml.tab) = (true, 3, crate::ml::FOREST, 0);
                }
                "tsa" => {
                    // the chain's defaults (Interpolate, Temporal metrics, Fold) on the whole image
                    (self.tsa.open, self.tsa.scope, self.tsa.tab) = (true, 0, if run { 2 } else { 1 });
                    if run {
                        self.tsa_run(ctx);
                    }
                }
                "ard" => {
                    // the chain's defaults (NBAR and the spectral adjustment) on the whole image
                    (self.ard.open, self.ard.scope, self.ard.tab) = (true, 0, if run { 2 } else { 1 });
                    if run {
                        self.ard_run(ctx);
                    }
                }
                "classification-twdtw" => {
                    // TWDTW on the pins: its patterns, settings and estimate
                    (self.ml.open, self.ml.source, self.ml.kind, self.ml.tab) =
                        (true, 3, crate::methods::Kind::Twdtw, 1);
                }
                "save" => self.save.show = true,
                "fields" => {
                    // the whole image (a small test series), the season found in it
                    (self.fields.show, self.fields.scope) = (true, 0);
                    if run {
                        let _ = self.fields_run(ctx);
                    }
                }
                "fields-train" => {
                    // the model fine-tuned on the first vector layer's polygons inside the ROI (2 epochs: a test)
                    self.fields.show = true;
                    if let Some(v) = vector {
                        self.fields.train_vector = v;
                    }
                    if run {
                        self.fields.train_epochs = 2;
                        let _ = self.fields_train_run(ctx);
                    }
                }
                "polygonize" => {
                    self.open_polygonize(crate::contents::Sel::Series(id));
                    if run {
                        let _ = self.polygonize_start(ctx);
                    }
                }
                "rasterize" if vector.is_some() => {
                    self.open_rasterize(vector.unwrap_or_default());
                    if run {
                        self.rasterize_run(ctx);
                    }
                }
                "profiles" if vector.is_some() => {
                    self.open_profiles(vector.unwrap_or_default());
                    if run {
                        self.profiles_run(ctx);
                    }
                }
                "roi-save" => self.open_roi_save(),
                "roi-edit" => self.set_roi_edit(true),
                "zonal" if vector.is_some() => {
                    self.open_zonal(vector.unwrap_or_default());
                    self.zonal.kind = self.zonal_guess();
                    if run {
                        self.zonal_run(ctx);
                    }
                }
                "areas" => {
                    self.open_areas(None);
                    if run {
                        self.areas_run(ctx);
                    }
                }
                "classification-forest" => {
                    // the Random Forest on the pins, the maps of runs on the series (a --zeit-run's: waited for)
                    // beside it as further predictors
                    let extra: Vec<janus_ml::extra::Extra> = self
                        .zeit
                        .results
                        .iter()
                        .filter(|r| r.cube == id && !r.preview && !r.path.is_empty())
                        .map(|r| janus_ml::extra::Extra { path: r.path.clone(), band: 1, name: r.name.clone() })
                        .collect();
                    let running =
                        self.zeit.jobs.iter().any(|j| j.status.lock().unwrap().state == crate::zeit::JobState::Running);
                    if running || extra.is_empty() && self.opts.zeit_run {
                        later.push(w.clone());
                        continue;
                    }
                    (self.ml.open, self.ml.source, self.ml.arch, self.ml.tab) = (true, 3, crate::ml::FOREST, 1);
                    self.ml.forest = janus_ml::forest::ForestHyper { trees: 60, extra, ..Default::default() };
                    if run {
                        self.ml_train_now(ctx);
                    }
                }
                other => eprintln!("--window: no window {other} (or no vector layer for it)"),
            }
        }
        self.windows_pending = Some(later);
    }

    /// --window's windows open, their runs done and what they made opened.
    pub(crate) fn windows_settled(&self) -> bool {
        self.opts.windows.is_empty()
            || self.windows_pending.as_ref().is_some_and(Vec::is_empty)
                && self.zeit.jobs.iter().all(|j| j.status.lock().unwrap().state != crate::zeit::JobState::Running)
                && self.emb_downloads.iter().all(|d| d.opened || d.ended.is_some())
                && !self.qgis.checking()
                && !self.polygonize_pending()
                && !self.fields_pending()
                && !self.fields_training()
                && !self.ml.training()
                && self.opening.is_none()
                && self.vector_loads.is_empty()
    }

    /// Layer i opened again from `inputs` (another variable of its file) with `sel`, in place.
    pub fn reopen_layer_inputs(
        &mut self,
        i: usize,
        inputs: Vec<String>,
        sel: janus_cube::BandSelection,
        ctx: &egui::Context,
    ) {
        if self.opening.is_some() || i >= self.layers.len() {
            return;
        }
        let mut o = Opening::start_with(inputs, true, sel, ctx);
        o.replace = Some(i);
        self.opening = Some(o);
    }

    /// The settings of a series opened now: the overview's memory (Settings, or --budget for this run), the
    /// processing threads, the full-resolution cache, the disk cache budget.
    pub(crate) fn session_settings(&self) -> janus_session::SessionSettings {
        let max_tex = self.render_state.device.limits().max_texture_dimension_2d as usize;
        let s = &self.settings.s;
        let mb = if self.opts.budget_mb > 0 { self.opts.budget_mb } else { i64::from(s.overview_budget_mb) };
        janus_session::SessionSettings {
            overview_budget_bytes: self.opts.budget_bytes.unwrap_or(mb << 20),
            max_texture: max_tex.min(16384),
            threads: self.opts.threads.unwrap_or(s.threads),
            full_res: self.opts.full_res.unwrap_or(s.full_res),
            cache_budget: s.cache_budget_gb << 30,
            ..Default::default()
        }
    }

    /// The settings of a series of `t` dates opened now as a layer (`replacing` layer i): the overview's memory is
    /// for every layer, shared by their dates, those open and those waiting to open (files opened as layers of their
    /// own), at least 16 MB a date. Each layer took the whole budget: 41 maps of a date each opened as layers took
    /// 41 times the memory of the same files opened as one series.
    pub(crate) fn layer_session_settings(&self, t: usize, replacing: Option<usize>) -> janus_session::SessionSettings {
        let mut s = self.session_settings();
        let open: usize = (0..self.layers.len())
            .filter(|&k| Some(k) != replacing)
            .filter_map(|k| self.layer_session(k))
            .map(|l| l.info.t())
            .sum();
        // a layer waiting: a date a file (a stack's bands are not known yet)
        let waiting: usize = self.pending_opens.iter().map(|p| p.len().max(1)).sum::<usize>()
            + self.opts.extra_layers.len()
            + self.layer_jobs.waiting_opens();
        let t = t.max(1);
        let total = s.overview_budget_bytes;
        let share = (total as f64 * t as f64 / (open + waiting + t) as f64) as i64;
        s.overview_budget_bytes = share.max((16 << 20) * t as i64).min(total);
        s
    }

    /// The series opened: a new layer, made active (the others closed unless it is added).
    fn finish_open(&mut self, info: janus_cube::CubeInfo, o: Opening, ctx: &egui::Context) {
        if let Some(i) = o.replace.filter(|&i| i < self.layers.len()) {
            if o.inputs != self.layers[i].inputs {
                // another variable of the same file: named after it
                self.layers[i].name.clear();
                let name = self.layer_name(&info, &o.inputs);
                let l = &mut self.layers[i];
                l.inputs = o.inputs.clone();
                l.name = name;
            }
            let id = info.id;
            self.replace_layer_session(i, info, &o, ctx);
            self.after_open(id, o.after);
            return;
        }
        if !o.add {
            self.close_all(ctx);
            // a new series starts without the basemap until ticked
            self.basemap.ui.on = false;
        }
        let settings = self.layer_session_settings(info.t(), None);
        let s = Session::new(info, &o, &settings, ctx);
        let n = s.info.t();
        let mut disp = Display { rgb: [0, n / 2, n - 1], ..Default::default() };
        // a spectrum opens in true colour (if it covers the visible), at the near infrared
        if s.info.spectral {
            if let Some(rgb) = janus_cube::spectral::composite_layers(&s.info, &janus_cube::spectral::COMPOSITES[0]) {
                disp.rgb = rgb;
                disp.mode = janus_gpu::Mode::Rgb;
            }
            disp.t = s.info.nearest_layer(860.0);
        }
        // a new layer starts at the date (or wavelength) nearest to the one shown
        if let Some(a) = &self.session
            && crate::layers::matchable_axis(&a.info, &s.info)
        {
            disp.t = s.info.nearest_layer(a.info.layers[self.display.t].time);
        }
        let canvas = crate::canvas_layer::is_canvas(&o.inputs);
        let name = if canvas {
            "Map (vector layers)".to_string()
        } else {
            o.name.clone().unwrap_or_else(|| self.layer_name(&s.info, &o.inputs))
        };
        let emb = crate::embeddings::EmbeddingLayer::new(&s.info);
        let z = if canvas { 0 } else { self.take_z() };
        self.layers.push(crate::layers::SeriesLayer {
            session: Some(s),
            inputs: o.inputs,
            name,
            visible: true,
            opacity: 1.0,
            blend: Default::default(),
            disp,
            classes: Default::default(),
            composite: None,
            place: Default::default(),
            series: Default::default(),
            emb,
            canvas,
            z,
        });
        let new_id = self.layers.last().and_then(|l| l.session.as_ref()).map(|s| s.info.id).filter(|_| !canvas);
        // over the other series, under the vector layers above them
        self.place_new_series();
        // the panel comes up with the first layer of embeddings
        if self.layers.last().and_then(|l| l.emb.as_ref()).is_some_and(|e| !e.spectral) {
            self.show_embeddings = true;
        }
        // the folder of the files (of a NetCDF variable's file) in the Files panel
        if !self.layers.last().is_some_and(|l| l.session.as_ref().is_some_and(|s| s.info.remote)) {
            let l = self.layers.last().unwrap();
            let one = if l.inputs.len() == 1 {
                l.inputs[0].clone()
            } else {
                l.session.as_ref().unwrap().info.first_path.clone()
            };
            let where_ = janus_cube::dataset_file(&one);
            self.files.add_recent(where_);
            if self.settings.s.reveal_opened {
                self.files.reveal(where_);
            }
        }
        // the first series (the canvas of vector layers alone does not count): the map fitted to it
        let first = self.layers.iter().filter(|l| !l.canvas).count() == usize::from(!canvas);
        if first {
            self.map.fit();
            self.map.touched = false;
        }
        self.display.playing = false;
        self.set_active(self.layers.len() - 1, ctx);
        // a series opened over vector layers alone: the map stands on it, the canvas goes
        if !canvas && let Some(c) = self.canvas_index() {
            self.remove_layer(c, ctx);
            self.view_back = None; // (the map's own CRS again: nothing to go back to)
        }
        // the canvas of a vector layer's CRS asked for: the map stands on it, over the series still open
        if canvas && self.view_enter.is_some() {
            self.enter_map_view();
        }
        // a series a Zeit run wrote joins under the one studied, which stays active
        if let Some(k) = self.zeit.keep_active.take().filter(|&k| k < self.layers.len()) {
            self.set_active(k, ctx);
        }
        if std::mem::take(&mut self.zeit.open_hidden)
            && let Some(l) = self.layers.last_mut()
        {
            l.visible = false;
        }
        // a series a run wrote with its colours' fixed range (r at the lags: -1 to 1, RdBu)
        if let Some((cmap, [lo, hi])) = self.zeit.open_style.take()
            && !self.layers.is_empty()
        {
            let v = janus_gpu::Mode::Value as usize;
            let last = self.layers.len() - 1;
            if self.active == last {
                self.display.cmap[v] = cmap;
                self.display.ranges[v] = crate::display::Range::fixed(lo, hi);
            } else {
                self.layers[last].disp.cmap[v] = cmap;
                self.layers[last].disp.ranges[v] = crate::display::Range::fixed(lo, hi);
            }
        }
        // a date of a series split or detached: its group, the series' colours
        if let Some(id) = new_id {
            self.after_open(id, o.after.clone());
        }
        if first {
            // test runs: a season, a basemap
            if let Some((a, b)) = self.opts.season {
                self.display.season = crate::season::Season { on: true, start: a, end: b };
            }
            for (x, y) in self.opts.pins.clone() {
                self.add_pin(x, y);
            }
            for (x, y, class) in self.opts.class_pins.clone() {
                self.ml.drop_class = class;
                self.drop_pin(x, y);
            }
            if !self.opts.class_pins.is_empty() {
                self.ml.drop_class.clear();
            }
            if let Some([x, y, scale]) = self.opts.view {
                self.view_at(x, y, scale);
                self.map.touched = true;
            }
            if let Some(t) = self.opts.date
                && let Some(n) = self.session.as_ref().map(|s| s.info.t())
            {
                self.set_date(t.clamp(1, n) - 1);
            }
            if let Some(o) = self.opts.opacity
                && let Some(l) = self.layers.get_mut(self.active)
            {
                l.opacity = o.clamp(0.0, 1.0);
            }
            if let Some(b) = self.opts.blend
                && let Some(l) = self.layers.get_mut(self.active)
            {
                l.blend = b;
            }
            if let Some(r) = self.opts.roi {
                self.set_roi_rect(r);
            }
            if !self.opts.roi_polygon.is_empty() {
                self.set_roi_polygon(vec![self.opts.roi_polygon.clone()]);
            }
            if let Some(text) = self.opts.mode.clone() {
                let mut parts = text.split(',');
                if let Some(m) = parts.next().and_then(crate::display::mode_by_name) {
                    self.display.mode = m;
                }
                for opt in parts {
                    match opt {
                        "shape" => self.display.sim.shape = true,
                        "pin" => self.display.sim.kind = 1,
                        "roi" => self.display.sim.kind = 2,
                        "even" => self.display.phase.by_mean = false,
                        o => {
                            // highlight=LO:HI, the values highlighted (as a click in the histogram)
                            if let Some((lo, hi)) = o.strip_prefix("highlight=").and_then(|r| r.split_once(':'))
                                && let (Ok(lo), Ok(hi)) = (lo.parse::<f32>(), hi.parse::<f32>())
                            {
                                self.display.highlight = Some((self.display.mode, lo, hi));
                            }
                        }
                    }
                }
                self.map.dirty = true;
            }
            if let Some(tab) = self.opts.analysis {
                (self.analysis.show, self.analysis.tab, self.analysis.focus) = (true, tab, true);
                if let Ok(m @ 1..=12) = self.opts.analysis_view.parse::<usize>() {
                    self.analysis.seasonal_start = m - 1;
                }
                // trend,run[,classes]: the test run (on the first categorical layer's classes);
                // transitions; flows[,changes][,zoom=N][,small=PCT][,window]
                let spec = self.opts.analysis_view.clone();
                let view: Vec<&str> = spec.split(',').map(str::trim).collect();
                if view.contains(&"transitions") {
                    self.analysis.class_view = 2;
                }
                if view.contains(&"flows") {
                    self.analysis.class_view = 1;
                    self.analysis.flow_changes = view.contains(&"changes");
                    self.analysis.flow_zoom =
                        view.iter().find_map(|v| v.strip_prefix("zoom=").and_then(|z| z.parse().ok())).unwrap_or(1.0);
                    self.analysis.flow_window = view.contains(&"window");
                    if let Some(i) = view.iter().find_map(|v| v.strip_prefix("small=")) {
                        self.analysis.flow_small = crate::sankey::SMALL
                            .iter()
                            .position(|&x| i.parse::<f64>().is_ok_and(|v| v == x))
                            .unwrap_or(0);
                    }
                }
                // bands,common or bands,zscore: the bands' colours
                if view.contains(&"common") {
                    self.bands.scale = 1;
                } else if view.contains(&"zscore") {
                    self.bands.scale = 2;
                }
                // radar,vhvv or radar,rvi: the lower plot
                if view.contains(&"vhvv") {
                    self.radar_time.lower = 1;
                } else if view.contains(&"rvi") {
                    self.radar_time.lower = 2;
                }
                // cycles,trend: the trend kept
                if view.contains(&"trend") {
                    self.cycles.detrend = false;
                }
                // atlas,shapes,groups,mean: the curves' shapes compared, three groups found (groups=N: N), coloured by
                // a value
                self.atlas.shapes = view.contains(&"shapes");
                let n_groups = view.iter().find_map(|v| v.strip_prefix("groups=")?.parse::<usize>().ok());
                self.atlas.find_groups = view.contains(&"groups") || n_groups.is_some();
                if let Some(n) = n_groups {
                    self.atlas.n_groups = n;
                }
                for (k, name) in ["density", "groups", "value", "mean", "amplitude", "trend"].iter().enumerate() {
                    if view.contains(name) {
                        self.atlas.colouring = k;
                    }
                }
                if tab == crate::terrain_view::TAB {
                    self.terrain_view.apply(&self.opts.analysis_view);
                }
                if tab == crate::cube_view::TAB {
                    let (date, range) = self.cube_view.apply(&self.opts.analysis_view);
                    if let Some(t) = date {
                        self.set_date(t);
                    }
                    if let Some([lo, hi]) = range {
                        self.display.highlight = Some((janus_gpu::Mode::Value, lo, hi));
                    }
                    self.map.dirty = true;
                }
                self.analysis.trend.auto_run = view.contains(&"run");
                self.analysis.trend.auto_classes = view.contains(&"classes");
            }
            self.windows_pending = Some(self.opts.windows.clone());
            if let Some(spec) = self.opts.chart.clone()
                && let Some(layers) = self.chart.set(&spec)
            {
                self.set_chart_layers(layers);
            }
            if self.opts.transect.len() >= 4 {
                let pts = self.opts.transect.as_chunks::<2>().0.to_vec();
                self.set_transect(pts);
            }
            if let Some(ids) = self.opts.zeit_tool.clone() {
                // several: each fitted, in its colour
                self.zeit.fit_only(None);
                for id in ids.split(',').map(str::trim).filter(|id| !id.is_empty()) {
                    self.zeit.tools.entry(id.to_string()).or_default().open = true;
                    self.zeit.set_fitted(id, true);
                }
            }
            for a in self.opts.zeit_params.clone() {
                let Some((key, text)) = a.split_once('=') else { continue };
                let Some((tool, id)) = key.split_once('.') else { continue };
                let Some(tool) = janus_zeit::manifest().tools.iter().find(|t| t.id == tool) else { continue };
                let text = match text.strip_prefix('@') {
                    Some(path) => std::fs::read_to_string(path).unwrap_or_default(),
                    None => text.to_string(),
                };
                let v = serde_json::from_str(&text).unwrap_or(serde_json::Value::String(text));
                self.zeit.params(tool).insert(id.to_string(), v);
            }
            if let Some(b) = &self.opts.basemap {
                if b.contains("://") {
                    self.basemap.ui.source = "custom".into();
                    self.basemap.ui.url = b.clone();
                } else {
                    self.basemap.ui.source = b.clone();
                }
                self.basemap.ui.on = true;
            }
        }
    }

    pub(crate) fn set_date(&mut self, t: usize) {
        if let Some(s) = &self.session {
            self.display.t = t.min(s.info.t() - 1);
            s.s.overview.set_focus(self.display.t);
        }
    }

    /// The work of a frame before the panels are drawn: the series opened, the dates sent to the GPU, the stretch.
    fn pump(&mut self, ctx: &egui::Context) {
        if self.gpu.is_none() && self.gpu_rx.is_none() {
            // the map's pipelines in a thread of their own: nothing new on the first frame's path (IDEIAS.md,
            // "Abertura rápida"), and no frame waits for their shaders to compile
            let (tx, rx) = std::sync::mpsc::channel();
            let (device, queue, c) = (self.render_state.device.clone(), self.render_state.queue.clone(), ctx.clone());
            let backend = self.render_state.adapter.get_info().backend;
            janus_gdal::thread::Builder::new()
                .name("map pipelines".into())
                .spawn(move || {
                    let start = Instant::now();
                    let mut gpu = Gpu::new(&device, &queue);
                    gpu.set_backend(backend);
                    let _ = tx.send((gpu, start.elapsed().as_secs_f64() * 1000.0));
                    c.request_repaint();
                })
                .expect("thread");
            self.gpu_rx = Some(rx);
        }
        if let Some(rx) = &self.gpu_rx
            && let Ok((gpu, ms)) = rx.try_recv()
        {
            self.gpu = Some(gpu);
            self.startup.gpu_ms = Some(ms);
            // layers opened before the pipelines were placed without them (a reprojection needs its warp grid)
            if !self.layers.is_empty() {
                self.update_alignment();
                self.map.dirty = true;
            }
        }
        if let Some(o) = &self.opening
            && let Some(r) = o.poll()
        {
            let o = self.opening.take().unwrap();
            match r {
                crate::open::OpenResult::Opened(info, inputs) => {
                    let mut o = o;
                    // what reopens it: the inputs as given (a file of one variable stays the file)
                    let given = std::mem::replace(&mut o.inputs, inputs);
                    if o.recent && o.replace.is_none() {
                        self.remember_recent(false, &given);
                    }
                    self.finish_open(*info, o, ctx);
                }
                // a container of several variables: which one, asked
                crate::open::OpenResult::Variables(vars) => self.ask_variable(vars, o.inputs[0].clone(), o.add),
                crate::open::OpenResult::Failed(e) => {
                    self.error = Some(e.clone());
                    self.error_popup = Some(e);
                }
            }
        }
        // --layer: the next series added once the first is open (the self-tests add theirs themselves)
        if self.opening.is_none()
            && !self.layers.is_empty()
            && !self.opts.selftest_reproject
            && !self.opts.selftest_ui
            && !self.opts.extra_layers.is_empty()
        {
            let next = self.opts.extra_layers.remove(0);
            self.open_inputs(vec![next], true, ctx);
        }
        // --map-view, --swipe: once every series asked for is open
        if (self.opts.map_view || self.opts.swipe || self.opts.lens || self.opts.goto.is_some())
            && self.opening.is_none()
            && self.opts.extra_layers.is_empty()
            && self.session.as_ref().is_some_and(|s| s.s.overview.complete())
        {
            if std::mem::take(&mut self.opts.map_view) {
                self.new_map_view();
            }
            if std::mem::take(&mut self.opts.swipe) {
                self.toggle_swipe();
            }
            if std::mem::take(&mut self.opts.lens) {
                self.toggle_lens();
            }
            if let Some(text) = self.opts.goto.take() {
                match crate::navigation::parse_place(&text).and_then(|p| self.place_pixel(p)) {
                    Ok(at) => self.go_to_pixel(at, &text, false),
                    Err(e) => eprintln!("--goto {text}: {e}"),
                }
            }
        }
        self.pump_season();
        self.pump_layers(ctx);
        self.sync_layer_times();
        self.pump_series(ctx);
        self.update_similarity_ref();
        self.check_band_scales(ctx);
        let (Some(s), Some(gpu)) = (&mut self.session, &mut self.gpu) else { return };
        if s.pump(gpu, ctx) {
            self.map.dirty = true;
        }
        let (changed, became_on) = self.classes.update(s, gpu, self.display.t);
        if changed {
            self.map.dirty = true;
        }
        if became_on {
            self.display.mode = janus_gpu::Mode::Value;
        }
        if self.display.update(s) {
            self.map.dirty = true;
        }
        // playing: the dates per second set on the time bar
        if self.display.playing {
            let now = Instant::now();
            let every = 1.0 / f64::from(self.display.fps.max(0.1));
            if self.last_play.is_none_or(|l| now.duration_since(l).as_secs_f64() >= every) {
                self.last_play = Some(now);
                // the next date in the season (year by year for a composite of the date's year)
                let n = s.info.t() as i64;
                let t = self.display.step_date(&s.info, self.display.t, 1);
                self.display.t = ((t % n + n) % n) as usize;
                s.s.overview.set_focus(self.display.t);
            }
            ctx.request_repaint_after(std::time::Duration::from_secs_f64(every));
        }
    }

    pub(crate) fn kb_consume(&self, ctx: &egui::Context, action: crate::keybindings::Action) -> bool {
        self.settings.s.keybindings.consume(ctx, action)
    }

    pub(crate) fn kb_consume_global(&self, ctx: &egui::Context, action: crate::keybindings::Action) -> bool {
        self.settings.s.keybindings.consume_global(ctx, action)
    }

    pub(crate) fn kb_label(&self, action: crate::keybindings::Action) -> String {
        self.settings.s.keybindings.primary_label(action)
    }

    pub(crate) fn kb_all(&self, action: crate::keybindings::Action) -> String {
        self.settings.s.keybindings.all_labels(action, " / ")
    }

    /// Help > Shortcuts and usage (app.cpp, uiPopups), rendered from active key bindings.
    fn help_text(&self) -> String {
        use crate::keybindings::Action;
        let k = |a: Action| {
            let s = self.kb_label(a);
            if s.is_empty() { "unbound".to_string() } else { s }
        };
        let ka = |a: Action| {
            let s = self.kb_all(a);
            if s.is_empty() { "unbound".to_string() } else { s }
        };
        let row = |key: String, desc: &str| format!("  {key:.<24} {desc}\n");
        let mut out = format!(
            "Open (each opens as a new layer of the map): {} (files), {} (folder),\n\
             \x20     {} (URL: COGs on the web, S3, GCS), {} (STAC catalog) or drop onto the\n\
             \x20     window (with Shift, each dropped file a layer of its own); NetCDF / Zarr:\n\
             \x20     a variable is picked if there are several; File > Close all starts again\n\
             Command line: jn <folder | file.tif | pattern_*.tif | https://.../cog.tif ... | work.janus>\n\
             Project: {} (new), {} (save), {} (save as); File > Open project opens a .janus file\n\
             \x20     with the layers, styles, order, groups, pins, ROI and view; the last session reopens at start\n\
             Undo: {}, redo: {} (Edit menu: layers closed, styles, order,\n\
             \x20     groups, visibility, pins, ROI, transect)\n\
             Calculator: {} (raster calculator)\n\
             Exports: {} (PNG), {} (GeoTIFF values), {} (save run outputs), {} (exports panel)\n\
             Settings: {} (theme, font size, processing threads, memory, caches, key bindings)\n\
             Command palette: {} (every command by name: menus, tools,\n\
             \x20     indices, layers, panels; arrows and Enter)\n\
             Go to: {} (latitude and longitude, in degrees or ° ' \"; UTM: 23S 333000 7394000;\n\
             \x20     EPSG:code x y; x y in the layer's CRS; px column row)\n\
             Saved views: View > Saved views (the area, the date, the layers shown)\n\
             Minimap: {}; lens: {} (the swipe as a circle at the cursor; Ctrl + wheel: its date, Alt + wheel: its\n\
             \x20 size; {} again: off)\n\
             Zen mode: {} (maximize map); Focus Layers: {}; Reset layout: {}\n\
             Help: {} (shortcuts and usage); Updates: Help > Check for updates (version: Help > About Janus)\n\n\
             Layers\n",
            k(Action::OpenFiles),
            k(Action::OpenFolder),
            k(Action::OpenUrl),
            k(Action::OpenStac),
            k(Action::NewProject),
            k(Action::SaveProject),
            k(Action::SaveProjectAs),
            k(Action::Undo),
            ka(Action::Redo),
            k(Action::OpenCalculator),
            k(Action::ExportPng),
            k(Action::ExportValues),
            k(Action::SaveRunOutputs),
            k(Action::ToggleExports),
            k(Action::OpenSettings),
            ka(Action::CommandPalette),
            k(Action::GoToCoordinate),
            k(Action::ToggleMinimap),
            k(Action::ToggleLens),
            k(Action::ToggleLens),
            k(Action::ToggleZenMode),
            k(Action::FocusLayers),
            k(Action::ResetLayout),
            ka(Action::ShowHelp),
        );
        out += "  click .................. make a series active (and select it)\n";
        out += "  Ctrl / Shift + click ... select several (Shift: a run of rows)\n";
        out += &row(k(Action::FocusLayers), "focus the Layers panel");
        out += &row(k(Action::ToggleVisibility), "show / hide the selected / active layer");
        out += &row(k(Action::SoloLayer), "solo (isolate) the selected / active layer");
        out += &row(ka(Action::RemoveLayer), "close the layers selected");
        out += &row(
            format!("{} / {}", k(Action::MoveLayerUp), k(Action::MoveLayerDown)),
            "move the selected layer up / down",
        );
        out += &row(k(Action::LayerProperties), "layer properties");
        out += &row(format!("{} / {}", k(Action::CopyStyle), k(Action::PasteStyle)), "copy / paste style");
        out += &row(k(Action::ToggleSeriesFold), "unfold / fold the active series' dates (a stack's bands)");
        out += &row(
            format!("{} / {}", k(Action::PrevLayer), k(Action::NextLayer)),
            "show the date (band) above / below on the map",
        );
        out += "\nMap\n";
        out += "  drag ................... pan\n";
        out += "  mouse wheel ............ zoom\n";
        out += "  hover .................. pixel series (exact once the mouse rests)\n";
        out += "  click .................. drop a pin (compare pixels)\n";
        out += "  right click on pin ..... remove it (Delete removes the last one)\n";
        out += "  Shift + drag ........... rectangular ROI (mean and p10-p90 per date; on every\n";
        out += "                            visible layer with 'All visible layers' on the chart)\n";
        let paste = if cfg!(target_os = "macos") { "Cmd+V" } else { "Ctrl+V" };
        out += &row(paste.to_string(), "paste a WKT or GeoJSON geometry");
        out += &row(k(Action::ToggleSatellite), "satellite basemap on / off");
        out += &row(k(Action::FitMap), "fit map to window");
        out += &row(k(Action::ZoomToActiveLayer), "zoom to selected / active layer");
        out += &row(format!("{} / {}", ka(Action::ZoomIn), ka(Action::ZoomOut)), "zoom in / out");
        out += &row(k(Action::ZoomNative), "zoom to 1:1 native resolution");
        out += &row(k(Action::StretchVisible), "stretch to visible area");
        out += &row(k(Action::ClearPins), "clear all pins");
        out += &row(k(Action::DrawRoi), "draw ROI polygon");
        out += &row(k(Action::EditRoi), "edit ROI vertices");
        out += &row(k(Action::DrawTransect), "draw transect (or Ctrl+drag)");
        out += &row(k(Action::MeasureTool), "measure: click vertices; double click/Enter ends; Esc leaves");
        out += &row(k(Action::ToggleSwipe), "swipe on / off");
        out += &row(k(Action::ToggleMinimap), "minimap on / off");
        out += &row(k(Action::ToggleLens), "lens on / off");
        out += "\nTime\n";
        out += &row(
            format!("{} / {}", ka(Action::PrevDate), ka(Action::NextDate)),
            "previous / next date (in the season)",
        );
        out += &row(
            format!("{} / {}", k(Action::PrevDateBig), k(Action::NextDateBig)),
            "jump back / forward ~1 year / 10 dates",
        );
        out += &row(format!("{} / {}", k(Action::FirstDate), k(Action::LastDate)), "first / last date");
        out += &row(k(Action::PlayPause), "play / pause (layer visibility uses Space)");
        out += "  click on the chart ..... go to that date\n";
        out += "\nInterpretation\n";
        out += &row(k(Action::InterpZoomPoint), "center / zoom on current point");
        out += &row(k(Action::InterpToggleChips), "show / hide Chips panel");
        out += &row(k(Action::InterpToggleChipsGrid), "toggle Chips 3x3 subgrid");
        out
    }

    /// The keys of the whole window (app.cpp, handleShortcuts); the map's own (left, right, P, space, F, S) only
    /// when no text field has them.
    fn shortcuts(&mut self, ctx: &egui::Context) -> MenuAction {
        use crate::keybindings::Action;
        let mut act = MenuAction::default();
        if self.settings.is_capturing_key() {
            return act;
        }
        // command+C / X / V with Alt or Shift are shortcuts, not the clipboard (keybindings.rs)
        if !ctx.text_edit_focused() {
            ctx.input_mut(|i| {
                let m = i.modifiers;
                crate::keybindings::restore_clipboard_chords(&mut i.events, m);
            });
        }
        // what is opened joins the map as a layer, as in a GIS (File > Close all starts again)
        if self.kb_consume_global(ctx, Action::NewProject) {
            self.new_project(ctx);
        }
        if self.kb_consume_global(ctx, Action::SaveProject) {
            self.save_project();
        }
        if self.kb_consume_global(ctx, Action::SaveProjectAs) {
            self.save_project_as();
        }
        if self.kb_consume_global(ctx, Action::OpenFolder) {
            self.open_folder_dialog(true, ctx);
        } else if self.kb_consume_global(ctx, Action::OpenFiles) {
            self.open_files_dialog(true, ctx);
        }
        if self.kb_consume_global(ctx, Action::OpenUrl) {
            self.open_url_dialog(true);
        }
        if self.kb_consume_global(ctx, Action::OpenStac) {
            self.stac.show = !self.stac.show;
        }
        if self.kb_consume_global(ctx, Action::OpenClimate) {
            self.open_climate();
        }
        if self.kb_consume_global(ctx, Action::OpenWebLayer) {
            self.open_web_dialog();
        }
        if self.kb_consume_global(ctx, Action::BuildSeries) {
            self.build.show = !self.build.show;
        }
        if self.kb_consume_global(ctx, Action::BuildVrt) {
            self.vrt.show = !self.vrt.show;
        }
        if self.kb_consume_global(ctx, Action::OpenSettings) {
            self.settings.show = true;
        }
        if self.kb_consume_global(ctx, Action::ToggleExports) {
            self.show_exports = !self.show_exports;
        }
        if self.kb_consume_global(ctx, Action::ShowHelp) {
            self.help_popup = !self.help_popup;
        }
        if self.kb_consume_global(ctx, Action::CheckUpdates) {
            self.update.open = true;
            self.update.check(ctx);
        }
        if self.kb_consume_global(ctx, Action::ShowAbout) {
            self.about_open = !self.about_open;
        }
        if self.kb_consume_global(ctx, Action::ToggleZenMode) {
            act.toggle_zen_mode = true;
        }
        if self.kb_consume_global(ctx, Action::FocusLayers) {
            self.contents.focused = true;
            act.focus_layers = true;
        }
        if self.kb_consume_global(ctx, Action::ZoomNative) && self.session.is_some() {
            self.zoom_map_native(ctx);
        }
        if self.kb_consume_global(ctx, Action::CopyStyle) {
            self.copy_selected_style();
        }
        if self.kb_consume_global(ctx, Action::PasteStyle) {
            self.paste_selected_style();
        }
        if self.kb_consume_global(ctx, Action::OpenCalculator) {
            self.calc.show = !self.calc.show;
        }
        if self.kb_consume_global(ctx, Action::Regularize) {
            self.reg.show = !self.reg.show;
        }
        if self.kb_consume_global(ctx, Action::Speckle) {
            self.speckle.show = !self.speckle.show;
        }
        if self.kb_consume_global(ctx, Action::Harmonize) {
            self.harmonize.show = !self.harmonize.show;
        }
        if self.kb_consume_global(ctx, Action::Warp) {
            self.warp.show = !self.warp.show;
        }
        if self.kb_consume_global(ctx, Action::ForceArd) {
            self.ard.open = !self.ard.open;
        }
        if self.kb_consume_global(ctx, Action::ForceTsa) {
            self.tsa.open = !self.tsa.open;
        }
        if self.kb_consume_global(ctx, Action::DeepLearning) {
            self.ml.open = !self.ml.open;
        }
        if self.kb_consume_global(ctx, Action::FieldDelineation) {
            self.fields.show = !self.fields.show;
        }
        if self.kb_consume_global(ctx, Action::SamplingDesign) {
            self.val.show = true;
            self.val.select_tab = Some(0);
        }
        if self.session.is_some() && self.kb_consume_global(ctx, Action::NewMapView) {
            self.new_map_view();
        }
        // closes the panel under the pointer, else the last one opened (the main map stays)
        if !self.views.is_empty() && self.kb_consume_global(ctx, Action::CloseMapView) {
            let id = self.map.prev_pointer_panel.filter(|&p| p >= 2).unwrap_or(self.views.last().unwrap().id);
            self.views_closed.push(id);
        }
        if self.kb_consume_global(ctx, Action::ResetLayout) {
            act.reset_layout = true;
        }
        // the command palette, also over a text field (its own field has the keyboard while it is open)
        if self.kb_consume_global(ctx, Action::CommandPalette) {
            self.toggle_palette();
        }
        if self.kb_consume_global(ctx, Action::GoToCoordinate) {
            self.toggle_goto();
        }
        // only a text field being edited keeps the keys. Any other widget with the focus (a Layers row or a button
        // that Tab or the arrows reached) gives it up: with it, egui would use Tab and the arrows to move the focus
        // between widgets and every key of the map would stop until a click elsewhere
        if !ctx.text_edit_focused() {
            ctx.memory_mut(|m| {
                if let Some(id) = m.focused() {
                    m.surrender_focus(id);
                }
                m.move_focus(egui::FocusDirection::None);
            });
        }
        // the Layers list clicked last: Delete or Ctrl+D closes the layers selected on it (taken from the map's pins
        // and the ROI's vertices)
        if self.contents.focused && !ctx.egui_wants_keyboard_input() && self.kb_consume(ctx, Action::RemoveLayer) {
            self.remove_selected(ctx);
        }
        // Ctrl+V: a geometry pasted onto the map (not into a text field)
        if !ctx.egui_wants_keyboard_input() {
            self.paste_event(ctx);
        }
        self.undo_shortcuts(ctx);
        if ctx.egui_wants_keyboard_input() {
            return act;
        }
        if self.kb_consume(ctx, Action::SoloLayer) {
            self.solo_layer();
        }
        if self.kb_consume(ctx, Action::ZoomToActiveLayer) {
            self.zoom_to_selected_layer(ctx);
        }
        if self.kb_consume(ctx, Action::LayerProperties) {
            self.open_selected_properties(ctx);
        }
        if self.contents.focused && self.kb_consume(ctx, Action::MoveLayerUp) {
            self.move_selected_layer(-1);
        }
        if self.contents.focused && self.kb_consume(ctx, Action::MoveLayerDown) {
            self.move_selected_layer(1);
        }
        if self.session.is_none() {
            // no series: up and down still walk the layers on the list (vector layers, maps of runs)
            self.step_shortcuts(ctx);
            return act;
        }
        self.interp_shortcuts(ctx);
        self.export_shortcuts(ctx);
        self.step_shortcuts(ctx);
        let n = self.session.as_ref().map_or(0, |s| s.info.t());
        if self.kb_consume(ctx, Action::StretchVisible) {
            self.stretch_to_visible();
        }
        if self.kb_consume(ctx, Action::ZoomIn) {
            self.zoom_map_by(1.4, ctx);
        }
        if self.kb_consume(ctx, Action::ZoomOut) {
            self.zoom_map_by(1.0 / 1.4, ctx);
        }
        if self.kb_consume(ctx, Action::ClearPins) && !self.series.pins.is_empty() {
            self.clear_pins();
        }
        if self.kb_consume(ctx, Action::PrevDateBig) {
            self.step_date_big(-1);
        }
        if self.kb_consume(ctx, Action::NextDateBig) {
            self.step_date_big(1);
        }
        if self.kb_consume(ctx, Action::ToggleSatellite) {
            self.toggle_satellite();
        }
        if self.kb_consume(ctx, Action::PrevDate) {
            self.step_date(-1);
        }
        if self.kb_consume(ctx, Action::NextDate) {
            self.step_date(1);
        }
        if self.kb_consume(ctx, Action::FirstDate) {
            self.set_date(0);
        }
        if self.kb_consume(ctx, Action::LastDate) {
            self.set_date(n - 1);
        }
        if self.kb_consume(ctx, Action::FitMap) {
            self.map.fit();
        }
        // a stack's bands are not a sequence to play
        if self.kb_consume(ctx, Action::PlayPause) && !self.session.as_ref().is_some_and(|s| s.info.stack) {
            self.display.playing = !self.display.playing;
        }
        if self.kb_consume(ctx, Action::ToggleSwipe) {
            self.toggle_swipe();
        }
        if self.kb_consume(ctx, Action::ToggleLens) {
            self.toggle_lens();
        }
        if self.kb_consume(ctx, Action::ToggleMinimap) {
            self.toggle_minimap();
        }
        if self.kb_consume(ctx, Action::ToggleVisibility) {
            // shows / hides the layers selected on the Layers list (a run's map, a vector layer: a click selects
            // them without making them active), all hidden if any is shown, or the basemap when its row was
            // clicked last; none selected, the active layer
            let sel: Vec<_> = self.contents.selected.iter().copied().collect();
            if self.contents.basemap_selected {
                if self.basemap.ui.source != "none" {
                    self.basemap.ui.on = !self.basemap.ui.on;
                    self.map.dirty = true;
                }
            } else if !sel.is_empty() {
                let shown = self.any_visible(&sel);
                self.set_visible(&sel, !shown);
            } else if let Some(l) = self.layers.get_mut(self.active) {
                l.visible = !l.visible;
                self.map.dirty = true;
            }
        }
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.series.roi_drag = None;
        }
        self.roi_shortcuts(ctx);
        self.transect_shortcuts(ctx);
        self.measure_shortcuts(ctx);
        act
    }

    pub(crate) fn open_files_dialog(&mut self, add: bool, ctx: &egui::Context) {
        if let Some(files) = rfd::FileDialog::new().pick_files() {
            self.open_inputs(files.iter().map(|f| f.to_string_lossy().into_owned()).collect(), add, ctx);
        }
    }

    pub(crate) fn open_folder_dialog(&mut self, add: bool, ctx: &egui::Context) {
        if let Some(dir) = rfd::FileDialog::new().pick_folder() {
            self.open_inputs(vec![dir.to_string_lossy().into_owned()], add, ctx);
        }
    }

    /// The menu bar (app.cpp, uiMenu).
    fn menu(&mut self, ui: &mut Ui, perf_shown: bool) -> MenuAction {
        let mut act = MenuAction::default();
        let ctx = ui.ctx().clone();
        let has = self.session.is_some();
        // the map in a vector layer's CRS: what works on the series is off, with the reason
        let blocked = self.series_blocked();
        let has_s = has && blocked.is_none();
        let why = |r: egui::Response| match &blocked {
            Some(b) => r.on_disabled_hover_text(b.clone()),
            None => r,
        };
        let item = |ui: &mut Ui, label: &str, keys: &str, enabled: bool| {
            ui.add_enabled(enabled, egui::Button::new(label).shortcut_text(keys)).clicked()
        };
        egui::MenuBar::new().ui(ui, |ui| {
            use crate::keybindings::Action;
            bar_menu(ui, "File", |ui| {
                self.project_menu(ui);
                ui.separator();
                // each opens a series (an image, or files of dates) as a new layer of the map
                if item(ui, "Open file(s)...", &self.kb_label(Action::OpenFiles), true) {
                    self.open_files_dialog(true, &ctx);
                }
                if item(ui, "Open folder...", &self.kb_label(Action::OpenFolder), true) {
                    self.open_folder_dialog(true, &ctx);
                }
                self.recent_menu(ui);
                let r = ui
                    .add(egui::Button::new("Open URL...").shortcut_text(self.kb_label(Action::OpenUrl)))
                    .on_hover_text(
                    "Cloud-optimized GeoTIFFs (and other rasters) straight from the web:\nhttps://, s3://, gs://, \
                     az://. Only the blocks and overview levels\nshown are downloaded; one URL per line makes a series.",
                );
                if r.clicked() {
                    self.open_url_dialog(true);
                }
                if ui
                    .add(egui::Button::new("Search STAC catalog...").shortcut_text(self.kb_label(Action::OpenStac)))
                    .on_hover_text(
                        "Satellite series from a catalog (Earth Search, Planetary Computer, Brazil\n\
                         Data Cube or another STAC API): scenes over the area and dates, opened\n\
                         in place or downloaded",
                    )
                    .clicked()
                {
                    self.stac.show = true;
                }
                if ui
                    .add(egui::Button::new("Climate data...").shortcut_text(self.kb_label(Action::OpenClimate)))
                    .on_hover_text(
                        "Rainfall of CHIRPS v3 (monthly, pentads, daily; from 1981) for the area on the map,
                         read from the Climate Hazards Center and opened as a series beside the one studied",
                    )
                    .clicked()
                {
                    self.open_climate();
                }
                if ui
                    .add(egui::Button::new("Add web layer...").shortcut_text(self.kb_label(Action::OpenWebLayer)))
                    .on_hover_text(
                        "A map (WMS, WMTS) or features (WFS, OGC API) from a server: TerraBrasilis'
                         DETER and PRODES, IBGE's maps...",
                    )
                    .clicked()
                {
                    self.open_web_dialog();
                }
                if ui
                    .button("Open files as separate layers...")
                    .on_hover_text("Each file a layer of its own (images that are not dates of one series)")
                    .clicked()
                    && let Some(files) = rfd::FileDialog::new().pick_files()
                {
                    self.pending_opens.extend(files.iter().map(|f| vec![f.to_string_lossy().into_owned()]));
                }
                if item(ui, "Open vector file...", "", true)
                    && let Some(files) = rfd::FileDialog::new().pick_files()
                {
                    self.add_vector_files_recent(files.iter().map(|f| f.to_string_lossy().into_owned()).collect(), &ctx);
                }
                if ui
                    .add(egui::Button::new("Build series...").shortcut_text(self.kb_label(Action::BuildSeries)))
                    .on_hover_text(
                        "Loose files grouped by the date in their names: a date's bands stacked,\n\
                         its tiles mosaicked, as VRTs or COGs",
                    )
                    .clicked()
                {
                    self.build.show = true;
                }
                if ui
                    .add(egui::Button::new("Build VRT...").shortcut_text(self.kb_label(Action::BuildVrt)))
                    .on_hover_text(
                        "A folder of rasters, or some picked, joined into ONE .vrt: a mosaic\n\
                         (one image) or a stack (a band a file); nothing is copied",
                    )
                    .clicked()
                {
                    self.vrt.show = true;
                }
                if why(ui.add_enabled(has_s, egui::Button::new("Save series as...")))
                    .on_hover_text("The active series as a multiband COG (a band per date), a NetCDF or a Zarr")
                    .clicked()
                {
                    self.save.show = true;
                }
                ui.separator();
                self.export_menu(ui);
                ui.separator();
                if item(ui, "Close active layer", "", has) {
                    self.remove_layer(self.active, &ctx);
                }
                if item(ui, "Close all", "", !self.layers.is_empty()) {
                    self.close_all(&ctx);
                }
                ui.separator();
                if item(ui, "Settings...", &self.kb_label(Action::OpenSettings), true) {
                    self.settings.show = true;
                }
                ui.separator();
                if item(ui, "Exit", "Alt+F4", true) {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
            });
            bar_menu(ui, "Edit", |ui| self.edit_menu(ui));
            bar_menu(ui, "View", |ui| {
                if ui
                    .add(egui::Button::new("Command palette...").shortcut_text(self.kb_label(Action::CommandPalette)))
                    .on_hover_text("Search every command: menus, tools, indices, layers, panels")
                    .clicked()
                {
                    self.toggle_palette();
                }
                ui.separator();
                if item(ui, "Fit map to window", &self.kb_label(Action::FitMap), has) {
                    self.map.fit();
                }
                if item(ui, "Zoom in", &self.kb_label(Action::ZoomIn), has) {
                    self.zoom_map_by(1.4, &ctx);
                }
                if item(ui, "Zoom out", &self.kb_label(Action::ZoomOut), has) {
                    self.zoom_map_by(1.0 / 1.4, &ctx);
                }
                if item(ui, "Zoom to 1:1 native", &self.kb_label(Action::ZoomNative), has) {
                    self.zoom_map_native(&ctx);
                }
                let has_any_layer = !self.layers.is_empty() || !self.vectors.is_empty();
                if item(ui, "Zoom to selected layer", &self.kb_label(Action::ZoomToActiveLayer), has_any_layer) {
                    self.zoom_to_selected_layer(&ctx);
                }
                if item(ui, "Zen mode (maximize map)", &self.kb_label(Action::ToggleZenMode), true) {
                    act.toggle_zen_mode = true;
                }
                if item(ui, "Go to coordinate...", &self.kb_label(Action::GoToCoordinate), has) {
                    self.toggle_goto();
                }
                ui.menu_button("Saved views", |ui| self.saved_views_menu(ui));
                let mut minimap = self.settings.s.minimap;
                let minimap_lbl = label_with_key("Minimap", &self.kb_label(Action::ToggleMinimap));
                if ui.add_enabled(has, egui::Checkbox::new(&mut minimap, minimap_lbl)).clicked() {
                    self.toggle_minimap();
                }
                if item(ui, "New map view", &self.kb_label(Action::NewMapView), has) {
                    self.new_map_view();
                }
                if item(ui, "Close map view", &self.kb_label(Action::CloseMapView), !self.views.is_empty()) {
                    let id = self.views.last().unwrap().id;
                    self.views_closed.push(id);
                }
                ui.separator();
                let mut swipe = self.swipe.is_some();
                let swipe_lbl = label_with_key("Swipe", &self.kb_label(Action::ToggleSwipe));
                if ui.add_enabled(has, egui::Checkbox::new(&mut swipe, swipe_lbl)).clicked() {
                    self.toggle_swipe();
                }
                let mut lens = self.swipe.as_ref().is_some_and(|s| s.lens);
                let lens_lbl = label_with_key("Lens", &self.kb_label(Action::ToggleLens));
                if ui
                    .add_enabled(has, egui::Checkbox::new(&mut lens, lens_lbl))
                    .on_hover_text(
                        "The swipe as a circle that follows the cursor; Ctrl + wheel: the date it shows; Alt + wheel: \
                         its size",
                    )
                    .clicked()
                {
                    self.toggle_lens();
                }
                let mut transect = self.transect_draft.mode;
                let transect_k = self.kb_label(Action::DrawTransect);
                let transect_lbl = if transect_k.is_empty() {
                    "Draw transect (Ctrl+drag)".to_string()
                } else {
                    format!("Draw transect ({transect_k} or Ctrl+drag)")
                };
                if why(ui.add_enabled(has_s, egui::Checkbox::new(&mut transect, transect_lbl)))
                    .on_hover_text(
                        "Then drag: a straight line; or click its vertices: a polyline (double click\n\
                         or Enter ends it).",
                    )
                    .clicked()
                {
                    self.transect_draft.mode = transect;
                }
                if item(ui, "Clear transect", "", self.transect.on) {
                    self.clear_transect();
                }
                let mut poly = self.series.poly.on;
                let roi_lbl = label_with_key("Draw ROI polygon", &self.kb_label(Action::DrawRoi));
                if why(ui.add_enabled(has_s, egui::Checkbox::new(&mut poly, roi_lbl))).clicked() {
                    self.toggle_polygon();
                }
                let mut edit = self.roi_edit.on;
                let edit_roi_lbl = label_with_key("Edit ROI vertices", &self.kb_label(Action::EditRoi));
                let undo_k = self.kb_label(Action::Undo);
                let edit_roi_tip = if undo_k.is_empty() {
                    "Drag a vertex; drag an edge's middle: a new vertex; right click or Delete on a vertex: remove it."
                        .to_string()
                } else {
                    format!(
                        "Drag a vertex; drag an edge's middle: a new vertex; right click or Delete on a vertex: remove it. Each change can be undone ({undo_k})."
                    )
                };
                if ui
                    .add_enabled(self.series.roi_rect.is_some(), egui::Checkbox::new(&mut edit, edit_roi_lbl))
                    .on_hover_text(edit_roi_tip)
                    .clicked()
                {
                    self.set_roi_edit(edit);
                }
                if item(ui, "Save ROI as vector...", "", self.series.roi_rect.is_some()) {
                    self.open_roi_save();
                }
                if item(ui, "Clear ROI", "", self.series.roi_rect.is_some()) {
                    self.clear_roi();
                }
                let mut measure = self.measure.on;
                let measure_lbl = label_with_key("Measure distance and area", &self.kb_label(Action::MeasureTool));
                if ui
                    .add_enabled(has, egui::Checkbox::new(&mut measure, measure_lbl))
                    .on_hover_text(
                        "Click the vertices on the map: the distance along them and, from three, the area and\n\
                         perimeter of the polygon (geodesic where the layer is georeferenced). Double click or\n\
                         Enter ends it; Esc leaves.",
                    )
                    .clicked()
                {
                    self.set_measure(measure);
                }
                ui.separator();
                let mut analysis = self.analysis.show;
                if why(ui.add_enabled(has_s, egui::Checkbox::new(&mut analysis, "Analysis")))
                    .on_hover_text("Seasonal views, class shares and transitions, scatter of two layers or dates")
                    .clicked()
                {
                    (self.analysis.show, self.analysis.focus) = (analysis, analysis);
                }
                let mut emb = self.show_embeddings;
                if ui.checkbox(&mut emb, "Embeddings").clicked() {
                    self.show_embeddings = emb;
                }
                let mut interp = self.labels.show;
                if ui.checkbox(&mut interp, "Interpretation").clicked() {
                    self.labels.show = interp;
                }
                let mut table = self.attr_table.show;
                if ui
                    .add_enabled(!self.vectors.is_empty(), egui::Checkbox::new(&mut table, "Attribute table"))
                    .on_hover_text("A vector layer's features and their fields (read from its file when shown)")
                    .clicked()
                {
                    self.attr_table.show = table;
                }
                let mut exports = self.show_exports;
                if ui.checkbox(&mut exports, "Exports").clicked() {
                    self.show_exports = exports;
                }
                let mut perf = perf_shown;
                if ui.checkbox(&mut perf, "Performance").clicked() {
                    act.toggle_performance = true;
                }
                ui.separator();
                if ui
                    .add(egui::Button::new("Reset layout").shortcut_text(self.kb_label(Action::ResetLayout)))
                    .on_hover_text("Every panel back where it was at the first start")
                    .clicked()
                {
                    act.reset_layout = true;
                }
            });
            let r = bar_menu(ui, "Tools", |ui| {
                self.tools_menu(ui);
                ui.min_rect()
            });
            self.shots_menu("Tools", r.response.rect, r.inner);
            let r = bar_menu(ui, crate::palette::VALIDATION, |ui| {
                self.validation_menu(ui);
                ui.min_rect()
            });
            self.shots_menu("Validation", r.response.rect, r.inner);
            bar_menu(ui, "Help", |ui| {
                if ui.button("Welcome").on_hover_text("Sample data, the guides and the recent projects").clicked() {
                    self.open_welcome();
                }
                if ui
                    .add(egui::Button::new("Shortcuts and usage").shortcut_text(self.kb_all(Action::ShowHelp)))
                    .clicked()
                {
                    self.help_popup = true;
                }
                if ui.button("Key bindings...").clicked() {
                    self.settings.open_keybindings();
                }
                if ui.button("QGIS plugin...").on_hover_text("Janus's tools in QGIS's Processing toolbox").clicked() {
                    self.qgis.show();
                }
                ui.separator();
                if ui
                    .add(egui::Button::new("Check for updates...").shortcut_text(self.kb_label(Action::CheckUpdates)))
                    .clicked()
                {
                    self.update.open = true;
                    self.update.check(ui.ctx());
                }
                if ui.add(egui::Button::new("About Janus").shortcut_text(self.kb_label(Action::ShowAbout))).clicked() {
                    self.about_open = true;
                }
                ui.weak(format!("Janus {}", crate::update::VERSION));
            });
            let newer = self.update.available();
            if self.session.is_some() || newer.is_some() {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.add_space(8.0);
                    // a newer version found at the start: Update (downloads and installs it), the version
                    if let Some(r) = &newer {
                        let b = crate::update::update_button("Update");
                        if ui.add(b).on_hover_text(crate::update::update_tip()).clicked() {
                            self.update.start_update(ui.ctx());
                        }
                        ui.label(
                            egui::RichText::new(format!(
                                "Janus {} is out (you are using {})",
                                r.version,
                                crate::update::VERSION
                            ))
                            .strong()
                            .color(theme::accent()),
                        );
                        ui.separator();
                    }
                    if let Some(s) = &self.session {
                        // in what the menus leave: cut short with an ellipsis (the whole on hover), never over them
                        crate::fit::truncated(
                            ui,
                            egui::Label::new(egui::RichText::new(&s.info.description).weak()).halign(egui::Align::Max),
                        );
                    }
                });
            }
        });
        act
    }

    /// The popups: an error, the shortcuts, Open URL, the variable picker.
    fn popups(&mut self, ctx: &egui::Context) {
        self.open_dialogs(ctx);
        if let Some(e) = self.error_popup.clone() {
            let m = crate::panels::modal(egui::Id::new("error"), "Error")
                .default_size(egui::vec2(460.0, 180.0))
                .max_width(560.0)
                .show(ctx, |ui| {
                    ui.heading("Error");
                    ui.set_max_width(560.0);
                    ui.add(egui::Label::new(&e).wrap());
                    ui.button("OK").clicked()
                });
            if m.inner || m.should_close() {
                self.error_popup = None;
            }
        }
        self.update_window(ctx);
        self.qgis.ui(ctx);
        self.about_window(ctx);
        self.crash_window(ctx);
        if self.help_popup {
            let text = self.help_text();
            let mut open_kb = false;
            let m = crate::panels::modal(egui::Id::new("help"), "Shortcuts and usage")
                .default_size(egui::vec2(760.0, 560.0))
                .fills(egui::vec2(480.0, 320.0))
                .show(ctx, |ui| {
                    ui.heading("Shortcuts and usage");
                    // its columns kept (no wrapping), scrolled both ways when larger than the window (a large font)
                    let (max_w, max_h) = if ui.ctx().viewport_id() != egui::ViewportId::ROOT {
                        (ui.available_width().max(200.0), (ui.available_height() - 40.0).max(120.0))
                    } else {
                        let screen = ctx.content_rect();
                        ((screen.width() - 80.0).max(200.0), (screen.height() - 160.0).max(120.0))
                    };
                    egui::ScrollArea::both()
                        .max_width(max_w)
                        .max_height(max_h)
                        .show(ui, |ui| ui.add(egui::Label::new(egui::RichText::new(&text).monospace()).extend()));
                    ui.horizontal(|ui| {
                        if ui.button("Customize key bindings...").clicked() {
                            open_kb = true;
                        }
                        ui.button("Close").clicked()
                    })
                    .inner
                });
            if open_kb {
                self.help_popup = false;
                self.settings.open_keybindings();
            } else if m.inner || m.should_close() {
                self.help_popup = false;
            }
        }
    }

    /// --measure-startup and --screenshot (of the main window and of the `detached` ones).
    fn measurements(&mut self, ui: &Ui, detached: &[ViewportId]) {
        let ctx = ui.ctx();
        if self.frame == 1 && self.startup.first_frame_ms.is_none() {
            // the second frame starts once the first one is on the screen
            let ms = self.t0.elapsed().as_secs_f64() * 1000.0;
            self.startup.first_frame_ms = Some(ms);
            if self.opts.measure_startup {
                let s = &self.startup;
                println!(
                    "startup (ms since process start): gdal {:.0} | window+wgpu {:.0} | first frame {:.0}",
                    s.gdal_ms, s.window_ms, ms
                );
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }
        // --roi: set when the first layer opened; a layer of --layer made active after it cleared it (the ROI is
        // the previous grid's): set again, on the active layer's grid, once they are all open
        if !self.cli_roi_again
            && (self.opts.roi.is_some() || !self.opts.roi_polygon.is_empty())
            && self.opts.extra_layers.is_empty()
            && self.opening.is_none()
            && self.session.as_ref().is_some_and(|s| s.ready_ms.is_some())
        {
            self.cli_roi_again = true;
            if self.series.roi_rect.is_none() {
                if let Some(r) = self.opts.roi {
                    self.set_roi_rect(r);
                } else {
                    self.set_roi_polygon(vec![self.opts.roi_polygon.clone()]);
                }
            }
        }
        if let Some(path) = self.opts.screenshot.clone().filter(|_| !self.opts.profile_tour) {
            // the series ready, and the basemap's tiles if asked for (none loading, the map placed)
            let web_ready = self.opts.web_layers.is_empty()
                || self.web.cli_done && self.web_ready() && self.vector_loads.is_empty();
            let basemap_ready = self.opts.basemap.is_none()
                || !self.basemap.why.is_empty()
                || self.basemap.b.as_ref().is_some_and(|b| b.has_map() && b.loads() > 0 && b.inflight() == 0);
            // a Zeit run asked for: done, its maps loaded
            let zeit_ready = !self.opts.zeit_run || self.zeit.runs_settled();
            // layers drawn as embeddings: the images of their dates made
            let emb_ready = self.state_embeddings_settled();
            // the results shown at full resolution
            let max_tex = self.render_state.device.limits().max_texture_dimension_2d as usize;
            let zeit_ready = zeit_ready
                && !self
                    .zeit
                    .results
                    .iter()
                    .any(|r| r.visible && (r.tw < r.w || r.th < r.h) && r.w.max(r.h) <= max_tex);
            // a view asked for: its full-resolution tiles drawn
            let tiles_ready =
                self.opts.view.is_none() || self.session.as_ref().is_some_and(|s| s.tiles.inflight() == 0);
            // an ROI asked for: its series read
            let roi_ready = self.opts.roi.is_none() && self.opts.roi_polygon.is_empty() || self.series.roi.complete();
            // --pin: their series read from the files (a remote series takes seconds)
            let pins_ready = self.series.pins.iter().all(|p| p.exact);
            // --layer: every one open and its overview read
            let layers_ready = self.opts.extra_layers.is_empty()
                && self.opening.is_none()
                && self.layers.iter().all(|l| l.session.as_ref().is_none_or(|s| s.s.overview.complete()));
            let stac_ready = self.opts.stac.is_none()
                || self.stac.settled()
                    && !self.stac.open_after
                    && !self.stac.composite_after
                    && self.emb_downloads.iter().all(|d| d.opened || d.ended.is_some());
            let calc_ready = !self.opts.calc_run
                || !self.calc.run_pending && self.emb_downloads.iter().all(|d| d.opened || d.ended.is_some());
            let ml_ready = !self.ml.open || self.ml.check.settled() && self.ml.method_settled();
            let waits = [
                ("the series", self.session.as_ref().is_some_and(|s| s.ready_ms.is_some())),
                ("the project", !self.project.restoring()),
                ("the composite", self.composite_settled()),
                ("the layers", layers_ready),
                ("--embedding-view", self.opts.embedding_view.is_none()),
                ("the basemap", basemap_ready),
                ("the web layers", web_ready),
                ("--alerts", self.alerts_settled()),
                ("the Zeit run", zeit_ready),
                ("the embeddings", emb_ready),
                ("the ROI's series", roi_ready),
                ("the pins' series", pins_ready),
                ("the view's tiles", tiles_ready),
                ("the trend test", self.trend_test_settled()),
                ("the vector layers", self.vectors_settled()),
                ("the bands", self.bands_settled()),
                ("the radar series", self.radar_time_settled()),
                ("the atlas", self.atlas_settled()),
                ("the cube", self.cube_settled()),
                ("the terrain", self.terrain_settled()),
                ("--stac", stac_ready),
                ("--calc-run", calc_ready),
                ("--window", self.windows_settled()),
                ("the classifier", ml_ready),
            ];
            let ready = waits.iter().all(|w| w.1);
            // a screenshot that never comes says what it waits for
            if !ready && !self.screenshot_asked {
                let (since, said) = *self.screenshot_wait.get_or_insert((Instant::now(), 0.0));
                let waited = since.elapsed().as_secs_f64();
                if waited - said >= 30.0 {
                    let what: Vec<&str> = waits.iter().filter(|w| !w.1).map(|w| w.0).collect();
                    eprintln!("--screenshot: {waited:.0} s waiting for {}", what.join(", "));
                    self.screenshot_wait = Some((since, waited));
                }
            }
            if ready && !self.screenshot_asked && self.frame > 30 {
                self.screenshot_asked = true;
                self.shots_pending += 1;
                ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
                // eframe takes no screenshots of immediate viewports (its windows of their own): the map panel's
                // target, read back from the GPU, shows what the detached map drew
                if !detached.is_empty()
                    && let Some((w, h, rgba)) = self.gpu.as_ref().and_then(|g| g.read_target(0))
                    && let Err(e) = image::save_buffer(
                        path.with_extension("detached.png"),
                        &rgba,
                        w,
                        h,
                        image::ExtendedColorType::Rgba8,
                    )
                {
                    eprintln!("{e}");
                }
            }
            if let Some(img) = screenshot_event(ui, ViewportId::ROOT) {
                save_png(&img, &path);
                self.shots_pending -= 1;
                if let Some(s) = &self.session {
                    println!(
                        "open {:.0} ms, overview read {:.0} ms, ready in {:.0} ms (statistics {:.1} ms, GPU {:.1}); {}",
                        s.open_ms,
                        s.s.overview.build_seconds().unwrap_or(0.0) * 1000.0,
                        s.ready_ms.unwrap_or(0.0),
                        s.stats.as_ref().map_or(0.0, |st| st.ms),
                        s.stats.as_ref().map_or(0.0, |st| st.gpu_ms),
                        self.perf.summary().map_or(String::new(), |(a, b, c)| format!(
                            "frame CPU p50 {a:.2} p95 {b:.2} max {c:.2} ms"
                        ))
                    );
                }
            }
            if self.screenshot_asked && self.shots_pending == 0 {
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
            if self.screenshot_asked {
                ctx.request_repaint();
            }
        }
    }

    /// Cancels background tasks, searches, exports and cache reads, and waits briefly for them to stop.
    pub(crate) fn shutdown_jobs(&mut self) {
        janus_cache::begin_shutdown();
        for j in &self.zeit.jobs {
            j.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        self.stac.cancel_search();
        for j in &self.exports {
            j.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(s) = &self.session {
            s.s.full_res.abandon();
            s.s.overview.abandon();
        }
        for l in &self.layers {
            if let Some(s) = &l.session {
                s.s.full_res.abandon();
                s.s.overview.abandon();
            }
        }
        crate::downloads::wake();
        let any_running = || {
            self.zeit.jobs.iter().any(|j| j.status.lock().unwrap().state == crate::zeit::JobState::Running)
                || self.exports.iter().any(|j| j.state() == crate::exports::ExportState::Running)
        };
        if any_running() {
            let deadline = Instant::now() + std::time::Duration::from_millis(500);
            while any_running() && Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
        }
    }
}

/// The tabs dragged out of the dock into floating windows (egui_dock's): taken out, to become windows of their own.
fn floating_tabs(dock: &mut DockState<Tab>) -> Vec<Vec<Tab>> {
    let surfaces: Vec<SurfaceIndex> =
        dock.iter_surfaces_indexed().filter(|(i, s)| !i.is_main() && !s.is_empty()).map(|(i, _)| i).collect();
    let mut out = Vec::new();
    for i in surfaces.into_iter().rev() {
        let tabs: Vec<Tab> = dock[i].tabs().copied().collect();
        dock.remove_surface(i);
        if !tabs.is_empty() {
            out.push(tabs);
        }
    }
    out
}

/// Where the menu bar's top menus are, by label: the buttons' rectangles of the last frame (the self-test points
/// the pointer at them).
pub(crate) fn bar_menu_rects(ctx: &egui::Context) -> Vec<(String, egui::Rect)> {
    ctx.data(|d| d.get_temp::<Vec<(String, egui::Rect)>>(Id::new("bar menu rects"))).unwrap_or_default()
}

/// Is one of the menu bar's top menus open?
pub(crate) fn bar_menu_open(ctx: &egui::Context) -> Option<String> {
    let ids = ctx.data(|d| d.get_temp::<Vec<(String, Id)>>(Id::new("bar menu ids"))).unwrap_or_default();
    ids.into_iter().find(|(_, id)| egui::Popup::is_id_open(ctx, *id)).map(|(l, _)| l)
}

/// A top menu of the menu bar. egui opens a menu only by a click; as in the desktop's menu bars, once one of the
/// bar's menus is open, hovering another one opens that one in its place (and, with none open, hovering does
/// nothing).
fn bar_menu<R>(ui: &mut Ui, label: &str, add_contents: impl FnOnce(&mut Ui) -> R) -> egui::InnerResponse<Option<R>> {
    let ctx = ui.ctx().clone();
    let (ids_key, rects_key) = (Id::new("bar menu ids"), Id::new("bar menu rects"));
    let was_open = bar_menu_open(&ctx);
    let r = ui.menu_button(label, add_contents);
    let id = egui::Popup::default_response_id(&r.response);
    ctx.data_mut(|d| {
        let ids = d.get_temp_mut_or_default::<Vec<(String, Id)>>(ids_key);
        match ids.iter_mut().find(|(l, _)| l == label) {
            Some(e) => e.1 = id,
            None => ids.push((label.to_owned(), id)),
        }
        let rects = d.get_temp_mut_or_default::<Vec<(String, egui::Rect)>>(rects_key);
        match rects.iter_mut().find(|(l, _)| l == label) {
            Some(e) => e.1 = r.response.rect,
            None => rects.push((label.to_owned(), r.response.rect)),
        }
    });
    if was_open.is_some_and(|l| l != label) && r.response.hovered() && !egui::Popup::is_id_open(&ctx, id) {
        egui::Popup::open_id(&ctx, id);
        ctx.request_repaint();
    }
    r
}

impl eframe::App for JanusApp {
    /// Translucent panels: nothing under them (the theme's clear colour, alpha 0).
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        theme::clear_color()
    }

    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.state.wake_for_inbox(ctx);
    }

    fn raw_input_hook(&mut self, _ctx: &egui::Context, raw: &mut egui::RawInput) {
        self.shots_input(raw);
        self.state.roi_edit_test_input(raw);
    }

    fn ui(&mut self, ui: &mut Ui, frame: &mut eframe::Frame) {
        let start = Instant::now();
        let ctx = ui.ctx().clone();
        let s = &mut self.state;
        s.perf.last_cpu = frame.info().cpu_usage;
        crate::title_bar::set_main_window(frame);
        let detached: Vec<ViewportId> = self.windows.iter().map(|w| w.id).collect();
        s.measurements(ui, &detached);
        s.map.prev_pointer_panel = s.map.pointer_panel.take();
        s.pump_settings(&ctx);
        // the calculator's reads on the processing threads (eight at most, as GDAL's VRT reads were)
        janus_cube::calc::eval::set_threads(s.processing_threads().min(8));
        s.pump(&ctx);
        s.pump_basemap(&ctx);
        s.pump_composite(&ctx);
        s.pump_zeit(&ctx);
        s.pump_inbox(&ctx);
        s.pump_transect(&ctx);
        s.pump_cube(&ctx);
        s.pump_terrain();
        s.pump_vectors(&ctx);
        s.pump_canvas(&ctx);
        s.pump_vector_gpu(&ctx);
        s.pump_attributes(&ctx);
        s.pump_interpretation(&ctx);
        s.pump_embeddings(&ctx);
        s.pump_embedding_downloads(&ctx);
        s.pump_stac(&ctx);
        s.pump_calculator(&ctx);
        s.pump_validation(&ctx);
        s.pump_animation(&ctx);
        s.pump_cube_export(&ctx);
        s.pump_chips(&ctx);
        s.pump_provenance();
        s.pump_project(&ctx);
        s.pump_crash_test();
        s.pump_welcome(&ctx);
        s.pump_zeit_jobs(&ctx);
        s.pump_trend_test();
        s.pump_ml();
        s.pump_notices(&ctx);
        s.publish_progress(&ctx);
        s.pump_layer_jobs(&ctx);
        if s.opening.is_none() && !s.pending_opens.is_empty() {
            let next = s.pending_opens.remove(0);
            s.open_inputs(next, true, &ctx);
        }
        s.scripted_zeit_run(&ctx);
        let rc = if s.opts.dump_golden.is_some() {
            s.golden_step(&ctx)
        } else if s.opts.selftest_composite {
            s.composite_selftest_step(&ctx)
        } else if s.opts.selftest_reproject {
            s.reproject_selftest_step(&ctx)
        } else if s.opts.selftest_ui {
            s.ui_selftest_step(&ctx)
        } else if s.opts.shots.is_some() {
            s.shots_step(&ctx)
        } else if s.opts.selftest_multidim {
            s.multidim_selftest_step(&ctx)
        } else if s.opts.selftest_embeddings_ui {
            s.embeddings_test_step(&ctx)
        } else if s.opts.measure_vectors {
            s.measure_vectors_step(&ctx)
        } else if s.opts.measure_cube {
            s.measure_cube_step(&ctx)
        } else if s.opts.profile_tour {
            s.tour_step(&ctx)
        } else {
            None
        };
        if let Some(rc) = rc {
            EXIT_CODE.store(rc, std::sync::atomic::Ordering::Relaxed);
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        let keys = s.shortcuts(&ctx);
        // files dropped on the window open as a new layer (several files: one series of them; with Shift, a layer
        // each)
        let (dropped, shift): (Vec<String>, bool) = ctx.input(|i| {
            let f = i.raw.dropped_files.iter().map(|f| f.path().to_string_lossy().into_owned());
            (f.collect(), i.modifiers.shift)
        });
        if !dropped.is_empty() {
            // with Shift, as before: each dropped file a layer of its own (else they make one series)
            if shift && dropped.len() > 1 {
                for f in dropped {
                    s.pending_opens.push(vec![f]);
                }
            } else {
                s.open_inputs(dropped, true, &ctx);
            }
        }

        let mut act = MenuAction::default();
        let perf_shown = self.dock.find_tab(&Tab::Performance).is_some();
        egui::Panel::top("menu")
            .frame(theme::menu_bar_frame(ui.style()))
            .show(ui, |ui| act = self.state.menu(ui, perf_shown));
        egui::Panel::bottom("status")
            .frame(theme::status_bar_frame(ui.style()))
            .show(ui, |ui| self.state.status_bar_ui(ui));
        let asked = self.state.palette_ui(&ctx);
        act.reset_layout |= asked.reset_layout;
        act.toggle_performance |= asked.toggle_performance;
        act.toggle_zen_mode |= asked.toggle_zen_mode || keys.toggle_zen_mode;
        act.focus_layers |= asked.focus_layers || keys.focus_layers;
        if act.toggle_zen_mode {
            if let Some(prev) = self.zen_layout.take() {
                self.dock = prev;
            } else {
                self.zen_layout = Some(self.dock.clone());
                self.dock = DockState::new(vec![Tab::Map]);
            }
        }
        if act.focus_layers {
            if let Some(prev) = self.zen_layout.take() {
                self.dock = prev;
            }
            if let Some(loc) = self.dock.find_tab(&Tab::Layers) {
                let _ = self.dock.set_active_tab(loc);
            }
        }
        if act.toggle_performance {
            // the Performance panel, off by default, as a tab next to Display
            match self.dock.find_tab(&Tab::Performance) {
                Some(p) => {
                    self.dock.remove_tab(p);
                }
                None => {
                    if let Some(p) = self.dock.find_tab(&Tab::Display) {
                        self.dock.set_focused_node_and_surface(p.node_path());
                    }
                    self.dock.push_to_focused_leaf(Tab::Performance);
                }
            }
        }
        self.shots_dock(&ctx);
        let cmd = self.state.layout_cmd.take();
        if cmd == Some(LayoutCmd::Scramble)
            && let Some(p) = self.dock.find_tab(&Tab::Display)
        {
            // Display in a window of its own, as when dragged out
            if let Some(h) = home_of(self.dock.main_surface(), Tab::Display, &[]) {
                self.homes.insert(Tab::Display, h);
            }
            self.dock.remove_tab(p);
            self.window_count += 1;
            let id = ViewportId::from_hash_of(("janus window", self.window_count));
            self.windows.push(Detached { id, dock: DockState::new(vec![Tab::Display]), at: None });
        }
        let from_window = std::mem::take(&mut self.reset_from_window);
        if act.reset_layout || keys.reset_layout || from_window || cmd == Some(LayoutCmd::Reset) {
            self.dock = default_layout();
            self.series_layout = None;
            self.zen_layout = None;
            self.state.chips_in_dock = false;
            for w in self.windows.drain(..) {
                drop(w);
            }
            self.homes.clear();
            // the floating windows (Exports, Tasks, Log, Settings) back to their first place and size
            ctx.memory_mut(|m| m.reset_areas());
            ctx.data_mut(|d| d.clear());
            crate::panels::set_inline_windows(
                &ctx,
                self.state.opts.shots.is_some() || self.state.opts.screenshot.is_some(),
            );
            crate::panels::set_window_icon(&ctx, crate::window_icon());
        }
        if std::mem::take(&mut self.state.want_interp_layout) {
            self.interpretation_layout(&ctx);
        }
        if self.state.opts.selftest_ui {
            let node = |t: Tab| self.dock.find_tab(&t).filter(|p| p.surface.is_main()).map(|p| format!("{:?}", p.node));
            let exports = ctx.memory(|m| m.area_rect(egui::Id::new("Exports"))).or_else(|| {
                crate::panels::detached_viewport(&ctx, egui::Id::new("Exports"))
                    .map(|(_, s)| egui::Rect::from_min_size(egui::Pos2::ZERO, s))
            });
            self.state.layout_report = LayoutReport {
                display: node(Tab::Display),
                layers: node(Tab::Layers),
                map: node(Tab::Map),
                series_panels: false,
                attributes: None,
                detached: self.windows.len(),
                exports,
            };
        }
        self.series_panels();
        if self.state.opts.selftest_ui {
            self.state.layout_report.series_panels = self.dock.find_tab(&Tab::TimeSeries).is_some();
        }
        // the panels shown for a while, each as a tab next to the first of its neighbours there (else below the
        // map): Embeddings next to Display, Analysis and the transect next to the time series, Validation and
        // Interpretation next to the statistics, the attribute table next to the time series
        let s = &self.state;
        // Analysis with the series' panels (on from the start: there whenever a series is open)
        let series_open = s.layers.iter().any(|l| !l.canvas);
        let mut shown = vec![
            (Tab::Embeddings, s.show_embeddings, &[Tab::Display][..]),
            (Tab::Analysis, s.analysis.show && series_open, &[Tab::TimeSeries][..]),
            (Tab::Validation, s.val.show, &[Tab::Statistics, Tab::Interpretation, Tab::Attributes][..]),
            (Tab::Interpretation, s.labels.show, &[Tab::Statistics, Tab::Validation, Tab::Attributes][..]),
            (Tab::Transect, s.transect.on, &[Tab::TimeSeries][..]),
            (
                Tab::Attributes,
                s.attr_table.show,
                &[Tab::TimeSeries, Tab::Analysis, Tab::Interpretation, Tab::Validation][..],
            ),
        ];
        if s.chips_in_dock {
            // the Chips panel as a tab, next to the map, while its layout is in use (else it is a window)
            shown.push((Tab::Chips, s.val.show_chips, &[Tab::Map][..]));
        }
        for (tab, on, near) in shown {
            // a panel in a window of its own is shown there: not docked again in the main window
            let window = self.windows.iter().position(|w| w.dock.find_tab(&tab).is_some());
            match (self.dock.find_tab(&tab), window) {
                (None, None) if on => {
                    // Analysis behind the time series unless asked for (its focus brings it to the front)
                    let behind = tab == Tab::Analysis;
                    let front =
                        behind.then(|| self.dock.find_tab(&Tab::TimeSeries).filter(|p| p.surface.is_main())).flatten();
                    dock_near(&mut self.dock, tab, near);
                    if let Some(p) = front {
                        let _ = self.dock.set_active_tab(p);
                    }
                }
                (Some(p), _) if !on => {
                    self.dock.remove_tab(p);
                }
                (None, Some(i)) if !on => {
                    let w = &mut self.windows[i];
                    if let Some(p) = w.dock.find_tab(&tab) {
                        w.dock.remove_tab(p);
                    }
                }
                _ => {}
            }
        }
        // a tab of the Validation panel asked for (the menu), the attribute table of a layer: the panel in front
        if self.state.val.select_tab.is_some()
            && let Some(p) = self.dock.find_tab(&Tab::Validation)
        {
            let _ = self.dock.set_active_tab(p);
        }
        if std::mem::take(&mut self.state.attr_table.focus)
            && let Some(p) = self.dock.find_tab(&Tab::Attributes)
        {
            let _ = self.dock.set_active_tab(p);
        }
        if std::mem::take(&mut self.state.analysis.focus)
            && let Some(p) = self.dock.find_tab(&Tab::Analysis)
        {
            let _ = self.dock.set_active_tab(p);
        }
        if self.state.opts.selftest_ui {
            self.state.layout_report.attributes =
                self.dock.find_tab(&Tab::Attributes).filter(|p| p.surface.is_main()).map(|p| format!("{:?}", p.node));
        }
        // new map panels to the right of the main map (splitting its area); those closed by a key or the menu
        for id in std::mem::take(&mut self.state.views_added) {
            match self.dock.find_tab(&Tab::Map) {
                Some(p) => {
                    let surface = &mut self.dock[p.surface];
                    surface.split_right(p.node, 0.5, vec![Tab::MapView(id)]);
                }
                None => self.dock.push_to_focused_leaf(Tab::MapView(id)),
            }
        }
        for id in std::mem::take(&mut self.state.views_closed) {
            if let Some(p) = self.dock.find_tab(&Tab::MapView(id)) {
                self.dock.remove_tab(p);
            }
            for w in &mut self.windows {
                if let Some(p) = w.dock.find_tab(&Tab::MapView(id)) {
                    w.dock.remove_tab(p);
                }
            }
            self.state.close_map_view(id);
        }
        let style = theme::dock_style(ui.style());
        // the main window's areas before a tab may be dragged out of it: where it goes back to
        let before = self.dock.main_surface().clone();
        egui::CentralPanel::default().frame(egui::Frame::new()).show(ui, |ui| {
            DockArea::new(&mut self.dock)
                .id(Id::new("main dock"))
                .style(style.clone())
                .show_leaf_collapse_buttons(false)
                .show_leaf_close_all_buttons(false)
                .show_inside(ui, &mut Tabs { s: &mut self.state });
            self.new_view_button(ui);
        });

        // (both taken)
        let terrain = std::mem::take(&mut self.state.terrain_view.own_window);
        if std::mem::take(&mut self.state.cube_view.own_window) || terrain {
            self.detach_tab(Tab::Analysis);
        }

        // tabs dragged out of the window: windows of their own, to take to another screen
        let floating = floating_tabs(&mut self.dock);
        let origin = ctx.input(|i| i.viewport().outer_rect.map(|r| r.min)).unwrap_or_default();
        let pointer = ctx.input(|i| i.pointer.latest_pos()).unwrap_or_default();
        for group in floating {
            for &t in &group {
                if let Some(h) = home_of(&before, t, &group) {
                    self.homes.insert(t, h);
                }
            }
            self.window_count += 1;
            let id = ViewportId::from_hash_of(("janus window", self.window_count));
            let mut dock = DockState::new(vec![group[0]]);
            for &t in &group[1..] {
                dock.push_to_first_leaf(t);
            }
            self.windows.push(Detached {
                id,
                dock,
                at: Some(origin + (pointer - egui::Pos2::ZERO) - egui::vec2(40.0, 12.0)),
            });
        }
        let mut back = Vec::new();
        let state = &mut self.state;
        let mut reset = false;
        let mut zen = false;
        let mut focus_layers = false;
        self.windows.retain_mut(|w| {
            let title = w.dock.iter_all_tabs().map(|(_, t)| t.title()).collect::<Vec<_>>().join(", ");
            let mut builder = ViewportBuilder::default()
                .with_title(format!("Janus - {title}"))
                .with_inner_size([900.0, 640.0])
                .with_icon(crate::window_icon());
            if let Some(at) = w.at.take() {
                builder = builder.with_position(at);
            }
            let style = style.clone();
            let closed = ctx.show_viewport_immediate(w.id, builder, |ui, _class| {
                // the window's keys: each window has its own keyboard (the map's shortcuts work where the map is)
                let k = state.shortcuts(ui.ctx());
                reset |= k.reset_layout;
                zen |= k.toggle_zen_mode;
                focus_layers |= k.focus_layers;
                egui::CentralPanel::default().frame(egui::Frame::new()).show(ui, |ui| {
                    let mut tabs = Tabs { s: state };
                    DockArea::new(&mut w.dock)
                        .id(Id::new(("window dock", w.id)))
                        .style(style.clone())
                        .show_leaf_collapse_buttons(false)
                        .show_leaf_close_all_buttons(false)
                        .show_inside(ui, &mut tabs);
                });
                ui.input(|i| i.viewport().close_requested())
            });
            // a window closed (or emptied): its panels go back to the main window
            let tabs: Vec<Tab> = w.dock.iter_all_tabs().map(|(_, t)| *t).collect();
            if closed || tabs.is_empty() {
                back.extend(tabs);
                return false;
            }
            true
        });
        for t in back {
            let home = self.homes.remove(&t);
            dock_back(&mut self.dock, t, home);
        }
        self.reset_from_window |= reset;
        if zen {
            if let Some(prev) = self.zen_layout.take() {
                self.dock = prev;
            } else {
                self.zen_layout = Some(self.dock.clone());
                self.dock = DockState::new(vec![Tab::Map]);
            }
        }
        if focus_layers {
            if let Some(prev) = self.zen_layout.take() {
                self.dock = prev;
            }
            if let Some(loc) = self.dock.find_tab(&Tab::Layers) {
                let _ = self.dock.set_active_tab(loc);
            }
        }
        // every map drawn: the pointer off them all with pins made, the chart shows the pins alone
        self.state.end_frame_hover();

        self.state.settings_ui(&ctx);
        self.state.popups(&ctx);
        self.state.welcome_window(&ctx);
        self.state.series_tool_windows(&ctx);
        self.state.properties_window(&ctx);
        self.state.vector_style_window(&ctx);
        self.state.ard_window(&ctx);
        self.state.stac_window(&ctx);
        self.state.climate_window(&ctx);
        self.state.web_window(&ctx);
        self.state.pump_areas();
        self.state.series_windows(&ctx);
        self.state.vrt_window(&ctx);
        self.state.apply_windows(&ctx);
        self.state.class_flows_window(&ctx);
        self.state.tasks_window(&ctx);
        self.state.provenance_window(&ctx);
        self.state.history_window(&ctx);
        self.state.project_confirm_window(&ctx);
        self.state.exports_window(&ctx);
        self.state.chips_window(&ctx);
        self.state.export_dialog(&ctx);
        self.state.save_run_dialog(&ctx);
        self.state.animation_dialog(&ctx);
        self.state.cube_export_dialog(&ctx);
        self.state.log_window(&ctx);
        self.state.notices_ui(&ctx);
        self.state.goto_ui(&ctx);
        self.state.paste_window(&ctx);
        // what this frame changed, a step to undo
        self.state.pump_undo(&ctx);
        self.shots_frame_end(&ctx);
        // the layout kept, every few seconds when it changed (not for the tests)
        if self.layout_checked.elapsed().as_secs_f64() > 3.0 && !self.state.settings.no_save {
            self.layout_checked = Instant::now();
            if let Some(text) = layout_text(self.kept_layout())
                && text != self.layout_saved
            {
                let _ = std::fs::create_dir_all(crate::settings::app_data_dir());
                if std::fs::write(layout_path(), &text).is_ok() {
                    self.layout_saved = text;
                }
            }
        }
        let s = &mut self.state;
        if s.frame == 1 && s.opts.maximize {
            ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(true));
        }
        // an interactive run (maximized: not the tests and screenshots) asks GitHub for a newer version
        if s.frame == 1 && s.opts.maximize && s.settings.s.check_updates {
            s.update.check_at_start(&ctx);
        }
        s.perf.push(start.elapsed().as_secs_f64() * 1000.0);
        s.frame += 1;
        if s.frame <= 2 || s.opts.screenshot.is_some() && !s.screenshot_asked {
            ctx.request_repaint();
        }
    }

    fn on_exit(&mut self) {
        // (what is still under way after it ends with the process: main's fast_exit)
        self.state.shutdown_jobs();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tabs_taken_out_leave_a_tab_in_front() {
        // Analysis in front of the time series, kept without it
        let mut d = DockState::new(vec![Tab::Map]);
        let s = d.main_surface_mut();
        let [_, b] = s.split_below(egui_dock::NodeIndex::root(), 0.6, vec![Tab::TimeSeries, Tab::Analysis]);
        s[b].get_leaf_mut().unwrap().active = egui_dock::TabIndex(1);
        let kept = filter_tabs(&d, |t| !transient(t));
        let leaf = kept.main_surface().iter().filter_map(|n| n.get_leaf()).find(|l| l.tabs == [Tab::TimeSeries]);
        assert_eq!(leaf.unwrap().active.0, 0);
        // the tab in front kept: still in front, after the ones before it went out
        let mut d = DockState::new(vec![Tab::Analysis, Tab::Transect, Tab::TimeSeries, Tab::Statistics]);
        d.main_surface_mut()[egui_dock::NodeIndex::root()].get_leaf_mut().unwrap().active = egui_dock::TabIndex(2);
        retain_tabs(&mut d, |t| !transient(t));
        let leaf = d.main_surface().iter().find_map(|n| n.get_leaf()).unwrap();
        assert_eq!(leaf.tabs[leaf.active.0], Tab::TimeSeries);
    }

    #[test]
    fn a_layout_kept_with_its_tab_in_front_out() {
        // kept by 1.3.0 with Analysis in front of the time series: the series panel's tab index past its only tab
        let text = r#"{"surfaces":[{"Main":{"nodes":[{"Horizontal":{"rect":{"min":{"x":0.0,"y":27.0},"max":{"x":2560.0,"y":1369.0}},"fraction":0.21,"fully_collapsed":false,"collapsed_leaf_count":0}},{"Vertical":{"rect":{"min":{"x":0.0,"y":27.0},"max":{"x":537.0,"y":1369.0}},"fraction":0.42,"fully_collapsed":false,"collapsed_leaf_count":0}},{"Vertical":{"rect":{"min":{"x":538.0,"y":27.0},"max":{"x":2560.0,"y":1369.0}},"fraction":0.64,"fully_collapsed":false,"collapsed_leaf_count":0}},{"Leaf":{"rect":{"min":{"x":0.0,"y":27.0},"max":{"x":537.0,"y":590.0}},"viewport":{"min":{"x":0.0,"y":51.0},"max":{"x":537.0,"y":590.0}},"tabs":["Layers","Files"],"active":0,"scroll":0.0,"collapsed":false,"tab_bar_hidden":false}},{"Leaf":{"rect":{"min":{"x":0.0,"y":591.0},"max":{"x":537.0,"y":1369.0}},"viewport":{"min":{"x":0.0,"y":615.0},"max":{"x":537.0,"y":1369.0}},"tabs":["Display"],"active":0,"scroll":0.0,"collapsed":false,"tab_bar_hidden":false}},{"Leaf":{"rect":{"min":{"x":538.0,"y":27.0},"max":{"x":2560.0,"y":885.0}},"viewport":{"min":{"x":538.0,"y":51.0},"max":{"x":2560.0,"y":885.0}},"tabs":["Map"],"active":0,"scroll":0.0,"collapsed":false,"tab_bar_hidden":false}},{"Horizontal":{"rect":{"min":{"x":538.0,"y":886.0},"max":{"x":2560.0,"y":1369.0}},"fraction":0.66,"fully_collapsed":false,"collapsed_leaf_count":0}},"Empty","Empty","Empty","Empty","Empty","Empty",{"Leaf":{"rect":{"min":{"x":538.0,"y":886.0},"max":{"x":1872.0,"y":1369.0}},"viewport":{"min":{"x":538.0,"y":910.0},"max":{"x":1872.0,"y":1369.0}},"tabs":["TimeSeries"],"active":1,"scroll":0.0,"collapsed":false,"tab_bar_hidden":false}},{"Leaf":{"rect":{"min":{"x":1873.0,"y":886.0},"max":{"x":2560.0,"y":1369.0}},"viewport":{"min":{"x":1873.0,"y":910.0},"max":{"x":2560.0,"y":1369.0}},"tabs":["Statistics"],"active":0,"scroll":0.0,"collapsed":false,"tab_bar_hidden":false}}],"focused_node":5,"collapsed":false,"collapsed_leaf_count":0}}],"focused_surface":0}"#;
        let d = parse_layout(text).unwrap();
        for leaf in d.main_surface().iter().filter_map(|n| n.get_leaf()) {
            assert!(leaf.active.0 < leaf.tabs.len(), "{:?}", leaf.tabs);
        }
    }

    /// Panels `out` taken out of `d` to windows of their own (their homes kept), then back in order `back`.
    fn out_and_back(d: &DockState<Tab>, out: &[Tab], back: &[Tab]) -> DockState<Tab> {
        let mut d = d.clone();
        let mut homes = HashMap::new();
        for &t in out {
            homes.insert(t, home_of(d.main_surface(), t, &[]).unwrap());
            let p = d.find_tab(&t).unwrap();
            d.remove_tab(p);
        }
        for &t in back {
            dock_back(&mut d, t, homes.remove(&t));
        }
        d
    }

    #[test]
    fn panels_back_from_their_windows_where_they_were() {
        let d = default_layout();
        let shape = dock_shape(&d);
        // alone in its area (the map, the time series, Display), or sharing a tab bar (Files)
        for t in [Tab::Map, Tab::Layers, Tab::Files, Tab::Display, Tab::TimeSeries, Tab::Statistics] {
            assert_eq!(dock_shape(&out_and_back(&d, &[t], &[t])), shape, "{t:?}");
        }
        // two out, back in either order
        let two = [Tab::Map, Tab::Display];
        assert_eq!(dock_shape(&out_and_back(&d, &two, &two)), shape);
        assert_eq!(dock_shape(&out_and_back(&d, &two, &[Tab::Display, Tab::Map])), shape);
        let two = [Tab::Map, Tab::TimeSeries];
        assert_eq!(dock_shape(&out_and_back(&d, &two, &[Tab::TimeSeries, Tab::Map])), shape);
        // the map beside a map panel: back left of it
        let mut d = default_layout();
        let p = d.find_tab(&Tab::Map).unwrap();
        d.main_surface_mut().split_right(p.node, 0.5, vec![Tab::MapView(2)]);
        assert_eq!(dock_shape(&out_and_back(&d, &[Tab::Map], &[Tab::Map])), dock_shape(&d));
        // the panels it was beside gone meanwhile: in the first area, not lost
        let d = out_and_back(&default_layout(), &[Tab::Display, Tab::Layers, Tab::Files], &[Tab::Display]);
        assert!(d.find_tab(&Tab::Display).is_some_and(|p| p.surface.is_main()));
    }
}
