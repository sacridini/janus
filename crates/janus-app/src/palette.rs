//! The command palette (Ctrl+K, also Ctrl+Shift+P): one search over what Janus does. The menus' items, the tools
//! (Zeit's, deep learning, the calculator), the display modes, the spectral indices the active layer has the bands
//! for, the open layers, the panels: typed words matched anywhere in a command's name, category and description
//! (letters in order for a short query), the commands used last first. The commands call the same methods as the
//! menus; one that cannot run now is listed with the reason.

use egui::{Align, Color32, Key, Layout, RichText, Sense};
use janus_gpu::Mode;

use crate::app::State;
use crate::display::{MODE_ORDER, mode_name_of};

/// The commands kept in the recent list.
const RECENT: usize = 12;

/// What a command does.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Cmd {
    History,
    OpenFiles,
    OpenFolder,
    OpenUrl,
    Stac,
    Climate,
    WebLayer,
    OpenSeparate,
    OpenVector,
    /// File > Open recent: one entry
    Recent(crate::settings::RecentEntry),
    ClearRecent,
    Export(usize),
    CloseActive,
    CloseAll,
    NewProject,
    OpenProject,
    SaveProject,
    SaveProjectAs,
    Undo,
    Redo,
    Settings,
    KeyBindings,
    Exit,
    Fit,
    NewMapView,
    CloseMapView,
    Swipe,
    Transect,
    Measure,
    StretchVisible,
    LayerProperties,
    ClearTransect,
    RoiPolygon,
    EditRoi,
    SaveRoi,
    ClearRoi,
    Analysis,
    Embeddings,
    Interpretation,
    AttributeTable,
    SelectByExpression,
    Exports,
    Performance,
    ResetLayout,
    Satellite,
    Play,
    FirstDate,
    LastDate,
    Tool(String),
    Calculator,
    Regularize,
    Speckle,
    Harmonize,
    Warp,
    BuildSeries,
    BuildVrt,
    SaveSeries,
    DeepLearning,
    TimeSeriesAnalysis,
    AnalysisReadyData,
    Tasks,
    Log,
    NewDesign,
    OpenValidation,
    CloseValidation,
    ValidationPanel,
    InterpretSample,
    Chips,
    InterpretationLayout,
    Accuracy,
    Applicability,
    Help,
    Updates,
    QgisPlugin,
    About,
    Mode(Mode),
    Index(String),
    Layer(usize),
    ZoomLayer(usize),
    Blend(janus_gpu::Blend),
    GoTo,
    PasteGeometry,
    Minimap,
    Lens,
    SavedView(String),
    GroupSelected,
    CopyStyle,
    PasteStyle,
    /// a vector layer's feature found by its label's text (the layer's id, the feature)
    Feature(u32, usize),
    ToggleZenMode,
    ZoomIn,
    ZoomOut,
    ZoomNative,
    ZoomSelectedLayer,
    ClearPins,
    PrevDateBig,
    NextDateBig,
    FocusLayers,
    SoloLayer,
    MoveLayerUp,
    MoveLayerDown,
    FieldDelineation,
}

/// Features found by their labels, at most.
const MAX_FEATURES: usize = 50;

/// The features last found by their labels: for what (the query, each layer's id and texts), and them (the layer's
/// id, the feature, its label, the score).
type Found = (String, Vec<(u32, usize)>, Vec<(u32, usize, String, i32)>);

/// The Validation menu's name (and its commands' category).
pub(crate) const VALIDATION: &str = "Validation & uncertainty";

/// A command as listed: its name, category, keys, a longer description, search keywords, and why it cannot run now
/// (None: it can).
pub(crate) struct Command {
    pub cmd: Cmd,
    pub label: String,
    pub category: String,
    pub keys: String,
    pub detail: String,
    pub keywords: &'static str,
    pub disabled: Option<String>,
}

impl Command {
    /// The key its use is remembered by (a layer's command by its name, not its place).
    fn key(&self) -> String {
        format!("{}/{}", self.category, self.label)
    }
}

/// What a command asks of the window's layout (the app's, not the state's).
#[derive(Default)]
pub(crate) struct LayoutAsk {
    pub reset_layout: bool,
    pub toggle_performance: bool,
    pub toggle_zen_mode: bool,
    pub focus_layers: bool,
}

#[derive(Default)]
pub struct PaletteUi {
    pub open: bool,
    query: String,
    /// the row picked with the arrows
    sel: usize,
    /// just opened: the field takes the keyboard
    focus: bool,
    /// a command chosen (tests): run at the next frame as if picked
    pub(crate) run_next: Option<String>,
    /// the features found by their labels for the query (searched once a query, not every frame)
    found: std::sync::Mutex<Option<Found>>,
}

impl PaletteUi {
    /// The text typed (--palette, tests).
    pub(crate) fn set_query(&mut self, text: &str) {
        self.query = text.to_string();
        self.sel = 0;
    }
}

/// How well `query` matches a command: each word of it in the name (best at a word's start), the category, the
/// description or the keywords; a short word may match the name's letters in order (`gtc`: Go to coordinate). None: a
/// word matches nowhere.
pub(crate) fn score(query: &str, label: &str, category: &str, detail: &str, keywords: &str) -> Option<i32> {
    let (label, category, detail, keywords) =
        (label.to_lowercase(), category.to_lowercase(), detail.to_lowercase(), keywords.to_lowercase());
    let mut total = 0;
    for w in query.to_lowercase().split_whitespace() {
        total += if let Some(at) = label.find(w) {
            let word_start = at == 0 || !label.as_bytes()[at - 1].is_ascii_alphanumeric();
            if at == 0 {
                100
            } else if word_start {
                80
            } else {
                50
            }
        } else if category.contains(w) {
            30
        } else if detail.contains(w) || keywords.contains(w) {
            20
        } else if w.chars().count() <= 6 && in_order(w, &label) {
            10
        } else {
            return None;
        };
    }
    // the shorter of two names that match alike first
    Some(total * 1000 - label.len() as i32)
}

/// The letters of `w` in `text`, in order.
fn in_order(w: &str, text: &str) -> bool {
    let mut it = text.chars();
    w.chars().all(|c| it.by_ref().any(|t| t == c))
}

impl State {
    /// Every command, as things stand: those that cannot run now with the reason.
    pub(crate) fn palette_commands(&self) -> Vec<Command> {
        use crate::keybindings::Action;
        let mut out = Vec::new();
        let has = self.session.is_some();
        let no_series = || Some("open a series first".to_string());
        let need = |ok: bool, why: &str| (!ok).then(|| why.to_string());
        macro_rules! add {
            ($cmd:expr, $cat:expr, $label:expr, $keys:expr, $disabled:expr $(,)?) => {{
                out.push(Command {
                    cmd: $cmd,
                    label: $label.into(),
                    category: $cat.into(),
                    keys: $keys,
                    detail: String::new(),
                    keywords: "",
                    disabled: $disabled,
                });
                out.last_mut().unwrap()
            }};
        }
        let series = if has { None } else { no_series() };
        // what works on the series, off while the map is in a vector layer's CRS (the map's own commands stay)
        let blocked = self.series_blocked();
        let series_only = blocked.clone().or_else(|| series.clone());
        // File
        add!(Cmd::OpenFiles, "File", "Open file(s)...", self.kb_label(Action::OpenFiles), None);
        add!(Cmd::OpenFolder, "File", "Open folder...", self.kb_label(Action::OpenFolder), None);
        add!(Cmd::OpenUrl, "File", "Open URL (COG, S3, GCS)...", self.kb_label(Action::OpenUrl), None);
        add!(Cmd::Stac, "File", "Search STAC catalog...", self.kb_label(Action::OpenStac), None);
        add!(Cmd::Climate, "File", "Climate data...", self.kb_label(Action::OpenClimate), None);
        add!(
            Cmd::WebLayer,
            "File",
            "Add web layer (WMS, WMTS, WFS, OGC API)...",
            self.kb_label(Action::OpenWebLayer),
            None,
        );
        add!(Cmd::OpenSeparate, "File", "Open files as separate layers...", String::new(), None);
        add!(Cmd::OpenVector, "File", "Open vector file...", String::new(), None);
        // one command per recent file; the label is the key it is remembered by, so it names the folder too when
        // two files are called alike
        let recent = &self.settings.s.recent_files;
        for (e, label) in recent.iter().zip(crate::recent::recent_labels(recent)) {
            let gone = crate::recent::recent_missing(e).map(|p| format!("not found: {p}"));
            add!(Cmd::Recent(e.clone()), "File", &format!("Open recent: {label}"), String::new(), gone);
        }
        add!(
            Cmd::ClearRecent,
            "File",
            "Clear recent files",
            String::new(),
            need(!recent.is_empty(), "nothing opened yet"),
        );
        add!(Cmd::Export(1), "File", "Export map as PNG...", self.kb_label(Action::ExportPng), series.clone());
        add!(
            Cmd::Export(2),
            "File",
            "Export values as GeoTIFF...",
            self.kb_label(Action::ExportValues),
            series_only.clone(),
        );
        let geo = self.session.as_ref().is_some_and(|s| s.info.geo_transform.is_some());
        add!(
            Cmd::Export(3),
            "File",
            "Export rendered view as GeoTIFF...",
            self.kb_label(Action::ExportRenderedView),
            need(geo, "a georeferenced series"),
        );
        add!(
            Cmd::Export(5),
            "File",
            "Export animation (GIF, MP4, WebM)...",
            self.kb_label(Action::ExportAnimation),
            series_only.clone(),
        );
        add!(Cmd::NewProject, "File", "New project", self.kb_label(Action::NewProject), None);
        add!(Cmd::OpenProject, "File", "Open project...", String::new(), None);
        add!(Cmd::SaveProject, "File", "Save project", self.kb_label(Action::SaveProject), None);
        add!(Cmd::SaveProjectAs, "File", "Save project as...", self.kb_label(Action::SaveProjectAs), None);
        let undo = self.can_undo().map(|w| format!("Undo {w}"));
        let redo = self.can_redo().map(|w| format!("Redo {w}"));
        add!(
            Cmd::Undo,
            "Edit",
            undo.as_deref().unwrap_or("Undo"),
            self.kb_label(Action::Undo),
            need(undo.is_some(), "nothing to undo"),
        );
        add!(
            Cmd::Redo,
            "Edit",
            redo.as_deref().unwrap_or("Redo"),
            self.kb_label(Action::Redo),
            need(redo.is_some(), "nothing to redo"),
        );
        add!(Cmd::CloseActive, "File", "Close active layer", String::new(), series.clone());
        add!(Cmd::CloseAll, "File", "Close all", String::new(), need(!self.layers.is_empty(), "nothing is open"));
        add!(Cmd::Settings, "File", "Settings...", self.kb_label(Action::OpenSettings), None);
        add!(Cmd::KeyBindings, "File", "Key bindings...", String::new(), None);
        add!(Cmd::Exit, "File", "Exit", "Alt+F4".into(), None);
        // View
        let has_any_layer = !self.layers.is_empty() || !self.vectors.is_empty();
        let no_layer = need(has_any_layer, "no layer is open");
        add!(Cmd::Fit, "View", "Fit map to window", self.kb_label(Action::FitMap), series.clone());
        add!(Cmd::ZoomIn, "View", "Zoom in", self.kb_label(Action::ZoomIn), series.clone());
        add!(Cmd::ZoomOut, "View", "Zoom out", self.kb_label(Action::ZoomOut), series.clone());
        add!(
            Cmd::ZoomNative,
            "View",
            "Zoom to 1:1 native resolution",
            self.kb_label(Action::ZoomNative),
            series.clone(),
        )
        .keywords = "100% pixel native";
        add!(
            Cmd::ZoomSelectedLayer,
            "View",
            "Zoom to selected / active layer",
            self.kb_label(Action::ZoomToActiveLayer),
            no_layer.clone(),
        );
        add!(
            Cmd::ToggleZenMode,
            "View",
            "Toggle Zen mode (maximize map)",
            self.kb_label(Action::ToggleZenMode),
            None
        )
        .keywords = "zen focus hide panels maximize";
        add!(
            Cmd::ClearPins,
            "View",
            "Clear all pins",
            self.kb_label(Action::ClearPins),
            need(!self.series.pins.is_empty(), "there are no pins"),
        );
        add!(Cmd::NewMapView, "View", "New map view", self.kb_label(Action::NewMapView), series.clone());
        add!(
            Cmd::CloseMapView,
            "View",
            "Close map view",
            self.kb_label(Action::CloseMapView),
            need(!self.views.is_empty(), "no map view is open"),
        );
        add!(Cmd::Swipe, "View", "Swipe on / off", self.kb_label(Action::ToggleSwipe), series.clone());
        add!(Cmd::Lens, "View", "Lens on / off", self.kb_label(Action::ToggleLens), series.clone());
        add!(Cmd::Minimap, "View", "Minimap on / off", self.kb_label(Action::ToggleMinimap), series.clone());
        add!(Cmd::GoTo, "View", "Go to coordinate...", self.kb_label(Action::GoToCoordinate), series.clone());
        let paste = if cfg!(target_os = "macos") { "Cmd+V" } else { "Ctrl+V" };
        add!(Cmd::PasteGeometry, "Edit", "Paste geometry...", paste.to_string(), None).keywords = "WKT GeoJSON";
        for v in self.saved_views() {
            add!(
                Cmd::SavedView(v.name.clone()),
                "View",
                &format!("Saved view: {}", v.name),
                String::new(),
                series.clone(),
            );
        }
        add!(Cmd::Transect, "View", "Draw transect", self.kb_label(Action::DrawTransect), series_only.clone());
        add!(Cmd::Measure, "View", "Measure distance and area", self.kb_label(Action::MeasureTool), series.clone());
        add!(Cmd::FocusLayers, "Layers", "Focus Layers panel", self.kb_label(Action::FocusLayers), None);
        add!(
            Cmd::SoloLayer,
            "Layers",
            "Solo selected / active layer",
            self.kb_label(Action::SoloLayer),
            no_layer.clone(),
        )
        .keywords = "isolate";
        add!(Cmd::MoveLayerUp, "Layers", "Move layer up", self.kb_label(Action::MoveLayerUp), no_layer.clone())
            .keywords = "reorder";
        add!(Cmd::MoveLayerDown, "Layers", "Move layer down", self.kb_label(Action::MoveLayerDown), no_layer)
            .keywords = "reorder";
        add!(
            Cmd::LayerProperties,
            "Layers",
            "Layer properties",
            self.kb_label(Action::LayerProperties),
            self.properties_blocked(),
        );
        add!(
            Cmd::ClearTransect,
            "View",
            "Clear transect",
            String::new(),
            need(self.transect.on, "there is no transect"),
        );
        add!(Cmd::RoiPolygon, "View", "Draw ROI polygon", self.kb_label(Action::DrawRoi), series_only.clone());
        let roi = need(self.series.roi_rect.is_some(), "there is no ROI");
        add!(Cmd::EditRoi, "View", "Edit ROI vertices", self.kb_label(Action::EditRoi), roi.clone());
        add!(Cmd::SaveRoi, "View", "Save ROI as vector...", String::new(), roi.clone()).keywords = "GeoPackage GeoJSON";
        add!(Cmd::ClearRoi, "View", "Clear ROI", String::new(), roi);
        add!(Cmd::Analysis, "View", "Analysis panel", String::new(), series_only.clone());
        add!(Cmd::Embeddings, "View", "Embeddings panel", String::new(), None);
        add!(Cmd::Interpretation, "View", "Interpretation panel", String::new(), None);
        add!(
            Cmd::AttributeTable,
            "View",
            "Attribute table",
            String::new(),
            need(!self.vectors.is_empty(), "no vector layer is open"),
        );
        add!(
            Cmd::SelectByExpression,
            "View",
            "Select by expression...",
            String::new(),
            need(!self.vectors.is_empty(), "open a vector layer first"),
        );
        add!(Cmd::Exports, "View", "Exports", self.kb_label(Action::ToggleExports), None);
        add!(Cmd::Performance, "View", "Performance panel", String::new(), None);
        add!(Cmd::ResetLayout, "View", "Reset layout", self.kb_label(Action::ResetLayout), None);
        add!(
            Cmd::Satellite,
            "View",
            "Satellite basemap on / off",
            self.kb_label(Action::ToggleSatellite),
            series.clone(),
        );
        let dates = self.session.as_ref().is_some_and(|s| s.info.t() > 1);
        let no_dates = need(dates, "the active layer has a single date");
        add!(Cmd::Play, "Time", "Play / pause", self.kb_label(Action::PlayPause), no_dates.clone());
        add!(
            Cmd::PrevDateBig,
            "Time",
            "Jump back ~1 year / 10 dates",
            self.kb_label(Action::PrevDateBig),
            no_dates.clone(),
        );
        add!(
            Cmd::NextDateBig,
            "Time",
            "Jump forward ~1 year / 10 dates",
            self.kb_label(Action::NextDateBig),
            no_dates.clone(),
        );
        add!(Cmd::FirstDate, "Time", "First date", self.kb_label(Action::FirstDate), no_dates.clone());
        add!(Cmd::LastDate, "Time", "Last date", self.kb_label(Action::LastDate), no_dates);
        // Tools
        let info = self.session.as_ref().filter(|_| blocked.is_none()).map(|s| s.info.clone());
        for t in &janus_zeit::manifest().tools {
            let why = if t.input.as_deref() == Some("folder") {
                None // runs on a folder, with no series open
            } else {
                info.as_ref().map_or(blocked.clone().or_else(no_series), |i| crate::zeit::applicability(t, i))
            };
            let mut c = Command {
                cmd: Cmd::Tool(t.id.clone()),
                label: format!("{}...", t.name),
                category: format!("Tools > {}", t.category),
                keys: String::new(),
                detail: t.description.clone(),
                keywords: "",
                disabled: None,
            };
            // its window opens anyway: the reason shows there
            c.detail = match why {
                Some(w) => format!("{} (now: {w})", c.detail),
                None => c.detail,
            };
            out.push(c);
        }
        let mut add =
            |cmd: Cmd, cat: &str, label: &str, keys: String, keywords: &'static str, disabled: Option<String>| {
                out.push(Command {
                    cmd,
                    label: label.into(),
                    category: cat.into(),
                    keys,
                    detail: String::new(),
                    keywords,
                    disabled,
                });
            };
        add(
            Cmd::Calculator,
            "Tools",
            "Raster calculator...",
            self.kb_label(Action::OpenCalculator),
            "",
            blocked.clone(),
        );
        // Janus' own preparations, in Tools > Data preparation as Zeit's
        let prep = format!("Tools > {}", janus_zeit::DATA_PREPARATION);
        add(Cmd::Regularize, &prep, "Regularize series...", self.kb_label(Action::Regularize), "", blocked.clone());
        add(
            Cmd::Speckle,
            &prep,
            "Speckle filter...",
            self.kb_label(Action::Speckle),
            "radar Sentinel-1 Lee Quegan",
            blocked.clone(),
        );
        add(
            Cmd::Harmonize,
            &prep,
            "Harmonize sensors...",
            self.kb_label(Action::Harmonize),
            "Landsat Sentinel-2 HLS bandpass",
            blocked.clone(),
        );
        add(Cmd::Warp, &prep, "Reproject, resample, clip...", self.kb_label(Action::Warp), "", blocked.clone());
        add(Cmd::BuildSeries, "File", "Build series...", self.kb_label(Action::BuildSeries), "", None);
        add(Cmd::BuildVrt, "File", "Build VRT...", self.kb_label(Action::BuildVrt), "mosaic stack gdalbuildvrt", None);
        add(
            Cmd::SaveSeries,
            "File",
            "Save series as...",
            String::new(),
            "",
            blocked.clone().or_else(|| need(self.session.is_some(), "no series open")),
        );
        add(
            Cmd::DeepLearning,
            &format!("Tools > {}", janus_zeit::CLASSIFICATION),
            "Classification (Random Forest, TempCNN, L-TAE, Presto, U-TAE)...",
            self.kb_label(Action::DeepLearning),
            "",
            blocked.clone(),
        );
        add(
            Cmd::FieldDelineation,
            "Tools",
            "Field delineation (parcels)...",
            self.kb_label(Action::FieldDelineation),
            "parcels boundaries SAM",
            None,
        );
        add(
            Cmd::TimeSeriesAnalysis,
            "Tools",
            "Time series analysis (FORCE)...",
            self.kb_label(Action::ForceTsa),
            "TSA chain interpolate standardize temporal metrics fold trend CAT polar phenology clear-sky",
            blocked.clone(),
        );
        add(
            Cmd::AnalysisReadyData,
            "Tools",
            "Analysis-ready data (FORCE)...",
            self.kb_label(Action::ForceArd),
            "ARD level 2 chain NBAR BRDF spectral adjustment harmonize Sentinel-2A tasseled cap ImproPhe",
            None,
        );
        add(Cmd::Tasks, "Tools", "Tasks", String::new(), "", None);
        add(Cmd::History, "Tools", "Python history...", String::new(), "", None);
        add(Cmd::Log, "Tools", "Log", String::new(), "", need(!self.zeit.jobs.is_empty(), "no task has run yet"));
        // Validation
        let project = self.validation_project_open();
        let no_project = need(project, "no validation project is open");
        add(Cmd::NewDesign, VALIDATION, "New sampling design...", self.kb_label(Action::SamplingDesign), "", None);
        add(Cmd::OpenValidation, VALIDATION, "Open validation project...", String::new(), "", None);
        add(Cmd::CloseValidation, VALIDATION, "Close validation project", String::new(), "", no_project.clone());
        add(Cmd::ValidationPanel, VALIDATION, "Validation panel", String::new(), "", None);
        add(Cmd::InterpretSample, VALIDATION, "Interpret the sample", String::new(), "", no_project.clone());
        add(Cmd::Chips, VALIDATION, "Chips", self.kb_label(Action::InterpToggleChips), "", None);
        add(Cmd::InterpretationLayout, VALIDATION, "Interpretation layout", String::new(), "", None);
        add(Cmd::Accuracy, VALIDATION, "Accuracy and areas", String::new(), "", no_project);
        add(Cmd::Applicability, VALIDATION, "Area of applicability (AOA)...", String::new(), "", None);
        // Help
        add(Cmd::Help, "Help", "Shortcuts and usage", self.kb_label(Action::ShowHelp), "", None);
        add(Cmd::QgisPlugin, "Help", "QGIS plugin...", String::new(), "Processing toolbox install repair remove", None);
        add(Cmd::Updates, "Help", "Check for updates...", self.kb_label(Action::CheckUpdates), "", None);
        add(Cmd::About, "Help", "About Janus", self.kb_label(Action::ShowAbout), "", None);
        // the Layers panel: the active layer's blend mode, its style, the selection grouped
        if let Some(l) = self.layers.get(self.active).filter(|l| has && !l.canvas) {
            for b in janus_gpu::Blend::ALL {
                let why = (l.blend == b).then(|| "it is the active layer's".to_string());
                add(Cmd::Blend(b), "Layers", &format!("Blend: {}", b.name()), String::new(), "", why);
            }
            add(Cmd::CopyStyle, "Layers", "Copy style of the active layer", self.kb_label(Action::CopyStyle), "", None);
        }
        let n = self.contents.selected.len();
        let clip = self.contents.style_clip.is_some();
        add(
            Cmd::PasteStyle,
            "Layers",
            "Paste style on the selected layers",
            self.kb_label(Action::PasteStyle),
            "",
            need(clip && n > 0, if clip { "select layers on the Layers panel" } else { "copy a layer's style first" }),
        );
        add(
            Cmd::GroupSelected,
            "Layers",
            "Group the selected layers",
            String::new(),
            "",
            need(n > 0, "select layers on the Layers panel"),
        );
        // the active layer's display
        add(
            Cmd::StretchVisible,
            "Display",
            "Stretch to visible area",
            self.kb_label(Action::StretchVisible),
            "",
            series_only.clone(),
        );
        if let Some(info) = &info {
            for m in MODE_ORDER {
                let why = need(self.mode_available(m), "not for this layer (classes, a stack or one date)");
                add(Cmd::Mode(m), "Display", mode_name_of(m, info), String::new(), "", why);
            }
            // the indices it has the bands for
            if info.bands_per_date > 1 || info.spectral {
                let names = janus_cube::calc::names::BandNames::of(info);
                for ix in janus_cube::calc::indices::all().iter().filter(|ix| ix.usable(&names)) {
                    out.push(Command {
                        cmd: Cmd::Index(ix.name.clone()),
                        label: ix.title(),
                        category: "Index".into(),
                        keys: String::new(),
                        detail: format!("{} {}", ix.formula, ix.domain),
                        keywords: "",
                        disabled: None,
                    });
                }
            }
        }
        // the layers
        for (i, l) in self.layers.iter().enumerate().filter(|(_, l)| !l.canvas) {
            out.push(Command {
                cmd: Cmd::Layer(i),
                label: format!("Make active: {}", l.name),
                category: "Layers".into(),
                keys: String::new(),
                detail: String::new(),
                keywords: "",
                disabled: (i == self.active).then(|| "it is the active layer".to_string()),
            });
            out.push(Command {
                cmd: Cmd::ZoomLayer(i),
                label: format!("Zoom to: {}", l.name),
                category: "Layers".into(),
                keys: String::new(),
                detail: String::new(),
                keywords: "",
                disabled: None,
            });
        }
        out
    }

    /// The features of the vector layers with labels whose label holds `query` (two letters at least, any case):
    /// the whole label first, then those starting with it, then a word of it; at most MAX_FEATURES.
    fn features_by_label(&self, query: &str) -> Vec<(u32, usize, String, i32)> {
        let q = query.trim().to_lowercase();
        if q.chars().count() < 2 {
            return Vec::new();
        }
        let layers: Vec<(u32, usize)> = self
            .vectors
            .iter()
            .filter_map(|v| v.labels.texts().map(|t| (v.id, std::sync::Arc::as_ptr(t) as usize)))
            .collect();
        let mut found = self.palette.found.lock().unwrap();
        if let Some((fq, fl, f)) = found.as_ref()
            && *fq == q
            && *fl == layers
        {
            return f.clone();
        }
        let mut out = Vec::new();
        for v in self.vectors.iter() {
            let Some(texts) = v.labels.texts() else { continue };
            for (i, t) in texts.iter().enumerate() {
                let l = t.to_lowercase();
                let Some(at) = l.find(&q) else { continue };
                let s = if l.len() == q.len() {
                    150
                } else if at == 0 {
                    100
                } else if !l.as_bytes()[at - 1].is_ascii_alphanumeric() {
                    80
                } else {
                    50
                };
                out.push((v.id, i, t.clone(), s * 1000 - t.len() as i32));
            }
        }
        out.sort_by(|a, b| b.3.cmp(&a.3).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)));
        out.truncate(MAX_FEATURES);
        *found = Some((q, layers, out.clone()));
        out
    }

    /// The commands matching the query, best first; without a query, the recent ones first, then all of them.
    /// Features of the layers with labels whose label holds the query among them (Go to feature).
    pub(crate) fn palette_matches(&self, query: &str) -> Vec<Command> {
        let recent = &self.settings.s.palette_recent;
        let rank = |c: &Command| recent.iter().position(|k| *k == c.key()).unwrap_or(usize::MAX);
        let mut all: Vec<(i32, usize, usize, Command)> = self
            .palette_commands()
            .into_iter()
            .enumerate()
            .filter_map(|(i, c)| {
                let s = if query.trim().is_empty() {
                    0
                } else {
                    score(query, &c.label, &c.category, &c.detail, c.keywords)?
                };
                Some((s, rank(&c), i, c))
            })
            .collect();
        // a match before a weaker one; among equals, the recent first, then the menus' order. Exit and Close all
        // after the others that match as well: Enter on a short query should not close anything
        for x in &mut all {
            if matches!(x.3.cmd, Cmd::Exit | Cmd::CloseAll) {
                x.0 -= 5000;
            }
        }
        let n = all.len();
        for (k, (id, i, label, s)) in self.features_by_label(query).into_iter().enumerate() {
            let layer = self.vectors.iter().find(|v| v.id == id).map_or(String::new(), |v| v.name.clone());
            all.push((
                s,
                usize::MAX,
                n + k,
                Command {
                    cmd: Cmd::Feature(id, i),
                    label: format!("Go to feature: {label}"),
                    category: layer,
                    keys: String::new(),
                    detail: "a feature found by its label's text".into(),
                    keywords: "",
                    disabled: None,
                },
            ));
        }
        all.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        all.into_iter().map(|x| x.3).collect()
    }

    /// The palette, when open: a field, then the matching commands; arrows and Enter, or a click; Escape closes.
    pub(crate) fn palette_ui(&mut self, ctx: &egui::Context) -> LayoutAsk {
        let mut ask = LayoutAsk::default();
        if let Some(key) = self.palette.run_next.take()
            && let Some(c) = self.palette_commands().into_iter().find(|c| c.key() == key && c.disabled.is_none())
        {
            ask = self.run_command(&c, ctx);
        }
        if !self.palette.open {
            return ask;
        }
        let matches = self.palette_matches(&self.palette.query);
        let p = &mut self.palette;
        let (up, down, enter, esc) = ctx.input_mut(|i| {
            (
                i.consume_key(egui::Modifiers::NONE, Key::ArrowUp),
                i.consume_key(egui::Modifiers::NONE, Key::ArrowDown),
                i.consume_key(egui::Modifiers::NONE, Key::Enter),
                i.consume_key(egui::Modifiers::NONE, Key::Escape),
            )
        });
        if down {
            p.sel = (p.sel + 1).min(matches.len().saturating_sub(1));
        }
        if up {
            p.sel = p.sel.saturating_sub(1);
        }
        p.sel = p.sel.min(matches.len().saturating_sub(1));
        let mut chosen = enter.then_some(p.sel).filter(|&k| k < matches.len());
        let screen = ctx.content_rect();
        let width = (screen.width() - 32.0).clamp(240.0, 640.0);
        let mut close = esc;
        let r = egui::Area::new(egui::Id::new("command palette"))
            .order(egui::Order::Foreground)
            .fixed_pos(egui::pos2(screen.center().x - width / 2.0, screen.top() + 60.0))
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style()).inner_margin(8).show(ui, |ui| {
                    ui.set_width(width);
                    let field = ui.add(
                        egui::TextEdit::singleline(&mut p.query)
                            .hint_text("Type a command: open, bfast, evi, swipe, export png...")
                            .desired_width(f32::INFINITY),
                    );
                    if std::mem::take(&mut p.focus) || !field.has_focus() {
                        field.request_focus();
                    }
                    if field.changed() {
                        p.sel = 0;
                    }
                    ui.add_space(4.0);
                    if matches.is_empty() {
                        ui.weak("No command matches.");
                    }
                    let row_h = ui.text_style_height(&egui::TextStyle::Body) + 8.0;
                    // twelve whole rows (as tall as the last frame drew them) and the spaces between them: the
                    // last not cut at the bottom
                    let drawn = egui::Id::new("palette row height");
                    let row_drawn = ui.data(|d| d.get_temp::<f32>(drawn)).unwrap_or(row_h);
                    let list_h = 12.0 * row_drawn + 11.0 * ui.spacing().item_spacing.y;
                    egui::ScrollArea::vertical()
                        .max_height(list_h)
                        .min_scrolled_height(list_h)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            for (k, c) in matches.iter().enumerate() {
                                let on = k == p.sel;
                                // the row picked tinted across, a disabled one faint
                                let v = ui.visuals();
                                let fill =
                                    if on { v.selection.bg_fill.gamma_multiply(0.45) } else { Color32::TRANSPARENT };
                                let text = if c.disabled.is_some() { v.weak_text_color() } else { v.text_color() };
                                let row = egui::Frame::new()
                                    .fill(fill)
                                    .corner_radius(3)
                                    .inner_margin(egui::Margin::symmetric(6, 0))
                                    .show(ui, |ui| {
                                        ui.horizontal(|ui| {
                                            ui.set_min_height(row_h);
                                            ui.set_width(ui.available_width());
                                            // the name cut short where the category and the keys on the right
                                            // begin, never under them
                                            let gap = ui.spacing().item_spacing.x;
                                            let keys = if c.keys.is_empty() {
                                                0.0
                                            } else {
                                                crate::fit::text_width(ui, &c.keys, egui::TextStyle::Monospace) + gap
                                            };
                                            let right = crate::fit::text_width(ui, &c.category, egui::TextStyle::Small)
                                                + keys
                                                + 2.0 * gap;
                                            let name_w = (ui.available_width() - right).max(40.0);
                                            ui.allocate_ui_with_layout(
                                                egui::vec2(name_w, row_h),
                                                Layout::left_to_right(Align::Center),
                                                |ui| {
                                                    ui.set_max_width(name_w);
                                                    crate::fit::truncated(
                                                        ui,
                                                        egui::Label::new(RichText::new(&c.label).color(text)),
                                                    );
                                                },
                                            );
                                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                                if !c.keys.is_empty() {
                                                    ui.label(RichText::new(&c.keys).monospace().weak());
                                                }
                                                ui.label(RichText::new(&c.category).small().weak());
                                            });
                                        });
                                    })
                                    .response;
                                if k == 0 {
                                    ui.data_mut(|d| d.insert_temp(drawn, row.rect.height()));
                                }
                                let r = ui.interact(row.rect, ui.id().with(("command", k)), Sense::click());
                                if r.hovered() && ui.input(|i| i.pointer.delta() != egui::Vec2::ZERO) {
                                    p.sel = k;
                                }
                                let tip = match (&c.disabled, c.detail.is_empty()) {
                                    (Some(w), _) => format!("Not now: {w}"),
                                    (None, false) => c.detail.clone(),
                                    _ => String::new(),
                                };
                                let r = if tip.is_empty() { r } else { r.on_hover_text(tip) };
                                if on && (up || down) {
                                    r.scroll_to_me(None);
                                }
                                if r.clicked() {
                                    chosen = Some(k);
                                }
                            }
                        });
                });
            });
        // a click outside closes it
        if ctx.input(|i| i.pointer.any_pressed())
            && ctx.input(|i| i.pointer.interact_pos()).is_some_and(|q| !r.response.rect.contains(q))
        {
            close = true;
        }
        if let Some(c) = chosen.and_then(|k| matches.into_iter().nth(k))
            && c.disabled.is_none()
        {
            close = true;
            ask = self.run_command(&c, ctx);
        }
        if close {
            self.palette.open = false;
        }
        ask
    }

    /// Opens (or closes) the palette, its field empty.
    pub(crate) fn toggle_palette(&mut self) {
        let p = &mut self.palette;
        p.open = !p.open;
        p.query.clear();
        p.sel = 0;
        p.focus = p.open;
    }

    /// A command run; kept first in the recent list.
    pub(crate) fn run_command(&mut self, c: &Command, ctx: &egui::Context) -> LayoutAsk {
        // a feature found is not a command to remember
        if !matches!(c.cmd, Cmd::Feature(..)) {
            let key = c.key();
            let r = &mut self.settings.s.palette_recent;
            r.retain(|k| *k != key);
            r.insert(0, key);
            r.truncate(RECENT);
        }
        let mut ask = LayoutAsk::default();
        match c.cmd.clone() {
            Cmd::Feature(id, i) => self.go_to_feature(id, i),
            Cmd::OpenFiles => self.open_files_dialog(true, ctx),
            Cmd::OpenFolder => self.open_folder_dialog(true, ctx),
            Cmd::OpenUrl => self.open_url_dialog(true),
            Cmd::Stac => self.stac.show = true,
            Cmd::Climate => self.open_climate(),
            Cmd::WebLayer => self.open_web_dialog(),
            Cmd::OpenSeparate => {
                if let Some(files) = rfd::FileDialog::new().pick_files() {
                    self.pending_opens.extend(files.iter().map(|f| vec![f.to_string_lossy().into_owned()]));
                }
            }
            Cmd::OpenVector => {
                if let Some(files) = rfd::FileDialog::new().pick_files() {
                    self.add_vector_files_recent(files.iter().map(|f| f.to_string_lossy().into_owned()).collect(), ctx);
                }
            }
            Cmd::Recent(e) => self.open_recent(&e, ctx),
            Cmd::ClearRecent => self.clear_recent(),
            Cmd::Export(kind) => self.open_export(kind),
            Cmd::CloseActive => self.remove_layer(self.active, ctx),
            Cmd::CloseAll => self.close_all(ctx),
            Cmd::NewProject => self.new_project(ctx),
            Cmd::OpenProject => self.open_project_dialog(ctx),
            Cmd::SaveProject => self.save_project(),
            Cmd::SaveProjectAs => self.save_project_as(),
            Cmd::Undo => self.undo(ctx),
            Cmd::Redo => self.redo(ctx),
            Cmd::Settings => self.settings.show = true,
            Cmd::KeyBindings => self.settings.open_keybindings(),
            Cmd::Exit => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
            Cmd::Fit => self.map.fit(),
            Cmd::ZoomIn => self.zoom_map_by(1.4, ctx),
            Cmd::ZoomOut => self.zoom_map_by(1.0 / 1.4, ctx),
            Cmd::ZoomNative => self.zoom_map_native(ctx),
            Cmd::ZoomSelectedLayer => self.zoom_to_selected_layer(ctx),
            Cmd::ToggleZenMode => ask.toggle_zen_mode = true,
            Cmd::ClearPins => self.clear_pins(),
            Cmd::PrevDateBig => self.step_date_big(-1),
            Cmd::NextDateBig => self.step_date_big(1),
            Cmd::FocusLayers => {
                self.contents.focused = true;
                ask.focus_layers = true;
            }
            Cmd::SoloLayer => self.solo_layer(),
            Cmd::MoveLayerUp => self.move_selected_layer(-1),
            Cmd::MoveLayerDown => self.move_selected_layer(1),
            Cmd::FieldDelineation => self.fields.show = true,
            Cmd::NewMapView => self.new_map_view(),
            Cmd::CloseMapView => {
                if let Some(v) = self.views.last() {
                    self.views_closed.push(v.id);
                }
            }
            Cmd::Swipe => self.toggle_swipe(),
            Cmd::Transect => self.transect_draft.mode = true,
            Cmd::Measure => {
                let on = !self.measure.on;
                self.set_measure(on);
            }
            Cmd::StretchVisible => {
                self.stretch_to_visible();
            }
            Cmd::LayerProperties => self.open_selected_properties(ctx),
            Cmd::ClearTransect => self.clear_transect(),
            Cmd::RoiPolygon => {
                if !self.series.poly.on {
                    self.toggle_polygon();
                }
            }
            Cmd::EditRoi => self.set_roi_edit(true),
            Cmd::SaveRoi => self.open_roi_save(),
            Cmd::ClearRoi => self.clear_roi(),
            Cmd::Analysis => {
                self.analysis.show = !self.analysis.show;
                self.analysis.focus = self.analysis.show;
            }
            Cmd::Embeddings => self.show_embeddings = !self.show_embeddings,
            Cmd::Interpretation => self.labels.show = !self.labels.show,
            Cmd::AttributeTable => self.attr_table.show = !self.attr_table.show,
            Cmd::SelectByExpression => self.open_select_by_expression(),
            Cmd::Exports => self.show_exports = !self.show_exports,
            Cmd::Performance => ask.toggle_performance = true,
            Cmd::ResetLayout => ask.reset_layout = true,
            Cmd::Satellite => self.toggle_satellite(),
            Cmd::Play => self.display.playing = !self.display.playing,
            Cmd::FirstDate => self.set_date(0),
            Cmd::LastDate => {
                let n = self.session.as_ref().map_or(1, |s| s.info.t());
                self.set_date(n - 1);
            }
            Cmd::Tool(id) => {
                if let Some(t) = janus_zeit::manifest().tool(&id) {
                    self.set_tool_open(t, true);
                }
            }
            Cmd::Calculator => self.calc.show = true,
            Cmd::Regularize => self.reg.show = true,
            Cmd::Speckle => self.speckle.show = true,
            Cmd::Harmonize => self.harmonize.show = true,
            Cmd::Warp => self.warp.show = true,
            Cmd::BuildSeries => self.build.show = true,
            Cmd::BuildVrt => self.vrt.show = true,
            Cmd::SaveSeries => self.save.show = true,
            Cmd::DeepLearning => self.ml.open = true,
            Cmd::TimeSeriesAnalysis => self.tsa.open = true,
            Cmd::AnalysisReadyData => self.ard.open = true,
            Cmd::Tasks => self.zeit.show_tasks = true,
            Cmd::History => self.history.show = true,
            Cmd::Log => self.zeit.log.show = true,
            Cmd::NewDesign => {
                self.val.show = true;
                self.val.select_tab = Some(0);
            }
            Cmd::OpenValidation => {
                if let Some(f) = rfd::FileDialog::new().add_filter("GeoPackage", &["gpkg"]).pick_file() {
                    self.open_validation_project(&f.to_string_lossy(), ctx);
                }
            }
            Cmd::CloseValidation => self.close_validation_project(),
            Cmd::ValidationPanel => self.val.show = !self.val.show,
            Cmd::InterpretSample => {
                self.start_interpretation(self.val.vector_id);
                self.labels.show = true;
            }
            Cmd::Chips => self.val.show_chips = !self.val.show_chips,
            Cmd::InterpretationLayout => self.want_interp_layout = true,
            Cmd::Accuracy => {
                self.val.show = true;
                self.val.select_tab = Some(1);
            }
            Cmd::Applicability => {
                (self.ml.open, self.ml.kind, self.ml.tab) = (true, crate::methods::Kind::default(), 2);
                (self.ml.aoa_only, self.ml.aoa) = (true, true);
            }
            Cmd::Help => self.help_popup = true,
            Cmd::QgisPlugin => self.qgis.show(),
            Cmd::Updates => {
                self.update.open = true;
                self.update.check(ctx);
            }
            Cmd::About => self.about_open = true,
            Cmd::Mode(m) => {
                self.display.mode = m;
                self.map.dirty = true;
            }
            Cmd::Index(name) => self.show_index(&name, ctx),
            Cmd::Layer(i) => {
                if i < self.layers.len() {
                    self.set_active(i, ctx);
                }
            }
            Cmd::ZoomLayer(i) => {
                if i < self.layers.len() {
                    if i != self.active {
                        self.set_active(i, ctx);
                    }
                    self.map.fit();
                }
            }
            Cmd::GoTo => self.toggle_goto(),
            Cmd::PasteGeometry => self.open_paste(String::new()),
            Cmd::Minimap => self.toggle_minimap(),
            Cmd::Lens => self.toggle_lens(),
            Cmd::SavedView(name) => {
                if let Some(v) = self.saved_views().into_iter().find(|v| v.name == name)
                    && let Err(e) = self.restore_view(&v)
                {
                    self.notify(&format!("Saved view {name}"), &e, true);
                }
            }
            Cmd::Blend(b) => {
                if let Some(l) = self.layers.get_mut(self.active) {
                    l.blend = b;
                    self.map.dirty = true;
                }
            }
            Cmd::CopyStyle => {
                let id = self.session.as_ref().map(|s| s.info.id);
                self.contents.style_clip = id.and_then(|id| self.style_of(crate::contents::Sel::Series(id)));
            }
            Cmd::PasteStyle => {
                if let (Some(st), Some(&first)) =
                    (self.contents.style_clip.clone(), self.contents.selected.iter().next())
                {
                    self.paste_style(first, &st);
                }
            }
            Cmd::GroupSelected => {
                self.group_selected();
            }
        }
        ask
    }

    /// An index of the library shown on the active layer (as the Display panel's Apply): the layer reopened with it.
    pub(crate) fn show_index(&mut self, name: &str, ctx: &egui::Context) {
        let Some(info) = self.session.as_ref().map(|s| s.info.clone()) else { return };
        let Some(ix) = janus_cube::calc::indices::find(name) else { return };
        let names = janus_cube::calc::names::BandNames::of(&info);
        let Some(formula) = ix.formula_for(&names, &info.band_nm) else { return };
        let sel = janus_cube::BandSelection {
            expr: janus_cube::calc::ExprId::intern(&ix.name, &formula),
            chosen: true,
            ..info.sel
        };
        // the Display panel's text follows the layer
        self.calc.draft = None;
        self.reopen_layer(self.active, sel, ctx);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_rank_names_first() {
        let png = score("export png", "Export map as PNG...", "File", "", "").unwrap();
        let tif = score("export", "Export values as GeoTIFF...", "File", "", "");
        assert!(png > 0 && tif.is_some());
        assert!(score("export png", "Export values as GeoTIFF...", "File", "", "").is_none());
        // a word's start beats its middle; the name beats the category and the description
        assert!(score("map", "Map as PNG", "", "", "").unwrap() > score("map", "Fit map", "", "", "").unwrap());
        assert!(score("map", "Fit map", "", "", "").unwrap() > score("map", "Swipe", "", "a map", "").unwrap());
        assert!(score("tools", "BFAST...", "Tools > Temporal dynamics", "", "").is_some());
        // letters in order for a short word
        assert!(score("bfm", "BFAST Monitor...", "", "", "").is_some());
        assert!(score("xyz", "BFAST Monitor...", "", "", "").is_none());
    }

    #[test]
    fn matches_keywords() {
        assert!(score("GeoPackage", "Save ROI as vector...", "View", "", "GeoPackage GeoJSON").is_some());
        assert!(
            score("Lee", "Speckle filter...", "Tools > Data preparation", "", "radar Sentinel-1 Lee Quegan").is_some()
        );
        assert!(score("TSA", "Time series analysis (FORCE)...", "Tools", "", "TSA chain interpolate").is_some());
        assert!(score("NBAR", "Analysis-ready data (FORCE)...", "Tools", "", "ARD level 2 chain NBAR BRDF").is_some());
        assert!(score("unmatched", "Save ROI as vector...", "View", "", "GeoPackage GeoJSON").is_none());
    }
}
