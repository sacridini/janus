//! Customizable keyboard shortcuts: chords, actions, scopes, conflict detection, and INI persistence.

use std::collections::BTreeMap;

use egui::{Context, Event, Key, Modifiers};

/// A single key combination (modifiers + logical key).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct KeyChord {
    pub cmd: bool,
    pub shift: bool,
    pub alt: bool,
    pub key: Key,
}

impl KeyChord {
    pub const fn new(cmd: bool, shift: bool, alt: bool, key: Key) -> Self {
        Self { cmd, shift, alt, key }
    }

    pub const fn plain(key: Key) -> Self {
        Self::new(false, false, false, key)
    }

    pub const fn cmd(key: Key) -> Self {
        Self::new(true, false, false, key)
    }

    pub const fn cmd_shift(key: Key) -> Self {
        Self::new(true, true, false, key)
    }

    pub const fn shift(key: Key) -> Self {
        Self::new(false, true, false, key)
    }

    pub const fn alt(key: Key) -> Self {
        Self::new(false, false, true, key)
    }

    pub const fn cmd_alt(key: Key) -> Self {
        Self::new(true, false, true, key)
    }

    const fn is_shifted_symbol(key: Key) -> bool {
        matches!(
            key,
            Key::Questionmark
                | Key::Plus
                | Key::Colon
                | Key::Pipe
                | Key::OpenCurlyBracket
                | Key::CloseCurlyBracket
                | Key::Exclamationmark
        )
    }

    pub fn from_egui(modifiers: Modifiers, key: Key) -> Self {
        let cmd = modifiers.command || modifiers.ctrl || modifiers.mac_cmd;
        let shift = if Self::is_shifted_symbol(key) { false } else { modifiers.shift };
        Self { cmd, shift, alt: modifiers.alt, key }
    }

    pub fn matches_modifiers(self, m: Modifiers) -> bool {
        let cmd = m.command || m.ctrl || m.mac_cmd;
        let shift_ok = if !self.shift && Self::is_shifted_symbol(self.key) { true } else { m.shift == self.shift };
        cmd == self.cmd && shift_ok && m.alt == self.alt
    }

    pub const fn is_function_key(key: Key) -> bool {
        matches!(
            key,
            Key::F1
                | Key::F2
                | Key::F3
                | Key::F4
                | Key::F5
                | Key::F6
                | Key::F7
                | Key::F8
                | Key::F9
                | Key::F10
                | Key::F11
                | Key::F12
                | Key::F13
                | Key::F14
                | Key::F15
                | Key::F16
                | Key::F17
                | Key::F18
                | Key::F19
                | Key::F20
                | Key::F21
                | Key::F22
                | Key::F23
                | Key::F24
                | Key::F25
                | Key::F26
                | Key::F27
                | Key::F28
                | Key::F29
                | Key::F30
                | Key::F31
                | Key::F32
                | Key::F33
                | Key::F34
                | Key::F35
        )
    }

    /// Whether this chord is safe to fire while a text input widget has keyboard focus.
    pub const fn can_fire_when_text_focused(self) -> bool {
        self.cmd || self.alt || Self::is_function_key(self.key)
    }

    /// Consumes the first matching key-down event from `ctx` and returns `true` if found.
    /// For `Tab`, surrenders focus so egui does not also advance widget focus.
    pub fn consume(self, ctx: &Context) -> bool {
        let matched = ctx.input_mut(|i| {
            let pos = i.events.iter().position(|e| {
                matches!(e, Event::Key { key, pressed: true, modifiers, .. }
                    if *key == self.key && self.matches_modifiers(*modifiers))
            });
            if let Some(idx) = pos {
                i.events.remove(idx);
                true
            } else {
                false
            }
        });
        if matched && self.key == Key::Tab {
            ctx.memory_mut(|m| {
                if let Some(id) = m.focused() {
                    m.surrender_focus(id);
                }
            });
        }
        matched
    }

    /// Human-readable label for menus, command palette, and UI chips.
    pub fn display(self) -> String {
        let mut out = String::new();
        if self.cmd {
            out.push_str(if cfg!(target_os = "macos") { "Cmd+" } else { "Ctrl+" });
        }
        if self.alt {
            out.push_str("Alt+");
        }
        if self.shift {
            out.push_str("Shift+");
        }
        out.push_str(key_display_name(self.key));
        out
    }

    /// Canonical platform-neutral INI token with no spaces or ambiguous `+` in key names.
    pub fn to_config_str(self) -> String {
        let mut out = String::new();
        if self.cmd {
            out.push_str("Ctrl+");
        }
        if self.alt {
            out.push_str("Alt+");
        }
        if self.shift {
            out.push_str("Shift+");
        }
        out.push_str(key_config_name(self.key));
        out
    }

    /// Parses a chord from either canonical INI tokens or friendly display aliases.
    pub fn parse(s: &str) -> Option<Self> {
        let s = s.trim();
        if s.is_empty() {
            return None;
        }
        let mut cmd = false;
        let mut shift = false;
        let mut alt = false;

        // Handle trailing "++" (e.g. "Ctrl++") or standalone "+" unambiguously.
        let (mod_part, key_token) = if s == "+" {
            ("", "+")
        } else if let Some(prefix) = s.strip_suffix("++") {
            (prefix, "+")
        } else if let Some((prefix, last)) = s.rsplit_once('+') {
            (prefix, last)
        } else {
            ("", s)
        };

        if !mod_part.is_empty() {
            for token in mod_part.split('+') {
                match token.trim().to_ascii_lowercase().as_str() {
                    "ctrl" | "cmd" | "command" | "super" => cmd = true,
                    "shift" => shift = true,
                    "alt" | "opt" | "option" => alt = true,
                    _ => return None,
                }
            }
        }

        let key = parse_key_token(key_token.trim())?;
        Some(Self { cmd, shift, alt, key })
    }
}

fn key_display_name(key: Key) -> &'static str {
    match key {
        Key::ArrowLeft => "Left",
        Key::ArrowRight => "Right",
        Key::ArrowUp => "Up",
        Key::ArrowDown => "Down",
        Key::Delete => "Del",
        Key::OpenBracket => "[",
        Key::CloseBracket => "]",
        Key::Comma => ",",
        Key::Period => ".",
        Key::Semicolon => ";",
        Key::Slash => "/",
        Key::Backslash => "\\",
        Key::Minus => "-",
        Key::Equals => "=",
        Key::Plus => "+",
        Key::Backtick => "`",
        Key::Quote => "'",
        Key::Colon => ":",
        Key::Pipe => "|",
        Key::Questionmark => "?",
        Key::OpenCurlyBracket => "{",
        Key::CloseCurlyBracket => "}",
        Key::Exclamationmark => "!",
        Key::Num0 => "0",
        Key::Num1 => "1",
        Key::Num2 => "2",
        Key::Num3 => "3",
        Key::Num4 => "4",
        Key::Num5 => "5",
        Key::Num6 => "6",
        Key::Num7 => "7",
        Key::Num8 => "8",
        Key::Num9 => "9",
        _ => key.name(),
    }
}

fn key_config_name(key: Key) -> &'static str {
    match key {
        Key::Comma => "Comma",
        Key::OpenBracket => "OpenBracket",
        Key::CloseBracket => "CloseBracket",
        Key::Plus => "Plus",
        Key::Minus => "Minus",
        Key::Equals => "Equals",
        Key::Period => "Period",
        Key::Semicolon => "Semicolon",
        Key::Slash => "Slash",
        Key::Backslash => "Backslash",
        Key::Backtick => "Backtick",
        Key::Quote => "Quote",
        Key::Colon => "Colon",
        Key::Pipe => "Pipe",
        Key::Questionmark => "Questionmark",
        Key::OpenCurlyBracket => "OpenCurlyBracket",
        Key::CloseCurlyBracket => "CloseCurlyBracket",
        Key::Exclamationmark => "Exclamationmark",
        Key::ArrowLeft => "ArrowLeft",
        Key::ArrowRight => "ArrowRight",
        Key::ArrowUp => "ArrowUp",
        Key::ArrowDown => "ArrowDown",
        Key::Delete => "Delete",
        Key::Space => "Space",
        Key::Tab => "Tab",
        Key::Enter => "Enter",
        Key::Backspace => "Backspace",
        Key::Insert => "Insert",
        Key::Home => "Home",
        Key::End => "End",
        Key::PageUp => "PageUp",
        Key::PageDown => "PageDown",
        Key::Escape => "Escape",
        Key::Num0 => "Num0",
        Key::Num1 => "Num1",
        Key::Num2 => "Num2",
        Key::Num3 => "Num3",
        Key::Num4 => "Num4",
        Key::Num5 => "Num5",
        Key::Num6 => "Num6",
        Key::Num7 => "Num7",
        Key::Num8 => "Num8",
        Key::Num9 => "Num9",
        _ => key.name(),
    }
}

fn parse_key_token(token: &str) -> Option<Key> {
    if token.is_empty() {
        return None;
    }
    match token.to_ascii_lowercase().as_str() {
        "arrowleft" | "left" => return Some(Key::ArrowLeft),
        "arrowright" | "right" => return Some(Key::ArrowRight),
        "arrowup" | "up" => return Some(Key::ArrowUp),
        "arrowdown" | "down" => return Some(Key::ArrowDown),
        "delete" | "del" => return Some(Key::Delete),
        "openbracket" | "[" => return Some(Key::OpenBracket),
        "closebracket" | "]" => return Some(Key::CloseBracket),
        "comma" | "," => return Some(Key::Comma),
        "period" | "." => return Some(Key::Period),
        "semicolon" | ";" => return Some(Key::Semicolon),
        "slash" | "/" => return Some(Key::Slash),
        "backslash" | "\\" => return Some(Key::Backslash),
        "minus" | "-" => return Some(Key::Minus),
        "equals" | "=" => return Some(Key::Equals),
        "plus" | "+" => return Some(Key::Plus),
        "backtick" | "`" => return Some(Key::Backtick),
        "quote" | "'" => return Some(Key::Quote),
        "colon" | ":" => return Some(Key::Colon),
        "pipe" | "|" => return Some(Key::Pipe),
        "questionmark" | "?" => return Some(Key::Questionmark),
        "opencurlybracket" | "{" => return Some(Key::OpenCurlyBracket),
        "closecurlybracket" | "}" => return Some(Key::CloseCurlyBracket),
        "exclamationmark" | "!" => return Some(Key::Exclamationmark),
        "space" => return Some(Key::Space),
        "tab" => return Some(Key::Tab),
        "enter" | "return" => return Some(Key::Enter),
        "backspace" => return Some(Key::Backspace),
        "insert" | "ins" => return Some(Key::Insert),
        "home" => return Some(Key::Home),
        "end" => return Some(Key::End),
        "pageup" | "pgup" => return Some(Key::PageUp),
        "pagedown" | "pgdn" => return Some(Key::PageDown),
        "escape" | "esc" => return Some(Key::Escape),
        "num0" | "0" => return Some(Key::Num0),
        "num1" | "1" => return Some(Key::Num1),
        "num2" | "2" => return Some(Key::Num2),
        "num3" | "3" => return Some(Key::Num3),
        "num4" | "4" => return Some(Key::Num4),
        "num5" | "5" => return Some(Key::Num5),
        "num6" | "6" => return Some(Key::Num6),
        "num7" | "7" => return Some(Key::Num7),
        "num8" | "8" => return Some(Key::Num8),
        "num9" | "9" => return Some(Key::Num9),
        _ => {}
    }
    Key::from_name(token)
}

/// Display grouping for the Settings UI.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Category {
    File,
    Edit,
    View,
    Time,
    Layers,
    Tools,
    Export,
    Help,
    Interpretation,
}

impl Category {
    pub const ALL: &'static [Category] = &[
        Category::File,
        Category::Edit,
        Category::View,
        Category::Time,
        Category::Layers,
        Category::Tools,
        Category::Export,
        Category::Help,
        Category::Interpretation,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Category::File => "File",
            Category::Edit => "Edit",
            Category::View => "View & Map",
            Category::Time => "Time",
            Category::Layers => "Layers",
            Category::Tools => "Tools",
            Category::Export => "Export",
            Category::Help => "Help",
            Category::Interpretation => "Interpretation",
        }
    }
}

/// Scope used for shortcut conflict checking.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Scope {
    Global,
    Workspace,
    Interpretation,
}

impl Scope {
    /// Returns `true` if two actions with these scopes can be active at the same time.
    pub const fn overlaps(self, other: Self) -> bool {
        matches!(
            (self, other),
            (Scope::Global, _)
                | (_, Scope::Global)
                | (Scope::Workspace, Scope::Workspace)
                | (Scope::Interpretation, Scope::Interpretation)
        )
    }
}

/// Which action and slot is currently waiting for a key press in Settings > Key bindings.
/// `slot: Some(idx)` replaces slot `idx`; `slot: None` adds a new alternate binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CaptureTarget {
    pub action: Action,
    pub slot: Option<usize>,
}

/// Every customizable action in Janus.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Action {
    // File (Global)
    NewProject,
    OpenFiles,
    OpenFolder,
    OpenUrl,
    OpenStac,
    OpenClimate,
    OpenWebLayer,
    BuildSeries,
    BuildVrt,
    SaveProject,
    SaveProjectAs,
    OpenSettings,
    // Edit (Global)
    Undo,
    Redo,
    // View & Map (Global)
    CommandPalette,
    GoToCoordinate,
    NewMapView,
    CloseMapView,
    ToggleZenMode,
    ZoomNative,
    ResetLayout,
    ToggleExports,
    // View & Map (Workspace)
    FitMap,
    ZoomIn,
    ZoomOut,
    ZoomToActiveLayer,
    StretchVisible,
    ClearPins,
    ToggleSatellite,
    ToggleMinimap,
    ToggleSwipe,
    ToggleLens,
    // Time (Workspace)
    PlayPause,
    PrevDate,
    NextDate,
    PrevDateBig,
    NextDateBig,
    FirstDate,
    LastDate,
    // Layers (Global / Workspace)
    FocusLayers,
    ToggleVisibility,
    SoloLayer,
    RemoveLayer,
    ToggleSeriesFold,
    PrevLayer,
    NextLayer,
    MoveLayerUp,
    MoveLayerDown,
    LayerProperties,
    CopyStyle,
    PasteStyle,
    // Tools (Global / Workspace)
    OpenCalculator,
    DrawRoi,
    EditRoi,
    DrawTransect,
    MeasureTool,
    Regularize,
    Speckle,
    Harmonize,
    Warp,
    ForceArd,
    ForceTsa,
    DeepLearning,
    FieldDelineation,
    SamplingDesign,
    // Export (Global)
    ExportPng,
    ExportValues,
    ExportRenderedView,
    ExportEmbeddings,
    ExportAnimation,
    SaveRunOutputs,
    // Help (Global)
    ShowHelp,
    CheckUpdates,
    ShowAbout,
    // Interpretation (Interpretation)
    InterpPrevPoint,
    InterpNextPoint,
    InterpNextOpen,
    InterpPrevYear,
    InterpNextYear,
    InterpSetDate,
    InterpClearDate,
    InterpAddEvent,
    InterpZoomPoint,
    InterpToggleChips,
    InterpToggleChipsGrid,
    InterpConfidenceLow,
    InterpConfidenceMedium,
    InterpConfidenceHigh,
    InterpClearLabel,
    InterpClass1,
    InterpClass2,
    InterpClass3,
    InterpClass4,
    InterpClass5,
    InterpClass6,
    InterpClass7,
    InterpClass8,
    InterpClass9,
}

impl Action {
    pub const ALL: &'static [Action] = &[
        // File
        Action::NewProject,
        Action::OpenFiles,
        Action::OpenFolder,
        Action::OpenUrl,
        Action::OpenStac,
        Action::OpenClimate,
        Action::OpenWebLayer,
        Action::BuildSeries,
        Action::BuildVrt,
        Action::SaveProject,
        Action::SaveProjectAs,
        Action::OpenSettings,
        // Edit
        Action::Undo,
        Action::Redo,
        // View & Map (Global)
        Action::CommandPalette,
        Action::GoToCoordinate,
        Action::NewMapView,
        Action::CloseMapView,
        Action::ToggleZenMode,
        Action::ZoomNative,
        Action::ResetLayout,
        Action::ToggleExports,
        // View & Map (Workspace)
        Action::FitMap,
        Action::ZoomIn,
        Action::ZoomOut,
        Action::ZoomToActiveLayer,
        Action::StretchVisible,
        Action::ClearPins,
        Action::ToggleSatellite,
        Action::ToggleMinimap,
        Action::ToggleSwipe,
        Action::ToggleLens,
        // Time
        Action::PlayPause,
        Action::PrevDate,
        Action::NextDate,
        Action::PrevDateBig,
        Action::NextDateBig,
        Action::FirstDate,
        Action::LastDate,
        // Layers
        Action::FocusLayers,
        Action::ToggleVisibility,
        Action::SoloLayer,
        Action::RemoveLayer,
        Action::ToggleSeriesFold,
        Action::PrevLayer,
        Action::NextLayer,
        Action::MoveLayerUp,
        Action::MoveLayerDown,
        Action::LayerProperties,
        Action::CopyStyle,
        Action::PasteStyle,
        // Tools
        Action::OpenCalculator,
        Action::DrawRoi,
        Action::EditRoi,
        Action::DrawTransect,
        Action::MeasureTool,
        Action::Regularize,
        Action::Speckle,
        Action::Harmonize,
        Action::Warp,
        Action::ForceArd,
        Action::ForceTsa,
        Action::DeepLearning,
        Action::FieldDelineation,
        Action::SamplingDesign,
        // Export
        Action::ExportPng,
        Action::ExportValues,
        Action::ExportRenderedView,
        Action::ExportEmbeddings,
        Action::ExportAnimation,
        Action::SaveRunOutputs,
        // Help
        Action::ShowHelp,
        Action::CheckUpdates,
        Action::ShowAbout,
        // Interpretation
        Action::InterpPrevPoint,
        Action::InterpNextPoint,
        Action::InterpNextOpen,
        Action::InterpPrevYear,
        Action::InterpNextYear,
        Action::InterpSetDate,
        Action::InterpClearDate,
        Action::InterpAddEvent,
        Action::InterpZoomPoint,
        Action::InterpToggleChips,
        Action::InterpToggleChipsGrid,
        Action::InterpConfidenceLow,
        Action::InterpConfidenceMedium,
        Action::InterpConfidenceHigh,
        Action::InterpClearLabel,
        Action::InterpClass1,
        Action::InterpClass2,
        Action::InterpClass3,
        Action::InterpClass4,
        Action::InterpClass5,
        Action::InterpClass6,
        Action::InterpClass7,
        Action::InterpClass8,
        Action::InterpClass9,
    ];

    pub const fn id(self) -> &'static str {
        match self {
            Action::NewProject => "new_project",
            Action::OpenFiles => "open_files",
            Action::OpenFolder => "open_folder",
            Action::OpenUrl => "open_url",
            Action::OpenStac => "open_stac",
            Action::OpenClimate => "open_climate",
            Action::OpenWebLayer => "open_web_layer",
            Action::BuildSeries => "build_series",
            Action::BuildVrt => "build_vrt",
            Action::SaveProject => "save_project",
            Action::SaveProjectAs => "save_project_as",
            Action::OpenSettings => "open_settings",
            Action::Undo => "undo",
            Action::Redo => "redo",
            Action::CommandPalette => "command_palette",
            Action::GoToCoordinate => "go_to_coordinate",
            Action::NewMapView => "new_map_view",
            Action::CloseMapView => "close_map_view",
            Action::ToggleZenMode => "toggle_zen_mode",
            Action::ZoomNative => "zoom_native",
            Action::ResetLayout => "reset_layout",
            Action::ToggleExports => "toggle_exports",
            Action::FitMap => "fit_map",
            Action::ZoomIn => "zoom_in",
            Action::ZoomOut => "zoom_out",
            Action::ZoomToActiveLayer => "zoom_to_active_layer",
            Action::StretchVisible => "stretch_visible",
            Action::ClearPins => "clear_pins",
            Action::ToggleSatellite => "toggle_satellite",
            Action::ToggleMinimap => "toggle_minimap",
            Action::ToggleSwipe => "toggle_swipe",
            Action::ToggleLens => "toggle_lens",
            Action::PlayPause => "play_pause",
            Action::PrevDate => "prev_date",
            Action::NextDate => "next_date",
            Action::PrevDateBig => "prev_date_big",
            Action::NextDateBig => "next_date_big",
            Action::FirstDate => "first_date",
            Action::LastDate => "last_date",
            Action::FocusLayers => "focus_layers",
            Action::ToggleVisibility => "toggle_visibility",
            Action::SoloLayer => "solo_layer",
            Action::RemoveLayer => "remove_layer",
            Action::ToggleSeriesFold => "toggle_series_fold",
            Action::PrevLayer => "prev_layer",
            Action::NextLayer => "next_layer",
            Action::MoveLayerUp => "move_layer_up",
            Action::MoveLayerDown => "move_layer_down",
            Action::LayerProperties => "layer_properties",
            Action::CopyStyle => "copy_style",
            Action::PasteStyle => "paste_style",
            Action::OpenCalculator => "open_calculator",
            Action::DrawRoi => "draw_roi",
            Action::EditRoi => "edit_roi",
            Action::DrawTransect => "draw_transect",
            Action::MeasureTool => "measure_tool",
            Action::Regularize => "regularize",
            Action::Speckle => "speckle",
            Action::Harmonize => "harmonize",
            Action::Warp => "warp",
            Action::ForceArd => "force_ard",
            Action::ForceTsa => "force_tsa",
            Action::DeepLearning => "deep_learning",
            Action::FieldDelineation => "field_delineation",
            Action::SamplingDesign => "sampling_design",
            Action::ExportPng => "export_png",
            Action::ExportValues => "export_values",
            Action::ExportRenderedView => "export_rendered_view",
            Action::ExportEmbeddings => "export_embeddings",
            Action::ExportAnimation => "export_animation",
            Action::SaveRunOutputs => "save_run_outputs",
            Action::ShowHelp => "show_help",
            Action::CheckUpdates => "check_updates",
            Action::ShowAbout => "show_about",
            Action::InterpPrevPoint => "interp_prev_point",
            Action::InterpNextPoint => "interp_next_point",
            Action::InterpNextOpen => "interp_next_open",
            Action::InterpPrevYear => "interp_prev_year",
            Action::InterpNextYear => "interp_next_year",
            Action::InterpSetDate => "interp_set_date",
            Action::InterpClearDate => "interp_clear_date",
            Action::InterpAddEvent => "interp_add_event",
            Action::InterpZoomPoint => "interp_zoom_point",
            Action::InterpToggleChips => "interp_toggle_chips",
            Action::InterpToggleChipsGrid => "interp_toggle_chips_grid",
            Action::InterpConfidenceLow => "interp_confidence_low",
            Action::InterpConfidenceMedium => "interp_confidence_medium",
            Action::InterpConfidenceHigh => "interp_confidence_high",
            Action::InterpClearLabel => "interp_clear_label",
            Action::InterpClass1 => "interp_class_1",
            Action::InterpClass2 => "interp_class_2",
            Action::InterpClass3 => "interp_class_3",
            Action::InterpClass4 => "interp_class_4",
            Action::InterpClass5 => "interp_class_5",
            Action::InterpClass6 => "interp_class_6",
            Action::InterpClass7 => "interp_class_7",
            Action::InterpClass8 => "interp_class_8",
            Action::InterpClass9 => "interp_class_9",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|a| a.id() == id)
    }

    pub const fn label(self) -> &'static str {
        match self {
            Action::NewProject => "New project",
            Action::OpenFiles => "Open file(s)",
            Action::OpenFolder => "Open folder",
            Action::OpenUrl => "Open URL",
            Action::OpenStac => "Open from STAC catalog",
            Action::OpenClimate => "Climate data (CHIRPS / ERA5)...",
            Action::OpenWebLayer => "Open web layer (XYZ / WMTS)...",
            Action::BuildSeries => "Build time series...",
            Action::BuildVrt => "Build virtual raster (VRT)...",
            Action::SaveProject => "Save project",
            Action::SaveProjectAs => "Save project as...",
            Action::OpenSettings => "Open settings",
            Action::Undo => "Undo",
            Action::Redo => "Redo",
            Action::CommandPalette => "Command palette",
            Action::GoToCoordinate => "Go to coordinate",
            Action::NewMapView => "New map view",
            Action::CloseMapView => "Close map view",
            Action::ToggleZenMode => "Toggle Zen mode (maximize map)",
            Action::ZoomNative => "Zoom to 1:1 native resolution",
            Action::ResetLayout => "Reset layout",
            Action::ToggleExports => "Toggle Exports panel",
            Action::FitMap => "Fit map to window",
            Action::ZoomIn => "Zoom in",
            Action::ZoomOut => "Zoom out",
            Action::ZoomToActiveLayer => "Zoom to selected / active layer",
            Action::StretchVisible => "Stretch to visible area",
            Action::ClearPins => "Clear all pins",
            Action::ToggleSatellite => "Toggle satellite basemap",
            Action::ToggleMinimap => "Toggle minimap",
            Action::ToggleSwipe => "Toggle swipe",
            Action::ToggleLens => "Toggle lens",
            Action::PlayPause => "Play / pause time series",
            Action::PrevDate => "Previous date",
            Action::NextDate => "Next date",
            Action::PrevDateBig => "Jump back ~1 year / 10 dates",
            Action::NextDateBig => "Jump forward ~1 year / 10 dates",
            Action::FirstDate => "First date",
            Action::LastDate => "Last date",
            Action::FocusLayers => "Focus Layers panel",
            Action::ToggleVisibility => "Toggle layer visibility",
            Action::SoloLayer => "Solo selected / active layer",
            Action::RemoveLayer => "Remove selected layer(s)",
            Action::ToggleSeriesFold => "Expand / collapse active series",
            Action::PrevLayer => "Previous layer / item",
            Action::NextLayer => "Next layer / item",
            Action::MoveLayerUp => "Move layer up",
            Action::MoveLayerDown => "Move layer down",
            Action::LayerProperties => "Layer properties",
            Action::CopyStyle => "Copy layer style",
            Action::PasteStyle => "Paste layer style",
            Action::OpenCalculator => "Raster calculator",
            Action::DrawRoi => "Draw ROI polygon",
            Action::EditRoi => "Edit ROI vertices",
            Action::DrawTransect => "Draw transect",
            Action::MeasureTool => "Measure distance and area",
            Action::Regularize => "Regularize time series...",
            Action::Speckle => "SAR speckle filter...",
            Action::Harmonize => "Harmonize sensors...",
            Action::Warp => "Reproject / warp raster...",
            Action::ForceArd => "FORCE Analysis-ready data (ARD)...",
            Action::ForceTsa => "FORCE Time series analysis (TSA)...",
            Action::DeepLearning => "Classify with deep learning...",
            Action::FieldDelineation => "Field delineation (parcels)...",
            Action::SamplingDesign => "Validation / sampling design...",
            Action::ExportPng => "Export map as PNG",
            Action::ExportValues => "Export values as GeoTIFF",
            Action::ExportRenderedView => "Export rendered view as GeoTIFF",
            Action::ExportEmbeddings => "Export embeddings as GeoTIFF",
            Action::ExportAnimation => "Export animation",
            Action::SaveRunOutputs => "Save all outputs of run",
            Action::ShowHelp => "Shortcuts and usage help",
            Action::CheckUpdates => "Check for updates...",
            Action::ShowAbout => "About Janus",
            Action::InterpPrevPoint => "Previous sample point",
            Action::InterpNextPoint => "Next sample point",
            Action::InterpNextOpen => "Next unlabelled point",
            Action::InterpPrevYear => "Previous year",
            Action::InterpNextYear => "Next year",
            Action::InterpSetDate => "Set change date from map",
            Action::InterpClearDate => "Clear change date",
            Action::InterpAddEvent => "Add event at map date",
            Action::InterpZoomPoint => "Center / zoom on current point",
            Action::InterpToggleChips => "Toggle Chips panel",
            Action::InterpToggleChipsGrid => "Toggle Chips 3x3 subgrid",
            Action::InterpConfidenceLow => "Confidence: low (1)",
            Action::InterpConfidenceMedium => "Confidence: medium (2)",
            Action::InterpConfidenceHigh => "Confidence: high (3)",
            Action::InterpClearLabel => "Clear label",
            Action::InterpClass1 => "Assign class 1",
            Action::InterpClass2 => "Assign class 2",
            Action::InterpClass3 => "Assign class 3",
            Action::InterpClass4 => "Assign class 4",
            Action::InterpClass5 => "Assign class 5",
            Action::InterpClass6 => "Assign class 6",
            Action::InterpClass7 => "Assign class 7",
            Action::InterpClass8 => "Assign class 8",
            Action::InterpClass9 => "Assign class 9",
        }
    }

    pub const fn category(self) -> Category {
        match self {
            Action::NewProject
            | Action::OpenFiles
            | Action::OpenFolder
            | Action::OpenUrl
            | Action::OpenStac
            | Action::OpenClimate
            | Action::OpenWebLayer
            | Action::BuildSeries
            | Action::BuildVrt
            | Action::SaveProject
            | Action::SaveProjectAs
            | Action::OpenSettings => Category::File,
            Action::Undo | Action::Redo => Category::Edit,
            Action::CommandPalette
            | Action::GoToCoordinate
            | Action::NewMapView
            | Action::CloseMapView
            | Action::ToggleZenMode
            | Action::ZoomNative
            | Action::ResetLayout
            | Action::ToggleExports
            | Action::FitMap
            | Action::ZoomIn
            | Action::ZoomOut
            | Action::ZoomToActiveLayer
            | Action::StretchVisible
            | Action::ClearPins
            | Action::ToggleSatellite
            | Action::ToggleMinimap
            | Action::ToggleSwipe
            | Action::ToggleLens => Category::View,
            Action::PlayPause
            | Action::PrevDate
            | Action::NextDate
            | Action::PrevDateBig
            | Action::NextDateBig
            | Action::FirstDate
            | Action::LastDate => Category::Time,
            Action::FocusLayers
            | Action::ToggleVisibility
            | Action::SoloLayer
            | Action::RemoveLayer
            | Action::ToggleSeriesFold
            | Action::PrevLayer
            | Action::NextLayer
            | Action::MoveLayerUp
            | Action::MoveLayerDown
            | Action::LayerProperties
            | Action::CopyStyle
            | Action::PasteStyle => Category::Layers,
            Action::OpenCalculator
            | Action::DrawRoi
            | Action::EditRoi
            | Action::DrawTransect
            | Action::MeasureTool
            | Action::Regularize
            | Action::Speckle
            | Action::Harmonize
            | Action::Warp
            | Action::ForceArd
            | Action::ForceTsa
            | Action::DeepLearning
            | Action::FieldDelineation
            | Action::SamplingDesign => Category::Tools,
            Action::ExportPng
            | Action::ExportValues
            | Action::ExportRenderedView
            | Action::ExportEmbeddings
            | Action::ExportAnimation
            | Action::SaveRunOutputs => Category::Export,
            Action::ShowHelp | Action::CheckUpdates | Action::ShowAbout => Category::Help,
            Action::InterpPrevPoint
            | Action::InterpNextPoint
            | Action::InterpNextOpen
            | Action::InterpPrevYear
            | Action::InterpNextYear
            | Action::InterpSetDate
            | Action::InterpClearDate
            | Action::InterpAddEvent
            | Action::InterpZoomPoint
            | Action::InterpToggleChips
            | Action::InterpToggleChipsGrid
            | Action::InterpConfidenceLow
            | Action::InterpConfidenceMedium
            | Action::InterpConfidenceHigh
            | Action::InterpClearLabel
            | Action::InterpClass1
            | Action::InterpClass2
            | Action::InterpClass3
            | Action::InterpClass4
            | Action::InterpClass5
            | Action::InterpClass6
            | Action::InterpClass7
            | Action::InterpClass8
            | Action::InterpClass9 => Category::Interpretation,
        }
    }

    pub const fn scope(self) -> Scope {
        match self {
            Action::NewProject
            | Action::OpenFiles
            | Action::OpenFolder
            | Action::OpenUrl
            | Action::OpenStac
            | Action::OpenClimate
            | Action::OpenWebLayer
            | Action::BuildSeries
            | Action::BuildVrt
            | Action::SaveProject
            | Action::SaveProjectAs
            | Action::OpenSettings
            | Action::Undo
            | Action::Redo
            | Action::CommandPalette
            | Action::GoToCoordinate
            | Action::NewMapView
            | Action::CloseMapView
            | Action::ToggleZenMode
            | Action::ZoomNative
            | Action::ResetLayout
            | Action::ToggleExports
            | Action::FocusLayers
            | Action::CopyStyle
            | Action::PasteStyle
            | Action::OpenCalculator
            | Action::Regularize
            | Action::Speckle
            | Action::Harmonize
            | Action::Warp
            | Action::ForceArd
            | Action::ForceTsa
            | Action::DeepLearning
            | Action::FieldDelineation
            | Action::SamplingDesign
            | Action::ExportPng
            | Action::ExportValues
            | Action::ExportRenderedView
            | Action::ExportEmbeddings
            | Action::ExportAnimation
            | Action::SaveRunOutputs
            | Action::ShowHelp
            | Action::CheckUpdates
            | Action::ShowAbout => Scope::Global,
            Action::FitMap
            | Action::ZoomIn
            | Action::ZoomOut
            | Action::ZoomToActiveLayer
            | Action::StretchVisible
            | Action::ClearPins
            | Action::ToggleSatellite
            | Action::ToggleMinimap
            | Action::ToggleSwipe
            | Action::ToggleLens
            | Action::PlayPause
            | Action::PrevDate
            | Action::NextDate
            | Action::PrevDateBig
            | Action::NextDateBig
            | Action::FirstDate
            | Action::LastDate
            | Action::ToggleVisibility
            | Action::SoloLayer
            | Action::RemoveLayer
            | Action::ToggleSeriesFold
            | Action::PrevLayer
            | Action::NextLayer
            | Action::MoveLayerUp
            | Action::MoveLayerDown
            | Action::LayerProperties
            | Action::DrawRoi
            | Action::EditRoi
            | Action::DrawTransect
            | Action::MeasureTool => Scope::Workspace,
            Action::InterpPrevPoint
            | Action::InterpNextPoint
            | Action::InterpNextOpen
            | Action::InterpPrevYear
            | Action::InterpNextYear
            | Action::InterpSetDate
            | Action::InterpClearDate
            | Action::InterpAddEvent
            | Action::InterpZoomPoint
            | Action::InterpToggleChips
            | Action::InterpToggleChipsGrid
            | Action::InterpConfidenceLow
            | Action::InterpConfidenceMedium
            | Action::InterpConfidenceHigh
            | Action::InterpClearLabel
            | Action::InterpClass1
            | Action::InterpClass2
            | Action::InterpClass3
            | Action::InterpClass4
            | Action::InterpClass5
            | Action::InterpClass6
            | Action::InterpClass7
            | Action::InterpClass8
            | Action::InterpClass9 => Scope::Interpretation,
        }
    }

    pub fn default_chords(self) -> Vec<KeyChord> {
        match self {
            // File
            Action::NewProject => vec![KeyChord::cmd(Key::N)],
            Action::OpenFiles => vec![KeyChord::cmd(Key::O)],
            Action::OpenFolder => vec![KeyChord::cmd_shift(Key::O)],
            Action::OpenUrl => vec![KeyChord::cmd(Key::U)],
            Action::OpenStac => vec![KeyChord::cmd_shift(Key::F)],
            Action::OpenClimate => vec![],
            Action::OpenWebLayer => vec![],
            Action::BuildSeries => vec![],
            Action::BuildVrt => vec![],
            Action::SaveProject => vec![KeyChord::cmd(Key::S)],
            Action::SaveProjectAs => vec![KeyChord::cmd_shift(Key::S)],
            Action::OpenSettings => vec![KeyChord::cmd(Key::Comma)],
            // Edit
            Action::Undo => vec![KeyChord::cmd(Key::Z)],
            Action::Redo => vec![KeyChord::cmd_shift(Key::Z), KeyChord::cmd(Key::Y)],
            // View & Map (Global)
            Action::CommandPalette => vec![KeyChord::cmd(Key::K), KeyChord::cmd_shift(Key::P)],
            Action::GoToCoordinate => vec![KeyChord::cmd(Key::G)],
            Action::NewMapView => vec![KeyChord::cmd(Key::T)],
            Action::CloseMapView => vec![KeyChord::cmd(Key::W)],
            Action::ToggleZenMode => vec![KeyChord::cmd(Key::B)],
            Action::ZoomNative => vec![KeyChord::cmd(Key::Num0)],
            Action::ResetLayout => vec![KeyChord::cmd_shift(Key::R)],
            Action::ToggleExports => vec![KeyChord::cmd(Key::J)],
            // View & Map (Workspace)
            Action::FitMap => vec![KeyChord::plain(Key::F)],
            Action::ZoomIn => vec![KeyChord::plain(Key::Plus), KeyChord::plain(Key::Equals)],
            Action::ZoomOut => vec![KeyChord::plain(Key::Minus)],
            Action::ZoomToActiveLayer => vec![KeyChord::shift(Key::F)],
            Action::StretchVisible => vec![KeyChord::plain(Key::A)],
            Action::ClearPins => vec![KeyChord::shift(Key::Backspace), KeyChord::shift(Key::Delete)],
            Action::ToggleSatellite => vec![KeyChord::plain(Key::S)],
            Action::ToggleMinimap => vec![KeyChord::plain(Key::M)],
            Action::ToggleSwipe => vec![KeyChord::plain(Key::C)],
            Action::ToggleLens => vec![KeyChord::plain(Key::L)],
            // Time
            Action::PlayPause => vec![KeyChord::plain(Key::P)],
            Action::PrevDate => vec![KeyChord::plain(Key::ArrowLeft), KeyChord::plain(Key::OpenBracket)],
            Action::NextDate => vec![KeyChord::plain(Key::ArrowRight), KeyChord::plain(Key::CloseBracket)],
            Action::PrevDateBig => vec![KeyChord::shift(Key::ArrowLeft), KeyChord::shift(Key::OpenBracket)],
            Action::NextDateBig => vec![KeyChord::shift(Key::ArrowRight), KeyChord::shift(Key::CloseBracket)],
            Action::FirstDate => vec![KeyChord::plain(Key::Home)],
            Action::LastDate => vec![KeyChord::plain(Key::End)],
            // Layers
            Action::FocusLayers => vec![KeyChord::cmd(Key::L)],
            Action::ToggleVisibility => vec![KeyChord::plain(Key::Space)],
            Action::SoloLayer => vec![KeyChord::shift(Key::Space)],
            Action::RemoveLayer => vec![KeyChord::plain(Key::Delete), KeyChord::cmd(Key::D)],
            Action::ToggleSeriesFold => vec![KeyChord::plain(Key::Tab)],
            Action::PrevLayer => vec![KeyChord::plain(Key::ArrowUp)],
            Action::NextLayer => vec![KeyChord::plain(Key::ArrowDown)],
            Action::MoveLayerUp => vec![KeyChord::alt(Key::ArrowUp)],
            Action::MoveLayerDown => vec![KeyChord::alt(Key::ArrowDown)],
            Action::LayerProperties => vec![KeyChord::alt(Key::Enter)],
            Action::CopyStyle => vec![KeyChord::cmd_alt(Key::C)],
            Action::PasteStyle => vec![KeyChord::cmd_alt(Key::V)],
            // Tools
            Action::OpenCalculator => vec![KeyChord::cmd_shift(Key::C)],
            Action::DrawRoi => vec![KeyChord::plain(Key::R)],
            Action::EditRoi => vec![KeyChord::shift(Key::R)],
            Action::DrawTransect => vec![KeyChord::plain(Key::T)],
            Action::MeasureTool => vec![KeyChord::plain(Key::U)],
            Action::Regularize => vec![],
            Action::Speckle => vec![],
            Action::Harmonize => vec![],
            Action::Warp => vec![],
            Action::ForceArd => vec![],
            Action::ForceTsa => vec![],
            Action::DeepLearning => vec![],
            Action::FieldDelineation => vec![],
            Action::SamplingDesign => vec![],
            // Export
            Action::ExportPng => vec![KeyChord::cmd(Key::E)],
            Action::ExportValues => vec![KeyChord::cmd_shift(Key::E)],
            Action::ExportRenderedView => vec![],
            Action::ExportEmbeddings => vec![],
            Action::ExportAnimation => vec![],
            Action::SaveRunOutputs => vec![KeyChord::cmd_alt(Key::S)],
            // Help
            Action::ShowHelp => vec![KeyChord::plain(Key::F1), KeyChord::plain(Key::Questionmark)],
            Action::CheckUpdates => vec![],
            Action::ShowAbout => vec![],
            // Interpretation
            Action::InterpPrevPoint => {
                vec![KeyChord::plain(Key::ArrowLeft), KeyChord::shift(Key::N), KeyChord::plain(Key::PageUp)]
            }
            Action::InterpNextPoint => {
                vec![KeyChord::plain(Key::ArrowRight), KeyChord::plain(Key::N), KeyChord::plain(Key::PageDown)]
            }
            Action::InterpNextOpen => vec![KeyChord::plain(Key::O)],
            Action::InterpPrevYear => vec![KeyChord::shift(Key::Tab)],
            Action::InterpNextYear => vec![KeyChord::plain(Key::Tab)],
            Action::InterpSetDate => vec![KeyChord::plain(Key::D)],
            Action::InterpClearDate => vec![KeyChord::shift(Key::D)],
            Action::InterpAddEvent => vec![KeyChord::shift(Key::E)],
            Action::InterpZoomPoint => vec![KeyChord::plain(Key::Z)],
            Action::InterpToggleChips => vec![KeyChord::plain(Key::H)],
            Action::InterpToggleChipsGrid => vec![KeyChord::plain(Key::G)],
            Action::InterpConfidenceLow => vec![KeyChord::plain(Key::Q), KeyChord::shift(Key::Num1)],
            Action::InterpConfidenceMedium => vec![KeyChord::plain(Key::W), KeyChord::shift(Key::Num2)],
            Action::InterpConfidenceHigh => vec![KeyChord::plain(Key::E), KeyChord::shift(Key::Num3)],
            Action::InterpClearLabel => vec![KeyChord::plain(Key::Num0)],
            Action::InterpClass1 => vec![KeyChord::plain(Key::Num1)],
            Action::InterpClass2 => vec![KeyChord::plain(Key::Num2)],
            Action::InterpClass3 => vec![KeyChord::plain(Key::Num3)],
            Action::InterpClass4 => vec![KeyChord::plain(Key::Num4)],
            Action::InterpClass5 => vec![KeyChord::plain(Key::Num5)],
            Action::InterpClass6 => vec![KeyChord::plain(Key::Num6)],
            Action::InterpClass7 => vec![KeyChord::plain(Key::Num7)],
            Action::InterpClass8 => vec![KeyChord::plain(Key::Num8)],
            Action::InterpClass9 => vec![KeyChord::plain(Key::Num9)],
        }
    }

    /// Maps zero-based class index `0..9` to `InterpClass1..InterpClass9`.
    pub const fn interp_class(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Action::InterpClass1),
            1 => Some(Action::InterpClass2),
            2 => Some(Action::InterpClass3),
            3 => Some(Action::InterpClass4),
            4 => Some(Action::InterpClass5),
            5 => Some(Action::InterpClass6),
            6 => Some(Action::InterpClass7),
            7 => Some(Action::InterpClass8),
            8 => Some(Action::InterpClass9),
            _ => None,
        }
    }

    /// Maps zero-based confidence level `0..3` to Low / Medium / High.
    pub const fn interp_confidence(level: usize) -> Option<Self> {
        match level {
            0 => Some(Action::InterpConfidenceLow),
            1 => Some(Action::InterpConfidenceMedium),
            2 => Some(Action::InterpConfidenceHigh),
            _ => None,
        }
    }
}

/// User overrides over the default key bindings. Only non-default entries are stored and serialized.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KeyBindings {
    overrides: BTreeMap<Action, Vec<KeyChord>>,
}

impl KeyBindings {
    pub fn chords(&self, action: Action) -> Vec<KeyChord> {
        self.overrides.get(&action).cloned().unwrap_or_else(|| action.default_chords())
    }

    pub fn is_custom(&self, action: Action) -> bool {
        self.overrides.contains_key(&action)
    }

    pub fn is_all_default(&self) -> bool {
        self.overrides.is_empty()
    }

    pub fn set(&mut self, action: Action, chords: Vec<KeyChord>) {
        let mut deduped = Vec::with_capacity(chords.len());
        for c in chords {
            if !deduped.contains(&c) {
                deduped.push(c);
            }
        }
        if deduped == action.default_chords() {
            self.overrides.remove(&action);
        } else {
            self.overrides.insert(action, deduped);
        }
    }

    pub fn replace_slot(&mut self, action: Action, slot: usize, chord: KeyChord) {
        let mut chords = self.chords(action);
        if slot < chords.len() {
            chords[slot] = chord;
        } else {
            chords.push(chord);
        }
        self.set(action, chords);
    }

    pub fn add_chord(&mut self, action: Action, chord: KeyChord) {
        let mut chords = self.chords(action);
        if chords.len() < 3 && !chords.contains(&chord) {
            chords.push(chord);
            self.set(action, chords);
        }
    }

    pub fn remove_slot(&mut self, action: Action, slot: usize) {
        let mut chords = self.chords(action);
        if slot < chords.len() {
            chords.remove(slot);
            self.set(action, chords);
        }
    }

    pub fn reset(&mut self, action: Action) {
        self.overrides.remove(&action);
    }

    pub fn reset_all(&mut self) {
        self.overrides.clear();
    }

    pub fn consume(&self, ctx: &Context, action: Action) -> bool {
        for chord in self.chords(action) {
            if chord.consume(ctx) {
                return true;
            }
        }
        false
    }

    /// Consumes a global shortcut, skipping plain/shift-only non-function chords when a text widget has focus.
    pub fn consume_global(&self, ctx: &Context, action: Action) -> bool {
        let wants_kb = ctx.egui_wants_keyboard_input();
        for chord in self.chords(action) {
            if wants_kb && !chord.can_fire_when_text_focused() {
                continue;
            }
            if chord.consume(ctx) {
                return true;
            }
        }
        false
    }

    pub fn primary_label(&self, action: Action) -> String {
        self.chords(action).first().map(|c| c.display()).unwrap_or_default()
    }

    pub fn all_labels(&self, action: Action, sep: &str) -> String {
        self.chords(action).into_iter().map(KeyChord::display).collect::<Vec<_>>().join(sep)
    }

    /// All other actions whose scope overlaps `action.scope()` and whose current chords include `chord`.
    pub fn conflicts_for(&self, action: Action, chord: KeyChord) -> Vec<Action> {
        let scope = action.scope();
        Action::ALL
            .iter()
            .copied()
            .filter(|&other| other != action && scope.overlaps(other.scope()) && self.chords(other).contains(&chord))
            .collect()
    }

    /// Every `(chord, actions)` where two or more actions with mutually overlapping scopes share `chord`.
    pub fn all_conflicts(&self) -> Vec<(KeyChord, Vec<Action>)> {
        let mut by_chord: Vec<(KeyChord, Vec<Action>)> = Vec::new();
        for &action in Action::ALL {
            for chord in self.chords(action) {
                if let Some((_, actions)) = by_chord.iter_mut().find(|(c, _)| *c == chord) {
                    if !actions.contains(&action) {
                        actions.push(action);
                    }
                } else {
                    by_chord.push((chord, vec![action]));
                }
            }
        }
        for (_, actions) in &mut by_chord {
            let snapshot = actions.clone();
            actions.retain(|a| snapshot.iter().any(|b| *b != *a && a.scope().overlaps(b.scope())));
        }
        by_chord.retain(|(_, actions)| actions.len() >= 2);
        by_chord
    }

    /// Serializes only customized overrides as `action_id=chord1 chord2` lines.
    pub fn to_ini_entries(&self) -> Vec<String> {
        self.overrides
            .iter()
            .map(|(action, chords)| {
                let rhs = chords.iter().map(|c| c.to_config_str()).collect::<Vec<_>>().join(" ");
                format!("{}={rhs}", action.id())
            })
            .collect()
    }

    /// Parses a single `KeyBinding=` INI value (`action_id=chord1 chord2`). Empty RHS explicitly unbinds.
    /// Unknown action IDs and malformed chord tokens are ignored.
    pub fn apply_ini_entry(&mut self, value: &str) {
        let Some((id, rhs)) = value.split_once('=') else { return };
        let Some(action) = Action::from_id(id.trim()) else { return };
        let rhs = rhs.trim();
        if rhs.is_empty() {
            self.set(action, Vec::new());
            return;
        }
        let chords: Vec<KeyChord> = rhs.split_whitespace().filter_map(KeyChord::parse).collect();
        if !chords.is_empty() {
            self.set(action, chords);
        }
    }
}

/// egui-winit turns command+C, X and V into `Copy`, `Cut` and `Paste` events whatever Alt or Shift say, so a chord such
/// as Ctrl+Alt+V never reached `KeyChord::consume`: with either held they are key presses again. (With an empty
/// clipboard it sends nothing at all for V, which cannot be helped here.) Shift+Insert, a paste without command, stays
/// one. Not to be called while a text field has the keyboard.
pub fn restore_clipboard_chords(events: &mut [Event], modifiers: egui::Modifiers) {
    if !modifiers.command || !(modifiers.alt || modifiers.shift) {
        return;
    }
    for e in events {
        let key = match e {
            Event::Copy => Key::C,
            Event::Cut => Key::X,
            Event::Paste(_) => Key::V,
            _ => continue,
        };
        *e = Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers };
    }
}

/// Settings > Key bindings tab UI. Returns `true` when any binding changed.
pub(crate) fn settings_ui(
    ui: &mut egui::Ui,
    w: f32,
    kb: &mut KeyBindings,
    filter: &mut String,
    capturing: &mut Option<CaptureTarget>,
) -> bool {
    let mut changed = false;
    let start_capture = |capturing: &mut Option<CaptureTarget>, ctx: &Context, target: CaptureTarget| {
        *capturing = Some(target);
        ctx.memory_mut(|m| {
            if let Some(id) = m.focused() {
                m.surrender_focus(id);
            }
        });
    };

    // Intercept the first key-down event when capturing a binding.
    if let Some(target) = *capturing {
        let captured = ui.ctx().input_mut(|i| {
            let m = i.modifiers;
            restore_clipboard_chords(&mut i.events, m);
            let pos = i.events.iter().position(|e| matches!(e, Event::Key { pressed: true, .. }));
            let ev = pos.map(|idx| match i.events.remove(idx) {
                Event::Key { key, modifiers, .. } => (key, modifiers),
                _ => unreachable!(),
            });
            if ev.is_some() {
                i.events.retain(|e| !matches!(e, Event::Text(_)));
            }
            ev
        });
        if let Some((key, modifiers)) = captured {
            if key == Key::Escape && !modifiers.any() {
                *capturing = None;
            } else {
                let chord = KeyChord::from_egui(modifiers, key);
                match target.slot {
                    Some(idx) => kb.replace_slot(target.action, idx, chord),
                    None => kb.add_chord(target.action, chord),
                }
                changed = true;
                *capturing = None;
            }
        }
    }

    // Top toolbar: filter box, optional clear button, and Reset all.
    ui.horizontal(|ui| {
        ui.set_max_width(w);
        let gap = ui.spacing().item_spacing.x;
        let reset_w = crate::fit::text_width(ui, "Reset all", egui::TextStyle::Button)
            + 2.0 * ui.spacing().button_padding.x
            + 4.0;
        let clear_w = if filter.is_empty() {
            0.0
        } else {
            crate::fit::text_width(ui, "x", egui::TextStyle::Button) + 2.0 * ui.spacing().button_padding.x + gap + 4.0
        };
        let field_w = (w - reset_w - clear_w - gap).max(80.0);
        let filter_resp =
            ui.add(egui::TextEdit::singleline(filter).hint_text("Filter actions or keys...").desired_width(field_w));
        if filter_resp.gained_focus() || filter_resp.clicked() {
            *capturing = None;
        }
        if !filter.is_empty() && ui.button("x").on_hover_text("Clear filter").clicked() {
            filter.clear();
        }
        if ui
            .add_enabled(!kb.is_all_default(), egui::Button::new("Reset all"))
            .on_hover_text("Reset all key bindings to defaults")
            .clicked()
        {
            kb.reset_all();
            *capturing = None;
            changed = true;
        }
    });

    // Active capture banner.
    if let Some(target) = *capturing {
        ui.add_space(4.0);
        egui::Frame::new()
            .fill(crate::theme::accent().gamma_multiply(0.15))
            .stroke(egui::Stroke::new(1.0, crate::theme::accent()))
            .corner_radius(4)
            .inner_margin(egui::Margin::symmetric(8, 4))
            .show(ui, |ui| {
                ui.set_max_width((w - 18.0).max(60.0));
                ui.horizontal_wrapped(|ui| {
                    ui.colored_label(
                        crate::theme::accent(),
                        format!("Press a key combination for \"{}\" (Esc to cancel)...", target.action.label()),
                    );
                    if ui.small_button("Cancel").clicked() {
                        *capturing = None;
                    }
                });
            });
    }

    // Conflict summary banner.
    let conflicts = kb.all_conflicts();
    if !conflicts.is_empty() {
        ui.add_space(4.0);
        egui::Frame::new()
            .fill(crate::theme::warning().gamma_multiply(0.14))
            .stroke(egui::Stroke::new(1.0, crate::theme::warning()))
            .corner_radius(4)
            .inner_margin(egui::Margin::symmetric(8, 4))
            .show(ui, |ui| {
                ui.set_max_width((w - 18.0).max(60.0));
                for (chord, actions) in &conflicts {
                    let names: Vec<&str> = actions.iter().map(|a| a.label()).collect();
                    ui.colored_label(
                        crate::theme::warning(),
                        format!("Conflict on {}: {}", chord.display(), names.join(", ")),
                    );
                }
            });
    }

    let q = filter.trim().to_ascii_lowercase();
    let mut any_match = false;

    for &cat in Category::ALL {
        let matching: Vec<Action> = Action::ALL
            .iter()
            .copied()
            .filter(|&action| {
                if action.category() != cat {
                    return false;
                }
                q.is_empty()
                    || action.label().to_ascii_lowercase().contains(&q)
                    || cat.label().to_ascii_lowercase().contains(&q)
                    || kb.all_labels(action, " ").to_ascii_lowercase().contains(&q)
            })
            .collect();
        if matching.is_empty() {
            continue;
        }
        any_match = true;
        ui.add_space(6.0);
        ui.strong(cat.label());
        ui.separator();

        for action in matching {
            let chords = kb.chords(action);
            let is_custom = kb.is_custom(action);
            ui.horizontal(|ui| {
                ui.set_max_width(w);
                if is_custom {
                    ui.label(egui::RichText::new(action.label()).strong()).on_hover_text("Modified from default");
                } else {
                    ui.label(action.label());
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if is_custom {
                        let def_label = {
                            let d = action.default_chords();
                            if d.is_empty() {
                                "unbound".to_string()
                            } else {
                                d.into_iter().map(KeyChord::display).collect::<Vec<_>>().join(" / ")
                            }
                        };
                        if ui.small_button("Reset").on_hover_text(format!("Reset to default ({def_label})")).clicked() {
                            kb.reset(action);
                            if capturing.is_some_and(|t| t.action == action) {
                                *capturing = None;
                            }
                            changed = true;
                        }
                    }
                    if chords.len() < 3 {
                        let is_cap_add = *capturing == Some(CaptureTarget { action, slot: None });
                        let add_text = if is_cap_add {
                            egui::RichText::new("Press...").monospace().color(crate::theme::accent())
                        } else {
                            egui::RichText::new("+").monospace()
                        };
                        if ui
                            .add(egui::Button::new(add_text).small().selected(is_cap_add))
                            .on_hover_text("Add alternate key binding")
                            .clicked()
                        {
                            start_capture(capturing, ui.ctx(), CaptureTarget { action, slot: None });
                        }
                    }
                    if chords.is_empty() {
                        let is_cap = *capturing == Some(CaptureTarget { action, slot: Some(0) });
                        let text = if is_cap {
                            egui::RichText::new("Press...").monospace().color(crate::theme::accent())
                        } else {
                            egui::RichText::new("Unbound").monospace().weak()
                        };
                        if ui
                            .add(egui::Button::new(text).small().selected(is_cap))
                            .on_hover_text("Click to assign a key binding")
                            .clicked()
                        {
                            start_capture(capturing, ui.ctx(), CaptureTarget { action, slot: Some(0) });
                        }
                    } else {
                        for (idx, chord) in chords.iter().enumerate().rev() {
                            let is_cap = *capturing == Some(CaptureTarget { action, slot: Some(idx) });
                            if ui.small_button("x").on_hover_text("Remove binding").clicked() {
                                kb.remove_slot(action, idx);
                                if is_cap {
                                    *capturing = None;
                                }
                                changed = true;
                                continue;
                            }
                            let c_conflicts = kb.conflicts_for(action, *chord);
                            let chip_text = if is_cap {
                                egui::RichText::new("Press...").monospace().color(crate::theme::accent())
                            } else if !c_conflicts.is_empty() {
                                egui::RichText::new(chord.display()).monospace().color(crate::theme::warning())
                            } else {
                                egui::RichText::new(chord.display()).monospace()
                            };
                            let tip = if !c_conflicts.is_empty() {
                                let names: Vec<&str> = c_conflicts.iter().map(|a| a.label()).collect();
                                format!("Conflicts with: {}. Click to rebind, right-click to remove.", names.join(", "))
                            } else {
                                "Click to rebind, right-click to remove".to_string()
                            };
                            let resp = ui.add(egui::Button::new(chip_text).small().selected(is_cap)).on_hover_text(tip);
                            if resp.clicked() {
                                start_capture(capturing, ui.ctx(), CaptureTarget { action, slot: Some(idx) });
                            } else if resp.secondary_clicked() {
                                kb.remove_slot(action, idx);
                                if is_cap {
                                    *capturing = None;
                                }
                                changed = true;
                            }
                        }
                    }
                });
            });
        }
    }

    if !any_match {
        ui.add_space(6.0);
        ui.weak("No matching actions.");
    }

    changed
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    fn key_event(key: Key, modifiers: Modifiers) -> Event {
        Event::Key { key, physical_key: Some(key), pressed: true, repeat: false, modifiers }
    }

    #[test]
    fn defaults_have_unique_ids_and_no_conflicts() {
        let mut seen = HashSet::new();
        for &action in Action::ALL {
            assert!(seen.insert(action.id()), "duplicate action id: {}", action.id());
            assert_eq!(Action::from_id(action.id()), Some(action));
        }
        assert_eq!(Action::ALL.len(), 98);
        assert!(KeyBindings::default().all_conflicts().is_empty());
    }

    #[test]
    fn clipboard_events_are_chords_again_with_alt_or_shift() {
        let kb = KeyBindings::default();
        let ctx = Context::default();
        let run = |event: Event, modifiers: Modifiers, action: Action| {
            let events = vec![Event::ModifiersChanged(modifiers), event];
            ctx.begin_pass(egui::RawInput { events, ..Default::default() });
            ctx.input_mut(|i| {
                let m = i.modifiers;
                restore_clipboard_chords(&mut i.events, m);
            });
            let done = kb.consume_global(&ctx, action);
            let pasted = ctx.input(|i| i.events.iter().any(|e| matches!(e, Event::Paste(_))));
            let _ = ctx.end_pass();
            (done, pasted)
        };
        let ctrl = Modifiers { ctrl: true, command: true, ..Modifiers::NONE };
        let alt = Modifiers { alt: true, ..ctrl };
        let shift = Modifiers { shift: true, ..ctrl };
        assert!(run(Event::Copy, alt, Action::CopyStyle).0);
        assert!(run(Event::Paste("x".into()), alt, Action::PasteStyle).0);
        assert!(run(Event::Copy, shift, Action::OpenCalculator).0);
        // a plain Ctrl+V and Shift+Insert (no command) stay pastes
        assert_eq!(run(Event::Paste("x".into()), ctrl, Action::PasteStyle), (false, true));
        assert_eq!(run(Event::Paste("x".into()), Modifiers::SHIFT, Action::PasteStyle), (false, true));
    }

    #[test]
    fn shifted_symbol_matching_and_recording() {
        let q = KeyChord::from_egui(Modifiers::SHIFT, Key::Questionmark);
        assert_eq!(q, KeyChord::plain(Key::Questionmark));
        assert_eq!(q.display(), "?");

        assert!(q.matches_modifiers(Modifiers::SHIFT));
        assert!(q.matches_modifiers(Modifiers::NONE));
        assert!(!q.matches_modifiers(Modifiers::CTRL));

        let plus = KeyChord::plain(Key::Plus);
        assert!(plus.matches_modifiers(Modifiers::SHIFT));
        assert!(plus.matches_modifiers(Modifiers::NONE));
        assert!(!plus.matches_modifiers(Modifiers::ALT));

        let ctx = Context::default();
        let kb = KeyBindings::default();
        let id = egui::Id::new("text_field_help");

        // When a text field has focus, F1 still fires ShowHelp while '?' does not.
        ctx.memory_mut(|m| m.request_focus(id));
        let mut input = egui::RawInput::default();
        input.events.push(key_event(Key::Questionmark, Modifiers::SHIFT));
        ctx.begin_pass(input);
        let _ = ctx.egui_wants_keyboard_input();
        assert!(!kb.consume_global(&ctx, Action::ShowHelp));
        let _ = ctx.end_pass();

        ctx.memory_mut(|m| m.request_focus(id));
        let mut input = egui::RawInput::default();
        input.events.push(key_event(Key::F1, Modifiers::NONE));
        ctx.begin_pass(input);
        let _ = ctx.egui_wants_keyboard_input();
        assert!(kb.consume_global(&ctx, Action::ShowHelp));
        let _ = ctx.end_pass();
    }

    #[test]
    fn chord_parse_and_format_round_trip() {
        let cases = [
            KeyChord::plain(Key::A),
            KeyChord::plain(Key::Num0),
            KeyChord::plain(Key::Num9),
            KeyChord::plain(Key::F1),
            KeyChord::plain(Key::F12),
            KeyChord::plain(Key::ArrowLeft),
            KeyChord::plain(Key::ArrowRight),
            KeyChord::plain(Key::ArrowUp),
            KeyChord::plain(Key::ArrowDown),
            KeyChord::plain(Key::OpenBracket),
            KeyChord::plain(Key::CloseBracket),
            KeyChord::cmd(Key::Comma),
            KeyChord::cmd(Key::Plus),
            KeyChord::plain(Key::Space),
            KeyChord::plain(Key::Tab),
            KeyChord::shift(Key::Tab),
            KeyChord::plain(Key::Delete),
            KeyChord::cmd_shift(Key::Z),
            KeyChord::alt(Key::Enter),
            KeyChord::new(true, true, true, Key::F5),
        ];
        for chord in cases {
            let cfg = chord.to_config_str();
            assert!(!cfg.contains(' '), "config token must not contain spaces: {cfg}");
            assert_eq!(KeyChord::parse(&cfg), Some(chord), "round-trip failed for {cfg}");
        }

        // Friendly aliases and manual INI edits.
        assert_eq!(KeyChord::parse("Del"), Some(KeyChord::plain(Key::Delete)));
        assert_eq!(KeyChord::parse("Left"), Some(KeyChord::plain(Key::ArrowLeft)));
        assert_eq!(KeyChord::parse("Cmd+S"), Some(KeyChord::cmd(Key::S)));
        assert_eq!(KeyChord::parse("Ctrl++"), Some(KeyChord::cmd(Key::Plus)));
        assert_eq!(KeyChord::parse("+"), Some(KeyChord::plain(Key::Plus)));
        assert_eq!(KeyChord::parse("ctrl+alt+shift+["), Some(KeyChord::new(true, true, true, Key::OpenBracket)));
        assert_eq!(KeyChord::parse("0"), Some(KeyChord::plain(Key::Num0)));
        assert_eq!(KeyChord::parse(""), None);
        assert_eq!(KeyChord::parse("Bogus+A"), None);
    }

    #[test]
    fn conflict_detection_respects_scopes() {
        let mut kb = KeyBindings::default();
        // Workspace vs Interpretation does NOT conflict.
        assert!(kb.conflicts_for(Action::PrevDate, KeyChord::plain(Key::ArrowLeft)).is_empty());
        assert!(kb.conflicts_for(Action::ToggleSeriesFold, KeyChord::plain(Key::Tab)).is_empty());

        // Workspace vs Workspace conflicts.
        kb.set(Action::FitMap, vec![KeyChord::plain(Key::S)]);
        assert_eq!(kb.conflicts_for(Action::FitMap, KeyChord::plain(Key::S)), vec![Action::ToggleSatellite]);
        assert!(!kb.all_conflicts().is_empty());

        // Global vs Workspace conflicts.
        kb.reset_all();
        kb.set(Action::OpenSettings, vec![KeyChord::plain(Key::F)]);
        assert_eq!(kb.conflicts_for(Action::OpenSettings, KeyChord::plain(Key::F)), vec![Action::FitMap]);

        // Global vs Interpretation conflicts.
        kb.reset_all();
        kb.set(Action::OpenSettings, vec![KeyChord::plain(Key::O)]);
        assert_eq!(kb.conflicts_for(Action::OpenSettings, KeyChord::plain(Key::O)), vec![Action::InterpNextOpen]);
    }

    #[test]
    fn all_conflicts_excludes_non_overlapping_scope() {
        let mut kb = KeyBindings::default();
        let left = KeyChord::plain(Key::ArrowLeft);
        // PrevDate (Workspace) and InterpPrevPoint (Interpretation) both default to ArrowLeft.
        // Assign a second Workspace action (NextDate) to ArrowLeft as well.
        kb.set(Action::NextDate, vec![left]);

        let conflicts = kb.all_conflicts();
        let (_, actions) = conflicts.iter().find(|(chord, _)| *chord == left).expect("expected conflict on ArrowLeft");
        assert_eq!(actions, &vec![Action::PrevDate, Action::NextDate]);
        assert!(!actions.contains(&Action::InterpPrevPoint));
    }

    #[test]
    fn consume_exact_modifiers_and_text_focus() {
        let ctx = Context::default();
        let kb = KeyBindings::default();

        // Shift+N must not trigger plain N, and plain N must not trigger Shift+N.
        let mut input = egui::RawInput::default();
        input.events.push(key_event(Key::N, Modifiers::SHIFT));
        ctx.begin_pass(input);
        assert!(!KeyChord::plain(Key::N).consume(&ctx));
        assert!(KeyChord::shift(Key::N).consume(&ctx));
        let _ = ctx.end_pass();

        let mut input = egui::RawInput::default();
        input.events.push(key_event(Key::N, Modifiers::NONE));
        ctx.begin_pass(input);
        assert!(!KeyChord::shift(Key::N).consume(&ctx));
        assert!(KeyChord::plain(Key::N).consume(&ctx));
        let _ = ctx.end_pass();

        // can_fire_when_text_focused: command/alt/function keys yes, plain/shift-only no.
        assert!(KeyChord::cmd(Key::O).can_fire_when_text_focused());
        assert!(KeyChord::alt(Key::F).can_fire_when_text_focused());
        assert!(KeyChord::plain(Key::F5).can_fire_when_text_focused());
        assert!(!KeyChord::plain(Key::F).can_fire_when_text_focused());
        assert!(!KeyChord::shift(Key::R).can_fire_when_text_focused());

        // consume_global fires Ctrl+O even when a text widget requests keyboard focus.
        let id = egui::Id::new("text_field");
        ctx.memory_mut(|m| m.request_focus(id));
        let mut input = egui::RawInput::default();
        input.events.push(key_event(Key::O, Modifiers::CTRL));
        ctx.begin_pass(input);
        let _ = ctx.egui_wants_keyboard_input();
        assert!(kb.consume_global(&ctx, Action::OpenFiles));
        let _ = ctx.end_pass();
    }
}
