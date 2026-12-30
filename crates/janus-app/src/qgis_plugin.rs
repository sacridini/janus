//! The QGIS plugin put into QGIS's profiles, checked and repaired: `janus qgis` (cli.rs) and Help > QGIS plugin...
//! come here. What goes into a profile is a thin loader (`qgis/janus_qgis` of the repository, built into the
//! program): the tools themselves stay with Janus and are always of its version. Only the plugin's own folder of a
//! profile is ever changed: not QGIS's settings, which it writes again on closing; whoever uses it ticks the plugin
//! once in QGIS's plugin manager. Nothing here runs unless asked: nothing is shown or offered at the start.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, channel};

use egui::{Color32, RichText, Ui};

use crate::theme;

/// The loader's files.
const LOADER: [(&str, &[u8]); 5] = [
    ("__init__.py", include_bytes!("../../../qgis/janus_qgis/__init__.py")),
    ("icon.svg", include_bytes!("../../../qgis/janus_qgis/icon.svg")),
    ("locate.py", include_bytes!("../../../qgis/janus_qgis/locate.py")),
    ("metadata.txt", include_bytes!("../../../qgis/janus_qgis/metadata.txt")),
    ("plugin.py", include_bytes!("../../../qgis/janus_qgis/plugin.py")),
];
/// The loader's file with the path of the janus that put it there.
const PROGRAM: &str = "program.txt";
/// The plugin's folder in a profile's `python/plugins`.
const FOLDER: &str = "janus_qgis";
/// What the metadata of a plugin of ours says its repository is.
const OURS: &str = "https://github.com/sacridini/janus";
/// The package of the tools that come with the program (`locate.py`'s PACKAGE).
const PACKAGE: &str = "janus_processing";
const ABSENT: &str = "The plugin is not in this profile.";
/// How to switch the plugin on, said wherever it was just put.
pub const ENABLE: &str = "In QGIS (closed and opened again if it is open), tick Janus in Plugins > Manage and Install \
                          Plugins > Installed. Its tools are then in the Processing toolbox.";

/// Where to work: the janus the plugin is to use, and the folders that hold `QGIS3` and `QGIS4`.
#[derive(Clone, Debug)]
pub struct Place {
    pub program: PathBuf,
    pub roots: Vec<PathBuf>,
}

/// A profile of QGIS.
#[derive(Clone, Debug, PartialEq)]
pub struct Profile {
    /// QGIS's generation (3, 4).
    pub qgis: u8,
    pub name: String,
    pub dir: PathBuf,
}

/// How something checked is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Good,
    /// Something for the person to do, or to know.
    Note,
    Wrong,
}

/// Something checked: what it is, how it is, why (a sentence), and whether [`repair`] puts it right.
#[derive(Clone, Debug, PartialEq)]
pub struct Check {
    pub what: String,
    pub state: State,
    pub why: String,
    pub repair: bool,
}

impl Check {
    fn new(what: impl Into<String>, state: State, why: impl Into<String>, repair: bool) -> Check {
        Check { what: what.into(), state, why: why.into(), repair }
    }
}

/// How the plugin is in a profile.
#[derive(Clone, Debug, PartialEq)]
enum Found {
    None,
    /// The loader of this Janus, whole.
    Same,
    /// Ours, of another version, changed or with files missing.
    Other,
    /// A link (of someone who develops the plugin): left as it is.
    Link,
    /// A folder of that name that is not ours: never touched.
    Foreign,
}

/// What taking the plugin out of a profile did.
#[derive(Clone, Debug, PartialEq)]
pub enum Removed {
    Taken,
    Absent,
    /// Why it was left.
    Left(String),
}

impl Place {
    /// This program and the user's QGIS profiles (`JANUS_QGIS_PROFILES` names another folder of them).
    pub fn here() -> Place {
        let program = std::env::current_exe().unwrap_or_else(|_| "janus".into());
        let roots = match std::env::var_os("JANUS_QGIS_PROFILES").filter(|d| !d.is_empty()) {
            Some(d) => vec![PathBuf::from(d)],
            None => roots(),
        };
        Place { program, roots }
    }

    /// The profiles found, by QGIS's generation and name.
    pub fn profiles(&self) -> Vec<Profile> {
        let mut out = Vec::new();
        for root in &self.roots {
            for qgis in [3u8, 4] {
                let Ok(dirs) = std::fs::read_dir(root.join(format!("QGIS{qgis}")).join("profiles")) else { continue };
                let mut found: Vec<Profile> = dirs
                    .filter_map(|d| d.ok())
                    .filter(|d| d.path().is_dir())
                    .map(|d| Profile { qgis, name: d.file_name().to_string_lossy().into_owned(), dir: d.path() })
                    .collect();
                found.sort_by(|a, b| a.name.cmp(&b.name));
                out.extend(found);
            }
        }
        out
    }
}

/// The folders that hold QGIS's `QGIS3` and `QGIS4` for this user (on Linux also those of the Flatpak).
fn roots() -> Vec<PathBuf> {
    let var = |v: &str| std::env::var_os(v).map(PathBuf::from).filter(|p| p.is_absolute());
    if cfg!(windows) {
        return var("APPDATA").map(|d| d.join("QGIS")).into_iter().collect();
    }
    let Some(home) = var("HOME") else { return Vec::new() };
    if cfg!(target_os = "macos") {
        return vec![home.join("Library/Application Support/QGIS")];
    }
    vec![
        var("XDG_DATA_HOME").unwrap_or_else(|| home.join(".local/share")).join("QGIS"),
        home.join(".var/app/org.qgis.qgis/data/QGIS"),
    ]
}

impl Profile {
    fn plugins(&self) -> PathBuf {
        self.dir.join("python").join("plugins")
    }

    fn folder(&self) -> PathBuf {
        self.plugins().join(FOLDER)
    }

    /// How a message calls it.
    pub fn title(&self) -> String {
        format!("QGIS {}, profile {}", self.qgis, self.name)
    }

    fn found(&self) -> Found {
        let dir = self.folder();
        let Ok(at) = std::fs::symlink_metadata(&dir) else { return Found::None };
        if at.file_type().is_symlink() {
            return Found::Link;
        }
        if !at.is_dir() {
            return Found::Foreign;
        }
        match std::fs::read_to_string(dir.join("metadata.txt")) {
            Ok(m) if !ours(&m) => return Found::Foreign,
            Ok(_) => {}
            // (without its metadata it is ours only when nothing else is in it)
            Err(_) if !only_ours(&dir) => return Found::Foreign,
            Err(_) => {}
        }
        let same = LOADER.iter().all(|(name, bytes)| std::fs::read(dir.join(name)).is_ok_and(|b| b == *bytes));
        if same { Found::Same } else { Found::Other }
    }

    /// Whether the plugin is ticked in QGIS's plugin manager; none when QGIS has not written its settings yet.
    fn enabled(&self) -> Option<bool> {
        let ini = std::fs::read(self.dir.join("QGIS").join(format!("QGIS{}.ini", self.qgis))).ok()?;
        let mut here = false;
        for line in String::from_utf8_lossy(&ini).lines().map(str::trim) {
            if line.starts_with('[') {
                here = line == "[PythonPlugins]";
            } else if here
                && let Some((k, v)) = line.split_once('=')
                && k.trim() == FOLDER
            {
                return Some(v.trim() == "true");
            }
        }
        Some(false)
    }

    /// The janus the loader was told to use.
    fn program(&self) -> Option<PathBuf> {
        let t = std::fs::read_to_string(self.folder().join(PROGRAM)).ok()?;
        Some(PathBuf::from(t.trim())).filter(|p| !p.as_os_str().is_empty())
    }

    /// Other folders of plugins that say they are Janus's (unpacked by hand under another name).
    fn doubles(&self) -> Vec<PathBuf> {
        let Ok(dirs) = std::fs::read_dir(self.plugins()) else { return Vec::new() };
        dirs.filter_map(|d| d.ok().map(|d| d.path()))
            .filter(|d| d.file_name().is_some_and(|n| n != FOLDER))
            .filter(|d| std::fs::read_to_string(d.join("metadata.txt")).is_ok_and(|m| ours(&m)))
            .collect()
    }

    /// Puts the loader in the profile, over an older or a broken one.
    pub fn install(&self, program: &Path) -> Result<(), String> {
        if let Some(why) = refusal(program) {
            return Err(why);
        }
        let dir = self.folder();
        match self.found() {
            Found::Link => return Err(format!("{} is a link: left as it is.", dir.display())),
            Found::Foreign => return Err(format!("{} is not Janus's plugin: left as it is.", dir.display())),
            Found::None | Found::Same | Found::Other => {}
        }
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let program = program.to_string_lossy();
        for (name, bytes) in LOADER.iter().copied().chain([(PROGRAM, program.as_bytes())]) {
            let (file, new) = (dir.join(name), dir.join(format!("{name}.new")));
            std::fs::write(&new, bytes)
                .and_then(|()| std::fs::rename(&new, &file))
                .map_err(|e| format!("{}: {e}", file.display()))?;
        }
        Ok(())
    }

    /// Takes the loader out of the profile: its files, and its folder when nothing else is in it. With `of`, only a
    /// loader that janus put there, or one whose janus is gone (what Janus's uninstaller asks).
    pub fn uninstall(&self, of: Option<&Path>) -> Result<Removed, String> {
        let dir = self.folder();
        match self.found() {
            Found::None => return Ok(Removed::Absent),
            Found::Link => return Ok(Removed::Left(format!("{} is a link: left as it is.", dir.display()))),
            Found::Foreign => {
                return Ok(Removed::Left(format!("{} is not Janus's plugin: left as it is.", dir.display())));
            }
            Found::Same | Found::Other => {}
        }
        if let Some(this) = of {
            match self.program() {
                Some(p) if same_file(&p, this) || !p.is_file() => {}
                Some(p) => return Ok(Removed::Left(format!("Left in: it uses another Janus, {}.", p.display()))),
                None => return Ok(Removed::Left("Left in: it does not say which Janus it uses.".into())),
            }
        }
        let gone = |r: std::io::Result<()>, p: &Path| match r {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(format!("{}: {e}", p.display())),
            _ => Ok(()),
        };
        for name in LOADER.iter().map(|(n, _)| *n).chain([PROGRAM]) {
            let f = dir.join(name);
            gone(std::fs::remove_file(&f), &f)?;
        }
        // (what Python compiled of them)
        let cache = dir.join("__pycache__");
        gone(std::fs::remove_dir_all(&cache), &cache)?;
        let _ = std::fs::remove_dir(&dir);
        Ok(Removed::Taken)
    }

    fn check(&self, program: &Path) -> Vec<Check> {
        let what = self.title();
        let mut out = Vec::new();
        match self.found() {
            Found::None => out.push(Check::new(&what, State::Wrong, ABSENT, true)),
            Found::Link => {
                let to = std::fs::read_link(self.folder()).unwrap_or_default();
                let why = format!("The plugin is a link to {}: left as it is.", to.display());
                out.push(Check::new(&what, State::Note, why, false));
            }
            Found::Foreign => out.push(Check::new(
                &what,
                State::Wrong,
                format!("{} is of another plugin: move it elsewhere, then repair.", self.folder().display()),
                false,
            )),
            Found::Other => out.push(Check::new(
                &what,
                State::Wrong,
                "The plugin is of another version of Janus, was changed or lacks files.",
                true,
            )),
            Found::Same => {
                let (state, why, repair) = match self.program() {
                    Some(p) if !p.is_file() => {
                        (State::Wrong, format!("The plugin looks for Janus at {}, which is gone.", p.display()), true)
                    }
                    Some(p) if !same_file(&p, program) => {
                        (State::Wrong, format!("The plugin uses another Janus, {}.", p.display()), true)
                    }
                    None => (State::Wrong, "The plugin does not know where Janus is.".to_string(), true),
                    Some(_) if self.enabled() == Some(true) => {
                        (State::Good, "The plugin is installed and on.".to_string(), false)
                    }
                    Some(_) => (State::Note, format!("The plugin is installed, but not on yet. {ENABLE}"), false),
                };
                out.push(Check::new(&what, state, why, repair));
            }
        }
        for d in self.doubles() {
            let why = format!("A second copy of the plugin is in {}: remove it in QGIS's plugin manager.", d.display());
            out.push(Check::new(&what, State::Wrong, why, false));
        }
        out
    }
}

/// Whether a plugin's metadata is of Janus's: its repository is Janus's, not merely a text that mentions it.
fn ours(metadata: &str) -> bool {
    metadata
        .lines()
        .filter_map(|l| l.split_once('='))
        .any(|(k, v)| k.trim() == "repository" && v.trim().trim_end_matches('/') == OURS)
}

/// Whether a folder has nothing but files of the loader.
fn only_ours(dir: &Path) -> bool {
    std::fs::read_dir(dir).is_ok_and(|files| {
        files.filter_map(|f| f.ok()).all(|f| {
            let n = f.file_name().to_string_lossy().into_owned();
            let n = n.strip_suffix(".new").unwrap_or(&n);
            n == "__pycache__" || n == PROGRAM || LOADER.iter().any(|(l, _)| *l == n)
        })
    })
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}

/// The folder of the tools that come with a program, as the loader's `locate.py` finds it (`JANUS_QGIS_TOOLS` first).
fn tools_of(program: &Path) -> Option<PathBuf> {
    let has = |d: &PathBuf| d.join(PACKAGE).join("__init__.py").is_file();
    if let Some(d) = std::env::var_os("JANUS_QGIS_TOOLS").filter(|d| !d.is_empty()) {
        return Some(PathBuf::from(d)).filter(has);
    }
    let program = program.canonicalize().ok()?;
    // (without Windows's \\?\ in front, which messages would show)
    let program = program.to_str().and_then(|p| p.strip_prefix(r"\\?\")).map_or(program.clone(), PathBuf::from);
    let here = program.parent()?;
    let up = here.parent().unwrap_or(here);
    [here.join("qgis"), up.join("Resources/qgis"), up.join("share/janus/qgis")].into_iter().find(has)
}

/// Why a macOS program at this path is no place for the plugin to look: run from the disk image, or from the copy
/// macOS makes of a program not yet moved.
fn not_moved(program: &Path) -> Option<String> {
    let p = program.to_string_lossy();
    (p.contains("/AppTranslocation/") || p.starts_with("/Volumes/")).then(|| {
        format!(
            "Move Janus to Applications first, then open it from there: it is running from {p}, where the plugin \
             would not find it later."
        )
    })
}

/// Why the plugin cannot be put in with this program, if it cannot.
fn refusal(program: &Path) -> Option<String> {
    if cfg!(target_os = "macos")
        && let Some(why) = not_moved(program)
    {
        return Some(why);
    }
    tools_of(program)
        .is_none()
        .then(|| format!("This Janus came without its QGIS tools: install it again from {OURS}/releases/latest."))
}

/// Why nothing can be put in any profile with this janus.
pub fn cannot_install(place: &Place) -> Option<String> {
    refusal(&place.program)
}

/// Everything the plugin needs, checked; nothing is changed.
pub fn status(place: &Place) -> Vec<Check> {
    let program = &place.program;
    let v = env!("CARGO_PKG_VERSION");
    let mut out = vec![Check::new("Janus", State::Good, format!("Janus {v} ({}).", program.display()), false)];
    let refused = refusal(program);
    out.push(match (&refused, tools_of(program)) {
        (None, Some(d)) => Check::new("QGIS tools", State::Good, format!("The tools are in {}.", d.display()), false),
        (why, _) => Check::new("QGIS tools", State::Wrong, why.clone().unwrap_or_default(), false),
    });
    let profiles = place.profiles();
    if profiles.is_empty() {
        let why = "No profile of QGIS 3 or 4 was found: open QGIS once, then come back.";
        out.push(Check::new("QGIS", State::Wrong, why, false));
    }
    out.extend(profiles.iter().flat_map(|p| p.check(program)));
    if refused.is_some() {
        out.iter_mut().for_each(|c| c.repair = false);
    }
    out
}

/// Puts right what [`status`] finds and can be: the plugin whole, of this version and using this Janus in every
/// profile. What there is to tell then, a profile that could not be changed included.
pub fn repair(place: &Place) -> Vec<Check> {
    let mut failed = Vec::new();
    if refusal(&place.program).is_none() {
        for p in place.profiles() {
            if p.check(&place.program).iter().any(|c| c.repair)
                && let Err(e) = p.install(&place.program)
            {
                failed.push(Check::new(p.title(), State::Wrong, e, false));
            }
        }
    }
    let mut out = status(place);
    out.extend(failed);
    out
}

/// The plugin taken out of every profile, and what there is to tell then.
fn remove_all(place: &Place) -> Vec<Check> {
    let failed: Vec<Check> = place
        .profiles()
        .iter()
        .filter_map(|p| Some(Check::new(p.title(), State::Wrong, p.uninstall(None).err()?, false)))
        .collect();
    let mut out = status(place);
    out.extend(failed);
    out
}

/// Help > QGIS plugin...: what was checked, and the buttons that put it right or take it out.
#[derive(Default)]
pub struct QgisUi {
    pub open: bool,
    /// What was checked last.
    checks: Option<Vec<Check>>,
    job: Option<Receiver<Vec<Check>>>,
    /// The last thing asked for, told above the checks.
    said: Option<String>,
}

impl QgisUi {
    /// Opened, its checks made anew.
    pub fn show(&mut self) {
        *self = QgisUi { open: true, ..Default::default() };
    }

    /// Open, its first checks not in yet.
    pub fn checking(&self) -> bool {
        self.open && self.checks.is_none()
    }

    /// The work done in a thread, on this program and the user's profiles.
    fn start(&mut self, ctx: &egui::Context, work: fn(&Place) -> Vec<Check>) {
        let (tx, rx) = channel();
        let ctx = ctx.clone();
        janus_gdal::thread::spawn(move || {
            let _ = tx.send(work(&Place::here()));
            ctx.request_repaint();
        });
        self.job = Some(rx);
    }

    pub fn ui(&mut self, ctx: &egui::Context) {
        if !self.open {
            return;
        }
        if let Some(rx) = &self.job
            && let Ok(c) = rx.try_recv()
        {
            self.checks = Some(c);
            self.job = None;
        }
        if self.checks.is_none() && self.job.is_none() {
            self.start(ctx, status);
        }
        let mut open = true;
        crate::panels::fitted_window("QGIS plugin", ctx, 480.0)
            .open(&mut open)
            .collapsible(false)
            .show(ctx, |ui| crate::panels::fitted_body(ui, |ui| self.body(ui)));
        self.open &= open;
    }

    fn body(&mut self, ui: &mut Ui) {
        ui.add(
            egui::Label::new(
                RichText::new(
                    "Janus's tools in QGIS's Processing toolbox (its model designer, batch runs and Python too), \
                     computed by this Janus.",
                )
                .weak(),
            )
            .wrap(),
        );
        ui.add_space(8.0);
        if let Some(t) = &self.said {
            ui.add(egui::Label::new(t).wrap());
            ui.add_space(6.0);
        }
        let checks = self.checks.clone().unwrap_or_default();
        for c in &checks {
            check_ui(ui, c);
        }
        let busy = self.job.is_some();
        ui.separator();
        ui.horizontal(|ui| {
            let fixable = checks.iter().any(|c| c.repair);
            let new = checks.iter().filter(|c| c.repair).all(|c| c.why == ABSENT);
            let label = if new { "Add to QGIS" } else { "Repair" };
            let main = if fixable { theme::primary_button(label) } else { egui::Button::new(label) };
            if ui.add_enabled(fixable && !busy, main).clicked() {
                self.said = None;
                self.start(ui.ctx(), repair);
            }
            if ui.add_enabled(!busy, egui::Button::new("Check again")).clicked() {
                self.said = None;
                self.start(ui.ctx(), status);
            }
            if ui
                .add_enabled(!busy && !checks.is_empty(), egui::Button::new("Remove from QGIS"))
                .on_hover_text("Takes the plugin out of every profile of QGIS; Janus stays")
                .clicked()
            {
                self.said = Some("Taken out of QGIS: close it and open it again if it is open.".into());
                self.start(ui.ctx(), remove_all);
            }
            if busy {
                ui.spinner();
            }
        });
    }
}

fn check_ui(ui: &mut Ui, c: &Check) {
    let (icon, colour) = match c.state {
        State::Good => ("✔", Color32::from_rgb(80, 180, 110)),
        State::Note => ("ℹ", theme::accent()),
        State::Wrong => ("⚠", theme::warning()),
    };
    ui.horizontal_top(|ui| {
        ui.colored_label(colour, icon);
        ui.vertical(|ui| {
            ui.strong(&c.what);
            ui.add(egui::Label::new(&c.why).wrap());
        });
    });
    ui.add_space(6.0);
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) struct Home(PathBuf);

    impl Drop for Home {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A user's folder with a profile of QGIS 3 and two of QGIS 4, and a file for the program with its tools.
    pub(crate) fn home(name: &str) -> (Home, Place) {
        let dir = std::env::temp_dir().join(format!("janus-qgis-plugin-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for p in ["QGIS3/profiles/default", "QGIS4/profiles/default", "QGIS4/profiles/ação"] {
            std::fs::create_dir_all(dir.join("QGIS").join(p)).unwrap();
        }
        let program = dir.join("janus");
        std::fs::write(&program, "").unwrap();
        std::fs::create_dir_all(dir.join("qgis").join(PACKAGE)).unwrap();
        std::fs::write(dir.join("qgis").join(PACKAGE).join("__init__.py"), "").unwrap();
        let place = Place { program, roots: vec![dir.join("QGIS")] };
        (Home(dir), place)
    }

    fn of(p: &Profile, program: &Path) -> (State, bool, String) {
        let c = p.check(program).remove(0);
        (c.state, c.repair, c.why)
    }

    #[test]
    fn put_in_every_profile_and_taken_out() {
        let (_home, place) = home("install");
        let profiles = place.profiles();
        assert_eq!(
            profiles.iter().map(|p| (p.qgis, p.name.as_str())).collect::<Vec<_>>(),
            [(3, "default"), (4, "ação"), (4, "default")]
        );
        for p in &profiles {
            assert_eq!(of(p, &place.program).0, State::Wrong);
            p.install(&place.program).unwrap();
            // (installed, not ticked yet)
            assert_eq!(of(p, &place.program).0, State::Note);
            assert_eq!(p.program().unwrap(), place.program);
        }
        let p = &profiles[0];
        let ini = p.dir.join("QGIS/QGIS3.ini");
        std::fs::create_dir_all(p.dir.join("QGIS")).unwrap();
        let text = "[app]\njanus_qgis=false\n[PythonPlugins]\njanus_qgis=true\n";
        std::fs::write(&ini, text).unwrap();
        assert_eq!(of(p, &place.program).0, State::Good);
        // what Python compiled goes too; a file of the user's stays, with its folder; QGIS's settings are not written
        std::fs::create_dir_all(p.folder().join("__pycache__")).unwrap();
        std::fs::write(profiles[1].folder().join("notes.txt"), "mine").unwrap();
        for p in &profiles {
            assert_eq!(p.uninstall(None).unwrap(), Removed::Taken);
            // (once only: with the user's file alone in it, the folder is no longer the plugin)
            assert_ne!(p.uninstall(None).unwrap(), Removed::Taken);
        }
        assert!(!p.folder().exists());
        assert_eq!(std::fs::read_dir(profiles[1].folder()).unwrap().count(), 1);
        assert_eq!(std::fs::read_to_string(&ini).unwrap(), text);
    }

    /// Each fault of the list is found and told, and repaired when it can be.
    #[test]
    fn faults_are_found_and_repaired() {
        let (_home, place) = home("faults");
        let p = &place.profiles()[0];
        let breaks: [(&str, &dyn Fn()); 5] = [
            ("lacks files", &|| std::fs::remove_file(p.folder().join("plugin.py")).unwrap()),
            ("lacks files", &|| std::fs::remove_file(p.folder().join("metadata.txt")).unwrap()),
            ("another version", &|| std::fs::write(p.folder().join("locate.py"), "old").unwrap()),
            ("which is gone", &|| std::fs::write(p.folder().join(PROGRAM), "/nowhere/janus").unwrap()),
            ("does not know", &|| std::fs::remove_file(p.folder().join(PROGRAM)).unwrap()),
        ];
        for (told, broken) in breaks {
            p.install(&place.program).unwrap();
            broken();
            let (state, fixable, why) = of(p, &place.program);
            assert!(state == State::Wrong && fixable && why.contains(told), "{told}: {why}");
            repair(&place);
            assert_eq!(of(p, &place.program).0, State::Note, "{told}");
        }
        // another Janus on the computer
        let other = place.program.with_file_name("other");
        std::fs::write(&other, "").unwrap();
        p.install(&other).unwrap();
        assert!(of(p, &place.program).2.contains("another Janus"));
        // a second copy: told, not touched; a plugin that only mentions Janus is not one
        let double = p.plugins().join("janus-main");
        std::fs::create_dir_all(&double).unwrap();
        std::fs::write(double.join("metadata.txt"), format!("name=Janus\nrepository={OURS}\n")).unwrap();
        for (folder, metadata) in [
            ("mentions", format!("about=Works with {OURS}\nrepository=https://example.org/x\n")),
            ("fork", format!("repository={OURS}-helper\n")),
        ] {
            std::fs::create_dir_all(p.plugins().join(folder)).unwrap();
            std::fs::write(p.plugins().join(folder).join("metadata.txt"), metadata).unwrap();
        }
        repair(&place);
        let checks = p.check(&place.program);
        assert!(checks.len() == 2 && checks[1].why.contains("second copy") && double.is_dir(), "{checks:?}");
        assert!(checks[1].why.contains("janus-main"), "{}", checks[1].why);
    }

    /// A folder of the same name that is not ours is never changed.
    #[test]
    fn another_plugin_is_left_alone() {
        let (_home, place) = home("foreign");
        let p = &place.profiles()[0];
        std::fs::create_dir_all(p.folder()).unwrap();
        let mentions = format!("name=Something else\nabout=unlike {OURS}");
        for (file, text) in [("metadata.txt", mentions.as_str()), ("main.py", "x = 1")] {
            std::fs::write(p.folder().join(file), text).unwrap();
            assert!(p.install(&place.program).is_err());
            assert!(matches!(p.uninstall(None).unwrap(), Removed::Left(_)));
            let (state, fixable, _) = of(p, &place.program);
            assert_eq!((state, fixable), (State::Wrong, false));
            repair(&place);
            assert_eq!(std::fs::read_to_string(p.folder().join(file)).unwrap(), text);
            std::fs::remove_file(p.folder().join("metadata.txt")).ok();
        }
    }

    /// The uninstaller's removal: its own loaders and those of a Janus that is gone, not another's.
    #[test]
    fn only_of_this_janus() {
        let (_home, place) = home("this");
        let profiles = place.profiles();
        let other = place.program.with_file_name("other");
        std::fs::write(&other, "").unwrap();
        profiles[0].install(&place.program).unwrap();
        profiles[1].install(&other).unwrap();
        let this = Some(place.program.as_path());
        assert_eq!(profiles[0].uninstall(this).unwrap(), Removed::Taken);
        assert!(matches!(profiles[1].uninstall(this).unwrap(), Removed::Left(why) if why.contains("another Janus")));
        assert!(profiles[1].folder().join("plugin.py").is_file());
        std::fs::remove_file(&other).unwrap();
        assert_eq!(profiles[1].uninstall(this).unwrap(), Removed::Taken);
        assert_eq!(profiles[2].uninstall(this).unwrap(), Removed::Absent);
    }

    #[test]
    fn without_its_tools_nothing_is_put_in() {
        let (home, place) = home("tools");
        std::fs::remove_dir_all(home.0.join("qgis")).unwrap();
        for p in place.profiles() {
            assert!(p.install(&place.program).unwrap_err().contains("without its QGIS tools"));
        }
        let checks = repair(&place);
        assert!(checks.iter().all(|c| !c.repair));
        assert!(checks.iter().any(|c| c.what == "QGIS tools" && c.state == State::Wrong));
        assert!(place.profiles().iter().all(|p| !p.folder().exists()));
    }

    #[test]
    fn a_program_not_moved_out_of_its_disk_image() {
        for p in [
            "/Volumes/Janus/Janus.app/Contents/MacOS/janus",
            "/private/var/folders/a/T/AppTranslocation/1234/d/Janus.app/Contents/MacOS/janus",
        ] {
            assert!(not_moved(Path::new(p)).unwrap().starts_with("Move Janus to Applications first"), "{p}");
        }
        assert_eq!(not_moved(Path::new("/Applications/Janus.app/Contents/MacOS/janus")), None);
        assert_eq!(not_moved(Path::new("/Users/a/Volumes/janus")), None);
    }

    #[test]
    fn no_qgis_is_told() {
        let (_home, mut place) = home("none");
        place.roots.clear();
        let c = status(&place);
        let last = c.last().unwrap();
        assert!(last.state == State::Wrong && !last.repair && last.why.contains("open QGIS once"));
    }
}
