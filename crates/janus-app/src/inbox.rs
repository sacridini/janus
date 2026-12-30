//! The inbox of the open Janus: what an assistant asks to show (`janus mcp`'s open_in_janus) or another program
//! (`janus open request.json`: the QGIS plugin) shown in the window already open rather than a new one. The asker
//! writes a request (a JSON file) into the inbox folder beside Janus's data; a window watching it (an `alive-<pid>`
//! file touched every few seconds says so) takes it (renamed, so that one window only does), opens its files as
//! layers one after the other, drops its places as pins and comes to the front. A thread watches the folder and wakes
//! the window when a request arrives.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

use serde_json::Value;

use crate::app::State;

/// A window is watching when its alive file is younger than this.
const ALIVE: Duration = Duration::from_secs(15);

/// A request nobody took in this long is dropped: it must not surprise a window opened much later.
const STALE: Duration = Duration::from_secs(120);

/// The inbox folder; JANUS_INBOX names another (tests by hand).
pub fn dir() -> PathBuf {
    match std::env::var_os("JANUS_INBOX").filter(|d| !d.is_empty()) {
        Some(d) => PathBuf::from(d),
        None => crate::settings::app_data_dir().join("inbox"),
    }
}

/// Whether a window of Janus watches the inbox.
pub fn watched() -> bool {
    watched_in(&dir())
}

fn watched_in(d: &Path) -> bool {
    let Ok(rd) = std::fs::read_dir(d) else { return false };
    rd.flatten().any(|e| {
        e.file_name().to_string_lossy().starts_with("alive-")
            && e.metadata()
                .and_then(|m| m.modified())
                .is_ok_and(|t| SystemTime::now().duration_since(t).unwrap_or_default() < ALIVE)
    })
}

/// Posts a request ({paths, expression, places}) for the window watching; its file.
pub fn post(req: &Value) -> Result<PathBuf, String> {
    post_in(&dir(), req)
}

fn post_in(d: &Path, req: &Value) -> Result<PathBuf, String> {
    std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    let stamp = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |t| t.as_nanos());
    let tmp = d.join(format!("{stamp}.part"));
    std::fs::write(&tmp, req.to_string()).map_err(|e| format!("{}: {e}", tmp.display()))?;
    // whole when it appears
    let file = d.join(format!("{stamp}.json"));
    std::fs::rename(&tmp, &file).map_err(|e| format!("{}: {e}", file.display()))?;
    Ok(file)
}

/// `janus open`: the request posted into `d` for the window watching, else (nobody watches, or nobody took it
/// within `wait`: a window closed seconds ago still seems to watch) for the new one `start` starts. Which of the two
/// shows it: "open" or "new".
pub fn hand_over(
    d: &Path,
    req: &Value,
    wait: Duration,
    start: &dyn Fn() -> Result<(), String>,
) -> Result<&'static str, String> {
    let watching = watched_in(d);
    let file = post_in(d, req)?;
    if watching && taken_within(&file, wait) {
        return Ok("open");
    }
    // the request stays: the new window takes it
    if let Err(e) = start() {
        let _ = std::fs::remove_file(&file);
        return Err(e);
    }
    Ok("new")
}

/// Whether a window takes the request (its file goes) within `wait`.
fn taken_within(file: &Path, wait: Duration) -> bool {
    let t0 = Instant::now();
    while file.exists() {
        if t0.elapsed() >= wait {
            return false;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    true
}

/// What a request asks, in order.
#[derive(Debug, PartialEq)]
enum Item {
    /// a file or folder, or the files of one series (one a date), as a layer; the quantity shown
    Open(Vec<String>, Option<String>),
    /// pins (pixels of the active layer), with their classes
    Pins(Vec<(usize, usize, String)>),
}

#[derive(Default)]
pub struct Inbox {
    started: bool,
    checked: Option<Instant>,
    queue: VecDeque<Item>,
}

/// The alive file written again. Something in it: on Windows nothing written over an empty file leaves its time as it
/// was, and the window would seem gone after ALIVE.
fn touch(alive: &Path) {
    let _ = std::fs::write(alive, std::process::id().to_string());
}

/// The thread: the alive file touched every 5 s, the window woken when a request is there.
fn watch(ctx: egui::Context) {
    let d = dir();
    let alive = d.join(format!("alive-{}", std::process::id()));
    let mut touched: Option<Instant> = None;
    loop {
        if touched.is_none_or(|t| t.elapsed() >= Duration::from_secs(5)) {
            let _ = std::fs::create_dir_all(&d);
            touch(&alive);
            touched = Some(Instant::now());
        }
        if waiting(&d) {
            ctx.request_repaint();
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

/// Whether a request is in the folder.
fn waiting(d: &Path) -> bool {
    std::fs::read_dir(d).is_ok_and(|rd| rd.flatten().any(|e| e.path().extension().is_some_and(|x| x == "json")))
}

/// The requests waiting, taken (each by one window); the stale ones removed.
fn take_in(d: &Path) -> Vec<Value> {
    let Ok(rd) = std::fs::read_dir(d) else { return vec![] };
    let mut files: Vec<PathBuf> =
        rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "json")).collect();
    files.sort();
    let mut out = vec![];
    for f in files {
        let mine = f.with_extension(format!("taken-{}", std::process::id()));
        if std::fs::rename(&f, &mine).is_err() {
            continue;
        }
        // (the renaming keeps the time it was written)
        let stale = std::fs::metadata(&mine)
            .and_then(|m| m.modified())
            .is_ok_and(|t| SystemTime::now().duration_since(t).unwrap_or_default() > STALE);
        if !stale && let Some(v) = std::fs::read_to_string(&mine).ok().and_then(|t| serde_json::from_str(&t).ok()) {
            out.push(v);
        }
        let _ = std::fs::remove_file(&mine);
    }
    out
}

/// A request's items: a "paths" entry is a file or folder, or an array of the files of one series; then the pins.
fn items(req: &Value) -> Vec<Item> {
    let expr = req["expression"].as_str().filter(|e| !e.trim().is_empty()).map(String::from);
    let mut out = vec![];
    for p in req["paths"].as_array().into_iter().flatten() {
        let files: Vec<String> = match p {
            Value::String(s) => vec![s.clone()],
            Value::Array(a) => a.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
            _ => continue,
        };
        if !files.is_empty() {
            out.push(Item::Open(files, expr.clone()));
        }
    }
    let pins: Vec<(usize, usize, String)> = req["places"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|p| {
            let (c, r) = (p["col"].as_f64()?, p["row"].as_f64()?);
            Some((c as usize, r as usize, p["class"].as_str().unwrap_or("").to_string()))
        })
        .collect();
    if !pins.is_empty() {
        out.push(Item::Pins(pins));
    }
    out
}

/// The window restored if minimized, and brought to the front.
fn to_front(ctx: &egui::Context) {
    ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(false));
    ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
}

impl State {
    /// A minimized window runs no `ui`, so no `pump_inbox` (eframe runs its logic alone): restored when a request
    /// waits.
    pub(crate) fn wake_for_inbox(&self, ctx: &egui::Context) {
        if self.inbox.started && ctx.input(|i| i.viewport().minimized == Some(true)) && waiting(&dir()) {
            to_front(ctx);
        }
    }

    /// The inbox watched (not in tours and tests): its requests taken, their files opened one at a time.
    pub(crate) fn pump_inbox(&mut self, ctx: &egui::Context) {
        if self.opts.scripted() || self.opts.screenshot.is_some() || self.opts.measure_startup {
            return;
        }
        if !self.inbox.started {
            self.inbox.started = true;
            let c = ctx.clone();
            let _ = janus_gdal::thread::Builder::new().name("inbox".into()).spawn(move || watch(c));
        }
        if self.inbox.checked.is_none_or(|t| t.elapsed() >= Duration::from_millis(400)) {
            self.inbox.checked = Some(Instant::now());
            for req in take_in(&dir()) {
                self.inbox.queue.extend(items(&req));
                to_front(ctx);
            }
        }
        if self.opening.is_some() || !self.vector_loads.is_empty() {
            return;
        }
        match self.inbox.queue.pop_front() {
            Some(Item::Open(files, expr)) => {
                // as `jn a.tif b.tif`: the vector files among them layers of their own, the rest one series
                let inputs = self.take_vector_inputs(files, ctx);
                if !inputs.is_empty() {
                    let mut sel = janus_cube::BandSelection::default();
                    if let Some(e) = expr {
                        let name = janus_cube::calc::indices::find(e.trim()).map_or(String::new(), |i| i.name.clone());
                        sel.expr = janus_cube::calc::ExprId::intern(&name, e.trim());
                    }
                    self.error = None;
                    let add = !self.layers.is_empty();
                    self.opening = Some(crate::session::Opening::start_with(inputs, add, sel, ctx));
                }
                ctx.request_repaint();
            }
            Some(Item::Pins(pins)) if self.session.is_some() => {
                let before = std::mem::take(&mut self.ml.drop_class);
                for (x, y, class) in pins {
                    self.ml.drop_class = class;
                    self.drop_pin(x, y);
                }
                self.ml.drop_class = before;
                self.map.dirty = true;
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn temp(name: &str) -> PathBuf {
        let stamp = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap().as_nanos();
        let d = std::env::temp_dir().join(format!("janus-inbox-{name}-{stamp}"));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn open(files: &[&str], expr: Option<&str>) -> Item {
        Item::Open(files.iter().map(|f| f.to_string()).collect(), expr.map(String::from))
    }

    #[test]
    fn a_window_stays_watched() {
        let d = temp("alive");
        let alive = d.join("alive-1");
        touch(&alive);
        let file = std::fs::File::options().write(true).open(&alive).unwrap();
        file.set_modified(SystemTime::now() - ALIVE - Duration::from_secs(5)).unwrap();
        drop(file);
        assert!(!watched_in(&d));
        touch(&alive);
        assert!(watched_in(&d));
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_path_is_a_layer_and_an_array_one_series() {
        let req = json!({ "paths": ["a.tif", ["n_2020.tif", "n_2021.tif"], [], "b.gpkg"], "expression": " " });
        let want = [open(&["a.tif"], None), open(&["n_2020.tif", "n_2021.tif"], None), open(&["b.gpkg"], None)];
        assert_eq!(items(&req), want);
        let req = json!({ "paths": ["a.tif"], "expression": "NDVI", "places": [{ "col": 3, "row": 4 }, {}] });
        assert_eq!(items(&req), [open(&["a.tif"], Some("NDVI")), Item::Pins(vec![(3, 4, String::new())])]);
    }

    #[test]
    fn old_requests_are_dropped() {
        let d = temp("stale");
        let old = post_in(&d, &json!({ "paths": ["old.tif"] })).unwrap();
        let file = std::fs::File::options().write(true).open(&old).unwrap();
        file.set_modified(SystemTime::now() - STALE - Duration::from_secs(5)).unwrap();
        drop(file);
        post_in(&d, &json!({ "paths": ["new.tif"] })).unwrap();
        let got = take_in(&d);
        assert_eq!(got, [json!({ "paths": ["new.tif"] })]);
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 0);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_request_goes_to_the_window_that_takes_it_else_to_a_new_one() {
        let d = temp("hand");
        let req = json!({ "paths": ["a.tif"] });
        let wait = Duration::from_millis(300);
        let never = || -> Result<(), String> { panic!("no new window here") };
        // nobody watches: a new window, the request left for it
        assert!(!watched_in(&d));
        assert_eq!(hand_over(&d, &req, wait, &|| Ok(())), Ok("new"));
        assert_eq!(take_in(&d), std::slice::from_ref(&req));
        // a new window that does not start: nothing left behind
        assert_eq!(hand_over(&d, &req, wait, &|| Err("no".into())), Err("no".into()));
        assert!(!waiting(&d));
        // a window that watches and takes it
        std::fs::write(d.join("alive-1"), b"").unwrap();
        assert!(watched_in(&d));
        let folder = d.clone();
        let window = janus_gdal::thread::spawn(move || {
            while take_in(&folder).is_empty() {
                std::thread::sleep(Duration::from_millis(20));
            }
        });
        assert_eq!(hand_over(&d, &req, Duration::from_secs(20), &never), Ok("open"));
        window.join().unwrap();
        // one closed a moment ago: it seems to watch, nobody takes it
        assert_eq!(hand_over(&d, &req, wait, &|| Ok(())), Ok("new"));
        assert!(waiting(&d));
        std::fs::remove_dir_all(&d).unwrap();
    }
}
