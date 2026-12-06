//! File > Open recent: what the user opened last (series, folders, URLs, NetCDF variables, vector files), kept in the
//! settings (`RecentFile=` lines) and opened again as a new layer by the same functions as Open file(s) and Open
//! vector file. Projects have their own list; what a tool made, the STAC and climate series and the web layers are
//! not kept here.

use std::path::Path;

use crate::app::State;
use crate::settings::RecentEntry;

/// The name an entry is listed by: its first input's file (a URL's last part, a folder's name), with a NetCDF
/// variable's name after it; with several files, "and N more".
pub(crate) fn recent_name(e: &RecentEntry) -> String {
    let first = e.inputs.first().map_or("", String::as_str);
    let file = janus_cube::dataset_file(first);
    let base = file.split(['?', '#']).next().unwrap_or(file);
    let last = base.trim_end_matches(['/', '\\']).rsplit(['/', '\\']).next().unwrap_or(base);
    let mut name = if last.is_empty() { first.to_string() } else { last.to_string() };
    // a variable: NETCDF:"file":name
    if file.len() < first.len()
        && let Some(var) = first.rsplit_once("\":").map(|x| x.1).filter(|v| !v.is_empty())
    {
        name = format!("{name} ({})", var.trim_matches('"'));
    }
    match e.inputs.len() {
        0 | 1 => name,
        n => format!("{name} and {} more", n - 1),
    }
}

/// The first local path of an entry that is gone (None: all are there, or are remote or of a kind not checked).
pub(crate) fn recent_missing(e: &RecentEntry) -> Option<String> {
    e.inputs.iter().find_map(|i| {
        let file = janus_cube::dataset_file(i);
        let local = !janus_cube::is_remote_path(i)
            && !file.starts_with("/vsi")
            && !file.get(2..).is_some_and(|r| r.contains(':'));
        (local && !Path::new(file).exists()).then(|| file.to_string())
    })
}

/// Each entry's label for the palette: its name, with its folder when another entry has the same name.
pub(crate) fn recent_labels(entries: &[RecentEntry]) -> Vec<String> {
    let names: Vec<String> = entries.iter().map(recent_name).collect();
    names
        .iter()
        .zip(entries)
        .map(|(n, e)| {
            if names.iter().filter(|x| *x == n).count() < 2 {
                return n.clone();
            }
            let first = janus_cube::dataset_file(e.inputs.first().map_or("", String::as_str));
            let parent = first.trim_end_matches(['/', '\\']).rsplit_once(['/', '\\']).map_or("", |p| p.0);
            format!("{n} ({parent})")
        })
        .collect()
}

/// An input as an absolute path (so that it opens from any working directory): a URL, a /vsi path and a
/// `DRIVER:...` string are left alone; of `NETCDF:"file":variable` the quoted file is made absolute. Not
/// `canonicalize`, which gives Windows paths a `\\?\` prefix.
pub(crate) fn absolute_input(input: &str) -> String {
    let file = janus_cube::dataset_file(input);
    if janus_cube::is_remote_path(input) || file.starts_with("/vsi") {
        return input.to_string();
    }
    // a quoted file inside a driver's string, else a plain path (a colon past a drive letter is another syntax)
    if file.len() == input.len() && file.get(2..).is_some_and(|r| r.contains(':')) {
        return input.to_string();
    }
    let Ok(abs) = std::path::absolute(file) else { return input.to_string() };
    let start = file.as_ptr() as usize - input.as_ptr() as usize;
    format!("{}{}{}", &input[..start], abs.to_string_lossy(), &input[start + file.len()..])
}

impl State {
    /// An opening that went through: kept first in the recent files, with absolute paths (a canvas of vector layers
    /// and projects are not files).
    pub(crate) fn remember_recent(&mut self, vector: bool, inputs: &[String]) {
        if inputs.is_empty()
            || crate::canvas_layer::is_canvas(inputs)
            || inputs.iter().any(|p| crate::project::is_project_file(p))
        {
            return;
        }
        let inputs = inputs.iter().map(|p| absolute_input(p)).collect();
        self.settings.s.remember_recent(RecentEntry { vector, inputs });
        self.settings.changed();
    }

    /// An entry opened again as a new layer, as Open file(s) or Open vector file would.
    pub(crate) fn open_recent(&mut self, e: &RecentEntry, ctx: &egui::Context) {
        if e.vector {
            self.add_vector_files_recent(e.inputs.clone(), ctx);
        } else {
            self.open_inputs(e.inputs.clone(), true, ctx);
        }
    }

    pub(crate) fn clear_recent(&mut self) {
        self.settings.s.recent_files.clear();
        self.settings.changed();
    }

    /// File > Open recent.
    pub(crate) fn recent_menu(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let recent = self.settings.s.recent_files.clone();
        let labels = recent_labels(&recent);
        let r = ui.add_enabled_ui(!recent.is_empty(), |ui| {
            ui.menu_button("Open recent", |ui| {
                for (e, label) in recent.iter().zip(&labels) {
                    let missing = recent_missing(e);
                    let r = ui.add_enabled(missing.is_none(), egui::Button::new(label));
                    let r = match &missing {
                        Some(p) => r.on_disabled_hover_text(format!("Not found: {p}")),
                        None => r.on_hover_text(e.inputs.join("\n")),
                    };
                    if r.clicked() {
                        ui.close();
                        self.open_recent(e, &ctx);
                    }
                }
                ui.separator();
                if ui.button("Clear recent").clicked() {
                    ui.close();
                    self.clear_recent();
                }
            })
        });
        if recent.is_empty() {
            r.inner.response.on_disabled_hover_text("Nothing opened yet");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(inputs: &[&str]) -> RecentEntry {
        RecentEntry { vector: false, inputs: inputs.iter().map(|s| s.to_string()).collect() }
    }

    #[test]
    fn names() {
        assert_eq!(recent_name(&entry(&["C:\\data\\a.tif"])), "a.tif");
        assert_eq!(recent_name(&entry(&["/data/x/"])), "x");
        assert_eq!(recent_name(&entry(&["C:\\d\\1.tif", "C:\\d\\2.tif", "C:\\d\\3.tif"])), "1.tif and 2 more");
        assert_eq!(recent_name(&entry(&["https://h.org/cog/b04.tif?sig=1"])), "b04.tif");
        assert_eq!(recent_name(&entry(&["NETCDF:\"C:\\d\\t.nc\":tas"])), "t.nc (tas)");
        let two = [entry(&["/a/x.tif"]), entry(&["/b/x.tif"]), entry(&["/b/y.tif"])];
        assert_eq!(recent_labels(&two), ["x.tif (/a)", "x.tif (/b)", "y.tif"]);
    }

    #[test]
    fn absolute_inputs() {
        let cwd = std::env::current_dir().unwrap();
        let abs = std::path::absolute("rel/a.tif").unwrap().to_string_lossy().into_owned();
        assert_eq!(absolute_input("rel/a.tif"), abs);
        assert!(
            Path::new(&absolute_input("A")).is_absolute() && absolute_input("A").starts_with(cwd.to_str().unwrap())
        );
        assert_eq!(absolute_input(&abs), abs);
        let nc = std::path::absolute("rel/f.nc").unwrap().to_string_lossy().into_owned();
        assert_eq!(absolute_input("NETCDF:\"rel/f.nc\":tas"), format!("NETCDF:\"{nc}\":tas"));
        for same in ["https://h.org/a.tif", "s3://b/k.tif", "/vsicurl/https://h.org/a.tif", "ZARR:abc:def"] {
            assert_eq!(absolute_input(same), same);
        }
    }

    #[test]
    fn missing_files() {
        let here = std::env::current_exe().unwrap().to_string_lossy().into_owned();
        assert_eq!(recent_missing(&entry(&[&here])), None);
        assert_eq!(recent_missing(&entry(&["https://h.org/a.tif"])), None);
        assert_eq!(recent_missing(&entry(&[&here, "/no/such/file.tif"])), Some("/no/such/file.tif".into()));
    }
}
