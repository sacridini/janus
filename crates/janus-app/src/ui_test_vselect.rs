//! `--selftest-ui` stage 429 (it runs in the chain after the vector style's 428): select by expression on a vector
//! layer (vector_select.rs, janus_geo::attr_expr). Self-contained: a GeoJSON of ten points with a numeric column `n`
//! (1 to 8, 30, one null) and a text column `kind` (a, b, c, one null) is written and opened. Expressions select the
//! features expected (comparison, AND, IN, OR, IS NULL, LIKE); one that does not parse is refused with its place and
//! leaves the selection as it was; Add accumulates; the attribute table's Selected only shows the rows of the
//! selection and all of them again; the selection is written as GeoJSON and CSV with exactly its features; Zoom to
//! selection puts the map on their box; Clear empties it; the layer is closed.

use std::time::Instant;

use super::UiTest;
use crate::app::State;

/// `n` and `kind` of the ten points (None: null).
const N: [Option<i32>; 10] = [Some(1), Some(2), Some(3), Some(4), Some(5), Some(6), Some(7), Some(8), Some(30), None];
const KIND: [Option<&str>; 10] =
    [Some("a"), Some("b"), Some("c"), Some("a"), Some("b"), Some("c"), Some("a"), Some("b"), Some("c"), None];

/// What the stage keeps.
#[derive(Default)]
pub struct VSelectTest {
    step: usize,
    dir: String,
}

impl State {
    fn vselect_layer(&self) -> Option<usize> {
        self.vectors
            .iter()
            .position(|v| std::path::Path::new(&v.data.path).file_name().is_some_and(|f| f == "vselect.geojson"))
    }

    pub(super) fn test_vselect(&mut self, st: &mut UiTest, t0: Instant, ctx: &egui::Context) -> Option<i32> {
        let fail = |what: &str| {
            println!("FAIL (stage 429): {what}");
            Some(1)
        };
        egui::Popup::close_all(ctx);
        let timed_out = st.since.is_some_and(|s| s.elapsed().as_secs() > 40);
        let step = st.vselect.step;
        if step == 0 {
            let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
            let dir = std::env::temp_dir().join(format!("janus-selftest-vselect-{stamp}"));
            let _ = std::fs::create_dir_all(&dir);
            let mut gj = String::from("{\"type\": \"FeatureCollection\", \"features\": [\n");
            for i in 0..N.len() {
                let n = N[i].map_or("null".to_string(), |v| v.to_string());
                let k = KIND[i].map_or("null".to_string(), |v| format!("\"{v}\""));
                gj += &format!(
                    "{}{{\"type\": \"Feature\", \"properties\": {{\"n\": {n}, \"kind\": {k}}}, \"geometry\": \
                     {{\"type\": \"Point\", \"coordinates\": [{}, {}]}}}}\n",
                    if i > 0 { "," } else { "" },
                    -45.0 + 0.01 * i as f64,
                    -15.0 + 0.01 * i as f64
                );
            }
            gj += "]}\n";
            let path = dir.join("vselect.geojson").to_string_lossy().into_owned();
            if let Err(e) = crate::exports::write_text_file(&path, &gj) {
                return fail(&format!("the GeoJSON cannot be written: {e}"));
            }
            st.vselect.dir = dir.to_string_lossy().into_owned();
            self.open_inputs(vec![path], true, ctx);
            st.vselect.step = 1;
            st.since = Some(Instant::now());
            return None;
        }
        let Some(vi) = self.vselect_layer() else {
            return if timed_out { fail("the layer did not open") } else { None };
        };
        if !self.vector_loads.is_empty() || !self.vectors_settled() {
            return if timed_out { fail("the layer was not placed and drawn") } else { None };
        }
        let id = self.vectors[vi].id;
        let step_to = |st: &mut UiTest, k: usize| {
            st.vselect.step = k;
            st.since = Some(Instant::now());
        };
        let picks = |s: &State| s.vectors[vi].selection.iter().collect::<Vec<usize>>();
        match step {
            1 => {
                // the table of the layer, read now that it is asked for
                self.open_attribute_table(id);
                self.attr_table.selected_only = false;
                step_to(st, 2);
            }
            2 => {
                if !self.vectors[vi].table_ready() {
                    return if timed_out { fail("the attributes were not read") } else { None };
                }
                let cases: [(&str, Vec<usize>); 4] = [
                    ("n > 5", vec![5, 6, 7, 8]),
                    ("kind = 'a' and n < 5", vec![0, 3]),
                    ("kind IN ('b','c') OR n IS NULL", vec![1, 2, 4, 5, 7, 8, 9]),
                    ("kind LIKE 'a%'", vec![0, 3, 6]),
                ];
                for (src, want) in cases {
                    match self.select_by_expression(vi, src, false) {
                        Ok(k) if k == want.len() && picks(self) == want => {}
                        other => {
                            return fail(&format!("'{src}' should select {want:?}, not {other:?}: {:?}", picks(self)));
                        }
                    }
                }
                // an expression that does not parse: refused with its place, the selection as it was
                for (src, at) in [("n >", 3), ("nope > 1", 0), ("n > 1 AND (kind = 'a'", 21)] {
                    match self.select_by_expression(vi, src, false) {
                        Err(e) if e.position == at => {}
                        other => return fail(&format!("'{src}' should be refused at {at}, not {other:?}")),
                    }
                    if picks(self) != [0, 3, 6] {
                        return fail(&format!("a refused expression changed the selection: {:?}", picks(self)));
                    }
                }
                // Add accumulates (5, 6, 7, 8 and 0, 3, 6)
                if self.select_by_expression(vi, "n > 5", false).is_err()
                    || self.select_by_expression(vi, "kind = 'a'", true) != Ok(3)
                    || picks(self) != [0, 3, 5, 6, 7, 8]
                {
                    return fail(&format!("Add should accumulate: {:?}", picks(self)));
                }
                // the table: only the selected rows
                self.attr_table.selected_only = true;
                self.attr_table.focus = true;
                step_to(st, 3);
            }
            3 | 4 => {
                let want: Vec<usize> = if step == 3 { vec![0, 3, 5, 6, 7, 8] } else { (0..N.len()).collect() };
                if self.attr_table.shown_rows() != want {
                    return if timed_out {
                        fail(&format!("the table shows rows {:?}, not {want:?}", self.attr_table.shown_rows()))
                    } else {
                        None
                    };
                }
                if step == 3 {
                    self.attr_table.selected_only = false;
                    step_to(st, 4);
                } else {
                    step_to(st, 5);
                }
            }
            5 => {
                // the selection written: exactly its features
                let dir = std::path::PathBuf::from(&st.vselect.dir);
                let (gj, csv) = (dir.join("selected.geojson"), dir.join("selected.csv"));
                for p in [&gj, &csv] {
                    match self.write_selected(vi, &p.to_string_lossy()) {
                        Ok(6) => {}
                        other => return fail(&format!("Export selected to {}: {other:?}", p.display())),
                    }
                }
                let back = match janus_geo::vectors::load_vector_file(&gj.to_string_lossy(), 1_000_000) {
                    Ok(v) if !v.is_empty() => v,
                    other => return fail(&format!("the exported GeoJSON cannot be read: {:?}", other.err())),
                };
                let k = back[0].fields.iter().position(|f| f == "n");
                let mut got: Vec<String> = back[0]
                    .features
                    .iter()
                    .map(|f| k.and_then(|k| f.values.get(k)).cloned().unwrap_or_default())
                    .collect();
                got.sort();
                let mut want: Vec<String> = [0, 3, 5, 6, 7, 8].iter().map(|&i| N[i].unwrap().to_string()).collect();
                want.sort();
                if got != want {
                    return fail(&format!("the exported features' n are {got:?}, not {want:?}"));
                }
                let text = std::fs::read_to_string(&csv).unwrap_or_default();
                if text.lines().count() != 7 {
                    return fail(&format!("the exported CSV should have a header and 6 rows:\n{text}"));
                }
                // Zoom to selection: the map on the box of the selected features (when the series gives them a place)
                let mut zoomed = "(no series: not checked)";
                if let Some(g) = self.grid().filter(|_| !self.vectors[vi].px.is_empty() && self.map.canvas[0] > 0.0) {
                    self.zoom_to_feature(vi, 9);
                    let before = self.map.center;
                    self.zoom_to_selection(vi);
                    let v = &self.vectors[vi];
                    let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
                    for x in v.selection.iter().map(|i| v.boxes[i]) {
                        b = [
                            b[0].min(x[0].into()),
                            b[1].min(x[1].into()),
                            b[2].max(x[2].into()),
                            b[3].max(x[3].into()),
                        ];
                    }
                    let want = [(b[0] + b[2]) * 0.5 / g.fx, (b[1] + b[3]) * 0.5 / g.fy];
                    let c = self.map.center;
                    if (c[0] - want[0]).abs() > 1e-6 || (c[1] - want[1]).abs() > 1e-6 || c == before {
                        return fail(&format!("Zoom to selection: centre {c:?}, expected {want:?} (was {before:?})"));
                    }
                    zoomed = "zoomed to its box";
                }
                // Clear
                self.clear_selection(vi);
                if !self.vectors[vi].selection.is_empty() {
                    return fail("Clear should empty the selection");
                }
                self.remove_vector(vi);
                (self.attr_table.show, self.attr_table.selected_only) = (false, false);
                let _ = std::fs::remove_dir_all(&dir);
                st.vselect.step = 0;
                println!(
                    "[{:5.1} s] select by expression: n > 5 (4), kind = 'a' and n < 5 (2), IN / OR / IS NULL (7), LIKE (3), bad expressions refused at their place, Add, Selected only, Export selected (6 features, GeoJSON and CSV), {zoomed}, Clear",
                    t0.elapsed().as_secs_f64()
                );
                st.stage = 413; // the detached windows' geometry (413-419, ui_test_calc_detach.rs), then 299
                st.since = Some(Instant::now());
                st.frames = 0;
            }
            _ => return fail("an unknown step"),
        }
        None
    }
}
