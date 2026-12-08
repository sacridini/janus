//! `--selftest-ui` stage 428 (it runs in the chain after File > Open recent's 425-427): a vector layer's style by
//! attribute (vector_style.rs). Self-contained: a GeoJSON of ten points with a numeric column `n` and a text column
//! `kind` (one null in each) is written and opened. Categorized by `kind`: a class a distinct value (and the null),
//! each feature drawn in its class' colour (the colours handed to the GPU path as well); graduated by `n` in 3
//! classes, equal intervals then quantiles: the bounds and counts expected; back to single: the layer's colour; the
//! style kept in a style's text and in the project's entry; the layer closed.

use std::time::Instant;

use egui::Color32;

use super::UiTest;
use crate::app::State;
use crate::contents::Sel;
use crate::vector_style::{Mode, StyleSpec};

/// `n` and `kind` of the ten points (None: null).
const N: [Option<i32>; 10] = [Some(1), Some(2), Some(3), Some(4), Some(5), Some(6), Some(7), Some(8), Some(30), None];
const KIND: [Option<&str>; 10] =
    [Some("a"), Some("b"), Some("c"), Some("a"), Some("b"), Some("c"), Some("a"), Some("b"), Some("c"), None];

/// What the stage keeps.
#[derive(Default)]
pub struct VStyleTest {
    step: usize,
    file: String,
}

fn spec(mode: Mode, field: &str, quantile: bool) -> StyleSpec {
    StyleSpec { mode, field: field.into(), classes: 3, quantile, ..Default::default() }
}

impl State {
    fn vstyle_layer(&self, file: &str) -> Option<usize> {
        self.vectors.iter().position(|v| std::path::Path::new(&v.data.path).file_name().is_some_and(|f| f == file))
    }

    /// Whether each feature of layer `vi` is drawn in the colour of the class `labels` names (the colours the GPU
    /// path is given as well, once it has the layer); Ok(false): not yet.
    fn vstyle_drawn_as(&self, vi: usize, labels: &[String]) -> Result<bool, String> {
        let v = &self.vectors[vi];
        let rows = v.vstyle.rows(janus_geo::vector_style::MAX_LISTED);
        if rows.is_empty() || v.vstyle.colors().len() != labels.len() {
            return Ok(false);
        }
        for (i, l) in labels.iter().enumerate() {
            let r = rows.iter().find(|r| r.label == *l).ok_or(format!("no class '{l}': {rows:?}"))?;
            let want = Color32::from_rgba_unmultiplied(r.color[0], r.color[1], r.color[2], v.color.a());
            if v.feature_color(i) != want {
                return Err(format!("feature {i} should be drawn as '{l}' ({want:?}), not {:?}", v.feature_color(i)));
            }
        }
        self.vstyle_gpu_has(vi)
    }

    /// Whether the GPU path's colours of layer `vi` are the ones it is drawn with (true when it has no GPU path).
    fn vstyle_gpu_has(&self, vi: usize) -> Result<bool, String> {
        let v = &self.vectors[vi];
        if self.gpu.is_none() || v.px.is_empty() || v.placed_for == 0 {
            return Ok(true);
        }
        let packed = v.gpu.packed_colors();
        if packed.len() != v.data.features.len() {
            return Ok(false);
        }
        Ok((0..packed.len()).all(|i| packed[i] == crate::vector_gpu::pack(v.feature_color(i))))
    }

    pub(super) fn test_vstyle(&mut self, st: &mut UiTest, t0: Instant, ctx: &egui::Context) -> Option<i32> {
        let fail = |what: &str| {
            println!("FAIL (stage 428): {what}");
            Some(1)
        };
        egui::Popup::close_all(ctx);
        let timed_out = st.since.is_some_and(|s| s.elapsed().as_secs() > 40);
        let step = st.vstyle.step;
        if step == 0 {
            let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
            let dir = std::env::temp_dir().join(format!("janus-selftest-vstyle-{stamp}"));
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
            let path = dir.join("vstyle.geojson").to_string_lossy().into_owned();
            if let Err(e) = crate::exports::write_text_file(&path, &gj) {
                return fail(&format!("the GeoJSON cannot be written: {e}"));
            }
            st.vstyle.file = path.clone();
            self.open_inputs(vec![path], true, ctx);
            st.vstyle.step = 1;
            st.since = Some(Instant::now());
            return None;
        }
        // steps 8 and 9 work on the polygon layer, the points' having been closed
        let vi = match self.vstyle_layer("vstyle.geojson") {
            Some(vi) => vi,
            None if step >= 8 => 0,
            None => return if timed_out { fail("the layer did not open") } else { None },
        };
        if step < 8 && (!self.vector_loads.is_empty() || !self.vectors_settled()) {
            return if timed_out { fail("the layer was not placed and drawn") } else { None };
        }
        let id = self.vectors.get(vi).map_or(0, |v| v.id);
        let n = N.len();
        let kinds: Vec<String> = KIND.iter().map(|k| k.unwrap_or("(no value)").to_string()).collect();
        let step_to = |st: &mut UiTest, k: usize| {
            st.vstyle.step = k;
            st.since = Some(Instant::now());
        };
        match step {
            1 => {
                if self.vectors[vi].vstyle.spec.on() || !self.vectors[vi].vstyle.colors().is_empty() {
                    return fail("a new layer should be single");
                }
                self.vectors[vi].vstyle.set_spec(spec(Mode::Categorized, "kind", true));
                step_to(st, 2);
            }
            2 => {
                match self.vstyle_drawn_as(vi, &kinds) {
                    Err(e) => return fail(&e),
                    Ok(false) => return if timed_out { fail("the categorized colours") } else { None },
                    Ok(true) => {}
                }
                let rows = self.vectors[vi].vstyle.rows(janus_geo::vector_style::MAX_LISTED);
                let got: Vec<(String, usize)> = rows.iter().map(|r| (r.label.clone(), r.count)).collect();
                let want: Vec<(String, usize)> =
                    [("a", 3), ("b", 3), ("c", 3), ("(no value)", 1)].map(|(l, c)| (l.to_string(), c)).to_vec();
                if got != want {
                    return fail(&format!("categorized by kind: {got:?}, not {want:?}"));
                }
                let distinct: std::collections::HashSet<[u8; 3]> = rows.iter().map(|r| r.color).collect();
                if distinct.len() != rows.len() {
                    return fail("each class should have a colour of its own");
                }
                // a colour set by hand
                let mut s = self.vectors[vi].vstyle.spec.clone();
                s.set_color("v:b", [1, 2, 3]);
                self.vectors[vi].vstyle.set_spec(s);
                step_to(st, 3);
            }
            3 => {
                let rows = self.vectors[vi].vstyle.rows(janus_geo::vector_style::MAX_LISTED);
                if rows.iter().find(|r| r.label == "b").is_none_or(|r| r.color != [1, 2, 3]) {
                    return if timed_out { fail("the colour set by hand") } else { None };
                }
                match self.vstyle_drawn_as(vi, &kinds) {
                    Err(e) => return fail(&e),
                    Ok(false) => return if timed_out { fail("the colour set by hand") } else { None },
                    Ok(true) => {}
                }
                self.vectors[vi].vstyle.set_spec(spec(Mode::Graduated, "n", false));
                step_to(st, 4);
            }
            4 | 5 => {
                let quantile = step == 5;
                // the bounds and counts expected: equal intervals over 1..30 (a width of 29 / 3), then quantiles of the nine numbers
                let (want, counts): (Vec<&str>, Vec<usize>) = if quantile {
                    (vec!["1 to 4", "4 to 7", "7 to 30", "(no value)"], vec![3, 3, 3, 1])
                } else {
                    (vec!["1 to 10.6667", "10.6667 to 20.3333", "20.3333 to 30", "(no value)"], vec![8, 0, 1, 1])
                };
                let labels: Vec<String> = N
                    .iter()
                    .map(|v| match v {
                        None => "(no value)".to_string(),
                        Some(v) => {
                            let v = f64::from(*v);
                            let k = if quantile {
                                [4.0, 7.0].iter().filter(|&&e| v >= e).count()
                            } else {
                                [1.0 + 29.0 / 3.0, 1.0 + 58.0 / 3.0].iter().filter(|&&e| v >= e).count()
                            };
                            want[k].to_string()
                        }
                    })
                    .collect();
                let rows = self.vectors[vi].vstyle.rows(janus_geo::vector_style::MAX_LISTED);
                if self.vectors[vi].vstyle.spec.quantile != quantile || rows.len() != want.len() {
                    return if timed_out { fail("the graduated classes") } else { None };
                }
                match self.vstyle_drawn_as(vi, &labels) {
                    Err(e) => return fail(&e),
                    Ok(false) => return if timed_out { fail("the graduated colours") } else { None },
                    Ok(true) => {}
                }
                let got: Vec<(String, usize)> = rows.iter().map(|r| (r.label.clone(), r.count)).collect();
                let wanted: Vec<(String, usize)> = want.iter().zip(&counts).map(|(l, c)| (l.to_string(), *c)).collect();
                if got != wanted {
                    return fail(&format!(
                        "graduated by n ({}): {got:?}, not {wanted:?}",
                        if quantile { "quantile" } else { "equal interval" }
                    ));
                }
                // the first and last classes at the ends of the colormap, no value in grey
                let cm = &janus_gpu::colormaps::all()[janus_gpu::colormaps::VIRIDIS];
                let (lo, hi) = (cm.sample(0.0), cm.sample(1.0));
                if rows[0].color != [lo[0], lo[1], lo[2]] || rows[2].color != [hi[0], hi[1], hi[2]] {
                    return fail(&format!(
                        "the classes should span the colormap: {:?}",
                        rows.iter().map(|r| r.color).collect::<Vec<_>>()
                    ));
                }
                if rows[3].color[0] != rows[3].color[1] || rows[3].color[1] != rows[3].color[2] {
                    return fail("no value should be grey");
                }
                if quantile {
                    step_to(st, 6);
                } else {
                    self.vectors[vi].vstyle.set_spec(spec(Mode::Graduated, "n", true));
                    step_to(st, 5);
                }
            }
            6 => {
                // the style in a style's text and in the project's entry
                let mut s = spec(Mode::Categorized, "kind", true);
                s.set_color("v:a", [9, 8, 7]);
                self.vectors[vi].vstyle.set_spec(s.clone());
                let Some(style) = self.style_of(Sel::Vector(id)) else { return fail("the layer has no style") };
                let text = style.to_text();
                if crate::style::LayerStyle::from_text(&text) != Some(style.clone()) {
                    return fail(&format!("the style does not survive its text: {text}"));
                }
                let entry = crate::project::VectorEntry { by_field: s.clone(), ..Default::default() };
                let json = serde_json::to_string(&entry).unwrap_or_default();
                match serde_json::from_str::<crate::project::VectorEntry>(&json) {
                    Ok(e) if e == entry => {}
                    _ => return fail(&format!("the style does not survive the project: {json}")),
                }
                // single again through the style: the layer's colour
                self.vectors[vi].vstyle.set_spec(StyleSpec::default());
                if !self.apply_style(Sel::Vector(id), &style) || self.vectors[vi].vstyle.spec != s {
                    return fail("a style pasted should give the layer its style by attribute");
                }
                self.vectors[vi].vstyle.set_spec(StyleSpec::default());
                step_to(st, 7);
            }
            7 => {
                let v = &self.vectors[vi];
                if !v.vstyle.colors().is_empty() || (0..n).any(|i| v.feature_color(i) != v.color) {
                    return if timed_out { fail("single should draw the layer's colour") } else { None };
                }
                match self.vstyle_gpu_has(vi) {
                    Err(e) => return fail(&e),
                    Ok(false) => return if timed_out { fail("the layer's colour in the GPU path") } else { None },
                    Ok(true) => {}
                }
                self.remove_vector(vi);
                // a polygon layer for the fill
                let gj = "{\"type\": \"FeatureCollection\", \"features\": [\n{\"type\": \"Feature\", \"properties\": \
                          {\"n\": 1}, \"geometry\": {\"type\": \"Polygon\", \"coordinates\": [[[-45.0, -15.0], \
                          [-44.9, -15.0], [-44.9, -14.9], [-45.0, -14.9], [-45.0, -15.0]]]}}\n]}\n";
                let dir = std::path::Path::new(&st.vstyle.file).parent().map(|p| p.to_path_buf()).unwrap_or_default();
                let path = dir.join("vfill.geojson").to_string_lossy().into_owned();
                if let Err(e) = crate::exports::write_text_file(&path, gj) {
                    return fail(&format!("the polygon GeoJSON cannot be written: {e}"));
                }
                self.open_inputs(vec![path], true, ctx);
                step_to(st, 8);
            }
            8 | 9 => {
                // the fill: the GPU's build gets the areas' triangles once it is asked for, and not before
                let Some(pi) = self.vstyle_layer("vfill.geojson") else {
                    return if timed_out { fail("the polygon layer did not open") } else { None };
                };
                if !self.vector_loads.is_empty() || !self.vectors_settled() {
                    return if timed_out { fail("the polygon layer was not placed and drawn") } else { None };
                }
                let gpu = self.gpu.is_some() && !self.vectors[pi].px.is_empty() && self.vectors[pi].placed_for != 0;
                if step == 8 {
                    if gpu && self.vectors[pi].gpu.has_fill_triangles() {
                        return fail("a layer not filled should be built without triangles");
                    }
                    if !self.vectors[pi].vstyle.spec.is_default() {
                        return fail("a new layer should not be filled");
                    }
                    let s = StyleSpec { fill: true, fill_opacity: 0.5, ..Default::default() };
                    self.vectors[pi].vstyle.set_spec(s);
                    step_to(st, 9);
                } else {
                    if gpu && !self.vectors[pi].gpu.has_fill_triangles() {
                        return if timed_out { fail("the GPU build has no triangles for the fill") } else { None };
                    }
                    let id = self.vectors[pi].id;
                    let Some(style) = self.style_of(Sel::Vector(id)) else { return fail("the layer has no style") };
                    if crate::style::LayerStyle::from_text(&style.to_text()) != Some(style.clone()) {
                        return fail(&format!("the fill does not survive the style's text: {}", style.to_text()));
                    }
                    self.remove_vector(pi);
                    st.vstyle.step = 0;
                    println!(
                        "[{:5.1} s] vector style by attribute: categorized (a, b, c, no value), graduated by n (equal interval 8, 0, 1 + 1; quantile 3, 3, 3 + 1), single, kept in a style's text and in the project; polygons filled (the GPU build has the triangles once asked)",
                        t0.elapsed().as_secs_f64()
                    );
                    st.stage = 429; // select by expression (ui_test_vselect.rs), then 413 (the detached windows)
                    st.since = Some(Instant::now());
                    st.frames = 0;
                }
            }
            _ => return fail("an unknown step"),
        }
        None
    }
}
