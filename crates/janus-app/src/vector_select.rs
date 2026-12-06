//! A vector layer's selection: a set of its features, apart from the one picked in the Attribute table. Made by an
//! expression over the fields (janus_geo::attr_expr), by Ctrl + click on a row of the table, drawn in yellow over
//! the map (vectors.rs), zoomed to and exported on its own.

use std::collections::BTreeSet;

use egui::Color32;
use janus_geo::attr_expr::{self, ParseError};

use crate::app::State;

/// The colour of the selected features on the map and in the table.
pub const SELECTED: Color32 = Color32::from_rgb(255, 214, 0);

/// Its tint behind a selected row of the table (translucent).
pub const TINT: Color32 = Color32::from_rgba_premultiplied(70, 59, 0, 70);

/// The features selected, and a count that changes with every change (what was made of them is made again).
#[derive(Default)]
pub struct Selection {
    set: BTreeSet<usize>,
    pub generation: u64,
}

impl Selection {
    pub fn contains(&self, i: usize) -> bool {
        self.set.contains(&i)
    }

    pub fn len(&self) -> usize {
        self.set.len()
    }

    pub fn is_empty(&self) -> bool {
        self.set.is_empty()
    }

    /// The features, in order.
    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.set.iter().copied()
    }

    pub fn replace(&mut self, features: impl IntoIterator<Item = usize>) {
        self.set = features.into_iter().collect();
        self.generation += 1;
    }

    pub fn add(&mut self, features: impl IntoIterator<Item = usize>) {
        self.set.extend(features);
        self.generation += 1;
    }

    /// In if it was out, out if it was in.
    pub fn toggle(&mut self, i: usize) {
        if !self.set.remove(&i) {
            self.set.insert(i);
        }
        self.generation += 1;
    }

    pub fn clear(&mut self) {
        if !self.set.is_empty() {
            self.set.clear();
            self.generation += 1;
        }
    }

    /// A flag per feature of `n`, true for the selected ones.
    pub fn mask(&self, n: usize) -> Vec<bool> {
        let mut m = vec![false; n];
        for &i in self.set.iter().filter(|&&i| i < n) {
            m[i] = true;
        }
        m
    }
}

impl State {
    /// The features of layer `li` where `src` holds, selected (`add`: added to the selection, else it replaces it);
    /// how many the expression found. An expression that does not parse leaves the selection as it is. The layer's
    /// attributes must be read.
    pub(crate) fn select_by_expression(&mut self, li: usize, src: &str, add: bool) -> Result<usize, ParseError> {
        let Some(v) = self.vectors.get_mut(li) else {
            return Err(ParseError { message: "the layer is gone".into(), position: 0 });
        };
        let expr = attr_expr::parse(src, &v.data.fields)?;
        if !v.table_ready() {
            return Err(ParseError { message: "the attributes are still being read".into(), position: 0 });
        }
        let found: Vec<usize> = (0..v.data.features.len())
            .filter(|&i| expr.eval(v.row(i).unwrap_or_default(), v.data.features[i].fid))
            .collect();
        let n = found.len();
        if add {
            v.selection.add(found);
        } else {
            v.selection.replace(found);
        }
        self.map.dirty = true;
        Ok(n)
    }

    /// Layer `li` with nothing selected.
    pub(crate) fn clear_selection(&mut self, li: usize) {
        if let Some(v) = self.vectors.get_mut(li) {
            v.selection.clear();
            self.map.dirty = true;
        }
    }

    /// The selected features of layer `li` in view, with a margin (a lone point: 40 pixels of the active layer
    /// around it).
    pub(crate) fn zoom_to_selection(&mut self, li: usize) {
        let Some(g) = self.grid() else { return };
        let Some(v) = self.vectors.get(li) else { return };
        let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        for x in v.selection.iter().filter_map(|i| v.boxes.get(i)).filter(|x| x[0] <= x[2]) {
            b = [b[0].min(x[0].into()), b[1].min(x[1].into()), b[2].max(x[2].into()), b[3].max(x[3].into())];
        }
        let k = self.zoom_factor();
        let m = &mut self.map;
        if b[0] > b[2] || m.canvas[0] <= 0.0 {
            return;
        }
        let (w, h) = ((b[2] - b[0]).max(40.0 / k), (b[3] - b[1]).max(40.0 / k));
        let s =
            (0.8 * (f64::from(m.canvas[0]) / w).min(f64::from(m.canvas[1]) / h)).clamp(0.01, crate::map::MAX_ZOOM * k);
        m.set_view([(b[0] + b[2]) * 0.5 / g.fx, (b[1] + b[3]) * 0.5 / g.fy], s * g.fx);
        m.touched = true;
        m.dirty = true;
    }

    /// The selected features of layer `li` written to `path` (GeoPackage, GeoJSON, Shapefile or CSV, by the
    /// extension); how many.
    pub(crate) fn write_selected(&self, li: usize, path: &str) -> Result<usize, String> {
        let v = self.vectors.get(li).ok_or("the layer is gone")?;
        if v.selection.is_empty() {
            return Err("nothing is selected".into());
        }
        let keep = v.selection.mask(v.data.features.len());
        janus_geo::vectors::write_vector_subset(path, &v.data, &keep)?;
        Ok(v.selection.len())
    }

    /// Export selected...: the file asked for, then the selected features written to it.
    pub(crate) fn export_selected(&mut self, li: usize) {
        let Some(v) = self.vectors.get(li).filter(|v| !v.selection.is_empty()) else { return };
        let stem =
            std::path::Path::new(&v.data.path).file_stem().map_or("layer".into(), |s| s.to_string_lossy().into_owned());
        let Some(to) = rfd::FileDialog::new()
            .add_filter("GeoPackage", &["gpkg"])
            .add_filter("GeoJSON", &["geojson"])
            .add_filter("Shapefile", &["shp"])
            .add_filter("CSV (lon, lat and the fields)", &["csv"])
            .set_file_name(format!("{stem}_selected.gpkg"))
            .save_file()
        else {
            return;
        };
        if let Err(e) = self.write_selected(li, &to.to_string_lossy()) {
            self.error_popup = Some(e);
        }
    }

    /// The palette's Select by expression: the attribute table of the layer it was on (else the first), its
    /// expression field ready to type in.
    pub(crate) fn open_select_by_expression(&mut self) {
        let id = if self.vector_index(self.attr_table.layer).is_some() {
            self.attr_table.layer
        } else if let Some(v) = self.vectors.first() {
            v.id
        } else {
            return;
        };
        self.open_attribute_table(id);
        self.attr_table.focus_expression = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_selection_changes_with_its_generation() {
        let mut s = Selection::default();
        assert!(s.is_empty());
        s.replace([3, 1, 2]);
        assert_eq!((s.len(), s.iter().collect::<Vec<_>>()), (3, vec![1, 2, 3]));
        let g = s.generation;
        s.add([2, 7]);
        assert_eq!(s.len(), 4);
        s.toggle(7);
        s.toggle(9);
        assert!(!s.contains(7) && s.contains(9));
        assert_eq!(s.mask(4), [false, true, true, true]);
        assert!(s.generation > g);
        s.clear();
        let g = s.generation;
        s.clear();
        assert_eq!((s.len(), s.generation), (0, g));
    }
}
