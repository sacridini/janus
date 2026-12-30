//! The one selector of colormaps: a button showing the current one, and under it a popup of them all, each its colours
//! with its name, under its group's title, the ones that suit what is being coloured first, with a filter by name.

use egui::{Color32, Ui};
use janus_gpu::colormaps::{self, Group};

use crate::panels::colormap_button;

/// What is offered, and in what order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Offer {
    /// the continuous ones: a series' values, a graduated style
    Continuous,
    /// any one, the continuous first: a map of values
    Values,
    /// any one, the qualitative first: a map of classes
    Classes,
    /// the qualitative ones: every class of a legend recoloured
    Palettes,
}

const CONTINUOUS: [Group; 5] = [Group::Sequential, Group::Brewer, Group::Diverging, Group::Cyclic, Group::Rainbow];

impl Offer {
    fn groups(self) -> Vec<Group> {
        let classes = [Group::Qualitative, Group::Classes];
        match self {
            Offer::Continuous => CONTINUOUS.to_vec(),
            Offer::Values => CONTINUOUS.into_iter().chain(classes).collect(),
            Offer::Classes => classes.into_iter().chain(CONTINUOUS).collect(),
            Offer::Palettes => vec![Group::Qualitative],
        }
    }
}

/// The place of a colormap in its group: the perceptual ones of matplotlib first, the older ramps last.
fn rank(name: &str) -> usize {
    match name {
        "Viridis" => 0,
        "Plasma" => 1,
        "Magma" => 2,
        "Inferno" => 3,
        "Cividis" => 4,
        "Hot" | "Cool" | "Pink" | "Greys" | "NDVI" => 6,
        _ => 5,
    }
}

/// The groups of `offer` and their colormaps whose names have `filter` in them, a group of none left out.
pub(crate) fn listed(offer: Offer, filter: &str) -> Vec<(Group, Vec<usize>)> {
    let filter = filter.trim().to_lowercase();
    let maps = colormaps::all();
    offer
        .groups()
        .into_iter()
        .filter_map(|g| {
            let mut found: Vec<usize> = (0..maps.len())
                .filter(|&i| maps[i].group == g && maps[i].name.to_lowercase().contains(&filter))
                .collect();
            found.sort_by_key(|&i| rank(maps[i].name));
            (!found.is_empty()).then_some((g, found))
        })
        .collect()
}

/// The button of `current` (none: a palette to choose), `width` points wide, and its popup: the colormap chosen.
pub(crate) fn button(
    ui: &mut Ui,
    salt: impl std::hash::Hash + std::fmt::Debug,
    current: impl Into<Option<usize>>,
    offer: Offer,
    width: f32,
) -> Option<usize> {
    let current: Option<usize> = current.into();
    let id = ui.make_persistent_id(("colormap picker", salt));
    let r = match current {
        Some(k) => colormap_button(ui, k, width),
        None => ui.add_sized([width, crate::fit::scaled(ui, 20.0)], egui::Button::new("Choose...")),
    };
    let mut chosen = None;
    egui::Popup::menu(&r).id(id).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
        chosen = list(ui, id, current, offer);
        if chosen.is_some() {
            ui.close();
        }
    });
    chosen
}

/// The popup's content: the filter and the colormaps.
fn list(ui: &mut Ui, id: egui::Id, current: Option<usize>, offer: Offer) -> Option<usize> {
    let width = crate::fit::scaled(ui, 240.0);
    ui.set_width(width + ui.spacing().scroll.bar_width + ui.spacing().scroll.bar_inner_margin);
    // when it was opened, and the frame it was last drawn
    let (state, frame) = (id.with("open"), ui.ctx().cumulative_frame_nr());
    let (mut since, last): (u64, u64) = ui.data(|d| d.get_temp(state)).unwrap_or((frame, 0));
    let filter_id = id.with("filter");
    let mut filter: String = ui.data(|d| d.get_temp(filter_id)).unwrap_or_default();
    if last + 1 < frame {
        (since, filter) = (frame, String::new());
    }
    ui.data_mut(|d| d.insert_temp(state, (since, frame)));
    // (the popup's first frame only measures it)
    let opening = frame - since < 3;
    let field = ui.add(egui::TextEdit::singleline(&mut filter).hint_text("Filter by name").desired_width(width));
    if opening {
        field.request_focus();
    }
    let enter = field.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
    ui.data_mut(|d| d.insert_temp(filter_id, filter.clone()));
    let groups = listed(offer, &filter);
    let mut chosen = enter.then(|| groups.first().map(|g| g.1[0])).flatten();
    // no taller than the window, whatever is above and below the button
    let height = (ui.ctx().content_rect().height() * 0.55).min(crate::fit::scaled(ui, 520.0));
    egui::ScrollArea::vertical().max_height(height).min_scrolled_height(height).show(ui, |ui| {
        if groups.is_empty() {
            ui.weak("No colormap of that name.");
        }
        for (group, maps) in &groups {
            ui.strong(group.title());
            for &k in maps {
                let r = colormap_button(ui, k, width);
                if current == Some(k) {
                    let stroke = egui::Stroke::new(2.0, crate::theme::accent());
                    ui.painter().rect_stroke(r.rect.expand(1.5), 1.0, stroke, egui::StrokeKind::Outside);
                    let mark = [r.rect.left_top(), r.rect.left_bottom()];
                    ui.painter().line_segment(mark, egui::Stroke::new(5.0, Color32::WHITE));
                    if opening {
                        r.scroll_to_me(Some(egui::Align::Center));
                    }
                }
                if r.clicked() {
                    chosen = Some(k);
                }
            }
            ui.add_space(4.0);
        }
    });
    chosen
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_colormap_is_offered_once() {
        let count = |offer| listed(offer, "").iter().map(|g| g.1.len()).sum::<usize>();
        let maps = colormaps::all();
        let qualitative = maps.iter().filter(|c| c.qualitative).count();
        assert_eq!(count(Offer::Values), maps.len());
        assert_eq!(count(Offer::Classes), maps.len());
        assert_eq!(count(Offer::Continuous), maps.len() - qualitative);
        assert!(listed(Offer::Continuous, "").iter().flat_map(|g| &g.1).all(|&i| !maps[i].qualitative));
        assert_eq!(listed(Offer::Classes, "")[0].0, Group::Qualitative);
        assert_eq!(listed(Offer::Values, "")[0].1[0], colormaps::VIRIDIS);
        // by name, any case
        let found = listed(Offer::Values, "ylgn");
        assert_eq!(found.len(), 2);
        assert_eq!(found.iter().map(|g| g.1.len()).sum::<usize>(), 3);
        assert!(listed(Offer::Palettes, "viridis").is_empty());
    }
}
