//! The cube's "Summary" card (a child of cube_view.rs): in the place of the chart beside the block, or in the
//! controls' column where there is no room. What the series is over the block's area and dates, counted in a thread
//! of its own (cube_summary.rs); a line with somewhere to show it is a link there.

#[path = "cube_summary.rs"]
mod count;

use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::time::Instant;

use egui::{Align, Layout, Rect, Ui};
use janus_cache::Overview;
use janus_cube::multidim::format_g;
use janus_gpu::cube3d::Quantity;

use super::{Scene, classes, detail};
use crate::analysis::percent;
use crate::app::State;
use crate::cube_quantity::{self, View};
use crate::cube_values::{ValuesJob, unit};

/// The values read at most: of more, of some pixels spread over the area.
const MOST: usize = 20_000_000;
/// The card's width at the default font.
const WIDTH: f32 = 250.0;

pub struct Summary {
    /// asked for
    pub on: bool,
    job: ValuesJob<Card>,
    /// the block keeps its room beside the card (as last drawn)
    beside: bool,
    /// where the button and the card's links were drawn last (the self-test's pointer)
    pub seen: Rect,
    pub seen_links: Vec<(&'static str, Rect)>,
}

impl Default for Summary {
    fn default() -> Self {
        Summary { on: false, job: Default::default(), beside: false, seen: Rect::NOTHING, seen_links: Vec::new() }
    }
}

/// Where a line of the card leads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Go {
    /// the map's date, and a view of the block
    Date(usize, Option<View>),
    View(View),
    /// the changes of class from this one to that one
    Change([i32; 2]),
    /// another tab of Analysis
    Tab(usize),
}

pub struct Row {
    pub name: &'static str,
    /// how it was counted
    pub tip: String,
    pub parts: Vec<(String, Option<Go>)>,
}

#[derive(Default)]
pub struct Card {
    pub rows: Vec<Row>,
    /// the pixels counted, of how many, and how long it took
    pub pixels: usize,
    pub area: usize,
    pub ms: f64,
}

/// What the thread takes.
struct Request {
    overview: Arc<Overview>,
    /// the block's dates, in order, their labels and times
    dates: Vec<usize>,
    labels: Vec<String>,
    times: Vec<f64>,
    dated: bool,
    area: [usize; 4],
    /// the legend's classes; None for values
    classes: Option<Vec<(i32, String)>>,
    unit: &'static str,
    /// the tabs there to go to
    cycles: bool,
    trend_test: bool,
}

const CYCLES: usize = 7;
const TREND_TEST: usize = 3;

/// "+0.00084": a slope needs no more.
fn three_digits(v: f64) -> String {
    format!("{}{}", if v > 0.0 { "+" } else { "" }, format_g(v, 3))
}

fn days(d: f64) -> String {
    format!("{d:.0} days")
}

fn card(r: Request) -> Card {
    let started = Instant::now();
    let o = &r.overview;
    let layers: Vec<&[f32]> = r.dates.iter().map(|&t| o.layer(t).unwrap_or(&[])).collect();
    let [x0, y0, x1, y1] = r.area;
    let s = count::gather(&layers, o.w, r.area, MOST);
    let n = r.dates.len();
    let mut rows = Vec::new();
    let mut add = |name, tip: String, parts: Vec<(String, Option<Go>)>| rows.push(Row { name, tip, parts });
    let date = |k: usize, view| (r.labels[k].clone(), Some(Go::Date(r.dates[k], view)));
    let text = |t: String| (t, None);

    let mut parts = vec![text(format!("{n}, {} to {}", r.labels[0], r.labels[n - 1]))];
    if r.dated
        && let Some((step, longest, after)) = count::intervals(&r.times)
    {
        // (a date a year says itself)
        if step < 360.0 {
            parts.push(text(format!("usually {} apart", days(step))));
        }
        // (a longest interval like the usual one is no news: months and years differ by a few days)
        if longest > 1.5 * step {
            parts.push((format!("longest {}, to {}", days(longest), r.labels[after]), date(after, None).1));
        }
    }
    add("Dates", "The block's dates; the link goes to the date after the longest interval".into(), parts);

    // values or classes with no pixel at all: nothing else to say
    if s.pixels() > 0 {
        let (share, worst, least) = count::valid(&s);
        let parts = vec![
            text(percent(share)),
            (format!("least {} on {}", percent(least), r.labels[worst]), date(worst, Some(View::Gaps)).1),
        ];
        let mut tip = "The share of the values that are there, over the pixels with one at some date".to_string();
        if s.never > 0 {
            tip += &format!(
                "; {} of the area has none at any date and is left out",
                percent(s.never as f64 / s.taken as f64)
            );
        }
        // (nothing missing: nothing to say)
        if share < 1.0 {
            add("Valid", tip, parts);
        }
    }

    if let Some(names) = &r.classes {
        let name = |c: i32| names.iter().find(|n| n.0 == c).map_or_else(|| c.to_string(), |n| n.1.clone());
        // the changes of class as the Change view counts them, every date of the block
        let all: Vec<&[f32]> = (0..o.t).map(|t| o.layer(t).unwrap_or(&[])).collect();
        let slots: Vec<i32> = r.dates.iter().map(|&t| t as i32).collect();
        let changes = cube_quantity::with_voxels([o.w, o.h], &all, &slots, &[], Quantity::ClassBefore, [-1; 2], |v| {
            classes::Changes::new(v, Quantity::ClassBefore, [-1; 2], 0..slots.len(), r.area)
        });
        let ranked = changes.ranked();
        let mut parts = vec![(format!("{} of the pixels", percent(changes.share())), Some(Go::View(View::Change)))];
        if let Some(&((a, b), count)) = ranked.first() {
            let total: u64 = ranked.iter().map(|r| r.1).sum();
            parts.push((
                format!("mostly {} -> {} ({})", name(a), name(b), percent(count as f64 / total as f64)),
                Some(Go::Change([a, b])),
            ));
        }
        add("Changed", "Pixels of another class than at the date before, at least once".into(), parts);
        if let Some((share, _)) = count::undone(&s) {
            add(
                "Undone",
                "Of the changes, the ones where the pixel is back in the class of before at the next date with a\n\
                 value (A, B, A): more a sign of errors of classification than of change"
                    .into(),
                vec![(format!("{} of the changes", percent(share)), Some(Go::View(View::Change)))],
            );
        }
        let mut parts: Vec<(String, Option<Go>)> = Vec::new();
        for (k, odd) in count::suspect_classes(&s) {
            let why = match odd {
                count::Odd::Changed(share) => format!("{} changed", percent(share)),
                count::Odd::Flicker(c, true) => format!("{} only then", name(c)),
                count::Odd::Flicker(c, false) => format!("{} gone only then", name(c)),
            };
            parts.push((format!("{}: {why}", r.labels[k]), date(k, Some(View::Change)).1));
        }
        if parts.is_empty() {
            parts.push(text("none".into()));
        }
        add(
            "Suspect dates",
            "Dates where far more pixels changed than at the others (over 5 robust deviations), or where a class\n\
             appears or goes and is as before at the next date"
                .into(),
            parts,
        );
    } else if s.pixels() > 0 {
        if r.dated {
            if let Some((middle, high)) = count::longest_gaps(&s, &r.times)
                && high > 0.0
            {
                add(
                    "Longest gap",
                    "Of each pixel, its longest stretch without a value, from the value before to the value after;\n\
                     the median over the pixels, and the 95th percentile"
                        .into(),
                    vec![(
                        format!("median {}, 5% of the pixels over {}", days(middle), days(high)),
                        Some(Go::View(View::Gaps)),
                    )],
                );
            }
            let c = count::cycle(&s, &r.times);
            if let Some(r2) = c.season {
                add(
                    "Season",
                    "The share of a pixel's variance that the mean of each calendar month explains (adjusted R2),\n\
                     the median over the pixels"
                        .into(),
                    vec![(
                        format!("explains {} of the variance", percent(r2.max(0.0))),
                        r.cycles.then_some(Go::Tab(CYCLES)),
                    )],
                );
            }
            if let Some((slope, up, down)) = c.trend {
                let of = if c.season.is_some() { " of the values less their month's mean" } else { "" };
                add(
                    "Trend",
                    format!(
                        "A straight line through each pixel{of}: the median slope, and the pixels with |t| over 2.\n\
                         A screening, not a test (neighbouring dates are alike, which flatters t)"
                    ),
                    vec![(
                        format!(
                            "{}{} a year; {} of the pixels up, {} down",
                            three_digits(slope),
                            r.unit,
                            percent(up),
                            percent(down)
                        ),
                        r.trend_test.then_some(Go::Tab(TREND_TEST)),
                    )],
                );
            }
        }
        let mut parts: Vec<(String, Option<Go>)> =
            count::suspect_values(&s, &r.times).into_iter().map(|k| date(k, Some(View::Anomaly))).collect();
        if parts.is_empty() {
            parts.push(text("none".into()));
        }
        add(
            "Suspect dates",
            "Dates whose median over the pixels (less its month's usual one) is over 5 robust deviations from the\n\
             others: a spoilt image, or an event"
                .into(),
            parts,
        );
    }
    Card { rows, pixels: s.taken, area: (x1 - x0) * (y1 - y0), ms: started.elapsed().as_secs_f64() * 1000.0 }
}

impl State {
    /// The card's button, on the block's top right corner: a row of its own among the controls would push the filter
    /// of a low panel out of sight.
    pub(super) fn cube_summary_button(&mut self, ui: &mut Ui, scene: &Scene) {
        if scene.info.spectral {
            return;
        }
        let corner = self.cube_view.seen_canvas.shrink(4.0);
        let summary = &mut self.cube_view.summary;
        let mut over = ui.new_child(egui::UiBuilder::new().max_rect(corner).layout(Layout::right_to_left(Align::Min)));
        let stack = scene.info.stack;
        let resp = over
            .add_enabled(!stack, egui::Button::new("Summary").selected(summary.on && !stack))
            .on_hover_text("What this series is, over the block's area and dates, before analysing it")
            .on_disabled_hover_text("A stack's bands are different variables: no one summary of them");
        if resp.clicked() {
            summary.on = !summary.on;
            ui.ctx().request_repaint();
        }
        summary.seen = resp.rect;
    }

    /// The card's width where the block keeps `least` beside it in `room` points; None: it goes to the controls.
    pub(super) fn cube_summary_width(&mut self, ui: &Ui, scene: &Scene, room: f32, least: f32) -> Option<f32> {
        let w = crate::fit::scaled(ui, WIDTH);
        let on = self.cube_view.summary.on && !scene.info.spectral && !scene.info.stack;
        let beside = on && room - w - ui.spacing().item_spacing.x >= least;
        if on && beside != self.cube_view.summary.beside {
            ui.ctx().request_repaint();
        }
        self.cube_view.summary.beside = beside;
        beside.then_some(w)
    }

    /// The card among the controls, where it does not fit beside the block: whole in the column beside it (`column`,
    /// which scrolls), else above it.
    pub(super) fn cube_summary_column(&mut self, ui: &mut Ui, scene: &Scene, column: bool) {
        let on = self.cube_view.summary.on && !scene.info.spectral && !scene.info.stack;
        if on && !self.cube_view.summary.beside {
            if column {
                self.cube_summary_card(ui, scene);
                return;
            }
            // (above the block in a tall panel, it leaves it most of the room)
            let most = (ui.available_height() * 0.3).max(120.0);
            egui::ScrollArea::vertical()
                .id_salt("cube summary above")
                .max_height(most)
                .show(ui, |ui| self.cube_summary_card(ui, scene));
        }
    }

    pub(super) fn cube_summary_card(&mut self, ui: &mut Ui, scene: &Scene) {
        let Some(s) = &self.session else { return };
        let src = detail::source(s, &self.cube_full);
        let info = &scene.info;
        let [lo, hi] = [scene.place.crop.lo[2] as usize, scene.place.crop.hi[2] as usize];
        let dates: Vec<usize> = scene.slots[lo..hi].iter().filter_map(|&t| usize::try_from(t).ok()).collect();
        let (w, h) = (scene.voxels[0] as usize, scene.voxels[1] as usize);
        let area = scene.place.area(scene.voxels).unwrap_or([0, 0, w, h]);
        let classes =
            self.classes.on().then(|| self.classes.list.iter().map(|c| (c.value, c.name.clone())).collect::<Vec<_>>());
        let cycles = self.analysis_tab_unavailable(CYCLES).is_none();
        let trend_test = self.analysis_tab_unavailable(TREND_TEST).is_none();
        let key = {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (info.id, src.id, src.stats_gen, src.overview.layers_done(), &dates, area).hash(&mut h);
            (&classes, cycles, trend_test).hash(&mut h);
            h.finish()
        };
        // (once the statistics are there: before, their number would have it counted twice)
        if scene.complete && src.stats.is_some() && !dates.is_empty() {
            let overview = src.overview;
            self.cube_view.summary.job.get(ui.ctx(), key, || {
                let request = Request {
                    overview: overview.clone(),
                    labels: dates.iter().map(|&t| info.layers[t].label.clone()).collect(),
                    times: dates.iter().map(|&t| info.layers[t].time).collect(),
                    dated: info.time_is_date,
                    unit: unit(info),
                    dates,
                    area,
                    classes,
                    cycles,
                    trend_test,
                };
                move || card(request)
            });
        }
        let summary = &mut self.cube_view.summary;
        let mut go = None;
        let mut links = Vec::new();
        ui.strong("Summary");
        if let Some(card) = summary.job.ready() {
            let share = if card.pixels < card.area {
                format!("Counted on {} of the {} pixels of the area", card.pixels, card.area)
            } else {
                format!("Counted on the {} pixels of the area", card.area)
            };
            let took = format!("{share}, in {} ms", format_g(card.ms.round(), 6));
            // (each part a line of its own under its name: in the narrow column a wrapped link would be hard to hit)
            for row in &card.rows {
                ui.weak(row.name).on_hover_text(format!("{}\n{took}", row.tip));
                ui.indent(row.name, |ui| {
                    for (text, to) in &row.parts {
                        match to {
                            Some(to) => {
                                let link = ui.link(text).on_hover_text(&row.tip);
                                links.push((row.name, link.rect));
                                if link.clicked() {
                                    go = Some(*to);
                                }
                            }
                            None => {
                                ui.label(text).on_hover_text(&row.tip);
                            }
                        }
                    }
                });
            }
        }
        if summary.job.busy() || !scene.complete {
            ui.weak("counting...");
        }
        summary.seen_links = links;
        match go {
            Some(Go::Date(t, view)) => {
                self.cube_go_to(ui.ctx(), t);
                if let Some(view) = view {
                    self.cube_view.view = view;
                }
            }
            Some(Go::View(view)) => self.cube_view.view = view,
            Some(Go::Change(pair)) => {
                (self.cube_view.view, self.cube_view.pair, self.cube_view.since_first) = (View::Change, pair, false);
            }
            Some(Go::Tab(tab)) => (self.analysis.tab, self.analysis.focus) = (tab, true),
            None => {}
        }
        if go.is_some() {
            ui.ctx().request_repaint();
        }
    }

    /// The card beside the block, scrolled where it is taller than the room.
    pub(super) fn cube_summary_beside(&mut self, ui: &mut Ui, size: egui::Vec2, scene: &Scene) {
        ui.allocate_ui(size, |ui| {
            ui.vertical(|ui| {
                ui.set_width(size.x);
                ui.set_max_width(size.x);
                egui::ScrollArea::vertical()
                    .id_salt("cube summary")
                    .max_height(size.y)
                    .show(ui, |ui| self.cube_summary_card(ui, scene));
            });
        });
    }

    /// For the self-test: the card's lines as text, once it is counted.
    pub(crate) fn cube_test_summary(&self) -> Option<(Vec<(String, String)>, f64)> {
        let summary = &self.cube_view.summary;
        let card = summary.job.ready().filter(|_| !summary.job.busy())?;
        let line = |r: &Row| r.parts.iter().map(|p| p.0.as_str()).collect::<Vec<_>>().join(", ");
        Some((card.rows.iter().map(|r| (r.name.to_string(), line(r))).collect(), card.ms))
    }
}

impl Summary {
    pub fn busy(&self) -> bool {
        self.job.busy()
    }
}
