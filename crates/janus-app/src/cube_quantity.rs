//! What the 3D cube's views beside Values and Gaps show (cube_view.rs): the anomaly from the same time of year or
//! from the pixel's mean, and the change since a year or a date before. The month of each slot, the date a year before
//! it, and a sample of the values shown, for their ranges and the filter's histogram. The same definitions as the
//! drawing's (janus_gpu::cube3d, Quantity).

use std::cell::Cell;

use janus_cube::dates::{civil_from_days, days_from_civil, is_leap};
use janus_cube::stats::month_of;
use janus_gpu::cube3d::{Quantity, Voxels};

const DAY: f64 = 86400.0;
/// A date this near a year before (or half the series' usual step, if longer) is taken for it.
const NEAR: f64 = 20.0 * DAY;

/// The views of the tab.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum View {
    #[default]
    Values,
    Gaps,
    Anomaly,
    Change,
}

fn year_of(t: f64) -> i32 {
    civil_from_days((t / DAY).floor() as i64).0
}

/// Whether dates (Unix seconds) run over 2 calendar years or more with several a year: then the season is there to be
/// taken out.
pub fn several_a_year(times: &[f64]) -> bool {
    let mut years: Vec<i32> = times.iter().map(|&t| year_of(t)).collect();
    years.sort_unstable();
    years.dedup();
    years.len() >= 2 && times.len() >= 2 * years.len()
}

/// Each slot's calendar month (0 to 11), -1 without a date. `times`: by date.
pub fn months(times: &[f64], slots: &[i32]) -> Vec<i32> {
    slots.iter().map(|&t| usize::try_from(t).map_or(-1, |t| month_of(times[t]) as i32)).collect()
}

/// The same month, day and hour a year before `t` (29 February: the 28th).
fn a_year_before(t: f64) -> f64 {
    let day = (t / DAY).floor();
    let (y, m, d) = civil_from_days(day as i64);
    let d = if m == 2 && d == 29 && !is_leap(y - 1) { 28 } else { d };
    days_from_civil(y - 1, m, d) as f64 * DAY + (t - day * DAY)
}

/// Each slot's date a year before: of the dates in the slots the nearest to one year earlier, within half the
/// series' usual step or 20 days; -1 where there is none. `times`: by date.
pub fn year_before(times: &[f64], slots: &[i32]) -> Vec<i32> {
    let mut dates: Vec<(f64, i32)> = slots.iter().filter(|&&t| t >= 0).map(|&t| (times[t as usize], t)).collect();
    dates.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut steps: Vec<f64> = dates.windows(2).map(|w| w[1].0 - w[0].0).collect();
    steps.sort_by(f64::total_cmp);
    let usual = steps.get(steps.len() / 2).copied().unwrap_or(0.0);
    let near = (usual / 2.0).max(NEAR);
    slots
        .iter()
        .map(|&t| {
            let Ok(t) = usize::try_from(t) else { return -1 };
            let (own, wanted) = (times[t], a_year_before(times[t]));
            let at = dates.partition_point(|d| d.0 < wanted);
            [at.checked_sub(1), Some(at)]
                .into_iter()
                .flatten()
                .filter_map(|k| dates.get(k))
                .filter(|d| d.0 < own && (d.0 - wanted).abs() <= near)
                .min_by(|a, b| (a.0 - wanted).abs().total_cmp(&(b.0 - wanted).abs()))
                .map_or(-1, |d| d.1)
        })
        .collect()
}

/// The means of pixel `p` over the slots' dates: of each calendar month (`months`: the slots', empty for none) and,
/// last, of them all. Summed in the slots' order, as the shaders sum them.
fn pixel_means(layers: &[&[f32]], slots: &[i32], months: &[i32], p: usize) -> [f32; 13] {
    let (mut sum, mut n) = ([0.0f32; 13], [0.0f32; 13]);
    for (k, &t) in slots.iter().enumerate() {
        let Ok(t) = usize::try_from(t) else { continue };
        let v = layers[t].get(p).copied().unwrap_or(f32::NAN);
        if v.is_nan() {
            continue;
        }
        let month = months.get(k).and_then(|&m| usize::try_from(m).ok()).filter(|&m| m < 12);
        for i in month.into_iter().chain([12]) {
            sum[i] += v;
            n[i] += 1.0;
        }
    }
    std::array::from_fn(|i| if n[i] > 0.0 { sum[i] / n[i] } else { f32::NAN })
}

/// The data of the overview as the CPU's walk reads them, for the quantity `of`: `refs` its slots' months or dates.
/// The means it compares with are made pixel by pixel as they are asked for, the last one kept.
pub fn with_voxels<R>(
    [w, h]: [usize; 2],
    layers: &[&[f32]],
    slots: &[i32],
    refs: &[i32],
    of: Quantity,
    pair: [i32; 2],
    f: impl FnOnce(&Voxels) -> R,
) -> R {
    let last: Cell<Option<(usize, [f32; 13])>> = Cell::new(None);
    let months = if of == Quantity::FromMonth { refs } else { &[] };
    let base = |p: usize, month: usize| {
        let means = match last.get() {
            Some((at, means)) if at == p => means,
            _ => {
                let means = pixel_means(layers, slots, months, p);
                last.set(Some((p, means)));
                means
            }
        };
        means[if of == Quantity::FromMean { 12 } else { month.min(11) }]
    };
    f(&Voxels { w, h, slots, layers, refs, pair, base: &base })
}

/// About `pixels` of the pixels of `area` (columns and rows: from, from, to, to) of an image `w` wide, spread as
/// `spread` does.
pub fn spread_in(w: usize, area: [usize; 4], pixels: usize) -> impl Iterator<Item = usize> {
    let [x0, y0, x1, y1] = area;
    let (aw, ah) = (x1.saturating_sub(x0), y1.saturating_sub(y0));
    spread(aw * ah, pixels).map(move |p| (y0 + p / aw) * w + x0 + p % aw)
}

/// About `pixels` of `all` pixels spread over the image: one in each step, at another place in each, so that they are
/// not all of a few columns.
pub fn spread(all: usize, pixels: usize) -> impl Iterator<Item = usize> {
    let pixels = pixels.clamp(1, all.max(1));
    let step = (all / pixels).max(1);
    (0..pixels).map(move |k| k * step + (k * 7919) % step).take_while(move |&p| p < all)
}

/// The quantity `of` at every date of some pixels spread over the image's `area` (spread_in), about `most` values of
/// them, sorted.
pub fn sample(
    [w, h]: [usize; 2],
    layers: &[&[f32]],
    slots: &[i32],
    refs: &[i32],
    of: Quantity,
    area: [usize; 4],
    most: usize,
) -> Vec<f32> {
    let dates = slots.iter().filter(|&&t| t >= 0).count().max(1);
    let pixels = (most / dates).clamp(1, (w * h).max(1));
    let mut out = Vec::with_capacity(pixels * dates);
    with_voxels([w, h], layers, slots, refs, of, [-1; 2], |voxels| {
        for p in spread_in(w, area, pixels) {
            let values = (0..slots.len()).map(|z| voxels.quantity(of, p % w, p / w, z));
            out.extend(values.filter(|v| v.is_finite()));
        }
    });
    out.sort_unstable_by(f32::total_cmp);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(y: i32, m: u32, d: u32) -> f64 {
        days_from_civil(y, m, d) as f64 * DAY
    }

    #[test]
    fn the_date_a_year_before() {
        // irregular dates, not in time order in the slots (a break between them), a gap at the start
        let times = [
            at(2019, 2, 27),
            at(2019, 6, 1),
            at(2019, 12, 30),
            at(2020, 2, 29),
            at(2020, 6, 19),
            at(2020, 7, 30),
            at(2021, 2, 28),
            at(2021, 6, 20),
        ];
        let slots = [0, 1, 2, -1, 3, 4, 5, 6, 7];
        // 29 February 2020: 28 February 2019, a day from the 27th; June 2020: 18 days from June 2019; 30 July
        // 2020: none within 20 days; 28 February 2021: the 29th of 2020; June 2021: a day from June 2020
        assert_eq!(year_before(&times, &slots), [-1, -1, -1, -1, 0, 1, -1, 3, 4]);
        // the first date out of the slots (a season): not taken
        assert_eq!(year_before(&times, &[-1, 1, 2, -1, 3, 4, 5, 6, 7])[4], -1);
        // one date a year, a month apart between the years: half the usual step
        let times = [at(2018, 7, 1), at(2019, 8, 10), at(2020, 7, 20)];
        assert_eq!(year_before(&times, &[0, 1, 2]), [-1, 0, 1]);
    }

    #[test]
    fn months_and_seasons() {
        let times = [at(2001, 1, 1), at(2001, 7, 5), at(2002, 1, 9), at(2002, 12, 31)];
        assert_eq!(months(&times, &[0, -1, 1, 2, 3]), [0, -1, 6, 0, 11]);
        assert!(several_a_year(&times));
        assert!(!several_a_year(&times[..2]), "one year");
        assert!(!several_a_year(&[at(2001, 7, 1), at(2002, 7, 1), at(2003, 7, 1)]), "one a year");
    }

    #[test]
    fn the_monthly_means_and_the_sample() {
        // two pixels, January and July of three years; the second pixel without its first July
        let layers: Vec<Vec<f32>> = (0..6)
            .map(|t| {
                let v = if t % 2 == 0 { 1.0 } else { 5.0 } + (t / 2) as f32;
                vec![v, if t == 1 { f32::NAN } else { 2.0 * v }]
            })
            .collect();
        let refs: Vec<&[f32]> = layers.iter().map(Vec::as_slice).collect();
        let times = [at(2001, 1, 1), at(2001, 7, 1), at(2002, 1, 1), at(2002, 7, 1), at(2003, 1, 1), at(2003, 7, 1)];
        let slots = [0, 1, 2, 3, 4, 5];
        let by_month = months(&times, &slots);
        let means = pixel_means(&refs, &slots, &by_month, 0);
        assert_eq!((means[0], means[6], means[12]), (2.0, 6.0, 4.0));
        assert!(means[1].is_nan());
        assert_eq!(pixel_means(&refs, &slots, &by_month, 1)[6], 13.0);
        let anomalies = sample([2, 1], &refs, &slots, &by_month, Quantity::FromMonth, [0, 0, 2, 1], 100);
        assert_eq!(anomalies, [-2.0, -1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0]);
        let changes =
            sample([2, 1], &refs, &slots, &year_before(&times, &slots), Quantity::SinceSlot, [0, 0, 2, 1], 100);
        // (the second pixel's July of 2002 has none a year before)
        assert_eq!(changes, [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0]);
        let before = sample([2, 1], &refs, &slots, &[], Quantity::SinceBefore, [0, 0, 2, 1], 100);
        assert_eq!((before.len(), before[0]), (9, -6.0));
        // of the second column alone
        assert_eq!(sample([2, 1], &refs, &slots, &[], Quantity::Value, [1, 0, 2, 1], 100), [2.0, 4.0, 6.0, 12.0, 14.0]);
    }
}
