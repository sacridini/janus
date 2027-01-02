//! The numbers of the cube's "Summary" card (a child of cube_summary_ui.rs): what the series is, before any analysis.
//! Counted on some pixels of the block spread over its area (gather), every date of the block.

use std::collections::BTreeMap;

use janus_cube::stats::month_of;

use crate::cube_quantity;

const DAY: f64 = 86400.0;
const YEAR: f64 = 365.25 * DAY;
/// A date is suspect this many robust deviations (1.4826 MAD) from the others.
const FAR: f64 = 5.0;
/// The share of a date's pixels a class needs to be there, and the least deviation of the share that changed.
const PRESENT: f64 = 1e-3;
/// A date's median is compared when at least this share of the pixels have a value.
const ENOUGH: f64 = 0.05;
/// The suspect dates named at most.
const MOST_SUSPECTS: usize = 3;

/// Some pixels of the block at every date: pixel by pixel, its dates in order.
pub struct Sample {
    pub dates: usize,
    pub values: Vec<f32>,
    /// the pixels taken, and of them without a value at any date (left out)
    pub taken: usize,
    pub never: usize,
}

impl Sample {
    pub fn pixels(&self) -> usize {
        self.values.len() / self.dates.max(1)
    }

    fn series(&self) -> std::slice::ChunksExact<'_, f32> {
        self.values.chunks_exact(self.dates.max(1))
    }
}

/// About `most` values of the pixels spread over `area` (columns and rows: from, from, to, to) of layers `w` wide,
/// one layer a date.
pub fn gather(layers: &[&[f32]], w: usize, area: [usize; 4], most: usize) -> Sample {
    let dates = layers.len().max(1);
    let [x0, y0, x1, y1] = area;
    let (across, all) = (x1 - x0, (x1 - x0) * (y1 - y0));
    let pixels: Vec<usize> =
        spread(all, (most / dates).max(1)).map(|p| (y0 + p / across) * w + x0 + p % across).collect();
    let mut values = vec![f32::NAN; pixels.len() * dates];
    for (k, layer) in layers.iter().enumerate() {
        for (i, &p) in pixels.iter().enumerate() {
            values[i * dates + k] = layer.get(p).copied().unwrap_or(f32::NAN);
        }
    }
    let taken = pixels.len();
    let mut kept = 0;
    for i in 0..taken {
        if values[i * dates..(i + 1) * dates].iter().any(|v| !v.is_nan()) {
            values.copy_within(i * dates..(i + 1) * dates, kept * dates);
            kept += 1;
        }
    }
    values.truncate(kept * dates);
    Sample { dates, values, taken, never: taken - kept }
}

/// `count` of `all` pixels (all of them where there are no more), one in each stretch of all / count and at another
/// place in each, so that they reach the area's end and are not all of a few columns.
fn spread(all: usize, count: usize) -> impl Iterator<Item = usize> {
    let count = count.min(all);
    let step = all as f64 / count.max(1) as f64;
    (0..count).map(move |k| (((k as f64 + (k as f64 * 0.618_033_988_749_895).fract()) * step) as usize).min(all - 1))
}

/// The middle of `v` (which it reorders): the mean of the two middle ones of an even number.
fn median(v: &mut [f64]) -> Option<f64> {
    quantile(v, 0.5)
}

/// Linear between the ranks, as numpy's default.
fn quantile(v: &mut [f64], q: f64) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    let at = q * (v.len() - 1) as f64;
    let (lo, hi) = (at.floor() as usize, at.ceil() as usize);
    let (_, &mut a, rest) = v.select_nth_unstable_by(lo, f64::total_cmp);
    let b = if hi > lo { rest.iter().copied().fold(f64::INFINITY, f64::min) } else { a };
    Some(a + (b - a) * (at - lo as f64))
}

/// The median interval between the dates and the longest, with the date after it (days; `times`: seconds, in order).
pub fn intervals(times: &[f64]) -> Option<(f64, f64, usize)> {
    let steps: Vec<f64> = times.windows(2).map(|w| (w[1] - w[0]) / DAY).collect();
    // (the first of the longest)
    let (at, longest) = steps.iter().copied().enumerate().reduce(|a, b| if b.1 > a.1 { b } else { a })?;
    Some((median(&mut steps.clone())?, longest, at + 1))
}

/// The share of the values that are there, and the date with the fewest and its share.
pub fn valid(s: &Sample) -> (f64, usize, f64) {
    let mut count = vec![0usize; s.dates];
    for series in s.series() {
        for (n, v) in count.iter_mut().zip(series) {
            *n += usize::from(!v.is_nan());
        }
    }
    let n = s.pixels().max(1) as f64;
    let worst = (0..s.dates).min_by_key(|&k| count[k]).unwrap_or(0);
    let all: usize = count.iter().sum();
    (all as f64 / (n * s.dates as f64), worst, count.get(worst).map_or(0.0, |&c| c as f64 / n))
}

/// Of each pixel, its longest stretch without a value: the days from the value before it to the value after (the
/// series' ends where there is none). The median over the pixels and the 95th percentile; 0 without a gap.
pub fn longest_gaps(s: &Sample, times: &[f64]) -> Option<(f64, f64)> {
    let last = s.dates.checked_sub(1)?;
    let mut longest: Vec<f64> = s
        .series()
        .map(|series| {
            let (mut most, mut before, mut missing) = (0f64, None, false);
            for (k, v) in series.iter().enumerate() {
                if v.is_nan() {
                    missing = true;
                    continue;
                }
                if missing {
                    most = most.max(times[k] - times[before.unwrap_or(0)]);
                }
                (before, missing) = (Some(k), false);
            }
            if missing {
                most = most.max(times[last] - times[before.unwrap_or(0)]);
            }
            most / DAY
        })
        .collect();
    Some((median(&mut longest)?, quantile(&mut longest, 0.95)?))
}

/// What the season explains and where the values go.
#[derive(Debug, Default, PartialEq)]
pub struct Cycle {
    /// the median over the pixels of the adjusted R2 of the mean of each calendar month; None without a season
    pub season: Option<f64>,
    /// the median over the pixels of the slope per year, and the shares of them with t over 2 and under -2
    pub trend: Option<(f64, f64, f64)>,
}

/// `times`: the dates', seconds. The season is there with two years or more and several dates a year; the trend is
/// of the values less their month's mean then, and needs two years.
pub fn cycle(s: &Sample, times: &[f64]) -> Cycle {
    let seasonal = cube_quantity::several_a_year(times);
    let months: Vec<usize> = times.iter().map(|&t| month_of(t)).collect();
    let years: Vec<f64> = times.iter().map(|&t| (t - times[0]) / YEAR).collect();
    let long = years.last().is_some_and(|&y| y > 1.5);
    let (mut r2, mut slopes, mut up, mut down) = (Vec::new(), Vec::new(), 0usize, 0usize);
    let mut values: Vec<(usize, f64, f64)> = Vec::with_capacity(s.dates);
    for series in s.series() {
        values.clear();
        let there = series.iter().enumerate().filter(|(_, v)| !v.is_nan());
        values.extend(there.map(|(k, &v)| (months[k], years[k], f64::from(v))));
        let n = values.len();
        if n < 3 {
            continue;
        }
        if seasonal {
            let (mut sum, mut count) = ([0f64; 12], [0usize; 12]);
            for &(m, _, v) in &values {
                sum[m] += v;
                count[m] += 1;
            }
            let mean = values.iter().map(|v| v.2).sum::<f64>() / n as f64;
            let total: f64 = values.iter().map(|v| (v.2 - mean).powi(2)).sum();
            for v in &mut values {
                v.2 -= sum[v.0] / count[v.0] as f64;
            }
            let used = count.iter().filter(|&&c| c > 0).count();
            if n > used && total > 0.0 {
                let left: f64 = values.iter().map(|v| v.2 * v.2).sum();
                r2.push(1.0 - (left / (n - used) as f64) / (total / (n - 1) as f64));
            }
        }
        if !long {
            continue;
        }
        let (mt, mv) = values.iter().fold((0.0, 0.0), |(a, b), v| (a + v.1 / n as f64, b + v.2 / n as f64));
        let (sxx, sxy) =
            values.iter().fold((0.0, 0.0), |(a, b), v| (a + (v.1 - mt) * (v.1 - mt), b + (v.1 - mt) * (v.2 - mv)));
        if sxx <= 0.0 {
            continue;
        }
        let slope = sxy / sxx;
        let left: f64 = values.iter().map(|v| (v.2 - mv - slope * (v.1 - mt)).powi(2)).sum();
        let error = (left / (n - 2) as f64 / sxx).sqrt();
        slopes.push(slope);
        up += usize::from(slope > 2.0 * error);
        down += usize::from(slope < -2.0 * error);
    }
    let n = slopes.len().max(1) as f64;
    Cycle { season: median(&mut r2), trend: median(&mut slopes).map(|m| (m, up as f64 / n, down as f64 / n)) }
}

/// How far each of `v` is from their median, in robust deviations of at least `least`.
fn robust(v: &[f64], least: f64) -> Vec<f64> {
    let Some(middle) = median(&mut v.to_vec()) else { return Vec::new() };
    let mut off: Vec<f64> = v.iter().map(|x| (x - middle).abs()).collect();
    let spread = (1.4826 * median(&mut off).unwrap_or(0.0)).max(least);
    v.iter().map(|x| (x - middle) / spread).collect()
}

/// The dates, at most three, the farthest first, whose median over the pixels (less the median of its calendar
/// month's where there is a season) is far from the others'.
pub fn suspect_values(s: &Sample, times: &[f64]) -> Vec<usize> {
    let enough = ((s.pixels() as f64 * ENOUGH).ceil() as usize).max(1);
    let mut of_date = Vec::with_capacity(s.pixels());
    let medians: Vec<(usize, f64)> = (0..s.dates)
        .filter_map(|k| {
            of_date.clear();
            of_date.extend(s.series().map(|x| x[k]).filter(|v| !v.is_nan()).map(f64::from));
            (of_date.len() >= enough).then(|| Some((k, median(&mut of_date)?))).flatten()
        })
        .collect();
    let mut rest: Vec<f64> = medians.iter().map(|m| m.1).collect();
    if cube_quantity::several_a_year(times) {
        for month in 0..12 {
            let of = |k: usize| month_of(times[k]) == month;
            let mut same: Vec<f64> = medians.iter().filter(|m| of(m.0)).map(|m| m.1).collect();
            let Some(middle) = median(&mut same) else { continue };
            for (r, m) in rest.iter_mut().zip(&medians) {
                if of(m.0) {
                    *r -= middle;
                }
            }
        }
    }
    // (medians all alike: a difference of rounding is none)
    let scale = medians.iter().fold(0f64, |a, m| a.max(m.1.abs()));
    let mut far: Vec<(usize, f64)> =
        medians.iter().map(|m| m.0).zip(robust(&rest, 1e-6 * scale.max(1e-6))).filter(|f| f.1.abs() > FAR).collect();
    far.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
    far.truncate(MOST_SUSPECTS);
    far.into_iter().map(|f| f.0).collect()
}

/// The code of a class, as the shaders take it.
fn code(v: f32) -> i32 {
    (v + 0.5).floor() as i32
}

/// Of the changes of class with a value after them, the share where the pixel is back in the class of before at that
/// next date (A, B, A), and their number; None without any.
pub fn undone(s: &Sample) -> Option<(f64, u64)> {
    let (mut back, mut all) = (0u64, 0u64);
    for series in s.series() {
        let mut classes = series.iter().filter(|v| !v.is_nan()).map(|&v| code(v));
        let (Some(mut a), Some(mut b)) = (classes.next(), classes.next()) else { continue };
        for c in classes {
            if a != b {
                all += 1;
                back += u64::from(c == a);
            }
            (a, b) = (b, c);
        }
    }
    (all > 0).then_some((back as f64 / all as f64, all))
}

/// Why a date of classes is suspect.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Odd {
    /// the share of the pixels that changed at it
    Changed(f64),
    /// a class there at this date alone (true), or gone at it alone
    Flicker(i32, bool),
}

/// The suspect dates of classes, at most three: where far more changed than at the others, then where a class
/// appears or goes and is as before at the next date.
pub fn suspect_classes(s: &Sample) -> Vec<(usize, Odd)> {
    let mut changed = vec![0u64; s.dates];
    let mut with_before = vec![0u64; s.dates];
    let mut classes: Vec<BTreeMap<i32, u64>> = vec![BTreeMap::new(); s.dates];
    for series in s.series() {
        let mut before = None;
        for (k, v) in series.iter().enumerate().filter(|(_, v)| !v.is_nan()) {
            let c = code(*v);
            *classes[k].entry(c).or_default() += 1;
            if let Some(b) = before {
                with_before[k] += 1;
                changed[k] += u64::from(b != c);
            }
            before = Some(c);
        }
    }
    let enough = (s.pixels() as f64 * ENOUGH).max(1.0);
    let dates: Vec<usize> = (0..s.dates).filter(|&k| with_before[k] as f64 >= enough).collect();
    let shares: Vec<f64> = dates.iter().map(|&k| changed[k] as f64 / with_before[k] as f64).collect();
    let mut far: Vec<(usize, f64, f64)> = robust(&shares, PRESENT)
        .into_iter()
        .zip(dates.iter().zip(&shares))
        .filter(|f| f.0 > FAR)
        .map(|(z, (&k, &share))| (k, z, share))
        .collect();
    far.sort_by(|a, b| b.1.total_cmp(&a.1));
    let all: Vec<u64> = classes.iter().map(|c| c.values().sum()).collect();
    let there = |k: usize, c: i32| classes[k].get(&c).is_some_and(|&n| n as f64 >= (PRESENT * all[k] as f64).max(1.0));
    let mut codes: Vec<i32> = classes.iter().flat_map(|c| c.keys().copied()).collect();
    codes.sort_unstable();
    codes.dedup();
    let flickers: BTreeMap<usize, Odd> = (1..s.dates.saturating_sub(1))
        .filter(|&k| (k - 1..=k + 1).all(|k| all[k] as f64 >= enough))
        .filter_map(|k| {
            let odd = codes.iter().find(|&&c| there(k, c) != there(k - 1, c) && there(k + 1, c) == there(k - 1, c));
            odd.map(|&c| (k, Odd::Flicker(c, there(k, c))))
        })
        .collect();
    // (an odd date is named by the class that flickers rather than by how much changed, and the date after it,
    // which changes it back, not at all)
    let mut out: Vec<(usize, Odd)> = far
        .into_iter()
        .filter_map(|(k, _, share)| match flickers.get(&k) {
            Some(&flicker) => Some((k, flicker)),
            None => (k == 0 || !flickers.contains_key(&(k - 1))).then_some((k, Odd::Changed(share))),
        })
        .collect();
    for (k, flicker) in flickers {
        if !out.iter().any(|o| o.0 == k) {
            out.push((k, flicker));
        }
    }
    out.truncate(MOST_SUSPECTS);
    out
}

#[cfg(test)]
mod tests {
    use janus_cube::dates::days_from_civil;

    use super::*;

    /// The 1st and 16th of every month of 2001 to 2004.
    fn twice_a_month() -> Vec<f64> {
        (0..96u32)
            .map(|k| days_from_civil(2001 + (k / 24) as i32, 1 + (k / 2) % 12, 1 + 15 * (k % 2)) as f64 * DAY)
            .collect()
    }

    fn sample_of(layers: &[Vec<f32>]) -> Sample {
        let refs: Vec<&[f32]> = layers.iter().map(Vec::as_slice).collect();
        let w = layers[0].len();
        gather(&refs, w, [0, 0, w, 1], 1 << 20)
    }

    #[test]
    fn a_season_a_trend_gaps_and_a_spoilt_date() {
        let times = twice_a_month();
        // 20 pixels: a season of 0.4, a rise of 0.05 a year, a little noise; date 50 spoilt; pixel 0 empty,
        // pixel 1 without dates 10 to 14
        let layers: Vec<Vec<f32>> = (0..96)
            .map(|k| {
                let season = 0.4 * (month_of(times[k]) as f32 / 12.0 * std::f32::consts::TAU).sin();
                let rise = 0.05 * ((times[k] - times[0]) / YEAR) as f32;
                (0..20)
                    .map(|p| {
                        let noise = 0.01 * (((k * 31 + p * 17) % 13) as f32 / 6.0 - 1.0);
                        let spoilt = if k == 50 { -0.5 } else { 0.0 };
                        if p == 0 || p == 1 && (10..15).contains(&k) {
                            f32::NAN
                        } else {
                            0.5 + season + rise + noise + spoilt
                        }
                    })
                    .collect()
            })
            .collect();
        let s = sample_of(&layers);
        assert_eq!((s.taken, s.never, s.pixels()), (20, 1, 19));
        let (share, worst, least) = valid(&s);
        assert!((share - (1.0 - 5.0 / (19.0 * 96.0))).abs() < 1e-12);
        assert_eq!((worst, least), (10, 18.0 / 19.0));
        let (step, longest, after) = intervals(&times).unwrap();
        assert!((15.0..=16.0).contains(&step) && longest == 16.0, "{step} {longest}");
        assert!(after > 0);
        // pixel 1: from date 9 to date 15; the others none (95 %: a tenth of the way to the one of 19 with a gap)
        let (middle, high) = longest_gaps(&s, &times).unwrap();
        assert_eq!(middle, 0.0);
        assert!((high - 0.1 * (times[15] - times[9]) / DAY).abs() < 1e-9, "{high}");
        let one = Sample { dates: 96, values: s.values[..96].to_vec(), taken: 1, never: 0 };
        assert_eq!(longest_gaps(&one, &times).unwrap().0, (times[15] - times[9]) / DAY);
        let c = cycle(&s, &times);
        assert!(c.season.unwrap() > 0.8, "{c:?}");
        let (slope, up, down) = c.trend.unwrap();
        assert!((slope - 0.05).abs() < 0.015 && up > 0.9 && down == 0.0, "{c:?}");
        assert_eq!(suspect_values(&s, &times)[0], 50);
    }

    #[test]
    fn the_sample_reaches_the_areas_end() {
        assert_eq!(spread(5, 9).collect::<Vec<_>>(), [0, 1, 2, 3, 4]);
        // (a little more than the sample: the last pixels are reached too)
        let some: Vec<usize> = spread(190, 100).collect();
        assert!(some.len() == 100 && some[99] >= 187 && some.windows(2).all(|w| w[1] > w[0]), "{some:?}");
    }

    #[test]
    fn classes_undone_and_flickering() {
        // 100 pixels of class 1 over 8 dates; half become 2 at date 5; one pixel flickers to 2 at date 2; class 7
        // in a pixel at date 3 alone
        let layers: Vec<Vec<f32>> = (0..8)
            .map(|k| {
                (0..100)
                    .map(|p| match (k, p) {
                        (2, 99) => 2.0,
                        (3, 98) => 7.0,
                        (5.., 0..50) => 2.0,
                        _ => 1.0,
                    })
                    .collect()
            })
            .collect();
        let s = sample_of(&layers);
        // changes with a date after them: 2 there and back of pixel 99 and of pixel 98, 50 for good
        let (share, n) = undone(&s).unwrap();
        assert_eq!((n, share), (54, 2.0 / 54.0));
        let odd = suspect_classes(&s);
        assert_eq!(odd[0], (5, Odd::Changed(0.5)));
        assert_eq!(odd[1..], [(2, Odd::Flicker(2, true)), (3, Odd::Flicker(7, true))]);
    }
}
