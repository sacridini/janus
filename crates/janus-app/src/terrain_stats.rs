//! Whether the relief affects the values, beside Analysis > Terrain (a child of terrain_view.rs): the values of the
//! date shown by the direction the ground faces, their relation to the elevation, and of classes the most common one
//! by band of elevation. Pure functions, run off the interface's thread.

/// The eight directions, clockwise from north, as the bins are numbered.
pub const ASPECTS: [&str; 8] = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
/// A slope under this faces no direction that matters, degrees.
pub const LEAST_SLOPE: f32 = 5.0;
/// The bands of elevation of the classes.
pub const BANDS: usize = 5;

/// The direction (an index of ASPECTS) of an aspect in degrees clockwise from north.
pub fn aspect_bin(degrees: f32) -> usize {
    (((degrees.rem_euclid(360.0) + 22.5) / 45.0) as usize) % 8
}

/// The values of each direction: their mean (NaN without one) and their number.
#[derive(Clone, Copy, Debug)]
pub struct ByAspect {
    pub mean: [f64; 8],
    pub n: [usize; 8],
}

/// `slope` and `aspect` in degrees; only the pixels steeper than LEAST_SLOPE.
pub fn by_aspect(values: &[f32], slope: &[f32], aspect: &[f32]) -> ByAspect {
    let (mut sum, mut n) = ([0.0f64; 8], [0usize; 8]);
    for ((&v, &s), &a) in values.iter().zip(slope).zip(aspect) {
        if !v.is_finite() || !a.is_finite() || s.partial_cmp(&LEAST_SLOPE) != Some(std::cmp::Ordering::Greater) {
            continue;
        }
        let k = aspect_bin(a);
        sum[k] += f64::from(v);
        n[k] += 1;
    }
    ByAspect { mean: std::array::from_fn(|k| if n[k] > 0 { sum[k] / n[k] as f64 } else { f64::NAN }), n }
}

/// The R2 of a straight line between value and elevation, and the pixels with both; None where either does not
/// vary or there are fewer than 3.
pub fn r2(values: &[f32], elevation: &[f32]) -> Option<(f64, usize)> {
    let pairs = || {
        values
            .iter()
            .zip(elevation)
            .filter(|(v, e)| v.is_finite() && e.is_finite())
            .map(|(&v, &e)| (f64::from(v), f64::from(e)))
    };
    let (mut n, mut sv, mut se) = (0usize, 0.0, 0.0);
    for (v, e) in pairs() {
        n += 1;
        sv += v;
        se += e;
    }
    if n < 3 {
        return None;
    }
    let (mv, me) = (sv / n as f64, se / n as f64);
    let (mut vv, mut ee, mut ve) = (0.0, 0.0, 0.0);
    for (v, e) in pairs() {
        vv += (v - mv) * (v - mv);
        ee += (e - me) * (e - me);
        ve += (v - mv) * (e - me);
    }
    (vv > 0.0 && ee > 0.0).then_some((ve * ve / (vv * ee), n))
}

/// A band of elevation: from, to, its most common class, that class's share and the pixels of the band.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Band {
    pub lo: f32,
    pub hi: f32,
    pub class: i32,
    pub share: f64,
    pub n: usize,
}

/// BANDS bands of equal height from the lowest to the highest elevation of the pixels with a class; a band without
/// pixels is left out. Of two classes as common, the lower number.
pub fn classes_by_elevation(values: &[f32], elevation: &[f32]) -> Vec<Band> {
    let pairs = || values.iter().zip(elevation).filter(|(v, e)| v.is_finite() && e.is_finite());
    let (lo, hi) = pairs().fold((f32::MAX, f32::MIN), |(lo, hi), (_, &e)| (lo.min(e), hi.max(e)));
    if lo > hi {
        return Vec::new();
    }
    let bands = if hi > lo { BANDS } else { 1 };
    let step = (hi - lo) / bands as f32;
    let mut counts = vec![std::collections::BTreeMap::<i32, usize>::new(); bands];
    for (&v, &e) in pairs() {
        let k = if step > 0.0 { (((e - lo) / step) as usize).min(bands - 1) } else { 0 };
        *counts[k].entry((v + 0.5).floor() as i32).or_default() += 1;
    }
    (0..bands)
        .filter_map(|k| {
            let n: usize = counts[k].values().sum();
            // (the last of the largest, going down: the lower number)
            let (&class, &most) = counts[k].iter().rev().max_by_key(|(_, c)| **c)?;
            let to = if k + 1 == bands { hi } else { lo + step * (k + 1) as f32 };
            Some(Band { lo: lo + step * k as f32, hi: to, class, share: most as f64 / n as f64, n })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_directions_are_centred_on_the_compass() {
        for (d, k) in [(0.0, 0), (22.4, 0), (22.6, 1), (337.6, 0), (180.0, 4), (270.0, 6), (-10.0, 0), (359.0, 0)] {
            assert_eq!(aspect_bin(d), k, "{d}");
        }
    }

    #[test]
    fn means_by_aspect_by_hand() {
        let values = [10.0, 20.0, 30.0, 40.0, f32::NAN, 99.0];
        let slope = [10.0, 10.0, 10.0, 3.0, 10.0, 5.0];
        let aspect = [0.0, 10.0, 180.0, 90.0, 0.0, 90.0];
        let a = by_aspect(&values, &slope, &aspect);
        assert_eq!((a.n[0], a.mean[0]), (2, 15.0));
        assert_eq!((a.n[4], a.mean[4]), (1, 30.0));
        // the flat ones and the slope of exactly 5 degrees are left out
        assert_eq!(a.n[2], 0);
        assert!(a.mean[2].is_nan());
    }

    #[test]
    fn r2_by_hand() {
        // v against e: means 2 and 2.5, Sve 3, Svv 2, See 5 over three of the four pixels of each below
        let v = [1.0, 2.0, 3.0, f32::NAN];
        let e = [1.0, 2.0, 4.0, 9.0];
        let (r, n) = r2(&v, &e).unwrap();
        // Svv = 2, See = 14/3, Sve = 3
        assert_eq!(n, 3);
        assert!((r - 9.0 / (2.0 * 14.0 / 3.0)).abs() < 1e-12, "{r}");
        assert_eq!(r2(&[1.0, 1.0, 1.0], &[1.0, 2.0, 3.0]), None);
        assert_eq!(r2(&[1.0, 2.0], &[1.0, 2.0]), None);
    }

    #[test]
    fn the_commonest_class_by_band() {
        let e = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 9.5, 10.0, 10.0];
        let v = [1.0, 2.0, 2.0, 2.0, 3.0, 1.0, 3.0, 4.0, 5.0, 4.0];
        let b = classes_by_elevation(&v, &e);
        assert_eq!(b.len(), 5);
        assert_eq!((b[0].class, b[0].n, b[0].lo, b[0].hi), (1, 2, 0.0, 2.0));
        assert!((b[0].share - 0.5).abs() < 1e-12);
        assert_eq!((b[1].class, b[1].n, b[1].share), (2, 2, 1.0));
        assert_eq!((b[4].class, b[4].n), (4, 3));
        // a flat terrain is one band
        assert_eq!(classes_by_elevation(&[7.0, 7.0], &[3.0, 3.0]).len(), 1);
        assert!(classes_by_elevation(&[f32::NAN], &[1.0]).is_empty());
    }
}
