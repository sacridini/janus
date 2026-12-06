//! The classes of a vector layer's style by attribute: the pure logic, apart from colours and drawing. A column's text
//! values ("" is null) become classes, a class per feature: Categorized (a class per distinct value) or Graduated (a
//! numeric column cut at class bounds, equal intervals or quantiles). Independent of how features are picked.

use std::collections::BTreeMap;

/// Distinct values given a class of their own by `categorize`; the rest share one "Other" class.
pub const MAX_CATEGORIES: usize = 63;

/// How a numeric column is cut into classes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Method {
    /// the range split in equal parts
    EqualInterval,
    /// about as many features in each class
    #[default]
    Quantile,
}

/// What a class stands for.
#[derive(Clone, Debug, PartialEq)]
pub enum Key {
    /// a distinct value (as the column writes it)
    Value(String),
    /// a range: its bounds, the upper one inside when it is the last class
    Range { lo: f64, hi: f64, last: bool },
    /// the distinct values past the ones given a class
    Other,
    /// no value: empty, or not a number for a graduated style
    Null,
}

/// The classes of a column, and each feature's class.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Classes {
    pub keys: Vec<Key>,
    /// features in each class
    pub counts: Vec<usize>,
    /// each feature's class (an index into `keys`)
    pub of: Vec<u32>,
    /// the distinct values of a categorized column (those past the ones given a class are in Other)
    pub distinct: usize,
}

/// A number as a column writes it: trimmed, finite.
pub fn parse_number(s: &str) -> Option<f64> {
    s.trim().parse::<f64>().ok().filter(|v| v.is_finite())
}

/// Whether the column is numeric: it has a value and every non-empty one is a number.
pub fn is_numeric(values: &[String]) -> bool {
    let mut any = false;
    for v in values.iter().filter(|v| !v.trim().is_empty()) {
        if parse_number(v).is_none() {
            return false;
        }
        any = true;
    }
    any
}

/// The distinct non-empty values of a column, sorted: numerically when it is numeric, else as text.
pub fn distinct_sorted(values: &[String]) -> Vec<String> {
    let mut seen: BTreeMap<&str, ()> = BTreeMap::new();
    for v in values.iter().map(|v| v.trim()).filter(|v| !v.is_empty()) {
        seen.insert(v, ());
    }
    let mut out: Vec<String> = seen.keys().map(|s| s.to_string()).collect();
    if is_numeric(values) {
        out.sort_by(|a, b| {
            let (x, y) = (parse_number(a).unwrap_or(0.0), parse_number(b).unwrap_or(0.0));
            x.total_cmp(&y).then_with(|| a.cmp(b))
        });
    }
    out
}

/// A class per distinct value, in `distinct_sorted`'s order: the first `max` get one, the rest an Other class; the
/// empty ones a Null class last (when there are any).
pub fn categorize(values: &[String], max: usize) -> Classes {
    let distinct = distinct_sorted(values);
    let kept = distinct.len().min(max);
    let index: BTreeMap<&str, u32> = distinct[..kept].iter().enumerate().map(|(k, v)| (v.as_str(), k as u32)).collect();
    let other = (distinct.len() > kept).then_some(kept as u32);
    let null = kept as u32 + u32::from(other.is_some());
    let mut of = Vec::with_capacity(values.len());
    let mut counts = vec![0usize; null as usize + 1];
    for v in values {
        let v = v.trim();
        let k = if v.is_empty() { null } else { index.get(v).copied().or(other).unwrap_or(null) };
        counts[k as usize] += 1;
        of.push(k);
    }
    let mut keys: Vec<Key> = distinct[..kept].iter().map(|v| Key::Value(v.clone())).collect();
    if other.is_some() {
        keys.push(Key::Other);
    }
    if counts[null as usize] > 0 {
        keys.push(Key::Null);
    }
    counts.truncate(keys.len());
    Classes { keys, counts, of, distinct: distinct.len() }
}

/// The bounds of `classes` classes over `values` (finite numbers): `classes + 1` edges, fewer when the values do not
/// allow so many (equal edges merged). None: no values.
pub fn edges(values: &[f64], classes: usize, method: Method) -> Option<Vec<f64>> {
    let classes = classes.max(1);
    let mut sorted: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return None;
    }
    sorted.sort_by(f64::total_cmp);
    let (min, max) = (sorted[0], sorted[sorted.len() - 1]);
    let mut e: Vec<f64> = match method {
        Method::EqualInterval => (0..=classes).map(|k| min + (max - min) * k as f64 / classes as f64).collect(),
        Method::Quantile => {
            let n = sorted.len();
            (0..=classes).map(|k| if k == classes { max } else { sorted[k * n / classes] }).collect()
        }
    };
    // the ends exactly the data's (rounding)
    e[0] = min;
    e[classes] = max;
    e.dedup();
    if e.len() < 2 {
        e.push(max);
    }
    Some(e)
}

/// The class of `v` among the `edges` (a value on a bound is in the class above it; the last bound is in the last
/// class).
pub fn class_of(edges: &[f64], v: f64) -> usize {
    let n = edges.len().saturating_sub(1).max(1);
    edges.get(1..n).map_or(0, |inner| inner.partition_point(|&e| e <= v))
}

/// A numeric column cut into `classes` classes: a Range class each, the features without a number in a Null class
/// last (when there are any). No numbers at all: only the Null class.
pub fn graduate(values: &[String], classes: usize, method: Method) -> Classes {
    let nums: Vec<Option<f64>> = values.iter().map(|v| parse_number(v)).collect();
    let present: Vec<f64> = nums.iter().flatten().copied().collect();
    let bounds = edges(&present, classes, method).unwrap_or_default();
    let n = bounds.len().saturating_sub(1);
    let mut counts = vec![0usize; n + 1];
    let of: Vec<u32> = nums
        .iter()
        .map(|v| {
            let k = v.map_or(n, |v| class_of(&bounds, v));
            counts[k] += 1;
            k as u32
        })
        .collect();
    let mut keys: Vec<Key> =
        (0..n).map(|k| Key::Range { lo: bounds[k], hi: bounds[k + 1], last: k + 1 == n }).collect();
    if counts[n] > 0 {
        keys.push(Key::Null);
    }
    counts.truncate(keys.len());
    Classes { keys, counts, of, distinct: 0 }
}

/// A number for a label: at most 4 significant decimals, no trailing zeros.
fn num(v: f64) -> String {
    let s = format!("{v:.4}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s.is_empty() || s == "-0" { "0".to_string() } else { s.to_string() }
}

impl Key {
    /// The class as a legend writes it.
    pub fn label(&self) -> String {
        match self {
            Key::Value(v) => v.clone(),
            Key::Range { lo, hi, .. } => format!("{} to {}", num(*lo), num(*hi)),
            Key::Other => "Other".to_string(),
            Key::Null => "(no value)".to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn numeric_detection_and_sort() {
        assert!(is_numeric(&text(&["1", " 2.5 ", "", "-3e2"])));
        assert!(!is_numeric(&text(&["1", "x"])));
        assert!(!is_numeric(&text(&["", ""])));
        assert!(!is_numeric(&text(&["1", "nan"])));
        // numbers numerically (10 after 9), text as text (10 before 9)
        assert_eq!(distinct_sorted(&text(&["10", "9", "9", "", "100"])), text(&["9", "10", "100"]));
        assert_eq!(distinct_sorted(&text(&["10", "9", "a", "10"])), text(&["10", "9", "a"]));
    }

    #[test]
    fn categories_count_nulls_and_other() {
        let c = categorize(&text(&["road", "pasture", "", "road", "crop"]), 63);
        assert_eq!(
            c.keys,
            vec![Key::Value("crop".into()), Key::Value("pasture".into()), Key::Value("road".into()), Key::Null]
        );
        assert_eq!(c.counts, vec![1, 1, 2, 1]);
        assert_eq!(c.of, vec![2, 1, 3, 2, 0]);
        // no nulls: no Null class
        assert_eq!(categorize(&text(&["a", "b"]), 63).keys.len(), 2);
        // past the limit: the first ones kept, the rest in Other
        let vals: Vec<String> = (0..70).map(|i| i.to_string()).chain(["".to_string()]).collect();
        let c = categorize(&vals, MAX_CATEGORIES);
        assert_eq!(c.keys.len(), 63 + 2);
        assert_eq!(c.keys[63], Key::Other);
        assert_eq!(c.keys[64], Key::Null);
        assert_eq!(c.counts[63], 7);
        assert_eq!(c.of[69], 63);
        assert_eq!(c.of[70], 64);
        assert_eq!(c.keys[62], Key::Value("62".into()));
    }

    #[test]
    fn equal_interval_bounds() {
        let v: Vec<f64> = (1..=9).map(f64::from).collect();
        let e = edges(&v, 3, Method::EqualInterval).unwrap();
        assert_eq!(e.len(), 4);
        assert_eq!((e[0], e[3]), (1.0, 9.0));
        assert!((e[1] - 11.0 / 3.0).abs() < 1e-12 && (e[2] - 19.0 / 3.0).abs() < 1e-12);
        assert_eq!([class_of(&e, 1.0), class_of(&e, 3.6), class_of(&e, 4.0), class_of(&e, 9.0)], [0, 0, 1, 2]);
    }

    #[test]
    fn quantile_bounds_and_values_on_a_bound() {
        let v: Vec<f64> = (1..=9).map(f64::from).collect();
        let e = edges(&v, 3, Method::Quantile).unwrap();
        assert_eq!(e, vec![1.0, 4.0, 7.0, 9.0]);
        // a value on a bound is in the class above; the last bound in the last class
        assert_eq!(
            [class_of(&e, 3.0), class_of(&e, 4.0), class_of(&e, 6.0), class_of(&e, 7.0), class_of(&e, 9.0)],
            [0, 1, 1, 2, 2]
        );
        let c = graduate(&text(&["1", "2", "3", "4", "5", "6", "7", "8", "9"]), 3, Method::Quantile);
        assert_eq!(c.counts, vec![3, 3, 3]);
        // ties merge the equal bounds: fewer classes
        let e = edges(&[1.0, 1.0, 1.0, 1.0, 5.0], 4, Method::Quantile).unwrap();
        assert_eq!(e, vec![1.0, 5.0]);
        // one value: one class
        let e = edges(&[2.0, 2.0], 5, Method::EqualInterval).unwrap();
        assert_eq!(e, vec![2.0, 2.0]);
        assert_eq!(class_of(&e, 2.0), 0);
        assert!(edges(&[], 3, Method::Quantile).is_none());
    }

    #[test]
    fn graduate_nulls_and_labels() {
        let c = graduate(&text(&["0", "10", "", "x", "5", "10"]), 2, Method::EqualInterval);
        assert_eq!(c.keys.len(), 3);
        assert_eq!(c.keys[2], Key::Null);
        assert_eq!(c.counts, vec![1, 3, 2]);
        assert_eq!(c.of, vec![0, 1, 2, 2, 1, 1]);
        assert_eq!(c.keys[0].label(), "0 to 5");
        assert_eq!(c.keys[2].label(), "(no value)");
        // nothing numeric: only the Null class
        let c = graduate(&text(&["a", ""]), 3, Method::Quantile);
        assert_eq!(c.keys, vec![Key::Null]);
        assert_eq!(c.counts, vec![2]);
    }
}
