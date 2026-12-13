//! The class map's post-processing after a model is applied, as Zeit's: the Bayesian smoothing of the
//! probabilities (zeit.smooth_probs; sits has it as sits_smooth), then a minimum mapping unit that merges the small patches into the
//! neighbouring class of the longest border (zeit.mmu_sieve).

use zeit_core::postproc;

/// How per-pixel probabilities within a segment are aggregated into a segment label.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SegmentMethod {
    #[default]
    Mean,
    Median,
    Majority,
}

impl SegmentMethod {
    pub const ALL: [SegmentMethod; 3] = [SegmentMethod::Mean, SegmentMethod::Median, SegmentMethod::Majority];

    pub fn label(self) -> &'static str {
        match self {
            SegmentMethod::Mean => "Mean",
            SegmentMethod::Median => "Median",
            SegmentMethod::Majority => "Majority",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "mean" => Some(SegmentMethod::Mean),
            "median" => Some(SegmentMethod::Median),
            "majority" => Some(SegmentMethod::Majority),
            _ => None,
        }
    }
}

impl From<SegmentMethod> for postproc::SegmentLabelMethod {
    fn from(m: SegmentMethod) -> Self {
        match m {
            SegmentMethod::Mean => postproc::SegmentLabelMethod::Mean,
            SegmentMethod::Median => postproc::SegmentLabelMethod::Median,
            SegmentMethod::Majority => postproc::SegmentLabelMethod::Majority,
        }
    }
}

/// What is done to the class map after the model (nothing by default).
#[derive(Clone, Debug, PartialEq)]
pub struct PostProcess {
    /// Bayesian smoothing of the probabilities (sits' `sits_smooth`): its window (odd), smoothness and fraction of the neighbours
    pub smooth: bool,
    pub window: usize,
    pub smoothness: f64,
    pub neigh_fraction: f64,
    /// patches of fewer pixels merged into their neighbours, 8-connected (0: off)
    pub min_size: usize,
    /// optional SNIC/segment labels GeoTIFF (i32 IDs, < 0 unsegmented) for raster-first OBIA
    pub segments_path: Option<String>,
    /// how each segment is labelled from its pixels' probabilities (Mean, Median, Majority)
    pub segment_method: SegmentMethod,
}

impl Default for PostProcess {
    fn default() -> Self {
        // sits_smooth's defaults
        PostProcess {
            smooth: false,
            window: 9,
            smoothness: 20.0,
            neigh_fraction: 0.5,
            min_size: 0,
            segments_path: None,
            segment_method: SegmentMethod::Mean,
        }
    }
}

impl PostProcess {
    pub fn on(&self) -> bool {
        self.smooth || self.min_size >= 2 || self.segments_path.is_some()
    }

    /// As the log and the outputs say it.
    pub fn describe(&self) -> String {
        let mut parts = vec![];
        if self.segments_path.is_some() {
            if self.smooth {
                parts.push(format!(
                    "Segment Bayesian smoothing (smoothness {}, neighbours {})",
                    self.smoothness, self.neigh_fraction
                ));
            }
            parts.push(format!("OBIA segments ({})", self.segment_method.label().to_ascii_lowercase()));
        } else if self.smooth {
            parts.push(format!(
                "Bayesian smoothing (window {}, smoothness {}, neighbours {})",
                self.window, self.smoothness, self.neigh_fraction
            ));
        }
        if self.min_size >= 2 {
            parts.push(format!("minimum mapping unit {} px", self.min_size));
        }
        parts.join(", ")
    }
}

/// The class (1-based, 0 without one) and its smoothed probability of each pixel, from the probabilities `probs`
/// (pixel-major, `k` each, NaN where not classified) of a `w` x `h` map: smoothed in bands of rows with the window's
/// overlap, which gives what the whole map at once would.
pub fn smooth(probs: &[f32], w: usize, h: usize, k: usize, p: &PostProcess) -> (Vec<u8>, Vec<f32>) {
    let window = p.window.max(3) | 1;
    let leg = window / 2;
    let smoothness = vec![p.smoothness; k];
    let (mut cls, mut best) = (vec![0u8; w * h], vec![f32::NAN; w * h]);
    // about 256 MB a band: the probabilities, their logits and the result as float64
    let rows = ((256usize << 20) / (w.max(1) * k.max(1) * 24)).max(32);
    let mut r0 = 0;
    while r0 < h {
        let r1 = (r0 + rows).min(h);
        let (a, b) = (r0.saturating_sub(leg), (r1 + leg).min(h));
        let n = (b - a) * w;
        let mut block = vec![f64::NAN; k * n];
        for (i, px) in (a * w..b * w).enumerate() {
            for c in 0..k {
                block[c * n + i] = f64::from(probs[px * k + c]);
            }
        }
        let s = postproc::smooth_probs(&block, k, b - a, w, window, &smoothness, p.neigh_fraction, -1);
        for px in r0 * w..r1 * w {
            let i = px - a * w;
            let (mut top, mut at) = (f64::NEG_INFINITY, 0);
            for c in 0..k {
                let v = s[c * n + i];
                if v > top {
                    (top, at) = (v, c + 1);
                }
            }
            if at > 0 {
                (cls[px], best[px]) = (at as u8, top as f32);
            }
        }
        r0 = r1;
    }
    (cls, best)
}

/// The patches of `cls` (0: no class) under `min_size` pixels merged into their neighbours, 8-connected.
pub fn sieve(cls: &mut [u8], w: usize, h: usize, min_size: usize) {
    let map: Vec<f64> = cls.iter().map(|&c| if c == 0 { f64::NAN } else { f64::from(c) }).collect();
    let out = postproc::sieve(&map, h, w, min_size, true);
    for (c, v) in cls.iter_mut().zip(out) {
        *c = if v.is_nan() { 0 } else { v as u8 };
    }
}

/// Raster-first OBIA: optionally applies segment-aware Bayesian smoothing (`smooth_segments`), then
/// aggregates per-pixel probabilities inside each segment (`label_segments`) into 1-based class IDs
/// (`0` for unsegmented or invalid pixels), segment probabilities, and normalized Shannon entropies.
pub fn process_segments(probs: &[f32], seg_ids: &[i32], k: usize, p: &PostProcess) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let n = seg_ids.len();
    assert!(k > 0, "k must be positive");
    assert_eq!(probs.len(), n * k, "probs length must match seg_ids.len() * k");
    if n == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let mut band_probs = vec![f64::NAN; k * n];
    for px in 0..n {
        for c in 0..k {
            band_probs[c * n + px] = f64::from(probs[px * k + c]);
        }
    }
    let effective_probs = if p.smooth {
        let smoothness = vec![p.smoothness; k];
        let frac = p.neigh_fraction.clamp(1e-6, 1.0);
        postproc::smooth_segments(&band_probs, seg_ids, k, &smoothness, frac, -1)
    } else {
        band_probs
    };
    let labels = postproc::label_segments(&effective_probs, seg_ids, k, p.segment_method.into(), -1);
    let cls = labels.classes.into_iter().map(|c| if c < 0 { 0 } else { (c + 1) as u8 }).collect();
    let prob = labels.probability.into_iter().map(|v| v as f32).collect();
    let entropy = labels.entropy.into_iter().map(|v| v as f32).collect();
    (cls, prob, entropy)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoothing_in_bands_is_smoothing_the_whole_map() {
        let (w, h, k) = (13, 70, 3);
        let mut seed = 5u64;
        let mut probs = vec![0f32; w * h * k];
        for px in 0..w * h {
            let mut s = [0f32; 3];
            for v in &mut s {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *v = ((seed >> 33) % 1000) as f32 / 1000.0 + if px % w < 6 { 0.5 } else { 0.0 };
            }
            let sum: f32 = s.iter().sum();
            for c in 0..k {
                probs[px * k + c] = s[c] / sum;
            }
        }
        probs[40 * k..41 * k].fill(f32::NAN);
        let p = PostProcess { smooth: true, window: 5, ..Default::default() };
        // the whole map at once
        let n = w * h;
        let block: Vec<f64> = (0..k * n).map(|i| f64::from(probs[(i % n) * k + i / n])).collect();
        let s = postproc::smooth_probs(&block, k, h, w, 5, &[20.0; 3], 0.5, 1);
        let (cls, best) = smooth(&probs, w, h, k, &p);
        assert_eq!((cls[40], best[40].is_nan()), (0, true));
        for px in (0..n).filter(|&px| px != 40) {
            let (c, v) =
                (1..=k).map(|c| (c, s[(c - 1) * n + px])).fold((0, f64::MIN), |a, b| if b.1 > a.1 { b } else { a });
            assert_eq!((cls[px] as usize, best[px]), (c, v as f32), "pixel {px}");
        }
    }

    #[test]
    fn sieve_keeps_unclassified_pixels() {
        let mut cls = vec![1u8; 25];
        cls[12] = 2;
        cls[0] = 0;
        sieve(&mut cls, 5, 5, 3);
        assert_eq!((cls[12], cls[0]), (1, 0));
    }

    #[test]
    fn post_process_on_and_describe_for_obia() {
        let base = PostProcess::default();
        assert!(!base.on());
        assert_eq!(base.describe(), "");

        let obia = PostProcess {
            segments_path: Some("seg.tif".into()),
            segment_method: SegmentMethod::Median,
            ..Default::default()
        };
        assert!(obia.on());
        assert!(obia.describe().contains("OBIA segments (median)"));
        assert!(!obia.describe().contains("Bayesian smoothing"));

        let obia_smooth = PostProcess { smooth: true, min_size: 5, ..obia };
        let desc = obia_smooth.describe();
        assert!(desc.contains("Segment Bayesian smoothing"));
        assert!(desc.contains("OBIA segments (median)"));
        assert!(desc.contains("minimum mapping unit 5 px"));
    }

    #[test]
    fn process_segments_mean_median_majority_and_unsegmented() {
        // 5 pixels in segment 0 + 1 unsegmented (-1), 3 classes:
        // pixel-major probs where Mean -> class 1 (0-based 0), Median -> class 2 (1), Majority -> class 2 (1)
        let probs = [
            0.90f32, 0.05, 0.05, // px 0 (seg 0)
            0.90, 0.05, 0.05, // px 1 (seg 0)
            0.10, 0.48, 0.42, // px 2 (seg 0)
            0.10, 0.48, 0.42, // px 3 (seg 0)
            0.10, 0.48, 0.42, // px 4 (seg 0)
            0.80, 0.10, 0.10, // px 5 (unsegmented -1)
        ];
        let segs = [0, 0, 0, 0, 0, -1];

        for (method, want_cls, want_prob) in [
            (SegmentMethod::Mean, 1u8, 0.42f32),
            (SegmentMethod::Median, 2u8, 0.48f32),
            (SegmentMethod::Majority, 2u8, 0.60f32),
        ] {
            let p = PostProcess { segment_method: method, ..Default::default() };
            let (cls, prob, ent) = process_segments(&probs, &segs, 3, &p);
            assert_eq!(&cls[..5], &[want_cls; 5]);
            assert_eq!(cls[5], 0);
            for i in 0..5 {
                assert!((prob[i] - want_prob).abs() < 1e-5, "{method:?} prob[{i}]={}", prob[i]);
                assert!(ent[i].is_finite() && (0.0..=1.0).contains(&ent[i]));
            }
            assert!(prob[5].is_nan());
            assert!(ent[5].is_nan());
        }
    }

    #[test]
    fn process_segments_smooth_denoises_outlier_and_flips_majority() {
        // Segment 1: 3 confident class-0 pixels and 4 borderline class-1 pixels.
        // Without smoothing, Majority picks class 2 (4/7 votes).
        // With Segment Bayesian smoothing (smoothness=20, neigh_fraction=0.5), the confident class-0
        // top logits pull the borderline pixels to class 0, denoising the segment to class 1.
        // Pixel 7 is unsegmented (-1) -> stays 0 / NaN.
        // Segment 2 has 4 pixels of class 0 with 1 extreme outlier pixel -> smoothing pulls the outlier
        // back so segment 2's Mean probability rises and entropy drops.
        let probs = [
            // seg 1 (7 pixels)
            0.95f32, 0.05, // px 0
            0.95, 0.05, // px 1
            0.95, 0.05, // px 2
            0.48, 0.52, // px 3
            0.48, 0.52, // px 4
            0.48, 0.52, // px 5
            0.48, 0.52, // px 6
            // unsegmented
            0.10, 0.90, // px 7
            // seg 2 (4 pixels, 1 outlier at px 11)
            0.90, 0.10, // px 8
            0.88, 0.12, // px 9
            0.86, 0.14, // px 10
            0.05, 0.95, // px 11 (outlier)
        ];
        let segs = [1, 1, 1, 1, 1, 1, 1, -1, 2, 2, 2, 2];

        let raw = PostProcess { smooth: false, segment_method: SegmentMethod::Majority, ..Default::default() };
        let (cls_raw, _, ent_raw) = process_segments(&probs, &segs, 2, &raw);
        assert_eq!(&cls_raw[..7], &[2u8; 7]);
        assert_eq!(cls_raw[7], 0);
        assert_eq!(&cls_raw[8..12], &[1u8; 4]);

        let sm = PostProcess {
            smooth: true,
            smoothness: 20.0,
            neigh_fraction: 0.5,
            segment_method: SegmentMethod::Majority,
            ..Default::default()
        };
        let (cls_sm, prob_sm, ent_sm) = process_segments(&probs, &segs, 2, &sm);
        assert_eq!(&cls_sm[..7], &[1u8; 7]);
        assert_eq!(cls_sm[7], 0);
        assert!(prob_sm[7].is_nan() && ent_sm[7].is_nan());
        assert_eq!(&cls_sm[8..12], &[1u8; 4]);
        assert!((prob_sm[8] - 1.0).abs() < 1e-6);
        assert!(ent_sm[8] < ent_raw[8]);

        // Also check Mean on seg 2: smoothing denoises the outlier pixel (0.05 -> ~0.88) so
        // segment mean probability of class 0 increases and normalized entropy stays in [0, 1].
        let raw_mean = PostProcess { smooth: false, segment_method: SegmentMethod::Mean, ..Default::default() };
        let sm_mean = PostProcess { smooth: true, segment_method: SegmentMethod::Mean, ..sm };
        let (_, p_raw_mean, _) = process_segments(&probs[16..], &segs[8..], 2, &raw_mean);
        let (c_sm_mean, p_sm_mean, e_sm_mean) = process_segments(&probs[16..], &segs[8..], 2, &sm_mean);
        assert_eq!(c_sm_mean, [1, 1, 1, 1]);
        assert!(p_sm_mean[0] > p_raw_mean[0], "smoothed prob {} <= raw {}", p_sm_mean[0], p_raw_mean[0]);
        assert!(e_sm_mean[0].is_finite() && (0.0..=1.0).contains(&e_sm_mean[0]));
    }
}
