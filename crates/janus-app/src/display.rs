//! What the map shows: the date, the display mode, its colormap and stretch, and the histogram of the shown
//! values (src/app.cpp: collectSample, autoRange, updateRangeAndHistogram).

use janus_gpu::{LayerParams, Mode, POWER_MEAN, colormaps};

use crate::season::Season;
use crate::session::Session;

/// The C++'s names of the modes (app.cpp, kModeNames).
pub fn mode_name(m: Mode) -> &'static str {
    match m {
        Mode::Value => "Value at date",
        Mode::Anomaly => "Anomaly (value - mean)",
        Mode::Mean => "Temporal mean",
        Mode::Std => "Temporal std. deviation",
        Mode::Slope => "Linear trend (OLS)",
        Mode::Min => "Temporal minimum",
        Mode::Max => "Temporal maximum",
        Mode::Amplitude => "Amplitude (max - min)",
        Mode::R2 => "Trend R²",
        Mode::Rgb => "Multitemporal RGB (3 dates)",
        Mode::Diff => "Difference (value - reference)",
        Mode::DropDate => "Largest drop: date",
        Mode::DropMag => "Largest drop: magnitude",
        Mode::Composite => "Temporal composite",
        Mode::Similarity => "Similarity to a series",
        Mode::Phase => "Seasonal peak (when it greens)",
    }
}

/// The modes by their names on the command line (--mode).
pub fn mode_by_name(name: &str) -> Option<Mode> {
    let names = [
        "value",
        "anomaly",
        "mean",
        "std",
        "slope",
        "min",
        "max",
        "amplitude",
        "r2",
        "rgb",
        "diff",
        "dropdate",
        "dropmag",
        "composite",
        "similarity",
        "phase",
    ];
    names.iter().position(|n| *n == name).map(|i| Mode::ALL[i])
}

/// A spectrum's RGB mode by its name (app.cpp, modeName).
pub fn mode_name_of(m: Mode, info: &janus_cube::CubeInfo) -> &'static str {
    match m {
        Mode::Rgb if info.spectral || info.stack => "RGB composite (3 bands)",
        Mode::Value if info.stack => "Value of the band",
        _ => mode_name(m),
    }
}

/// The order of the modes in the menus (the enum's numbers are fixed by the shaders).
pub const MODE_ORDER: [Mode; 16] = [
    Mode::Value,
    Mode::Anomaly,
    Mode::Diff,
    Mode::Composite,
    Mode::Similarity,
    Mode::Phase,
    Mode::Mean,
    Mode::Std,
    Mode::Slope,
    Mode::Min,
    Mode::Max,
    Mode::Amplitude,
    Mode::R2,
    Mode::DropDate,
    Mode::DropMag,
    Mode::Rgb,
];

/// The temporal mean's `LayerParams::layers`: the date (not used, the statistics' mean is drawn), or for a power in
/// decibels every date and POWER_MEAN, the shader's mean of the series on the linear power.
pub fn mean_layers(info: &janus_cube::CubeInfo, t: i32) -> [i32; 3] {
    if info.power_db() { [0, info.t() as i32 - 1, POWER_MEAN] } else { [t, 0, 0] }
}

/// A value of `mode` on a colour bar: dates for the drop's date.
pub fn range_label(mode: Mode, v: f32, info: &janus_cube::CubeInfo) -> String {
    if mode == Mode::DropDate {
        return info.layers[(v.round().max(0.0) as usize).min(info.t() - 1)].label.clone();
    }
    janus_cube::multidim::format_g(f64::from(v), 4)
}

pub const REDUCERS: [&str; 5] = ["Median", "Mean", "Maximum", "Minimum", "Observations"];

/// Said where a mean of a power in decibels is shown.
pub const POWER_DB_NOTE: &str = "Averaged on the linear power, then converted to dB";

/// A composite's value of a pixel's valid values (`vals` in date order), as display.wgsl's composite computes it.
pub fn reduce(vals: &[f32], reducer: i32) -> f32 {
    let n = vals.len();
    match reducer {
        4 => n as f32,
        _ if n == 0 => f32::NAN,
        1 => vals.iter().sum::<f32>() / n as f32,
        // the shader's operations and constants, in f32
        #[allow(clippy::excessive_precision)]
        POWER_MEAN => {
            let s: f32 = vals.iter().map(|v| (v * 0.33219280948873623).exp2()).sum();
            (s / n as f32).log2() * 3.0102999566398120
        }
        2 => vals.iter().copied().fold(f32::MIN, f32::max),
        3 => vals.iter().copied().fold(f32::MAX, f32::min),
        _ => {
            let k = n.div_ceil(64);
            let mut v: Vec<f32> = vals.iter().step_by(k).take(64).copied().collect();
            v.sort_by(f32::total_cmp);
            let m = v.len();
            if m % 2 == 1 { v[m / 2] } else { 0.5 * (v[m / 2 - 1] + v[m / 2]) }
        }
    }
}

/// Modes whose values change with the date.
pub fn time_dependent(m: Mode) -> bool {
    matches!(m, Mode::Value | Mode::Anomaly | Mode::Rgb | Mode::Diff | Mode::Composite)
}

#[derive(Clone, Copy)]
pub struct Range {
    pub lo: f32,
    pub hi: f32,
    /// set by hand: not recomputed
    pub manual: bool,
    key: u64,
}

impl Range {
    /// A range set by hand (a tool's fixed scale: a correlation's -1 to 1).
    pub fn fixed(lo: f32, hi: f32) -> Range {
        Range { lo, hi, manual: true, key: 0 }
    }

    /// Computed again from the next sample (unless set by hand).
    pub fn invalidate(&mut self) {
        self.key = u64::MAX;
    }

    /// Computed from a sample, or set by hand.
    pub fn is_set(&self) -> bool {
        self.manual || self.key != u64::MAX
    }
}

/// 0-1 until a sample sets it (the C++'s): a mode without values (no drop in the series) keeps it.
impl Default for Range {
    fn default() -> Self {
        Range { lo: 0.0, hi: 1.0, manual: false, key: u64::MAX }
    }
}

#[derive(Default)]
pub struct Histogram {
    key: u64,
    /// bar centres, their share (%) and width
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
    pub bar_w: f64,
}

pub struct Display {
    pub t: usize,
    pub mode: Mode,
    pub cmap: [usize; 16],
    pub ranges: [Range; 16],
    /// how the automatic ranges are taken from a sample
    pub stretch: Stretch,
    /// the reference date of the difference: a date, or -1 the previous one
    pub diff_ref: i32,
    /// the automatic stretch of each date (else the same for every date: colours comparable through time)
    pub per_date_range: bool,
    /// past the overview's resolution, tiles of the visible area read at full resolution
    pub detail: bool,
    /// playback (dates per second)
    pub fps: f32,
    pub rgb: [usize; 3],
    /// the temporal composite's reducer (REDUCERS) and window: 0 the date's (season) year, 1 `days` around the
    /// date, 2 the whole series
    pub reducer: i32,
    pub window: i32,
    pub days: i32,
    /// part of the year: the other dates left out of the statistics, the composites, playback and the arrows
    pub season: Season,
    pub hist: Histogram,
    pub playing: bool,
    /// a stack of variables: each band's range of the values (a stretch of its own, set by hand or not), and the
    /// band `ranges` holds now
    pub(crate) band_ranges: Vec<Range>,
    pub(crate) range_band: Option<usize>,
    pub sim: Similarity,
    pub phase: Phase,
    /// the values highlighted on the map (chosen in the histogram), and the mode they are of
    pub highlight: Option<(Mode, f32, f32)>,
}

/// The seasonal peak's options (Mode::Phase): its stretch (`ranges`) is of the peak-to-peak amplitude.
#[derive(Clone)]
pub struct Phase {
    /// the brightness by the harmonic's mean (else every pixel bright)
    pub by_mean: bool,
    /// the mean's range: the layer's range of values (2-98 % of every date), and the overview it was taken from
    pub mean_range: (f32, f32),
    pub(crate) mean_key: u64,
}

impl Default for Phase {
    fn default() -> Self {
        Phase { by_mean: true, mean_range: (0.0, 1.0), mean_key: u64::MAX }
    }
}

/// The similarity's reference (Mode::Similarity): every pixel's series against it.
#[derive(Default, Clone)]
pub struct Similarity {
    /// 0 the cursor, 1 a pin, 2 the ROI's mean
    pub kind: usize,
    pub pin: u32,
    /// the curves' shape compared (their correlation), else the values
    pub shape: bool,
    /// the reference series (a value a date; empty: none yet), what it is, and a key of it
    pub values: Vec<f32>,
    pub text: String,
    pub key: u64,
    /// the values' scale: the layer's range of values (2-98 % over every date), the unit of the difference
    pub scale: f32,
}

impl Similarity {
    /// The series `v` (a value a date) against the reference, as the shader computes it (display.wgsl).
    pub fn of(&self, v: impl Fn(usize) -> f32, in_season: impl Fn(usize) -> bool) -> f32 {
        let r = &self.values;
        let ok = |t: usize| in_season(t) && !r[t].is_nan() && !v(t).is_nan();
        let (mut c, mut mv, mut mr) = (0.0f64, 0.0f64, 0.0f64);
        for t in (0..r.len()).filter(|&t| ok(t)) {
            c += 1.0;
            mv += f64::from(v(t));
            mr += f64::from(r[t]);
        }
        if c < 3.0 {
            return f32::NAN;
        }
        (mv, mr) = (mv / c, mr / c);
        let (mut vv, mut rr, mut vr, mut dd) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for t in (0..r.len()).filter(|&t| ok(t)) {
            let (x, y) = (f64::from(v(t)), f64::from(r[t]));
            vv += (x - mv) * (x - mv);
            rr += (y - mr) * (y - mr);
            vr += (x - mv) * (y - mr);
            dd += (x - y) * (x - y);
        }
        if self.shape {
            if vv <= 0.0 || rr <= 0.0 { f32::NAN } else { (vr / (vv * rr).sqrt()) as f32 }
        } else {
            (1.0 - (dd / c).sqrt() / f64::from(self.scale).max(1e-30)) as f32
        }
    }

    /// The fixed stretch: correlations 0 to 1, values from half the scale apart to the same.
    pub fn range(&self) -> (f32, f32) {
        if self.shape { (0.0, 1.0) } else { (0.5, 1.0) }
    }
}

impl Default for Display {
    fn default() -> Self {
        let mut cmap = [colormaps::VIRIDIS; 16];
        for m in [Mode::Anomaly, Mode::Slope, Mode::Diff] {
            cmap[m as usize] = colormaps::BRBG;
        }
        for m in [Mode::Std, Mode::Amplitude, Mode::DropMag] {
            cmap[m as usize] = colormaps::PLASMA;
        }
        Display {
            t: 0,
            mode: Mode::Value,
            cmap,
            ranges: [Range::default(); 16],
            stretch: Stretch::default(),
            diff_ref: 0,
            per_date_range: false,
            detail: true,
            fps: 4.0,
            rgb: [0, 0, 0],
            reducer: 0,
            window: 0,
            days: 30,
            season: Season::default(),
            hist: Histogram::default(),
            playing: false,
            band_ranges: Vec::new(),
            range_band: None,
            sim: Similarity::default(),
            phase: Phase::default(),
            highlight: None,
        }
    }
}

/// The first date's fraction of its year (the GPU's times are years from it): 0 without dates.
pub fn phase_offset(info: &janus_cube::CubeInfo) -> f32 {
    if info.time_is_date && info.t() > 0 { info.decimal_year(0).rem_euclid(1.0) as f32 } else { 0.0 }
}

/// The q-quantiles of a sample, as the C++ takes them (nth_element at floor(q (n - 1))).
fn percentiles(s: &mut [f32], q_lo: f64, q_hi: f64) -> (f32, f32) {
    if s.is_empty() {
        return (0.0, 1.0);
    }
    let mut q = |p: f64| {
        let k = (p * (s.len() - 1) as f64) as usize;
        *s.select_nth_unstable_by(k, f32::total_cmp).1
    };
    let (lo, mut hi) = (q(q_lo), q(q_hi));
    if hi.partial_cmp(&lo) != Some(std::cmp::Ordering::Greater) {
        hi = lo + 1e-6;
    }
    (lo, hi)
}

/// The most values taken from each band to tell whether the bands' scales differ.
pub const SCALE_SAMPLE: usize = 50_000;

/// Whether the bands of one file are too different in scale to share a range: `per_band` holds each band's sample
/// (no NaN). A band with fewer than 100 values is ignored; one whose 2-98% spread is under a tenth of the common
/// range's does not fit it; true when at least half of the bands do not fit and the widest band's spread is 50 times
/// the narrowest's or more (scales apart by orders of magnitude, not a series of a small area).
pub fn bands_need_own_ranges(per_band: &[Vec<f32>]) -> bool {
    let bands: Vec<&Vec<f32>> = per_band.iter().filter(|b| b.len() >= 100).collect();
    if bands.len() < 2 {
        return false;
    }
    // the same number of values from each band, so that each weighs the same in the common range
    let n = bands.iter().map(|b| b.len()).min().unwrap_or(0).min(SCALE_SAMPLE);
    let mut all = Vec::with_capacity(n * bands.len());
    let mut spreads = Vec::with_capacity(bands.len());
    for b in &bands {
        let step = b.len() as f64 / n as f64;
        let part: Vec<f32> = (0..n).map(|k| b[((k as f64 * step) as usize).min(b.len() - 1)]).collect();
        all.extend_from_slice(&part);
        let mut own = (*b).clone();
        let (lo, hi) = percentiles(&mut own, 0.02, 0.98);
        spreads.push(hi - lo);
    }
    let (lo, hi) = percentiles(&mut all, 0.02, 0.98);
    let common = hi - lo;
    if hi <= lo || common <= 1e-5 {
        return false;
    }
    let outside = spreads.iter().filter(|&&w| w < 0.10 * common).count();
    // and the bands' spreads apart by orders of magnitude: a series of a small area (each date narrow, the season
    // wide) has spreads alike; a constant band (no spread) does not count
    let real: Vec<f32> = spreads.iter().copied().filter(|&w| w > common * 1e-4).collect();
    let (w_min, w_max) = real.iter().fold((f32::MAX, 0f32), |(a, b), &w| (a.min(w), b.max(w)));
    outside * 2 >= bands.len() && real.len() >= 2 && w_max >= 50.0 * w_min
}

/// How the automatic range is taken from a sample (one per layer, for every mode).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Stretch {
    /// the `lo` and `hi` percentiles (in percent)
    Percent { lo: f32, hi: f32 },
    /// the smallest and the largest value
    MinMax,
    /// the mean plus and minus k standard deviations
    Sigma(f32),
}

impl Default for Stretch {
    fn default() -> Self {
        Stretch::Percent { lo: 2.0, hi: 98.0 }
    }
}

impl Stretch {
    /// A number that tells the stretches apart (folded into the range's key).
    pub fn key(&self) -> u64 {
        match *self {
            Stretch::Percent { lo, hi } => 1 + (u64::from(lo.to_bits()) << 8) + (u64::from(hi.to_bits()) << 40),
            Stretch::MinMax => 2,
            Stretch::Sigma(k) => 3 + (u64::from(k.to_bits()) << 8),
        }
    }

    /// The text kept in a style file: `p:2:98`, `mm` or `s:2`.
    pub fn to_text(self) -> String {
        match self {
            Stretch::Percent { lo, hi } => format!("p:{lo}:{hi}"),
            Stretch::MinMax => "mm".to_string(),
            Stretch::Sigma(k) => format!("s:{k}"),
        }
    }

    /// The stretch of `to_text`'s text (None when it is not one).
    pub fn from_text(t: &str) -> Option<Stretch> {
        let mut p = t.split(':');
        match p.next()? {
            "p" => {
                let (lo, hi) = (p.next()?.parse::<f32>().ok()?, p.next()?.parse::<f32>().ok()?);
                (lo.is_finite() && hi.is_finite()).then_some(Stretch::Percent { lo, hi })
            }
            "mm" => Some(Stretch::MinMax),
            "s" => p.next()?.parse::<f32>().ok().filter(|k| k.is_finite()).map(Stretch::Sigma),
            _ => None,
        }
    }

    /// What the automatic range is, as a hover text.
    pub fn describe(&self) -> String {
        match *self {
            Stretch::Percent { lo, hi } => format!("{lo}-{hi}% percentiles"),
            Stretch::MinMax => "minimum to maximum".to_string(),
            Stretch::Sigma(k) => format!("mean ± {k} standard deviations"),
        }
    }
}

/// Mean and standard deviation of a sample, in f64, and its mean square.
fn moments(s: &[f32]) -> (f64, f64, f64) {
    let n = s.len().max(1) as f64;
    let mean = s.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let sq = s.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / n;
    let var = s.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / n;
    (mean, var.sqrt(), sq)
}

/// Automatic stretch of a sample: 2-98 %, symmetric around 0 for anomalies, differences and trends, 0-1 for R²,
/// every date for the drop's date.
pub(crate) fn auto_range(mode: Mode, s: &mut [f32]) -> (f32, f32) {
    stretch_range(mode, Stretch::default(), s)
}

/// The range of a sample by `stretch`: the same exceptions of `auto_range` (symmetric modes, a drop's start at 0).
pub(crate) fn stretch_range(mode: Mode, stretch: Stretch, s: &mut [f32]) -> (f32, f32) {
    if s.is_empty() && !matches!(stretch, Stretch::Percent { .. }) {
        return (0.0, 1.0);
    }
    let high = |s: &mut [f32]| match stretch {
        Stretch::Percent { hi, .. } => percentiles(s, 0.0, f64::from(hi) / 100.0).1,
        Stretch::MinMax => s.iter().copied().fold(f32::MIN, f32::max),
        Stretch::Sigma(k) => {
            let (m, sd, _) = moments(s);
            (m + f64::from(k) * sd) as f32
        }
    };
    match mode {
        Mode::R2 => (0.0, 1.0),
        Mode::DropDate => percentiles(s, 0.0, 1.0),
        Mode::Phase | Mode::DropMag => {
            let hi = high(s);
            (0.0, if hi > 0.0 { hi } else { 1e-6 })
        }
        Mode::Anomaly | Mode::Slope | Mode::Diff => {
            let hi = match stretch {
                Stretch::Percent { hi, .. } => {
                    s.iter_mut().for_each(|v| *v = v.abs());
                    percentiles(s, 0.0, f64::from(hi) / 100.0).1
                }
                Stretch::MinMax => s.iter().fold(0.0f32, |a, v| a.max(v.abs())),
                Stretch::Sigma(k) => {
                    let (_, _, sq) = moments(s);
                    let h = (f64::from(k) * sq.sqrt()) as f32;
                    if h > 0.0 { h } else { 1e-6 }
                }
            };
            (-hi, hi)
        }
        _ => match stretch {
            Stretch::Percent { lo, hi } => percentiles(s, f64::from(lo) / 100.0, f64::from(hi) / 100.0),
            Stretch::MinMax => {
                let lo = s.iter().copied().fold(f32::MAX, f32::min);
                let hi = s.iter().copied().fold(f32::MIN, f32::max);
                (lo, if hi > lo { hi } else { lo + 1e-6 })
            }
            Stretch::Sigma(k) => {
                let (m, sd, _) = moments(s);
                let (lo, hi) = ((m - f64::from(k) * sd) as f32, (m + f64::from(k) * sd) as f32);
                (lo, if hi > lo { hi } else { lo + 1e-6 })
            }
        },
    }
}

impl Display {
    /// The difference's reference date at date t: the fixed one, or the previous (none at the first).
    pub fn diff_ref_date(&self, t: usize, n: usize) -> Option<usize> {
        if self.diff_ref < 0 { t.checked_sub(1) } else { Some((self.diff_ref as usize).min(n - 1)) }
    }

    /// How the active layer is drawn (the class table and the warp are the caller's to add).
    pub fn layer_params(&self, s: &Session) -> LayerParams {
        let t = self.t as i32;
        let layers = match self.mode {
            Mode::Diff => [t, self.diff_ref_date(self.t, s.info.t()).map_or(t, |r| r as i32), 0],
            Mode::Rgb => self.rgb.map(|v| v as i32),
            Mode::Composite => {
                let (a, b) = self.temporal_window(&s.info, self.t);
                [a as i32, b as i32, self.reducer_code(&s.info)]
            }
            Mode::Mean => mean_layers(&s.info, t),
            // the reference's key: the map drawn again when it changes
            Mode::Similarity => [i32::from(self.sim.shape), self.sim.key as i32, (self.sim.key >> 32) as i32],
            Mode::Phase => self.phase_layers(&s.info),
            _ => [t, 0, 0],
        };
        let r = self.ranges[self.mode as usize];
        let mut p = LayerParams::new(self.mode, layers, [r.lo, r.hi]);
        p.highlight = self.highlight.filter(|h| h.0 == self.mode).map(|h| [h.1, h.2]);
        p
    }

    /// The composite's reducer as the shader takes it: the mean of a power in decibels is taken on the linear power.
    pub fn reducer_code(&self, info: &janus_cube::CubeInfo) -> i32 {
        if self.reducer == 1 && info.power_db() { POWER_MEAN } else { self.reducer }
    }

    /// The temporal mean of an overview pixel of a power in decibels, over the dates in the season, as the shader
    /// draws it (the statistics hold the mean of the decibels, the anomaly's centre).
    pub fn power_mean_at(&self, s: &Session, p: usize) -> f32 {
        reduce(&self.window_values(s, p, 0, s.info.t() - 1), POWER_MEAN)
    }

    /// Whether what the mode draws is on the GPU: its dates, its statistics, the composite's window (C++
    /// renderMap).
    pub fn ready(&self, s: &Session, p: &LayerParams) -> bool {
        let up = |t: i32| s.uploaded.get(t as usize).copied().unwrap_or(false);
        match self.mode {
            Mode::Rgb => p.layers.iter().all(|&l| up(l)),
            Mode::Diff => up(self.t as i32) && self.diff_ref_date(self.t, s.info.t()).is_some_and(|r| up(r as i32)),
            Mode::Composite => (p.layers[0]..=p.layers[1]).all(up),
            Mode::Similarity => !self.sim.values.is_empty() && (0..s.info.t() as i32).all(up),
            Mode::Phase => (0..s.info.t() as i32).all(up),
            m if m.needs_stats() => s.stats.is_some(),
            _ => up(self.t as i32),
        }
    }

    /// The seasonal peak's parameters, as f32 bits: the first date's fraction of its year, and the brightness's
    /// range (NaN: none).
    pub fn phase_layers(&self, info: &janus_cube::CubeInfo) -> [i32; 3] {
        let (lo, hi) = if self.phase.by_mean { self.phase.mean_range } else { (f32::NAN, f32::NAN) };
        [phase_offset(info).to_bits() as i32, lo.to_bits() as i32, hi.to_bits() as i32]
    }

    /// The dates' times as the GPU has them (years from the first date, NaN outside the season) and the first
    /// date's fraction of its year.
    pub fn gpu_times(&self, s: &Session) -> (Vec<f32>, f32) {
        (self.season.times(&s.info, &s.s.times_years), phase_offset(&s.info))
    }

    /// The annual harmonic of an overview pixel (the peak as a fraction of the year, the peak-to-peak amplitude,
    /// the mean), as the shader fits it; `times` from gpu_times.
    pub fn phase_at(&self, s: &Session, times: &(Vec<f32>, f32), p: usize) -> Option<[f32; 3]> {
        let ov = &s.s.overview;
        janus_gpu::phase::harmonic(&times.0, times.1, |t| {
            if s.uploaded[t] { ov.layer(t).map_or(f32::NAN, |l| l[p]) } else { f32::NAN }
        })
    }

    /// The similarity of an overview pixel to the reference.
    pub fn similarity_at(&self, s: &Session, p: usize) -> f32 {
        let ov = &s.s.overview;
        if self.sim.values.len() != ov.t {
            return f32::NAN;
        }
        self.sim.of(|t| ov.layer(t).map_or(f32::NAN, |l| l[p]), |t| self.season.contains(&s.info, t))
    }

    /// The composite of an overview pixel over dates t0..t1 (those in the season), as the shader computes it.
    pub fn composite_at(&self, s: &Session, p: usize, t0: usize, t1: usize) -> f32 {
        reduce(&self.window_values(s, p, t0, t1), self.reducer_code(&s.info))
    }

    /// An overview pixel's valid values of the dates t0..t1 in the season.
    fn window_values(&self, s: &Session, p: usize, t0: usize, t1: usize) -> Vec<f32> {
        let ov = &s.s.overview;
        (t0..=t1)
            .filter(|&t| self.season.contains(&s.info, t) && s.uploaded[t])
            .filter_map(|t| ov.layer(t).map(|l| l[p]))
            .filter(|v| !v.is_nan())
            .collect()
    }

    /// A sample of the values the mode shows: of date `t`, or of every date loaded.
    fn collect_sample(&self, s: &Session, t: Option<usize>, max_n: usize) -> Vec<f32> {
        self.collect_sample_of(self.mode, s, t, max_n, None)
    }

    /// The automatic stretch of `mode` over every date (a map panel's own mode); None without values yet.
    pub fn auto_range_of(&self, mode: Mode, s: &Session) -> Option<(f32, f32)> {
        let mut sample = self.collect_sample_of(mode, s, None, 500_000, None);
        (!sample.is_empty()).then(|| auto_range(mode, &mut sample))
    }

    /// A sample of the values `mode` shows: of date `t`, or of every date loaded; of the overview pixels inside
    /// `win` (x0, y0, x1, y1) or of all of them.
    pub(crate) fn collect_sample_of(
        &self,
        mode: Mode,
        s: &Session,
        t: Option<usize>,
        max_n: usize,
        win: Option<[usize; 4]>,
    ) -> Vec<f32> {
        let ov = &s.s.overview;
        let [x0, y0, x1, y1] = win.unwrap_or([0, 0, ov.w, ov.h]);
        let (x0, y0) = (x0.min(ov.w), y0.min(ov.h));
        let (ww, wh) = (x1.min(ov.w).saturating_sub(x0), y1.min(ov.h).saturating_sub(y0));
        let px = ww * wh;
        if px == 0 {
            return Vec::new();
        }
        // the k-th pixel of the window, as an index of the overview
        let pidx = |k: usize| (y0 + k / ww) * ov.w + x0 + k % ww;
        let mut out = Vec::new();
        let stats = s.stats.as_ref();
        let over_layers = |out: &mut Vec<f32>, get: &dyn Fn(usize, usize) -> f32| {
            let layers: Vec<usize> = match t {
                Some(t) => [t].into_iter().filter(|&t| s.uploaded[t]).collect(),
                None => (0..ov.t).filter(|&i| s.uploaded[i]).collect(),
            };
            if layers.is_empty() {
                return;
            }
            let total = layers.len() * px;
            let step = (total / max_n).max(1);
            let mut i = (step / 2) % px;
            while i < total {
                let v = get(layers[i / px], pidx(i % px));
                if !v.is_nan() {
                    out.push(v);
                }
                i += step;
            }
        };
        let over_pixels = |out: &mut Vec<f32>, get: &dyn Fn(usize) -> f32| {
            let step = (px / max_n).max(1);
            out.extend((0..px).step_by(step).map(|k| get(pidx(k))).filter(|v| !v.is_nan()));
        };
        let layer = |l: usize, p: usize| ov.layer(l).map_or(f32::NAN, |d| d[p]);
        match (mode, stats) {
            (Mode::Value | Mode::Rgb, _) => over_layers(&mut out, &layer),
            (Mode::Anomaly, Some(st)) => over_layers(&mut out, &|l, p| layer(l, p) - st.s0[p][0]),
            (Mode::Mean, Some(st)) if !s.info.power_db() => over_pixels(&mut out, &|p| st.s0[p][0]),
            (Mode::Mean, Some(_)) => {
                // every date read again for each pixel, as a composite: no more pixels than of one
                let step = (px / max_n.min(100_000)).max(1);
                out.extend(
                    (step / 2..px).step_by(step).map(|k| self.power_mean_at(s, pidx(k))).filter(|v| !v.is_nan()),
                );
            }
            (Mode::Std, Some(st)) => over_pixels(&mut out, &|p| st.s0[p][1]),
            (Mode::Slope, Some(st)) => over_pixels(&mut out, &|p| st.s0[p][2]),
            (Mode::Min, Some(st)) => over_pixels(&mut out, &|p| st.s1[p][0]),
            (Mode::Max, Some(st)) => over_pixels(&mut out, &|p| st.s1[p][1]),
            (Mode::Amplitude, Some(st)) => over_pixels(&mut out, &|p| st.s1[p][1] - st.s1[p][0]),
            (Mode::R2, Some(st)) => over_pixels(&mut out, &|p| st.s1[p][2]),
            (Mode::DropDate, Some(st)) => over_pixels(&mut out, &|p| st.s2[p]),
            (Mode::DropMag, Some(st)) => over_pixels(&mut out, &|p| st.s1[p][3]),
            (Mode::Diff, _) => {
                // every date against its reference; a date against itself (all zeros) only counts when it is the
                // date asked for
                let n = s.info.t();
                over_layers(&mut out, &|l, p| match self.diff_ref_date(l, n) {
                    Some(r) if s.uploaded[r] && (r != l || t.is_some()) => layer(l, p) - layer(r, p),
                    _ => f32::NAN,
                });
            }
            (Mode::Similarity, _) => {
                // a few thousand pixels: drawn again as the cursor moves
                let step = (px / max_n.min(6_000)).max(1);
                out.extend(
                    (step / 2..px).step_by(step).map(|p| self.similarity_at(s, pidx(p))).filter(|v| !v.is_nan()),
                );
            }
            (Mode::Phase, _) => {
                // the amplitudes (the stretch's), of some thousand pixels
                let times = self.gpu_times(s);
                let step = (px / max_n.min(20_000)).max(1);
                out.extend(
                    (step / 2..px).step_by(step).filter_map(|p| self.phase_at(s, &times, pidx(p))).map(|h| h[1]),
                );
            }
            (Mode::Composite, _) => {
                let (t0, t1) = self.temporal_window(&s.info, t.unwrap_or(self.t));
                let step = (px / max_n.min(100_000)).max(1);
                let mut p = (step / 2) % px;
                while p < px {
                    let v = self.composite_at(s, pidx(p), t0, t1);
                    if !v.is_nan() {
                        out.push(v);
                    }
                    p += step;
                }
            }
            _ => {}
        }
        out
    }

    /// Recomputes the automatic stretch and the histogram when what they depend on changed. Returns whether the
    /// stretch changed (the map is drawn again).
    pub fn update(&mut self, s: &Session) -> bool {
        if self.mode.needs_stats() && s.stats.is_none() {
            return false;
        }
        // a stack of variables: the values' range of the band shown, the other bands' kept
        let mut changed = false;
        if s.info.stack && self.range_band != Some(self.t) {
            let v = Mode::Value as usize;
            self.band_ranges.resize(s.info.t(), Range::default());
            if let Some(b) = self.range_band.filter(|&b| b < self.band_ranges.len()) {
                self.band_ranges[b] = self.ranges[v];
            }
            self.ranges[v] = self.band_ranges[self.t.min(s.info.t() - 1)];
            self.range_band = Some(self.t);
            changed = true;
        }
        // the composite's numbers change with its options and the season (not with the date: the stretch is kept
        // so the years compare); the statistics' with each computation (a season)
        let comp_key = if self.mode == Mode::Composite {
            (((self.reducer as u64) * 3 + self.window as u64) * 1000 + self.days as u64)
                .wrapping_mul(1000003)
                .wrapping_add(self.season.key())
        } else if self.mode == Mode::Phase {
            // the harmonic is fitted to the season's dates
            self.season.key().wrapping_add(1)
        } else {
            0
        };
        let version = (s.s.overview.layers_done() as u64 * 2 + u64::from(s.stats.is_some()))
            .wrapping_add(s.stats_gen.wrapping_mul(7919))
            .wrapping_add(comp_key.wrapping_mul(104729));
        let time_dep = time_dependent(self.mode);
        // the reference changes the values; a range per date follows the date
        let ref_key = if self.mode == Mode::Diff { (self.diff_ref + 2) as u64 * 7919 } else { 0 };
        let per_date = self.per_date_range || s.info.stack;
        let range_t = (per_date && time_dep).then_some(self.t);
        let rkey = version
            .wrapping_mul(1000003)
            .wrapping_add(range_t.map_or(0, |t| t as u64 + 1) * 8)
            .wrapping_add(u64::from(per_date))
            .wrapping_add(ref_key.wrapping_mul(65536))
            .wrapping_add((self.mode as u64) << 56)
            .wrapping_add(self.stretch.key().wrapping_mul(0x9E37_79B9_7F4A_7C15));
        if self.mode == Mode::Phase && self.phase.mean_key != version {
            // the brightness's range: the values' (Value mode's automatic stretch over every date)
            if let Some(r) = self.auto_range_of(Mode::Value, s) {
                self.phase.mean_range = r;
                self.phase.mean_key = version;
                changed = true;
            }
        }
        let r = &mut self.ranges[self.mode as usize];
        if self.mode == Mode::Similarity && !r.manual {
            // a fixed stretch (the reference follows the cursor: colours that do not jump), by the measure
            let (lo, hi) = self.sim.range();
            let key = rkey.wrapping_add(u64::from(self.sim.shape));
            if r.key != key {
                (r.lo, r.hi, r.key) = (lo, hi, key);
                changed = true;
            }
        } else if !r.manual && r.key != rkey {
            let mut sample = self.collect_sample(s, range_t, 2_000_000);
            if !sample.is_empty() {
                let (lo, hi) = stretch_range(self.mode, self.stretch, &mut sample);
                let r = &mut self.ranges[self.mode as usize];
                (r.lo, r.hi, r.key) = (lo, hi, rkey);
                changed = true;
            }
        }
        let hist_t = time_dep.then_some(if self.mode == Mode::Rgb { self.rgb[0] } else { self.t });
        let (c0, c1) = if self.mode == Mode::Composite { self.temporal_window(&s.info, self.t) } else { (0, 0) };
        let sim_key =
            if self.mode == Mode::Similarity { self.sim.key.wrapping_add(u64::from(self.sim.shape)) } else { 0 };
        let hkey = rkey
            .wrapping_add(sim_key.wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_mul(31)
            .wrapping_add(hist_t.map_or(0, |t| t as u64 + 1))
            .wrapping_add((c0 as u64 * 65537 + c1 as u64).wrapping_mul(31) << 20);
        if hkey != self.hist.key {
            self.hist = Histogram { key: hkey, ..Default::default() };
            let mut sample = self.collect_sample(s, hist_t, 400_000);
            if sample.len() > 10 {
                let n = sample.len();
                let (mut lo, mut hi) = percentiles(&mut sample, 0.005, 0.995);
                let mut bins = 64;
                if self.mode == Mode::DropDate && s.info.t() <= 128 {
                    // one bar per date
                    bins = s.info.t();
                    (lo, hi) = (-0.5, bins as f32 - 0.5);
                }
                let w = f64::from(hi - lo) / bins as f64;
                let mut ys = vec![0.0; bins];
                for &v in &sample {
                    // as the C++ bins them: truncated toward zero
                    let b = ((f64::from(v) - f64::from(lo)) / w).trunc();
                    if b >= 0.0 && (b as usize) < bins {
                        ys[b as usize] += 1.0;
                    }
                }
                self.hist.xs = (0..bins).map(|i| f64::from(lo) + (i as f64 + 0.5) * w).collect();
                self.hist.ys = ys.into_iter().map(|y| 100.0 * y / n as f64).collect();
                self.hist.bar_w = w;
            }
        }
        changed
    }
}

impl crate::app::State {
    /// The active series' stretch of the overview pixels in view, kept as a fixed range of its mode (Auto goes
    /// back). Returns whether a range was set (not without a sample, or in a mode with a fixed one).
    pub fn stretch_to_visible(&mut self) -> bool {
        let Some(r) = crate::mosaic::visible_overview(self) else { return false };
        let Some(s) = self.session.as_ref() else { return false };
        let win = [r[0].floor() as usize, r[1].floor() as usize, r[2].ceil() as usize, r[3].ceil() as usize];
        let d = &self.display;
        let mode = d.mode;
        if mode == Mode::R2 || (mode.needs_stats() && s.stats.is_none()) {
            return false;
        }
        // as the automatic range: every date, or the date's own when the range is per date
        let t = ((d.per_date_range || s.info.stack) && time_dependent(mode)).then_some(d.t);
        let mut sample = d.collect_sample_of(mode, s, t, 2_000_000, Some(win));
        if sample.is_empty() {
            return false;
        }
        let (lo, hi) = stretch_range(mode, d.stretch, &mut sample);
        self.display.ranges[mode as usize] = Range::fixed(lo, hi);
        self.map.dirty = true;
        true
    }
}

#[cfg(test)]
mod stretch_tests {
    use super::*;

    /// the automatic range as it was before the stretch modes
    fn old_auto(mode: Mode, s: &mut [f32]) -> (f32, f32) {
        match mode {
            Mode::Anomaly | Mode::Slope | Mode::Diff => {
                s.iter_mut().for_each(|v| *v = v.abs());
                let (_, hi) = percentiles(s, 0.0, 0.98);
                (-hi, hi)
            }
            _ => percentiles(s, 0.02, 0.98),
        }
    }

    fn sample() -> Vec<f32> {
        (0..1000).map(|i| ((i * 37) % 1000) as f32 / 10.0 - 30.0).collect()
    }

    #[test]
    fn composites_of_a_pixel() {
        let v = [-10.0, -20.0];
        assert_eq!(reduce(&v, 1), -15.0);
        assert!((reduce(&v, POWER_MEAN) - 10.0 * 0.055f32.log10()).abs() < 1e-5);
        assert_eq!((reduce(&v, 0), reduce(&v, 2), reduce(&v, 3), reduce(&v, 4)), (-15.0, -10.0, -20.0, 2.0));
        assert!(reduce(&[], POWER_MEAN).is_nan());
        assert_eq!(reduce(&[], 4), 0.0);
    }

    #[test]
    fn default_stretch_is_the_old_range() {
        for mode in [Mode::Value, Mode::Anomaly, Mode::Slope] {
            let (mut a, mut b) = (sample(), sample());
            assert_eq!(stretch_range(mode, Stretch::default(), &mut a), old_auto(mode, &mut b));
            let mut c = sample();
            assert_eq!(auto_range(mode, &mut c), old_auto(mode, &mut b));
        }
    }

    #[test]
    fn min_max_and_sigma() {
        let mut s = sample();
        assert_eq!(stretch_range(Mode::Value, Stretch::MinMax, &mut s), (-30.0, 69.9));
        let mut s = vec![1.0, 3.0, 5.0, 7.0];
        let (lo, hi) = stretch_range(Mode::Value, Stretch::Sigma(1.0), &mut s);
        let sd = 5.0f32.sqrt();
        assert!((lo - (4.0 - sd)).abs() < 1e-5 && (hi - (4.0 + sd)).abs() < 1e-5);
        let mut s = vec![-4.0, 1.0, 2.0, 3.0];
        assert_eq!(stretch_range(Mode::Anomaly, Stretch::MinMax, &mut s), (-4.0, 4.0));
        // symmetric by the root mean square
        let mut s = vec![-2.0, 2.0, -2.0, 2.0];
        assert_eq!(stretch_range(Mode::Diff, Stretch::Sigma(2.0), &mut s), (-4.0, 4.0));
        // a drop's magnitude starts at 0
        let mut s = vec![1.0, 2.0, 9.0];
        assert_eq!(stretch_range(Mode::DropMag, Stretch::MinMax, &mut s), (0.0, 9.0));
    }

    #[test]
    fn custom_percentiles() {
        let mut s: Vec<f32> = (0..=100).map(|v| v as f32).collect();
        assert_eq!(stretch_range(Mode::Value, Stretch::Percent { lo: 10.0, hi: 90.0 }, &mut s), (10.0, 90.0));
    }

    #[test]
    fn stretch_text_and_key() {
        for s in [Stretch::default(), Stretch::MinMax, Stretch::Sigma(2.5), Stretch::Percent { lo: 0.5, hi: 99.5 }] {
            assert_eq!(Stretch::from_text(&s.to_text()), Some(s));
        }
        assert_eq!(Stretch::from_text("x:1"), None);
        assert_ne!(Stretch::default().key(), Stretch::MinMax.key());
        assert_ne!(Stretch::Sigma(1.0).key(), Stretch::Sigma(2.0).key());
    }

    /// `n` values spread evenly over lo..hi.
    fn uniform(lo: f32, hi: f32, n: usize) -> Vec<f32> {
        (0..n).map(|k| lo + (hi - lo) * k as f32 / (n - 1) as f32).collect()
    }

    #[test]
    fn bands_of_different_scales_get_own_ranges() {
        // the seven bands of a stack of variables
        let ranges =
            [(0.0, 100.0), (0.0, 0.39), (0.0, 0.39), (2001.0, 2025.0), (0.0, 100.0), (0.0, 67.0), (0.0, 100.0)];
        let bands: Vec<Vec<f32>> = ranges.iter().map(|&(a, b)| uniform(a, b, 5000)).collect();
        assert!(bands_need_own_ranges(&bands));
        // two bands, 0-100 and 0-0.4
        assert!(bands_need_own_ranges(&[uniform(0.0, 100.0, 1000), uniform(0.0, 0.4, 1000)]));
    }

    #[test]
    fn a_series_keeps_its_common_range() {
        // an NDVI series with a light variation
        let ndvi: Vec<Vec<f32>> = (0..12)
            .map(|m| {
                let c = 0.5 + 0.1 * (m as f32 / 2.0).sin();
                uniform(c - 0.35, c + 0.35, 2000)
            })
            .collect();
        assert!(!bands_need_own_ranges(&ndvi));
        // a rainfall series with three dry months
        let rain: Vec<Vec<f32>> =
            (0..12).map(|m| if m < 3 { uniform(0.0, 2.0, 2000) } else { uniform(0.0, 300.0, 2000) }).collect();
        assert!(!bands_need_own_ranges(&rain));
        // NDVI of a small field: each date narrow (0.05), the season wide (0.2 to 0.8)
        let field: Vec<Vec<f32>> = (0..12)
            .map(|m| {
                let c = 0.5 + 0.3 * (m as f32 * std::f32::consts::PI / 6.0).sin();
                uniform(c - 0.025, c + 0.025, 2000)
            })
            .collect();
        assert!(!bands_need_own_ranges(&field));
        // temperature (K) of a small area: 2 K a date, 30 K over the year
        let kelvin: Vec<Vec<f32>> = (0..12)
            .map(|m| {
                let c = 285.0 + 15.0 * (m as f32 * std::f32::consts::PI / 6.0).sin();
                uniform(c - 1.0, c + 1.0, 2000)
            })
            .collect();
        assert!(!bands_need_own_ranges(&kelvin));
    }

    #[test]
    fn bands_with_few_values_are_ignored() {
        // the only band with enough values: nothing to compare
        assert!(!bands_need_own_ranges(&[uniform(0.0, 100.0, 1000), uniform(0.0, 0.4, 50)]));
        // the short one does not count, the two others differ
        assert!(bands_need_own_ranges(&[uniform(0.0, 100.0, 1000), uniform(0.0, 0.4, 50), uniform(0.0, 0.4, 1000)]));
        assert!(!bands_need_own_ranges(&[]));
    }
}
