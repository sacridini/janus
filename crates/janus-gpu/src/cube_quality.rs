//! How much of the 3D cube (cube3d.rs) is drawn at once, so that it never stutters on a slow GPU: a smoothed
//! estimate of what a ray costs on this one (from timed submissions), from it the size of the picture while the
//! camera moves, the bands the still picture is refined in and the slabs the bricks are made in. No wgpu or egui
//! here.

/// What one submission should stay within, ms.
pub const BUDGET_MS: f64 = 12.0;

/// A submission quicker than this says nothing of the GPU being slow: most of it may be the time every
/// submission takes, whatever its size.
const QUICK_MS: f64 = BUDGET_MS / 4.0;

/// The share of each side of the panel the moving picture is drawn at, smallest first.
pub const SCALES: [f32; 5] = [0.25, 0.375, 0.5, 0.75, 1.0];

/// The kinds of picture with a cost of their own: Values, Gaps or filtered values, with or without bricks, and the
/// curtain (far cheaper than any block: it says nothing of theirs).
pub const VIEWS: usize = 7;
pub const CURTAIN: usize = 6;

/// A band of the still picture is at least this share of its height: the time every submission takes whatever its
/// size must not drive the bands down to single rows.
const LEAST_BAND: u32 = 128;

/// The voxels of the first slab of bricks, and the fewest and most of any.
const FIRST_SLAB: f64 = 8e6;
const SLABS: [f64; 2] = [1e6, 64e6];

/// The index of a view among the costs.
pub fn view(gaps: bool, filtered: bool, bricks: bool) -> usize {
    let what = if gaps { 1 } else { 2 * usize::from(filtered) };
    what * 2 + usize::from(bricks)
}

/// The estimates and what was decided from them.
#[derive(Clone, Debug)]
pub struct Quality {
    /// ms a million of rays, by view (None: none timed yet)
    cost: [Option<f64>; VIEWS],
    /// the moving picture's scale, an index of SCALES
    scale: usize,
    slab: f64,
}

impl Default for Quality {
    fn default() -> Self {
        // half the size until something is timed: a still picture follows at once on a fast GPU
        Quality { cost: [None; VIEWS], scale: 2, slab: FIRST_SLAB }
    }
}

impl Quality {
    /// A submission of `rays` rays of `view` took `ms`.
    pub fn observe(&mut self, view: usize, rays: f64, ms: f64) {
        if rays <= 0.0 || !ms.is_finite() || ms <= 0.0 {
            return;
        }
        let sample = ms / (rays / 1e6);
        let cost = &mut self.cost[view];
        *cost = Some(match *cost {
            None => sample,
            // a quick one only tells that rays cost no more than this
            Some(c) if ms < QUICK_MS => c.min(sample),
            // quicker to learn that the GPU is slow than that it is fast
            Some(c) => c + (sample - c) * if sample > 1.5 * c { 0.6 } else { 0.3 },
        });
    }

    /// ms a million of rays of `view`; of the dearest view of the block while it has none.
    pub fn estimate(&self, view: usize) -> Option<f64> {
        self.cost[view].or_else(|| self.cost[..CURTAIN].iter().flatten().copied().reduce(f64::max))
    }

    /// ms that `rays` rays of `view` should take.
    pub fn predict(&self, view: usize, rays: f64) -> Option<f64> {
        self.estimate(view).map(|c| c * rays / 1e6)
    }

    /// The scale of the next moving picture of a panel of `pixels` pixels. Down as far as the budget asks, up one
    /// step at a time and only with room to spare, so that it does not go back and forth.
    pub fn moving_scale(&mut self, view: usize, pixels: f64) -> f32 {
        if let Some(c) = self.estimate(view) {
            let ms = |i: usize| c * pixels * f64::from(SCALES[i]).powi(2) / 1e6;
            if ms(self.scale) > 1.25 * BUDGET_MS {
                while self.scale > 0 && ms(self.scale) > BUDGET_MS {
                    self.scale -= 1;
                }
            } else if self.scale + 1 < SCALES.len() && ms(self.scale + 1) < 0.8 * BUDGET_MS {
                self.scale += 1;
            }
        }
        SCALES[self.scale]
    }

    /// The scale of the last moving picture.
    pub fn scale(&self) -> f32 {
        SCALES[self.scale]
    }

    /// The rows of the next band of a still picture of `height` rows of `rays_a_row` rays, `left` of them to go;
    /// `last`: the band before it (its rows and its ms). The rows of the box cost more than those of the background
    /// above it: the dearer of the estimate and the last band, and never more than twice the rows before; twice
    /// them after a quick band.
    pub fn band_rows(&self, view: usize, [rays_a_row, height]: [u32; 2], left: u32, last: Option<(u32, f64)>) -> u32 {
        let row = f64::from(rays_a_row) / 1e6;
        let rows = match last {
            Some((rows, ms)) if ms < QUICK_MS => rows.saturating_mul(2),
            _ => {
                let measured = last.map_or(0.0, |(rows, ms)| ms / (row * f64::from(rows.max(1))));
                let cost = self.estimate(view).unwrap_or(1000.0).max(measured);
                let fits = BUDGET_MS / (cost * row).max(1e-9);
                (fits.min(f64::from(u32::MAX)) as u32).min(last.map_or(left, |l| l.0.saturating_mul(2)))
            }
        };
        rows.max(height.div_ceil(LEAST_BAND).max(4)).min(left)
    }

    /// The voxels of the next slab of bricks.
    pub fn slab_voxels(&self) -> u64 {
        self.slab as u64
    }

    /// A slab of `voxels` took `ms`: the next sized for twice the budget (no picture waits for it).
    pub fn slab_done(&mut self, voxels: u64, ms: f64) {
        if voxels == 0 || !ms.is_finite() || ms <= 0.0 {
            return;
        }
        let v = voxels as f64;
        self.slab = (v * 2.0 * BUDGET_MS / ms).clamp(self.slab / 2.0, self.slab * 2.0).clamp(SLABS[0], SLABS[1]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PANEL: [u32; 2] = [1920, 1080];

    #[test]
    fn a_curtain_says_nothing_of_the_block() {
        let mut q = Quality::default();
        q.observe(CURTAIN, 4e6, 4.0);
        assert_eq!((q.estimate(CURTAIN), q.estimate(view(false, false, true))), (Some(1.0), None));
        // the block's dearest stands for a curtain not timed yet
        let mut q = Quality::default();
        q.observe(view(false, false, true), 1e6, 10.0);
        assert_eq!(q.estimate(CURTAIN), Some(10.0));
    }

    /// Moving pictures of a GPU of `cost` ms a million of rays (more or less 15 %): the scales, in order.
    fn moving(q: &mut Quality, cost: f64, frames: usize) -> Vec<f32> {
        let pixels = f64::from(PANEL[0] * PANEL[1]);
        (0..frames)
            .map(|i| {
                let s = q.moving_scale(0, pixels);
                let rays = pixels * f64::from(s).powi(2);
                let noise = 1.0 + 0.15 * ((i * 7 % 5) as f64 - 2.0) / 2.0;
                q.observe(0, rays, cost * rays / 1e6 * noise);
                s
            })
            .collect()
    }

    /// A still picture in bands, on a GPU whose rows cost as given: the ms of each band.
    fn still(q: &Quality, cost_of_row: impl Fn(u32) -> f64) -> Vec<f64> {
        let rays = PANEL[0] * 4;
        let rays_a_row = f64::from(rays);
        let (mut row, mut last, mut bands) = (0, None, Vec::new());
        while row < PANEL[1] {
            let n = q.band_rows(0, [rays, PANEL[1]], PANEL[1] - row, last);
            let ms: f64 = (row..row + n).map(|y| cost_of_row(y) * rays_a_row / 1e6).sum();
            last = Some((n, ms));
            bands.push(ms);
            row += n;
        }
        bands
    }

    #[test]
    fn a_fast_card_draws_at_full_size() {
        let mut q = Quality::default();
        let scales = moving(&mut q, 2.0, 40);
        assert!(scales[3..].iter().all(|&s| s == 1.0), "{scales:?}");
        // 1920 x 1080 still at 2 ms a million of rays: 17 ms, two bands
        let bands = still(&q, |_| 2.0);
        assert!(bands.len() <= 2, "{bands:?}");
    }

    #[test]
    fn a_slow_card_draws_small_and_in_short_pieces() {
        let mut q = Quality::default();
        let scales = moving(&mut q, 80.0, 60);
        assert!(scales[3..].iter().all(|&s| s == SCALES[0]), "{scales:?}");
        // the top third is background
        let bands = still(&q, |y| if y < 360 { 20.0 } else { 100.0 });
        assert!(bands.len() > 40, "{}", bands.len());
        assert!(bands.iter().all(|&ms| ms < 2.5 * BUDGET_MS), "{bands:?}");
        // a GPU beyond help: still a bounded number of bands
        let bands = still(&q, |_| 5000.0);
        assert!(bands.len() <= LEAST_BAND as usize + 1, "{}", bands.len());
    }

    #[test]
    fn the_scale_does_not_flicker() {
        // a cost that puts a step right at the budget
        for cost in [4.0, 5.8, 10.0, 23.0, 40.0] {
            let mut q = Quality::default();
            let scales = moving(&mut q, cost, 100);
            let changes = scales[10..].windows(2).filter(|w| w[0] != w[1]).count();
            assert_eq!(changes, 0, "{cost}: {scales:?}");
        }
    }

    #[test]
    fn a_small_panel_is_not_taken_for_a_slow_card() {
        // every submission takes 1.7 ms besides its rays, and the first one waited behind the dates' uploads
        let (mut q, pixels) = (Quality::default(), 712.0 * 210.0);
        let ms = |rays: f64| 1.7 + 2.0 * rays / 1e6;
        q.observe(0, pixels / 4.0, 150.0);
        let mut scale = 0.0;
        for _ in 0..20 {
            scale = q.moving_scale(0, pixels);
            let rays = pixels * f64::from(scale).powi(2);
            q.observe(0, rays, ms(rays));
        }
        assert_eq!(scale, 1.0);
        let (mut row, mut last, mut pieces) = (0, None, 0);
        while row < 210 {
            let n = q.band_rows(0, [712 * 4, 210], 210 - row, last);
            last = Some((n, ms(f64::from(n) * 712.0 * 4.0)));
            (row, pieces) = (row + n, pieces + 1);
        }
        assert!(pieces <= 3, "{pieces}");
    }

    #[test]
    fn slabs_follow_the_budget() {
        let mut q = Quality::default();
        // 100 ms a million of voxels: down to the least
        for _ in 0..8 {
            let v = q.slab_voxels();
            q.slab_done(v, v as f64 / 1e6 * 100.0);
        }
        assert_eq!(q.slab_voxels(), 1_000_000);
        for _ in 0..8 {
            let v = q.slab_voxels();
            q.slab_done(v, v as f64 / 1e6 * 0.01);
        }
        assert_eq!(q.slab_voxels(), 64_000_000);
    }
}
