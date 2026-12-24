//! A radar power in decibels seen reduced: each reduced pixel is the mean of its cell of source pixels, taken on the
//! linear power and converted back (10 log10(mean(10^(v / 10))) over the finite values, NaN without any), so that the
//! speckle of one sampled pixel is averaged out. Used by the overview and by the detail tiles of the levels above 0,
//! so that zooming does not switch between smooth and noisy. Other series are sampled (nearest neighbour).

use std::ops::Range;
use std::sync::Mutex;

use janus_cube::{CubeInfo, interleaved_blocks, open_raster};

/// A window of the source: x, y, width, height.
type Window = (usize, usize, usize, usize);

/// Source values read at a time (64 MB of f32), in whole rows of cells.
const STRIP_VALUES: usize = 16 << 20;

/// Samples a cell side read from a file with overviews, at most.
const MAX_SAMPLES: usize = 4;

/// ln(10) / 10: 10^(v / 10) = e^(v * NEPERS_PER_DB).
const NEPERS_PER_DB: f32 = std::f32::consts::LN_10 / 10.0;

/// How a series is averaged when reduced (`of`: the series that are).
#[derive(Clone, Copy, Debug)]
pub struct Averaging {
    /// the files have GDAL overviews: a few samples a cell are read, served from them, rather than every pixel
    overviews: bool,
}

/// The source pixels of cell j of n over a side of s: they cover every source pixel once (n <= s).
fn cell(j: usize, n: usize, s: usize) -> (usize, usize) {
    let a = j * s / n;
    (a, ((j + 1) * s / n).max(a + 1))
}

/// Adds to each column's sum of linear power and count the finite values of a source row in its cell.
fn add(sum: &mut [f64], count: &mut [u32], row: &[f32], cols: &[(usize, usize)]) {
    for ((s, n), &(a, b)) in sum.iter_mut().zip(count).zip(cols) {
        for &v in &row[a..b] {
            if v.is_finite() {
                *s += f64::from((v * NEPERS_PER_DB).exp());
                *n += 1;
            }
        }
    }
}

fn finish(sum: &[f64], count: &[u32], out: &mut [f32]) {
    for ((o, &s), &n) in out.iter_mut().zip(sum).zip(count) {
        *o = if n == 0 { f32::NAN } else { (10.0 * (s / f64::from(n)).log10()) as f32 };
    }
}

impl Averaging {
    /// A series that is a radar power in decibels, read from local files (a remote one would be downloaded whole)
    /// that are not pixel-interleaved ones read block by block. Opens the first date's file.
    pub fn of(info: &CubeInfo) -> Option<Averaging> {
        if !info.power_db() || info.remote || info.network_sources || interleaved_blocks(info).is_some() {
            return None;
        }
        let l = info.layers.first()?;
        let overviews = open_raster(&l.path).ok().is_some_and(|ds| {
            ds.rasterband(l.band.max(1) as usize).ok().is_some_and(|b| b.overview_count().unwrap_or(0) > 0)
        });
        Some(Averaging { overviews })
    }

    /// Output rows `rows` of the window `win` reduced to `size` pixels, into `out` (size.0 * rows.len()). `read`
    /// reads a source window resampled to a size (CubeReader or FullResCache::read_window); false if it fails.
    pub fn read(
        &self,
        (x, y, w, h): Window,
        (ow, oh): (usize, usize),
        rows: Range<usize>,
        out: &mut [f32],
        mut read: impl FnMut(Window, &mut [f32], (usize, usize)) -> bool,
    ) -> bool {
        // samples a cell side; None: every source pixel
        let samples = self.overviews.then(|| {
            let factor = (w as f64 / ow as f64).max(h as f64 / oh as f64);
            (factor.ceil() as usize).clamp(1, MAX_SAMPLES)
        });
        let cols: Vec<(usize, usize)> =
            (0..ow).map(|i| samples.map_or_else(|| cell(i, ow, w), |k| (i * k, (i + 1) * k))).collect();
        // values read for a row of cells
        let row_values = samples.map_or_else(|| w * h.div_ceil(oh), |k| ow * k * k);
        let per = (STRIP_VALUES / row_values.max(1)).max(1);
        let (mut buf, mut sum, mut count) = (Vec::new(), vec![0f64; ow], vec![0u32; ow]);
        let mut j0 = rows.start;
        while j0 < rows.end {
            let j1 = (j0 + per).min(rows.end);
            let (a, b) = (cell(j0, oh, h).0, cell(j1 - 1, oh, h).1);
            let size = samples.map_or((w, b - a), |k| (ow * k, (j1 - j0) * k));
            buf.resize(size.0 * size.1, 0.0);
            if !read((x, y + a, w, b - a), &mut buf, size) {
                return false;
            }
            for j in j0..j1 {
                let lines = samples.map_or_else(
                    || {
                        let (ya, yb) = cell(j, oh, h);
                        ya - a..yb - a
                    },
                    |k| (j - j0) * k..(j - j0 + 1) * k,
                );
                sum.fill(0.0);
                count.fill(0);
                for l in lines {
                    add(&mut sum, &mut count, &buf[l * size.0..(l + 1) * size.0], &cols);
                }
                finish(&sum, &count, &mut out[(j - rows.start) * ow..(j - rows.start + 1) * ow]);
            }
            j0 = j1;
        }
        true
    }
}

/// Cell means filled from whole-width bands of source rows, in any order and by several threads (a cell may straddle
/// two bands): every source pixel enters.
pub(crate) struct BandMeans {
    /// source and output sizes
    source: (usize, usize),
    size: (usize, usize),
    cols: Vec<(usize, usize)>,
    /// each output pixel's sum of linear power and count
    totals: Mutex<(Vec<f64>, Vec<u32>)>,
}

impl BandMeans {
    pub(crate) fn new(source: (usize, usize), size: (usize, usize)) -> Self {
        BandMeans {
            source,
            size,
            cols: (0..size.0).map(|i| cell(i, size.0, source.0)).collect(),
            totals: Mutex::new((vec![0.0; size.0 * size.1], vec![0; size.0 * size.1])),
        }
    }

    /// The source rows from y0, as wide as the source.
    pub(crate) fn add(&self, y0: usize, band: &[f32]) {
        let ((w, h), (ow, oh)) = (self.source, self.size);
        let end = y0 + band.len() / w;
        // the first output row whose cell reaches y0
        let mut j = y0 * oh / h;
        while j < oh && cell(j, oh, h).1 <= y0 {
            j += 1;
        }
        let (mut sum, mut count) = (vec![0f64; ow], vec![0u32; ow]);
        while j < oh && cell(j, oh, h).0 < end {
            let (a, b) = cell(j, oh, h);
            sum.fill(0.0);
            count.fill(0);
            for y in a.max(y0)..b.min(end) {
                add(&mut sum, &mut count, &band[(y - y0) * w..(y - y0 + 1) * w], &self.cols);
            }
            let mut totals = self.totals.lock().unwrap();
            for i in 0..ow {
                totals.0[j * ow + i] += sum[i];
                totals.1[j * ow + i] += count[i];
            }
            j += 1;
        }
    }

    pub(crate) fn finish(&self, out: &mut [f32]) {
        let totals = self.totals.lock().unwrap();
        finish(&totals.0, &totals.1, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cells_cover_every_pixel_once() {
        for (n, s) in [(1, 1), (3, 10), (233, 700), (700, 700), (7, 8)] {
            let mut next = 0;
            for j in 0..n {
                let (a, b) = cell(j, n, s);
                assert!(a == next && b > a, "{n} over {s}: cell {j} is {a}..{b}");
                next = b;
            }
            assert_eq!(next, s);
        }
    }
}
