//! The elevation of Analysis > Terrain (a child of terrain_view.rs), on the grid of the series' overview: a file of
//! the user's, or the Copernicus DEM (janus_zeit::dem, cached under the data folder), with its slope and aspect
//! (Horn's, as the topographic correction). Read in a thread of its own; nothing is downloaded unless asked.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::{Arc, Mutex};

use janus_zeit::dem;
use janus_zeit::warp::Grid;

/// Threads of GDAL's warp and of the slope.
const THREADS: usize = 4;
/// GLO-90 rather than GLO-30 where a pixel of the grid is this large on the ground (metres), or the area this large
/// (square degrees): the detail would not be seen, and the download would be large.
const COARSE_PIXEL: f64 = 75.0;
const LARGE_AREA: f64 = 4.0;

/// Where the elevation comes from.
#[derive(Clone, Debug, PartialEq)]
pub enum Source {
    File(PathBuf),
    /// GLO-30, or GLO-90 where the scene is too large for it
    Copernicus,
    Glo90,
}

/// The elevation on the grid.
pub struct Dem {
    pub w: usize,
    pub h: usize,
    /// metres, NaN where the source has none
    pub elevation: Vec<f32>,
    /// the same scaled to 0 (the lowest) .. 1 (the highest), the missing ones at 0
    pub z: Vec<f32>,
    /// degrees
    pub slope: Vec<f32>,
    pub aspect: Vec<f32>,
    pub min: f32,
    pub max: f32,
    /// what it is, as the tab says it; the licence's notice and why GLO-90
    pub what: String,
    pub notice: Option<(String, String)>,
    pub swapped: Option<String>,
    /// for the tab's keys
    pub id: u64,
}

/// The image's grid, and the ground's metres east and north of a column and of a row of it.
#[derive(Clone)]
pub struct Place {
    pub grid: Grid,
    /// [[east per column, east per row], [north per column, north per row]]
    pub jacobian: [[f64; 2]; 2],
}

impl Place {
    /// The ground's width and height of the grid, metres.
    pub fn ground(&self) -> [f64; 2] {
        let j = &self.jacobian;
        [j[0][0].hypot(j[1][0]) * self.grid.w as f64, j[0][1].hypot(j[1][1]) * self.grid.h as f64]
    }

    /// The grid of the overview of an image of `size` pixels with `gt` and `wkt`, `w` x `h` of it.
    pub fn new(wkt: &str, gt: [f64; 6], size: [usize; 2], [w, h]: [usize; 2]) -> Option<Place> {
        let sr = gdal::spatial_ref::SpatialRef::from_wkt(wkt).ok()?;
        let (kx, ky) = (size[0] as f64 / w.max(1) as f64, size[1] as f64 / h.max(1) as f64);
        let gt = [gt[0], gt[1] * kx, gt[2] * ky, gt[3], gt[4] * kx, gt[5] * ky];
        let metres = if sr.is_geographic() {
            let latitude = gt[3] + gt[4] * w as f64 / 2.0 + gt[5] * h as f64 / 2.0;
            [111_320.0 * latitude.to_radians().cos().abs().max(0.01), 110_574.0]
        } else {
            let unit = sr.linear_units();
            let unit = if unit.is_finite() && unit > 0.0 { unit } else { 1.0 };
            [unit, unit]
        };
        let jacobian = [[gt[1] * metres[0], gt[2] * metres[0]], [gt[4] * metres[1], gt[5] * metres[1]]];
        (jacobian[0][0].hypot(jacobian[1][0]) > 0.0 && jacobian[0][1].hypot(jacobian[1][1]) > 0.0)
            .then(|| Place { grid: Grid { wkt: wkt.to_string(), gt, w, h }, jacobian })
    }
}

/// Slope and aspect (degrees, clockwise from north, downslope) on the ground of heights in metres on the grid.
pub fn slope_aspect(elevation: &[f32], w: usize, h: usize, jacobian: [[f64; 2]; 2]) -> (Vec<f32>, Vec<f32>) {
    // Horn's by pixel (a column and a row of 1), then onto the ground through the grid's axes
    let (mut slope, mut aspect) = janus_zeit::topocorr::slope_aspect(elevation, h, w, 1.0, 1.0, THREADS as i32);
    let [[a, b], [c, d]] = jacobian;
    let det = a * d - b * c;
    for (s, asp) in slope.iter_mut().zip(&mut aspect) {
        if !s.is_finite() || det == 0.0 {
            (*s, *asp) = (f32::NAN, f32::NAN);
            continue;
        }
        let tan = f64::from(*s).tan();
        let (col, row) = (-tan * f64::from(*asp).sin(), -tan * f64::from(*asp).cos());
        // [col, row] = jacobian transposed times [east, north]
        let (east, north) = ((d * col - c * row) / det, (a * row - b * col) / det);
        *s = east.hypot(north).atan().to_degrees() as f32;
        *asp = if tan == 0.0 { 0.0 } else { (-east).atan2(-north).to_degrees().rem_euclid(360.0) as f32 };
    }
    (slope, aspect)
}

/// The DEM's numbers from its heights (NaN where none).
pub fn finish(
    elevation: Vec<f32>,
    place: &Place,
    what: String,
    notice: Option<(String, String)>,
    swapped: Option<String>,
) -> Result<Dem, String> {
    let (w, h) = (place.grid.w, place.grid.h);
    let (min, max) =
        elevation.iter().filter(|v| v.is_finite()).fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
    if min > max {
        return Err("the elevation model has no value over this image".into());
    }
    let span = (max - min).max(1e-6);
    let z = elevation.iter().map(|&v| if v.is_finite() { (v - min) / span } else { 0.0 }).collect();
    let (slope, aspect) = slope_aspect(&elevation, w, h, place.jacobian);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    Ok(Dem { w, h, elevation, z, slope, aspect, min, max, what, notice, swapped, id })
}

/// The DEM of `source` on the grid: `progress` what is being done.
fn load(
    source: &Source,
    place: &Place,
    cache: &Path,
    progress: &(dyn Fn(&str) + Sync),
    cancel: &AtomicBool,
) -> Result<Dem, String> {
    let grid = &place.grid;
    let (file, what, notice, swapped) = match source {
        Source::File(path) => {
            if !path.is_file() {
                return Err(format!("the file {} does not exist", path.display()));
            }
            let name = path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
            (path.clone(), name, None, None)
        }
        Source::Copernicus | Source::Glo90 => {
            let b = dem::lon_lat_box(grid)?;
            let area = (b[2] - b[0]) * (b[3] - b[1]);
            let ground = place.ground();
            let pixel = (ground[0] / grid.w as f64).max(ground[1] / grid.h as f64);
            let swapped = (*source == Source::Copernicus && (pixel >= COARSE_PIXEL || area > LARGE_AREA)).then(|| {
                if pixel >= COARSE_PIXEL {
                    format!("GLO-90 rather than GLO-30: a pixel of the image is {pixel:.0} m on the ground")
                } else {
                    format!("GLO-90 rather than GLO-30: the area is large ({area:.1} square degrees)")
                }
            });
            let collection = if *source == Source::Glo90 || swapped.is_some() { dem::GLO90 } else { dem::GLO30 };
            let step = |_: f64, m: &str| progress(m);
            let file = dem::copernicus(collection, grid, cache, "bilinear", THREADS, &step, cancel)?;
            let what = format!("Copernicus DEM {}", if collection == dem::GLO90 { "GLO-90" } else { "GLO-30" });
            (file, what, Some((dem::notice(collection), dem::liability(collection))), swapped)
        }
    };
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled".into());
    }
    progress("putting the elevation on the image's grid");
    let elevation = dem::on_grid(&file, grid, "bilinear", THREADS)?;
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled".into());
    }
    progress("slope and aspect");
    finish(elevation, place, what, notice, swapped)
}

/// A DEM being read.
pub struct Job {
    pub progress: Arc<Mutex<String>>,
    cancel: Arc<AtomicBool>,
    rx: Receiver<Result<Dem, String>>,
}

impl Job {
    pub fn start(source: Source, place: Place, cache: PathBuf, ctx: &egui::Context) -> Job {
        let progress = Arc::new(Mutex::new("reading the elevation model".to_string()));
        let cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = std::sync::mpsc::channel();
        let (said, stop, ctx) = (progress.clone(), cancel.clone(), ctx.clone());
        janus_gdal::thread::Builder::new()
            .name("terrain elevation".into())
            .spawn(move || {
                let report = |m: &str| {
                    *said.lock().unwrap_or_else(|e| e.into_inner()) = m.to_string();
                    ctx.request_repaint();
                };
                let _ = tx.send(load(&source, &place, &cache, &report, &stop));
                ctx.request_repaint();
            })
            .expect("thread");
        Job { progress, cancel, rx }
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    /// The result, once there.
    pub fn poll(&self) -> Option<Result<Dem, String>> {
        match self.rx.try_recv() {
            Ok(r) => Some(r),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => Some(Err("the reading of the elevation model stopped".into())),
        }
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        self.cancel();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plane of 20 m a column eastwards and 10 m a row southwards on pixels of 30 m (x) by 20 m (y).
    #[test]
    fn slope_and_aspect_of_a_known_plane() {
        let (w, h) = (9usize, 7usize);
        let z: Vec<f32> = (0..w * h).map(|i| (20 * (i % w) + 10 * (i / w)) as f32).collect();
        let (slope, aspect) = slope_aspect(&z, w, h, [[30.0, 0.0], [0.0, -20.0]]);
        // dz/de = 20/30, dz/dn = -10/20
        let (ge, gn) = (20.0 / 30.0f64, -0.5f64);
        let want = ge.hypot(gn).atan().to_degrees();
        let facing = (-ge).atan2(-gn).to_degrees().rem_euclid(360.0);
        let p = 3 * w + 4;
        assert!((f64::from(slope[p]) - want).abs() < 1e-3, "{} {want}", slope[p]);
        assert!((f64::from(aspect[p]) - facing).abs() < 1e-3, "{} {facing}", aspect[p]);
        // rising eastwards and southwards it faces the northwest
        assert!((270.0..360.0).contains(&facing), "{facing}");
        // an image turned a quarter: columns run north, rows east
        let (_, turned) = slope_aspect(&z, w, h, [[0.0, 20.0], [30.0, 0.0]]);
        let (ge, gn) = (0.5f64, 20.0 / 30.0);
        assert!((f64::from(turned[p]) - (-ge).atan2(-gn).to_degrees().rem_euclid(360.0)).abs() < 1e-3);
        // flat ground
        let (slope, aspect) = slope_aspect(&vec![5.0; w * h], w, h, [[30.0, 0.0], [0.0, -30.0]]);
        assert_eq!((slope[p], aspect[p]), (0.0, 0.0));
    }

    #[test]
    fn the_place_is_the_overviews_grid_in_metres() {
        let wkt = gdal::spatial_ref::SpatialRef::from_epsg(32723).unwrap().to_wkt().unwrap();
        let p = Place::new(&wkt, [500_000.0, 30.0, 0.0, 7_500_000.0, 0.0, -30.0], [200, 100], [100, 50]).unwrap();
        assert_eq!(p.grid.gt[1], 60.0);
        assert_eq!(p.ground(), [6000.0, 3000.0]);
        let wkt = gdal::spatial_ref::SpatialRef::from_epsg(4326).unwrap().to_wkt().unwrap();
        let p = Place::new(&wkt, [-46.0, 0.001, 0.0, -60.0, 0.0, -0.001], [100, 100], [100, 100]).unwrap();
        // a degree of longitude at 60 degrees is half as long
        assert!((p.ground()[0] / p.ground()[1] - 0.5).abs() < 0.02, "{:?}", p.ground());
    }
}
