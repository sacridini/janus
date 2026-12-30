//! A model applied to a window of a series, as a Zeit run: bands of rows read from the cube (the next one while the
//! model classifies this one), each pixel's gaps filled and its values scaled as for the training, the pixels
//! classified in batches on the model's device. The outputs: the class map (Byte, 0 without a class, the classes'
//! colours and names in the file), the probability of the class given, and the uncertainty (the entropy of the
//! probabilities over that of K equal ones: 0 sure, 1 every class alike). The class map can then be post-processed
//! (post.rs: sits' smoothing of the probabilities, a minimum mapping unit); the uncertainty stays the model's. With
//! its samples kept (aoa.rs), the model's area of applicability: each pixel's dissimilarity index to them and whether
//! it is within the threshold (1), or not (0).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use gdal::raster::{Buffer, ColorEntry, ColorTable, RasterCreationOptions};
use gdal::{Dataset, DriverManager};
use janus_cube::CubeInfo;
use serde_json::{Value, json};

use crate::data::{InputBand, Series, fill_gaps, read_window};
use crate::model::{Arch, Model};
use crate::post::{self, PostProcess};

/// A run's window (x0, y0, x1, y1 in the series' pixels) and where its maps go.
#[derive(Clone, Debug, Default)]
pub struct ApplySpec {
    pub window: [usize; 4],
    pub output_dir: String,
    /// the files' stem (e.g. "tempcnn")
    pub stem: String,
    /// pixels a batch (0: by the model's size)
    pub batch: usize,
    /// the class map's post-processing
    pub post: PostProcess,
    /// also the area of applicability (the dissimilarity index and the AOA), if the model kept its samples
    pub aoa: bool,
    /// and the local point density (how many samples are as near as the threshold: slower)
    pub lpd: bool,
}

/// The maps written (their descriptions as a Zeit run's outputs) and the window.
pub struct Applied {
    pub outputs: Vec<Value>,
    pub window: [usize; 4],
    pub classified: usize,
}

/// The AOA map's nodata (0 is outside).
const AOA_NODATA: u8 = 255;

/// The area of applicability's maps of a window: the DI, the AOA, the LPD (if asked) and the accuracy to expect
/// (if the model has an error profile).
struct AoaMaps {
    td: zeit_core::aoa::TrainDi,
    threshold: f64,
    profile: Option<crate::aoa::Profile>,
    w: usize,
    di: Dataset,
    aoa: Dataset,
    lpd: Option<Dataset>,
    accuracy: Option<Dataset>,
    paths: Vec<(&'static str, PathBuf)>,
}

impl AoaMaps {
    /// None when not asked; an error when asked of a model that kept no samples.
    fn new(
        spec: &ApplySpec,
        model: &Model,
        info: &Arc<CubeInfo>,
        path: &dyn Fn(&str) -> PathBuf,
    ) -> Result<Option<AoaMaps>, String> {
        if !spec.aoa {
            return Ok(None);
        }
        let a = match (&model.header.applicability, &model.header.arch) {
            (Some(a), Arch::TempCnn(_) | Arch::LTae(_) | Arch::RandomForest(_)) => a,
            _ => return Err("the model kept no samples for its area of applicability".into()),
        };
        let [x0, y0, x1, y1] = spec.window;
        let (w, h) = (x1 - x0, y1 - y0);
        let di = create(&path("di"), w, h, None, info, spec.window)?;
        let mut aoa = create(&path("aoa"), w, h, Some(AOA_NODATA), info, spec.window)?;
        describe(&mut aoa, &[("outside the AOA", [215, 48, 39]), ("inside the AOA", [69, 117, 180])], 255)?;
        let lpd = spec.lpd.then(|| create(&path("lpd"), w, h, None, info, spec.window)).transpose()?;
        let accuracy =
            a.profile.as_ref().map(|_| create(&path("accuracy"), w, h, None, info, spec.window)).transpose()?;
        let mut paths = vec![("di", path("di")), ("aoa", path("aoa"))];
        if lpd.is_some() {
            paths.push(("lpd", path("lpd")));
        }
        if accuracy.is_some() {
            paths.push(("accuracy", path("accuracy")));
        }
        Ok(Some(AoaMaps {
            td: a.train_di()?,
            threshold: a.threshold,
            profile: a.profile.clone(),
            w,
            di,
            aoa,
            lpd,
            accuracy,
            paths,
        }))
    }

    /// The rows from `r` (hh of them): the pixels `idx` of the band, their inputs `sel`.
    fn write(&mut self, r: usize, hh: usize, idx: &[usize], sel: &Series) -> Result<(), String> {
        let (w, n) = (self.w, self.w * hh);
        let (d, l) = crate::aoa::di_lpd(&sel.values, sel.n, &self.td, self.lpd.is_some(), -1);
        let (mut di, mut inside) = (vec![f32::NAN; n], vec![AOA_NODATA; n]);
        let mut lpd = vec![f32::NAN; if self.lpd.is_some() { n } else { 0 }];
        for (j, &i) in idx.iter().enumerate() {
            if d[j].is_finite() {
                di[i] = d[j] as f32;
                inside[i] = (d[j] <= self.threshold) as u8;
                if !lpd.is_empty() {
                    lpd[i] = l[j] as f32;
                }
            }
        }
        // the accuracy to expect, inside the AOA
        let accuracy = self.profile.as_ref().map(|p| {
            let mut a = vec![f32::NAN; n];
            let at = p.at(&d);
            for (j, &i) in idx.iter().enumerate() {
                if d[j].is_finite() && d[j] <= self.threshold {
                    a[i] = at[j] as f32;
                }
            }
            a
        });
        let put = |ds: &mut Dataset, data: Vec<f32>| -> Result<(), String> {
            ds.rasterband(1)
                .map_err(|e| e.to_string())?
                .write((0, r as isize), (w, hh), &mut Buffer::new((w, hh), data))
                .map_err(|e| e.to_string())
        };
        put(&mut self.di, di)?;
        self.aoa
            .rasterband(1)
            .map_err(|e| e.to_string())?
            .write((0, r as isize), (w, hh), &mut Buffer::new((w, hh), inside))
            .map_err(|e| e.to_string())?;
        if let Some(ds) = &mut self.lpd {
            put(ds, lpd)?;
        }
        if let (Some(ds), Some(a)) = (&mut self.accuracy, accuracy) {
            put(ds, a)?;
        }
        Ok(())
    }

    /// The maps' descriptions (as a Zeit run's outputs); the files closed.
    fn outputs(self) -> Vec<Value> {
        let threshold = self.threshold;
        let paths = self.paths;
        drop((self.di, self.aoa, self.lpd, self.accuracy));
        let mut out = vec![];
        for (id, p) in paths {
            let p = p.to_string_lossy().into_owned();
            out.push(match id {
                "di" => json!({"id": "di", "name": format!("Dissimilarity index (AOA threshold {threshold:.3})"),
                               "unit": "DI", "colormap": "Hot", "path": p}),
                "aoa" => json!({"id": "aoa", "name": "Area of applicability", "unit": "class",
                                "classes": ["outside the AOA", "inside the AOA"],
                                "class_colors": [[215, 48, 39], [69, 117, 180]], "path": p}),
                "lpd" => json!({"id": "lpd", "name": "Local point density (samples as near as the threshold)",
                                "unit": "samples", "colormap": "Viridis", "path": p}),
                _ => json!({"id": "accuracy", "name": "Expected accuracy (error profile, inside the AOA)",
                            "unit": "accuracy", "colormap": "Spectral", "path": p}),
            });
        }
        out
    }
}

/// Maps the model's area of applicability over the window, without classifying it: the DI, the AOA, the LPD (if
/// asked), the accuracy to expect (if the model has an error profile).
pub fn map_aoa(
    spec: &ApplySpec,
    info: &Arc<CubeInfo>,
    model: &Model,
    progress: &(dyn Fn(f64, &str) + Sync),
    cancel: &AtomicBool,
) -> Result<Applied, String> {
    let inputs = model.inputs_in(info)?;
    let [x0, y0, x1, y1] = spec.window;
    let (w, h) = (x1 - x0, y1 - y0);
    let dir = PathBuf::from(&spec.output_dir);
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let path = |id: &str| dir.join(format!("{}_{id}.tif", spec.stem));
    let spec_aoa = ApplySpec { aoa: true, ..spec.clone() };
    let mut maps = AoaMaps::new(&spec_aoa, model, info, &path)?.ok_or("no area of applicability")?;
    let rows = (65536 / w.max(1)).clamp(1, 256).min(h.max(1));
    let t0 = std::time::Instant::now();
    let mut done = 0;
    let mut measured = 0;
    for r in (0..h).step_by(rows) {
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        let hh = rows.min(h - r);
        let (sr, keep) = input_of(model, info, &inputs, (x0, y0 + r, w, hh))?;
        let idx: Vec<usize> = (0..sr.n).filter(|&i| keep[i]).collect();
        maps.write(r, hh, &idx, &sr.select(&idx))?;
        measured += idx.len();
        done += hh;
        let el = t0.elapsed().as_secs_f64();
        progress(
            done as f64 / h as f64,
            &format!("rows {done}/{h}, {el:.0} s elapsed, ~{:.0} s left", el / done as f64 * (h - done) as f64),
        );
    }
    Ok(Applied { outputs: maps.outputs(), window: spec.window, classified: measured })
}

/// Pixels in a batch: about 256 MB of the network's activations.
fn batch_of(model: &Model) -> usize {
    if model.forest().is_some() {
        // no activations: the trees on the threads, a band of rows a time
        return 65536;
    }
    let t = model.header.calendar.len().max(1);
    let per_pixel = 4 * t * 512; // the widest layers' activations, float32
    ((256usize << 20) / per_pixel).clamp(256, 65536)
}

/// A GeoTIFF of the window: Byte (its nodata `byte`) or Float32 (NaN).
pub(crate) fn create(
    path: &Path,
    w: usize,
    h: usize,
    byte: Option<u8>,
    info: &CubeInfo,
    win: [usize; 4],
) -> Result<Dataset, String> {
    let driver = DriverManager::get_driver_by_name("GTiff").map_err(|e| e.to_string())?;
    let threads = format!("NUM_THREADS={}", janus_cube::calc::eval::threads());
    let opts = RasterCreationOptions::from_iter([
        "COMPRESS=DEFLATE",
        "TILED=YES",
        "BLOCKXSIZE=256",
        "BLOCKYSIZE=256",
        "BIGTIFF=IF_SAFER",
        &threads,
    ]);
    let mut ds = if byte.is_some() {
        driver.create_with_band_type_with_options::<u8, _>(path, w, h, 1, &opts)
    } else {
        driver.create_with_band_type_with_options::<f32, _>(path, w, h, 1, &opts)
    }
    .map_err(|e| format!("{}: {e}", path.display()))?;
    if let Some(g) = info.geo_transform {
        let x = g[0] + win[0] as f64 * g[1] + win[1] as f64 * g[2];
        let y = g[3] + win[0] as f64 * g[4] + win[1] as f64 * g[5];
        ds.set_geo_transform(&[x, g[1], g[2], y, g[4], g[5]]).map_err(|e| e.to_string())?;
    }
    if !info.crs_wkt.is_empty() {
        ds.set_projection(&info.crs_wkt).map_err(|e| e.to_string())?;
    }
    ds.rasterband(1)
        .map_err(|e| e.to_string())?
        .set_no_data_value(Some(byte.map_or(f64::NAN, f64::from)))
        .map_err(|e| e.to_string())?;
    Ok(ds)
}

/// The class map's colours and names: value k is class k (1-based).
fn describe_classes(ds: &mut Dataset, model: &Model) -> Result<(), String> {
    let classes: Vec<(&str, [u8; 3])> = model.header.classes.iter().map(|c| (c.name.as_str(), c.color)).collect();
    describe(ds, &[("", [0, 0, 0])].into_iter().chain(classes).collect::<Vec<_>>(), 0)
}

/// A byte map's colours and names, value by value (the nodata transparent).
pub(crate) fn describe(ds: &mut Dataset, values: &[(&str, [u8; 3])], nodata: u16) -> Result<(), String> {
    let mut ct = ColorTable::default();
    for (k, (_, c)) in values.iter().enumerate() {
        let a = if k as u16 == nodata { 0 } else { 255 };
        ct.set_color_entry(k as u16, &ColorEntry::rgba(c[0] as i16, c[1] as i16, c[2] as i16, a));
    }
    if nodata as usize >= values.len() {
        ct.set_color_entry(nodata, &ColorEntry::rgba(0, 0, 0, 0));
    }
    let mut band = ds.rasterband(1).map_err(|e| e.to_string())?;
    band.set_color_table(&ct);
    let names: Vec<std::ffi::CString> =
        values.iter().map(|(n, _)| std::ffi::CString::new(*n).unwrap_or_default()).collect();
    let mut ptrs: Vec<*mut std::ffi::c_char> = names.iter().map(|s| s.as_ptr() as *mut _).collect();
    ptrs.push(std::ptr::null_mut());
    unsafe { gdal_sys::GDALSetRasterCategoryNames(band.c_rasterband(), ptrs.as_mut_ptr()) };
    Ok(())
}

/// What the model reads of a window of the series (x, y, w, h): its inputs, and the pixels it classifies.
pub fn input_of(
    model: &Model,
    info: &Arc<CubeInfo>,
    read: &[InputBand],
    win: (usize, usize, usize, usize),
) -> Result<(Series, Vec<bool>), String> {
    let mut sr = read_window(info, read, win);
    if let Arch::Presto(h) = &model.header.arch {
        let bands =
            h.inputs.bands.iter().map(|b| b.as_ref().map(|b| b.find_in(info)).transpose()).collect::<Result<_, _>>()?;
        let inputs = crate::presto::PrestoInputs { bands, ..h.inputs.clone() };
        let pixels: Vec<(f64, f64)> =
            (0..win.2 * win.3).map(|i| ((win.0 + i % win.2) as f64, (win.1 + i / win.2) as f64)).collect();
        return crate::presto::classifier_input(info, &inputs, &sr, &pixels);
    }
    let mut keep = fill_gaps(&mut sr, &model.header.calendar.years, model.header.min_valid);
    model.header.norm.apply(&mut sr);
    // a forest's further predictors (texture, a DEM...) after the series' values; a pixel without them left out
    if let Arch::RandomForest(h) = &model.header.arch
        && !h.extra.is_empty()
    {
        let e = h.extra.len();
        let ex = crate::extra::read_window(&h.extra, info, win)?;
        for (i, k) in keep.iter_mut().enumerate() {
            *k &= ex[i * e..(i + 1) * e].iter().all(|v| v.is_finite());
        }
        sr = crate::extra::append(&sr, &ex, e);
    }
    Ok((sr, keep))
}

/// Reads segment IDs (`i32`, `< 0` unsegmented) from `path` aligned onto the cube's `window`
/// `[x0, y0, x1, y1]`, filling non-overlapping pixels and GDAL nodata with `-1`.
fn read_segments_window(path: &str, info: &CubeInfo, window: [usize; 4]) -> Result<Vec<i32>, String> {
    let [x0, y0, x1, y1] = window;
    let (w, h) = (x1 - x0, y1 - y0);
    let seg_ds = Dataset::open(path).map_err(|e| format!("segments raster ({path}): {e}"))?;
    let (sw, sh) = seg_ds.raster_size();
    let band = seg_ds.rasterband(1).map_err(|e| format!("segments raster ({path}): {e}"))?;
    let nodata = band.no_data_value().filter(|v| v.is_finite());
    let map_id = |v: i32| if nodata.is_some_and(|nd| f64::from(v) == nd) { -1 } else { v };

    let mut out = vec![-1i32; w * h];
    if w == 0 || h == 0 {
        return Ok(out);
    }
    match (seg_ds.geo_transform().ok(), info.geo_transform) {
        (Some(g), Some(s)) => {
            if s[1] == 0.0 || s[5] == 0.0 {
                return Err("the series has a degenerate geotransform".into());
            }
            let same = |a: f64, b: f64| (a - b).abs() <= 1e-4 * b.abs().max(1e-12);
            if !same(g[1], s[1]) || !same(g[5], s[5]) || g[2] != 0.0 || g[4] != 0.0 || s[2] != 0.0 || s[4] != 0.0 {
                return Err(format!(
                    "segments raster ({path}) is not on the series' grid (its pixels {} x {}, the series' {} x {})",
                    g[1], g[5], s[1], s[5]
                ));
            }
            let (fx, fy) = ((g[0] - s[0]) / s[1], (g[3] - s[3]) / s[5]);
            if (fx - fx.round()).abs() > 1e-3 || (fy - fy.round()).abs() > 1e-3 {
                return Err(format!(
                    "segments raster ({path}) is offset from the series' grid ({fx:.3}, {fy:.3} pixels)"
                ));
            }
            let (dx, dy) = (fx.round() as i64, fy.round() as i64);
            let (rx0, ry0) = (x0 as i64 - dx, y0 as i64 - dy);
            let (ax, ay) = (rx0.max(0), ry0.max(0));
            let (bx, by) = ((rx0 + w as i64).min(sw as i64), (ry0 + h as i64).min(sh as i64));
            if bx <= ax || by <= ay {
                return Ok(out);
            }
            let (cw, ch) = ((bx - ax) as usize, (by - ay) as usize);
            let buf = band
                .read_as::<i32>((ax as isize, ay as isize), (cw, ch), (cw, ch), None)
                .map_err(|e| format!("segments raster ({path}): {e}"))?;
            let data = buf.data();
            let (ox, oy) = ((ax - rx0) as usize, (ay - ry0) as usize);
            for r in 0..ch {
                for c in 0..cw {
                    out[(oy + r) * w + ox + c] = map_id(data[r * cw + c]);
                }
            }
            Ok(out)
        }
        (None, _) if (sw, sh) == (w, h) => {
            let buf = band
                .read_as::<i32>((0, 0), (w, h), (w, h), None)
                .map_err(|e| format!("segments raster ({path}): {e}"))?;
            for (dst, &v) in out.iter_mut().zip(buf.data()) {
                *dst = map_id(v);
            }
            Ok(out)
        }
        (None, None) if (sw, sh) == (info.width, info.height) => {
            let buf = band
                .read_as::<i32>((x0 as isize, y0 as isize), (w, h), (w, h), None)
                .map_err(|e| format!("segments raster ({path}): {e}"))?;
            for (dst, &v) in out.iter_mut().zip(buf.data()) {
                *dst = map_id(v);
            }
            Ok(out)
        }
        (None, _) => Err(format!(
            "segments raster ({path}) has no geotransform and its size ({sw} x {sh}) does not match the window ({w} x {h})"
        )),
        (Some(_), None) => Err("the series has no georeferencing: the segments raster's grid cannot be matched".into()),
    }
}

/// Classifies the window; `progress(fraction, message)`, `cancel` stops it between bands of rows ("cancelled").
pub fn apply(
    spec: &ApplySpec,
    info: &Arc<CubeInfo>,
    model: &Model,
    progress: &(dyn Fn(f64, &str) + Sync),
    cancel: &AtomicBool,
) -> Result<Applied, String> {
    let inputs = model.inputs_in(info)?;
    let [x0, y0, x1, y1] = spec.window;
    let (w, h) = (x1 - x0, y1 - y0);
    let dir = PathBuf::from(&spec.output_dir);
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let path = |id: &str| dir.join(format!("{}_{id}.tif", spec.stem));
    let mut class_ds = create(&path("class"), w, h, Some(0), info, spec.window)?;
    describe_classes(&mut class_ds, model)?;
    let mut prob_ds = create(&path("probability"), w, h, None, info, spec.window)?;
    let mut entropy_ds = create(&path("entropy"), w, h, None, info, spec.window)?;
    // the area of applicability: the samples the model kept, as the network read them
    let mut aoa_maps = AoaMaps::new(spec, model, info, &path)?;
    let k = model.header.classes.len();
    let batch = if spec.batch > 0 { spec.batch } else { batch_of(model) };
    let rows = (batch / w.max(1)).clamp(1, 256).min(h.max(1));
    let bands: Vec<(usize, usize)> = (0..h).step_by(rows).map(|r| (r, rows.min(h - r))).collect();
    let ln_k = (k as f64).ln();
    let t0 = std::time::Instant::now();
    let mut classified = 0;
    // post-processing: the whole map's classes, and its probabilities to smooth or aggregate by segment
    let mut all_cls = if spec.post.on() && !spec.post.smooth && spec.post.segments_path.is_none() {
        vec![0u8; w * h]
    } else {
        vec![]
    };
    let mut all_probs =
        if spec.post.smooth || spec.post.segments_path.is_some() { vec![f32::NAN; w * h * k] } else { vec![] };
    let mut kept = |r: usize, i: usize, c: u8, p: &[f32]| {
        if !all_cls.is_empty() {
            all_cls[r * w + i] = c;
        }
        if !all_probs.is_empty() {
            all_probs[(r * w + i) * k..(r * w + i + 1) * k].copy_from_slice(p);
        }
    };
    let mut write_rows = |r: usize, hh: usize, cls: Vec<u8>, prob: Vec<f32>, ent: Vec<f32>| -> Result<(), String> {
        class_ds
            .rasterband(1)
            .map_err(|e| e.to_string())?
            .write((0, r as isize), (w, hh), &mut Buffer::new((w, hh), cls))
            .map_err(|e| e.to_string())?;
        for (ds, data) in [(&mut prob_ds, prob), (&mut entropy_ds, ent)] {
            ds.rasterband(1)
                .map_err(|e| e.to_string())?
                .write((0, r as isize), (w, hh), &mut Buffer::new((w, hh), data))
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    };
    let summarize = |p: &[f32]| -> (u8, f32, f32) {
        let (best, &pmax) = p.iter().enumerate().fold((0, &f32::MIN), |a, b| if b.1 > a.1 { b } else { a });
        let hsum: f64 = p.iter().filter(|&&q| q > 0.0).map(|&q| -(q as f64) * (q as f64).ln()).sum();
        (best as u8 + 1, pmax, if ln_k > 0.0 { (hsum / ln_k) as f32 } else { 0.0 })
    };
    if let Arch::Utae(_) = &model.header.arch {
        let standard = model.header.standard.clone().unwrap_or_default();
        crate::dense::classify_windows(
            model,
            info,
            &inputs,
            spec.window,
            &standard,
            progress,
            cancel,
            &mut |r, hh, probs| {
                let n = w * hh;
                let (mut cls, mut prob, mut ent) = (vec![0u8; n], vec![f32::NAN; n], vec![f32::NAN; n]);
                for i in 0..n {
                    let p = &probs[i * k..(i + 1) * k];
                    if p[0].is_finite() {
                        (cls[i], prob[i], ent[i]) = summarize(p);
                        kept(r, i, cls[i], p);
                        classified += 1;
                    }
                }
                write_rows(r, hh, cls, prob, ent)
            },
        )?;
    } else {
        janus_gdal::thread::scope(|s| -> Result<(), String> {
            // the next band of rows read (and its gaps filled, its values scaled) while this one is classified
            let (tx, rx) = std::sync::mpsc::sync_channel::<Result<(Series, Vec<bool>), String>>(1);
            let (bands_r, inputs_r) = (&bands, &inputs);
            s.spawn(move || {
                for &(r, hh) in bands_r {
                    if tx.send(input_of(model, info, inputs_r, (x0, y0 + r, w, hh))).is_err() {
                        break;
                    }
                }
            });
            let mut done = 0;
            for &(r, hh) in &bands {
                if cancel.load(Ordering::Relaxed) {
                    return Err("cancelled".into());
                }
                let (sr, keep) = rx.recv().map_err(|e| e.to_string())??;
                let idx: Vec<usize> = (0..sr.n).filter(|&i| keep[i]).collect();
                let sel = sr.select(&idx);
                let p = model.predict(&sel.values, sel.n, batch);
                let n = w * hh;
                if let Some(m) = &mut aoa_maps {
                    m.write(r, hh, &idx, &sel)?;
                }
                let (mut cls, mut prob, mut ent) = (vec![0u8; n], vec![f32::NAN; n], vec![f32::NAN; n]);
                for (j, &i) in idx.iter().enumerate() {
                    (cls[i], prob[i], ent[i]) = summarize(&p[j * k..(j + 1) * k]);
                    kept(r, i, cls[i], &p[j * k..(j + 1) * k]);
                }
                classified += idx.len();
                write_rows(r, hh, cls, prob, ent)?;
                done += hh;
                let el = t0.elapsed().as_secs_f64();
                progress(
                    done as f64 / h as f64,
                    &format!("rows {done}/{h}, {el:.0} s elapsed, ~{:.0} s left", el / done as f64 * (h - done) as f64),
                );
            }
            Ok(())
        })?;
    }
    drop(write_rows);
    drop(kept);
    if spec.post.on() {
        progress(1.0, &format!("post-processing: {}", spec.post.describe()));
        let mut prob = None;
        let mut ent = None;
        if let Some(seg_path) = spec.post.segments_path.as_deref() {
            let seg_ids = read_segments_window(seg_path, info, spec.window)?;
            let (c, p, e) = post::process_segments(&all_probs, &seg_ids, k, &spec.post);
            drop(std::mem::take(&mut all_probs));
            all_cls = c;
            prob = Some(p);
            ent = Some(e);
            if spec.post.min_size >= 2 {
                post::sieve(&mut all_cls, w, h, spec.post.min_size);
            }
        } else {
            if spec.post.smooth {
                let (c, p) = post::smooth(&all_probs, w, h, k, &spec.post);
                drop(std::mem::take(&mut all_probs));
                all_cls = c;
                prob = Some(p);
            }
            if spec.post.min_size >= 2 {
                post::sieve(&mut all_cls, w, h, spec.post.min_size);
            }
        }
        class_ds
            .rasterband(1)
            .map_err(|e| e.to_string())?
            .write((0, 0), (w, h), &mut Buffer::new((w, h), all_cls))
            .map_err(|e| e.to_string())?;
        if let Some(p) = prob {
            prob_ds
                .rasterband(1)
                .map_err(|e| e.to_string())?
                .write((0, 0), (w, h), &mut Buffer::new((w, h), p))
                .map_err(|e| e.to_string())?;
        }
        if let Some(e) = ent {
            entropy_ds
                .rasterband(1)
                .map_err(|e| e.to_string())?
                .write((0, 0), (w, h), &mut Buffer::new((w, h), e))
                .map_err(|e| e.to_string())?;
        }
    }
    drop((class_ds, prob_ds, entropy_ds));
    let names: Vec<&str> = model.header.classes.iter().map(|c| c.name.as_str()).collect();
    let arch = model.header.arch.name();
    let post_name = if spec.post.on() { format!(" ({})", spec.post.describe()) } else { String::new() };
    let prob_name = if spec.post.segments_path.is_some() {
        if spec.post.smooth {
            "Probability of the class (segment, smoothed)"
        } else {
            "Probability of the class (segment)"
        }
    } else if spec.post.smooth {
        "Probability of the class (smoothed)"
    } else {
        "Probability of the class"
    };
    let ent_name =
        if spec.post.segments_path.is_some() { "Uncertainty (segment entropy)" } else { "Uncertainty (entropy)" };
    let mut outputs = vec![
        json!({"id": "class", "name": format!("Class{post_name}"), "unit": "class", "colormap": "Paired",
               "classes": names, "class_colors": model.header.classes.iter().map(|c| c.color).collect::<Vec<_>>(),
               "path": path("class").to_string_lossy(), "model": arch}),
        json!({"id": "probability", "name": prob_name, "unit": "probability", "colormap": "Viridis",
               "path": path("probability").to_string_lossy()}),
        json!({"id": "entropy", "name": ent_name, "unit": "entropy", "colormap": "Plasma",
               "path": path("entropy").to_string_lossy()}),
    ];
    if let Some(m) = aoa_maps {
        outputs.extend(m.outputs());
    }
    Ok(Applied { outputs, window: spec.window, classified })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_segments_window_aligns_geotransform_and_nodata() {
        let dir = std::env::temp_dir().join(format!("janus_apply_seg_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("segments.tif");

        // Cube: 10 x 8 pixels of 10 m from (1000, 2000).
        let info = CubeInfo {
            width: 10,
            height: 8,
            geo_transform: Some([1000.0, 10.0, 0.0, 2000.0, 0.0, -10.0]),
            ..Default::default()
        };
        // Segments raster: 4 x 3 starting at cube pixel (3, 2) -> (1030, 1980).
        {
            let drv = DriverManager::get_driver_by_name("GTiff").unwrap();
            let mut ds = drv.create_with_band_type::<i32, _>(&path, 4, 3, 1).unwrap();
            ds.set_geo_transform(&[1030.0, 10.0, 0.0, 1980.0, 0.0, -10.0]).unwrap();
            let mut b = ds.rasterband(1).unwrap();
            b.set_no_data_value(Some(-1.0)).unwrap();
            #[rustfmt::skip]
            let data = vec![
                10, 11, -1, 12,
                20, -5, 22, 23,
                30, 31, 32, 33,
            ];
            b.write((0, 0), (4, 3), &mut Buffer::new((4, 3), data)).unwrap();
        }

        // Subwindow [2, 1, 7, 5] (5 x 4): overlaps cols 3..7 -> local cols 1..5, rows 2..5 -> local rows 1..4.
        let p = path.to_string_lossy().into_owned();
        let got = read_segments_window(&p, &info, [2, 1, 7, 5]).unwrap();
        #[rustfmt::skip]
        let want = vec![
            -1, -1, -1, -1, -1,
            -1, 10, 11, -1, 12,
            -1, 20, -5, 22, 23,
            -1, 30, 31, 32, 33,
        ];
        assert_eq!(got, want);

        // Non-overlapping window yields all -1.
        let disjoint = read_segments_window(&p, &info, [0, 0, 2, 2]).unwrap();
        assert_eq!(disjoint, vec![-1; 4]);

        // Mismatched pixel size is rejected.
        let wrong_px = CubeInfo { geo_transform: Some([1000.0, 20.0, 0.0, 2000.0, 0.0, -20.0]), ..info.clone() };
        assert!(read_segments_window(&p, &wrong_px, [0, 0, 4, 3]).is_err());

        // Fallback without geotransform and exact window size (4 x 3).
        let raw_path = dir.join("segments_raw.tif");
        {
            let drv = DriverManager::get_driver_by_name("GTiff").unwrap();
            let ds = drv.create_with_band_type::<i32, _>(&raw_path, 4, 3, 1).unwrap();
            let mut b = ds.rasterband(1).unwrap();
            b.set_no_data_value(Some(-9999.0)).unwrap();
            let data = vec![0, 1, -9999, 2, 3, 4, 5, 6, 7, 8, 9, -2];
            b.write((0, 0), (4, 3), &mut Buffer::new((4, 3), data)).unwrap();
        }
        let rp = raw_path.to_string_lossy().into_owned();
        let raw_got = read_segments_window(&rp, &info, [0, 0, 4, 3]).unwrap();
        assert_eq!(raw_got, vec![0, 1, -1, 2, 3, 4, 5, 6, 7, 8, 9, -2]);
        assert!(read_segments_window(&rp, &info, [0, 0, 5, 3]).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
