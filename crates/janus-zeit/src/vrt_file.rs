//! File > Build VRT: some rasters (a folder's, or the ones picked) into ONE .vrt, as a mosaic or as a stack with a
//! band a file (or all of a file's bands). Unlike `series_io`, nothing is read from the names: no dates, and no
//! file is dropped for lacking one.
//!
//! `read_inputs` opens each file once for its header; `plan` is pure (no file opened, no pair compared: the
//! interface calls it at every file ticked or unticked, with thousands of them); `write` runs gdalbuildvrt.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use gdal::spatial_ref::SpatialRef;
use gdal::{Dataset, Metadata};

use crate::series_io::build_vrt;
use crate::warp::Grid;

/// One file's header: what `plan` decides on.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VrtInput {
    pub path: String,
    /// the CRS as WKT; empty for a file without one (its own CRS when compared)
    pub wkt: String,
    /// xmin, ymin, xmax, ymax
    pub ext: [f64; 4],
    /// the pixel's width and height (positive)
    pub res: (f64, f64),
    /// each band's data type name
    pub dtypes: Vec<String>,
    /// each band's description (empty when it has none)
    pub descs: Vec<String>,
}

impl VrtInput {
    pub fn bands(&self) -> usize {
        self.dtypes.len()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VrtMode {
    /// the files side by side in one grid: the same CRS, number of bands and data types. Where files overlap, the
    /// LAST one of the list is on top (gdalbuildvrt's own rule).
    #[default]
    Mosaic,
    /// a band a file (all the bands of a file that has several): only the CRS must be the same
    Stack,
}

#[derive(Clone, Debug, Default)]
pub struct VrtPlan {
    pub mode: VrtMode,
    /// the files used, in the order given
    pub files: Vec<String>,
    /// the names of the VRT's bands
    pub bands: Vec<String>,
    /// the union of the extents at the finest pixel (None: nothing to build)
    pub grid: Option<Grid>,
    /// (file, why it is left out)
    pub skipped: Vec<(String, String)>,
}

/// Opens each file once. Returns the headers, in order, and the files left out with the reason.
pub fn read_inputs(
    files: &[String],
    progress: &(dyn Fn(f64, &str) + Sync),
    cancel: &AtomicBool,
) -> (Vec<VrtInput>, Vec<(String, String)>) {
    let (mut inputs, mut skipped) = (vec![], vec![]);
    for (k, path) in files.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        progress(k as f64 / files.len().max(1) as f64, "reading the headers");
        let ds = match Dataset::open(path) {
            Ok(d) => d,
            Err(e) => {
                skipped.push((path.clone(), e.to_string()));
                continue;
            }
        };
        let Ok(gt) = ds.geo_transform() else {
            skipped.push((path.clone(), "no georeference".into()));
            continue;
        };
        if gt[2] != 0.0 || gt[4] != 0.0 {
            skipped.push((path.clone(), "a rotated grid".into()));
            continue;
        }
        // gdalbuildvrt takes north-up files only
        if gt[1] <= 0.0 || gt[5] >= 0.0 {
            skipped.push((path.clone(), "a grid that is not north-up".into()));
            continue;
        }
        let (w, h) = ds.raster_size();
        let (x1, y0) = (gt[0] + w as f64 * gt[1], gt[3] + h as f64 * gt[5]);
        let n = ds.raster_count();
        if n == 0 {
            skipped.push((path.clone(), "no raster band".into()));
            continue;
        }
        let mut dtypes = vec![];
        let mut descs = vec![];
        for b in 1..=n {
            match ds.rasterband(b) {
                Ok(r) => {
                    dtypes.push(format!("{:?}", r.band_type()));
                    descs.push(r.description().unwrap_or_default());
                }
                Err(e) => {
                    dtypes.push(format!("unreadable ({e})"));
                    descs.push(String::new());
                }
            }
        }
        inputs.push(VrtInput {
            path: path.clone(),
            wkt: ds.projection(),
            ext: [gt[0].min(x1), y0.min(gt[3]), gt[0].max(x1), y0.max(gt[3])],
            res: (gt[1].abs(), gt[5].abs()),
            dtypes,
            descs,
        });
    }
    (inputs, skipped)
}

/// A number for each input's CRS: the same number for the same CRS. The WKT strings are grouped first and a
/// SpatialRef is compared only between distinct strings; a file without a CRS (or with one GDAL cannot parse) is
/// the same only as the others with the same text.
fn crs_ids(inputs: &[VrtInput]) -> Vec<usize> {
    let mut by_wkt: HashMap<&str, usize> = HashMap::new();
    // the representatives: (id, parsed CRS)
    let mut reps: Vec<(usize, SpatialRef)> = vec![];
    let mut next = 0;
    inputs
        .iter()
        .map(|i| {
            if let Some(&id) = by_wkt.get(i.wkt.as_str()) {
                return id;
            }
            let parsed = if i.wkt.trim().is_empty() { None } else { SpatialRef::from_wkt(&i.wkt).ok() };
            let id = match parsed {
                Some(s) => match reps.iter().find(|(_, r)| *r == s) {
                    Some((id, _)) => *id,
                    None => {
                        next += 1;
                        reps.push((next - 1, s));
                        next - 1
                    }
                },
                None => {
                    next += 1;
                    next - 1
                }
            };
            by_wkt.insert(i.wkt.as_str(), id);
            id
        })
        .collect()
}

fn stem_of(path: &str) -> String {
    Path::new(path).file_stem().map_or(path.to_string(), |s| s.to_string_lossy().into_owned())
}

fn desc_or(d: &str) -> Option<String> {
    let d = d.trim();
    if d.is_empty() { None } else { Some(d.to_string()) }
}

/// The index (into `keys`) of the most common key's group; a tie goes to the group that comes first.
fn winner<K: std::hash::Hash + Eq>(keys: &[K]) -> Option<usize> {
    let mut counts: HashMap<&K, (usize, usize)> = HashMap::new();
    for (k, key) in keys.iter().enumerate() {
        counts.entry(key).or_insert((0, k)).0 += 1;
    }
    counts.values().max_by_key(|(c, first)| (*c, std::cmp::Reverse(*first))).map(|(_, first)| *first)
}

/// Plans the VRT: the files used, the bands' names and the grid. Pure: no file is opened.
pub fn plan(inputs: &[VrtInput], mode: VrtMode) -> VrtPlan {
    let mut p = VrtPlan { mode, ..Default::default() };
    if inputs.is_empty() {
        return p;
    }
    let crs = crs_ids(inputs);
    let keep: Vec<bool> = match mode {
        VrtMode::Mosaic => {
            let sigs: Vec<(usize, &Vec<String>)> = inputs.iter().zip(&crs).map(|(i, &c)| (c, &i.dtypes)).collect();
            let w = sigs[winner(&sigs).unwrap_or(0)];
            let first = inputs.iter().zip(&crs).position(|(i, &c)| (c, &i.dtypes) == w).unwrap_or(0);
            let wi = &inputs[first];
            inputs
                .iter()
                .zip(&crs)
                .map(|(i, &c)| {
                    let why = if c != w.0 {
                        Some("another CRS than the most common one: reproject it first (Tools > Data preparation > Reproject, resample, clip)".to_string())
                    } else if i.bands() != wi.bands() {
                        Some(format!("{} band(s) where the others have {}", i.bands(), wi.bands()))
                    } else if i.dtypes != wi.dtypes {
                        Some(format!(
                            "data type {} where the others have {}",
                            i.dtypes.join("/"),
                            wi.dtypes.join("/")
                        ))
                    } else {
                        None
                    };
                    if let Some(why) = why {
                        p.skipped.push((i.path.clone(), why));
                        false
                    } else {
                        true
                    }
                })
                .collect()
        }
        VrtMode::Stack => {
            let w = crs[winner(&crs).unwrap_or(0)];
            inputs
                .iter()
                .zip(&crs)
                .map(|(i, &c)| {
                    if c == w {
                        true
                    } else {
                        p.skipped.push((
                            i.path.clone(),
                            "another CRS than the most common one: reproject it first (Tools > Data preparation > Reproject, resample, clip)".into(),
                        ));
                        false
                    }
                })
                .collect()
        }
    };
    let used: Vec<&VrtInput> = inputs.iter().zip(&keep).filter(|(_, k)| **k).map(|(i, _)| i).collect();
    let Some(first) = used.first() else { return p };
    p.files = used.iter().map(|i| i.path.clone()).collect();
    p.bands = match mode {
        VrtMode::Mosaic => {
            first.descs.iter().enumerate().map(|(b, d)| desc_or(d).unwrap_or(format!("band {}", b + 1))).collect()
        }
        VrtMode::Stack => used
            .iter()
            .flat_map(|i| {
                let stem = stem_of(&i.path);
                let one = i.bands() == 1;
                i.descs.iter().enumerate().map(move |(b, d)| {
                    if one {
                        stem.clone()
                    } else {
                        match desc_or(d) {
                            Some(d) => format!("{stem}_{d}"),
                            None => format!("{stem}_b{}", b + 1),
                        }
                    }
                })
            })
            .collect(),
    };
    let (mut e, mut rx, mut ry) = ([f64::MAX, f64::MAX, f64::MIN, f64::MIN], f64::MAX, f64::MAX);
    for i in &used {
        e = [e[0].min(i.ext[0]), e[1].min(i.ext[1]), e[2].max(i.ext[2]), e[3].max(i.ext[3])];
        (rx, ry) = (rx.min(i.res.0), ry.min(i.res.1));
    }
    if rx > 0.0 && ry > 0.0 && rx.is_finite() && ry.is_finite() {
        let (w, h) = (((e[2] - e[0]) / rx).round() as usize, ((e[3] - e[1]) / ry).round() as usize);
        p.grid = Some(Grid { wkt: first.wkt.clone(), gt: [e[0], rx, 0.0, e[3], 0.0, -ry], w: w.max(1), h: h.max(1) });
    }
    p
}

/// A path for comparing: absolute, resolved when the file exists, lower case on Windows.
fn comparable(p: &Path) -> String {
    let abs = std::fs::canonicalize(p).or_else(|_| {
        // not there yet: its folder resolved, its name as is
        let abs = std::path::absolute(p)?;
        match (abs.parent().map(std::fs::canonicalize), abs.file_name()) {
            (Some(Ok(dir)), Some(name)) => Ok(dir.join(name)),
            _ => Ok::<PathBuf, std::io::Error>(abs),
        }
    });
    let s = abs.unwrap_or_else(|_| p.to_path_buf()).to_string_lossy().into_owned();
    if cfg!(windows) { s.replace('/', "\\").to_lowercase() } else { s }
}

/// Writes the plan as the VRT `out`. It is built beside `out` (the same folder, so the sources' relative paths
/// are the right ones) and renamed over it only when done: a failure leaves no half VRT, and a .vrt that was
/// there stays as it was.
pub fn write(plan: &VrtPlan, out: &Path) -> Result<(), String> {
    let g = plan.grid.as_ref().ok_or("no file to build the VRT from")?;
    if plan.files.is_empty() {
        return Err("no file to build the VRT from".into());
    }
    let target = comparable(out);
    if let Some(f) = plan.files.iter().find(|f| comparable(Path::new(f)) == target) {
        return Err(format!("{}: the VRT cannot be one of its own sources ({f}); pick another name", out.display()));
    }
    let dir = out.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let name = out.file_name().ok_or_else(|| format!("{}: no file name", out.display()))?.to_string_lossy();
    let tmp = dir.join(format!(".{name}.{}.tmp.vrt", std::process::id()));
    let _ = std::fs::remove_file(&tmp);
    let res = write_to(plan, g, &tmp)
        .and_then(|()| std::fs::rename(&tmp, out).map_err(|e| format!("{}: {e}", out.display())));
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res
}

fn write_to(plan: &VrtPlan, g: &Grid, dst: &Path) -> Result<(), String> {
    let (x0, y1) = (g.gt[0], g.gt[3]);
    let (x1, y0) = (x0 + g.w as f64 * g.gt[1], y1 + g.h as f64 * g.gt[5]);
    let mut args: Vec<String> = vec!["-strict".into()];
    if plan.mode == VrtMode::Stack {
        args.push("-separate".into());
    }
    args.extend(["-te".to_string(), format!("{x0}"), format!("{y0}"), format!("{x1}"), format!("{y1}")]);
    args.extend(["-tr".to_string(), format!("{}", g.gt[1]), format!("{}", -g.gt[5]), "-r".into(), "nearest".into()]);
    build_vrt(dst, &plan.files, &args)?;
    let ds = Dataset::open_ex(
        dst,
        gdal::DatasetOptions {
            open_flags: gdal::GdalOpenFlags::GDAL_OF_UPDATE | gdal::GdalOpenFlags::GDAL_OF_RASTER,
            ..Default::default()
        },
    )
    .map_err(|e| format!("{}: {e}", dst.display()))?;
    for (b, n) in plan.bands.iter().enumerate() {
        if let Ok(mut rb) = ds.rasterband(b + 1) {
            let _ = rb.set_description(n);
        }
    }
    drop(ds);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("janus_vrt_file_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A GeoTIFF of `w` x 4 float pixels at x0, one band a value of `vals`; `epsg` its CRS.
    fn mk(dir: &Path, name: &str, epsg: u32, x0: f64, w: usize, vals: &[f32]) -> String {
        let p = dir.join(name);
        let drv = gdal::DriverManager::get_driver_by_name("GTiff").unwrap();
        let mut d = drv.create_with_band_type::<f32, _>(&p, w, 4, vals.len()).unwrap();
        d.set_geo_transform(&[x0, 30.0, 0.0, 7500000.0, 0.0, -30.0]).unwrap();
        d.set_projection(&SpatialRef::from_epsg(epsg).unwrap().to_wkt().unwrap()).unwrap();
        for (b, v) in vals.iter().enumerate() {
            let mut r = d.rasterband(b + 1).unwrap();
            r.set_description(&format!("d{}", b + 1)).unwrap();
            let mut buf = gdal::raster::Buffer::new((w, 4), vec![*v; w * 4]);
            r.write((0, 0), (w, 4), &mut buf).unwrap();
        }
        p.to_string_lossy().into_owned()
    }

    fn read(path: &Path, b: usize) -> Vec<f32> {
        let d = Dataset::open(path).unwrap();
        let (w, h) = d.raster_size();
        d.rasterband(b).unwrap().read_as::<f32>((0, 0), (w, h), (w, h), None).unwrap().data().to_vec()
    }

    fn build(files: &[String], mode: VrtMode) -> (VrtPlan, Vec<(String, String)>) {
        let none = AtomicBool::new(false);
        let (inputs, bad) = read_inputs(files, &|_, _| {}, &none);
        (plan(&inputs, mode), bad)
    }

    #[test]
    fn mosaic_side_by_side() {
        let dir = tmp("mosaic");
        let files =
            vec![mk(&dir, "left.tif", 32723, 600000.0, 3, &[1.0]), mk(&dir, "right.tif", 32723, 600090.0, 3, &[2.0])];
        let (p, bad) = build(&files, VrtMode::Mosaic);
        assert!(bad.is_empty() && p.skipped.is_empty());
        let g = p.grid.clone().unwrap();
        assert_eq!((g.w, g.h), (6, 4));
        assert_eq!(p.bands, vec!["d1"]);
        let out = dir.join("m.vrt");
        write(&p, &out).unwrap();
        let v = read(&out, 1);
        assert_eq!(v.len(), 24);
        assert_eq!((v[0], v[2], v[3], v[5]), (1.0, 1.0, 2.0, 2.0));
        assert_eq!(Dataset::open(&out).unwrap().rasterband(1).unwrap().description().unwrap(), "d1");
        // no temporary left
        assert_eq!(
            std::fs::read_dir(&dir)
                .unwrap()
                .filter_map(|e| e.ok())
                .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
                .count(),
            0
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mosaic_last_wins() {
        let dir = tmp("overlap");
        let files = vec![mk(&dir, "a.tif", 32723, 600000.0, 4, &[1.0]), mk(&dir, "b.tif", 32723, 600060.0, 4, &[2.0])];
        let (p, _) = build(&files, VrtMode::Mosaic);
        let out = dir.join("o.vrt");
        write(&p, &out).unwrap();
        let v = read(&out, 1);
        // 6 columns: a covers 0..4, b covers 2..6
        assert_eq!((v[0], v[1], v[2], v[3], v[5]), (1.0, 1.0, 2.0, 2.0, 2.0));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stack_of_dated_files() {
        let dir = tmp("stack");
        let files: Vec<String> = ["20200101", "20200201", "20200301"]
            .iter()
            .enumerate()
            .map(|(k, d)| mk(&dir, &format!("ndvi_{d}.tif"), 32723, 600000.0, 3, &[k as f32 + 1.0]))
            .collect();
        let (p, _) = build(&files, VrtMode::Stack);
        assert_eq!(p.bands, vec!["ndvi_20200101", "ndvi_20200201", "ndvi_20200301"]);
        let out = dir.join("s.vrt");
        write(&p, &out).unwrap();
        let d = Dataset::open(&out).unwrap();
        assert_eq!(d.raster_count(), 3);
        for b in 1..=3 {
            assert_eq!(d.rasterband(b).unwrap().description().unwrap(), p.bands[b - 1]);
            assert_eq!(read(&out, b), vec![b as f32; 12]);
        }
        drop(d);
        let info = janus_cube::open_cube(&[out.to_string_lossy().into_owned()], &Default::default()).unwrap();
        eprintln!("open_cube of the stack: t={} time_is_date={} {}", info.t(), info.time_is_date, info.description);
        assert_eq!(info.t(), 3, "{}", info.description);
        assert!(info.time_is_date);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stack_with_a_two_band_file() {
        let dir = tmp("stack2");
        let files =
            vec![mk(&dir, "a.tif", 32723, 600000.0, 3, &[1.0]), mk(&dir, "b.tif", 32723, 600000.0, 3, &[2.0, 3.0])];
        let (p, _) = build(&files, VrtMode::Stack);
        assert_eq!(p.bands, vec!["a", "b_d1", "b_d2"]);
        let out = dir.join("s2.vrt");
        write(&p, &out).unwrap();
        assert_eq!(Dataset::open(&out).unwrap().raster_count(), 3);
        assert_eq!((read(&out, 1)[0], read(&out, 2)[0], read(&out, 3)[0]), (1.0, 2.0, 3.0));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn different_files_are_skipped() {
        let dir = tmp("skip");
        let files = vec![
            mk(&dir, "a.tif", 32723, 600000.0, 3, &[1.0]),
            mk(&dir, "b.tif", 32723, 600090.0, 3, &[2.0]),
            mk(&dir, "c.tif", 32724, 600180.0, 3, &[3.0]),
            mk(&dir, "d.tif", 32723, 600270.0, 3, &[4.0, 5.0]),
            dir.join("missing.tif").to_string_lossy().into_owned(),
        ];
        let (p, bad) = build(&files, VrtMode::Mosaic);
        assert_eq!(bad.len(), 1);
        assert_eq!(p.files.len(), 2);
        assert_eq!(p.skipped.len(), 2, "{:?}", p.skipped);
        assert!(p.skipped[0].1.contains("CRS"), "{:?}", p.skipped);
        assert!(p.skipped[1].1.contains("2 band(s) where the others have 1"), "{:?}", p.skipped);
        // a stack only needs the CRS
        let (s, _) = build(&files, VrtMode::Stack);
        assert_eq!((s.files.len(), s.skipped.len(), s.bands.len()), (3, 1, 4));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn output_cannot_be_an_input() {
        let dir = tmp("same");
        let files = vec![mk(&dir, "a.tif", 32723, 600000.0, 3, &[1.0])];
        let (p, _) = build(&files, VrtMode::Mosaic);
        let e = write(&p, Path::new(&files[0])).unwrap_err();
        assert!(e.contains("own sources"), "{e}");
        if cfg!(windows) {
            let upper = files[0].to_uppercase();
            assert!(write(&p, Path::new(&upper)).is_err());
        }
        assert_eq!(read(Path::new(&files[0]), 1), vec![1.0; 12]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn moved_folder_still_reads() {
        let dir = tmp("move");
        let files = vec![mk(&dir, "a.tif", 32723, 600000.0, 3, &[1.0]), mk(&dir, "b.tif", 32723, 600090.0, 3, &[2.0])];
        let (p, _) = build(&files, VrtMode::Mosaic);
        write(&p, &dir.join("m.vrt")).unwrap();
        // an old VRT is replaced, not left half done
        write(&p, &dir.join("m.vrt")).unwrap();
        let moved = dir.with_file_name(format!("janus_vrt_file_moved_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&moved);
        std::fs::rename(&dir, &moved).unwrap();
        let v = read(&moved.join("m.vrt"), 1);
        assert_eq!((v[0], v[5]), (1.0, 2.0));
        let _ = std::fs::remove_dir_all(&moved);
    }
}
