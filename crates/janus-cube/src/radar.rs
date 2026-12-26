//! What a series of radar backscatter shows as it opens: linear values in decibels (`10 log10` of VV, else VH, HH or
//! HV), and a band already in decibels known as such, so that the means shown are taken on the linear power. Told
//! from a sample of the values of a few dates; integer files (digital numbers) are left as they are.

use gdal::raster::{GdalDataType, ResampleAlg};

use crate::{BandSelection, CubeInfo, calc};

/// The polarizations, the preferred first.
const POLARIZATIONS: [&str; 4] = ["VV", "VH", "HH", "HV"];

/// The radar role (names.rs) of a band by its name: None for one that names two polarizations (a ratio: "VH/VV",
/// "VVVH"), an incidence angle or a quality band.
pub fn polarization(name: &str) -> Option<&'static str> {
    let l = name.to_ascii_lowercase();
    if l.contains("angle") || l.contains("qa") {
        return None;
    }
    let found: usize = l
        .split(|c: char| !c.is_ascii_alphanumeric())
        .map(|w| w.as_bytes().windows(2).filter(|p| matches!(*p, b"vv" | b"vh" | b"hh" | b"hv")).count())
        .sum();
    if found != 1 {
        return None;
    }
    let names = calc::BandNames::new(vec![name.to_string()], &[]);
    POLARIZATIONS.into_iter().find(|p| names.role_band(p) == Some(1))
}

/// The co- and cross-polarized bands (1-based) of a dual-polarization series, found by the band names: VV and VH,
/// else HH and HV.
pub fn dual_pol(names: &[String]) -> Option<[i32; 2]> {
    let band = |pol: &str| names.iter().position(|n| polarization(n) == Some(pol)).map(|b| b as i32 + 1);
    [["VV", "VH"], ["HH", "HV"]].into_iter().find_map(|[co, cross]| Some([band(co)?, band(cross)?]))
}

/// The scale a sample of backscatter is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scale {
    Decibels,
    Linear,
}

/// The scale of values without no data or zeros (usually fill); None when they are too few or neither. Linear
/// backscatter may have a few negative values, near zero: what the removal of the thermal noise leaves on dark
/// surfaces (water). They have no decibels: no data in the series shown.
pub fn scale_of(mut v: Vec<f32>) -> Option<Scale> {
    let n = v.len();
    if n < 50 {
        return None;
    }
    v.sort_by(f32::total_cmp);
    let negative = v.partition_point(|&x| x < 0.0);
    let at = |q: f64| v[((n - 1) as f64 * q) as usize];
    let median = at(0.5);
    // (decibels of the ground are mostly below zero; a linear band's negatives are not its middle)
    if negative * 20 >= n && median < 0.0 && at(0.01) > -80.0 && at(0.99) < 40.0 {
        return Some(Scale::Decibels);
    }
    let few = negative == 0 || (negative * 20 < n && at(0.01) > -median);
    (few && median > 0.0 && median <= 2.0).then_some(Scale::Linear)
}

/// The side of a sample's window, and of the grid of windows over the scene.
const WINDOW: usize = 85;
const WINDOWS: usize = 3;

/// The scale of samples of the bands (file, band), together: the whole band at 256 x 256 at most from its overviews;
/// without them (a whole read would decompress the full scene) nine windows spread over it. None for integer bands. A
/// file or band that cannot be read adds nothing (the opening reports it).
fn sample(reads: &[(&str, usize)]) -> Option<Scale> {
    let mut values = Vec::new();
    for &(file, band) in reads {
        let Ok(ds) = crate::open_raster(file) else { continue };
        let Ok(rb) = ds.rasterband(band) else { continue };
        if !matches!(rb.band_type(), GdalDataType::Float32 | GdalDataType::Float64) {
            return None;
        }
        let (w, h) = ds.raster_size();
        let mut v = Vec::new();
        let mut read = |at: (usize, usize), win: (usize, usize), size: (usize, usize)| {
            let at = (at.0 as isize, at.1 as isize);
            if let Ok(buf) = rb.read_as::<f32>(at, win, size, Some(ResampleAlg::NearestNeighbour)) {
                v.extend_from_slice(buf.data());
            }
        };
        if w.max(h) <= 256 || rb.overview_count().unwrap_or(0) > 0 {
            read((0, 0), (w, h), (w.min(256), h.min(256)));
        } else {
            let win = (w.min(WINDOW), h.min(WINDOW));
            // each window in the middle of its ninth of the scene
            let start = |k: usize, side: usize, n: usize| {
                ((2 * k + 1) * side / (2 * WINDOWS)).saturating_sub(n / 2).min(side - n)
            };
            for k in 0..WINDOWS * WINDOWS {
                read((start(k % WINDOWS, w, win.0), start(k / WINDOWS, h, win.1)), win, win);
            }
        }
        crate::reader::post_process(&crate::band_meta(&rb), &mut v);
        values.extend(v.into_iter().filter(|x| x.is_finite() && *x != 0.0));
    }
    scale_of(values)
}

/// Looks at the radar bands of a series of several bands a date (`info.sel` and `info.band_names` already set, `sel`
/// the selection asked for). `dates` are the file and the band offset of each date. Linear backscatter under the
/// automatic selection: the expression in decibels to show. A shown plain band already in decibels: `info.band_db`.
pub(crate) fn default_display(
    info: &mut CubeInfo,
    sel: &BandSelection,
    dates: &[(&str, usize)],
) -> Option<calc::ExprId> {
    if sel.expr.is_some() || info.encoding.is_some() || info.bands_per_date < 2 || dates.is_empty() {
        return None;
    }
    let pols: Vec<Option<&str>> = info.band_names.iter().map(|n| polarization(n)).collect();
    // the first, middle and last date; one of remote files (each a few round trips)
    let mut at = vec![0];
    if !(info.remote || info.network_sources) {
        at.extend([dates.len() / 2, dates.len() - 1]);
        at.dedup();
    }
    let scale = |band: i32| {
        let reads: Vec<(&str, usize)> = at.iter().map(|&t| (dates[t].0, dates[t].1 + band as usize)).collect();
        sample(&reads)
    };
    let shown = info.sel.band;
    let shown_radar = info.sel.nd_band == 0 && pols.get(shown as usize - 1).is_some_and(Option::is_some);
    let auto = !sel.chosen && sel.band == 1 && sel.nd_band == 0;
    let mut sampled = None;
    if auto
        && let Some((pol, band)) =
            POLARIZATIONS.into_iter().find_map(|p| pols.iter().position(|&x| x == Some(p)).map(|b| (p, b as i32 + 1)))
    {
        let s = scale(band);
        if s == Some(Scale::Linear) {
            // by its role, or by its place when the role goes to another band (a ratio before it)
            let name = if calc::BandNames::of(info).role_band(pol) == Some(band) {
                pol.to_string()
            } else {
                format!("band{band}")
            };
            return Some(calc::ExprId::intern(&format!("{pol}dB"), &format!("10.0 * log10({name})")));
        }
        sampled = Some((band, s));
    }
    if shown_radar {
        let s = match sampled {
            Some((b, s)) if b == shown => s,
            _ => scale(shown),
        };
        info.band_db = s == Some(Scale::Decibels);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{QaRule, open_cube};
    use gdal::Metadata;
    use gdal::raster::{Buffer, GdalType};

    #[test]
    fn polarizations() {
        for (name, want) in [
            ("VV", Some("VV")),
            ("vh", Some("VH")),
            ("sigma0_VV", Some("VV")),
            ("VV_db", Some("VV")),
            ("Gamma0 HH", Some("HH")),
            ("HV", Some("HV")),
            ("VV_VH_ratio", None),
            ("VH/VV", None),
            ("VVVH", None),
            ("VV_angle", None),
            ("qa_vv", None),
            ("Red", None),
            ("NIR", None),
        ] {
            assert_eq!(polarization(name), want, "{name}");
        }
    }

    #[test]
    fn dual_polarization_pairs() {
        let pair = |names: &[&str]| dual_pol(&names.iter().map(|n| n.to_string()).collect::<Vec<_>>());
        assert_eq!(pair(&["VV", "VH"]), Some([1, 2]));
        assert_eq!(pair(&["VH", "VV", "angle"]), Some([2, 1]));
        assert_eq!(pair(&["sigma0_HH", "sigma0_HV"]), Some([1, 2]));
        assert_eq!(pair(&["HH", "HV", "VV", "VH"]), Some([3, 4]));
        assert_eq!(pair(&["VV"]), None);
        assert_eq!(pair(&["VV", "HV"]), None);
        assert_eq!(pair(&["VV", "VV_VH_ratio"]), None);
        assert_eq!(pair(&["Blue", "Green", "Red", "NIR"]), None);
    }

    #[test]
    fn scales() {
        let linear: Vec<f32> = (1..=100).map(|i| i as f32 / 200.0).collect();
        let db: Vec<f32> = linear.iter().map(|v| 10.0 * v.log10()).collect();
        assert_eq!(scale_of(linear.clone()), Some(Scale::Linear));
        assert_eq!(scale_of(db), Some(Scale::Decibels));
        assert_eq!(scale_of(linear[..49].to_vec()), None);
        assert_eq!(scale_of(linear.iter().map(|v| v * 1000.0).collect()), None);
        assert_eq!(scale_of(linear.iter().map(|v| v - 100.0).collect()), None);
        // a few negatives, near zero, are what the noise's removal leaves; many, or far from it, are something else
        let with = |n: usize, low: f32| linear.iter().enumerate().map(|(i, &v)| if i < n { low } else { v }).collect();
        assert_eq!(scale_of(with(1, -0.001)), Some(Scale::Linear));
        assert_eq!(scale_of(with(4, -0.001)), Some(Scale::Linear));
        assert_eq!(scale_of(with(5, -0.001)), None);
        assert_eq!(scale_of(with(3, -5.0)), None);
    }

    /// One pixel below zero in a linear series: it opens in decibels all the same, that pixel without a value.
    #[test]
    fn a_negative_pixel_does_not_stop_the_decibels() {
        let files = series("negative", &["VV", "VH"], |b, i| if i == 0 { -0.0005 } else { linear(b, i) });
        let info = open(&files, &BandSelection::default());
        assert_eq!(info.selection_text(), "VVdB");
        let mut r = crate::CubeReader::new(std::sync::Arc::new(info));
        assert!(!r.read_pixel(0, 0, 0).unwrap().is_finite());
        assert!((r.read_pixel(0, 3, 0).unwrap() - decibels(0, 3)).abs() < 1e-4);
    }

    /// Two dates of a 16 x 16 file each, with the named bands; band b's pixel i is `value(b, i)`.
    fn series<T: GdalType + Copy>(tag: &str, names: &[&str], value: impl Fn(usize, usize) -> T) -> Vec<String> {
        let dir = std::env::temp_dir().join(format!("janus_radar_test_{}_{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let drv = gdal::DriverManager::get_driver_by_name("GTiff").unwrap();
        ["s1_20200101.tif", "s1_20200113.tif"]
            .iter()
            .map(|file| {
                let p = dir.join(file);
                let d = drv.create_with_band_type::<T, _>(&p, 16, 16, names.len()).unwrap();
                for (b, name) in names.iter().enumerate() {
                    let mut rb = d.rasterband(b + 1).unwrap();
                    rb.set_description(name).unwrap();
                    let v: Vec<T> = (0..256).map(|i| value(b, i)).collect();
                    rb.write((0, 0), (16, 16), &mut Buffer::new((16, 16), v)).unwrap();
                }
                p.to_string_lossy().into_owned()
            })
            .collect()
    }

    fn linear(b: usize, i: usize) -> f32 {
        (b + 1) as f32 * (0.01 + (i % 17) as f32 * 0.005)
    }

    fn decibels(b: usize, i: usize) -> f32 {
        10.0 * linear(b, i).log10()
    }

    fn open(files: &[String], sel: &BandSelection) -> CubeInfo {
        open_cube(files, sel).unwrap()
    }

    fn pixel(info: CubeInfo) -> f32 {
        crate::CubeReader::new(std::sync::Arc::new(info)).read_pixel(0, 3, 0).unwrap()
    }

    fn remove(files: &[String]) {
        let _ = std::fs::remove_dir_all(std::path::Path::new(&files[0]).parent().unwrap());
    }

    #[test]
    fn linear_backscatter_opens_in_decibels() {
        let auto = BandSelection::default();
        for (tag, names, label, band) in [
            ("vv", ["VH", "VV"], "VVdB", 1),
            ("vh", ["VH", "angle"], "VHdB", 0),
            ("hh", ["HH", "HV"], "HHdB", 0),
            ("hv", ["HV", "angle"], "HVdB", 0),
            ("ratio", ["VV_VH_ratio", "sigma0_VV"], "VVdB", 1),
        ] {
            let files = series(tag, &names, linear);
            let info = open(&files, &auto);
            assert_eq!(info.selection_text(), label, "{tag}");
            assert!(info.power_db() && !info.band_db, "{tag}");
            let want = 10.0 * linear(band, 3).log10();
            assert!((pixel(info) - want).abs() < 1e-5, "{tag}");
            // a band the user chose stays
            let chosen = open(&files, &BandSelection { chosen: true, ..auto });
            assert!(chosen.expr.is_none() && !chosen.power_db(), "{tag}");
            assert_eq!(pixel(chosen), linear(0, 3), "{tag}");
            remove(&files);
        }
    }

    /// A scene larger than a sample, without overviews: windows of it are read, up to its edges.
    #[test]
    fn a_large_scene_is_sampled_by_windows() {
        let dir = std::env::temp_dir().join(format!("janus_radar_test_{}_windows", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let drv = gdal::DriverManager::get_driver_by_name("GTiff").unwrap();
        for (k, (w, h)) in [(700, 300), (300, 40), (20, 900)].into_iter().enumerate() {
            let p = dir.join(format!("{k}.tif"));
            let d = drv.create_with_band_type::<f32, _>(&p, w, h, 1).unwrap();
            let v: Vec<f32> = (0..w * h).map(|i| linear(0, i)).collect();
            d.rasterband(1).unwrap().write((0, 0), (w, h), &mut Buffer::new((w, h), v)).unwrap();
            drop(d);
            assert_eq!(sample(&[(p.to_str().unwrap(), 1)]), Some(Scale::Linear), "{w} x {h}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn decibel_backscatter_is_known() {
        let files = series("db", &["VV", "VH"], decibels);
        for sel in [
            BandSelection::default(),
            BandSelection { chosen: true, ..Default::default() },
            BandSelection { band: 2, chosen: true, ..Default::default() },
        ] {
            let info = open(&files, &sel);
            assert!(info.expr.is_none() && info.band_db && info.power_db(), "{sel:?}");
            assert_eq!(pixel(info), decibels(sel.band as usize - 1, 3));
        }
        // a difference of two bands and an expression are not the band
        let nd = open(&files, &BandSelection { nd_band: 2, chosen: true, ..Default::default() });
        assert!(!nd.power_db());
        let expr = calc::ExprId::intern("", "VV - VH");
        assert!(!open(&files, &BandSelection { expr, ..Default::default() }).power_db());
        remove(&files);
    }

    #[test]
    fn other_series_stay_as_they_are() {
        let auto = BandSelection::default();
        let plain = |info: &CubeInfo| info.expr.is_none() && info.sel.band == 1 && !info.power_db();
        // digital numbers
        let files = series("u16", &["VV", "VH"], |b, i| (100 * (b + 1) + i) as u16);
        assert!(plain(&open(&files, &auto)));
        remove(&files);
        // reflectances and an index, not radar
        let files = series("optical", &["Red", "NIR"], linear);
        assert!(plain(&open(&files, &auto)));
        remove(&files);
        let files = series("ratios", &["VV_VH_ratio", "VH/VV"], linear);
        assert!(plain(&open(&files, &auto)));
        remove(&files);
        // linear amplitudes, not power
        let files = series("large", &["VV", "VH"], |b, i| linear(b, i) * 1000.0);
        assert!(plain(&open(&files, &auto)));
        remove(&files);
    }

    #[test]
    fn a_quality_band_is_still_found() {
        let files = series("qa", &["VV", "VH", "Fmask"], |b, i| if b == 2 { 0.0 } else { linear(b, i) });
        let info = open(&files, &BandSelection::default());
        assert_eq!(info.selection_text(), "VVdB, QA Fmask");
        assert_eq!((info.sel.qa_band, info.sel.qa_rule), (3, QaRule::Fmask));
        remove(&files);
    }
}
