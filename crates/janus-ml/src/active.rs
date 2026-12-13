//! Spatial active sampling over classification uncertainty (entropy), dissimilarity index (DI),
//! area of applicability (AOA), and class probability rasters via `zeit_core::active_sample`.

use std::path::Path;

use gdal::Dataset;
use gdal::raster::GdalDataType;
use zeit_core::active_sample::{SampleMode, SampleOptions, sample_grid};

/// Criterion used to rank candidate pixels during spatial active sampling.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ActiveCriterion {
    #[default]
    HighUncertainty,
    HighDissimilarity,
    HighConfidence,
}

impl ActiveCriterion {
    pub const ALL: [ActiveCriterion; 3] =
        [ActiveCriterion::HighUncertainty, ActiveCriterion::HighDissimilarity, ActiveCriterion::HighConfidence];

    pub fn label(self) -> &'static str {
        match self {
            ActiveCriterion::HighUncertainty => "High uncertainty",
            ActiveCriterion::HighDissimilarity => "High dissimilarity (DI)",
            ActiveCriterion::HighConfidence => "High confidence",
        }
    }
}

/// Parameters controlling active point suggestion on a score GeoTIFF.
#[derive(Clone, Debug, PartialEq)]
pub struct ActiveSpec {
    pub criterion: ActiveCriterion,
    pub n: usize,
    pub window: usize,
    pub min_score: f64,
    pub max_score: f64,
    pub only_outside_aoa: bool,
}

impl Default for ActiveSpec {
    fn default() -> Self {
        Self {
            criterion: ActiveCriterion::HighUncertainty,
            n: 20,
            window: 15,
            min_score: 0.5,
            max_score: f64::INFINITY,
            only_outside_aoa: false,
        }
    }
}

/// A suggested sampling pixel in raster coordinates `(col, row)` with its score.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SuggestedPoint {
    pub col: usize,
    pub row: usize,
    pub score: f64,
}

/// Selects up to `spec.n` spatially separated pixel locations from `score_path`, optionally
/// restricted to pixels outside the Area of Applicability (`aoa == 0`) in `aoa_path`.
pub fn sample_raster(
    score_path: &Path,
    aoa_path: Option<&Path>,
    spec: &ActiveSpec,
) -> Result<Vec<SuggestedPoint>, String> {
    let ds = Dataset::open(score_path).map_err(|e| format!("{}: {e}", score_path.display()))?;
    let (w, h) = ds.raster_size();
    if w == 0 || h == 0 {
        return Ok(Vec::new());
    }
    let band = ds.rasterband(1).map_err(|e| format!("{}: {e}", score_path.display()))?;
    let nodata = band.no_data_value().filter(|v| v.is_finite());
    let is_f32 = band.band_type() == GdalDataType::Float32;
    let buf =
        band.read_as::<f64>((0, 0), (w, h), (w, h), None).map_err(|e| format!("{}: {e}", score_path.display()))?;
    let mut score = buf.data().to_vec();
    if let Some(nd) = nodata {
        for v in &mut score {
            let is_nd = if is_f32 { (*v as f32) == (nd as f32) } else { *v == nd };
            if is_nd {
                *v = f64::NAN;
            }
        }
    }

    let mask = if spec.only_outside_aoa {
        let Some(ap) = aoa_path else {
            return Err("only_outside_aoa requires an AOA raster".into());
        };
        let aoa_ds = Dataset::open(ap).map_err(|e| format!("{}: {e}", ap.display()))?;
        let (aw, ah) = aoa_ds.raster_size();
        if (aw, ah) != (w, h) {
            return Err(format!(
                "AOA raster ({}) dimensions ({aw} x {ah}) do not match score raster ({w} x {h})",
                ap.display()
            ));
        }
        let aoa_band = aoa_ds.rasterband(1).map_err(|e| format!("{}: {e}", ap.display()))?;
        let aoa_buf =
            aoa_band.read_as::<u8>((0, 0), (w, h), (w, h), None).map_err(|e| format!("{}: {e}", ap.display()))?;
        Some(aoa_buf.data().iter().map(|&v| u8::from(v == 0)).collect::<Vec<u8>>())
    } else {
        None
    };

    let mode = match spec.criterion {
        ActiveCriterion::HighUncertainty | ActiveCriterion::HighDissimilarity => SampleMode::Maximum,
        ActiveCriterion::HighConfidence => SampleMode::Confidence,
    };
    let opts = SampleOptions {
        n: spec.n,
        window: spec.window.max(1),
        min_value: spec.min_score,
        max_value: spec.max_score,
        mode,
        n_jobs: -1,
    };
    let pts = sample_grid(&score, mask.as_deref(), h, w, &opts)?;
    Ok(pts.into_iter().map(|p| SuggestedPoint { col: p.col, row: p.row, score: p.value }).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use gdal::DriverManager;
    use gdal::raster::Buffer;
    use std::path::PathBuf;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("janus_active_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_f32_tif(path: &Path, w: usize, h: usize, data: Vec<f32>, nodata: Option<f64>) {
        let drv = DriverManager::get_driver_by_name("GTiff").unwrap();
        let ds = drv.create_with_band_type::<f32, _>(path, w, h, 1).unwrap();
        let mut b = ds.rasterband(1).unwrap();
        if let Some(nd) = nodata {
            b.set_no_data_value(Some(nd)).unwrap();
        }
        b.write((0, 0), (w, h), &mut Buffer::new((w, h), data)).unwrap();
    }

    fn write_u8_tif(path: &Path, w: usize, h: usize, data: Vec<u8>, nodata: Option<f64>) {
        let drv = DriverManager::get_driver_by_name("GTiff").unwrap();
        let ds = drv.create_with_band_type::<u8, _>(path, w, h, 1).unwrap();
        let mut b = ds.rasterband(1).unwrap();
        if let Some(nd) = nodata {
            b.set_no_data_value(Some(nd)).unwrap();
        }
        b.write((0, 0), (w, h), &mut Buffer::new((w, h), data)).unwrap();
    }

    #[test]
    fn sample_raster_uncertainty_spacing_min_score_and_nodata() {
        let dir = temp_dir("uncertainty");
        let ent_path = dir.join("model_entropy.tif");
        // 5x5 entropy raster: nodata at (0,0), peaks at (1,1)=0.95 and (2,2)=0.92 (blocked by window=3),
        // next valid peak at (4,1)=0.80, (0,4)=0.70, (4,4)=0.40 (below min_score=0.5).
        #[rustfmt::skip]
        let ent = vec![
            -9999.0f32, 0.20, 0.30, 0.20, 0.10,
            0.20,       0.95, 0.85, 0.50, 0.80,
            0.30,       0.88, 0.92, 0.40, 0.60,
            0.10,       0.20, 0.30, 0.45, 0.49,
            0.70,       0.40, 0.30, 0.40, 0.40,
        ];
        write_f32_tif(&ent_path, 5, 5, ent, Some(-9999.0));

        let pts = sample_raster(
            &ent_path,
            None,
            &ActiveSpec {
                criterion: ActiveCriterion::HighUncertainty,
                n: 10,
                window: 3,
                min_score: 0.5,
                max_score: f64::INFINITY,
                only_outside_aoa: false,
            },
        )
        .unwrap();

        assert_eq!(pts.len(), 3);
        assert_eq!((pts[0].col, pts[0].row), (1, 1));
        assert!((pts[0].score - 0.95).abs() < 1e-6);
        assert_eq!((pts[1].col, pts[1].row), (4, 1));
        assert!((pts[1].score - 0.80).abs() < 1e-6);
        assert_eq!((pts[2].col, pts[2].row), (0, 4));
        assert!((pts[2].score - 0.70).abs() < 1e-6);

        for i in 0..pts.len() {
            for j in (i + 1)..pts.len() {
                let d = pts[i].col.abs_diff(pts[j].col).max(pts[i].row.abs_diff(pts[j].row));
                assert!(d >= 3);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sample_raster_outside_aoa_selects_only_zero_aoa() {
        let dir = temp_dir("aoa");
        let di_path = dir.join("model_di.tif");
        let aoa_path = dir.join("model_aoa.tif");

        // 4x4 DI values; highest DI values are inside AOA (1) or nodata (255),
        // only (col=2, row=1)=0.90 and (col=0, row=3)=0.65 are outside AOA (0).
        #[rustfmt::skip]
        let di = vec![
            3.50f32, 2.80, 0.40, 2.20,
            1.90,    0.30, 0.90, 4.00,
            0.20,    1.70, 0.45, 2.50,
            0.65,    0.10, 1.50, 3.10,
        ];
        #[rustfmt::skip]
        let aoa = vec![
            1u8, 255, 0, 1,
            1,   0,   0, 255,
            0,   1,   0, 1,
            0,   0,   1, 255,
        ];
        write_f32_tif(&di_path, 4, 4, di, Some(f64::NAN));
        write_u8_tif(&aoa_path, 4, 4, aoa, Some(255.0));

        let pts = sample_raster(
            &di_path,
            Some(&aoa_path),
            &ActiveSpec {
                criterion: ActiveCriterion::HighDissimilarity,
                n: 10,
                window: 2,
                min_score: 0.5,
                max_score: f64::INFINITY,
                only_outside_aoa: true,
            },
        )
        .unwrap();

        assert_eq!(pts.len(), 2);
        assert_eq!((pts[0].col, pts[0].row), (2, 1));
        assert!((pts[0].score - 0.90).abs() < 1e-6);
        assert_eq!((pts[1].col, pts[1].row), (0, 3));
        assert!((pts[1].score - 0.65).abs() < 1e-6);

        // Missing or mismatched AOA fails cleanly when only_outside_aoa = true.
        assert!(sample_raster(&di_path, None, &ActiveSpec { only_outside_aoa: true, ..Default::default() }).is_err());
        let bad_aoa = dir.join("bad_aoa.tif");
        write_u8_tif(&bad_aoa, 2, 2, vec![0; 4], Some(255.0));
        assert!(
            sample_raster(&di_path, Some(&bad_aoa), &ActiveSpec { only_outside_aoa: true, ..Default::default() })
                .is_err()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sample_raster_high_confidence_suppresses_isolated_spike() {
        let dir = temp_dir("conf");
        let prob_path = dir.join("model_probability.tif");

        let (w, h) = (8, 8);
        let mut prob = vec![0.1f32; w * h];
        // Isolated single-pixel spike at (col=1, row=1)
        prob[1 * w + 1] = 0.99;
        // Sustained 3x3 high-confidence core around (5, 5)
        for r in 4..=6 {
            for c in 4..=6 {
                prob[r * w + c] = 0.85;
            }
        }
        write_f32_tif(&prob_path, w, h, prob, Some(f64::NAN));

        let pts = sample_raster(
            &prob_path,
            None,
            &ActiveSpec {
                criterion: ActiveCriterion::HighConfidence,
                n: 5,
                window: 3,
                min_score: 0.5,
                max_score: 1.0,
                only_outside_aoa: false,
            },
        )
        .unwrap();

        assert_eq!(pts.len(), 1);
        assert!((pts[0].score - 0.85).abs() < 1e-6);
        assert!((4..=6).contains(&pts[0].col) && (4..=6).contains(&pts[0].row));
        assert_ne!((pts[0].col, pts[0].row), (1, 1));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
