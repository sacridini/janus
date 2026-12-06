//! The map's ruler: distances and areas of what is clicked on the map. Geodesic (on the WGS 84 ellipsoid, from
//! longitudes and latitudes) where the layer is georeferenced, planar (in the layer's pixels) where it is not, and
//! the text that gives them in units that fit their size.

use geographiclib_rs::{Geodesic, InverseGeodesic, PolygonArea, Winding};

/// The geodesic distance (m) between two points (longitude, latitude in degrees) on the WGS 84 ellipsoid.
pub fn geodesic_distance(a: (f64, f64), b: (f64, f64)) -> f64 {
    let g = Geodesic::wgs84();
    g.inverse(a.1, a.0, b.1, b.0)
}

/// The distance (m) along a polyline of points (longitude, latitude), each as far as it has gone: one value per point,
/// the first 0.
pub fn geodesic_cumulative(pts: &[(f64, f64)]) -> Vec<f64> {
    let g = Geodesic::wgs84();
    let mut out = Vec::with_capacity(pts.len());
    let mut sum = 0.0;
    for (i, p) in pts.iter().enumerate() {
        if i > 0 {
            let q = pts[i - 1];
            let d: f64 = g.inverse(q.1, q.0, p.1, p.0);
            sum += d;
        }
        out.push(sum);
    }
    out
}

/// The geodesic length (m) of a polyline of points (longitude, latitude).
pub fn geodesic_length(pts: &[(f64, f64)]) -> f64 {
    geodesic_cumulative(pts).last().copied().unwrap_or(0.0)
}

/// The perimeter (m) and the area (m², always positive, whichever way the points go) of the polygon the points
/// (longitude, latitude; not closed: the last joins the first) make on the WGS 84 ellipsoid.
pub fn geodesic_ring(pts: &[(f64, f64)]) -> (f64, f64) {
    let g = Geodesic::wgs84();
    let mut pa = PolygonArea::new(&g, Winding::CounterClockwise);
    for &(lon, lat) in pts {
        pa.add_point(lat, lon);
    }
    // signed: unsigned, a clockwise ring would be the rest of the ellipsoid
    let (perimeter, area, _) = pa.compute(true);
    (perimeter, area.abs())
}

/// The distance along a polyline of points on a plane, each as far as it has gone: one value per point.
pub fn planar_cumulative(pts: &[[f64; 2]]) -> Vec<f64> {
    let mut out = Vec::with_capacity(pts.len());
    let mut sum = 0.0;
    for (i, p) in pts.iter().enumerate() {
        if i > 0 {
            sum += (p[0] - pts[i - 1][0]).hypot(p[1] - pts[i - 1][1]);
        }
        out.push(sum);
    }
    out
}

/// The perimeter and the area (positive) of the polygon the points make on a plane (not closed).
pub fn planar_ring(pts: &[[f64; 2]]) -> (f64, f64) {
    let n = pts.len();
    let (mut perimeter, mut twice) = (0.0, 0.0);
    for i in 0..n {
        let (a, b) = (pts[i], pts[(i + 1) % n]);
        perimeter += (b[0] - a[0]).hypot(b[1] - a[1]);
        twice += a[0] * b[1] - b[0] * a[1];
    }
    (perimeter, (twice / 2.0).abs())
}

/// `v` with `decimals` decimals and its integer part's thousands apart by a space: 3 456.
fn grouped(v: f64, decimals: usize) -> String {
    let text = format!("{v:.decimals$}");
    let (int, frac) = text.split_once('.').map_or((text.as_str(), None), |(i, f)| (i, Some(f)));
    let mut out = String::new();
    for (i, c) in int.chars().enumerate() {
        if i > 0 && (int.len() - i).is_multiple_of(3) && c.is_ascii_digit() && int.as_bytes()[i - 1].is_ascii_digit() {
            out.push(' ');
        }
        out.push(c);
    }
    match frac {
        Some(f) => format!("{out}.{f}"),
        None => out,
    }
}

/// A distance on the ground: metres below a kilometre, else kilometres (950 m, 12.35 km).
pub fn format_distance(m: f64) -> String {
    if !m.is_finite() {
        return "-".into();
    }
    if m >= 1000.0 {
        let km = m / 1000.0;
        format!("{} km", grouped(km, if km >= 100.0 { 1 } else { 2 }))
    } else {
        format!(
            "{} m",
            grouped(
                m,
                if m >= 100.0 {
                    0
                } else if m >= 10.0 {
                    1
                } else {
                    2
                }
            )
        )
    }
}

/// An area on the ground: m² below a hectare, hectares below a km², else km² (5 000 m², 5.00 ha, 3.00 km²).
pub fn format_area(m2: f64) -> String {
    if !m2.is_finite() {
        return "-".into();
    }
    if m2 >= 1.0e6 {
        let km2 = m2 / 1.0e6;
        format!("{} km²", grouped(km2, if km2 >= 100.0 { 1 } else { 2 }))
    } else if m2 >= 1.0e4 {
        let ha = m2 / 1.0e4;
        format!("{} ha", grouped(ha, if ha >= 100.0 { 1 } else { 2 }))
    } else {
        format!("{} m²", grouped(m2, if m2 >= 100.0 { 0 } else { 1 }))
    }
}

/// A distance in the layer's pixels (12.3 px).
pub fn format_pixels(px: f64) -> String {
    if !px.is_finite() {
        return "-".into();
    }
    format!("{} px", grouped(px, if px >= 100.0 { 0 } else { 1 }))
}

/// An area in the layer's pixels (3 456 px²).
pub fn format_pixels_area(px2: f64) -> String {
    if !px2.is_finite() {
        return "-".into();
    }
    format!("{} px²", grouped(px2, if px2 >= 100.0 { 0 } else { 1 }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_degree_of_longitude_at_the_equator() {
        let d = geodesic_distance((0.0, 0.0), (1.0, 0.0));
        assert!((d - 111_319.49).abs() < 0.01, "{d}");
        assert!((geodesic_length(&[(0.0, 0.0), (0.5, 0.0), (1.0, 0.0)]) - d).abs() < 1e-6);
        let c = geodesic_cumulative(&[(0.0, 0.0), (0.5, 0.0), (1.0, 0.0)]);
        assert_eq!(c.len(), 3);
        assert_eq!(c[0], 0.0);
        assert!((c[2] - d).abs() < 1e-6);
    }

    #[test]
    fn a_square_degree_has_the_same_area_whichever_way_it_goes() {
        let square = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
        let mut reversed = square;
        reversed.reverse();
        let (p, a) = geodesic_ring(&square);
        let (_, b) = geodesic_ring(&reversed);
        let want = 12_308_778_361.0;
        assert!((a - want).abs() / want < 1e-6, "{a}");
        assert!((b - want).abs() / want < 1e-6, "{b}");
        // 111.3 km on three sides and a little less on the one at 1 degree of latitude
        assert!((p - 443_770.0).abs() < 200.0, "{p}");
    }

    #[test]
    fn the_plane_counts_in_pixels() {
        let sq = [[0.0, 0.0], [10.0, 0.0], [10.0, 5.0], [0.0, 5.0]];
        let (p, a) = planar_ring(&sq);
        assert!((p - 30.0).abs() < 1e-9 && (a - 50.0).abs() < 1e-9);
        let rev = [[0.0, 5.0], [10.0, 5.0], [10.0, 0.0], [0.0, 0.0]];
        assert!((planar_ring(&rev).1 - 50.0).abs() < 1e-9);
        let c = planar_cumulative(&[[0.0, 0.0], [3.0, 4.0], [3.0, 9.0]]);
        assert_eq!(c, vec![0.0, 5.0, 10.0]);
    }

    #[test]
    fn units_follow_the_size() {
        assert_eq!(format_distance(950.0), "950 m");
        assert_eq!(format_distance(42.34), "42.3 m");
        assert_eq!(format_distance(12_346.0), "12.35 km");
        assert_eq!(format_distance(1_234_567.0), "1 234.6 km");
        assert_eq!(format_area(5_000.0), "5 000 m²");
        assert_eq!(format_area(50_000.0), "5.00 ha");
        assert_eq!(format_area(3.0e6), "3.00 km²");
        assert_eq!(format_area(12_308_778_361.0), "12 308.8 km²");
        assert_eq!(format_pixels(12.34), "12.3 px");
        assert_eq!(format_pixels_area(3456.0), "3 456 px²");
    }
}
