//! Coordinates as people write them: UTM and MGRS from longitude and latitude (and back), decimal degrees and degrees,
//! minutes and seconds. Pure functions on the WGS 84 ellipsoid, no GDAL. The Transverse Mercator is Krueger's series to
//! the sixth order in the third flattening, as in Karney's "Transverse Mercator with an accuracy of a few nanometers"
//! (2011), good to a nanometre inside a UTM zone. The MGRS letters are the grid of the NGA's definition (WGS 84, the
//! "AA" lettering). Beyond 80 S and 84 N (the polar caps) there is no UTM here, nor UPS.

const A: f64 = 6_378_137.0;
const F: f64 = 1.0 / 298.257_223_563;
const K0: f64 = 0.9996;
const FALSE_EASTING: f64 = 500_000.0;
const FALSE_NORTHING_SOUTH: f64 = 10_000_000.0;

/// The latitude bands, 8 degrees each from 80 S (X is 12 degrees, to 84 N); no I and no O.
const BANDS: &[u8; 20] = b"CDEFGHJKLMNPQRSTUVWX";
/// The 100 km squares' column letters by the zone's set (zone - 1) mod 3, eight columns each.
const COLUMNS: [&[u8; 8]; 3] = [b"ABCDEFGH", b"JKLMNPQR", b"STUVWXYZ"];
/// The rows' letters, twenty of them (2000 km), no I and no O.
const ROWS: &[u8; 20] = b"ABCDEFGHJKLMNPQRSTUV";

/// A UTM position: the zone (1 to 60), the hemisphere, and metres in it (northing with the 10 000 000 m false
/// northing in the south).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Utm {
    pub zone: u8,
    pub north: bool,
    pub easting: f64,
    pub northing: f64,
}

/// The zone's number and hemisphere of a place, with the exceptions of Norway (32V is wider) and Svalbard (31X,
/// 33X, 35X and 37X; no 32X, 34X or 36X).
pub fn utm_zone(lon: f64, lat: f64) -> (u8, bool) {
    let lon = wrap_lon(lon);
    let mut zone = (((lon + 180.0) / 6.0).floor() as i32 + 1).clamp(1, 60);
    if (56.0..64.0).contains(&lat) && (3.0..12.0).contains(&lon) {
        zone = 32;
    } else if (72.0..84.0).contains(&lat) {
        zone = match lon {
            l if (0.0..9.0).contains(&l) => 31,
            l if (9.0..21.0).contains(&l) => 33,
            l if (21.0..33.0).contains(&l) => 35,
            l if (33.0..42.0).contains(&l) => 37,
            _ => zone,
        };
    }
    (zone as u8, lat >= 0.0)
}

/// The longitude in [-180, 180).
fn wrap_lon(lon: f64) -> f64 {
    (lon + 180.0).rem_euclid(360.0) - 180.0
}

/// The zone's central meridian, in degrees.
fn central_meridian(zone: u8) -> f64 {
    f64::from(zone) * 6.0 - 183.0
}

/// The latitude band's letter (C to X) of a latitude, None beyond 80 S and 84 N.
pub fn lat_band(lat: f64) -> Option<char> {
    if !(-80.0..=84.0).contains(&lat) {
        return None;
    }
    Some(BANDS[(((lat + 80.0) / 8.0).floor() as usize).min(19)] as char)
}

/// The constants of the series: the rectifying radius scaled (A), the eccentricity and the coefficients of the
/// forward (alpha) and inverse (beta) series, Karney's equations 35 and 36.
struct Series {
    e: f64,
    a: f64,
    alpha: [f64; 6],
    beta: [f64; 6],
}

fn series() -> Series {
    let n = F / (2.0 - F);
    let (n2, n3, n4, n5, n6) = (n * n, n * n * n, n.powi(4), n.powi(5), n.powi(6));
    let a = A / (1.0 + n) * (1.0 + n2 / 4.0 + n4 / 64.0 + n6 / 256.0);
    let alpha = [
        n * (1.0 / 2.0
            + n * (-2.0 / 3.0 + n * (5.0 / 16.0 + n * (41.0 / 180.0 + n * (-127.0 / 288.0 + n * 7891.0 / 37800.0))))),
        n2 * (13.0 / 48.0
            + n * (-3.0 / 5.0 + n * (557.0 / 1440.0 + n * (281.0 / 630.0 + n * (-1_983_433.0 / 1_935_360.0))))),
        n3 * (61.0 / 240.0 + n * (-103.0 / 140.0 + n * (15061.0 / 26880.0 + n * 167_603.0 / 181_440.0))),
        n4 * (49561.0 / 161_280.0 + n * (-179.0 / 168.0 + n * 6_601_661.0 / 7_257_600.0)),
        n5 * (34729.0 / 80640.0 + n * (-3_418_889.0 / 1_995_840.0)),
        n6 * 212_378_941.0 / 319_334_400.0,
    ];
    let beta = [
        n * (1.0 / 2.0
            + n * (-2.0 / 3.0
                + n * (37.0 / 96.0 + n * (-1.0 / 360.0 + n * (-81.0 / 512.0 + n * 96199.0 / 604_800.0))))),
        n2 * (1.0 / 48.0
            + n * (1.0 / 15.0 + n * (-437.0 / 1440.0 + n * (46.0 / 105.0 + n * (-1_118_711.0 / 3_870_720.0))))),
        n3 * (17.0 / 480.0 + n * (-37.0 / 840.0 + n * (-209.0 / 4480.0 + n * 5569.0 / 90720.0))),
        n4 * (4397.0 / 161_280.0 + n * (-11.0 / 504.0 + n * (-830_251.0 / 7_257_600.0))),
        n5 * (4583.0 / 161_280.0 + n * (-108_847.0 / 3_991_680.0)),
        n6 * 20_648_693.0 / 638_668_800.0,
    ];
    Series { e: (F * (2.0 - F)).sqrt(), a, alpha, beta }
}

/// The conformal latitude's tangent of a latitude's tangent (Karney's tau').
fn tau_prime(tau: f64, e: f64) -> f64 {
    let sigma = (e * (e * tau / tau.hypot(1.0)).atanh()).sinh();
    tau * sigma.hypot(1.0) - sigma * tau.hypot(1.0)
}

/// Metres east and north of the central meridian and the equator (scale factor included) of a place `dlon` degrees
/// from the meridian.
fn tm_forward(dlon: f64, lat: f64) -> (f64, f64) {
    let s = series();
    let (lam, phi) = (dlon.to_radians(), lat.to_radians());
    let taup = tau_prime(phi.tan(), s.e);
    let xip = taup.atan2(lam.cos());
    let etap = (lam.sin() / taup.hypot(lam.cos())).asinh();
    let (mut xi, mut eta) = (xip, etap);
    for (j, a) in s.alpha.iter().enumerate() {
        let k = 2.0 * (j as f64 + 1.0);
        xi += a * (k * xip).sin() * (k * etap).cosh();
        eta += a * (k * xip).cos() * (k * etap).sinh();
    }
    (K0 * s.a * eta, K0 * s.a * xi)
}

/// The inverse: metres from the central meridian and the equator to degrees from the meridian and latitude.
fn tm_inverse(x: f64, y: f64) -> (f64, f64) {
    let s = series();
    let (xi, eta) = (y / (K0 * s.a), x / (K0 * s.a));
    let (mut xip, mut etap) = (xi, eta);
    for (j, b) in s.beta.iter().enumerate() {
        let k = 2.0 * (j as f64 + 1.0);
        xip -= b * (k * xi).sin() * (k * eta).cosh();
        etap -= b * (k * xi).cos() * (k * eta).sinh();
    }
    let taup = xip.sin() / etap.sinh().hypot(xip.cos());
    let lam = etap.sinh().atan2(xip.cos());
    // Newton on tau' (Karney's equation 19), a few steps to the last digit
    let e2m = 1.0 - s.e * s.e;
    let mut tau = taup;
    for _ in 0..8 {
        let tp = tau_prime(tau, s.e);
        let d = (taup - tp) / tp.hypot(1.0) * (1.0 + e2m * tau * tau) / (e2m * tau.hypot(1.0));
        tau += d;
        if d.abs() < 1e-15 * tau.abs().max(1.0) {
            break;
        }
    }
    (lam.to_degrees(), tau.atan().to_degrees())
}

/// UTM of a longitude and latitude (degrees, WGS 84); None beyond 80 S and 84 N, or not finite.
pub fn to_utm(lon: f64, lat: f64) -> Option<Utm> {
    if !lon.is_finite() || !lat.is_finite() || !(-80.0..=84.0).contains(&lat) {
        return None;
    }
    let lon = wrap_lon(lon);
    let (zone, north) = utm_zone(lon, lat);
    let (x, y) = tm_forward(wrap_lon(lon - central_meridian(zone)), lat);
    Some(Utm { zone, north, easting: x + FALSE_EASTING, northing: if north { y } else { y + FALSE_NORTHING_SOUTH } })
}

/// Longitude and latitude (degrees) of a UTM position.
pub fn from_utm(u: &Utm) -> (f64, f64) {
    let y = if u.north { u.northing } else { u.northing - FALSE_NORTHING_SOUTH };
    let (dlon, lat) = tm_inverse(u.easting - FALSE_EASTING, y);
    (wrap_lon(central_meridian(u.zone) + dlon), lat)
}

/// "23S 333000 7394000": the zone and the hemisphere (N or S, as Go to reads them; a latitude band letter would
/// collide with them, the band S being in the north), the easting and the northing in whole metres.
pub fn format_utm(u: &Utm) -> String {
    let h = if u.north { 'N' } else { 'S' };
    format!("{}{h} {:.0} {:.0}", u.zone, u.easting, u.northing)
}

/// MGRS of a longitude and latitude, as "23K LP 12345 67890": the zone and band, the 100 km square and the easting
/// and northing in it, `digits` figures each (1 to 5; 5 is a metre), truncated as MGRS does. None where there is no
/// UTM.
pub fn to_mgrs(lon: f64, lat: f64, digits: usize) -> Option<String> {
    let u = to_utm(lon, lat)?;
    let digits = digits.clamp(1, 5);
    let band = lat_band(lat)?;
    let (col, row) = square_letters(u.zone, u.easting, u.northing)?;
    let scale = 10f64.powi(5 - digits as i32);
    let e = ((u.easting % 100_000.0) / scale).floor() as u64;
    let n = ((u.northing % 100_000.0) / scale).floor() as u64;
    Some(format!("{}{band} {col}{row} {e:0w$} {n:0w$}", u.zone, w = digits))
}

/// The two letters of the 100 km square of a UTM position. In zone z the columns' letters go in the set
/// (z - 1) mod 3 (A to H, J to R, S to Z), one for each 100 km of easting from 100 000 m; the rows' letters go A to V
/// (no I, no O) each 100 km of northing from the equator, repeating every 2000 km, and in the even zones they start
/// at F (5 rows on).
fn square_letters(zone: u8, easting: f64, northing: f64) -> Option<(char, char)> {
    let c = (easting / 100_000.0).floor() as i64 - 1;
    if !(0..8).contains(&c) || northing < 0.0 {
        return None;
    }
    let col = COLUMNS[usize::from(zone - 1) % 3][c as usize] as char;
    let r = (northing / 100_000.0).floor() as i64 + if zone.is_multiple_of(2) { 5 } else { 0 };
    Some((col, ROWS[r.rem_euclid(20) as usize] as char))
}

/// The longitude and latitude of an MGRS reference, with or without spaces and in any case, with an even number
/// of digits from 0 to 10 (half for the easting, half for the northing). It is the south-west corner of the cell
/// the digits name (MGRS truncates, it does not round): with 5 digits each the point is at most 1.5 m from any
/// place in the cell. The 2000 km the row letter repeats at is settled by the latitude band, the cell nearest it
/// (a cell the band's edge cuts counts for the band of its upper part). None for what is not an MGRS reference.
pub fn parse_mgrs(text: &str) -> Option<(f64, f64)> {
    let s: Vec<u8> =
        text.bytes().filter(|b| !b.is_ascii_whitespace() && *b != b',').map(|b| b.to_ascii_uppercase()).collect();
    let nz = s.iter().take_while(|b| b.is_ascii_digit()).count();
    if !(1..=2).contains(&nz) {
        return None;
    }
    let zone: u8 = std::str::from_utf8(&s[..nz]).ok()?.parse().ok().filter(|z| (1..=60).contains(z))?;
    let rest = &s[nz..];
    if rest.len() < 3 {
        return None;
    }
    let band = BANDS.iter().position(|b| *b == rest[0])?;
    let col = COLUMNS[usize::from(zone - 1) % 3].iter().position(|b| *b == rest[1])?;
    let row = ROWS.iter().position(|b| *b == rest[2])?;
    let digits = &rest[3..];
    if digits.len() > 10 || !digits.len().is_multiple_of(2) || !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let half = digits.len() / 2;
    let value = |d: &[u8]| -> f64 {
        if d.is_empty() {
            0.0
        } else {
            let v: f64 = std::str::from_utf8(d).unwrap_or("0").parse().unwrap_or(0.0);
            v * 10f64.powi(5 - d.len() as i32)
        }
    };
    let easting = (col as f64 + 1.0) * 100_000.0 + value(&digits[..half]);
    let in_square = (row as i64 - if zone.is_multiple_of(2) { 5 } else { 0 }).rem_euclid(20) as f64 * 100_000.0
        + value(&digits[half..]);
    // the band's latitudes, and the 2000 km cycle of the northing whose cell lies nearest them
    let (lo, hi) = (-80.0 + 8.0 * band as f64, if band == 19 { 84.0 } else { -72.0 + 8.0 * band as f64 });
    let north = band >= 10;
    let mut best: Option<(f64, f64, f64)> = None;
    for k in 0..5 {
        let northing = in_square + 2_000_000.0 * f64::from(k);
        if northing > if north { 9_500_000.0 } else { FALSE_NORTHING_SOUTH } {
            break;
        }
        let (lon, lat) = from_utm(&Utm { zone, north, easting, northing });
        let off = if lat < lo {
            lo - lat
        } else if lat > hi {
            lat - hi
        } else {
            0.0
        };
        if best.is_none_or(|b| off < b.0) {
            best = Some((off, lon, lat));
        }
    }
    // a cell far outside its band (more than the width of one) is not that band's
    best.filter(|b| b.0 < 8.0).map(|b| (b.1, b.2))
}

/// "-22.123456, -43.123456": latitude, then longitude, six decimals (the order most tools paste).
pub fn format_dd(lon: f64, lat: f64) -> String {
    format!("{lat:.6}, {lon:.6}")
}

/// One angle as degrees, minutes and seconds with a tenth of a second: 22°07'24.4"; the tenths carry into the
/// seconds, the minutes and the degrees.
fn dms(v: f64) -> String {
    let tenths = (v.abs() * 36_000.0).round() as u64;
    let (d, rest) = (tenths / 36_000, tenths % 36_000);
    let (m, s) = (rest / 600, rest % 600);
    format!("{d}°{m:02}'{:02}.{}\"", s / 10, s % 10)
}

/// `22°07'24.4"S 43°07'24.4"W`: latitude, then longitude, with the hemisphere letters.
pub fn format_dms(lon: f64, lat: f64) -> String {
    format!(
        "{}{} {}{}",
        dms(lat),
        if lat < 0.0 && (lat.abs() * 36_000.0).round() > 0.0 { 'S' } else { 'N' },
        dms(lon),
        if lon < 0.0 && (lon.abs() * 36_000.0).round() > 0.0 { 'W' } else { 'E' },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utm_known_values() {
        // the equator at 3 E: the central meridian of zone 31
        let u = to_utm(3.0, 0.0).unwrap();
        assert_eq!((u.zone, u.north), (31, true));
        assert!((u.easting - 500_000.0).abs() < 1e-6 && u.northing.abs() < 1e-6, "{u:?}");
        // the same in the south: the false northing
        let u = to_utm(3.0, -1e-9).unwrap();
        assert!(!u.north && (u.northing - 10_000_000.0).abs() < 1e-3, "{u:?}");
        // on a central meridian the northing is k0 times the meridian arc: 45 N is 4 984 944.378 m of arc
        let u = to_utm(3.0, 45.0).unwrap();
        assert!((u.easting - 500_000.0).abs() < 1e-6 && (u.northing - 4_982_950.4).abs() < 0.1, "{u:?}");
        assert!(to_utm(0.0, 85.0).is_none() && to_utm(0.0, -81.0).is_none() && to_utm(f64::NAN, 0.0).is_none());
    }

    #[test]
    fn zones_with_their_exceptions() {
        assert_eq!(utm_zone(5.32, 60.39), (32, true)); // Bergen: 32V, not 31
        assert_eq!(utm_zone(15.0, 78.0), (33, true)); // Svalbard: 33X
        assert_eq!(utm_zone(5.0, 75.0), (31, true));
        assert_eq!(utm_zone(25.0, 75.0), (35, true));
        assert_eq!(utm_zone(40.0, 75.0), (37, true));
        assert_eq!(utm_zone(-43.2, -22.9), (23, false));
        assert_eq!(utm_zone(180.0, 0.0).0, 1); // 180 is -180
        assert_eq!(utm_zone(-180.0, 0.0).0, 1);
        assert_eq!(utm_zone(179.99, 0.0).0, 60);
        assert_eq!(lat_band(-22.9), Some('K'));
        assert_eq!(lat_band(60.39), Some('V'));
        assert_eq!(lat_band(84.0), Some('X'));
        assert_eq!(lat_band(-80.0), Some('C'));
        assert_eq!(lat_band(-81.0), None);
    }

    #[test]
    fn utm_round_trip_to_a_millimetre() {
        let mut worst = 0f64;
        for lat in (-79..=83).step_by(4) {
            for lon in (-180..180).step_by(7) {
                for (dl, dp) in [(0.0, 0.0), (0.3, 0.37), (-0.9, 0.11)] {
                    let (lon, lat) = (wrap_lon(f64::from(lon) + dl), f64::from(lat) + dp);
                    let u = to_utm(lon, lat).unwrap();
                    let (lon2, lat2) = from_utm(&u);
                    // metres: a degree of latitude is 111 km
                    let dx = (lon2 - lon).abs() * 111_320.0 * lat.to_radians().cos();
                    let dy = (lat2 - lat).abs() * 110_574.0;
                    worst = worst.max(dx).max(dy);
                    assert!(dx < 1e-3 && dy < 1e-3, "{lon} {lat}: {dx} {dy} m ({u:?})");
                }
            }
        }
        assert!(worst < 1e-3);
        // a zone's edges: 3 degrees from the meridian, 80 S and 84 N
        for (lon, lat) in
            [(-0.00001, 10.0), (5.99999, -79.99), (3.0 + 2.99999, 83.9), (-0.0000001, 45.0), (179.999, 0.5)]
        {
            let (lon2, lat2) = from_utm(&to_utm(lon, lat).unwrap());
            assert!((lon2 - lon).abs() < 1e-8 && (lat2 - lat).abs() < 1e-8, "{lon} {lat}: {lon2} {lat2}");
        }
    }

    /// The same points through PROJ (EPSG:4326 to the UTM zone's EPSG code, longitude first): less than a millimetre.
    #[test]
    fn utm_agrees_with_proj() {
        use gdal::spatial_ref::{AxisMappingStrategy, CoordTransform, SpatialRef};
        let mut wgs = SpatialRef::from_epsg(4326).unwrap();
        wgs.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);
        let mut worst = 0f64;
        for (lon, lat) in [
            (-43.2, -22.9),
            (-46.63, -23.55),
            (5.32, 60.39),
            (2.0, 48.8),
            (151.2, -33.9),
            (-74.0, 40.0),
            (-0.0001, 51.5),
            (12.5, 41.9),
            (172.9, -43.5),
            (139.7, 35.7),
            (-122.4, 37.8),
            (36.8, -1.3),
            (24.9, 79.0),
            (-70.0, -54.8),
        ] {
            let u = to_utm(lon, lat).unwrap();
            // the Norway and Svalbard zones are not those of the plain 6 degree grid: PROJ is asked for ours
            let code = if u.north { 32600 } else { 32700 } + u32::from(u.zone);
            let mut utm = SpatialRef::from_epsg(code).unwrap();
            utm.set_axis_mapping_strategy(AxisMappingStrategy::TraditionalGisOrder);
            let (mut xs, mut ys, mut zs) = ([lon], [lat], [0.0]);
            CoordTransform::new(&wgs, &utm).unwrap().transform_coords(&mut xs, &mut ys, &mut zs).unwrap();
            let d = (xs[0] - u.easting).hypot(ys[0] - u.northing);
            worst = worst.max(d);
            assert!(d < 1e-3, "{lon} {lat} zone {}: ours {u:?}, PROJ {} {} ({d} m)", u.zone, xs[0], ys[0]);
        }
        eprintln!("worst difference from PROJ: {worst:e} m");
    }

    #[test]
    fn utm_text() {
        let u = Utm { zone: 23, north: false, easting: 333_000.0, northing: 7_394_000.0 };
        assert_eq!(format_utm(&u), "23S 333000 7394000");
        let n = Utm { zone: 31, north: true, easting: 500_000.4, northing: 10.0 };
        assert_eq!(format_utm(&n), "31N 500000 10");
        // north of the equator is N whatever the band (here S, 32 to 40 N)
        let (lon, lat) = (-122.4, 37.8);
        assert!(format_utm(&to_utm(lon, lat).unwrap()).starts_with("10N "));
    }

    #[test]
    fn mgrs_letters_by_hand() {
        // 23K, 333 000 E, 7 394 000 N. Zone 23: (23 - 1) mod 3 = 1, the set J K L M N P Q R; 333 000 is in the
        // 100 km column 3, the third from 100 000: L. The northing's 100 km row is 73; the zone is odd, so no
        // offset; 73 mod 20 = 13: A B C D E F G H J K L M N P -> index 13 is P. So "23K LP 33000 94000".
        // (half a metre in, so that the float noise of the round trip does not cross a cell's edge)
        let u = Utm { zone: 23, north: false, easting: 333_000.5, northing: 7_394_000.5 };
        let (lon, lat) = from_utm(&u);
        assert_eq!(to_mgrs(lon, lat, 5).unwrap(), "23K LP 33000 94000");
        assert_eq!(to_mgrs(lon, lat, 2).unwrap(), "23K LP 33 94");
        // an even zone: 18T, NYC at about 585 000 E 4 511 000 N. Zone 18: 17 mod 3 = 2, the set S T U V W X Y Z;
        // column 5 -> W. The row: 45 + 5 (even zone) = 50 mod 20 = 10 -> L. "18T WL".
        let (lon, lat) = from_utm(&Utm { zone: 18, north: true, easting: 585_550.0, northing: 4_511_550.0 });
        assert_eq!(to_mgrs(lon, lat, 3).unwrap(), "18T WL 855 115");
        // the origin of zone 31 at the equator: column 5 of set A-H (zone 31: 30 mod 3 = 0) is E, row 0 is A
        assert_eq!(to_mgrs(3.0, 0.0, 1).unwrap(), "31N EA 0 0");
        // Rio de Janeiro lies in 23K PQ
        assert!(to_mgrs(-43.2, -22.9, 4).unwrap().starts_with("23K PQ "));
        assert!(to_mgrs(0.0, 85.0, 5).is_none());
    }

    #[test]
    fn mgrs_round_trip_to_a_metre() {
        for (lon, lat) in [
            (-43.123_456, -22.123_456),
            (-46.63, -23.55),
            (5.32, 60.39),
            (15.0, 78.0),
            (151.2, -33.9),
            (-74.0, 40.0),
            (-0.5, 0.0001),
            (-0.5, -0.0001),
            (179.9, -79.9),
            (30.0, 83.9),
            (12.3, 35.9999),
        ] {
            let s = to_mgrs(lon, lat, 5).unwrap();
            let (lon2, lat2) = parse_mgrs(&s).unwrap_or_else(|| panic!("{s} does not parse"));
            let (a, b) = (to_utm(lon, lat).unwrap(), to_utm(lon2, lat2).unwrap());
            // the corner of the metre cell: within it
            assert!(a.zone == b.zone, "{s}");
            assert!((a.easting - b.easting).abs() < 1.5 && (a.northing - b.northing).abs() < 1.5, "{s}: {a:?} {b:?}");
            // without spaces and in lower case
            assert_eq!(parse_mgrs(&s.replace(' ', "").to_lowercase()), Some((lon2, lat2)));
        }
    }

    #[test]
    fn mgrs_fewer_digits_is_the_corner() {
        let (lon, lat) = parse_mgrs("23K LP").unwrap();
        let u = to_utm(lon, lat).unwrap();
        assert!((u.easting - 300_000.0).abs() < 1e-3 && (u.northing - 7_300_000.0).abs() < 1e-3, "{u:?}");
        let (lon, lat) = parse_mgrs("23K LP 33 94").unwrap();
        let u = to_utm(lon, lat).unwrap();
        assert!((u.easting - 333_000.0).abs() < 1e-3 && (u.northing - 7_394_000.0).abs() < 1e-3, "{u:?}");
    }

    #[test]
    fn mgrs_rejects_garbage() {
        for bad in [
            "",
            "23K",
            "23K L",
            "23K LP 123",
            "23K LP 12345 6789",
            "23K LP 1234567890123",
            "0K LP 1 1",
            "61K LP",
            "23I LP",
            "23O LP",
            "23A LP",
            "23K LI",
            "23K LO",
            "23K AA",
            "23K LP 12a4",
            "123K LP",
            "K LP",
            "hello",
            "23S 46W",
            "23K 333000 7394000",
            "-22.1, -43.1",
        ] {
            assert!(parse_mgrs(bad).is_none(), "{bad:?} was read");
        }
    }

    #[test]
    fn decimal_and_dms() {
        assert_eq!(format_dd(-43.123_456_7, -22.123_456_7), "-22.123457, -43.123457");
        assert_eq!(format_dms(-43.123_44, -22.123_44), "22°07'24.4\"S 43°07'24.4\"W");
        assert_eq!(format_dms(10.5, 0.0), "0°00'00.0\"N 10°30'00.0\"E");
        // the seconds round up to 60: the minute carries, and the degree after it
        assert_eq!(format_dms(0.0, 10.0 + 59.0 / 60.0 + 59.99 / 3600.0), "11°00'00.0\"N 0°00'00.0\"E");
        assert_eq!(format_dms(10.0 + 59.97 / 3600.0, 59.999_99), "60°00'00.0\"N 10°01'00.0\"E");
        assert_eq!(format_dms(-179.999_999_9, 89.999_999_9), "90°00'00.0\"N 180°00'00.0\"W");
    }
}
