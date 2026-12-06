//! Coordinates in the formats people paste: the map's right-click menu copies the point clicked (decimal degrees,
//! degrees minutes seconds, UTM, MGRS, the layer's CRS, the pixel), and the status bar writes the cursor's in the
//! format the settings choose. The arithmetic is janus-geo's `coords`.

use janus_geo::coords;

use crate::settings::CoordFormat;

/// A point of the map, as it was when it was clicked.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClickPoint {
    /// x and y in the layer's CRS (the map's, on a canvas); None without a georeference
    pub geo: Option<(f64, f64)>,
    /// longitude and latitude (WGS 84); None where there is no CRS to take them from
    pub lon_lat: Option<(f64, f64)>,
    /// the active layer's source pixel (none on a canvas, or off the layer)
    pub pixel: Option<(usize, usize)>,
    /// the CRS' code, or its name
    pub crs: String,
    /// the CRS' coordinates are degrees
    pub geographic: bool,
}

impl crate::app::State {
    /// The point of the map at source pixel `at` (fractional) of the active layer, as the menu keeps it: the same
    /// route as the status bar's (and the ruler's) coordinates, so it holds on the map in a vector layer's CRS and
    /// on vector layers alone too (their canvas has a geotransform and no pixels to point at). `inside`: the pixel,
    /// when the point is on the layer.
    pub(crate) fn click_point(&mut self, at: [f64; 2], inside: Option<(usize, usize)>) -> ClickPoint {
        let Some(info) = self.session.as_ref().map(|s| &s.info) else { return ClickPoint::default() };
        let geo = info.pixel_to_geo(at[0], at[1]).filter(|g| g.0.is_finite() && g.1.is_finite());
        let crs = if info.crs_authority.is_empty() { info.crs_name.clone() } else { info.crs_authority.clone() };
        let pixel = inside.filter(|_| !self.canvas_active());
        let lon_lat = geo.and_then(|g| self.status_lon_lat(g));
        ClickPoint { geo, lon_lat, pixel, crs, geographic: self.status_geographic() }
    }
}

/// What the menu offers to copy: a label and the text, in the order shown. The longitude and latitude's formats
/// first (UTM and MGRS only where they exist), then the layer's CRS, then the pixel.
pub fn coordinate_entries(p: &ClickPoint) -> Vec<(String, String)> {
    let mut out = Vec::new();
    if let Some((lon, lat)) = p.lon_lat {
        out.push(("lat, lon".to_string(), coords::format_dd(lon, lat)));
        out.push(("DMS".to_string(), coords::format_dms(lon, lat)));
        if let Some(u) = coords::to_utm(lon, lat) {
            out.push(("UTM".to_string(), coords::format_utm(&u)));
        }
        if let Some(m) = coords::to_mgrs(lon, lat, 5) {
            out.push(("MGRS".to_string(), m));
        }
    }
    if let Some((x, y)) = p.geo {
        let text = if p.geographic { format!("{x:.6} {y:.6}") } else { format!("{x:.2} {y:.2}") };
        out.push((if p.crs.is_empty() { "x y".to_string() } else { p.crs.clone() }, text));
    }
    if let Some((c, r)) = p.pixel {
        out.push(("col row".to_string(), format!("{c} {r}")));
    }
    out
}

/// What the status bar writes of the cursor's coordinates: pieces of text and a hover tip each (empty: none), for
/// `geo` in the layer's CRS and `lon_lat` in WGS 84. Auto is the layer's CRS and longitude and latitude; the others
/// write the longitude and latitude in their format (UTM and MGRS by decimal degrees where they do not exist) and,
/// with no longitude and latitude to take, the layer's coordinates.
pub fn status_parts(
    format: CoordFormat,
    geographic: bool,
    geo: (f64, f64),
    lon_lat: Option<(f64, f64)>,
) -> Vec<(String, &'static str)> {
    let decimal = |(lon, lat): (f64, f64)| format!("lon {lon:.6}  lat {lat:.6}");
    let mut out = Vec::new();
    match (format, lon_lat) {
        (CoordFormat::Auto, _) | (_, None) => {
            if geographic {
                out.push((decimal(geo), ""));
            } else {
                out.push((format!("x {:.2}  y {:.2}", geo.0, geo.1), ""));
                if let Some(ll) = lon_lat {
                    out.push((decimal(ll), "Longitude and latitude (WGS 84)"));
                }
            }
        }
        (CoordFormat::Decimal, Some(ll)) => out.push((decimal(ll), "Longitude and latitude (WGS 84)")),
        (CoordFormat::Dms, Some((lon, lat))) => {
            out.push((coords::format_dms(lon, lat), "Latitude and longitude (WGS 84)"));
        }
        (CoordFormat::Utm, Some((lon, lat))) => match coords::to_utm(lon, lat) {
            Some(u) => out.push((format!("UTM {}", coords::format_utm(&u)), "UTM zone, easting and northing (WGS 84)")),
            None => out.push((decimal((lon, lat)), "Longitude and latitude (WGS 84): no UTM here")),
        },
        (CoordFormat::Mgrs, Some((lon, lat))) => match coords::to_mgrs(lon, lat, 5) {
            Some(m) => out.push((format!("MGRS {m}"), "Military grid reference, to the metre (WGS 84)")),
            None => out.push((decimal((lon, lat)), "Longitude and latitude (WGS 84): no MGRS here")),
        },
    }
    out
}

/// The text the status bar's menu copies for the cursor's last point: its longitude and latitude in the chosen
/// format (Auto: decimal, as the map's menu gives it), else the layer's coordinates.
pub fn status_copy_text(format: CoordFormat, geo: (f64, f64), lon_lat: Option<(f64, f64)>, geographic: bool) -> String {
    let Some((lon, lat)) = lon_lat else {
        return if geographic { format!("{:.6} {:.6}", geo.0, geo.1) } else { format!("{:.2} {:.2}", geo.0, geo.1) };
    };
    match format {
        CoordFormat::Auto | CoordFormat::Decimal => coords::format_dd(lon, lat),
        CoordFormat::Dms => coords::format_dms(lon, lat),
        CoordFormat::Utm => {
            coords::to_utm(lon, lat).map_or_else(|| coords::format_dd(lon, lat), |u| coords::format_utm(&u))
        }
        CoordFormat::Mgrs => coords::to_mgrs(lon, lat, 5).unwrap_or_else(|| coords::format_dd(lon, lat)),
    }
}

/// The menu's "Copy coordinate" section: one button a format, which copies its text and closes the menu.
pub fn copy_section(ui: &mut egui::Ui, entries: &[(String, String)]) {
    if entries.is_empty() {
        return;
    }
    ui.weak("Copy coordinate");
    for (label, text) in entries {
        if ui.add(egui::Button::new(text).shortcut_text(label)).on_hover_text(format!("Copy {label}")).clicked() {
            ui.ctx().copy_text(text.clone());
            ui.close();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point() -> ClickPoint {
        let (lon, lat) = (-43.123_456, -22.123_456);
        let u = coords::to_utm(lon, lat).unwrap();
        ClickPoint {
            geo: Some((u.easting, u.northing)),
            lon_lat: Some((lon, lat)),
            pixel: Some((120, 80)),
            crs: "EPSG:32723".into(),
            geographic: false,
        }
    }

    #[test]
    fn entries_in_every_format() {
        let e = coordinate_entries(&point());
        let labels: Vec<&str> = e.iter().map(|(l, _)| l.as_str()).collect();
        assert_eq!(labels, ["lat, lon", "DMS", "UTM", "MGRS", "EPSG:32723", "col row"]);
        assert_eq!(e[0].1, "-22.123456, -43.123456");
        assert!(e[1].1.contains('°') && e[1].1.contains('S') && e[1].1.contains('W'), "{}", e[1].1);
        assert!(e[2].1.starts_with("23S "), "{}", e[2].1);
        assert!(e[3].1.starts_with("23K "), "{}", e[3].1);
        assert_eq!(e[5].1, "120 80");
    }

    #[test]
    fn entries_where_there_is_less() {
        // no georeference: only the pixel
        let p = ClickPoint { pixel: Some((3, 4)), ..Default::default() };
        assert_eq!(coordinate_entries(&p), [("col row".to_string(), "3 4".to_string())]);
        // on a canvas: no pixel; at the pole: no UTM or MGRS
        let p =
            ClickPoint { lon_lat: Some((10.0, 89.0)), geo: Some((10.0, 89.0)), geographic: true, ..Default::default() };
        let labels: Vec<String> = coordinate_entries(&p).into_iter().map(|e| e.0).collect();
        assert_eq!(labels, ["lat, lon", "DMS", "x y"]);
        assert!(coordinate_entries(&ClickPoint::default()).is_empty());
    }

    #[test]
    fn status_text_by_format() {
        let p = point();
        let (geo, ll) = (p.geo.unwrap(), p.lon_lat);
        let text = |f| status_parts(f, false, geo, ll).into_iter().map(|p| p.0).collect::<Vec<_>>();
        let auto = text(CoordFormat::Auto);
        assert!(auto.len() == 2 && auto[0].starts_with("x ") && auto[1].starts_with("lon "), "{auto:?}");
        assert!(text(CoordFormat::Decimal)[0].starts_with("lon -43.123456"));
        assert!(text(CoordFormat::Dms)[0].contains('°'));
        assert!(text(CoordFormat::Utm)[0].starts_with("UTM 23S "));
        assert!(text(CoordFormat::Mgrs)[0].starts_with("MGRS 23K "));
        // no UTM at the pole: decimal degrees; no longitude and latitude: the layer's coordinates
        assert!(status_parts(CoordFormat::Utm, true, (0.0, 89.0), Some((0.0, 89.0)))[0].0.starts_with("lon "));
        assert!(status_parts(CoordFormat::Dms, false, (5.0, 6.0), None)[0].0.starts_with("x 5.00"));
        assert_eq!(status_copy_text(CoordFormat::Utm, geo, ll, false), coordinate_entries(&p)[2].1);
        assert_eq!(status_copy_text(CoordFormat::Auto, geo, None, false), format!("{:.2} {:.2}", geo.0, geo.1));
    }
}
