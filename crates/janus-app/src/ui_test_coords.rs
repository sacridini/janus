//! `--selftest-ui` stage 424 (it runs in the chain after the stretch modes' 423, on the same series, with the same
//! letters as the rest): the coordinates the map's menu copies and the status bar writes (coord_menu.rs). At the
//! series' centre pixel the entries hold decimal degrees, DMS, UTM, MGRS, the layer's CRS and the pixel; the decimal
//! one read back by Go to is the status bar's longitude and latitude to a micro-degree, the UTM and MGRS ones are
//! within 2 m of it; each format of the status bar gives its own text.

use std::time::Instant;

use super::UiTest;
use crate::app::State;
use crate::coord_menu::{coordinate_entries, status_parts};
use crate::navigation::{Place, parse_place};
use crate::settings::CoordFormat;
use janus_geo::coords;

impl State {
    pub(super) fn test_coords(&mut self, st: &mut UiTest, t0: Instant, ctx: &egui::Context) -> Option<i32> {
        let stage = st.stage;
        let fail = |what: &str| {
            println!("FAIL (stage {stage}): {what}");
            Some(1)
        };
        egui::Popup::close_all(ctx);
        let Some((w, h, gt)) = self.session.as_ref().map(|s| (s.info.width, s.info.height, s.info.geo_transform))
        else {
            return fail("a series should be active");
        };
        if self.map_view_mode() {
            return fail("a series should be active on its own map");
        }
        let (cx, cy) = (w / 2, h / 2);
        let at = [cx as f64 + 0.5, cy as f64 + 0.5];
        let point = self.click_point(at, Some((cx, cy)));
        let entries = coordinate_entries(&point);
        let find = |label: &str| entries.iter().find(|e| e.0 == label).map(|e| e.1.clone());
        if find("col row").as_deref() != Some(&format!("{cx} {cy}")) {
            return fail(&format!("the pixel entry should be '{cx} {cy}': {entries:?}"));
        }
        // the status bar's own route to the longitude and latitude
        let geo = gt.map(|g| (g[0] + at[0] * g[1] + at[1] * g[2], g[3] + at[0] * g[4] + at[1] * g[5]));
        let want = geo.and_then(|g| self.status_lon_lat(g));
        if point.lon_lat != want || point.geo != geo {
            return fail(&format!("the clicked point {point:?} should be the status bar's {geo:?} / {want:?}"));
        }
        let geographic = self.status_geographic();
        let mut note = String::from("no georeference: the pixel only");
        if let Some((lon, lat)) = want {
            let Some(dd) = find("lat, lon") else { return fail("no decimal entry") };
            let Some(dms) = find("DMS") else { return fail("no DMS entry") };
            if find(&point.crs).is_none() && find("x y").is_none() {
                return fail(&format!("no entry for the layer's CRS ({}): {entries:?}", point.crs));
            }
            match parse_place(&dd) {
                Ok(Place::LonLat(a, b)) if (a - lon).abs() < 1e-6 && (b - lat).abs() < 1e-6 => {}
                other => return fail(&format!("'{dd}' read back as {other:?}, not {lon} {lat}")),
            }
            if !dms.contains('°') {
                return fail(&format!("the DMS entry '{dms}' has no degree sign"));
            }
            match parse_place(&dms) {
                Ok(Place::LonLat(a, b)) if (a - lon).abs() < 2e-5 && (b - lat).abs() < 2e-5 => {}
                other => return fail(&format!("'{dms}' read back as {other:?}, not {lon} {lat}")),
            }
            if let Some(u) = coords::to_utm(lon, lat) {
                let (Some(utm), Some(mgrs)) = (find("UTM"), find("MGRS")) else {
                    return fail(&format!("UTM and MGRS entries expected at {lon} {lat}: {entries:?}"));
                };
                let code = if u.north { 32600 } else { 32700 } + u32::from(u.zone);
                match parse_place(&utm) {
                    Ok(Place::Xy(Some(c), x, y))
                        if c == code && (x - u.easting).abs() < 2.0 && (y - u.northing).abs() < 2.0 => {}
                    other => {
                        return fail(&format!("'{utm}' read back as {other:?}, not EPSG:{code} {u:?}"));
                    }
                }
                match parse_place(&mgrs) {
                    Ok(Place::LonLat(a, b)) => match coords::to_utm(a, b) {
                        Some(m)
                            if m.zone == u.zone
                                && (m.easting - u.easting).abs() < 2.0
                                && (m.northing - u.northing).abs() < 2.0 => {}
                        other => return fail(&format!("'{mgrs}' read back as {other:?}, not {u:?}")),
                    },
                    other => return fail(&format!("'{mgrs}' read back as {other:?}")),
                }
                note = format!("{dd} | {dms} | {utm} | {mgrs}");
            } else {
                note = format!("{dd} | {dms} (no UTM here)");
            }
            // the status bar's text in each format
            let format0 = self.settings.s.coord_format;
            for f in CoordFormat::ALL {
                self.settings.s.coord_format = f;
                let text: String = status_parts(f, geographic, geo.unwrap_or_default(), want)
                    .into_iter()
                    .map(|p| p.0)
                    .collect::<Vec<_>>()
                    .join(" | ");
                let marker = match (f, coords::to_utm(lon, lat)) {
                    (CoordFormat::Dms, _) => "°".to_string(),
                    (CoordFormat::Utm, Some(u)) => format!("UTM {}", u.zone),
                    (CoordFormat::Mgrs, Some(u)) => format!("MGRS {}", u.zone),
                    _ => "lon ".to_string(),
                };
                if !text.contains(&marker) {
                    self.settings.s.coord_format = format0;
                    return fail(&format!("the status bar in {} should hold '{marker}': '{text}'", f.label()));
                }
            }
            self.settings.s.coord_format = format0;
        }
        println!("[{:5.1} s] coordinates at the centre pixel ({cx}, {cy}): {note}", t0.elapsed().as_secs_f64());
        st.stage = 413; // the detached windows' geometry (413-419, ui_test_calc_detach.rs), then 299
        st.since = Some(Instant::now());
        st.frames = 0;
        None
    }
}
