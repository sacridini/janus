//! File > Search STAC catalog (janus_cube::stac): a catalog's collection searched over the visible area, the ROI or
//! a box of longitudes and latitudes, between two dates, below a cloud cover; its dates and bands picked; the series
//! opened in place (a VRT per date, read as the map needs it), downloaded as GeoTIFFs, or downloaded as a composite
//! (janus_zeit::composite: one image of the dates, or one a year, by the best available pixel, the greenest, the
//! medoid or the median; the best available pixel and the greenest read the bands of the dates that win only). All
//! are jobs of Tools > Tasks, like the embeddings' download, the layer added when it is ready.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use egui::{Ui, vec2};
use janus_cube::stac::{self, BandChoice, CATALOGS, DateGroup, Item, Orbit, Search};
use janus_cube::stac_vrt::{self, BuildSpec};
use janus_zeit::composite::{CompOptions, Method};

use crate::app::State;
use crate::emb_download::EmbDownload;
use crate::theme;
use crate::zeit::{Job, JobLog, JobState, JobStatus};

/// Cell sizes offered (0: the finest of the bands).
const RESOLUTIONS: [f64; 7] = [0.0, 10.0, 20.0, 30.0, 60.0, 100.0, 250.0];
/// at most this many items in a search
const MAX_ITEMS: usize = 2000;

/// What a STAC job makes of the dates ticked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobKind {
    /// a VRT per date, read in place
    Open,
    /// a COG per date
    Download,
    /// a composite of the dates (one, or one a year)
    Composite,
}

/// The composite's choices.
#[derive(Clone, Debug, PartialEq)]
pub struct CompUi {
    /// index into Method::ALL
    pub method: usize,
    /// one composite a year (else one of all the dates ticked)
    pub yearly: bool,
    /// the best available pixel's target day, "MM-DD" ("": the middle of the dates)
    pub target: String,
    pub sigma: f64,
    /// metres to a cloud at which its score is 0 and 1
    pub near: f64,
    pub far: f64,
    /// weights: day of the year, distance to clouds, sensor, scene's cover
    pub weights: [f64; 4],
    pub info: bool,
    /// the classes of the quality band that mask (default: cloud, shadow, cirrus and snow)
    pub qa_mask: janus_cube::QaMask,
}

impl Default for CompUi {
    fn default() -> Self {
        CompUi {
            method: 0,
            yearly: false,
            target: String::new(),
            sigma: 30.0,
            near: 30.0,
            far: 1500.0,
            weights: [0.3, 0.5, 0.1, 0.1],
            info: true,
            qa_mask: janus_cube::QaMask::DEFAULT,
        }
    }
}

/// The best available pixel's settings of the window's choices (cloud distances in metres).
fn bap_options(c: &CompUi, target: f64) -> janus_zeit::composite::BapOptions {
    janus_zeit::composite::BapOptions {
        target_doy: target,
        doy_sigma: c.sigma,
        cloud_min: c.near,
        cloud_max: c.far,
        w_doy: c.weights[0],
        w_cloud: c.weights[1],
        w_sensor: c.weights[2],
        w_cover: c.weights[3],
    }
}

/// The red and NIR bands (1-based, 0 none) among the bands, by their labels.
fn red_nir(bands: &[BandChoice]) -> (i32, i32) {
    let find = |p: &dyn Fn(&str) -> bool| bands.iter().position(|b| p(&b.label)).map_or(0, |i| i as i32 + 1);
    (find(&|l| l == "Red" || l.starts_with("Red (")), find(&|l| l == "NIR" || l.starts_with("NIR (")))
}

/// "MM-DD" as a day of the year (in a year that is not a leap year).
fn parse_month_day(s: &str) -> Option<f64> {
    let (m, d) = s.trim().split_once('-')?;
    let (m, d): (u32, u32) = (m.parse().ok()?, d.parse().ok()?);
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    let first = janus_cube::dates::days_from_civil(2001, m, 1);
    Some((first - janus_cube::dates::days_from_civil(2001, 1, 1)) as f64 + f64::from(d))
}

/// A day of the year as "MM-DD".
fn month_day(doy: f64) -> String {
    let d = janus_cube::dates::days_from_civil(2001, 1, 1) + doy.round().clamp(1.0, 365.0) as i64 - 1;
    let (_, m, dd) = janus_cube::dates::civil_from_days(d);
    format!("{m:02}-{dd:02}")
}

struct Searching {
    rx: Receiver<Result<Vec<Item>, String>>,
    cancel: Arc<AtomicBool>,
    count: Arc<AtomicUsize>,
    started: Instant,
    search: Search,
}

impl Drop for Searching {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

type Listing = Result<Vec<(String, String)>, String>;

/// The window's choices, the search under way and its results.
pub struct StacUi {
    pub show: bool,
    /// one of CATALOGS, or CATALOGS.len(): a custom URL
    pub catalog: usize,
    pub custom_url: String,
    pub collection: String,
    /// each catalog's collections, listed when asked
    listed: HashMap<String, Listing>,
    listing: Option<(String, Receiver<Listing>)>,
    /// 0 the visible area, 1 the ROI, 2 a box of longitudes and latitudes
    pub area: usize,
    /// west, south, east, north
    pub bbox: [f64; 4],
    pub start: String,
    pub end: String,
    pub max_cloud: f64,
    pub res: usize,
    searching: Option<Searching>,
    pub items: Vec<Item>,
    /// the search the items answer
    pub searched: Option<Search>,
    pub error: String,
    pub bands: Vec<(BandChoice, bool)>,
    pub dates: Vec<(DateGroup, bool)>,
    /// a radar's passes over the area (sat:orbit_state, sat:relative_orbit), the most scenes first
    pub orbits: Vec<Orbit>,
    /// the pass kept (orbits.len(): all of them)
    pub orbit: usize,
    /// a search to start (--stac)
    start_pending: bool,
    /// its series opened once found (--stac-open)
    pub open_after: bool,
    pub comp: CompUi,
    /// its composite downloaded once found (--stac-composite)
    pub composite_after: bool,
    pub bdc_access_key: String,
    pub cdse_access_key: String,
    pub cdse_secret_key: String,
}

/// "YYYY-MM-DD" of a day `back` days before today.
fn day_text(back: i64) -> String {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
    janus_cube::dates::format_date(now - back as f64 * 86400.0, janus_cube::TimeGranularity::Day)
}

impl Default for StacUi {
    fn default() -> Self {
        StacUi {
            show: false,
            catalog: 0,
            custom_url: String::new(),
            collection: CATALOGS[0].collections[0].id.into(),
            listed: HashMap::new(),
            listing: None,
            area: 0,
            bbox: [-63.0, -10.0, -62.9, -9.9],
            start: day_text(365),
            end: day_text(0),
            max_cloud: 30.0,
            res: 0,
            searching: None,
            items: Vec::new(),
            searched: None,
            error: String::new(),
            bands: Vec::new(),
            dates: Vec::new(),
            orbits: Vec::new(),
            orbit: 0,
            start_pending: false,
            open_after: false,
            comp: CompUi::default(),
            composite_after: false,
            bdc_access_key: String::new(),
            cdse_access_key: String::new(),
            cdse_secret_key: String::new(),
        }
    }
}

impl StacUi {
    /// Marks any active STAC catalog search as cancelled.
    pub(crate) fn cancel_search(&self) {
        if let Some(s) = &self.searching {
            s.cancel.store(true, Ordering::Relaxed);
        }
    }

    /// True while a STAC catalog search thread is still active.
    pub(crate) fn is_searching(&self) -> bool {
        self.searching.is_some()
    }
}

impl StacUi {
    pub fn from_settings(settings: &crate::settings::Settings) -> Self {
        StacUi {
            bdc_access_key: settings.bdc_access_key.clone(),
            cdse_access_key: settings.cdse_access_key.clone(),
            cdse_secret_key: settings.cdse_secret_key.clone(),
            ..Default::default()
        }
    }

    /// --stac CATALOG;COLLECTION;W,S,E,N;START;END[;CLOUD]: the window open with these choices, its search started.
    pub fn apply_option(&mut self, spec: &str) -> Result<(), String> {
        let p: Vec<&str> = spec.split(';').map(str::trim).collect();
        if p.len() < 5 {
            return Err("CATALOG;COLLECTION;W,S,E,N;START;END[;CLOUD]".into());
        }
        match CATALOGS.iter().position(|c| c.id == p[0]) {
            Some(i) => self.catalog = i,
            None => (self.catalog, self.custom_url) = (CATALOGS.len(), p[0].to_string()),
        }
        self.collection = p[1].to_string();
        let b: Vec<f64> = p[2].split(',').filter_map(|v| v.trim().parse().ok()).collect();
        if b.len() != 4 {
            return Err("the box as W,S,E,N".into());
        }
        self.bbox = [b[0], b[1], b[2], b[3]];
        self.area = 2;
        (self.start, self.end) = (p[3].to_string(), p[4].to_string());
        if let Some(c) = p.get(5).and_then(|c| c.parse().ok()) {
            self.max_cloud = c;
        }
        self.show = true;
        self.start_pending = true;
        Ok(())
    }

    /// --stac-composite METHOD[;yearly][;mask=CLASSES]: the composite's method (bap, greenest, medoid, median), one a
    /// year if said, and the classes of the quality band that mask (cloud, shadow, cirrus, snow, water joined by
    /// commas, or none; default cloud,shadow,cirrus,snow).
    pub fn apply_composite_option(&mut self, spec: &str) -> Result<(), String> {
        let mut p = spec.split(';').map(str::trim);
        let m = p.next().unwrap_or("bap");
        let method = Method::ALL
            .iter()
            .position(|x| x.id() == m)
            .ok_or_else(|| format!("{m}: bap, greenest, medoid or median"))?;
        let (mut yearly, mut mask) = (false, janus_cube::QaMask::DEFAULT);
        for o in p.filter(|o| !o.is_empty()) {
            if o == "yearly" {
                yearly = true;
            } else if let Some(c) = o.strip_prefix("mask=") {
                mask = janus_cube::QaMask::parse(c).map_err(|e| format!("mask: {e}"))?;
            } else {
                return Err(format!("{o}: after the method, yearly or mask=cloud,shadow,cirrus,snow,water (or none)"));
            }
        }
        self.comp.method = method;
        self.comp.yearly = yearly;
        self.comp.qa_mask = mask;
        self.composite_after = true;
        Ok(())
    }

    /// The target day of the dates ticked: typed, else the middle of their span within a year (else July 2nd).
    fn target_doy(&self) -> f64 {
        if let Some(d) = parse_month_day(&self.comp.target) {
            return d;
        }
        let ticked: Vec<i64> = self.dates.iter().filter(|d| d.1).map(|d| d.0.day).collect();
        let (Some(&a), Some(&b)) = (ticked.iter().min(), ticked.iter().max()) else { return 183.0 };
        if b - a > 365 {
            return 183.0;
        }
        let mid = (a + b) / 2;
        let (y, _, _) = janus_cube::dates::civil_from_days(mid);
        (mid - janus_cube::dates::days_from_civil(y, 1, 1) + 1) as f64
    }

    /// Nothing under way: the search answered (or none was asked for).
    pub fn settled(&self) -> bool {
        !self.start_pending && self.searching.is_none() && self.listing.is_none()
    }

    /// The dates of the items of the pass kept (all the items without passes), all ticked.
    pub(crate) fn regroup(&mut self) {
        let groups = match self.orbits.get(self.orbit) {
            Some(o) => stac::group_by_day_of(&self.items, &o.items),
            None => stac::group_by_day(&self.items),
        };
        self.dates = groups.into_iter().map(|g| (g, true)).collect();
    }

    fn url(&self) -> String {
        CATALOGS.get(self.catalog).map_or_else(|| self.custom_url.trim().to_string(), |c| c.url.to_string())
    }

    fn preset(&self) -> Option<&'static stac::Collection> {
        CATALOGS.get(self.catalog)?.collections.iter().find(|c| c.id == self.collection)
    }

    /// The layer's name: the collection and the catalog.
    fn series_name(&self, s: &Search) -> String {
        let collection = CATALOGS
            .iter()
            .flat_map(|c| c.collections.iter())
            .find(|c| c.id == s.collection)
            .map_or(s.collection.clone(), |c| c.name.to_string());
        let catalog = CATALOGS.iter().find(|c| c.url == s.url).map_or_else(
            || s.url.split('/').nth(2).unwrap_or(&s.url).to_string(),
            |c| c.name.split(" (").next().unwrap_or(c.name).to_string(),
        );
        format!("{collection} ({catalog})")
    }
}

impl State {
    pub(crate) fn stac_window(&mut self, ctx: &egui::Context) {
        if !self.stac.show {
            return;
        }
        let mut open = true;
        crate::panels::fitted_window("Search STAC catalog", ctx, 480.0)
            .id(egui::Id::new("stac window"))
            .open(&mut open)
            .show(ctx, |ui| crate::panels::fitted_body(ui, |ui| self.stac_ui(ui)));
        self.stac.show = open;
    }

    /// Searches and listings that answered.
    pub(crate) fn pump_stac(&mut self, ctx: &egui::Context) {
        if self.stac.start_pending {
            self.stac.start_pending = false;
            self.start_stac_search(ctx);
        }
        if self.stac.open_after && self.stac.searching.is_none() && !self.stac.start_pending {
            self.stac.open_after = false;
            if !self.stac.items.is_empty() {
                self.start_stac_job(JobKind::Open, ctx);
            }
        }
        if self.stac.composite_after && self.stac.searching.is_none() && !self.stac.start_pending {
            self.stac.composite_after = false;
            if !self.stac.items.is_empty() {
                self.start_stac_job(JobKind::Composite, ctx);
            }
        }
        let s = &mut self.stac;
        if let Some((url, rx)) = &s.listing
            && let Ok(r) = rx.try_recv()
        {
            s.listed.insert(url.clone(), r);
            s.listing = None;
        }
        let Some(sr) = &s.searching else { return };
        match sr.rx.try_recv() {
            Ok(r) => {
                let search = sr.search.clone();
                s.searching = None;
                match r {
                    Ok(items) => {
                        let choices = stac::band_choices(&items);
                        let on = stac::default_bands(&choices, s.preset().map(|p| p.bands));
                        s.bands = choices.into_iter().map(|c| (c.clone(), on.contains(&c.key))).collect();
                        s.error = if items.is_empty() {
                            "nothing found: another area, more dates or more clouds".into()
                        } else {
                            String::new()
                        };
                        s.items = items;
                        s.searched = Some(search);
                        // a radar's most frequent pass: one geometry through the series
                        s.orbits = stac::orbits(&s.items);
                        s.orbit = 0;
                        s.regroup();
                    }
                    Err(e) if e == "cancelled" => {}
                    Err(e) => s.error = e,
                }
            }
            Err(_) => ctx.request_repaint_after(std::time::Duration::from_millis(200)),
        }
    }

    /// The area searched (longitude, latitude), and its size in metres.
    fn stac_bounds(&self) -> Result<([f64; 4], f64, f64), String> {
        let s = &self.stac;
        if s.area < 2 {
            return self.embedding_bounds(s.area);
        }
        let b = s.bbox;
        if !(b[0] < b[2] && b[1] < b[3] && b[0] >= -180.0 && b[2] <= 180.0 && b[1] >= -90.0 && b[3] <= 90.0) {
            return Err("the box needs west < east and south < north (degrees)".into());
        }
        let lat = 0.5 * (b[1] + b[3]) * std::f64::consts::PI / 180.0;
        Ok((b, (b[2] - b[0]) * 111_320.0 * lat.cos(), (b[3] - b[1]) * 110_574.0))
    }

    fn start_stac_search(&mut self, ctx: &egui::Context) {
        let (bbox, _, _) = match self.stac_bounds() {
            Ok(b) => b,
            Err(e) => {
                self.stac.error = e;
                return;
            }
        };
        let s = &mut self.stac;
        let search = Search {
            url: s.url(),
            collection: s.collection.trim().to_string(),
            bbox,
            start: s.start.trim().to_string(),
            end: s.end.trim().to_string(),
            max_cloud: (s.max_cloud < 100.0 && stac::has_clouds(&s.collection)).then_some(s.max_cloud),
            max_items: MAX_ITEMS,
        };
        let (tx, rx) = std::sync::mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let count = Arc::new(AtomicUsize::new(0));
        let (q, cn, ct, c) = (search.clone(), cancel.clone(), count.clone(), ctx.clone());
        janus_gdal::thread::Builder::new()
            .name("stac search".into())
            .spawn(move || {
                let r = stac::search(
                    &q,
                    &|n| {
                        ct.store(n, Ordering::Relaxed);
                        c.request_repaint();
                    },
                    &cn,
                );
                let _ = tx.send(r);
                c.request_repaint();
            })
            .ok();
        s.error.clear();
        s.searching = Some(Searching { rx, cancel, count, started: Instant::now(), search });
    }

    /// The series of the dates and bands ticked: built (and downloaded, or composited) in a job, the layer added when
    /// it is ready.
    fn start_stac_job(&mut self, kind: JobKind, ctx: &egui::Context) {
        let download = kind == JobKind::Download;
        let s = &self.stac;
        let Some(search) = s.searched.clone() else { return };
        let bands: Vec<BandChoice> = s.bands.iter().filter(|b| b.1).map(|b| b.0.clone()).collect();
        let items: Vec<Item> =
            s.dates.iter().filter(|d| d.1).flat_map(|d| d.0.items.iter().map(|&i| s.items[i].clone())).collect();
        let n_dates = s.dates.iter().filter(|d| d.1).count();
        let orbit = s.orbits.get(s.orbit).map(Orbit::label);
        // a radar's series shown in dB (VV) as it opens
        let sel = stac::display_index(&search.collection).and_then(janus_cube::calc::indices::find).map(|ix| {
            janus_cube::BandSelection {
                expr: janus_cube::calc::ExprId::intern(&ix.name, &ix.formula),
                chosen: true,
                ..Default::default()
            }
        });
        let res = RESOLUTIONS[s.res.min(RESOLUTIONS.len() - 1)];
        let name = s.series_name(&search);
        let first = s.dates.iter().find(|d| d.1).map(|d| d.0.day).unwrap_or(0);
        let last = s.dates.iter().rev().find(|d| d.1).map(|d| d.0.day).unwrap_or(0);
        let day = |d: i64| janus_cube::dates::format_date(d as f64 * 86400.0, janus_cube::TimeGranularity::Day);
        let folder = self.results_dir().join("stac").join(format!(
            "{}_{}_{}_{}",
            stac_vrt::sanitize(&search.collection),
            day(first),
            day(last),
            crate::zeit::timestamp()
        ));
        if let Err(e) = std::fs::create_dir_all(&folder) {
            self.error_popup = Some(format!("could not create {}: {e}", folder.display()));
            return;
        }
        let comp = (kind == JobKind::Composite).then(|| self.composite_options(&bands, &items));
        let verb = match kind {
            JobKind::Open => "STAC".to_string(),
            JobKind::Download => "Download".to_string(),
            JobKind::Composite => format!("Composite ({})", Method::ALL[s.comp.method.min(3)].label()),
        };
        let title = format!("{verb} {name}: {n_dates} dates, {} bands", bands.len());
        let spec = BuildSpec {
            items,
            bands,
            bbox: search.bbox,
            res: (res > 0.0).then_some(res),
            dir: if kind == JobKind::Open { folder.clone() } else { folder.join("vrt") },
            planetary: stac::is_planetary(&search.url),
            bdc_token: stac::is_bdc(&search.url).then(|| s.bdc_access_key.clone()).filter(|t| !t.trim().is_empty()),
            cdse: stac::is_cdse(&search.url),
            cdse_access_key: stac::is_cdse(&search.url)
                .then(|| s.cdse_access_key.clone())
                .filter(|k| !k.trim().is_empty()),
            cdse_secret_key: stac::is_cdse(&search.url)
                .then(|| s.cdse_secret_key.clone())
                .filter(|k| !k.trim().is_empty()),
        };
        let log = JobLog { path: folder.join("job.log"), t0: Instant::now() };
        log.write(&format!(
            "=== {} job: {title}\ncatalog: {}\ncollection: {}\nbbox: {:?}\ndates: {} to {} ({n_dates})\nbands: {}\n\
             cells: {}\noutput: {}\n",
            crate::zeit::timestamp_text(),
            search.url,
            search.collection,
            search.bbox,
            day(first),
            day(last),
            spec.bands.iter().map(|b| b.key.as_str()).collect::<Vec<_>>().join(", "),
            if res > 0.0 { format!("{res} m") } else { "the finest of the bands".into() },
            folder.display()
        ));
        if let Some(o) = &orbit {
            log.line(&format!("pass: {o}"));
        }
        if let Some(c) = &comp {
            log.line(&format!(
                "composite: {}, {}; bands {:?} ({}), quality band {} ({}){}",
                c.method.label(),
                if c.step.is_some() { "one a year" } else { "one of every date" },
                c.bands,
                c.names.join(", "),
                c.qa_band,
                c.qa_rule.label(),
                if c.method == Method::Bap {
                    format!(
                        "; target day {} (+- {} days), clouds {} to {} m, weights doy {} cloud {} sensor {} cover {}",
                        month_day(c.bap.target_doy),
                        c.bap.doy_sigma,
                        c.bap.cloud_min,
                        c.bap.cloud_max,
                        c.bap.w_doy,
                        c.bap.w_cloud,
                        c.bap.w_sensor,
                        c.bap.w_cover
                    )
                } else {
                    String::new()
                }
            ));
        }
        let log_path = log.path.to_string_lossy().into_owned();
        let status = Arc::new(Mutex::new(JobStatus {
            state: JobState::Running,
            progress: 0.0,
            message: "starting".into(),
            error: String::new(),
            result: None,
            seconds: 0.0,
        }));
        let cancel = Arc::new(AtomicBool::new(false));
        let (st, cn, c, out) = (status.clone(), cancel.clone(), ctx.clone(), folder.clone());
        janus_gdal::thread::Builder::new()
            .name("stac series".into())
            .spawn(move || {
                let t0 = Instant::now();
                let logged = Mutex::new((-1.0, -1.0));
                let progress = |f: f64, m: &str| {
                    {
                        let mut s = st.lock().unwrap();
                        (s.progress, s.message) = (f, m.to_string());
                    }
                    let now = t0.elapsed().as_secs_f64();
                    let mut l = logged.lock().unwrap();
                    if l.0 < 0.0 || f >= 1.0 || f - l.0 >= 0.1 || now - l.1 >= 5.0 {
                        log.line(&format!("{:3.0}%  {m}", f * 100.0));
                        *l = (f, now);
                    }
                    c.request_repaint();
                };
                // a download or a composite waits its turn in the line of downloads (Settings: at once); opening
                // in place reads only the grids
                let turn = if kind == JobKind::Open {
                    Ok(None)
                } else {
                    let r = crate::downloads::turn(&st, &cn).map(Some);
                    if r.is_ok() && t0.elapsed().as_secs_f64() > 1.0 {
                        log.line(&format!("waited {:.0} s in the line of downloads", t0.elapsed().as_secs_f64()));
                    }
                    r
                };
                // a download builds the VRTs first (a tenth of the job), then reads them whole
                let split = if kind == JobKind::Open { 1.0 } else { 0.1 };
                let r = turn.and_then(|_turn| {
                    stac_vrt::build(&spec, &|f, m| progress(f * split, m), &cn).and_then(|built| {
                        log.line(&format!(
                            "grid: {} x {} cells of {} in {}{}",
                            built.grid.w,
                            built.grid.h,
                            built.grid.gt[1],
                            if built.grid.crs.len() > 40 { "its WKT" } else { &built.grid.crs },
                            if built.warped > 0 {
                                format!(", {} items warped onto it", built.warped)
                            } else {
                                String::new()
                            }
                        ));
                        let rest = |f: f64, m: &str| progress(split + (1.0 - split) * f, m);
                        match (&comp, download) {
                            (Some(c), _) => {
                                if cn.load(Ordering::Relaxed) {
                                    return Err("cancelled".into());
                                }
                                let info = janus_cube::open_cube(&built.files, &janus_cube::BandSelection::default())?;
                                let r = janus_zeit::composite::composite(&Arc::new(info), c, &out, &rest, &cn)?;
                                log.line(&format!(
                                    "read {:.1} of the {:.1} million pixels every date's bands would need ({:.0}%){}",
                                    r.reads as f64 / 1e6,
                                    r.full_reads as f64 / 1e6,
                                    100.0 * r.reads as f64 / r.full_reads.max(1) as f64,
                                    if r.failed > 0 {
                                        format!("; {} not read (left out)", r.failed)
                                    } else {
                                        String::new()
                                    }
                                ));
                                for f in &r.info_files {
                                    log.line(&format!("info: {f}"));
                                }
                                Ok(r.files)
                            }
                            (None, true) => stac_vrt::download(&built.files, &out, &rest, &cn),
                            (None, false) => Ok(built.files),
                        }
                    })
                });
                let mut s = st.lock().unwrap();
                s.seconds = t0.elapsed().as_secs_f64();
                match r {
                    Ok(files) => {
                        for f in &files {
                            log.line(&format!("output: {f}"));
                        }
                        log.line("done");
                        (s.state, s.progress) = (JobState::Done, 1.0);
                    }
                    Err(e) if e == "cancelled" => {
                        log.line("cancelled");
                        s.state = JobState::Cancelled;
                    }
                    Err(e) => {
                        log.line(&format!("error: {e}"));
                        log.line("failed");
                        (s.state, s.error) = (JobState::Failed, e);
                    }
                }
                c.request_repaint();
            })
            .ok();
        let folder = folder.to_string_lossy().into_owned();
        self.zeit.jobs.push(Job {
            title: title.clone(),
            tool: "stac".into(),
            cube: 0,
            output_dir: folder.clone(),
            log_path,
            started: Instant::now(),
            status: status.clone(),
            cancel,
            loaded: true, // nothing for the Zeit results to load
        });
        self.emb_downloads.push(EmbDownload {
            title: match kind {
                JobKind::Open => name.clone(),
                JobKind::Download => format!("Download {name}"),
                JobKind::Composite => format!("Composite of {name}"),
            },
            status,
            started: Instant::now(),
            folder,
            name: Some(name),
            keep_active: false,
            sel,
            opened: false,
            ended: None,
        });
    }

    /// The Composite section: one image of the dates ticked (or one a year), its method and score, its button.
    fn stac_composite_ui(&mut self, ui: &mut Ui, w: f32, can: bool) {
        let ctx = ui.ctx().clone();
        crate::panels::section(ui, "Composite");
        let auto = month_day(self.stac.target_doy());
        let s = &mut self.stac;
        let ticked: Vec<BandChoice> = s.bands.iter().filter(|b| b.1).map(|b| b.0.clone()).collect();
        let has_qa = ticked.iter().any(|b| b.quality != janus_cube::QaRule::None);
        let (red, nir) = red_nir(&ticked);
        let reflectances = ticked.iter().filter(|b| b.quality == janus_cube::QaRule::None).count();
        let c = &mut s.comp;
        ui.add(
            egui::Label::new(
                "One image of the dates ticked (or one a year) instead of the series: each pixel from the date \
                 that suits it best.",
            )
            .wrap(),
        );
        let method = Method::ALL[c.method.min(3)];
        ui.horizontal(|ui| {
            ui.label("Method");
            egui::ComboBox::from_id_salt("stac composite method").selected_text(method.label()).show_ui(ui, |ui| {
                let tips = [
                    "Each pixel's clear observation of the highest score: its day near the target day, far from\n\
                     clouds and shadows, its sensor, its scene's cloud cover (Griffiths et al. 2013, White et al.\n\
                     2014). Every band from one date. The quality band of every date is read first, then the\n\
                     bands of the dates that win only: most of the series is never downloaded.",
                    "Each pixel's clear observation of the highest NDVI (Earth Engine's qualityMosaic): the peak\n\
                     of the season. Reads the red, NIR and quality bands of every date, the others of the winners.",
                    "The clear observation nearest the bands' medians: a typical date, every band from it. Reads\n\
                     every date's bands.",
                    "Each band's median of the clear observations. Reads every date's bands.",
                ];
                for (i, m) in Method::ALL.iter().enumerate() {
                    ui.selectable_value(&mut c.method, i, m.label()).on_hover_text(tips[i]);
                }
            });
        });
        ui.horizontal(|ui| {
            ui.radio_value(&mut c.yearly, false, "One of all the dates");
            ui.radio_value(&mut c.yearly, true, "One a year")
                .on_hover_text("A composite of each calendar year's dates (search the same season of several years)");
        });
        if has_qa {
            ui.weak("Mask these classes of the quality band");
            crate::panels::qa_mask_checkboxes(ui, &mut c.qa_mask);
        }
        if method == Method::Bap {
            ui.horizontal(|ui| {
                ui.label("Target day");
                ui.add(
                    egui::TextEdit::singleline(&mut c.target)
                        .hint_text(auto.clone())
                        .desired_width(crate::fit::text_width(ui, "00-00", egui::TextStyle::Body) + 8.0),
                )
                .on_hover_text(format!(
                    "MM-DD: the day of the year the composite aims at (empty: {auto}, the middle of the dates)"
                ));
                ui.label("+-");
                ui.add(egui::DragValue::new(&mut c.sigma).range(3.0..=180.0).speed(1.0).suffix(" days"))
                    .on_hover_text("Days from the target at which the day's score falls to 0.61 (a Gaussian)");
            });
            if !c.target.trim().is_empty() && parse_month_day(&c.target).is_none() {
                ui.colored_label(theme::warning(), "the target day as MM-DD");
            }
            ui.horizontal(|ui| {
                ui.label("Clouds");
                ui.add(egui::DragValue::new(&mut c.near).range(0.0..=10000.0).speed(10.0).suffix(" m"));
                ui.label("to");
                ui.add(egui::DragValue::new(&mut c.far).range(10.0..=20000.0).speed(10.0).suffix(" m"));
            })
            .response
            .on_hover_text(
                "A pixel this near the nearest cloud or shadow of its date scores 0 for it, this far\n\
                 or farther 1 (linear between; a date without clouds scores 1)",
            );
            c.far = c.far.max(c.near + 10.0);
            egui::CollapsingHeader::new("Weights of the score").id_salt("stac bap weights").show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    for (k, (label, tip)) in [
                        ("day", "Near the target day"),
                        ("clouds", "Far from clouds and shadows"),
                        ("sensor", "Its sensor: Landsat 7 after its scan line corrector failed (2003) scores 0.5"),
                        ("cover", "Its scene's cloud cover: 1 - eo:cloud_cover"),
                    ]
                    .iter()
                    .enumerate()
                    {
                        ui.label(*label);
                        ui.add(egui::DragValue::new(&mut c.weights[k]).range(0.0..=1.0).speed(0.01).fixed_decimals(2))
                            .on_hover_text(*tip);
                    }
                    if ui.small_button("Defaults").clicked() {
                        c.weights = CompUi::default().weights;
                    }
                });
            });
        }
        ui.checkbox(&mut c.info, "The date, score and clear observations of each pixel").on_hover_text(
            "A second GeoTIFF per composite in its info folder: year, day of the year, score, clear dates",
        );
        let mut why = None;
        if !can {
            why = Some("");
        } else if reflectances == 0 {
            why = Some("tick a band besides the quality band");
        } else if method == Method::Greenest && (red == 0 || nir == 0) {
            why = Some("the greenest needs the red and NIR bands ticked");
        } else if method == Method::Bap && c.weights.iter().all(|&w| w <= 0.0) {
            why = Some("a weight at least above 0");
        } else if method == Method::Bap && !c.target.trim().is_empty() && parse_month_day(&c.target).is_none() {
            why = Some("the target day as MM-DD");
        }
        if !has_qa && why.is_none() {
            ui.colored_label(theme::warning(), "no quality band ticked: clouds, shadows and snow are not masked");
        }
        let label = format!("Download the composite ({})", method.label().to_lowercase());
        if ui
            .add_enabled(why.is_none(), crate::theme::primary_button(&label).min_size(vec2(w, 0.0)))
            .on_hover_text(
                "The composite written as cloud-optimized GeoTIFFs (one, or one a year) and opened as a layer.\n\
                 Progress in Tools > Tasks.",
            )
            .clicked()
        {
            self.start_stac_job(JobKind::Composite, &ctx);
        }
        if let Some(w) = why.filter(|w| !w.is_empty()) {
            ui.colored_label(theme::warning(), w);
        }
    }

    /// The composite of the bands and items ticked: its bands (the reflectances, the quality band apart), each date's
    /// sensor and cover scores (the dates as stac_vrt::build makes them: the items' days in order).
    fn composite_options(&self, bands: &[BandChoice], items: &[Item]) -> CompOptions {
        let s = &self.stac;
        let c = &s.comp;
        let (mut idx, mut names) = (Vec::new(), Vec::new());
        let (mut qa_band, mut qa_rule) = (0, janus_cube::QaRule::None);
        for (i, b) in bands.iter().enumerate() {
            if b.quality != janus_cube::QaRule::None {
                if qa_band == 0 {
                    (qa_band, qa_rule) = (i as i32 + 1, b.quality);
                }
            } else {
                idx.push(i as i32 + 1);
                names.push(b.label.clone());
            }
        }
        let red = red_nir(bands).0;
        let nir = red_nir(bands).1;
        let groups = stac::group_by_day(items);
        let sensor = groups
            .iter()
            .map(|g| {
                let v: Vec<f64> =
                    g.items.iter().map(|&i| janus_zeit::composite::sensor_score(&items[i].platform, g.day)).collect();
                v.iter().sum::<f64>() / v.len().max(1) as f64
            })
            .collect();
        let cover = groups.iter().map(|g| g.cloud.map_or(1.0, |c| 1.0 - c.clamp(0.0, 100.0) / 100.0)).collect();
        CompOptions {
            method: Method::ALL[c.method.min(3)],
            step: c.yearly.then_some(janus_zeit::regularize::Step::Year),
            bands: idx,
            names,
            qa_band,
            qa_rule,
            qa_mask: c.qa_mask,
            red,
            nir,
            bap: bap_options(c, s.target_doy()),
            sensor,
            cover,
            info: c.info,
            window: None,
            block: 1024,
            threads: self.processing_threads(),
            stem: "composite".into(),
        }
    }

    /// The items' footprints as a vector layer (a GeoJSON in the results folder).
    fn stac_footprints(&mut self, ctx: &egui::Context) {
        let dir = self.results_dir().join("stac");
        let f = dir.join(format!("footprints_{}.geojson", crate::zeit::timestamp()));
        let r =
            std::fs::create_dir_all(&dir).and_then(|_| std::fs::write(&f, stac::footprints_geojson(&self.stac.items)));
        match r {
            Ok(()) => self.add_vector_files(vec![f.to_string_lossy().into_owned()], ctx),
            Err(e) => self.error_popup = Some(format!("{}: {e}", f.display())),
        }
    }

    fn stac_auth_ui(&mut self, ui: &mut Ui, url: &str, w: f32) {
        let s = &mut self.stac;
        let st = &mut self.settings;
        if stac::is_bdc(url) {
            let env_bdc = std::env::var("BDC_ACCESS_KEY").ok().is_some_and(|v| !v.trim().is_empty());
            let has_token = stac::resolve_bdc_token(Some(&s.bdc_access_key)).is_some();
            let hint = if env_bdc {
                "from BDC_ACCESS_KEY in environment"
            } else if stac::bdc_token_required_now() {
                "personal token required"
            } else {
                "optional personal token"
            };
            ui.horizontal(|ui| {
                ui.label("BDC access key");
                let r = ui
                    .add(
                        egui::TextEdit::singleline(&mut s.bdc_access_key)
                            .password(true)
                            .hint_text(hint)
                            .desired_width(ui.available_width()),
                    )
                    .on_hover_text(format!(
                        "Personal token from {} (or set BDC_ACCESS_KEY in the environment).",
                        stac::BDC_TOKEN_URL
                    ));
                if r.changed() {
                    st.s.bdc_access_key = s.bdc_access_key.clone();
                    st.changed();
                }
            });
            if !has_token {
                let (color, msg) = if stac::bdc_token_required_now() {
                    (theme::error(), "BDC requires a personal token (data.inpe.br/big/keyring or BDC_ACCESS_KEY).")
                } else {
                    (theme::warning(), "BDC will require a personal token from 2027-01-04 (data.inpe.br/big/keyring).")
                };
                ui.colored_label(color, msg);
            } else if s.bdc_access_key.trim().is_empty() && env_bdc {
                ui.weak("Using BDC_ACCESS_KEY from the environment.");
            }
        } else if stac::is_cdse(url) {
            let env_key = std::env::var("CDSE_ACCESS_KEY_ID")
                .or_else(|_| std::env::var("AWS_ACCESS_KEY_ID"))
                .ok()
                .is_some_and(|v| !v.trim().is_empty());
            let env_sec = std::env::var("CDSE_SECRET_ACCESS_KEY")
                .or_else(|_| std::env::var("AWS_SECRET_ACCESS_KEY"))
                .ok()
                .is_some_and(|v| !v.trim().is_empty());
            let field_w =
                (w - crate::fit::text_width(ui, "CDSE S3 secret", egui::TextStyle::Body) - ui.spacing().item_spacing.x)
                    .max(60.0);
            egui::Grid::new("stac cdse creds").num_columns(2).show(ui, |ui| {
                ui.label("CDSE S3 key");
                let r1 = ui
                    .add(
                        egui::TextEdit::singleline(&mut s.cdse_access_key)
                            .password(true)
                            .hint_text(if env_key { "from environment" } else { "S3 access key ID" })
                            .desired_width(field_w),
                    )
                    .on_hover_text("CDSE EODATA S3 access key (or set CDSE_ACCESS_KEY_ID / AWS_ACCESS_KEY_ID).");
                if r1.changed() {
                    st.s.cdse_access_key = s.cdse_access_key.clone();
                    st.changed();
                }
                ui.end_row();
                ui.label("CDSE S3 secret");
                let r2 = ui
                    .add(
                        egui::TextEdit::singleline(&mut s.cdse_secret_key)
                            .password(true)
                            .hint_text(if env_sec { "from environment" } else { "S3 secret access key" })
                            .desired_width(field_w),
                    )
                    .on_hover_text(
                        "CDSE EODATA S3 secret key (or set CDSE_SECRET_ACCESS_KEY / AWS_SECRET_ACCESS_KEY).",
                    );
                if r2.changed() {
                    st.s.cdse_secret_key = s.cdse_secret_key.clone();
                    st.changed();
                }
                ui.end_row();
            });
            let has_keys = stac::resolve_cdse_s3_keys(Some(&s.cdse_access_key), Some(&s.cdse_secret_key)).is_some();
            if !has_keys {
                ui.colored_label(
                    theme::warning(),
                    "STAC search is public; opening or downloading images uses CDSE S3 keys (or CDSE_ACCESS_KEY_ID / \
                     CDSE_SECRET_ACCESS_KEY).",
                );
            } else if s.cdse_access_key.trim().is_empty() || s.cdse_secret_key.trim().is_empty() {
                ui.weak("STAC search is public; opening or downloading images uses S3 keys from the environment.");
            } else {
                ui.weak("STAC search is public; opening or downloading images uses CDSE S3 keys.");
            }
        }
    }

    pub(crate) fn stac_ui(&mut self, ui: &mut Ui) {
        crate::welcome::guide_button(ui, "stac");
        let ctx = ui.ctx().clone();
        let w = ui.available_width();
        let has = self.session.is_some();
        if !has && self.stac.area < 2 {
            self.stac.area = 2;
        }
        ui.add(
            egui::Label::new(
                "Satellite images of a catalog (STAC) as a series, read in place: each date the mosaic of its \
                 scenes over the area, with the bands you pick, on one grid. Only what the map shows is \
                 downloaded, or the whole series once as GeoTIFFs.",
            )
            .wrap(),
        );
        crate::panels::section(ui, "Catalog");
        let s = &mut self.stac;
        let before = (s.catalog, s.custom_url.clone());
        let cat_name = CATALOGS.get(s.catalog).map_or("Another STAC API (URL)", |c| c.name);
        egui::ComboBox::from_id_salt("stac catalog").width(w).selected_text(cat_name).show_ui(ui, |ui| {
            for (i, c) in CATALOGS.iter().enumerate() {
                ui.selectable_value(&mut s.catalog, i, c.name).on_hover_text(c.help);
            }
            ui.selectable_value(&mut s.catalog, CATALOGS.len(), "Another STAC API (URL)");
        });
        if let Some(c) = CATALOGS.get(s.catalog) {
            ui.weak(c.help);
        } else {
            ui.add(
                egui::TextEdit::singleline(&mut s.custom_url)
                    .hint_text("https://.../stac/v1 (the API's root, with /search)")
                    .desired_width(w),
            );
        }
        if (s.catalog, s.custom_url.clone()) != before
            && let Some(c) = CATALOGS.get(s.catalog)
        {
            s.collection = c.collections[0].id.into();
        }
        // the collection: the catalog's offered ones, those listed from the API, or typed
        let url = s.url();
        self.stac_auth_ui(ui, &url, w);
        let s = &mut self.stac;
        ui.horizontal(|ui| {
            let shown = s.preset().map_or(s.collection.clone(), |p| p.name.to_string());
            // the button's room at the font size ("Listing..." its longest text)
            let button = crate::fit::button_width(ui, "Listing...") + 2.0 * ui.spacing().item_spacing.x;
            egui::ComboBox::from_id_salt("stac collection")
                .width((w - button).max(120.0))
                .selected_text(shown)
                .show_ui(ui, |ui| {
                    if let Some(c) = CATALOGS.get(s.catalog) {
                        for p in c.collections {
                            ui.selectable_value(&mut s.collection, p.id.to_string(), p.name).on_hover_text(p.help);
                        }
                        ui.separator();
                    }
                    match s.listed.get(&url) {
                        Some(Ok(list)) => {
                            for (id, title) in list {
                                let label = if title.is_empty() { id.clone() } else { format!("{id}  {title}") };
                                ui.selectable_value(&mut s.collection, id.clone(), label);
                            }
                        }
                        Some(Err(e)) => {
                            ui.colored_label(theme::warning(), e);
                        }
                        None => {
                            ui.weak("List all to see the catalog's other collections");
                        }
                    }
                });
            let listing = s.listing.is_some();
            if ui
                .add_enabled(
                    !listing && !url.is_empty(),
                    egui::Button::new(if listing { "Listing..." } else { "List all" }),
                )
                .on_hover_text("The catalog's collections (its /collections)")
                .clicked()
            {
                let (tx, rx) = std::sync::mpsc::channel();
                let (u, c) = (url.clone(), ctx.clone());
                janus_gdal::thread::spawn(move || {
                    let _ = tx.send(stac::collections(&u));
                    c.request_repaint();
                });
                s.listing = Some((url.clone(), rx));
            }
        });
        if let Some(p) = s.preset() {
            ui.weak(p.help);
        } else {
            ui.add(egui::TextEdit::singleline(&mut s.collection).hint_text("collection id").desired_width(w));
        }
        crate::panels::section(ui, "Area and dates");
        ui.horizontal(|ui| {
            ui.add_enabled_ui(has, |ui| {
                ui.radio_value(&mut s.area, 0, "Visible area");
                ui.radio_value(&mut s.area, 1, "ROI");
            });
            ui.radio_value(&mut s.area, 2, "Box (degrees)");
        });
        if s.area == 2 {
            ui.horizontal(|ui| {
                for (k, label) in ["W", "S", "E", "N"].iter().enumerate() {
                    ui.label(*label);
                    let range = if k % 2 == 0 { -180.0..=180.0 } else { -90.0..=90.0 };
                    ui.add(egui::DragValue::new(&mut s.bbox[k]).range(range).speed(0.01).fixed_decimals(4));
                }
            });
        }
        let bounds = self.stac_bounds();
        let s = &mut self.stac;
        match &bounds {
            Ok((_, wm, hm)) => {
                ui.weak(format!("{:.1} x {:.1} km", wm / 1000.0, hm / 1000.0));
            }
            Err(e) => {
                ui.colored_label(theme::warning(), e);
            }
        }
        ui.horizontal(|ui| {
            ui.label("From");
            // as wide as a date at the font size
            let date_w = crate::fit::text_width(ui, "0000-00-00", egui::TextStyle::Body) + 8.0;
            ui.add(egui::TextEdit::singleline(&mut s.start).desired_width(date_w));
            ui.label("to");
            ui.add(egui::TextEdit::singleline(&mut s.end).desired_width(date_w)).on_hover_text("YYYY-MM-DD, inclusive");
        });
        if stac::has_clouds(&s.collection) {
            ui.add(
                egui::Slider::new(&mut s.max_cloud, 0.0..=100.0).fixed_decimals(0).suffix(" %").text("clouds at most"),
            )
            .on_hover_text("The scenes' cloud cover (eo:cloud_cover), as the catalog gives it; 100: all");
        }
        let dates_ok = stac::parse_time(&s.start).zip(stac::parse_time(&s.end)).is_some_and(|(a, b)| a <= b);
        if !dates_ok {
            ui.colored_label(theme::warning(), "dates as YYYY-MM-DD, the first not after the last");
        }
        let can = bounds.is_ok() && dates_ok && !s.collection.trim().is_empty() && !url.is_empty();
        if let Some(sr) = &s.searching {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(format!(
                    "searching: {} scenes ({:.0} s)",
                    sr.count.load(Ordering::Relaxed),
                    sr.started.elapsed().as_secs_f64()
                ));
                if ui.button("Cancel").clicked() {
                    sr.cancel.store(true, Ordering::Relaxed);
                }
            });
        } else if ui
            .add_enabled(can, crate::theme::primary_button("Search").min_size(vec2(w, 0.0)))
            .on_hover_text("The catalog's scenes over the area between the dates (STAC API /search)")
            .clicked()
        {
            self.start_stac_search(&ctx);
        }
        let s = &mut self.stac;
        if !s.error.is_empty() {
            ui.colored_label(theme::warning(), &s.error);
        }
        if s.items.is_empty() {
            return;
        }
        crate::panels::section(ui, "Dates");
        if !s.orbits.is_empty() {
            let label = |o: &Orbit| format!("{} ({} scenes)", o.label(), o.items.len());
            let shown = s.orbits.get(s.orbit).map_or("all passes (mixed)".to_string(), label);
            let mut pick = s.orbit;
            ui.horizontal(|ui| {
                ui.label("Pass");
                egui::ComboBox::from_id_salt("stac orbit")
                    .selected_text(shown)
                    .show_ui(ui, |ui| {
                        for (i, o) in s.orbits.iter().enumerate() {
                            ui.selectable_value(&mut pick, i, label(o));
                        }
                        ui.selectable_value(&mut pick, s.orbits.len(), "all passes (mixed)");
                    })
                    .response
                    .on_hover_text(
                        "The satellite's direction (ascending or descending) and relative orbit: scenes of one\n\
                     pass see the ground from the same side and angle. Mixing passes makes false steps\n\
                     in the series; the pass with the most scenes is kept at first. With all of them,\n\
                     two passes on one day are two dates, each with its time.",
                    );
            });
            if pick != s.orbit {
                s.orbit = pick;
                s.regroup();
            }
        }
        let ticked = s.dates.iter().filter(|d| d.1).count();
        ui.label(format!("{} scenes on {} dates; {ticked} ticked", s.items.len(), s.dates.len()));
        ui.horizontal(|ui| {
            if ui.small_button("All").clicked() {
                s.dates.iter_mut().for_each(|d| d.1 = true);
            }
            if ui.small_button("None").clicked() {
                s.dates.iter_mut().for_each(|d| d.1 = false);
            }
            if s.dates.iter().any(|d| d.0.cloud.is_some())
                && ui
                    .small_button("Clearest (< 10%)")
                    .on_hover_text("Only the dates whose scenes have less than 10% of clouds on average")
                    .clicked()
            {
                s.dates.iter_mut().for_each(|d| d.1 = d.0.cloud.is_none_or(|c| c < 10.0));
            }
        });
        egui::ScrollArea::vertical().id_salt("stac dates").max_height(180.0).show(ui, |ui| {
            let twice = stac::repeated_days(s.dates.iter().map(|d| &d.0));
            for (g, on) in &mut s.dates {
                let mut date = janus_cube::dates::format_date(g.day as f64 * 86400.0, janus_cube::TimeGranularity::Day);
                // two passes on one day: the time and the pass tell them apart
                if twice.contains(&g.day) {
                    date = janus_cube::dates::format_date(g.time, janus_cube::TimeGranularity::Hour);
                    date += &g.pass.as_ref().map_or(String::new(), |p| format!("  {p}"));
                }
                let n = g.items.len();
                let clouds = g.cloud.map_or(String::new(), |c| format!(", {c:.0}% clouds"));
                ui.checkbox(on, format!("{date}  {n} scene{}{clouds}", if n > 1 { "s" } else { "" }));
            }
        });
        crate::panels::section(ui, "Bands");
        ui.horizontal_wrapped(|ui| {
            for (b, on) in &mut s.bands {
                let r = ui.checkbox(on, &b.label);
                let mut tip = format!("asset \"{}\"", b.key);
                if let Some(nm) = b.wavelength_nm {
                    tip += &format!(", {nm:.0} nm");
                }
                if b.quality != janus_cube::QaRule::None {
                    tip += &format!("\nmasks clouds, shadows, cirrus and snow ({})", b.quality.label());
                }
                r.on_hover_text(tip);
            }
        });
        ui.horizontal(|ui| {
            ui.label("Cells");
            let label =
                |i: usize| if i == 0 { "finest of the bands".to_string() } else { format!("{} m", RESOLUTIONS[i]) };
            egui::ComboBox::from_id_salt("stac res")
                .selected_text(label(s.res))
                .show_ui(ui, |ui| {
                    for i in 0..RESOLUTIONS.len() {
                        ui.selectable_value(&mut s.res, i, label(i));
                    }
                })
                .response
                .on_hover_text(
                    "The series' cell size. Coarser cells average the reflectances (the quality\n\
                 band takes the nearest code): lighter series for large areas.",
                );
        });
        let n_bands = s.bands.iter().filter(|b| b.1).count();
        let mut block = None;
        if ticked < 2 {
            block = Some("tick 2 dates or more (a series)");
        } else if n_bands == 0 {
            block = Some("tick a band");
        } else if s.searched.as_ref().is_some_and(|q| stac::is_cdse(&q.url))
            && stac::resolve_cdse_s3_keys(Some(&s.cdse_access_key), Some(&s.cdse_secret_key)).is_none()
        {
            block = Some("enter CDSE S3 keys above to open or download images");
        } else if s.searched.as_ref().is_some_and(|q| stac::is_bdc(&q.url))
            && stac::bdc_token_required_now()
            && stac::resolve_bdc_token(Some(&s.bdc_access_key)).is_none()
        {
            block = Some("enter a BDC access key above (required from 2027-01-04)");
        }
        if let (Some(q), Ok((_, wm, hm))) = (&s.searched, &bounds) {
            let res = if RESOLUTIONS[s.res] > 0.0 {
                RESOLUTIONS[s.res]
            } else {
                // the finest band ticked, from the first item that has its grid
                s.bands
                    .iter()
                    .filter(|b| b.1)
                    .filter_map(|b| {
                        s.items.iter().find_map(|it| {
                            let a = it.assets.get(&b.0.key)?;
                            a.gt.map(|g| g[1].abs()).or(a.resolution).or(it.gt.map(|g| g[1].abs()))
                        })
                    })
                    .fold(f64::INFINITY, f64::min)
            };
            if res.is_finite() {
                let (cw, ch) = ((wm / res).ceil(), (hm / res).ceil());
                let gb = cw * ch * 2.0 * (n_bands * ticked) as f64 / (1u64 << 30) as f64;
                ui.weak(format!(
                    "{cw:.0} x {ch:.0} cells of {res} m; {ticked} dates x {n_bands} bands (~{gb:.1} GB uncompressed)"
                ))
                .on_hover_text(format!(
                    "{:.4}, {:.4} to {:.4}, {:.4} (longitude, latitude)",
                    q.bbox[0], q.bbox[1], q.bbox[2], q.bbox[3]
                ));
                if cw > stac_vrt::MAX_SIDE as f64 || ch > stac_vrt::MAX_SIDE as f64 {
                    block = Some("too many cells: a smaller area or coarser cells");
                }
            }
            if q.bbox != bounds.as_ref().map(|b| b.0).unwrap_or(q.bbox) {
                ui.weak("(the series covers the area searched; search again for the new one)");
            }
        }
        let busy = self.opening.is_some();
        let s = &self.stac;
        let name = s.searched.as_ref().map(|q| s.series_name(q)).unwrap_or_default();
        ui.horizontal(|ui| {
            let bw = (w - 8.0) / 2.0;
            if ui
                .add_enabled(
                    block.is_none() && !busy,
                    crate::theme::primary_button("Open as a layer").min_size(vec2(bw, 0.0)),
                )
                .on_hover_text(format!(
                    "\"{name}\": a VRT per date pointing at the catalog's files, read in place\n\
                     (the overviews when zoomed out). Needs the connection while you work.\n\
                     Saved under {}",
                    self.results_dir().join("stac").display()
                ))
                .clicked()
            {
                self.start_stac_job(JobKind::Open, &ctx);
            }
            if ui
                .add_enabled(
                    block.is_none(),
                    crate::theme::primary_button("Download as GeoTIFFs").min_size(vec2(bw, 0.0)),
                )
                .on_hover_text(
                    "The same series read once and written as cloud-optimized GeoTIFFs\n\
                     (one per date): works offline after. Progress in Tools > Tasks.",
                )
                .clicked()
            {
                self.start_stac_job(JobKind::Download, &ctx);
            }
        });
        if let Some(b) = block {
            ui.colored_label(theme::warning(), b);
        }
        self.stac_composite_ui(ui, w, block.is_none());
        if ui
            .add(egui::Button::new("Footprints as a vector layer").min_size(vec2(w, 0.0)))
            .on_hover_text("The scenes' outlines, with their id, date and cloud cover")
            .clicked()
        {
            self.stac_footprints(&ctx);
        }
        // the jobs started from here
        for d in &self.emb_downloads {
            let st = d.status.lock().unwrap();
            if st.state == JobState::Running && d.name.is_some() {
                let cancel =
                    self.zeit.jobs.iter().find(|j| Arc::ptr_eq(&j.status, &d.status)).map(|j| j.cancel.clone());
                let cancelling = cancel.as_ref().is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed));
                ui.horizontal(|ui| {
                    ui.spinner();
                    if cancelling {
                        ui.label(format!("{}: cancelling...", d.title));
                    } else {
                        ui.label(format!("{}: {:.0}% {}", d.title, st.progress * 100.0, st.message));
                    }
                    if let Some(cancel) = cancel {
                        let label = if cancelling { "Cancelling..." } else { "Cancel" };
                        if ui.add_enabled(!cancelling, egui::Button::new(label)).clicked() {
                            cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                            crate::downloads::wake();
                            ctx.request_repaint();
                        }
                    }
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_composite_option_names_the_method_the_year_and_the_classes_that_mask() {
        use janus_cube::QaMask;
        let mut s = StacUi::default();
        s.apply_composite_option("bap").unwrap();
        assert_eq!((s.comp.method, s.comp.yearly, s.comp.qa_mask), (0, false, QaMask::DEFAULT));
        s.apply_composite_option("median;yearly;mask=cloud,shadow,snow").unwrap();
        assert!(s.comp.yearly && Method::ALL[s.comp.method] == Method::Median);
        assert_eq!(s.comp.qa_mask.names(), ["cloud", "shadow", "snow"]);
        s.apply_composite_option("greenest;mask=none").unwrap();
        assert!(!s.comp.yearly && s.comp.qa_mask == QaMask::NONE);
        s.apply_composite_option("medoid;mask=cloud,water;yearly").unwrap();
        assert!(s.comp.yearly && s.comp.qa_mask.names() == ["cloud", "water"]);
        // wrong: the method, a class, an option; the options stay as they were
        assert!(s.apply_composite_option("best").is_err());
        assert!(s.apply_composite_option("bap;mask=fog").unwrap_err().contains("fog"));
        assert!(s.apply_composite_option("bap;weekly").is_err());
        assert!(Method::ALL[s.comp.method] == Method::Medoid && s.comp.qa_mask.names() == ["cloud", "water"]);
    }
}
