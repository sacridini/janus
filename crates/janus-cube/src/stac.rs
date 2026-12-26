//! STAC catalogs (File > Search STAC catalog...): the items of a collection over an area and dates (STAC API 1.0,
//! POST /search through GDAL's libcurl, the program's), their assets as bands, their dates; stac_vrt.rs makes each
//! date's mosaic of the chosen bands on one grid a VRT, a series read in place like File > Open URL. Planetary
//! Computer's assets are read through /vsiaz/ with its SAS tokens, renewed while the program runs.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};

use regex::Regex;
use serde_json::{Value, json};

use crate::QaRule;
use crate::dates::days_from_civil;

/// A collection offered for a catalog, with the bands it starts with.
pub struct Collection {
    pub id: &'static str,
    pub name: &'static str,
    /// assets ticked at first (the reflectance bands of a surface reflectance stack, the quality band last)
    pub bands: &'static [&'static str],
    pub help: &'static str,
}

pub struct Catalog {
    pub id: &'static str,
    pub name: &'static str,
    /// the STAC API's root (its /search and /collections)
    pub url: &'static str,
    pub help: &'static str,
    pub collections: &'static [Collection],
}

/// The catalogs listed (a custom URL is typed in the window).
pub const CATALOGS: [Catalog; 4] = [
    Catalog {
        id: "earth-search",
        name: "Earth Search (Element 84, AWS)",
        url: "https://earth-search.aws.element84.com/v1",
        help: "Element 84's catalog of public data on AWS: Sentinel-2 as cloud-optimized GeoTIFFs, read without an \
               account.",
        collections: &[Collection {
            id: "sentinel-2-c1-l2a",
            name: "Sentinel-2 L2A, Collection 1",
            bands: &["blue", "green", "red", "nir", "swir16", "swir22", "scl"],
            help: "Surface reflectance, 10 to 60 m, every 5 days (2015 on), reprocessed by ESA as Collection 1; \
                   the scene classification (SCL) masks clouds, shadows, cirrus and snow",
        }],
    },
    Catalog {
        id: "planetary-computer",
        name: "Planetary Computer (Microsoft)",
        url: "https://planetarycomputer.microsoft.com/api/stac/v1",
        help: "Microsoft's catalog: Sentinel-2, Landsat and Sentinel-1 as cloud-optimized GeoTIFFs on Azure, read \
               with short-lived tokens (SAS) that Janus asks for and renews, without an account.",
        collections: &[
            Collection {
                id: "sentinel-2-l2a",
                name: "Sentinel-2 L2A",
                bands: &["B02", "B03", "B04", "B08", "B11", "B12", "SCL"],
                help: "Surface reflectance, 10 to 60 m, every 5 days (2015 on); the scene classification (SCL) \
                       masks clouds, shadows, cirrus and snow",
            },
            Collection {
                id: "landsat-c2-l2",
                name: "Landsat Collection 2 Level-2",
                bands: &["blue", "green", "red", "nir08", "swir16", "swir22", "qa_pixel"],
                help: "Surface reflectance of Landsat 4 to 9, 30 m, every 8 to 16 days (1982 on); QA_PIXEL masks \
                       clouds, shadows, cirrus and snow",
            },
            Collection {
                id: "hls2-s30",
                name: "HLS Sentinel-2 (S30)",
                bands: &["B02", "B03", "B04", "B8A", "B11", "B12", "Fmask"],
                help: "Harmonized Landsat Sentinel-2 v2.0: Sentinel-2 adjusted to Landsat's bands and resampled to \
                       its 30 m grid (2015 on); Fmask masks clouds, shadows, cirrus and snow",
            },
            Collection {
                id: "hls2-l30",
                name: "HLS Landsat (L30)",
                bands: &["B02", "B03", "B04", "B05", "B06", "B07", "Fmask"],
                help: "Harmonized Landsat Sentinel-2 v2.0: Landsat 8 and 9 on the same 30 m grid as S30 (2013 on); \
                       with S30, a scene every 2 to 3 days",
            },
            Collection {
                id: "sentinel-1-rtc",
                name: "Sentinel-1 RTC (radar)",
                bands: &["vv", "vh"],
                help: "Radar backscatter (gamma0, linear) in VV and VH, corrected for the terrain, 10 m, every 6 \
                       to 12 days (2014 on): through the clouds. Shown in dB; keep one orbit",
            },
        ],
    },
    Catalog {
        id: "bdc",
        name: "Brazil Data Cube (INPE)",
        url: "https://data.inpe.br/bdc/stac/v1",
        help: "INPE's catalog: data cubes of Brazil, composites of 16 days on a regular grid (and the scenes they \
               are made of), and GLAD-grid Landsat composites. A personal token (BDC_ACCESS_KEY, from \
               https://data.inpe.br/big/keyring) is supported and will be required from 2027-01-04.",
        collections: &[
            Collection {
                id: "S2-16D-2",
                name: "Sentinel-2, 16-day cube",
                bands: &["B02", "B03", "B04", "B08", "B11", "B12", "SCL"],
                help: "Sentinel-2 surface reflectance, 10 m, the best observation of every 16 days (2017 on), \
                       with NDVI and EVI",
            },
            Collection {
                id: "LANDSAT-16D-1",
                name: "Landsat, 16-day cube",
                bands: &["blue", "green", "red", "nir08", "swir16", "swir22", "qa_pixel"],
                help: "Landsat surface reflectance, 30 m, the best observation of every 16 days, with NDVI and EVI",
            },
            Collection {
                id: "CBERS4-WFI-16D-2",
                name: "CBERS-4 WFI, 16-day cube",
                bands: &["BAND13", "BAND14", "BAND15", "BAND16"],
                help: "CBERS-4 WFI surface reflectance, 64 m, the best observation of every 16 days, with NDVI and \
                       EVI",
            },
            Collection {
                id: "AMZ1-WFI-L4-SR-1",
                name: "Amazonia-1 WFI (scenes)",
                bands: &["BAND1", "BAND2", "BAND3", "BAND4", "CMASK"],
                help: "Amazonia-1 WFI surface reflectance, 64 m (2024 on); CMASK masks clouds",
            },
            Collection {
                id: "landsat-tsirf-bimonthly-1",
                name: "Landsat, bimonthly (GLAD)",
                bands: &["blue", "green", "red", "nir", "swir1", "swir2", "thermal"],
                help: "Landsat surface reflectance bimonthly composites on the GLAD grid, 30 m (1997 to 2024)",
            },
            Collection {
                id: "landsat-tsirf-yearly-1",
                name: "Landsat, yearly (GLAD)",
                bands: &["blue", "green", "red", "nir", "swir1", "swir2", "thermal"],
                help: "Landsat surface reflectance yearly composites on the GLAD grid, 30 m (1997 to 2024)",
            },
        ],
    },
    Catalog {
        id: "cdse",
        name: "Copernicus Data Space (CDSE)",
        url: "https://stac.dataspace.copernicus.eu/v1",
        help: "ESA's Copernicus catalog: Sentinel-2 and Sentinel-1 on EODATA S3. Searching is public; reading images \
               uses free CDSE S3 credentials.",
        collections: &[
            Collection {
                id: "sentinel-2-l2a",
                name: "Sentinel-2 L2A",
                bands: &["B02_10m", "B03_10m", "B04_10m", "B08_10m", "B11_20m", "B12_20m", "SCL_20m"],
                help: "Surface reflectance, 10 to 60 m, every 5 days (2015 on); SCL_20m masks clouds, shadows, cirrus and snow",
            },
            Collection {
                id: "sentinel-1-global-mosaics",
                name: "Sentinel-1 monthly mosaics (radar)",
                bands: &["VV", "VH"],
                help: "Radar backscatter (gamma0) in VV and VH, corrected for the terrain, 20 m: a mosaic a month of \
                       every pass (IW mode), through the clouds",
            },
        ],
    },
];

/// Planetary Computer's API (its assets need its tokens).
pub fn is_planetary(url: &str) -> bool {
    url.contains("planetarycomputer.microsoft.com")
}

/// Brazil Data Cube (INPE).
pub fn is_bdc(url: &str) -> bool {
    url.contains("data.inpe.br/bdc")
}

/// Copernicus Data Space Ecosystem (CDSE).
pub fn is_cdse(url: &str) -> bool {
    url.contains("dataspace.copernicus.eu")
}

pub const BDC_TOKEN_URL: &str = "https://data.inpe.br/big/keyring";
/// 2027-01-04T03:00:00Z (2027-01-04T00:00:00-03:00): when BDC begins requiring `BDC_ACCESS_KEY`.
pub const BDC_TOKEN_REQUIRED_UNIX: f64 = 1799031600.0;

pub fn bdc_token_required(now_unix: f64) -> bool {
    now_unix >= BDC_TOKEN_REQUIRED_UNIX
}

pub fn bdc_token_required_now() -> bool {
    bdc_token_required(now())
}

fn non_empty_env(name: &str) -> Option<String> {
    #[cfg(test)]
    if let Some(vars) = FAKE_ENV.lock().unwrap().as_ref() {
        return vars.get(name).map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
    }
    std::env::var(name).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

/// Resolves the BDC personal token from an explicit override or `BDC_ACCESS_KEY`.
pub fn resolve_bdc_token(override_token: Option<&str>) -> Option<String> {
    if let Some(t) = override_token.map(str::trim).filter(|t| !t.is_empty()) {
        return Some(t.to_string());
    }
    non_empty_env("BDC_ACCESS_KEY")
}

/// Appends `?access_token=<t>` (or `&access_token=<t>`) if `token` is non-empty and not already present.
pub fn append_bdc_token(href: &str, token: Option<&str>) -> String {
    let Some(t) = token.map(str::trim).filter(|t| !t.is_empty()) else {
        return href.to_string();
    };
    if href.contains("access_token=") {
        return href.to_string();
    }
    let sep = if href.contains('?') { '&' } else { '?' };
    format!("{href}{sep}access_token={t}")
}

/// Resolves CDSE EODATA S3 credentials from explicit overrides, `CDSE_*`, or `AWS_*` environment variables.
pub fn resolve_cdse_s3_keys(access_override: Option<&str>, secret_override: Option<&str>) -> Option<(String, String)> {
    let access = access_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| non_empty_env("CDSE_ACCESS_KEY_ID"))
        .or_else(|| non_empty_env("AWS_ACCESS_KEY_ID"))?;
    let secret = secret_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| non_empty_env("CDSE_SECRET_ACCESS_KEY"))
        .or_else(|| non_empty_env("AWS_SECRET_ACCESS_KEY"))?;
    Some((access, secret))
}

/// One asset of an item: a file, and what STAC says of its band.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Asset {
    pub href: String,
    pub media: String,
    pub roles: Vec<String>,
    /// bands in the file (eo:bands or raster:bands; 0: not said)
    pub bands: usize,
    pub common_name: Option<String>,
    pub wavelength_nm: Option<f64>,
    pub scale: Option<f64>,
    pub offset: Option<f64>,
    pub nodata: Option<f64>,
    /// GDAL's name of its data type (from raster:bands)
    pub data_type: Option<String>,
    pub resolution: Option<f64>,
    /// its CRS and grid when it has one of its own (proj:code/epsg/wkt2; proj:shape as rows, columns; proj:transform
    /// as GDAL's geotransform)
    pub crs: Option<String>,
    pub shape: Option<[usize; 2]>,
    pub gt: Option<[f64; 6]>,
}

impl Asset {
    /// A raster of one band (a GeoTIFF or JPEG 2000, by its type or its name): what can be a band of a series.
    pub fn is_band(&self) -> bool {
        let href = self.href.split('?').next().unwrap_or("").to_ascii_lowercase();
        let raster = self.media.contains("tiff")
            || self.media.contains("jp2")
            || href.ends_with(".tif")
            || href.ends_with(".tiff")
            || href.ends_with(".jp2");
        let skip = ["thumbnail", "overview", "visual", "metadata"];
        raster && self.bands <= 1 && !self.roles.iter().any(|r| skip.contains(&r.as_str()))
    }
}

/// An item: a scene (or a tile of a cube) at a date, its assets.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Item {
    pub id: String,
    pub collection: String,
    /// Unix seconds
    pub time: f64,
    pub cloud: Option<f64>,
    pub platform: String,
    /// a radar's pass: "ascending" or "descending" (sat:orbit_state), and its relative orbit (sat:relative_orbit)
    pub orbit_state: Option<String>,
    pub relative_orbit: Option<i64>,
    /// the sun's zenith and azimuth at the scene in degrees (s2:mean_solar_*, or view:sun_elevation as 90 - elevation
    /// and view:sun_azimuth), where the catalog gives them
    pub sun_zenith: Option<f64>,
    pub sun_azimuth: Option<f64>,
    /// the tile it belongs to (MGRS, WRS-2 path/row, a cube's tile; else its id): items of a tile share a grid
    pub tile: String,
    /// the start of its Sentinel-2 datastrip ("YYYYMMDDTHHMMSS" of s2:datastrip_id), the same in every processing
    /// of a scene, with its processing baseline and when it was generated (s2:generation_time): see latest_processing
    pub datastrip: Option<String>,
    pub baseline: Option<f64>,
    pub generation_time: Option<String>,
    /// its CRS: "EPSG:n" or WKT2 (None: read from its files)
    pub crs: Option<String>,
    pub shape: Option<[usize; 2]>,
    pub gt: Option<[f64; 6]>,
    /// the footprint (GeoJSON geometry, longitude and latitude)
    pub geometry: Value,
    pub assets: BTreeMap<String, Asset>,
}

impl Item {
    /// Days since 1970-01-01 of its date (UTC).
    pub fn day(&self) -> i64 {
        (self.time / 86400.0).floor() as i64
    }

    /// Whether it is a radar's scene, by its polarizations or its collection.
    pub fn is_radar(&self) -> bool {
        let pol = |k: &String| ["vv", "vh", "hh", "hv"].iter().any(|p| k.eq_ignore_ascii_case(p));
        self.collection.to_ascii_lowercase().starts_with("sentinel-1") || self.assets.keys().any(pol)
    }
}

/// GDAL's name of a STAC data type ("uint16" -> "UInt16").
fn gdal_type(t: &str) -> Option<String> {
    let n = match t {
        "uint8" => "Byte",
        "int8" => "Int8",
        "uint16" => "UInt16",
        "int16" => "Int16",
        "uint32" => "UInt32",
        "int32" => "Int32",
        "float32" => "Float32",
        "float64" => "Float64",
        _ => return None,
    };
    Some(n.into())
}

/// STAC's proj:transform (x = a col + b row + c, y = d col + e row + f) as a GDAL geotransform. Only a north-up
/// one is trusted: some of Planetary Computer's Sentinel-1 RTC items (from October 2024) give their files' grid
/// south-up and 224 km off, when the files are north-up; such an item's grid is read from its file.
fn geotransform(v: &Value) -> Option<[f64; 6]> {
    let t: Vec<f64> = v.as_array()?.iter().filter_map(Value::as_f64).collect();
    (t.len() >= 6 && t[0] > 0.0 && t[4] < 0.0).then(|| [t[2], t[0], t[1], t[5], t[3], t[4]])
}

fn shape(v: &Value) -> Option<[usize; 2]> {
    let s: Vec<usize> = v.as_array()?.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect();
    (s.len() == 2 && s[0] > 0 && s[1] > 0).then(|| [s[0], s[1]])
}

/// The CRS of an item or asset: proj:code / proj:epsg, else proj:wkt2.
fn crs(o: &Value) -> Option<String> {
    if let Some(c) = o.get("proj:code").and_then(Value::as_str) {
        return Some(c.to_string());
    }
    if let Some(e) = o.get("proj:epsg").and_then(Value::as_i64) {
        return Some(format!("EPSG:{e}"));
    }
    o.get("proj:wkt2").and_then(Value::as_str).filter(|w| !w.is_empty()).map(str::to_string)
}

/// Unix seconds of an RFC 3339 time ("2024-07-28T14:35:43.951Z", "...+00:00").
pub fn parse_time(s: &str) -> Option<f64> {
    let b = s.as_bytes();
    if b.len() < 10 {
        return None;
    }
    let num = |a: usize, n: usize| -> Option<i64> { s.get(a..a + n)?.parse().ok() };
    let (y, m, d) = (num(0, 4)?, num(5, 2)?, num(8, 2)?);
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    let mut t = days_from_civil(y as i32, m as u32, d as u32) as f64 * 86400.0;
    if b.len() >= 19 && matches!(b[10], b'T' | b't' | b' ') {
        t += (num(11, 2)? * 3600 + num(14, 2)? * 60 + num(17, 2)?) as f64;
        let mut i = 19;
        if b.get(i) == Some(&b'.') {
            let j = (i + 1..b.len()).find(|&k| !b[k].is_ascii_digit()).unwrap_or(b.len());
            t += format!("0.{}", &s[i + 1..j]).parse::<f64>().unwrap_or(0.0);
            i = j;
        }
        if let Some(&sign) = b.get(i).filter(|c| matches!(c, b'+' | b'-')) {
            let off = (num(i + 1, 2).unwrap_or(0) * 3600 + num(i + 4, 2).unwrap_or(0) * 60) as f64;
            t -= if sign == b'+' { off } else { -off };
        }
    }
    Some(t)
}

/// Extracts a GLAD tile identifier (`DDD[EW]_DD[NS]`, e.g. `060W_10S`) from an item id.
fn glad_tile_in(id: &str) -> Option<&str> {
    let b = id.as_bytes();
    if b.len() < 8 {
        return None;
    }
    for i in 0..=b.len() - 8 {
        let w = &b[i..i + 8];
        let left_ok = i == 0 || !b[i - 1].is_ascii_alphanumeric();
        let right_ok = i + 8 == b.len() || !b[i + 8].is_ascii_alphanumeric();
        if left_ok
            && right_ok
            && w[0].is_ascii_digit()
            && w[1].is_ascii_digit()
            && w[2].is_ascii_digit()
            && matches!(w[3], b'E' | b'W')
            && w[4] == b'_'
            && w[5].is_ascii_digit()
            && w[6].is_ascii_digit()
            && matches!(w[7], b'N' | b'S')
        {
            return std::str::from_utf8(w).ok();
        }
    }
    None
}

/// An item of a search's answer.
pub fn parse_item(f: &Value) -> Option<Item> {
    let p = f.get("properties")?;
    let time = p
        .get("datetime")
        .and_then(Value::as_str)
        .or_else(|| p.get("start_datetime").and_then(Value::as_str))
        .and_then(parse_time)?;
    let s = |k: &str| p.get(k).and_then(Value::as_str).map(str::to_string);
    let id_str = f.get("id").and_then(Value::as_str).unwrap_or("");
    let tile = s("grid:code")
        .or_else(|| s("s2:mgrs_tile"))
        .or_else(|| p.get("bdc:tiles").and_then(|t| t.get(0)).and_then(Value::as_str).map(str::to_string))
        .or_else(|| Some(format!("{}{}", s("landsat:wrs_path")?, s("landsat:wrs_row")?)))
        .or_else(|| s("tileId"))
        .or_else(|| glad_tile_in(id_str).map(str::to_string))
        .unwrap_or_else(|| id_str.to_string());
    // "..._DS_2BPS_20230728T154244_S20230728T132240_N05.09": the start is what follows "_S"
    let datastrip = s("s2:datastrip_id").and_then(|d| {
        d.match_indices("_S").find_map(|(i, _)| {
            let t = d.get(i + 2..i + 17)?;
            let ok = t.bytes().enumerate().all(|(k, c)| if k == 8 { c == b'T' } else { c.is_ascii_digit() });
            ok.then(|| t.to_string())
        })
    });
    // Sentinel-2 since processing baseline 04.00 (2022-01-25) adds 1000 to its reflectances (BOA_ADD_OFFSET)
    let baseline = s("s2:processing_baseline").and_then(|b| b.parse::<f64>().ok());
    let mut item = Item {
        id: id_str.to_string(),
        collection: f.get("collection").and_then(Value::as_str).unwrap_or("").to_string(),
        time,
        cloud: p.get("eo:cloud_cover").and_then(Value::as_f64),
        platform: s("platform").unwrap_or_default(),
        orbit_state: s("sat:orbit_state"),
        relative_orbit: p.get("sat:relative_orbit").and_then(Value::as_i64),
        sun_zenith: p
            .get("s2:mean_solar_zenith")
            .and_then(Value::as_f64)
            .or_else(|| p.get("view:sun_elevation").and_then(Value::as_f64).map(|e| 90.0 - e)),
        sun_azimuth: p
            .get("s2:mean_solar_azimuth")
            .and_then(Value::as_f64)
            .or_else(|| p.get("view:sun_azimuth").and_then(Value::as_f64)),
        tile,
        datastrip,
        baseline,
        generation_time: s("s2:generation_time"),
        crs: crs(p),
        shape: p.get("proj:shape").and_then(shape),
        gt: p.get("proj:transform").and_then(geotransform),
        geometry: f.get("geometry").cloned().unwrap_or(Value::Null),
        assets: BTreeMap::new(),
    };
    // Earth Search's sentinel-2-l2a says when the offset was already taken off its files, but still gives it in
    // raster:bands (sentinel-2-c1-l2a says nothing and its offset is to be applied)
    let offset_applied = p.get("earthsearch:boa_offset_applied").and_then(Value::as_bool) == Some(true);
    // a catalog that does not give the scale (Planetary Computer) gets ESA's, with the offset of the baseline
    for (key, a) in f.get("assets").and_then(Value::as_object).into_iter().flatten() {
        let Some(href) = a.get("href").and_then(Value::as_str) else { continue };
        let eo = a.get("eo:bands").and_then(Value::as_array).or_else(|| a.get("bands").and_then(Value::as_array));
        let rb = a.get("raster:bands").and_then(Value::as_array);
        let eo0 = eo.and_then(|b| b.first());
        let rb0 = rb.and_then(|b| b.first());
        let f64_of = |o: Option<&Value>, k: &str| o.and_then(|o| o.get(k)).and_then(Value::as_f64);
        let nodata_of = |v: Option<&Value>| {
            v.and_then(|n| {
                n.as_f64().or_else(|| n.as_str().and_then(|s| if s == "nan" { Some(f64::NAN) } else { None }))
            })
        };
        let wl = f64_of(eo0, "center_wavelength").or_else(|| f64_of(eo0, "eo:center_wavelength")).filter(|w| *w > 0.0);
        let mut asset = Asset {
            href: href.to_string(),
            media: a.get("type").and_then(Value::as_str).unwrap_or("").to_ascii_lowercase(),
            roles: a
                .get("roles")
                .and_then(Value::as_array)
                .map(|r| r.iter().filter_map(Value::as_str).map(str::to_string).collect())
                .unwrap_or_default(),
            bands: eo.map_or(0, Vec::len).max(rb.map_or(0, Vec::len)),
            common_name: eo0
                .and_then(|b| b.get("common_name").or_else(|| b.get("eo:common_name")))
                .and_then(Value::as_str)
                .map(str::to_string),
            // micrometres in STAC
            wavelength_nm: wl.map(|w| if w < 30.0 { w * 1000.0 } else { w }),
            scale: f64_of(rb0, "scale").or_else(|| a.get("raster:scale").and_then(Value::as_f64)),
            offset: f64_of(rb0, "offset").or_else(|| a.get("raster:offset").and_then(Value::as_f64)),
            nodata: nodata_of(rb0.and_then(|b| b.get("nodata"))).or_else(|| nodata_of(a.get("nodata"))),
            data_type: rb0
                .and_then(|b| b.get("data_type"))
                .or_else(|| a.get("data_type"))
                .and_then(Value::as_str)
                .and_then(gdal_type),
            resolution: f64_of(rb0, "spatial_resolution").or_else(|| a.get("gsd").and_then(Value::as_f64)),
            crs: crs(a),
            shape: a.get("proj:shape").and_then(shape),
            gt: a.get("proj:transform").and_then(geotransform),
        };
        if offset_applied && asset.offset.is_some() {
            asset.offset = Some(0.0);
        }
        // HLS gives no raster:bands: its reflectances are DN / 10000, L30's thermal bands DN / 100 (HLS v2.0 User
        // Guide, tables 6 to 8); S30's narrow NIR (B8A, the one matched to OLI's) has no common name
        if item.id.starts_with("HLS.") && asset.scale.is_none() {
            let k = key.to_ascii_uppercase();
            let thermal = item.id.starts_with("HLS.L30") && (k == "B10" || k == "B11");
            if thermal {
                asset.scale = Some(0.01);
            } else if k.starts_with('B') && k.len() == 3 {
                asset.scale = Some(1e-4);
            }
            if k == "B8A" && asset.common_name.is_none() {
                asset.common_name = Some("nir08".into());
            }
        }
        if asset.scale.is_none()
            && asset.wavelength_nm.is_some()
            && let Some(b) = baseline
        {
            asset.scale = Some(1e-4);
            asset.offset = Some(if b >= 4.0 { -0.1 } else { 0.0 });
            asset.nodata = asset.nodata.or(Some(0.0));
        }
        item.assets.insert(key.clone(), asset);
    }
    Some(item)
}

/// The items without the older processings of the same Sentinel-2 scene, which the catalogs keep beside the new one:
/// the highest baseline stays, then the last generated, then the greatest id. A scene is a platform's datastrip over a
/// tile (an overpass cut into two products of a tile has two starts, each with part of the tile: both stay). The order
/// is kept, and items that give no datastrip are left as they are.
pub fn latest_processing(items: Vec<Item>) -> Vec<Item> {
    fn key(it: &Item) -> Option<(String, &str, &str)> {
        Some((it.platform.to_ascii_lowercase(), it.tile.as_str(), it.datastrip.as_deref()?))
    }
    fn newer(a: &Item, b: &Item) -> bool {
        a.baseline
            .unwrap_or(0.0)
            .total_cmp(&b.baseline.unwrap_or(0.0))
            .then_with(|| a.generation_time.cmp(&b.generation_time))
            .then_with(|| a.id.cmp(&b.id))
            .is_gt()
    }
    let mut best = std::collections::HashMap::new();
    for (i, it) in items.iter().enumerate() {
        if let Some(k) = key(it) {
            let b = best.entry(k).or_insert(i);
            if newer(it, &items[*b]) {
                *b = i;
            }
        }
    }
    let keep: Vec<bool> = items.iter().enumerate().map(|(i, it)| key(it).is_none_or(|k| best[&k] == i)).collect();
    items.into_iter().zip(keep).filter_map(|(it, k)| k.then_some(it)).collect()
}

/// A search: a collection over an area (longitude, latitude) and dates (inclusive, "YYYY-MM-DD").
#[derive(Clone, Debug, PartialEq)]
pub struct Search {
    /// the API's root
    pub url: String,
    pub collection: String,
    pub bbox: [f64; 4],
    pub start: String,
    pub end: String,
    /// at most this % of clouds (eo:cloud_cover); None: all
    pub max_cloud: Option<f64>,
    /// at most this many items
    pub max_items: usize,
}

/// The JSON of a STAC request: GET (body None) or POST.
fn request(url: &str, body: Option<&Value>) -> Result<Value, String> {
    let post = body.map(Value::to_string);
    let bytes = janus_gdal::http_fetch(url, post.as_deref(), &["TIMEOUT=60", "MAX_RETRY=3", "RETRY_DELAY=2"])?;
    serde_json::from_slice(&bytes).map_err(|e| format!("{url}: not JSON ({e})"))
}

/// The items of a search, oldest first, the page after page of the API (`progress`: items so far). Clouds are
/// filtered here, which works with every API (the query extension is not everywhere).
pub fn search(s: &Search, progress: &dyn Fn(usize), cancel: &AtomicBool) -> Result<Vec<Item>, String> {
    let root = s.url.trim_end_matches('/');
    let mut body = json!({
        "collections": [s.collection],
        "bbox": s.bbox,
        "datetime": format!("{}T00:00:00Z/{}T23:59:59Z", s.start, s.end),
        "limit": 100,
    });
    let mut url = format!("{root}/search");
    let mut post = true;
    let mut items: Vec<Item> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for _page in 0..1000 {
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        let page = request(&url, post.then_some(&body))?;
        if let Some(m) = page.get("code").and_then(Value::as_str) {
            let d = page.get("description").and_then(Value::as_str).unwrap_or("");
            return Err(format!("{m}: {d}"));
        }
        let feats = page.get("features").and_then(Value::as_array).ok_or("the answer has no features")?;
        for f in feats {
            let Some(it) = parse_item(f) else { continue };
            if s.max_cloud.is_some_and(|m| it.cloud.is_some_and(|c| c > m)) || !seen.insert(it.id.clone()) {
                continue;
            }
            items.push(it);
        }
        // before the count, so that repeated scenes do not use up max_items
        items = latest_processing(items);
        progress(items.len());
        if items.len() >= s.max_items || feats.is_empty() {
            break;
        }
        let next = page
            .get("links")
            .and_then(Value::as_array)
            .and_then(|l| l.iter().find(|l| l.get("rel").and_then(Value::as_str) == Some("next")));
        let Some(next) = next else { break };
        let Some(href) = next.get("href").and_then(Value::as_str) else { break };
        url = href.to_string();
        // a POST link carries its body (to merge with ours), else it is a GET of its URL
        post = next.get("method").and_then(Value::as_str).is_some_and(|m| m.eq_ignore_ascii_case("POST"));
        if post && let Some(b) = next.get("body").and_then(Value::as_object) {
            let merge = next.get("merge").and_then(Value::as_bool).unwrap_or(false);
            if !merge {
                body = json!({});
            }
            for (k, v) in b {
                body[k] = v.clone();
            }
        }
    }
    items.truncate(s.max_items);
    items.sort_by(|a, b| a.time.total_cmp(&b.time).then(a.id.cmp(&b.id)));
    Ok(items)
}

/// A collection of a catalog: its id and title.
pub fn collections(url: &str) -> Result<Vec<(String, String)>, String> {
    let root = url.trim_end_matches('/');
    let v = request(&format!("{root}/collections?limit=1000"), None)?;
    let list = v.get("collections").and_then(Value::as_array).ok_or("the answer lists no collections")?;
    let mut out: Vec<(String, String)> = list
        .iter()
        .filter_map(|c| {
            let id = c.get("id")?.as_str()?.to_string();
            let title = c.get("title").and_then(Value::as_str).unwrap_or("").to_string();
            Some((id, title))
        })
        .collect();
    out.sort_by_key(|a| a.0.to_lowercase());
    Ok(out)
}

/// A band a series can have: an asset key, what to call it, its wavelength, whether it masks clouds.
#[derive(Clone, Debug, PartialEq)]
pub struct BandChoice {
    pub key: String,
    /// "Red (B04)": what the band roles and the Display panel go by
    pub label: String,
    pub wavelength_nm: Option<f64>,
    pub quality: QaRule,
}

/// A quality band recognised by its key: Sentinel-2's scene classification, Landsat C2's QA_PIXEL.
pub fn quality_rule(key: &str) -> QaRule {
    let k = key.to_ascii_lowercase();
    if k == "scl" || k.starts_with("scl_") {
        QaRule::Scl
    } else if k == "qa_pixel" {
        QaRule::LandsatC2
    } else if k == "fmask" {
        // HLS's: bits, not Fmask's codes
        QaRule::HlsFmask
    } else {
        QaRule::None
    }
}

/// What a band is called (the names janus_cube::roles knows), from its common name.
fn role_label(common: &str) -> Option<&'static str> {
    Some(match common {
        "coastal" => "Coastal aerosol",
        "blue" => "Blue",
        "green" => "Green",
        "red" => "Red",
        "yellow" => "Yellow",
        "pan" => "Panchromatic",
        "rededge" => "Red edge",
        "nir" => "NIR",
        "nir08" => "NIR (narrow)",
        "nir09" => "Water vapour",
        "cirrus" => "Cirrus",
        "swir16" | "swir1" => "SWIR 1",
        "swir22" | "swir2" => "SWIR 2",
        "lwir" | "lwir11" | "thermal" => "Thermal",
        "lwir12" => "Thermal 2",
        _ => return None,
    })
}

/// The bands of a search's items (single-band rasters), those with a wavelength first in its order.
pub fn band_choices(items: &[Item]) -> Vec<BandChoice> {
    let mut seen: BTreeMap<String, BandChoice> = BTreeMap::new();
    for it in items.iter().take(50) {
        for (key, a) in &it.assets {
            if seen.contains_key(key) || !a.is_band() {
                continue;
            }
            let quality = quality_rule(key);
            let common = a.common_name.as_deref().map(str::to_ascii_lowercase);
            let label = match common.as_deref().and_then(role_label) {
                // the reflectance bands: by their role (a red edge of Sentinel-2's three by its key)
                Some(r) if quality == QaRule::None => {
                    if key.eq_ignore_ascii_case(common.as_deref().unwrap_or("")) {
                        r.to_string()
                    } else {
                        format!("{r} ({key})")
                    }
                }
                _ if quality == QaRule::Scl => "SCL (scene classification)".into(),
                // a radar's polarizations
                _ if ["vv", "vh", "hh", "hv"].contains(&key.to_ascii_lowercase().as_str()) => key.to_uppercase(),
                _ if quality == QaRule::LandsatC2 => "QA_PIXEL".into(),
                _ if quality == QaRule::HlsFmask => "Fmask".into(),
                _ => key.clone(),
            };
            seen.insert(
                key.clone(),
                BandChoice {
                    key: key.clone(),
                    label,
                    wavelength_nm: a.wavelength_nm.filter(|_| quality == QaRule::None),
                    quality,
                },
            );
        }
    }
    let mut v: Vec<BandChoice> = seen.into_values().collect();
    v.sort_by(|a, b| match (a.wavelength_nm, b.wavelength_nm) {
        (Some(x), Some(y)) => x.total_cmp(&y),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        _ => crate::inputs::natural_cmp(&a.key, &b.key),
    });
    v
}

/// The bands ticked at first: the collection's, else blue, green, red, NIR, SWIR 1, SWIR 2 and a quality band.
pub fn default_bands(choices: &[BandChoice], preset: Option<&[&str]>) -> Vec<String> {
    if let Some(p) = preset {
        let v: Vec<String> = p.iter().filter(|k| choices.iter().any(|c| c.key == **k)).map(|k| k.to_string()).collect();
        if !v.is_empty() {
            return v;
        }
    }
    let mut v = Vec::new();
    for want in ["Blue", "Green", "Red", "NIR", "SWIR 1", "SWIR 2"] {
        if let Some(c) = choices.iter().find(|c| c.label == want || c.label.starts_with(&format!("{want} ("))) {
            v.push(c.key.clone());
        }
    }
    if !v.iter().any(|k| choices.iter().any(|c| &c.key == k && c.label.starts_with("NIR")))
        && let Some(c) = choices.iter().find(|c| c.label.starts_with("NIR"))
    {
        v.push(c.key.clone());
    }
    if let Some(c) = choices.iter().find(|c| c.quality != QaRule::None) {
        v.push(c.key.clone());
    }
    v
}

/// Items of the same day (UTC), mosaicked into one date of the series. A radar's are of one pass too: the two passes
/// of a day see the ground from two sides, and are two dates.
#[derive(Clone, Debug, PartialEq)]
pub struct DateGroup {
    pub day: i64,
    /// Unix seconds of its first item
    pub time: f64,
    /// the radar's pass its items share ("descending 83"), when they have one
    pub pass: Option<String>,
    /// indices into the items
    pub items: Vec<usize>,
    /// the mean cloud cover of its items (%)
    pub cloud: Option<f64>,
}

pub fn group_by_day(items: &[Item]) -> Vec<DateGroup> {
    group_by_day_of(items, &(0..items.len()).collect::<Vec<_>>())
}

/// The days of some of the items (`which`, indices into them).
pub fn group_by_day_of(items: &[Item], which: &[usize]) -> Vec<DateGroup> {
    // the day and, of a radar, the pass: its direction and relative orbit
    type Key<'a> = (i64, Option<(&'a str, Option<i64>)>);
    let mut by: BTreeMap<Key, Vec<usize>> = BTreeMap::new();
    for &i in which {
        let it = &items[i];
        let pass = it.orbit_state.as_deref().filter(|_| it.is_radar()).map(|s| (s, it.relative_orbit));
        by.entry((it.day(), pass)).or_default().push(i);
    }
    let mut groups: Vec<DateGroup> = by
        .into_iter()
        .map(|((day, _), idx)| {
            let c: Vec<f64> = idx.iter().filter_map(|&i| items[i].cloud).collect();
            let cloud = (!c.is_empty()).then(|| c.iter().sum::<f64>() / c.len() as f64);
            let time = idx.iter().map(|&i| items[i].time).fold(f64::INFINITY, f64::min);
            DateGroup { day, time, pass: common_pass(items, &idx), items: idx, cloud }
        })
        .collect();
    groups.sort_by(|a, b| a.time.total_cmp(&b.time));
    groups
}

/// The days with more than one date (a radar's two passes): the series' dates then need their time.
pub fn repeated_days<'a>(groups: impl IntoIterator<Item = &'a DateGroup>) -> std::collections::BTreeSet<i64> {
    let mut seen = std::collections::BTreeSet::new();
    groups.into_iter().filter(|g| !seen.insert(g.day)).map(|g| g.day).collect()
}

/// A radar's pass over the area: its direction and relative orbit, the items of it. Scenes of one pass see the
/// ground from the same side and angle; mixing passes makes false steps in a series.
#[derive(Clone, Debug, PartialEq)]
pub struct Orbit {
    pub state: String,
    pub relative: Option<i64>,
    pub items: Vec<usize>,
}

impl Orbit {
    /// "descending 83"
    pub fn label(&self) -> String {
        pass_label(&self.state, self.relative)
    }
}

fn pass_label(state: &str, relative: Option<i64>) -> String {
    match relative {
        Some(r) => format!("{state} {r}"),
        None => state.to_string(),
    }
}

/// The pass all of the items `which` share ("descending 83"): None when they differ or one has none.
fn common_pass(items: &[Item], which: &[usize]) -> Option<String> {
    let of = |i: usize| items[i].orbit_state.as_deref().map(|st| (st, items[i].relative_orbit));
    let first = of(*which.first()?)?;
    which.iter().all(|&i| of(i) == Some(first)).then(|| pass_label(first.0, first.1))
}

/// The pass told by a Sentinel-1 product's name in a path ("orbit 83"; the name does not say the direction): the
/// relative orbit from the absolute one by ESA's formulas, of S1A and S1B only (the offsets of S1C and S1D are not
/// confirmed).
pub fn orbit_from_name(path: &str) -> Option<String> {
    static NAME: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(concat!(
            r"(?:^|[^a-z0-9])s1([ab])[-_](?:iw|ew|wv|s[1-6])[-_][a-z0-9_-]*?",
            r"[0-9]{8}t[0-9]{6}[-_][0-9]{8}t[0-9]{6}[-_]([0-9]{6})[-_][0-9a-f]{6}"
        ))
        .unwrap()
    });
    let lower = path.to_ascii_lowercase();
    let c = NAME.captures(&lower)?;
    let absolute: i64 = c[2].parse().ok()?;
    let offset = if &c[1] == "a" { 73 } else { 27 };
    Some(format!("orbit {}", (absolute - offset).rem_euclid(175) + 1))
}

/// The passes of the items that have one (sat:orbit_state), the most items first; empty when none has.
pub fn orbits(items: &[Item]) -> Vec<Orbit> {
    let mut by: BTreeMap<(String, Option<i64>), Vec<usize>> = BTreeMap::new();
    for (i, it) in items.iter().enumerate() {
        if let Some(st) = &it.orbit_state {
            by.entry((st.clone(), it.relative_orbit)).or_default().push(i);
        }
    }
    let mut v: Vec<Orbit> = by.into_iter().map(|((state, relative), items)| Orbit { state, relative, items }).collect();
    v.sort_by(|a, b| b.items.len().cmp(&a.items.len()).then(a.label().cmp(&b.label())));
    v
}

/// What a collection's series is shown as when it opens (an index of the library): the VV in dB of a radar's scenes
/// known to be linear backscatter. Of others the values say it (radar.rs).
pub fn display_index(collection: &str) -> Option<&'static str> {
    let c = collection.to_ascii_lowercase();
    (c.starts_with("sentinel-1") && c.contains("rtc")).then_some("VVdB")
}

/// Whether a collection's scenes have a cloud cover to filter by (a radar's do not).
pub fn has_clouds(collection: &str) -> bool {
    !collection.to_ascii_lowercase().starts_with("sentinel-1")
}

/// A GeoJSON FeatureCollection of the items' footprints (id, date, clouds), for a vector layer.
pub fn footprints_geojson(items: &[Item]) -> String {
    let feats: Vec<Value> = items
        .iter()
        .filter(|it| !it.geometry.is_null())
        .map(|it| {
            json!({
                "type": "Feature",
                "geometry": it.geometry,
                "properties": {
                    "id": it.id,
                    "date": crate::dates::format_date(it.time, crate::TimeGranularity::Day),
                    "cloud_cover": it.cloud,
                    "tile": it.tile,
                },
            })
        })
        .collect();
    json!({"type": "FeatureCollection", "features": feats}).to_string()
}

// Planetary Computer: each collection's container is read through /vsiaz/ with a SAS token of its API, set as the
// container's options (VSISetPathSpecificOption) and renewed before it expires. The VRTs keep the paths without the
// token (they open again in later runs: see sign_vrt_inputs).

struct Sas {
    collection: String,
    account: String,
    container: String,
    /// Unix seconds
    expiry: f64,
}

static SAS: Mutex<Vec<Sas>> = Mutex::new(Vec::new());
static RENEWER: OnceLock<()> = OnceLock::new();

pub(crate) fn now() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// The account and container of an Azure Blob URL (https://account.blob.core.windows.net/container/...).
pub fn azure_blob(href: &str) -> Option<(String, String, String)> {
    let rest = href.strip_prefix("https://")?;
    let (host, path) = rest.split_once('/')?;
    let account = host.strip_suffix(".blob.core.windows.net")?;
    let (container, key) = path.split_once('/')?;
    Some((account.to_string(), container.to_string(), key.split('?').next().unwrap_or(key).to_string()))
}

fn fetch_token(collection: &str) -> Result<(String, f64), String> {
    let url = format!("https://planetarycomputer.microsoft.com/api/sas/v1/token/{collection}");
    let v = request(&url, None)?;
    let token = v.get("token").and_then(Value::as_str).ok_or("Planetary Computer gave no token")?;
    let expiry = v.get("msft:expiry").and_then(Value::as_str).and_then(parse_time).unwrap_or(now() + 1800.0);
    Ok((token.to_string(), expiry))
}

fn apply_token(account: &str, container: &str, token: &str) {
    let prefix = format!("/vsiaz/{container}/");
    janus_gdal::set_path_option(&prefix, "AZURE_STORAGE_ACCOUNT", Some(account));
    janus_gdal::set_path_option(&prefix, "AZURE_STORAGE_SAS_TOKEN", Some(token));
    janus_gdal::set_path_option(&prefix, "AZURE_NO_SIGN_REQUEST", Some("NO"));
}

/// A collection's container readable through /vsiaz/ (a token asked for unless one is still valid for 10 min).
pub fn sign_planetary(collection: &str, account: &str, container: &str) -> Result<(), String> {
    {
        let sas = SAS.lock().unwrap();
        if sas.iter().any(|s| s.account == account && s.container == container && s.expiry - now() > 600.0) {
            return Ok(());
        }
    }
    let (token, expiry) = fetch_token(collection)?;
    apply_token(account, container, &token);
    let mut sas = SAS.lock().unwrap();
    sas.retain(|s| !(s.account == account && s.container == container));
    sas.push(Sas { collection: collection.into(), account: account.into(), container: container.into(), expiry });
    drop(sas);
    RENEWER.get_or_init(|| {
        let _ = janus_gdal::thread::Builder::new().name("stac tokens".into()).spawn(|| {
            loop {
                std::thread::sleep(std::time::Duration::from_secs(60));
                let due: Vec<(String, String, String)> = SAS
                    .lock()
                    .unwrap()
                    .iter()
                    .filter(|s| s.expiry - now() < 600.0)
                    .map(|s| (s.collection.clone(), s.account.clone(), s.container.clone()))
                    .collect();
                for (c, a, k) in due {
                    let _ = sign_planetary(&c, &a, &k);
                }
            }
        });
    });
    Ok(())
}

/// The metadata item of a VRT that names what to sign before reading it: "collection account container", one per
/// line.
pub const SAS_METADATA: &str = "JANUS_PLANETARY_SAS";
/// The metadata item of a CDSE VRT marking EODATA S3 paths (`/vsis3/eodata/`).
pub const CDSE_METADATA: &str = "JANUS_CDSE_S3";

static CDSE_CREDS: Mutex<Option<(String, String)>> = Mutex::new(None);
#[cfg(test)]
static ENV_LOCK: Mutex<()> = Mutex::new(());

/// The variables the credentials are read from while a test holds an `EnvGuard`, instead of the process' own: to
/// set those while another thread reads any (GDAL does, opening a file) crashes on Linux.
#[cfg(test)]
static FAKE_ENV: Mutex<Option<std::collections::HashMap<String, String>>> = Mutex::new(None);

/// No credentials in the environment nor in the session, until dropped; one test at a time.
#[cfg(test)]
pub(crate) struct EnvGuard {
    creds: Option<(String, String)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

#[cfg(test)]
impl EnvGuard {
    pub(crate) fn new() -> Self {
        let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        *FAKE_ENV.lock().unwrap() = Some(Default::default());
        EnvGuard { creds: CDSE_CREDS.lock().unwrap().take(), _lock }
    }

    pub(crate) fn set(&self, k: &str, v: &str) {
        FAKE_ENV.lock().unwrap().as_mut().unwrap().insert(k.into(), v.into());
    }

    pub(crate) fn remove(&self, k: &str) {
        FAKE_ENV.lock().unwrap().as_mut().unwrap().remove(k);
    }
}

#[cfg(test)]
impl Drop for EnvGuard {
    fn drop(&mut self) {
        *FAKE_ENV.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *CDSE_CREDS.lock().unwrap_or_else(|e| e.into_inner()) = self.creds.take();
    }
}

/// Configures GDAL `/vsis3/eodata/` path-specific options for CDSE EODATA S3 access and caches the active
/// credentials for reopening CDSE VRTs during the session.
pub fn configure_cdse_s3(access_override: Option<&str>, secret_override: Option<&str>) -> Result<(), String> {
    let Some((access, secret)) = resolve_cdse_s3_keys(access_override, secret_override) else {
        return Err("CDSE image reading requires S3 keys (set in the STAC dialog or via CDSE_ACCESS_KEY_ID / \
             CDSE_SECRET_ACCESS_KEY or AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY)."
            .into());
    };
    const PREFIX: &str = "/vsis3/eodata/";
    janus_gdal::set_path_option(PREFIX, "AWS_S3_ENDPOINT", Some("eodata.dataspace.copernicus.eu"));
    janus_gdal::set_path_option(PREFIX, "AWS_HTTPS", Some("YES"));
    janus_gdal::set_path_option(PREFIX, "AWS_VIRTUAL_HOSTING", Some("FALSE"));
    janus_gdal::set_path_option(PREFIX, "AWS_NO_SIGN_REQUEST", Some("NO"));
    janus_gdal::set_path_option(PREFIX, "AWS_ACCESS_KEY_ID", Some(&access));
    janus_gdal::set_path_option(PREFIX, "AWS_SECRET_ACCESS_KEY", Some(&secret));
    janus_gdal::set_path_option(PREFIX, "GDAL_HTTP_TCP_KEEPALIVE", Some("YES"));
    *CDSE_CREDS.lock().unwrap() = Some((access, secret));
    Ok(())
}

/// VRTs written from Planetary Computer or CDSE: their containers/S3 paths configured before they are opened (a later
/// run, a reopened folder). Other inputs are left alone; a VRT is read only up to 1 MB to find the item.
pub fn sign_vrt_inputs(files: &[String]) {
    let sas_key = format!("<MDI key=\"{SAS_METADATA}\">");
    let cdse_key = format!("<MDI key=\"{CDSE_METADATA}\">");
    let mut cdse_done = false;
    for f in files {
        if !f.to_ascii_lowercase().ends_with(".vrt") || crate::is_remote_path(f) {
            continue;
        }
        let Ok(mut file) = std::fs::File::open(f) else { continue };
        let mut text = String::new();
        let _ = std::io::Read::read_to_string(&mut std::io::Read::take(&mut file, 1 << 20), &mut text);
        if let Some(at) = text.find(&sas_key) {
            let rest = &text[at + sas_key.len()..];
            let val = &rest[..rest.find("</MDI>").unwrap_or(0)];
            for line in val.lines() {
                let w: Vec<&str> = line.split_whitespace().collect();
                if w.len() == 3 {
                    let _ = sign_planetary(w[0], w[1], w[2]);
                }
            }
        }
        if !cdse_done && (text.contains(&cdse_key) || text.contains("/vsis3/eodata/")) {
            let cached = CDSE_CREDS.lock().unwrap().clone();
            let _ = match cached {
                Some((a, s)) => configure_cdse_s3(Some(&a), Some(&s)),
                None => configure_cdse_s3(None, None),
            };
            cdse_done = true;
        }
    }
}

/// What GDAL opens for an asset: Planetary Computer's through /vsiaz/ (signed), others as File > Open URL does.
pub fn asset_path(href: &str, planetary: bool) -> String {
    asset_path_with_auth(href, planetary, None)
}

/// What GDAL opens for an asset, optionally appending a BDC `access_token` query parameter to HTTP(S) URLs.
pub fn asset_path_with_auth(href: &str, planetary: bool, bdc_token: Option<&str>) -> String {
    if planetary && let Some((_, container, key)) = azure_blob(href) {
        return format!("/vsiaz/{container}/{key}");
    }
    if let Some(tok) = bdc_token.map(str::trim).filter(|t| !t.is_empty())
        && (href.starts_with("http://") || href.starts_with("https://"))
    {
        let signed = append_bdc_token(href, Some(tok));
        return crate::gdal_path(&signed);
    }
    crate::gdal_path(href)
}

/// The metadata items of a date's VRT with the sun the items give: the zenith (mean over the date's items) and the
/// azimuth (circular mean), in degrees, and the UTC time of its first item in mosaic order (ISO 8601).
pub const SUN_ZENITH_METADATA: &str = "STAC_SUN_ZENITH";
pub const SUN_AZIMUTH_METADATA: &str = "STAC_SUN_AZIMUTH";
pub const DATETIME_METADATA: &str = "STAC_DATETIME";
/// The metadata item of a date's VRT with the radar's pass of its items ("descending 83"), when all share one.
pub const ORBIT_METADATA: &str = "JANUS_ORBIT";

/// The mean of angles in degrees on the circle, in [0, 360) (the mean of 359 and 1 is 0).
pub fn circular_mean_deg(angles: &[f64]) -> Option<f64> {
    if angles.is_empty() {
        return None;
    }
    let (s, c) = angles.iter().fold((0.0, 0.0), |(s, c), a| (s + a.to_radians().sin(), c + a.to_radians().cos()));
    let m = s.atan2(c).to_degrees();
    Some(if m < 0.0 { m + 360.0 } else { m })
}

/// An ISO 8601 UTC time of Unix seconds ("2023-07-23T13:22:29Z").
pub fn iso_time(unix: f64) -> String {
    let secs = unix.floor() as i64;
    let (day, rest) = (secs.div_euclid(86400), secs.rem_euclid(86400));
    let (y, m, d) = civil_from_days(day);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rest / 3600, rest % 3600 / 60, rest % 60)
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// The metadata item of a date's VRT that holds the hrefs of its items' Sentinel-2 granule metadata (MTD_TL.xml),
/// space-separated, in the order of STAC_ITEMS (items without one left out). They are the items' own hrefs;
/// `granule_path` makes them readable.
pub const GRANULE_METADATA: &str = "STAC_GRANULE_METADATA";

/// The assets that carry a Sentinel-2 tile's MTD_TL.xml: Earth Search's, Planetary Computer's.
const GRANULE_ASSETS: [&str; 2] = ["granule_metadata", "granule-metadata"];

/// The href of an item's granule metadata, if it has one.
pub fn granule_href(item: &Item) -> Option<&str> {
    GRANULE_ASSETS.iter().find_map(|k| item.assets.get(*k)).map(|a| a.href.as_str()).filter(|h| !h.is_empty())
}

/// What GDAL reads a granule metadata href with: Planetary Computer's blobs through /vsiaz/ (the container's SAS is
/// set by `sign_planetary` or `sign_vrt_inputs`), other hrefs as `asset_path` opens them, local paths as they are.
pub fn granule_path(href: &str) -> String {
    asset_path(href, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hls_scales_its_reflectances_and_masks_by_fmask_bits() {
        let a = |cn: Option<&str>| {
            let mut v = json!({"href": "https://hls2euwest.blob.core.windows.net/hls2/x.tif",
                "type": "image/tiff; application=geotiff; profile=cloud-optimized", "roles": ["data"]});
            if let Some(c) = cn {
                v["eo:bands"] = json!([{"name": "x", "common_name": c}]);
            }
            v
        };
        let f = |id: &str| {
            json!({"type": "Feature", "id": id, "collection": "hls2-s30", "geometry": null,
                "properties": {"datetime": "2023-07-29T14:27:19Z", "platform": "sentinel-2b", "eo:cloud_cover": 7.0,
                    "proj:epsg": 32620},
                "assets": {"B04": a(Some("red")), "B8A": a(None), "B10": a(Some("cirrus")), "B11": a(Some("swir16")),
                    "Fmask": a(None), "SZA": a(None)}})
        };
        let s30 = parse_item(&f("HLS.S30.T20LMQ.2023210T142719.v2.0")).unwrap();
        assert_eq!(s30.assets["B04"].scale, Some(1e-4));
        assert_eq!(s30.assets["B11"].scale, Some(1e-4), "S30's B11 is a SWIR");
        assert_eq!(s30.assets["B8A"].common_name.as_deref(), Some("nir08"));
        assert_eq!(s30.assets["Fmask"].scale, None);
        assert_eq!(s30.assets["SZA"].scale, None);
        let l30 = parse_item(&f("HLS.L30.T20LMQ.2023205T143343.v2.0")).unwrap();
        assert_eq!(l30.assets["B10"].scale, Some(0.01), "L30's B10 and B11 are thermal");
        let choices = band_choices(&[s30]);
        let fm = choices.iter().find(|c| c.key == "Fmask").unwrap();
        assert_eq!((fm.quality, fm.label.as_str()), (QaRule::HlsFmask, "Fmask"));
        assert_eq!(choices.iter().find(|c| c.key == "B8A").unwrap().label, "NIR (narrow) (B8A)");
    }

    fn feature() -> Value {
        json!({
            "type": "Feature",
            "id": "S2A_T20LMP_20240728T142957_L2A",
            "collection": "sentinel-2-c1-l2a",
            "geometry": {"type": "Polygon", "coordinates": [[[-63.9, -10.0], [-62.9, -10.0], [-62.9, -9.0], [-63.9, -10.0]]]},
            "properties": {
                "datetime": "2024-07-28T14:35:43.951000Z",
                "platform": "sentinel-2a",
                "eo:cloud_cover": 0.14,
                "proj:epsg": 32720,
                "grid:code": "MGRS-20LMP",
            },
            "assets": {
                "red": {
                    "href": "https://e84.s3.amazonaws.com/20/L/MP/B04.tif",
                    "type": "image/tiff; application=geotiff; profile=cloud-optimized",
                    "roles": ["data", "reflectance"],
                    "proj:shape": [10980, 10980],
                    "proj:transform": [10, 0, 399960, 0, -10, 8900020],
                    "eo:bands": [{"name": "B04", "common_name": "red", "center_wavelength": 0.665}],
                    "raster:bands": [{"nodata": 0, "data_type": "uint16", "scale": 0.0001, "offset": -0.1}],
                },
                "scl": {
                    "href": "https://e84.s3.amazonaws.com/20/L/MP/SCL.tif",
                    "type": "image/tiff; application=geotiff",
                    "roles": ["data"],
                    "proj:shape": [5490, 5490],
                    "proj:transform": [20, 0, 399960, 0, -20, 8900020],
                    "raster:bands": [{"nodata": 0, "data_type": "uint8"}],
                },
                "visual": {
                    "href": "https://e84.s3.amazonaws.com/20/L/MP/TCI.tif",
                    "type": "image/tiff; application=geotiff",
                    "roles": ["visual"],
                    "eo:bands": [{"common_name": "red"}, {"common_name": "green"}, {"common_name": "blue"}],
                },
                "thumbnail": {"href": "https://e84.s3.amazonaws.com/t.jpg", "type": "image/jpeg", "roles": ["thumbnail"]},
            },
        })
    }

    #[test]
    fn times() {
        assert_eq!(parse_time("1970-01-02T00:00:00Z"), Some(86400.0));
        assert_eq!(parse_time("1970-01-01T01:00:00.5+01:00"), Some(0.5));
        assert_eq!(parse_time("2024-07-27T00:00:00.000000Z"), parse_time("2024-07-27"));
        assert!(parse_time("July").is_none());
    }

    #[test]
    fn items_and_bands() {
        let it = parse_item(&feature()).unwrap();
        assert_eq!((it.tile.as_str(), it.crs.as_deref(), it.cloud), ("MGRS-20LMP", Some("EPSG:32720"), Some(0.14)));
        let red = &it.assets["red"];
        assert_eq!(red.gt, Some([399960.0, 10.0, 0.0, 8900020.0, 0.0, -10.0]));
        assert_eq!(red.shape, Some([10980, 10980]));
        assert_eq!((red.scale, red.offset, red.nodata), (Some(1e-4), Some(-0.1), Some(0.0)));
        assert_eq!(red.data_type.as_deref(), Some("UInt16"));
        assert!((red.wavelength_nm.unwrap() - 665.0).abs() < 1e-9);
        let c = band_choices(&[it]);
        // the visual composite and the thumbnail are not bands; reflectance first
        assert_eq!(c.iter().map(|c| c.key.as_str()).collect::<Vec<_>>(), ["red", "scl"]);
        assert_eq!((c[0].label.as_str(), c[1].label.as_str()), ("Red", "SCL (scene classification)"));
        assert_eq!(c[1].quality, QaRule::Scl);
        assert_eq!(default_bands(&c, None), ["red", "scl"]);
        assert_eq!(default_bands(&c, Some(&["B04", "scl"])), ["scl"]);
    }

    #[test]
    fn sentinel2_offset_by_baseline() {
        // Planetary Computer: no raster:bands; the baseline says whether 1000 was added
        let mut f = feature();
        f["properties"]["s2:processing_baseline"] = json!("05.11");
        f["assets"]["red"].as_object_mut().unwrap().remove("raster:bands");
        let a = &parse_item(&f).unwrap().assets["red"];
        assert_eq!((a.scale, a.offset), (Some(1e-4), Some(-0.1)));
        f["properties"]["s2:processing_baseline"] = json!("03.01");
        let a = &parse_item(&f).unwrap().assets["red"];
        assert_eq!((a.scale, a.offset), (Some(1e-4), Some(0.0)));
    }

    #[test]
    fn sentinel2_offset_already_applied() {
        // Earth Search's sentinel-2-l2a: the offset is given but was already taken off the files
        let mut f = feature();
        let offsets = |f: &Value| {
            let it = parse_item(f).unwrap();
            (it.assets["red"].offset, it.assets["scl"].offset)
        };
        assert_eq!(offsets(&f), (Some(-0.1), None), "not said (Collection 1)");
        f["properties"]["earthsearch:boa_offset_applied"] = json!(false);
        assert_eq!(offsets(&f), (Some(-0.1), None));
        f["properties"]["earthsearch:boa_offset_applied"] = json!(true);
        assert_eq!(offsets(&f), (Some(0.0), None));
        assert_eq!(parse_item(&f).unwrap().assets["red"].scale, Some(1e-4));
    }

    /// A processing of a scene: its id, tile, datastrip start, baseline and generation time.
    fn processing(id: &str, tile: &str, start: &str, baseline: &str, generated: &str) -> Item {
        let mut f = feature();
        f["id"] = json!(id);
        f["properties"]["grid:code"] = json!(tile);
        f["properties"]["s2:datastrip_id"] =
            json!(format!("S2B_OPER_MSI_L2A_DS_2BPS_20230728T154244_S{start}_N{baseline}"));
        f["properties"]["s2:processing_baseline"] = json!(baseline);
        f["properties"]["s2:generation_time"] = json!(generated);
        parse_item(&f).unwrap()
    }

    #[test]
    fn only_the_latest_processing_of_a_scene() {
        let (s1, s2) = ("20230728T132240", "20230728T132301");
        let (old, new) = ("2023-07-28T15:00:00Z", "2024-05-01T00:00:00Z");
        let a = processing("a", "MGRS-20LMP", s1, "05.09", old);
        assert_eq!(a.datastrip.as_deref(), Some(s1));
        assert_eq!((a.baseline, a.generation_time.as_deref()), (Some(5.09), Some(old)));
        let no_datastrip = parse_item(&feature()).unwrap();
        let items = vec![
            processing("z-old-baseline", "MGRS-20LMP", s1, "05.00", new),
            no_datastrip.clone(),
            processing("other-tile", "MGRS-20LMQ", s1, "05.00", old),
            processing("b-newer-baseline", "MGRS-20LMP", s1, "05.10", old),
            processing("other-half", "MGRS-20LMP", s2, "05.00", old),
            no_datastrip.clone(),
            a,
        ];
        let ids = |v: &[Item]| v.iter().map(|i| i.id.clone()).collect::<Vec<_>>();
        let kept = latest_processing(items);
        let plain = no_datastrip.id.as_str();
        assert_eq!(ids(&kept), [plain, "other-tile", "b-newer-baseline", "other-half", plain]);
        // the same baseline: the last generated, whatever the order
        let pair =
            vec![processing("a", "MGRS-20LMP", s1, "05.09", new), processing("b", "MGRS-20LMP", s1, "05.09", old)];
        assert_eq!(ids(&latest_processing(pair.clone())), ["a"]);
        assert_eq!(ids(&latest_processing(pair.into_iter().rev().collect())), ["a"]);
    }

    #[test]
    fn days_and_blobs() {
        let mut a = parse_item(&feature()).unwrap();
        let mut b = a.clone();
        b.time += 3600.0;
        b.cloud = Some(10.14);
        a.id = "a".into();
        let mut c = a.clone();
        c.time += 86400.0 * 5.0;
        let g = group_by_day(&[a, b, c]);
        assert_eq!(g.len(), 2);
        assert_eq!(g[0].items, [0, 1]);
        assert!((g[0].cloud.unwrap() - 5.14).abs() < 1e-9);
        assert_eq!(
            azure_blob("https://sentinel2l2a01.blob.core.windows.net/sentinel2-l2/20/L/B04.tif?x=1"),
            Some(("sentinel2l2a01".into(), "sentinel2-l2".into(), "20/L/B04.tif".into()))
        );
        assert_eq!(
            asset_path("https://sentinel2l2a01.blob.core.windows.net/sentinel2-l2/20/B04.tif", true),
            "/vsiaz/sentinel2-l2/20/B04.tif"
        );
        assert_eq!(asset_path("https://h/x/B04.tif", false), "/vsicurl/https://h/x/B04.tif");
    }

    /// The granule metadata of Earth Search and Planetary Computer items, and what GDAL reads their hrefs with.
    #[test]
    fn granule_metadata_hrefs() {
        let mut f = feature();
        f["assets"]["granule_metadata"] =
            json!({"href": "https://h/x/metadata.xml", "type": "application/xml", "roles": ["metadata"]});
        let it = parse_item(&f).unwrap();
        assert_eq!(granule_href(&it), Some("https://h/x/metadata.xml"));
        f["assets"].as_object_mut().unwrap().remove("granule_metadata");
        f["assets"]["granule-metadata"] = json!({"href": "https://sentinel2l2a01.blob.core.windows.net/sentinel2-l2/23/L/KC/MTD_TL.xml", "type": "application/xml"});
        let it = parse_item(&f).unwrap();
        assert_eq!(granule_path(granule_href(&it).unwrap()), "/vsiaz/sentinel2-l2/23/L/KC/MTD_TL.xml");
        assert_eq!(granule_path("https://h/x/metadata.xml"), "/vsicurl/https://h/x/metadata.xml");
        assert_eq!(granule_path("s3://b/k/metadata.xml"), "/vsis3/b/k/metadata.xml");
        assert_eq!(granule_path("C:\\data\\MTD_TL.xml"), "C:\\data\\MTD_TL.xml");
        f["assets"].as_object_mut().unwrap().remove("granule-metadata");
        assert_eq!(granule_href(&parse_item(&f).unwrap()), None);
    }

    /// Sentinel-1 RTC: its passes read, the most frequent first; the polarizations named as such; shown in dB.
    #[test]
    fn radar_passes() {
        let mut f = feature();
        f["properties"]["sat:orbit_state"] = json!("descending");
        f["properties"]["sat:relative_orbit"] = json!(83);
        let it = parse_item(&f).unwrap();
        assert_eq!((it.orbit_state.as_deref(), it.relative_orbit), (Some("descending"), Some(83)));
        let pass = |st: &str, r: i64| Item { orbit_state: Some(st.into()), relative_orbit: Some(r), ..it.clone() };
        let items =
            vec![pass("ascending", 10), pass("descending", 83), pass("descending", 83), Item { ..Default::default() }];
        let o = orbits(&items);
        assert_eq!(o.len(), 2);
        assert_eq!((o[0].label(), o[0].items.clone()), ("descending 83".to_string(), vec![1, 2]));
        assert_eq!(group_by_day_of(&items, &o[1].items).len(), 1);
        assert!(orbits(&items[3..]).is_empty());
        // two passes on a day are two dates, by their time; optical scenes of two orbits are still one
        let vv = |st: &str, r: i64, h: f64| {
            let mut it = pass(st, r);
            it.time = (it.time / 86400.0).floor() * 86400.0 + h * 3600.0;
            it.assets.insert("vv".into(), Asset::default());
            it
        };
        let day = vec![vv("ascending", 10, 22.5), vv("descending", 83, 9.8), vv("descending", 83, 9.9)];
        let g = group_by_day(&day);
        assert_eq!(g.iter().map(|g| g.items.clone()).collect::<Vec<_>>(), [vec![1, 2], vec![0]]);
        assert_eq!((g[0].pass.as_deref(), g[1].pass.as_deref()), (Some("descending 83"), Some("ascending 10")));
        assert_eq!(repeated_days(&g).into_iter().collect::<Vec<_>>(), [day[0].day()]);
        assert_eq!(group_by_day(&items[..3]).len(), 1);
        assert_eq!(display_index("sentinel-1-rtc"), Some("VVdB"));
        // a south-up proj:transform is not trusted (the file's grid is read instead)
        assert_eq!(geotransform(&json!([10.0, 0.0, 339780.0, 0.0, -10.0, 9016350.0])).map(|g| g[3]), Some(9016350.0));
        assert!(geotransform(&json!([10.0, 0.0, 339779.26, 0.0, 10.0, 8792067.35, 0.0, 0.0, 1.0])).is_none());
        assert!(!has_clouds("sentinel-1-rtc") && has_clouds("sentinel-2-l2a"));
        assert!(crate::calc::indices::find("VVdB").is_some_and(|i| i.formula == "10.0 * log10(VV)"));
    }

    #[test]
    fn catalogs_include_new_bdc_and_cdse() {
        assert_eq!(CATALOGS.len(), 4);
        let bdc = CATALOGS.iter().find(|c| c.id == "bdc").expect("bdc catalog");
        assert!(bdc.help.contains("BDC_ACCESS_KEY"));
        assert!(bdc.help.contains("2027-01-04"));
        for id in ["AMZ1-WFI-L4-SR-1", "landsat-tsirf-bimonthly-1", "landsat-tsirf-yearly-1"] {
            assert!(bdc.collections.iter().any(|c| c.id == id), "missing BDC collection {id}");
        }
        let amz = bdc.collections.iter().find(|c| c.id == "AMZ1-WFI-L4-SR-1").unwrap();
        assert_eq!(amz.bands, &["BAND1", "BAND2", "BAND3", "BAND4", "CMASK"]);
        let glad = bdc.collections.iter().find(|c| c.id == "landsat-tsirf-bimonthly-1").unwrap();
        assert_eq!(glad.bands, &["blue", "green", "red", "nir", "swir1", "swir2", "thermal"]);

        let cdse = CATALOGS.iter().find(|c| c.id == "cdse").expect("cdse catalog");
        assert_eq!(cdse.url, "https://stac.dataspace.copernicus.eu/v1");
        let s2 = cdse.collections.iter().find(|c| c.id == "sentinel-2-l2a").unwrap();
        assert_eq!(s2.bands, &["B02_10m", "B03_10m", "B04_10m", "B08_10m", "B11_20m", "B12_20m", "SCL_20m"]);
        // the GRD scenes are digital numbers in the radar's geometry: neither offered nor taken for backscatter
        assert!(!cdse.collections.iter().any(|c| c.id.contains("grd")));
        assert_eq!(display_index("sentinel-1-grd"), None);
        let s1 = cdse.collections.iter().find(|c| c.id == "sentinel-1-global-mosaics").unwrap();
        assert_eq!(s1.bands, &["VV", "VH"]);
        assert_eq!(display_index(s1.id), None);
        assert!(!has_clouds(s1.id));
    }

    /// An item of CDSE's Sentinel-1 monthly mosaics, as its API answers: the grid, the type and the no data are its
    /// assets' own.
    #[test]
    fn cdse_radar_mosaics() {
        let asset = |pol: &str| {
            json!({
                "href": format!("s3://eodata/Global-Mosaics/Sentinel-1/S1SAR_L3_IW_MCM/2026/11/01/x/{pol}.tif"),
                "type": "image/tiff; application=geotiff; profile=cloud-optimized",
                "proj:code": "EPSG:32720",
                "proj:shape": [5004, 5004],
                "proj:transform": [20.0, 0.0, 499980.0, 0.0, -20.0, 8900020.0],
                "nodata": -32768,
                "data_type": "float32",
            })
        };
        let it = parse_item(&json!({
            "id": "Sentinel-1_IW_mosaic_2026_M11_20LNP_0_0",
            "collection": "sentinel-1-global-mosaics",
            "geometry": null,
            "properties": {"datetime": "2026-11-01T00:00:00.000000Z", "grid:code": "MGRS-20LNP"},
            "assets": {"VV": asset("VV"), "VH": asset("VH")},
        }))
        .unwrap();
        let vv = &it.assets["VV"];
        assert_eq!((vv.crs.as_deref(), vv.shape), (Some("EPSG:32720"), Some([5004, 5004])));
        assert_eq!(vv.gt, Some([499980.0, 20.0, 0.0, 8900020.0, 0.0, -20.0]));
        assert_eq!((vv.data_type.as_deref(), vv.nodata), (Some("Float32"), Some(-32768.0)));
        assert!(it.orbit_state.is_none() && orbits(&[it]).is_empty());
    }

    #[test]
    fn provider_detection_and_bdc_deadline() {
        assert!(is_bdc("https://data.inpe.br/bdc/stac/v1"));
        assert!(!is_bdc("https://stac.dataspace.copernicus.eu/v1"));
        assert!(is_cdse("https://stac.dataspace.copernicus.eu/v1"));
        assert!(!is_cdse("https://data.inpe.br/bdc/stac/v1"));

        let expected = (days_from_civil(2027, 1, 4) * 86400 + 3 * 3600) as f64;
        assert_eq!(BDC_TOKEN_REQUIRED_UNIX, expected);
        assert_eq!(parse_time("2027-01-04T03:00:00Z"), Some(BDC_TOKEN_REQUIRED_UNIX));
        assert!(!bdc_token_required(BDC_TOKEN_REQUIRED_UNIX - 1.0));
        assert!(bdc_token_required(BDC_TOKEN_REQUIRED_UNIX));
        assert!(bdc_token_required(BDC_TOKEN_REQUIRED_UNIX + 1.0));
    }

    #[test]
    fn bdc_token_append_and_asset_paths() {
        let url = "https://data.inpe.br/bdc/data/s2/B04.tif";
        assert_eq!(append_bdc_token(url, None), url);
        assert_eq!(append_bdc_token(url, Some("")), url);
        assert_eq!(append_bdc_token(url, Some("   ")), url);
        assert_eq!(append_bdc_token(url, Some(" tok123 ")), format!("{url}?access_token=tok123"));
        let with_q = "https://data.inpe.br/bdc/data/s2/B04.tif?foo=1";
        assert_eq!(append_bdc_token(with_q, Some("tok123")), format!("{with_q}&access_token=tok123"));
        let already = "https://data.inpe.br/bdc/data/s2/B04.tif?access_token=old";
        assert_eq!(append_bdc_token(already, Some("new")), already);

        assert_eq!(
            asset_path_with_auth(url, false, Some("tok123")),
            "/vsicurl/https://data.inpe.br/bdc/data/s2/B04.tif?access_token=tok123"
        );
        assert_eq!(
            asset_path_with_auth("s3://eodata/Sentinel-2/B02_10m.jp2", false, None),
            "/vsis3/eodata/Sentinel-2/B02_10m.jp2"
        );
        assert_eq!(
            asset_path_with_auth(
                "https://sentinel2l2a01.blob.core.windows.net/sentinel2-l2/20/B04.tif",
                true,
                Some("x")
            ),
            "/vsiaz/sentinel2-l2/20/B04.tif"
        );
    }

    #[test]
    fn parse_item_glad_tile_and_cdse_stac11() {
        let glad = json!({
            "type": "Feature",
            "id": "landsat-tsirf-bimonthly_060W_10S_20240101_20240229",
            "collection": "landsat-tsirf-bimonthly-1",
            "geometry": null,
            "properties": {"datetime": "2024-01-01T00:00:00Z"},
            "assets": {
                "swir1": {
                    "href": "https://data.inpe.br/bdc/data/landsat-tsirf-bimonthly/v1/060W/10S/2024/swir1.tif",
                    "type": "image/tiff",
                    "roles": ["data"],
                    "eo:bands": [{"common_name": "swir1", "center_wavelength": 1.61}]
                },
                "thermal": {
                    "href": "https://data.inpe.br/bdc/data/landsat-tsirf-bimonthly/v1/060W/10S/2024/thermal.tif",
                    "type": "image/tiff",
                    "roles": ["data"],
                    "eo:bands": [{"common_name": "thermal", "center_wavelength": 10.9}]
                }
            }
        });
        let it = parse_item(&glad).unwrap();
        assert_eq!(it.tile, "060W_10S");
        let choices = band_choices(&[it]);
        assert_eq!(choices.iter().map(|c| c.label.as_str()).collect::<Vec<_>>(), ["SWIR 1", "Thermal"]);
        assert_eq!(glad_tile_in("bad_1234W_10S_item"), None);
        assert_eq!(glad_tile_in("000E_00N"), Some("000E_00N"));

        // CDSE STAC 1.1.0: JPEG 2000 bands, `bands` array, per-asset proj:code and raster:scale/offset, SCL_20m
        let cdse = json!({
            "type": "Feature",
            "id": "S2C_MSIL2A_20261213T083341_N0513_R021_T38VNK_20261213T093817",
            "collection": "sentinel-2-l2a",
            "geometry": null,
            "properties": {"datetime": "2026-12-13T08:33:41Z", "grid:code": "MGRS-38VNK", "eo:cloud_cover": 5.0},
            "assets": {
                "B04_10m": {
                    "href": "s3://eodata/Sentinel-2/MSI/L2A/T38VNK_B04_10m.jp2",
                    "type": "image/jp2",
                    "roles": ["data", "reflectance"],
                    "proj:code": "EPSG:32638",
                    "proj:shape": [10980, 10980],
                    "proj:transform": [10, 0, 499980, 0, -10, 6500040],
                    "nodata": 0,
                    "data_type": "uint16",
                    "raster:scale": 0.0001,
                    "raster:offset": -0.1,
                    "bands": [{"name": "B04", "eo:common_name": "red", "eo:center_wavelength": 0.665}]
                },
                "SCL_20m": {
                    "href": "s3://eodata/Sentinel-2/MSI/L2A/T38VNK_SCL_20m.jp2",
                    "type": "image/jp2",
                    "roles": ["data"],
                    "proj:code": "EPSG:32638",
                    "proj:shape": [5490, 5490],
                    "proj:transform": [20, 0, 499980, 0, -20, 6500040],
                    "nodata": 0,
                    "data_type": "uint8"
                },
                "TCI_10m": {
                    "href": "s3://eodata/Sentinel-2/MSI/L2A/T38VNK_TCI_10m.jp2",
                    "type": "image/jp2",
                    "roles": ["visual"]
                }
            }
        });
        let s2 = parse_item(&cdse).unwrap();
        let b04 = &s2.assets["B04_10m"];
        assert!(b04.is_band());
        assert_eq!(b04.crs.as_deref(), Some("EPSG:32638"));
        assert_eq!(b04.data_type.as_deref(), Some("UInt16"));
        assert_eq!((b04.scale, b04.offset, b04.nodata), (Some(1e-4), Some(-0.1), Some(0.0)));
        assert!(!s2.assets["TCI_10m"].is_band());
        let choices = band_choices(&[s2]);
        assert_eq!(choices.iter().map(|c| c.key.as_str()).collect::<Vec<_>>(), ["B04_10m", "SCL_20m"]);
        assert_eq!(choices[0].label, "Red (B04_10m)");
        assert_eq!((choices[1].quality, choices[1].label.as_str()), (QaRule::Scl, "SCL (scene classification)"));
    }

    #[test]
    fn auth_env_and_cdse_vrt_signing() {
        let g = EnvGuard::new();

        assert_eq!(resolve_bdc_token(None), None);
        assert_eq!(resolve_bdc_token(Some("  ")), None);
        assert_eq!(resolve_bdc_token(Some(" my-tok ")), Some("my-tok".into()));
        g.set("BDC_ACCESS_KEY", " env-tok ");
        assert_eq!(resolve_bdc_token(None), Some("env-tok".into()));
        assert_eq!(resolve_bdc_token(Some("override")), Some("override".into()));

        assert_eq!(resolve_cdse_s3_keys(None, None), None);
        let err = configure_cdse_s3(None, None).unwrap_err();
        assert!(err.contains("CDSE_ACCESS_KEY_ID"));
        assert!(CDSE_CREDS.lock().unwrap().is_none());

        // Fallback to AWS_*, overridden by CDSE_*, overridden by explicit args
        g.set("AWS_ACCESS_KEY_ID", "aws-k");
        g.set("AWS_SECRET_ACCESS_KEY", "aws-s");
        assert_eq!(resolve_cdse_s3_keys(None, None), Some(("aws-k".into(), "aws-s".into())));
        g.set("CDSE_ACCESS_KEY_ID", "cdse-k");
        g.set("CDSE_SECRET_ACCESS_KEY", "cdse-s");
        assert_eq!(resolve_cdse_s3_keys(None, None), Some(("cdse-k".into(), "cdse-s".into())));
        assert_eq!(resolve_cdse_s3_keys(Some("ui-k"), Some("ui-s")), Some(("ui-k".into(), "ui-s".into())));

        assert!(configure_cdse_s3(Some("ui-k"), Some("ui-s")).is_ok());
        assert_eq!(*CDSE_CREDS.lock().unwrap(), Some(("ui-k".into(), "ui-s".into())));

        // sign_vrt_inputs re-applies from env on fresh session, and from CDSE_CREDS during session
        let dir = std::env::temp_dir().join("janus-cube-test-cdse-sign");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let vrt = dir.join("2026-01-01.vrt");
        std::fs::write(
            &vrt,
            format!("<VRTDataset><Metadata><MDI key=\"{CDSE_METADATA}\">1</MDI></Metadata></VRTDataset>"),
        )
        .unwrap();
        let files = vec![vrt.to_string_lossy().into_owned()];

        *CDSE_CREDS.lock().unwrap() = None;
        sign_vrt_inputs(&files);
        assert_eq!(*CDSE_CREDS.lock().unwrap(), Some(("cdse-k".into(), "cdse-s".into())));

        g.remove("CDSE_ACCESS_KEY_ID");
        g.remove("CDSE_SECRET_ACCESS_KEY");
        g.remove("AWS_ACCESS_KEY_ID");
        g.remove("AWS_SECRET_ACCESS_KEY");
        *CDSE_CREDS.lock().unwrap() = Some(("sess-k".into(), "sess-s".into()));
        let vrt_eodata = dir.join("eodata_path.vrt");
        std::fs::write(&vrt_eodata, "<VRTDataset><SourceFilename>/vsis3/eodata/a.jp2</SourceFilename></VRTDataset>")
            .unwrap();
        sign_vrt_inputs(&[vrt_eodata.to_string_lossy().into_owned()]);
        assert_eq!(*CDSE_CREDS.lock().unwrap(), Some(("sess-k".into(), "sess-s".into())));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn glad_tile_in_short_and_valid_ids() {
        for short in ["", "a", "1234567"] {
            assert_eq!(glad_tile_in(short), None, "short id {short:?}");
        }
        assert_eq!(glad_tile_in("060W_10S"), Some("060W_10S"));
        assert_eq!(glad_tile_in("landsat-tsirf-bimonthly_060W_10S_20240101"), Some("060W_10S"));
        assert_eq!(glad_tile_in("item-060W_10S-v1"), Some("060W_10S"));
        assert_eq!(glad_tile_in("bad_1234W_10S_item"), None);
        assert_eq!(glad_tile_in("060W_10S1"), None);

        let item_with_id = |id: &str| {
            json!({
                "type": "Feature",
                "id": id,
                "collection": "cop-dem-glo-30",
                "geometry": null,
                "properties": {"datetime": "2021-04-22T00:00:00Z"},
                "assets": {"data": {"href": "/tiles/a.tif", "type": "image/tiff"}},
            })
        };
        for short in ["", "a", "1234567"] {
            let item = parse_item(&item_with_id(short)).expect("short id should parse");
            assert_eq!(item.tile, short);
        }
        assert_eq!(parse_item(&item_with_id("060W_10S")).unwrap().tile, "060W_10S");
        assert_eq!(parse_item(&item_with_id("item-060W_10S-v1")).unwrap().tile, "060W_10S");
    }
}
