//! A geometry pasted as text, without a file of its own first: WKT (EWKT's `SRID=n;` too), GeoJSON and the table
//! QGIS puts on the clipboard (`wkt_geom` and a column per field). The geometries are read by OGR into the features of
//! `vectors`, with their fields; the text says its CRS or not (`Pasted::crs`), which the caller then settles.

use std::collections::HashSet;
use std::ffi::{CStr, CString, c_char};
use std::ptr::null_mut;
use std::sync::atomic::{AtomicUsize, Ordering};

use gdal::spatial_ref::SpatialRef;
use gdal::vector::{FieldDefn, Geometry, LayerAccess, LayerOptions, OGRFieldType, OGRwkbGeometryType};
use gdal_sys::OGRwkbGeometryType::{wkbGeometryCollection, wkbMultiPolygon, wkbPolygon};

use crate::plane::Polygon;
use crate::reproject::Quiet;
use crate::vectors::{self, Feature, Kind, VectorData};

/// The longest text read, in bytes.
const MAX_TEXT: usize = 50 * 1024 * 1024;
/// The most vertices taken (as a vector file's).
const MAX_VERTICES: usize = 100_000_000;
/// The deepest nesting of parentheses read (OGR recurses on it).
const MAX_DEPTH: usize = 32;

/// A field's type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColumnKind {
    Integer,
    Real,
    Text,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Column {
    pub name: String,
    pub kind: ColumnKind,
}

/// What the text holds. A geometry collection is taken apart into a feature per member (with its row's values), so
/// that each feature is of one kind.
#[derive(Clone, Debug, Default)]
pub struct Pasted {
    /// in the text's coordinates (x east, y north), `values` one per column
    pub features: Vec<Feature>,
    pub columns: Vec<Column>,
    /// WKT of the CRS the text states (None: it states none)
    pub crs: Option<String>,
    /// each feature's geometry as WKT ("": none), for what needs it whole (the file, a union)
    wkt: Vec<String>,
    /// the vertices of them all (counted as they are read)
    vertices: usize,
}

/// The WKT of an EPSG code, x = easting / longitude; None for a code that does not exist.
pub fn epsg_wkt(code: u32) -> Option<String> {
    let _q = Quiet::new();
    let s = SpatialRef::from_epsg(code).ok()?;
    Some(unsafe { vectors::wkt2(s.to_c_hsrs()) })
}

/// WGS 84 longitude and latitude, as WKT.
pub fn wgs84_wkt() -> String {
    unsafe { vectors::wkt2(vectors::wgs84().to_c_hsrs()) }
}

/// "EPSG:32722", else the CRS's name.
pub fn crs_label(wkt: &str) -> String {
    match crate::reproject::srs(wkt) {
        Some(s) => unsafe { vectors::crs_text(s.to_c_hsrs()) },
        None => "unknown CRS".into(),
    }
}

/// The text without a byte order mark and the quotes around it.
fn unquote(t: &str) -> &str {
    let t = t.trim_start_matches('\u{feff}').trim();
    for q in ['"', '\''] {
        if t.len() >= 2 && t.starts_with(q) && t.ends_with(q) {
            return t[1..t.len() - 1].trim();
        }
    }
    t
}

const KEYWORDS: [&str; 12] = [
    "POINT",
    "LINESTRING",
    "POLYGON",
    "MULTIPOINT",
    "MULTILINESTRING",
    "MULTIPOLYGON",
    "GEOMETRYCOLLECTION",
    "CIRCULARSTRING",
    "COMPOUNDCURVE",
    "CURVEPOLYGON",
    "MULTICURVE",
    "MULTISURFACE",
];

/// A word of WKT that names a geometry, and its Z / M / ZM suffix (`PointZ` is POINT, Z).
fn keyword(word: &str) -> Option<(&'static str, &'static str)> {
    let w = word.to_ascii_uppercase();
    ["", "ZM", "Z", "M"]
        .iter()
        .find_map(|&sfx| KEYWORDS.iter().find(|&&k| w.strip_suffix(sfx) == Some(k)).map(|&k| (k, sfx)))
}

/// Whether the first line is the header of QGIS's table.
fn table_header(t: &str) -> bool {
    let line = t.lines().next().unwrap_or("");
    line.split('\t').next().is_some_and(|c| c.trim().eq_ignore_ascii_case("wkt_geom"))
}

/// Whether the text looks like WKT, GeoJSON or QGIS's table (cheap: only its start, except to find GeoJSON's "type").
pub fn looks_like_geometry(text: &str) -> bool {
    let t = text.trim_start_matches('\u{feff}').trim_start();
    if table_header(t) {
        return true;
    }
    let t = t.trim_start_matches(['"', '\'']).trim_start();
    if t.starts_with('{') {
        return t.contains("\"type\"")
            && ["Feature", "Point", "LineString", "Polygon", "GeometryCollection"].iter().any(|k| t.contains(k));
    }
    let head: String = t.chars().take(64).collect::<String>().to_ascii_uppercase();
    if let Some(r) = head.strip_prefix("SRID") {
        return r.trim_start().starts_with('=');
    }
    let word: String = head.chars().take_while(char::is_ascii_alphabetic).collect();
    if keyword(&word).is_none() {
        return false;
    }
    let mut rest = head[word.len()..].trim_start();
    for d in ["ZM", "Z", "M"] {
        if let Some(r) = rest.strip_prefix(d) {
            rest = r.trim_start();
            break;
        }
    }
    rest.starts_with('(') || rest.starts_with("EMPTY")
}

/// The geometries, fields and stated CRS of a pasted text.
pub fn parse(text: &str) -> Result<Pasted, String> {
    if text.len() > MAX_TEXT {
        return Err("the text is too long (over 50 MB)".into());
    }
    let t = text.trim_start_matches('\u{feff}').trim_start();
    if t.trim_end().is_empty() {
        return Err("nothing pasted".into());
    }
    vectors::register();
    let _q = Quiet::new();
    let mut out = Pasted::default();
    if table_header(t) {
        out.read_table(t)?;
    } else {
        let t = unquote(t);
        if t.starts_with('{') {
            out.read_geojson(t)?;
        } else {
            let (geometries, srid) = split_wkt(t)?;
            out.crs = srid.map(srid_wkt).transpose()?;
            for g in geometries {
                let geom = from_wkt(&g)?;
                out.push(geom.0, &[])?;
            }
        }
    }
    if out.features.iter().all(|f| f.parts.is_empty()) {
        return Err("no vertices in the geometry".into());
    }
    Ok(out)
}

fn srid_wkt(code: u32) -> Result<String, String> {
    epsg_wkt(code).ok_or_else(|| format!("SRID={code}: unknown EPSG code"))
}

/// The geometries of a WKT text (one after the other, separated by line breaks, blank lines or `;`), each checked and
/// written the way OGR reads it (`PointZ` as `POINT Z`), and the SRID stated.
fn split_wkt(text: &str) -> Result<(Vec<String>, Option<u32>), String> {
    const NOT_WKT: &str = "not WKT or GeoJSON";
    let b = text.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    let mut srid: Option<u32> = None;
    let skip = |i: &mut usize, also: &[u8]| {
        while *i < b.len() && (b[*i].is_ascii_whitespace() || also.contains(&b[*i])) {
            *i += 1;
        }
    };
    let word = |i: &mut usize| -> &str {
        let at = *i;
        while *i < b.len() && b[*i].is_ascii_alphabetic() {
            *i += 1;
        }
        &text[at..*i]
    };
    loop {
        skip(&mut i, b";\"'");
        if i == b.len() {
            break;
        }
        let w = word(&mut i);
        if w.eq_ignore_ascii_case("SRID") {
            skip(&mut i, b"");
            if b.get(i) != Some(&b'=') {
                return Err(NOT_WKT.into());
            }
            i += 1;
            skip(&mut i, b"");
            let at = i;
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
            let code: u32 = text[at..i].parse().map_err(|_| "SRID is not an EPSG code".to_string())?;
            if srid.is_some_and(|s| s != code) {
                return Err("the text states two different SRIDs".into());
            }
            srid = Some(code);
            continue;
        }
        let Some((k, sfx)) = keyword(w) else { return Err(NOT_WKT.into()) };
        let mut geometry = k.to_string();
        if !sfx.is_empty() {
            geometry += " ";
            geometry += sfx;
        }
        skip(&mut i, b"");
        let at = i;
        let w = word(&mut i).to_ascii_uppercase();
        if matches!(w.as_str(), "Z" | "M" | "ZM") {
            geometry += " ";
            geometry += &w;
            skip(&mut i, b"");
        } else {
            i = at;
        }
        let at = i;
        if word(&mut i).eq_ignore_ascii_case("EMPTY") {
            out.push(geometry + " EMPTY");
            continue;
        }
        i = at;
        if b.get(i) != Some(&b'(') {
            return Err(format!("{NOT_WKT}: ( expected after {k}"));
        }
        let mut depth = 0usize;
        while i < b.len() {
            match b[i] {
                b'(' => {
                    depth += 1;
                    if depth > MAX_DEPTH {
                        return Err("parentheses nested too deeply".into());
                    }
                }
                b')' => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                _ => {}
            }
            i += 1;
        }
        if i == b.len() {
            return Err("unclosed parenthesis".into());
        }
        i += 1;
        check_body(&text[at..i], &mut geometry)?;
        out.push(geometry);
    }
    if out.is_empty() {
        return Err(NOT_WKT.into());
    }
    Ok((out, srid))
}

/// What a geometry's parentheses hold, appended to `out`: numbers and the words of nested geometries only (OGR reads
/// other text as zeros, or not at all).
fn check_body(body: &str, out: &mut String) -> Result<(), String> {
    let b = body.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_alphabetic() {
            let at = i;
            while i < b.len() && b[i].is_ascii_alphabetic() {
                i += 1;
            }
            let w = body[at..i].to_ascii_uppercase();
            // an exponent: 1.5e-3
            let exponent = w == "E" && at > 0 && (b[at - 1].is_ascii_digit() || b[at - 1] == b'.');
            if exponent || matches!(w.as_str(), "Z" | "M" | "ZM" | "EMPTY") {
                out.push_str(&w);
            } else if let Some((k, sfx)) = keyword(&w) {
                out.push_str(k);
                if !sfx.is_empty() {
                    out.push(' ');
                    out.push_str(sfx);
                }
            } else if matches!(w.as_str(), "NAN" | "INF" | "INFINITY") {
                return Err("NaN or infinite coordinates".into());
            } else {
                return Err(format!("not WKT: unexpected \"{}\"", body[at..i].chars().take(20).collect::<String>()));
            }
        } else if c.is_ascii_digit() || c.is_ascii_whitespace() || b".+-,()".contains(&c) {
            out.push(char::from(c));
            i += 1;
        } else {
            let ch = body[i..].chars().next().unwrap_or('?');
            return Err(format!("not WKT: unexpected \"{ch}\""));
        }
    }
    Ok(())
}

/// An OGR geometry, destroyed when dropped.
struct Owned(gdal_sys::OGRGeometryH);

impl Drop for Owned {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { gdal_sys::OGR_G_DestroyGeometry(self.0) };
        }
    }
}

fn from_wkt(wkt: &str) -> Result<Owned, String> {
    let c = CString::new(wkt).map_err(|_| "not WKT or GeoJSON".to_string())?;
    let mut p: *mut c_char = c.as_ptr().cast_mut();
    let mut g: gdal_sys::OGRGeometryH = null_mut();
    // (OGR moves `p` along the text, it does not write to it)
    let e = unsafe { gdal_sys::OGR_G_CreateFromWkt(&mut p, null_mut(), &mut g) };
    let g = Owned(g);
    if e != gdal_sys::OGRErr::OGRERR_NONE || g.0.is_null() {
        let short: String = wkt.chars().take(40).collect();
        return Err(format!("not valid WKT: {short}{}", if short.len() < wkt.len() { "..." } else { "" }));
    }
    Ok(g)
}

fn to_wkt(g: gdal_sys::OGRGeometryH) -> String {
    let mut w: *mut c_char = null_mut();
    unsafe {
        gdal_sys::OGR_G_ExportToIsoWkt(g, &mut w);
        let out = vectors::c_string(w);
        gdal_sys::VSIFree(w.cast());
        out
    }
}

/// A geometry's type without its Z / M.
fn flat_type(g: gdal_sys::OGRGeometryH) -> gdal_sys::OGRwkbGeometryType::Type {
    unsafe { gdal_sys::OGR_GT_Flatten(gdal_sys::OGR_G_GetGeometryType(g)) }
}

/// A column's type from its text values: the empty ones are null.
fn infer<'a>(values: impl Iterator<Item = &'a str> + Clone) -> ColumnKind {
    let mut set = values.filter(|v| !v.is_empty()).peekable();
    if set.peek().is_none() {
        return ColumnKind::Text;
    }
    let again = set.clone();
    if set.all(|v| v.parse::<i64>().is_ok()) {
        ColumnKind::Integer
    } else if again.clone().all(|v| v.parse::<f64>().is_ok_and(f64::is_finite)) {
        ColumnKind::Real
    } else {
        ColumnKind::Text
    }
}

impl Pasted {
    /// A geometry as a feature (a collection: one per member), in two dimensions, curves as lines; null: a row without
    /// geometry.
    fn push(&mut self, g: gdal_sys::OGRGeometryH, values: &[String]) -> Result<(), String> {
        let mut f = Feature { fid: self.features.len() as i64, values: values.to_vec(), ..Default::default() };
        let mut wkt = String::new();
        if !g.is_null() && unsafe { gdal_sys::OGR_G_IsEmpty(g) } == 0 {
            let linear = Owned(if unsafe { gdal_sys::OGR_G_HasCurveGeometry(g, 0) } != 0 {
                unsafe { gdal_sys::OGR_G_GetLinearGeometry(g, 0.0, null_mut()) }
            } else {
                unsafe { gdal_sys::OGR_G_Clone(g) }
            });
            if linear.0.is_null() {
                return Err("a curve that cannot be turned into lines".into());
            }
            unsafe { gdal_sys::OGR_G_FlattenTo2D(linear.0) };
            if flat_type(linear.0) == wkbGeometryCollection {
                for i in 0..unsafe { gdal_sys::OGR_G_GetGeometryCount(linear.0) } {
                    self.push(unsafe { gdal_sys::OGR_G_GetGeometryRef(linear.0, i) }, values)?;
                }
                return Ok(());
            }
            unsafe { vectors::collect(linear.0, &mut f) };
            if !f.parts.iter().flatten().all(|v| v.is_finite()) {
                return Err("NaN or infinite coordinates".into());
            }
            wkt = to_wkt(linear.0);
        }
        if f.parts.is_empty() {
            f.kind = Kind::None;
            wkt.clear();
        }
        if let Some((x, y)) = vectors::anchor(&f) {
            (f.cx, f.cy) = (x, y);
        }
        let n = f.parts.iter().map(|r| r.len() / 2).sum::<usize>();
        self.vertices += n;
        if self.vertices > MAX_VERTICES {
            return Err("too many vertices".into());
        }
        self.features.push(f);
        self.wkt.push(wkt);
        Ok(())
    }

    fn read_table(&mut self, text: &str) -> Result<(), String> {
        let mut lines = text.lines().filter(|l| !l.trim().is_empty());
        let header: Vec<&str> = lines.next().unwrap_or("").split('\t').collect();
        self.columns =
            header[1..].iter().map(|n| Column { name: n.trim().to_string(), kind: ColumnKind::Text }).collect();
        let mut srid = None;
        for line in lines {
            let mut cells = line.split('\t');
            let geometry = unquote(cells.next().unwrap_or(""));
            let values: Vec<String> = (0..self.columns.len())
                .map(|_| match cells.next().unwrap_or("") {
                    "NULL" => String::new(),
                    v => v.to_string(),
                })
                .collect();
            if geometry.is_empty() {
                self.push(null_mut(), &values)?;
                continue;
            }
            let (geometries, s) = split_wkt(geometry)?;
            if s.is_some() && srid.is_some() && s != srid {
                return Err("the text states two different SRIDs".into());
            }
            srid = srid.or(s);
            for g in geometries {
                let g = from_wkt(&g)?;
                self.push(g.0, &values)?;
            }
        }
        self.crs = srid.map(srid_wkt).transpose()?;
        for (k, c) in self.columns.iter_mut().enumerate() {
            c.kind = infer(self.features.iter().map(|f| f.values[k].as_str()));
        }
        Ok(())
    }

    /// GeoJSON through OGR, from a /vsimem file.
    fn read_geojson(&mut self, text: &str) -> Result<(), String> {
        // (checked first: a clear message, and a limit on its nesting)
        let json: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("not valid GeoJSON: {e}"))?;
        let kind = json.get("type").and_then(|t| t.as_str()).unwrap_or("");
        let known = ["Feature", "FeatureCollection", "GeometryCollection", "Point", "LineString", "Polygon"];
        if !known.contains(&kind) && !["MultiPoint", "MultiLineString", "MultiPolygon"].contains(&kind) {
            return Err("not WKT or GeoJSON".into());
        }
        // OGR says WGS 84 when the text does not say: only a "crs" member states one
        let stated = json.get("crs").is_some_and(|c| !c.is_null());
        drop(json);
        static FILES: AtomicUsize = AtomicUsize::new(0);
        let n = FILES.fetch_add(1, Ordering::Relaxed);
        let name = CString::new(format!("/vsimem/janus_paste_{}_{n}.geojson", std::process::id())).unwrap();
        // written by GDAL into its own memory: a Rust buffer given to it would be freed with another allocator
        unsafe {
            let f = gdal_sys::VSIFOpenL(name.as_ptr(), c"wb".as_ptr());
            if f.is_null() {
                return Err("cannot read the GeoJSON".into());
            }
            let written = gdal_sys::VSIFWriteL(text.as_ptr().cast(), 1, text.len(), f);
            gdal_sys::VSIFCloseL(f);
            let r = if written == text.len() { self.read_ogr(&name, stated) } else { Err("out of memory".into()) };
            gdal_sys::VSIUnlink(name.as_ptr());
            r
        }
    }

    fn read_ogr(&mut self, name: &CStr, stated: bool) -> Result<(), String> {
        /// GDALOpenEx: vector data, read-only.
        const GDAL_OF_VECTOR: u32 = 0x04;
        let drivers = [c"GeoJSON".as_ptr(), std::ptr::null()];
        let ds = unsafe {
            gdal_sys::GDALOpenEx(name.as_ptr(), GDAL_OF_VECTOR, drivers.as_ptr(), std::ptr::null(), std::ptr::null())
        };
        if ds.is_null() {
            return Err("not valid GeoJSON".into());
        }
        let mut result = Ok(());
        unsafe {
            let l = gdal_sys::GDALDatasetGetLayer(ds, 0);
            if !l.is_null() {
                let s = gdal_sys::OGR_L_GetSpatialRef(l);
                if stated && !s.is_null() {
                    self.crs = Some(vectors::wkt2(s));
                }
                let defn = gdal_sys::OGR_L_GetLayerDefn(l);
                for k in 0..gdal_sys::OGR_FD_GetFieldCount(defn) {
                    let d = gdal_sys::OGR_FD_GetFieldDefn(defn, k);
                    let kind = match gdal_sys::OGR_Fld_GetType(d) {
                        gdal_sys::OGRFieldType::OFTInteger | gdal_sys::OGRFieldType::OFTInteger64 => {
                            ColumnKind::Integer
                        }
                        gdal_sys::OGRFieldType::OFTReal => ColumnKind::Real,
                        _ => ColumnKind::Text,
                    };
                    let name = vectors::c_string(gdal_sys::OGR_Fld_GetNameRef(d));
                    self.columns.push(Column { name, kind });
                }
                gdal_sys::OGR_L_ResetReading(l);
                while result.is_ok() {
                    let f = gdal_sys::OGR_L_GetNextFeature(l);
                    if f.is_null() {
                        break;
                    }
                    let values: Vec<String> = (0..self.columns.len() as i32)
                        .map(|k| {
                            if gdal_sys::OGR_F_IsFieldSetAndNotNull(f, k) != 0 {
                                vectors::c_string(gdal_sys::OGR_F_GetFieldAsString(f, k))
                            } else {
                                String::new()
                            }
                        })
                        .collect();
                    result = self.push(gdal_sys::OGR_F_GetGeometryRef(f), &values);
                    gdal_sys::OGR_F_Destroy(f);
                }
            }
            gdal_sys::GDALClose(ds);
        }
        result
    }

    /// The features with vertices of kind `k`.
    pub fn count(&self, k: Kind) -> usize {
        self.features.iter().filter(|f| f.kind == k).count()
    }

    pub fn vertices(&self) -> usize {
        self.vertices
    }

    /// Whether every coordinate fits longitude (±180) and latitude (±90), x and y exchanged if `swap`.
    pub fn in_lon_lat_range(&self, swap: bool) -> bool {
        let k = usize::from(swap);
        self.features
            .iter()
            .flat_map(|f| &f.parts)
            .all(|r| r.as_chunks::<2>().0.iter().all(|p| p[k].abs() <= 180.0 && p[1 - k].abs() <= 90.0))
    }

    /// The same with x and y exchanged (a text written as latitude, longitude).
    pub fn swapped(&self) -> Pasted {
        let mut p = self.clone();
        for f in &mut p.features {
            for r in &mut f.parts {
                for v in r.as_chunks_mut::<2>().0 {
                    v.swap(0, 1);
                }
            }
            std::mem::swap(&mut f.cx, &mut f.cy);
        }
        for w in p.wkt.iter_mut().filter(|w| !w.is_empty()) {
            if let Ok(g) = from_wkt(w) {
                unsafe { gdal_sys::OGR_G_SwapXY(g.0) };
                *w = to_wkt(g.0);
            }
        }
        p
    }

    /// As a vector layer read from a file in the CRS `crs_wkt` (for `Placer` and the counts).
    pub fn vector_data(&self, crs_wkt: &str) -> VectorData {
        VectorData {
            layer: "pasted".into(),
            crs_wkt: crs_wkt.to_string(),
            crs_name: crs_label(crs_wkt),
            fields: self.columns.iter().map(|c| c.name.clone()).collect(),
            features: self.features.clone(),
            vertices: self.vertices(),
            points: self.count(Kind::Point),
            lines: self.count(Kind::Line),
            areas: self.count(Kind::Area),
            empty: self.count(Kind::None),
            ..Default::default()
        }
    }

    /// The even-odd rings of the polygons together: several (the parts of a multipolygon too) are united first, so
    /// that where they overlap they do not cancel each other out.
    pub fn union_rings(&self) -> Result<Polygon, String> {
        let _q = Quiet::new();
        let multi = Owned(unsafe { gdal_sys::OGR_G_CreateGeometry(wkbMultiPolygon) });
        let mut polygons = 0;
        for (f, w) in self.features.iter().zip(&self.wkt) {
            if f.kind != Kind::Area {
                continue;
            }
            let g = from_wkt(w)?;
            polygons += add_polygons(multi.0, g.0);
        }
        match polygons {
            0 => Err("no polygon".into()),
            // as written: its holes by the even-odd rule
            1 => Ok(self.features.iter().filter(|f| f.kind == Kind::Area).flat_map(|f| f.parts.clone()).collect()),
            _ => {
                let u = Owned(unsafe { gdal_sys::OGR_G_UnionCascaded(multi.0) });
                if u.0.is_null() {
                    return Err("the polygons could not be united".into());
                }
                let mut f = Feature::default();
                unsafe { vectors::collect(u.0, &mut f) };
                Ok(f.parts)
            }
        }
    }
}

/// The polygons of `g` (made valid if they cross themselves) added to the multipolygon; how many.
fn add_polygons(multi: gdal_sys::OGRGeometryH, g: gdal_sys::OGRGeometryH) -> usize {
    let t = flat_type(g);
    if t == wkbPolygon {
        unsafe {
            if gdal_sys::OGR_G_IsValid(g) == 0 {
                let v = Owned(gdal_sys::OGR_G_MakeValid(g));
                // (a ring that crosses itself becomes a multipolygon, maybe with leftover lines)
                if !v.0.is_null() && flat_type(v.0) != wkbPolygon {
                    return add_polygons(multi, v.0);
                }
                if !v.0.is_null() {
                    return usize::from(gdal_sys::OGR_G_AddGeometry(multi, v.0) == gdal_sys::OGRErr::OGRERR_NONE);
                }
            }
            usize::from(gdal_sys::OGR_G_AddGeometry(multi, g) == gdal_sys::OGRErr::OGRERR_NONE)
        }
    } else if t == wkbMultiPolygon || t == wkbGeometryCollection {
        (0..unsafe { gdal_sys::OGR_G_GetGeometryCount(g) })
            .map(|i| add_polygons(multi, unsafe { gdal_sys::OGR_G_GetGeometryRef(g, i) }))
            .sum()
    } else {
        0
    }
}

/// The geometries written as a GeoPackage in the CRS `crs_wkt` (empty: none), layer "pasted", of any types, with the
/// fields and their types; replaced if it exists.
pub fn write(path: &str, p: &Pasted, crs_wkt: &str) -> Result<(), String> {
    let (driver, _) = crate::polygon_file::vector_driver(path)?;
    if driver != "GPKG" {
        return Err(format!("{path}: a GeoPackage (.gpkg)"));
    }
    vectors::register();
    let cannot = |e: gdal::errors::GdalError| format!("cannot write {path}: {e}");
    let drv = gdal::DriverManager::get_driver_by_name(driver).map_err(cannot)?;
    let srs = (!crs_wkt.is_empty()).then(|| crate::reproject::srs(crs_wkt)).flatten();
    let mut ds = drv.create_vector_only(path).map_err(cannot)?;
    {
        // one transaction: without it each feature is one of its own (24 s for 40 000 polygons)
        let mut tx = ds.start_transaction().map_err(cannot)?;
        // (the file's own columns under names that no pasted field takes)
        let options: &[&str] = &["FID=janus_fid", "GEOMETRY_NAME=janus_geom"];
        let ty = OGRwkbGeometryType::wkbUnknown;
        let l = tx
            .create_layer(LayerOptions { name: "pasted", srs: srs.as_ref(), ty, options: Some(options) })
            .map_err(cannot)?;
        // names a GeoPackage takes: none empty, none twice (case aside)
        let mut taken: HashSet<String> = ["janus_fid", "janus_geom"].map(String::from).into();
        for (k, c) in p.columns.iter().enumerate() {
            let base = if c.name.is_empty() { format!("field_{}", k + 1) } else { c.name.clone() };
            let mut name = base.clone();
            let mut n = 1;
            while !taken.insert(name.to_lowercase()) {
                n += 1;
                name = format!("{base}_{n}");
            }
            let ty = match c.kind {
                ColumnKind::Integer => OGRFieldType::OFTInteger64,
                ColumnKind::Real => OGRFieldType::OFTReal,
                ColumnKind::Text => OGRFieldType::OFTString,
            };
            FieldDefn::new(&name, ty).and_then(|d| d.add_to_layer(&l)).map_err(cannot)?;
        }
        for (feature, wkt) in p.features.iter().zip(&p.wkt) {
            let mut f = gdal::vector::Feature::new(l.defn()).map_err(cannot)?;
            if !wkt.is_empty() {
                f.set_geometry(Geometry::from_wkt(wkt).map_err(cannot)?).map_err(cannot)?;
            }
            for (k, (c, v)) in p.columns.iter().zip(&feature.values).enumerate() {
                if v.is_empty() {
                    continue;
                }
                match c.kind {
                    ColumnKind::Integer if let Ok(i) = v.parse() => f.set_field_integer64(k, i),
                    ColumnKind::Real if let Ok(x) = v.parse() => f.set_field_double(k, x),
                    _ => f.set_field_string(k, v),
                }
                .map_err(cannot)?;
            }
            f.create(&l).map_err(cannot)?;
        }
        tx.commit().map_err(cannot)?;
    }
    ds.close().map_err(cannot)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plane;
    use crate::vectors::load_vector_file;

    fn kinds(p: &Pasted) -> Vec<Kind> {
        p.features.iter().map(|f| f.kind).collect()
    }

    const SQUARE: [f64; 8] = [0.0, 0.0, 10.0, 0.0, 10.0, 10.0, 0.0, 10.0];

    #[test]
    fn wkt_read() {
        for t in [
            "POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))",
            "polygon((0 0,10 0,10 10,0 10,0 0))",
            "  \"Polygon\n(\n (0 0, 10 0,\n 10 10, 0 10, 0 0)\n)\"  ",
            "PolygonZ ((0 0 5, 10 0 5, 10 10 5, 0 10 5, 0 0 5))",
            "POLYGON ZM ((0 0 5 1, 10 0 5 1, 10 10 5 1, 0 10 5 1, 0 0 5 1))",
            "MULTIPOLYGON (((0 0, 10 0, 10 10, 0 10, 0 0)))",
        ] {
            let p = parse(t).unwrap_or_else(|e| panic!("{t}: {e}"));
            assert_eq!(kinds(&p), [Kind::Area], "{t}");
            assert_eq!(p.features[0].parts, [SQUARE.to_vec()], "{t}");
            assert_eq!(p.crs, None);
            assert!(looks_like_geometry(t), "{t}");
        }
        let p = parse("POINT (1 2)\nLINESTRING (0 0, 1e1 2.5E-1);\n\nMultiPoint ((3 4), (5 6))").unwrap();
        assert_eq!(kinds(&p), [Kind::Point, Kind::Line, Kind::Point]);
        assert_eq!(p.features[1].parts, [vec![0.0, 0.0, 10.0, 0.25]]);
        assert_eq!(p.features[2].parts, [vec![3.0, 4.0], vec![5.0, 6.0]]);
        let p = parse("GEOMETRYCOLLECTION (POINT (1 2), LINESTRING (0 0, 1 1))").unwrap();
        assert_eq!(kinds(&p), [Kind::Point, Kind::Line]);
        let p = parse("SRID=32723;POINT(500000 7600000)").unwrap();
        assert_eq!(crs_label(p.crs.as_ref().unwrap()), "EPSG:32723");
        assert!(!p.in_lon_lat_range(false));
        let p90 = parse("POINT (20 100)").unwrap();
        assert!(!p90.in_lon_lat_range(false) && p90.in_lon_lat_range(true));
        assert_eq!(p.swapped().features[0].parts, [vec![7600000.0, 500000.0]]);
        let p = parse("CURVEPOLYGON (CIRCULARSTRING (0 0, 4 0, 4 4, 0 4, 0 0))").unwrap();
        assert_eq!(kinds(&p), [Kind::Area]);
        assert!(p.vertices() > 8);
    }

    #[test]
    fn errors_are_short_and_nothing_panics() {
        let err = |t: &str| parse(t).unwrap_err();
        assert_eq!(err("hello there"), "not WKT or GeoJSON");
        assert_eq!(err("POLYGON ((0 0, 1 0, 1 1"), "unclosed parenthesis");
        assert_eq!(err("POINT EMPTY"), "no vertices in the geometry");
        assert_eq!(err("  \n "), "nothing pasted");
        assert_eq!(err("POINT (nan 1)"), "NaN or infinite coordinates");
        assert_eq!(err("POINT (1 inf)"), "NaN or infinite coordinates");
        assert_eq!(err("POINT (1e999 1)"), "NaN or infinite coordinates");
        assert!(err("SRID=999999;POINT (1 2)").contains("unknown EPSG"));
        assert!(err("POINT (a b)").contains("unexpected"));
        assert_eq!(err("{\"type\": \"Topology\"}"), "not WKT or GeoJSON");
        assert!(err("{\"type\": \"Point\", \"coordinates\": [1, ").starts_with("not valid GeoJSON"));
        let deep = "GEOMETRYCOLLECTION(".repeat(2000) + &")".repeat(2000);
        assert!(parse(&deep).is_err());
        assert!(!looks_like_geometry("Point of view (mine)"));
        assert!(!looks_like_geometry("{\"a\": 1}"));
        // truncations and garbage
        let whole = "SRID=4326;GEOMETRYCOLLECTION(POINT Z(1 2 3),POLYGON((0 0,1 0,1 1,0 0)))";
        let json = "{\"type\": \"Feature\", \"properties\": {\"a\": 1}, \"geometry\": {\"type\": \"Point\", \
                    \"coordinates\": [1, 2]}}";
        for t in [whole, json] {
            for n in 0..t.len() {
                let _ = parse(&t[..n]);
                let _ = looks_like_geometry(&t[..n]);
            }
        }
        for t in ["POINT (1)", "POINT ()", "POINT (1,2)", "LINESTRING (((", "POINT ))((", "wkt_geom\n)", "é(", "{"] {
            let _ = parse(t);
            let _ = looks_like_geometry(t);
        }
        assert!(parse(&"x".repeat(MAX_TEXT + 1)).unwrap_err().contains("too long"));
    }

    #[test]
    fn geojson_read() {
        let bare = "{\"type\": \"Polygon\", \"coordinates\": [[[0,0],[10,0],[10,10],[0,10],[0,0]]]}";
        let p = parse(bare).unwrap();
        assert_eq!(p.features[0].parts, [SQUARE.to_vec()]);
        // OGR's WGS 84 by default is not the text's
        assert_eq!(p.crs, None);
        assert!(looks_like_geometry(bare));
        let fc = "{\"type\": \"FeatureCollection\", \"crs\": {\"type\": \"name\", \"properties\": {\"name\": \
                  \"urn:ogc:def:crs:EPSG::32723\"}}, \"features\": [{\"type\": \"Feature\", \"properties\": {\"n\": 3, \
                  \"x\": 1.5, \"s\": \"a b\"}, \"geometry\": {\"type\": \"Point\", \"coordinates\": [500000, \
                  7600000]}}, {\"type\": \"Feature\", \"properties\": {\"n\": null, \"x\": 2, \"s\": \"c\"}, \
                  \"geometry\": null}]}";
        let p = parse(fc).unwrap();
        assert_eq!(crs_label(p.crs.as_ref().unwrap()), "EPSG:32723");
        assert_eq!(kinds(&p), [Kind::Point, Kind::None]);
        assert_eq!(p.features[0].parts, [vec![500000.0, 7600000.0]]);
        let columns: Vec<(&str, ColumnKind)> = p.columns.iter().map(|c| (c.name.as_str(), c.kind)).collect();
        assert_eq!(columns, [("n", ColumnKind::Integer), ("x", ColumnKind::Real), ("s", ColumnKind::Text)]);
        assert_eq!(p.features[1].values[0], "");
        let gc = "{\"type\": \"GeometryCollection\", \"geometries\": [{\"type\": \"Point\", \"coordinates\": [1,2]}, \
                  {\"type\": \"LineString\", \"coordinates\": [[0,0],[1,1]]}]}";
        assert_eq!(kinds(&parse(gc).unwrap()), [Kind::Point, Kind::Line]);
    }

    #[test]
    fn qgis_table_read() {
        let t = "wkt_geom\tfid\tarea\tname\nPoint (1 2)\t1\t2.5\ta\nPoint (3 4)\t2\t3\tNULL\n\t3\t\t\n";
        assert!(looks_like_geometry(t));
        let p = parse(t).unwrap();
        let columns: Vec<(&str, ColumnKind)> = p.columns.iter().map(|c| (c.name.as_str(), c.kind)).collect();
        assert_eq!(columns, [("fid", ColumnKind::Integer), ("area", ColumnKind::Real), ("name", ColumnKind::Text)]);
        assert_eq!(kinds(&p), [Kind::Point, Kind::Point, Kind::None]);
        assert_eq!(p.features[1].values, ["2", "3", ""]);
    }

    #[test]
    fn union_of_overlapping_polygons() {
        let area = |r: &Polygon| plane::mask(r, 0.0, 0.0, 20.0, 20.0, 20, 20).iter().filter(|&&m| m).count();
        let p = parse("POLYGON ((0 0,10 0,10 10,0 10,0 0))\nPOLYGON ((5 0,15 0,15 10,5 10,5 0))").unwrap();
        assert_eq!(area(&p.union_rings().unwrap()), 150);
        let p = parse("MULTIPOLYGON (((0 0,10 0,10 10,0 10,0 0)), ((12 0,14 0,14 2,12 2,12 0)))").unwrap();
        assert_eq!(area(&p.union_rings().unwrap()), 104);
        // one polygon with a hole keeps it
        let p = parse("POLYGON ((0 0,10 0,10 10,0 10,0 0),(2 2,4 2,4 4,2 4,2 2))").unwrap();
        assert_eq!(area(&p.union_rings().unwrap()), 96);
    }

    #[test]
    fn written_and_read_back() {
        let d = std::env::temp_dir().join(format!("janus-geo-paste-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&d);
        let path = d.join("pasted.gpkg").to_string_lossy().into_owned();
        let p = parse(
            "wkt_geom\tfid\tFID\tx\tnome\nPoint (-46.123456789 -23.5)\t1\ta\t0.1\tção\n\
             LineString (-46 -23, -45 -22)\t2\t\t\tb\n\
             Polygon ((-46 -23, -45 -23, -45 -22, -46 -23))\t3\tc\t2\t\n\t4\td\t3\te\n",
        )
        .unwrap();
        let crs = wgs84_wkt();
        write(&path, &p, &crs).unwrap();
        // twice: replaced
        write(&path, &p, &crs).unwrap();
        let v = &load_vector_file(&path, 1_000_000).unwrap()[0];
        assert_eq!(v.layer, "pasted");
        assert_eq!(v.crs_name, "EPSG:4326");
        assert_eq!(v.fields, ["fid", "FID_2", "x", "nome"]);
        assert_eq!(v.features.len(), 4);
        for (a, b) in v.features.iter().zip(&p.features) {
            assert_eq!(a.kind, b.kind);
            assert_eq!(a.values, b.values);
            assert_eq!(a.parts.len(), b.parts.len());
            for (x, y) in a.parts.iter().flatten().zip(b.parts.iter().flatten()) {
                assert!((x - y).abs() < 1e-9, "{x} vs {y}");
            }
        }
        assert!(write(&d.join("x.shp").to_string_lossy(), &p, &crs).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Many features are read and written in a time proportional to them.
    #[test]
    fn many_features() {
        const N: usize = 40_000;
        let mut t = String::from("wkt_geom\tn\n");
        for i in 0..N {
            let (x, y) = ((i % 300) as f64, (i / 300) as f64 * 0.1);
            t += &format!("Polygon (({x} {y}, {} {y}, {x} {}, {x} {y}))\t{i}\n", x + 0.5, y + 0.05);
        }
        let t0 = std::time::Instant::now();
        let p = parse(&t).unwrap();
        let read = t0.elapsed().as_secs_f64();
        assert_eq!((p.features.len(), p.vertices()), (N, 3 * N));
        let path = std::env::temp_dir().join(format!("janus_paste_many_{}.gpkg", std::process::id()));
        let path = path.to_string_lossy().into_owned();
        write(&path, &p, &wgs84_wkt()).unwrap();
        let written = t0.elapsed().as_secs_f64() - read;
        println!("{N} polygons read in {read:.2} s, written in {written:.2} s");
        assert_eq!(load_vector_file(&path, 1_000_000).unwrap()[0].areas, N);
        let _ = std::fs::remove_file(&path);
        assert!(read < 20.0 && written < 20.0, "{read:.1} s, {written:.1} s");
    }
}
