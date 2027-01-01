//! "Copy Python": the Zeit calls a pixel run makes, as code (what the bridge's run_recording wrote), from the
//! tool's parameters. `tool_call` holds each tool's call as data (the function, its arguments, the lines before it);
//! it is shown two ways: `calls`, in full (what a raster run's script and the bridge's recordings have: `nodata=None,
//! n_jobs=1` and all), and `ToolCall::compact`, the Zeit call as a person would write it (what a pin's or an ROI's
//! script has, from `pixel_script`). The code expects what the script defines first: `series` (the series as a
//! DataArray (time, y, x)); for multiband tools `bands_cube` (time, band, y, x) and `fmask`.

use std::fmt::Write as _;

use crate::pixel::{Params, PixelInput};
use crate::temporal_metrics::unique_options;

mod level2;
mod script;
mod tune_script;
mod zeit_defaults;

pub use zeit_defaults::ZEIT_DEFAULTS;

pub use level2::level2_script;
pub use script::{Roi, Spec, Step, Target, pixel_script};
pub use tune_script::{TunePointAt, TuneScriptSet, TuneScriptSpec, tune_functions, tune_script};

/// A float as Python's repr.
pub fn py_float(v: f64) -> String {
    if v.is_nan() {
        return "float(\"nan\")".into();
    }
    if v.is_infinite() {
        return if v > 0.0 { "float(\"inf\")".into() } else { "-float(\"inf\")".into() };
    }
    let s = format!("{v:?}");
    match s.split_once('e') {
        Some((m, e)) => {
            let (sign, digits) = e.strip_prefix('-').map_or(("+", e), |d| ("-", d));
            format!("{m}e{sign}{digits:0>2}")
        }
        None => s,
    }
}

fn py_str(s: &str) -> String {
    format!("'{}'", s.replace('\\', "\\\\").replace('\'', "\\'"))
}

fn py_bool(b: bool) -> &'static str {
    if b { "True" } else { "False" }
}

/// A list of strings as a Python list.
fn py_list(items: &[String]) -> String {
    format!("[{}]", items.iter().map(|x| py_str(x)).collect::<Vec<_>>().join(", "))
}

/// One argument of a call: `name=value`, or the value alone.
#[derive(Clone, Debug)]
struct Arg {
    name: Option<&'static str>,
    value: String,
    /// `nodata=None` and `n_jobs=1`: what a pixel run needs to be exactly what Janus ran, not what Zeit's reader
    /// leaves to do (the script reads with `masked=True`, so NaN is the only no-data, and a pixel is one job)
    plumbing: bool,
}

fn pos(value: impl Into<String>) -> Arg {
    Arg { name: None, value: value.into(), plumbing: false }
}

fn kw(name: &'static str, value: impl Into<String>) -> Arg {
    Arg { name: Some(name), value: value.into(), plumbing: false }
}

fn plumbing(name: &'static str, value: &str) -> Arg {
    Arg { name: Some(name), value: value.into(), plumbing: true }
}

/// A line of the tool's code.
#[derive(Clone, Debug)]
enum Piece {
    /// code as it is (one or more lines, without the last line break)
    Raw(String),
    /// `var = func(args)`
    Call { var: &'static str, func: &'static str, args: Vec<Arg> },
}

/// The Zeit call(s) of a tool: its code, and the inputs the code needs ("series", "bands_cube", "fmask",
/// "bands_all", "spectrum").
#[derive(Clone, Debug)]
pub struct ToolCall {
    pieces: Vec<Piece>,
    pub inputs: Vec<&'static str>,
    /// the code reads `values` (the series as a flat array)
    pub needs_values: bool,
    tool: String,
}

/// One Zeit call as data: the function (`zeit.bfast`), its positional arguments and its keywords (plumbing included),
/// each value as the Python text that writes it.
#[derive(Clone, Debug, PartialEq)]
pub struct CallData {
    pub func: String,
    pub pos: Vec<String>,
    pub kw: Vec<(String, String)>,
}

fn call(var: &'static str, func: &'static str, args: Vec<Arg>) -> Piece {
    Piece::Call { var, func, args }
}

impl ToolCall {
    fn new(tool: &str, pieces: Vec<Piece>, inputs: Vec<&'static str>) -> ToolCall {
        ToolCall { pieces, inputs, needs_values: false, tool: tool.to_string() }
    }

    /// The code in full: every argument, one statement a line (what `calls` gives).
    pub fn full(&self) -> String {
        let lines: Vec<String> = self
            .pieces
            .iter()
            .map(|p| match p {
                Piece::Raw(t) => t.clone(),
                Piece::Call { var, func, args } => {
                    let a: Vec<String> = args.iter().map(arg_text).collect();
                    format!("{var} = {func}({})", a.join(", "))
                }
            })
            .collect();
        lines.join("\n")
    }

    /// The same code over the variable `var` where it reads `series` (a Time series analysis chain's `analysis`).
    pub fn reading(&self, var: &str) -> ToolCall {
        let swap = |t: &str| replace_word(t, "series", var);
        let pieces = self
            .pieces
            .iter()
            .map(|p| match p {
                Piece::Raw(t) => Piece::Raw(swap(t)),
                Piece::Call { var: v, func, args } => Piece::Call {
                    var: v,
                    func,
                    args: args.iter().map(|a| Arg { value: swap(&a.value), ..a.clone() }).collect(),
                },
            })
            .collect();
        ToolCall { pieces, ..self.clone() }
    }

    /// The calls of a tool of the bands of a date over a spectrum, whose bands are the wavelengths (`spectrum` in the
    /// script, named b001...): it takes that in place of one date of `bands_all`. None where the parameters name
    /// bands, which are called otherwise in the script.
    pub(crate) fn of_spectrum(&self, p: &Params) -> Option<ToolCall> {
        if !p.str("bands").trim().is_empty() {
            return None;
        }
        let pieces = self
            .pieces
            .iter()
            .map(|piece| match piece {
                Piece::Call { var, func, args } => {
                    let value = |a: &Arg| {
                        if a.value.starts_with("bands_all") { "spectrum".to_string() } else { a.value.clone() }
                    };
                    let args = args.iter().map(|a| Arg { value: value(a), ..a.clone() }).collect();
                    Piece::Call { var, func, args }
                }
                raw => raw.clone(),
            })
            .collect();
        Some(ToolCall { pieces, inputs: vec!["spectrum"], ..self.clone() })
    }

    /// The same calls with the keyword `name` set to `value` (added after `qa` or at the end if the call has none), or
    /// left out if `value` is None.
    pub(crate) fn with_arg(&self, name: &'static str, value: Option<&str>) -> ToolCall {
        let pieces = self
            .pieces
            .iter()
            .map(|p| match p {
                Piece::Call { var, func, args } => {
                    let mut args = args.clone();
                    let at = args.iter().position(|a| a.name == Some(name));
                    match (at, value) {
                        (Some(i), Some(v)) => args[i].value = v.to_string(),
                        (Some(i), None) => {
                            args.remove(i);
                        }
                        (None, Some(v)) => {
                            let i = args.iter().position(|a| a.name == Some("qa")).map_or(args.len(), |q| q + 1);
                            args.insert(i, kw(name, v));
                        }
                        (None, None) => {}
                    }
                    Piece::Call { var, func, args }
                }
                raw => raw.clone(),
            })
            .collect();
        ToolCall { pieces, ..self.clone() }
    }

    /// The keyword arguments of the calls, (function, parameter, value as Python writes it), plumbing included.
    pub fn arguments(&self) -> Vec<(String, String, String)> {
        let mut out = vec![];
        for p in &self.pieces {
            if let Piece::Call { func, args, .. } = p {
                out.extend(
                    args.iter().filter_map(|a| a.name.map(|n| (func.to_string(), n.to_string(), a.value.clone()))),
                );
            }
        }
        out
    }

    /// The Zeit calls as data (the lines of plain code are not calls and are left out), in the order they run.
    pub fn data(&self) -> Vec<CallData> {
        self.pieces
            .iter()
            .filter_map(|p| match p {
                Piece::Call { func, args, .. } => Some(CallData {
                    func: func.to_string(),
                    pos: args.iter().filter(|a| a.name.is_none()).map(|a| a.value.clone()).collect(),
                    kw: args.iter().filter_map(|a| a.name.map(|n| (n.to_string(), a.value.clone()))).collect(),
                }),
                Piece::Raw(_) => None,
            })
            .collect()
    }

    /// The names of the results the code makes (`result1`, `result2`...), in the order they are made.
    fn results(&self) -> Vec<&'static str> {
        self.pieces
            .iter()
            .flat_map(|p| match p {
                // a call may make several (`result1, result2 = ...`) or an intermediate (`angles = ...`)
                Piece::Call { var, .. } => var.split(", ").filter(|v| v.starts_with("result")).collect::<Vec<_>>(),
                Piece::Raw(t) => {
                    ["result1", "result2"].into_iter().filter(|v| t.starts_with(&format!("{v} = "))).collect()
                }
            })
            .collect()
    }

    /// The names a result is given in a script for a person: what it is, not its number.
    fn result_names(&self) -> &'static [&'static str] {
        match self.tool.as_str() {
            "landtrendr" => &["fit", "events"],
            "recovery" => &["fit", "recovery"],
            "linear_trend" => &["folded", "trend"],
            "cat" => &["folded", "cat"],
            "postproc" => &["classes", "filtered"],
            "nbar" => &["nbar", "cfactor"],
            "mnf" => &["result", "denoised"],
            "omnibus" => &["result", "direction"],
            _ => &["result"],
        }
    }

    /// The code as one writes it: the plumbing arguments left out, long calls broken over lines, each result under
    /// the name `prefix` + what it is (`fit`, `events`...). Returns the code and the names of the results.
    pub fn compact(&self, prefix: &str) -> (String, Vec<String>) {
        let names = self.result_names();
        let results = self.results();
        let rename = |t: &str| -> String {
            let mut out = t.to_string();
            for (k, r) in results.iter().enumerate() {
                let to = format!("{prefix}{}", names.get(k).or(names.first()).copied().unwrap_or("result"));
                out = replace_word(&out, r, &to);
            }
            out
        };
        let lines: Vec<String> = self
            .pieces
            .iter()
            .map(|p| match p {
                Piece::Raw(t) => rename(t),
                Piece::Call { var, func, args } => {
                    let a: Vec<String> = args
                        .iter()
                        .filter(|a| !a.plumbing && !is_default(func, a))
                        .map(|a| rename(&arg_text(a)))
                        .collect();
                    wrap_call(&rename(var), func, &a)
                }
            })
            .collect();
        let shown: Vec<String> = results
            .iter()
            .enumerate()
            .map(|(k, _)| format!("{prefix}{}", names.get(k).or(names.first()).copied().unwrap_or("result")))
            .collect();
        (lines.join("\n"), shown)
    }
}

/// Whether the argument is a keyword with the value Zeit's function has for it by default.
fn is_default(func: &str, a: &Arg) -> bool {
    a.name.is_some_and(|n| ZEIT_DEFAULTS.iter().any(|&(f, p, v)| f == func && p == n && v == a.value))
}

fn arg_text(a: &Arg) -> String {
    match a.name {
        Some(n) => format!("{n}={}", a.value),
        None => a.value.clone(),
    }
}

/// `text` with the identifier `word` replaced by `to` (whole identifiers only).
fn replace_word(text: &str, word: &str, to: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(i) = rest.find(word) {
        let before = rest[..i].chars().next_back();
        let after = rest[i + word.len()..].chars().next();
        let ident = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || c == '_');
        out += &rest[..i];
        out += if ident(before) || ident(after) { word } else { to };
        rest = &rest[i + word.len()..];
    }
    out + rest
}

/// `var = func(args)` on one line if it fits, else the arguments filled in lines of at most 100 characters.
fn wrap_call(var: &str, func: &str, args: &[String]) -> String {
    let one = format!("{var} = {func}({})", args.join(", "));
    if one.chars().count() <= 100 {
        return one;
    }
    let mut out = format!("{var} = {func}(\n");
    let mut line = String::new();
    for (k, a) in args.iter().enumerate() {
        let item = if k + 1 < args.len() { format!("{a},") } else { a.clone() };
        if !line.is_empty() && 4 + line.chars().count() + 1 + item.chars().count() > 100 {
            let _ = writeln!(out, "    {line}");
            line.clear();
        }
        if !line.is_empty() {
            line.push(' ');
        }
        line += &item;
    }
    let _ = write!(out, "    {line}\n)");
    out
}

fn s_id(p: &Params, id: &str) -> String {
    py_str(p.str(id))
}

/// A band list parameter's tokens as the names of `bands_all` (`b003` for a band number; a name stays as it is).
fn band_tokens(p: &Params, id: &str) -> Vec<String> {
    p.str(id)
        .split(',')
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(|t| t.parse::<usize>().map_or_else(|_| t.to_string(), |n| format!("b{n:03}")))
        .collect()
}

/// `bands=[...]` of a call, none for every band.
fn band_args(p: &Params) -> Option<String> {
    let tokens = band_tokens(p, "bands");
    (!tokens.is_empty()).then(|| py_list(&tokens))
}

/// The `sample=` of a call: the number of pixels, `None` for every pixel (0).
fn sample_arg(p: &Params) -> String {
    if p.int("sample") <= 0 { "None".into() } else { p.int("sample").to_string() }
}

/// The calls (code) and the inputs the code needs ("series", "bands_cube", "fmask").
pub fn calls(tool: &str, p: &Params, input: &PixelInput) -> Option<(String, Vec<&'static str>)> {
    let c = tool_call(tool, p, input)?;
    Some((c.full(), c.inputs))
}

/// LandTrendr's call, which the event extraction and the recovery metrics follow.
fn landtrendr_fit(p: &Params) -> Piece {
    let f = |id: &str| py_float(p.f64(id));
    let i = |id: &str| p.int(id).to_string();
    let s = |id: &str| py_str(p.str(id));
    call(
        "result1",
        "zeit.landtrendr",
        vec![
            pos("series"),
            plumbing("nodata", "None"),
            plumbing("n_jobs", "1"),
            kw("direction", s("event_type")),
            kw("max_segments", i("max_segments")),
            kw("pval_threshold", f("pval_threshold")),
            kw("recovery_threshold", f("recovery_threshold")),
            kw("spike_threshold", f("spike_threshold")),
            kw("best_model_proportion", f("best_model_proportion")),
            kw("vertex_count_overshoot", i("vertex_count_overshoot")),
            kw("min_observations_needed", i("min_observations_needed")),
        ],
    )
}

/// A tool's Zeit call(s), as data.
pub fn tool_call(tool: &str, p: &Params, input: &PixelInput) -> Option<ToolCall> {
    let f = |id: &str| py_float(p.f64(id));
    let i = |id: &str| p.int(id).to_string();
    let s = |id: &str| py_str(p.str(id));
    let one = |piece: Piece| ToolCall::new(tool, vec![piece], vec!["series"]);
    Some(match tool {
        "landtrendr" => ToolCall::new(
            tool,
            vec![
                landtrendr_fit(p),
                call(
                    "result2",
                    "zeit.extract_events",
                    vec![
                        pos("result1"),
                        kw("event_type", s("event_type")),
                        kw("sort_by", s("sort_by")),
                        kw("min_magnitude", f("min_magnitude")),
                        kw("min_duration", i("min_duration")),
                        kw("pre_val_threshold", f("pre_val_threshold")),
                    ],
                ),
            ],
            vec!["series"],
        ),
        "recovery" => ToolCall::new(
            tool,
            vec![
                landtrendr_fit(p),
                call(
                    "result2",
                    "zeit.recovery_metrics",
                    vec![
                        pos("result1"),
                        kw("event_type", s("event_type")),
                        kw("sort_by", s("sort_by")),
                        kw("min_magnitude", f("min_magnitude")),
                        kw("min_duration", i("min_duration")),
                        kw("pre_val_threshold", f("pre_val_threshold")),
                        kw("target", f("target")),
                        kw("horizon", i("horizon")),
                        kw("pre_years", i("pre_years")),
                        kw("basis", s("basis")),
                        plumbing("n_jobs", "1"),
                    ],
                ),
            ],
            vec!["series"],
        ),
        "unmix" | "unmix_spectrum" => {
            let e = crate::unmix::endmembers(p).ok()?;
            let (sum_to_one, nonneg) = match p.str("constraint") {
                "nnls" => (false, true),
                "scls" => (true, false),
                "ols" => (false, false),
                _ => (true, true),
            };
            let b = e.bands;
            let mut code = String::from("endmembers = pd.DataFrame({\n");
            for (j, name) in e.names.iter().enumerate() {
                let v: Vec<String> = e.spectra[j * b..(j + 1) * b].iter().map(|&x| py_float(x)).collect();
                let _ = writeln!(code, "    {}: [{}],", py_str(name), v.join(", "));
            }
            let (data, what) = if tool == "unmix" { ("bands_all", "bands") } else { ("spectrum", "spectra") };
            let scale = py_float(e.scale());
            let _ = write!(
                code,
                "}}, index=list({data}.band.values)).T.dropna(axis=1)  # the pins' {what}, in the data's units \
                 (the bands without a value in one left out)"
            );
            ToolCall::new(
                tool,
                vec![
                    Piece::Raw(code),
                    call(
                        "result1",
                        "zeit.unmix",
                        vec![
                            pos(data),
                            pos(format!("endmembers / {scale}")),
                            kw("bands", "list(endmembers.columns)"),
                            kw("sum_to_one", py_bool(sum_to_one)),
                            kw("nonneg", py_bool(nonneg)),
                            kw("scale", scale),
                            kw("ndfi", "False"),
                            plumbing("nodata", "None"),
                            plumbing("n_jobs", "1"),
                        ],
                    ),
                ],
                vec![if tool == "unmix" { "bands_all" } else { "spectrum" }],
            )
        }
        "mann_kendall" => {
            let lag = p.int("lag");
            let period = (if p.int("period") != 0 { p.int("period") } else { input.per_year() }).max(1);
            one(call(
                "result1",
                "zeit.mann_kendall",
                vec![
                    pos("series"),
                    kw("method", s("method")),
                    kw("alpha", f("alpha")),
                    kw("lag", if lag < 0 { "None".to_string() } else { lag.to_string() }),
                    kw("period", period.to_string()),
                    kw("min_valid", i("min_valid")),
                    plumbing("nodata", "None"),
                    plumbing("n_jobs", "1"),
                ],
            ))
        }
        "ar_trend" => one(call(
            "result1",
            "zeit.ar_trend",
            vec![
                pos("series"),
                kw("time", s("time")),
                kw("harmonics", i("harmonics")),
                kw("gaps", s("gaps")),
                kw("min_valid", i("min_valid")),
                plumbing("nodata", "None"),
                plumbing("n_jobs", "1"),
            ],
        )),
        "smooth" => {
            if p.str("method") == "savgol" {
                let t = input.values.len() as i64;
                let wl = p.int("window");
                let wl = (if wl % 2 != 0 { wl } else { wl + 1 }).min(if t % 2 != 0 { t } else { t - 1 });
                let po = p.int("polyorder").min(wl - 1).max(0);
                one(call(
                    "result1",
                    "zeit.smooth",
                    vec![
                        pos("series"),
                        kw("method", "'savgol'"),
                        kw("window", wl.to_string()),
                        kw("polyorder", po.to_string()),
                        plumbing("nodata", "None"),
                    ],
                ))
            } else {
                one(call(
                    "result1",
                    "zeit.smooth",
                    vec![
                        pos("series"),
                        kw("method", "'whittaker'"),
                        kw("lmbda", f("lmbda")),
                        plumbing("nodata", "None"),
                        plumbing("n_jobs", "1"),
                    ],
                ))
            }
        }
        "bfast" => one(call(
            "result1",
            "zeit.bfast",
            vec![
                pos("series"),
                kw("order", i("order")),
                kw("h", f("h")),
                kw("max_breaks_trend", i("max_breaks_trend")),
                kw("max_breaks_season", i("max_breaks_season")),
                kw("max_iter", i("max_iter")),
                kw("level", f("level")),
                kw("min_valid", i("min_valid")),
                plumbing("nodata", "None"),
                plumbing("n_jobs", "1"),
            ],
        )),
        "bfast_lite" => one(call(
            "result1",
            "zeit.bfast_lite",
            vec![
                pos("series"),
                kw("order", i("order")),
                kw("h", f("h")),
                kw("max_breaks", i("max_breaks")),
                kw("min_valid", i("min_valid")),
                plumbing("nodata", "None"),
                plumbing("n_jobs", "1"),
            ],
        )),
        "bfast_monitor" => {
            // the monitoring starts halfway between the last date of the history and the first after it
            let years = &input.years;
            let t = years.len();
            let ms = p.f64("monitor_start");
            let idx = if ms <= 0.0 {
                (0.75 * t as f64).floor() as usize
            } else {
                years.iter().position(|&y| y >= ms - 1e-9).unwrap_or(t - 1)
            };
            let freq = input.per_year();
            let k = idx.max(1).min((t as i64 - freq).max(1) as usize);
            let start = years[0];
            one(call(
                "result1",
                "zeit.bfast_monitor",
                vec![
                    pos("series"),
                    pos(py_float(start + (k as f64 - 0.5) / freq as f64)),
                    kw("start_time", py_float(start)),
                    kw("frequency", freq.to_string()),
                    kw("order", i("order")),
                    kw("h", py_float(p.str("h").parse().unwrap_or(0.25))),
                    kw("period", (p.str("period").parse::<f64>().unwrap_or(10.0) as i64).to_string()),
                    kw("alpha", py_float(p.str("alpha").parse().unwrap_or(0.05))),
                    kw("min_valid", i("min_valid")),
                    plumbing("nodata", "None"),
                    plumbing("n_jobs", "1"),
                ],
            ))
        }
        "phenology" => {
            let years = &input.years;
            let span = (years[years.len() - 1] - years[0]).max(1.0);
            let s_max = (2.0 * span.ceil() + 2.0).min(200.0) as usize;
            let smoothing = p.str("smoothing");
            let mut c = ToolCall::new(
                tool,
                vec![
                    Piece::Raw(
                        "# the gaps filled linearly (by date index), with weight 0: they pull neither the smoothing \
                         nor the curves\nok = np.isfinite(values)\nidx = np.arange(len(values))\nfilled = \
                         np.interp(idx, idx[ok], values[ok])\nseries = series.copy(data=filled.reshape(series.shape))\n\
                         weights = ok.astype(float).reshape(series.shape)"
                            .into(),
                    ),
                    call(
                        "result1",
                        "zeit.phenology",
                        vec![
                            pos("series"),
                            kw("curve", s("curve")),
                            kw("weights", "weights"),
                            kw("annual", "False"),
                            kw("max_seasons", s_max.to_string()),
                            kw("whittaker_lambda", f("lambda")),
                            kw("apply_whittaker", py_bool(smoothing == "whittaker")),
                            kw("apply_hants", py_bool(smoothing == "hants")),
                            kw("hants_frequencies", i("hants_frequencies")),
                            kw("min_season_length", i("min_season_length")),
                            kw("min_amplitude", f("min_amplitude")),
                            kw("min_pixel_amplitude", f("min_pixel_amplitude")),
                            plumbing("nodata", "None"),
                            plumbing("n_jobs", "1"),
                        ],
                    ),
                ],
                vec!["series"],
            );
            c.needs_values = true;
            c
        }
        "twdtw" => {
            let pats = crate::twdtw::patterns(p).ok()?;
            let mut code = String::from("import pandas as pd\npatterns = {\n");
            for (k, pat) in pats.iter().enumerate() {
                let dates: Vec<String> = pat
                    .days
                    .iter()
                    .map(|&d| {
                        let (y, m, dd) = crate::numeric::civil(d);
                        format!("\"{y:04}-{m:02}-{dd:02}\"")
                    })
                    .collect();
                let values: Vec<String> = pat.values.iter().map(|&v| py_float(v)).collect();
                let _ = writeln!(
                    code,
                    "    \"{k}\": pd.Series([{}], index=pd.to_datetime([{}])),  # {}",
                    values.join(", "),
                    dates.join(", "),
                    pat.name
                );
            }
            code += "}";
            let max_elapsed = p.f64("max_elapsed");
            ToolCall::new(
                tool,
                vec![
                    Piece::Raw(code),
                    call(
                        "result1",
                        "zeit.twdtw",
                        vec![
                            pos("series"),
                            pos("patterns"),
                            kw("steepness", f("steepness")),
                            kw("midpoint", f("midpoint")),
                            kw("cycle", if p.str("cycle") == "none" { "None" } else { "'year'" }),
                            kw("max_elapsed", if max_elapsed > 0.0 { py_float(max_elapsed) } else { "None".into() }),
                            plumbing("nodata", "None"),
                            plumbing("n_jobs", "1"),
                        ],
                    ),
                ],
                vec!["series"],
            )
        }
        "tmask" => ToolCall::new(
            tool,
            vec![call(
                "result1",
                "zeit.tmask",
                vec![
                    pos("bands_cube"),
                    kw("green", "'green'"),
                    kw("swir", "'swir1'"),
                    kw("scale", "10000.0"),
                    plumbing("nodata", "None"),
                ],
            )],
            vec!["bands_cube"],
        ),
        "ndfi" | "coded" => {
            let ct = p.f64("cloud_threshold");
            let ct = if ct < 1.0 { py_float(ct) } else { "None".into() };
            if tool == "ndfi" {
                ToolCall::new(
                    tool,
                    vec![call(
                        "result1",
                        "zeit.unmix",
                        vec![
                            pos("bands_cube"),
                            pos("'souza2005'"),
                            kw("scale", "10000.0"),
                            kw("cloud_threshold", ct),
                            plumbing("nodata", "None"),
                            plumbing("n_jobs", "1"),
                        ],
                    )],
                    vec!["bands_cube"],
                )
            } else {
                let start = p.f64("monitor_start");
                ToolCall::new(
                    tool,
                    vec![call(
                        "result1",
                        "zeit.coded",
                        vec![
                            pos("bands_cube"),
                            kw("start", if start > 0.0 { py_float(start) } else { "None".into() }),
                            kw("train_years", f("train_years")),
                            kw("consec", i("consec")),
                            kw("thresh", f("thresh")),
                            kw("min_years", f("min_years")),
                            kw("min_obs", i("min_obs")),
                            kw("direction", s("direction")),
                            kw("max_events", i("max_events")),
                            kw("forest_ndfi", f("forest_ndfi")),
                            kw("scale", "10000.0"),
                            kw("cloud_threshold", ct),
                            plumbing("nodata", "None"),
                            plumbing("n_jobs", "1"),
                        ],
                    )],
                    vec!["bands_cube"],
                )
            }
        }
        "postproc" => {
            let max_length = p.int("max_length").max(0);
            let window = p.int("majority").max(0);
            let min_size = p.int("min_size").max(0);
            let mut pieces = vec![if max_length > 0 {
                call(
                    "result1",
                    "zeit.desawtooth_classes",
                    vec![pos("series"), kw("max_length", max_length.to_string())],
                )
            } else {
                Piece::Raw("result1 = series".into())
            }];
            // each date's map: the spatial filters
            let mut map = "m".to_string();
            if window >= 2 {
                map = format!(
                    "zeit.apply_majority_filter({map}, {}, iterations={})",
                    window | 1,
                    p.int("iterations").max(1)
                );
            }
            if min_size >= 2 {
                map = format!(
                    "zeit.mmu_sieve({map}, min_size={min_size}, connectivity={})",
                    s("connectivity").trim_matches('\'')
                );
            }
            if map != "m" {
                pieces.push(Piece::Raw(format!(
                    "result2 = result1.copy(data=np.stack([{map} for m in result1.values]))"
                )));
            }
            ToolCall::new(tool, pieces, vec!["series"])
        }
        "ewmacd" => {
            let d = crate::ewmacd::dates(input).ok()?;
            let ep = crate::ewmacd::ewmacd_params(p, &d).ok()?;
            one(call(
                "result1",
                "zeit.ewmacd",
                vec![
                    pos("series"),
                    kw("train_end", ep.train_end.to_string()),
                    kw("order", ep.harmonics.to_string()),
                    kw("lmbda", py_float(ep.lambda)),
                    kw("sigmas", py_float(ep.sigmas)),
                    kw("persistence", ep.persistence.to_string()),
                    kw("xbar_train", py_float(ep.xbar_train)),
                    kw("xbar_monitor", py_float(ep.xbar_monitor)),
                    plumbing("nodata", "None"),
                    plumbing("n_jobs", "1"),
                ],
            ))
        }
        "ccdc" | "ccdc_synthetic" => ToolCall::new(
            tool,
            vec![call(
                "result1",
                "zeit.ccdc",
                vec![
                    pos("bands_cube"),
                    kw("qa", "fmask"),
                    kw("max_segments", i("max_segments")),
                    kw("conseq_anom", i("conseq_anom")),
                    kw("chi2_prob_threshold", f("chi2_prob_threshold")),
                    kw("tmax_cg_prob_threshold", f("tmax_cg_prob_threshold")),
                    kw("num_c", p.str("num_c")),
                    kw("thermal_band", if input.bands.contains_key("thermal") { "'thermal'" } else { "None" }),
                    plumbing("nodata", "None"),
                    plumbing("n_jobs", "1"),
                ],
            )],
            vec!["bands_cube", "fmask"],
        ),
        "beast" => {
            let o = crate::beast::options(p, input).ok()?;
            let dt = p.f64("deltat");
            one(call(
                "result1",
                "zeit.beast",
                vec![
                    pos("series"),
                    kw("season", if o.season { "'harmonic'" } else { "'none'" }),
                    kw("deltat", if dt > 0.0 { py_float(dt) } else { "None".into() }),
                    kw("tcp_minmax", format!("(0, {})", o.tcp.1)),
                    kw("scp_minmax", format!("(0, {})", o.scp.1)),
                    kw("torder_minmax", format!("(0, {})", o.torder.1)),
                    kw("samples", o.samples.to_string()),
                    kw("chains", o.chains.to_string()),
                    kw("burnin", o.burnin.to_string()),
                    kw("thin", o.thin.to_string()),
                    kw("seed", o.seed.to_string()),
                    plumbing("nodata", "None"),
                    plumbing("n_jobs", "1"),
                ],
            ))
        }
        "sccd" => ToolCall::new(
            tool,
            vec![call(
                "result1",
                "zeit.sccd",
                vec![
                    pos(if input.bands.contains_key("thermal") {
                        "bands_cube.sel(band=[b for b in order if b != 'thermal'])"
                    } else {
                        "bands_cube"
                    }),
                    kw("qa", "fmask"),
                    kw("max_segments", i("max_segments")),
                    kw("conse", i("conse")),
                    kw("prob_threshold", f("prob_threshold")),
                    kw("outlier_prob", f("outlier_prob")),
                    kw("max_angle", f("max_angle")),
                    plumbing("nodata", "None"),
                    plumbing("n_jobs", "1"),
                ],
            )],
            vec!["bands_cube", "fmask"],
        ),
        "interpolate" => {
            let mut args = vec![pos("series"), pos(s("method")), kw("step", i("step"))];
            match p.str("method") {
                "rbf" => {
                    let sigma: Vec<String> =
                        p.str("sigma").split(',').filter_map(|x| x.trim().parse::<f64>().ok()).map(py_float).collect();
                    args.push(kw("sigma", format!("[{}]", sigma.join(", "))));
                    args.push(kw("cutoff", f("cutoff")));
                }
                "moving" => args.push(kw("window", f("window"))),
                "harmonic" => {
                    args.push(kw("modes", i("modes")));
                    args.push(kw("trend", py_bool(p.bool("trend"))));
                }
                _ => {}
            }
            args.push(plumbing("nodata", "None"));
            args.push(plumbing("n_jobs", "1"));
            one(call("result1", "zeit.interpolate", args))
        }
        "temporal_metrics" => one(call(
            "result1",
            "zeit.temporal_metrics",
            vec![
                pos("series"),
                pos(py_list(&unique_options(p, "metrics"))),
                plumbing("nodata", "None"),
                plumbing("n_jobs", "1"),
            ],
        )),
        "fold" => one(call(
            "result1",
            "zeit.temporal_metrics",
            vec![
                pos("series"),
                pos(py_list(&unique_options(p, "metrics"))),
                kw("by", s("by")),
                plumbing("nodata", "None"),
                plumbing("n_jobs", "1"),
            ],
        )),
        "standardize" => one(call(
            "result1",
            "zeit.standardize",
            vec![pos("series"), pos(s("method")), plumbing("nodata", "None"), plumbing("n_jobs", "1")],
        )),
        "linear_trend" | "cat" => {
            let by = s("by");
            let fold = call(
                "result1",
                "zeit.temporal_metrics",
                vec![
                    pos("series"),
                    pos(format!("[{}]", s("metric"))),
                    kw("by", by.clone()),
                    plumbing("nodata", "None"),
                    plumbing("n_jobs", "1"),
                ],
            );
            let stats = py_list(&unique_options(p, "statistics"));
            let second = if tool == "cat" {
                call(
                    "result2",
                    "zeit.cat",
                    vec![
                        pos("result1"),
                        kw("penalty", py_bool(p.bool("penalty"))),
                        kw("dim", by),
                        kw("conf", f("conf")),
                        kw("tail", s("tail")),
                        plumbing("nodata", "None"),
                        plumbing("n_jobs", "1"),
                    ],
                )
            } else {
                call(
                    "result2",
                    "zeit.linear_trend",
                    vec![
                        pos("result1"),
                        kw("dim", by),
                        kw("conf", f("conf")),
                        kw("tail", s("tail")),
                        plumbing("nodata", "None"),
                        plumbing("n_jobs", "1"),
                    ],
                )
            };
            ToolCall::new(
                tool,
                vec![fold, second, Piece::Raw(format!("# the statistics the tool writes: {stats}"))],
                vec!["series"],
            )
        }
        "tasseled_cap" => {
            let mut args = vec![
                pos("clear_cube"),
                pos(py_list(&unique_options(p, "components"))),
                kw("coefficients", s("coefficients")),
            ];
            if p.str("coefficients") == "sensor" && !input.sensors.is_empty() {
                args.push(kw("sensor", py_list(&zeit_sensors(&input.sensors))));
            }
            args.extend([kw("bands", ROLE_BANDS), plumbing("nodata", "None"), plumbing("n_jobs", "1")]);
            ToolCall::new(
                tool,
                vec![Piece::Raw(CLEAR_ONLY.into()), call("result1", "zeit.tasseled_cap", args)],
                vec!["bands_cube", "fmask"],
            )
        }
        "spectral_adjust" => {
            let mut args = vec![pos("clear_cube")];
            match p.str("sensor") {
                "auto" if input.sensors.is_empty() => {}
                "auto" => args.push(kw("sensor", py_list(&zeit_sensors(&input.sensors)))),
                name => args.push(kw("sensor", py_str(name))),
            }
            args.extend([
                kw("bands", ROLE_BANDS),
                kw("scale", "10000.0"),
                plumbing("nodata", "None"),
                plumbing("n_jobs", "1"),
                kw("force_search", py_bool(p.bool("force_search"))),
            ]);
            ToolCall::new(
                tool,
                vec![Piece::Raw(CLEAR_ONLY.into()), call("result1", "zeit.spectral_adjust", args)],
                vec!["bands_cube", "fmask"],
            )
        }
        "nbar" => {
            let roles: Vec<String> = zeit_core::brdf::ROLES
                .iter()
                .filter(|r| input.bands.contains_key(**r))
                .map(|r| format!("{}: {}", py_str(r), py_str(r)))
                .collect();
            let mut pieces = vec![];
            if crate::nbar::sentinel2(p) {
                // one source per date (a list of them for a date of several tiles), as the dates of the cube
                let sources: Vec<String> = input
                    .granules
                    .iter()
                    .map(|g| match g.as_slice() {
                        [] => "None".to_string(),
                        [one] => py_str(one),
                        many => py_list(many),
                    })
                    .collect();
                pieces.push(Piece::Raw(format!(
                    "# Sentinel-2's angles from each date's granule metadata (MTD_TL.xml, as the STAC items give their\n\
                     # hrefs; Zeit signs Planetary Computer's if the planetary_computer package is installed).\n\
                     # One source per date of the cube, in its order.\n\
                     sources = [{}]",
                    sources.join(", ")
                )));
                pieces.push(call(
                    "angles",
                    "zeit.sentinel2_angles",
                    vec![pos("sources"), kw("like", "nbar_cube"), kw("view_band", py_str(p.str("view_band")))],
                ));
            } else {
                let scale = if p.str("angle_scale") == "hundredths" { " * 0.01" } else { "" };
                pieces.push(Piece::Raw(format!(
                    "angles = xr.Dataset({{a.upper(): nbar_angles.sel(band=a, drop=True){scale} for a in nbar_angles.band.values}})  \
                     # the angle bands, in degrees"
                )));
            }
            let (var, cfactor) = if p.bool("cfactor") { ("result1, result2", "True") } else { ("result1", "False") };
            pieces.push(call(
                var,
                "zeit.nbar",
                vec![
                    pos("nbar_cube"),
                    pos("angles"),
                    kw("sza", if p.str("sza") == "fixed" { f("sza_fixed") } else { "'scene'".into() }),
                    kw("bands", format!("{{{}}}", roles.join(", "))),
                    plumbing("nodata", "None"),
                    plumbing("n_jobs", "1"),
                    kw("return_cfactor", cfactor),
                ],
            ));
            ToolCall::new(tool, pieces, vec!["nbar_cube"])
        }
        "improphe" => {
            let by = match p.str("by") {
                "year" => "'year'",
                "scenes" => "None",
                _ => "'auto'",
            };
            let seasons: Vec<String> = p
                .str("seasons")
                .split(|c: char| c == ',' || c == ';' || c.is_whitespace())
                .filter_map(|x| x.parse::<i32>().ok())
                .map(|x| x.to_string())
                .collect();
            let pca = match p.str("pca") {
                "principal" => "'principal'",
                "force" => "'force'",
                _ => "None",
            };
            ToolCall::new(
                tool,
                vec![call(
                    "result1",
                    "zeit.improphe",
                    vec![
                        pos("coarse_cube"),
                        pos("fine_cube"),
                        kw("by", by),
                        kw("seasons", format!("({})", seasons.join(", "))),
                        kw("kernel_size", f("kernel_size")),
                        kw("texture_size", f("texture_size")),
                        kw("pc_variance", f("pc_variance")),
                        kw("force", py_bool(p.bool("force"))),
                        kw("pca", pca),
                        plumbing("nodata", "None"),
                        plumbing("n_jobs", "1"),
                    ],
                )],
                vec!["improphe_cubes"],
            )
        }
        "eof" => one(call(
            "result1",
            "zeit.eof",
            vec![
                pos("series"),
                kw("n_modes", i("n_modes")),
                kw("anomaly", s("anomaly")),
                kw("harmonics", i("harmonics")),
                kw("weights", s("weights")),
                kw("min_valid", f("min_valid")),
                kw("scaling", s("scaling")),
                kw("solver", s("solver")),
                kw("oversampling", i("oversampling")),
                kw("power_iterations", i("power_iterations")),
                kw("rotate", i("rotate")),
                kw("kaiser", py_bool(p.bool("kaiser"))),
                kw("north_n", s("north_n")),
                kw("correlation_maps", py_bool(p.bool("correlation_maps"))),
                kw("seed", i("seed")),
                plumbing("nodata", "None"),
                plumbing("n_jobs", "1"),
            ],
        )),
        "lagged_correlation" => {
            // the driver: another series on the series' grid (`other_cube`), its mean over the window, or a CSV
            let mut pieces = vec![];
            let (driver, inputs) = match p.str("y_mode") {
                "file" => {
                    // the column the run reads, resolved by the same rule from the file's header (the file may be
                    // gone from this machine: then the name or number as given)
                    let path = p.str("y_file");
                    let header = std::fs::read_to_string(path).ok().and_then(|t| crate::correlation::csv_columns(&t));
                    let column = match crate::correlation::driver_column(header.as_deref(), p.str("y_column")) {
                        Ok(c) => match c.name {
                            Some(name) if c.index > 1 => format!(".loc[:, {}]", py_str(&name)),
                            _ => format!(".iloc[:, {}]", c.index - 1),
                        },
                        Err(_) => match p.str("y_column").trim().parse::<usize>() {
                            Ok(k) if k >= 1 => format!(".iloc[:, {}]", k - 1),
                            _ => format!(".loc[:, {}]", py_str(p.str("y_column").trim())),
                        },
                    };
                    pieces.push(Piece::Raw(format!(
                        "driver = pd.read_csv({}, index_col=0, parse_dates=True){column}  # the driver's CSV: a date and a value",
                        py_str(path)
                    )));
                    ("driver", vec!["series"])
                }
                "window_mean" => ("other_cube.mean(dim=('y', 'x'))", vec!["series", "other_cube"]),
                _ => ("other_cube", vec!["series", "other_cube"]),
            };
            // Zeit reads a tolerance as "8D" (days)
            let tolerance = py_str(&format!("{}D", p.f64("tolerance")));
            pieces.push(call(
                "result1",
                "zeit.lagged_correlation",
                vec![
                    pos("series"),
                    pos(driver),
                    kw("lags", i("lags")),
                    kw("step", s("step")),
                    kw("match", s("match")),
                    kw("tolerance", tolerance),
                    kw("anomaly", s("anomaly")),
                    kw("method", s("method")),
                    kw("best", s("best")),
                    kw("min_pairs", i("min_pairs")),
                    kw("effective_n", py_bool(p.bool("effective_n"))),
                    kw("sidak", py_bool(p.bool("sidak"))),
                    kw("alpha_fdr", f("alpha_fdr")),
                    plumbing("nodata", "None"),
                    plumbing("n_jobs", "1"),
                ],
            ));
            ToolCall::new(tool, pieces, inputs)
        }
        "mnf" => {
            let s = crate::mnf::settings(p).ok()?;
            let date = crate::mnf::date_of_input(input, p);
            let x = if s.all_dates { "bands_all".to_string() } else { format!("bands_all.isel(time={date})") };
            let mut pieces = vec![];
            let fit = |extra: Vec<Arg>| {
                let mut a = vec![kw("noise", s_id(p, "noise"))];
                if let Some(b) = band_args(p) {
                    a.push(kw("bands", b));
                }
                a.extend(extra);
                a.extend([kw("sample_fraction", f("sample_fraction")), kw("seed", i("seed"))]);
                a
            };
            if !p.str("noise_region").is_empty() {
                pieces.push(Piece::Raw(format!(
                    "# the noise region {}: rasterize it on the series' grid and pass it as noise_region= (Zeit takes a boolean (y, x) array or a pixel window)",
                    py_str(p.str("noise_region"))
                )));
            }
            let k = p.int("k");
            let denoise_arg = if k > 0 { kw("k", k.to_string()) } else { kw("snr_min", f("snr_min")) };
            let n_components = if s.n_components == 0 { "None".to_string() } else { s.n_components.to_string() };
            match (s.components, s.denoised) {
                (true, true) => {
                    let mut a = vec![pos(x.clone()), pos(n_components)];
                    a.extend(fit(vec![kw("scale", s_id(p, "scale"))]));
                    a.extend([kw("return_transform", "True"), plumbing("nodata", "None"), plumbing("n_jobs", "1")]);
                    pieces.push(call("result1, transform", "zeit.mnf", a));
                    pieces.push(call(
                        "result2",
                        "zeit.mnf_denoise",
                        vec![
                            pos(x),
                            denoise_arg,
                            kw("transform", "transform"),
                            plumbing("nodata", "None"),
                            plumbing("n_jobs", "1"),
                        ],
                    ));
                }
                (true, false) => {
                    let mut a = vec![pos(x), pos(n_components)];
                    a.extend(fit(vec![kw("scale", s_id(p, "scale"))]));
                    a.extend([plumbing("nodata", "None"), plumbing("n_jobs", "1")]);
                    pieces.push(call("result1", "zeit.mnf", a));
                }
                _ => {
                    let mut a = vec![pos(x), denoise_arg];
                    a.extend(fit(vec![]));
                    a.extend([plumbing("nodata", "None"), plumbing("n_jobs", "1")]);
                    pieces.push(call("result1", "zeit.mnf_denoise", a));
                }
            }
            ToolCall::new(tool, pieces, vec!["bands_all"])
        }
        "cva" => {
            let n = input.years.len();
            let (a, b) = (
                crate::planes::date_index(&input.years, p.f64("before"), 0),
                crate::planes::date_index(&input.years, p.f64("after"), n.saturating_sub(1)),
            );
            let num = |role: &str| {
                input.band_numbers.get(role).map(|b| format!("{}: {}", py_str(role), py_str(&format!("b{b:03}"))))
            };
            let roles: Option<Vec<String>> = ["red", "nir", "swir1"].iter().map(|r| num(r)).collect();
            let direction = match (p.str("direction"), &roles) {
                ("sign", _) | ("auto", Some(_)) => "sign",
                ("polar", _) => "polar",
                _ => "c2va",
            };
            let mut args = vec![pos("bands_all"), kw("dates", format!("({a}, {b})"))];
            if let Some(bs) = band_args(p) {
                args.push(kw("bands", bs));
            }
            if direction == "sign" {
                args.push(kw("roles", format!("{{{}}}", roles?.join(", "))));
            }
            args.push(kw("direction", py_str(direction)));
            if direction == "polar" {
                let tokens = band_tokens(p, "polar_bands");
                if tokens.len() == 2 {
                    args.push(kw("polar_bands", py_list(&tokens)));
                }
                args.push(kw("n_sectors", i("n_sectors")));
            }
            args.push(kw("scale", s_id(p, "scale")));
            args.push(kw(
                "threshold",
                match p.str("threshold") {
                    "fixed" => f("value"),
                    other => py_str(other),
                },
            ));
            args.push(kw("em_init", f("em_init")));
            args.push(kw("sample", sample_arg(p)));
            args.extend([plumbing("nodata", "None"), plumbing("n_jobs", "1")]);
            ToolCall::new(tool, vec![call("result1", "zeit.cva", args)], vec!["bands_all"])
        }
        "imad" => {
            let n = input.years.len();
            let (a, b) = (
                crate::planes::date_index(&input.years, p.f64("before"), 0),
                crate::planes::date_index(&input.years, p.f64("after"), n.saturating_sub(1)),
            );
            let mut args = vec![pos("bands_all"), kw("dates", format!("({a}, {b})"))];
            if let Some(bs) = band_args(p) {
                args.push(kw("bands", bs));
            }
            args.extend([
                kw("max_iter", i("max_iter")),
                kw("tol", f("tol")),
                kw("lam", f("lam")),
                kw("penalty", s_id(p, "penalty")),
                kw("standardize", s_id(p, "standardize")),
                kw("alpha", f("alpha")),
                kw("sample", sample_arg(p)),
                plumbing("nodata", "None"),
                plumbing("n_jobs", "1"),
            ]);
            ToolCall::new(tool, vec![call("result1", "zeit.imad", args)], vec!["bands_all"])
        }
        "radcal" => {
            let n = input.years.len();
            let reference = crate::planes::date_index(&input.years, p.f64("reference"), 0);
            let mut args = vec![pos("bands_all"), kw("reference", reference.to_string())];
            if p.f64("target") > 0.0 {
                let k = crate::planes::date_index(&input.years, p.f64("target"), n.saturating_sub(1));
                args.push(kw("targets", format!("[{k}]")));
            }
            if let Some(bs) = band_args(p) {
                args.push(kw("bands", bs));
            }
            args.extend([
                kw("threshold", f("threshold")),
                kw("holdout", f("holdout")),
                kw("max_iter", i("max_iter")),
                kw("tol", f("tol")),
                kw("sample", sample_arg(p)),
                plumbing("nodata", "None"),
                plumbing("n_jobs", "1"),
            ]);
            ToolCall::new(tool, vec![call("result1", "zeit.radcal", args)], vec!["bands_all"])
        }
        "omnibus" => {
            crate::omnibus::settings(p).ok()?;
            // the cube's band of each polarization: `bands_all` names them b001, b002...
            let name = |role: &str| input.band_numbers.get(role).map(|b| format!("b{b:03}"));
            let mut names = vec![name(crate::omnibus::VV)?];
            names.extend(name(crate::omnibus::VH));
            let to_linear = "bands_all = 10.0 ** (bands_all / 10.0)";
            let mut pieces = vec![];
            match p.str("scale") {
                "db" => pieces.push(Piece::Raw(format!("{to_linear}  # dB to linear power"))),
                "auto" => pieces.push(Piece::Raw(format!(
                    "if float(bands_all.sel(band={}).median(skipna=True)) < 0:  # a negative median: dB, as Janus's automatic scale\n    {to_linear}  # to linear power",
                    py_list(&names)
                ))),
                _ => {}
            }
            let per_date = p.bool("per_date");
            pieces.push(call(
                if per_date { "result1, result2" } else { "result1" },
                "zeit.omnibus",
                vec![
                    pos("bands_all"),
                    kw("bands", py_list(&names)),
                    kw("enl", f("enl")),
                    kw("alpha", f("alpha")),
                    kw("approximation", s("approximation")),
                    kw("per_date", py_bool(per_date)),
                    plumbing("nodata", "None"),
                    plumbing("n_jobs", "1"),
                ],
            ));
            ToolCall::new(tool, pieces, vec!["bands_all"])
        }
        "topocorr" => topocorr_call(tool, p, input)?,
        "coregister" => coregister_call(tool, p, input)?,
        "clear_observations" => one(call(
            "result1",
            "zeit.clear_observations",
            vec![
                pos("series"),
                kw("months", i("months")),
                kw("metrics", py_list(&unique_options(p, "statistics"))),
                plumbing("nodata", "None"),
                plumbing("n_jobs", "1"),
            ],
        )),
        "polar_metrics" => one(call(
            "result1",
            "zeit.polar_metrics",
            vec![
                pos("series"),
                pos(py_list(&unique_options(p, "metrics"))),
                kw("start", f("start")),
                kw("mid", f("mid")),
                kw("end", f("end")),
                kw("adaptive", py_bool(p.bool("adaptive"))),
                plumbing("nodata", "None"),
                plumbing("n_jobs", "1"),
            ],
        )),
        _ => return None,
    })
}

/// The topographic correction's call: the DEM on the cube's grid (the user's file, or the Copernicus DEM read from
/// Planetary Computer), each date's sun as Janus found it, the sample, and `zeit.topographic_correction` on the bands
/// to correct. Needs every date's sun from one kind of source (numbers, the angle bands, or the granule metadata).
fn topocorr_call(tool: &str, p: &Params, input: &PixelInput) -> Option<ToolCall> {
    use crate::sun::{Known, Source};
    let set = crate::topocorr::settings(p).ok()?;
    let n = input.years.len();
    let all_names: Vec<String> = (1..=input.bands_per_date as i32).map(|b| format!("b{b:03}")).collect();
    // the bands corrected: those asked for, else every one but the quality band and the angle bands
    let skip: Vec<String> = crate::topocorr::ANGLE_ROLES
        .iter()
        .filter_map(|r| input.band_numbers.get(*r))
        .chain((input.qa_band > 0).then_some(&input.qa_band))
        .map(|b| format!("b{b:03}"))
        .collect();
    let named = band_tokens(p, "bands");
    let corrected: Vec<String> =
        if named.is_empty() { all_names.iter().filter(|b| !skip.contains(b)).cloned().collect() } else { named };
    if corrected.is_empty() {
        return None;
    }
    let have_bands = input.band_numbers.contains_key("sza") && input.band_numbers.contains_key("saa");
    let known = Known { hints: &input.suns, bands: have_bands, granules: &input.granules, centre: input.sun_centre };
    let plan = crate::sun::plan(p, &known, n);
    if plan.iter().any(|s| matches!(s, Source::Missing(_))) {
        return None;
    }
    let mut pieces = vec![Piece::Raw(
        "# Zeit's own default method is 'c': Janus's is SCS+C, so the method is passed. Janus corrects every pixel, clouds\n\
         # included (the quality band only keeps them out of the regression); this script leaves the pixels its quality band\n\
         # masks as NaN."
            .into(),
    )];
    // the DEM on the cube's grid
    let resampling = match p.str("dem_resampling") {
        "cubic" => "Resampling.cubic",
        "near" => "Resampling.nearest",
        _ => "Resampling.bilinear",
    };
    if p.str("dem_source") == "file" {
        pieces.push(Piece::Raw(format!(
            "from rasterio.enums import Resampling\n\
             dem = zeit.load_raster({}).rio.reproject_match(bands_all.isel(time=0, band=0), resampling={resampling})  # the DEM on the cube's grid",
            py_str(p.str("dem"))
        )));
    } else {
        let collection = p.str("dem_source");
        pieces.push(Piece::Raw(format!(
            "# The Copernicus DEM, as Janus read it: {notice}.\n\
             # Needs `pip install planetary-computer pystac-client`.\n\
             import planetary_computer, pystac_client\n\
             from rasterio.enums import Resampling\n\
             from rioxarray.merge import merge_arrays\n\
             catalog = pystac_client.Client.open(\"https://planetarycomputer.microsoft.com/api/stac/v1\", modifier=planetary_computer.sign_inplace)\n\
             west, south, east, north = bands_all.rio.transform_bounds(\"EPSG:4326\")\n\
             items = catalog.search(collections=[{coll}], bbox=[west - 0.01, south - 0.01, east + 0.01, north + 0.01], datetime=\"2021-04-01/2021-05-01\").item_collection()\n\
             tiles = [zeit.load_raster(item.assets[\"data\"].href).squeeze(drop=True) for item in items]\n\
             dem = merge_arrays(tiles).rio.reproject_match(bands_all.isel(time=0, band=0), resampling={resampling})  # the DEM on the cube's grid",
            notice = crate::dem::notice(collection),
            coll = py_str(collection),
        )));
    }
    // each date's sun
    let (zenith, azimuth) = match plan.first() {
        Some(Source::Scene { .. }) if plan.iter().all(|s| matches!(s, Source::Scene { .. })) => {
            let list = |f: &dyn Fn(f64, f64) -> f64| {
                let v: Vec<String> = plan
                    .iter()
                    .map(|s| match s {
                        Source::Scene { zenith, azimuth, .. } => py_float(f(*zenith, *azimuth)),
                        _ => String::new(),
                    })
                    .collect();
                format!("[{}]", v.join(", "))
            };
            let mut kinds: Vec<&str> = plan.iter().map(Source::name).collect();
            kinds.sort_unstable();
            kinds.dedup();
            pieces.push(Piece::Raw(format!(
                "# the sun of each date as Janus found it ({}), one number a date",
                kinds.join(", ")
            )));
            (list(&|z, _| z), list(&|_, a| a))
        }
        Some(Source::Bands) if plan.iter().all(|s| *s == Source::Bands) => {
            let scale = if p.str("angle_scale") == "hundredths" { " * 0.01" } else { "" };
            let band = |r: &str| format!("bands_all.sel(band='b{:03}'){scale}", input.band_numbers[r]);
            (band("sza"), band("saa"))
        }
        Some(Source::Granules) if plan.iter().all(|s| *s == Source::Granules) => {
            let sources: Vec<String> = input
                .granules
                .iter()
                .map(|g| match g.as_slice() {
                    [] => "None".to_string(),
                    [one] => py_str(one),
                    many => py_list(many),
                })
                .collect();
            pieces.push(Piece::Raw(format!(
                "# Sentinel-2's sun from each date's granule metadata (MTD_TL.xml), one source per date of the cube\n\
                 sources = [{}]\n\
                 angles = zeit.sentinel2_angles(sources, like=bands_all.isel(band=0), view_band='B06')",
                sources.join(", ")
            )));
            ("angles".to_string(), "angles".to_string())
        }
        _ => return None,
    };
    // the sample
    let sample = if set.ndvi {
        let num = |r: &str| input.band_numbers.get(r).map(|b| format!("b{b:03}"));
        let (red, nir) = (num("red")?, num("nir")?);
        pieces.push(Piece::Raw(format!(
            "from zeit._topocorr import slope_aspect  # Horn's slope and aspect of the DEM, as the correction takes them\n\
             slope = slope_aspect(dem).slope  # degrees\n\
             ndvi = (bands_all.sel(band='{nir}') - bands_all.sel(band='{red}')) / (bands_all.sel(band='{nir}') + bands_all.sel(band='{red}'))\n\
             sample = ((ndvi > {}) & (slope >= {})).values  # vegetation on a slope; the pixels the quality band masks are NaN, so out",
            py_float(set.ndvi_min),
            py_float(set.min_slope)
        )));
        "sample".to_string()
    } else {
        "None".to_string()
    };
    pieces.push(call(
        "result1",
        "zeit.topographic_correction",
        vec![
            pos("bands_all"),
            pos("dem"),
            kw("sun_zenith", zenith),
            kw("sun_azimuth", azimuth),
            kw("method", py_str(p.str("method"))),
            kw("sample", sample),
            kw("min_slope", py_float(set.min_slope)),
            kw("min_sample", set.min_sample.to_string()),
            kw("bands", py_list(&corrected)),
            plumbing("nodata", "None"),
            plumbing("n_jobs", "1"),
        ],
    ));
    Some(ToolCall::new(tool, pieces, vec!["bands_all"]))
}

/// A number as Python writes it shortest: a whole one as an int (Zeit's `max_shift=5`), else its repr.
fn py_num(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 { format!("{}", v as i64) } else { py_float(v) }
}

/// The co-registration's call, `zeit.coregister` or `zeit.coregister_local` on the series' bands (the quality band's
/// refusals NaN, the quality band itself left out), the reference a date or the median of some, and the shifts' table.
/// The reference layer (another open series) is not written.
fn coregister_call(tool: &str, p: &Params, input: &PixelInput) -> Option<ToolCall> {
    use crate::coregister::Reference;
    let set = crate::coregister::settings(p).ok()?;
    if set.reference == Reference::Layer || input.bands_per_date == 0 {
        return None;
    }
    let name = |n: i32| format!("b{n:03}");
    // the bands moved: every one but the quality band
    let moved: Vec<String> = (1..=input.bands_per_date as i32).filter(|&b| b != input.qa_band).map(name).collect();
    // the band matched: the one asked for, or the NIR, the red, the first
    let matched = match p.str("band") {
        "auto" => ["nir", "red"]
            .iter()
            .find_map(|r| input.band_numbers.get(*r))
            .copied()
            .or_else(|| (1..=input.bands_per_date as i32).find(|&b| b != input.qa_band)),
        role => input.band_numbers.get(role).copied(),
    }?;
    let matched = name(matched);
    let n = input.years.len();
    let mut pieces = vec![Piece::Raw(
        "# Janus moves the quality band by nearest neighbour and keeps what it refuses in the files it writes; Zeit moves every\n\
         # band it is given by `resampling`, so the cube here is the bands with those pixels NaN, the quality band left out."
            .into(),
    )];
    pieces.push(Piece::Raw(format!("cube = bands_all.sel(band={})", py_list(&moved))));
    if set.mask_buffer > 0 {
        pieces.push(Piece::Raw(format!(
            "from scipy.ndimage import binary_dilation\n\
             def grow(da, pixels):  # Janus grows what has no value by `pixels` (a square) before the matching\n    \
                 bad = xr.apply_ufunc(lambda m: binary_dilation(m, structure=np.ones((3, 3), bool), iterations=pixels), da.isnull(), input_core_dims=[['y', 'x']], output_core_dims=[['y', 'x']], vectorize=True)\n    \
                 return da.where(~bad)\n\
             cube = grow(cube, {})  # the margin around the clouds and the missing pixels, here in every band",
            set.mask_buffer
        )));
    }
    let band = format!("bands_all.sel(band={})", py_str(&matched));
    match set.reference {
        Reference::Date => {
            let k = p.int("ref_date");
            if k > 0 {
                if k as usize > n {
                    return None;
                }
                pieces.push(Piece::Raw(format!(
                    "ref = cube.sel(band={}).isel(time={})  # the reference: date {k}",
                    py_str(&matched),
                    k - 1
                )));
            } else {
                pieces.push(Piece::Raw(format!(
                    "clear = {band}.notnull().sum(['y', 'x'])  # the clear pixels of each date\n\
                     ref = cube.sel(band={}).isel(time=int(clear.argmax('time')))  # the reference: the date with the most",
                    py_str(&matched)
                )));
            }
        }
        Reference::Composite => {
            let dates: Vec<usize> = if p.str("ref_dates") == "all" || input.sensors.len() != n {
                (0..n).collect()
            } else {
                let mut count: std::collections::BTreeMap<&str, usize> = Default::default();
                for s in input.sensors.iter().filter(|s| !s.is_empty()) {
                    *count.entry(s.as_str()).or_default() += 1;
                }
                match count.iter().max_by_key(|(_, c)| **c).map(|(s, _)| *s) {
                    Some(sensor) => (0..n).filter(|&d| input.sensors[d] == sensor).collect(),
                    None => (0..n).collect(),
                }
            };
            let list: Vec<String> = dates.iter().map(usize::to_string).collect();
            pieces.push(Piece::Raw(format!(
                "stack = {band}.isel(time=[{}])  # the dates of the composite\n\
                 ref = stack.median('time').where(stack.notnull().sum('time') >= 3)  # a pixel needs three clear dates",
                list.join(", ")
            )));
        }
        Reference::Layer => return None,
    }
    let f = |id: &str| py_num(p.f64(id));
    if set.local {
        let (warp, order) = match p.str("warp") {
            "tps" => ("'tps'".to_string(), None),
            poly => ("'polynomial'".to_string(), poly.strip_prefix("poly").map(str::to_string)),
        };
        let mut args = vec![
            pos("cube"),
            pos("ref"),
            kw("grid_res", p.int("grid_res").to_string()),
            kw("window_size", p.int("window_size").to_string()),
            kw("max_shift", f("max_shift")),
            kw("max_iter", p.int("max_iter").to_string()),
            kw("min_reliability", py_num(if set.min_reliability > 0.0 { set.min_reliability } else { 60.0 })),
            kw("tie_point_filter_level", set.filter_level.to_string()),
            kw("rs_max_outlier", f("rs_max_outlier")),
            kw("rs_tolerance", f("rs_tolerance")),
            kw("rs_random_state", "0"),
            kw("warp", warp),
        ];
        if let Some(o) = order {
            args.push(kw("order", o));
        }
        args.extend([
            kw("min_points", set.min_points.to_string()),
            kw("band", py_str(&matched)),
            kw("resampling", py_str(&set.resampling)),
            kw("arosics_compat", py_bool(set.arosics_compat)),
            plumbing("nodata", "None"),
            plumbing("n_jobs", "1"),
        ]);
        pieces.push(call("result1, points", "zeit.coregister_local", args));
        pieces.push(Piece::Raw(
            "points.to_csv('tie_points.csv')  # a row a tie point of every date, as Janus's tie_points.csv".into(),
        ));
    } else {
        let min_reliability = if set.min_reliability > 0.0 { py_num(set.min_reliability) } else { "None".into() };
        pieces.push(call(
            "result1, shifts",
            "zeit.coregister",
            vec![
                pos("cube"),
                pos("ref"),
                kw("window_size", p.int("window_size").to_string()),
                kw("max_shift", f("max_shift")),
                kw("max_iter", p.int("max_iter").to_string()),
                kw("band", py_str(&matched)),
                kw("resampling", py_str(&set.resampling)),
                kw("min_reliability", min_reliability),
                plumbing("nodata", "None"),
                plumbing("n_jobs", "1"),
            ],
        ));
        pieces.push(Piece::Raw("shifts.to_csv('shifts.csv')  # a row a date, as Janus's shifts.csv".into()));
    }
    Some(ToolCall::new(tool, pieces, vec!["bands_all"]))
}

/// The cube of the observations the quality band keeps (the others missing, as Janus leaves them out); `fmask` is a
/// DataArray (time, y, x).
const CLEAR_ONLY: &str = "clear_cube = bands_cube.where(fmask <= 1)  # the observations the quality band keeps (Janus leaves the others out)";

/// The cube's band of each role: Zeit looks for `swir16` and `swir22` where Janus names them `swir1` and `swir2`.
const ROLE_BANDS: &str =
    "{'blue': 'blue', 'green': 'green', 'red': 'red', 'nir': 'nir', 'swir1': 'swir1', 'swir2': 'swir2'}";

/// Each date's sensor as Zeit's `sensor=` takes it: FORCE's names, and "sentinel-2" for any Sentinel-2 unit.
fn zeit_sensors(sensors: &[String]) -> Vec<String> {
    sensors.iter().map(|s| if s == "SEN2" { "sentinel-2".into() } else { s.clone() }).collect()
}
