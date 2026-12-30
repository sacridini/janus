//! Whether the command line is `janus tools`, `janus run`, `janus open` or `janus qgis` (cli.rs) rather than a path to
//! open: shared by `janus` and `jn`, which waits for the commands.

/// `args` without the program. A file or folder named "tools", "run", "open" or "qgis" still opens, unless what follows
/// makes the command clear: `tools` alone or with `--json`, `run` and `open` with a `.json`, `qgis` with install,
/// remove or status.
pub fn is_command(args: &[String]) -> bool {
    let Some((first, rest)) = args.split_first() else { return false };
    let clear = match first.as_str() {
        "tools" => rest.is_empty() || rest == ["--json"],
        "run" | "open" => rest.iter().any(|a| a.to_lowercase().ends_with(".json")),
        "qgis" => rest.first().is_some_and(|a| ["install", "remove", "status"].contains(&a.as_str())),
        _ => return false,
    };
    clear || !std::path::Path::new(first).exists()
}
