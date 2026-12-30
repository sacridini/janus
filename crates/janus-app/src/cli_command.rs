//! Whether the command line is `janus tools` or `janus run` (cli.rs) rather than a path to open: shared by `janus`
//! and `jn`, which waits for the commands.

/// `args` without the program. A file or folder named "tools" or "run" still opens, unless what follows makes the
/// command clear: `tools` alone or with `--json`, `run` with a `.json`.
pub fn is_command(args: &[String]) -> bool {
    let Some((first, rest)) = args.split_first() else { return false };
    let clear = match first.as_str() {
        "tools" => rest.is_empty() || rest == ["--json"],
        "run" => rest.iter().any(|a| a.to_lowercase().ends_with(".json")),
        _ => return false,
    };
    clear || !std::path::Path::new(first).exists()
}
