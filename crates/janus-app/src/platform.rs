//! What depends on the system (src/platform.cpp): the Files panel's roots, opening a folder in the file manager.

/// The home folder, then the drives (Windows) or the root and the mounted volumes.
pub fn root_folders() -> Vec<String> {
    let mut out = Vec::new();
    #[cfg(windows)]
    {
        if let Some(home) = std::env::var_os("USERPROFILE") {
            out.push(home.to_string_lossy().into_owned());
        }
        unsafe extern "system" {
            fn GetLogicalDrives() -> u32;
        }
        // the drives the system lists (no access to them: a disconnected share must not stall)
        let mask = unsafe { GetLogicalDrives() };
        for i in 0..26u8 {
            if mask & (1 << i) != 0 {
                out.push(format!("{}:\\", char::from(b'A' + i)));
            }
        }
    }
    #[cfg(not(windows))]
    {
        out.push(std::env::var("HOME").unwrap_or_else(|_| "/".into()));
        out.push("/".into());
        #[cfg(target_os = "macos")]
        out.push("/Volumes".into());
        #[cfg(not(target_os = "macos"))]
        for m in ["/media", "/mnt"] {
            if std::fs::read_dir(m).is_ok_and(|mut d| d.next().is_some()) {
                out.push(m.into());
            }
        }
    }
    out
}

/// Lets another process bring its window to the front (Windows only lets the program in front choose who may):
/// `janus open`, run by that program (QGIS), for the window that shows its request.
pub fn allow_foreground() {
    #[cfg(windows)]
    // SAFETY: no pointers; refused (and nothing else) when this process may not
    unsafe {
        use windows_sys::Win32::UI::WindowsAndMessaging::{ASFW_ANY, AllowSetForegroundWindow};
        AllowSetForegroundWindow(ASFW_ANY);
    }
}

/// A window of Janus on its own (`--for-request`), outliving this process. On Windows it inherits no handle at all:
/// with `Command`, a caller reading this process's output through a pipe would wait until the window closed.
#[cfg(windows)]
pub fn start_window(exe: &std::path::Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{
        CreateProcessW, DETACHED_PROCESS, PROCESS_INFORMATION, STARTF_USESTDHANDLES, STARTUPINFOW,
    };
    let wide: Vec<u16> = exe.as_os_str().encode_wide().collect();
    let quoted = |tail: &str| -> Vec<u16> {
        let quote = u16::from(b'"');
        let tail = tail.encode_utf16().chain([0]);
        [quote].into_iter().chain(wide.iter().copied()).chain([quote]).chain(tail).collect()
    };
    let application: Vec<u16> = wide.iter().copied().chain([0]).collect();
    let mut line = quoted(" --for-request");
    // SAFETY: the strings end in 0 and live through the call, the structures are zeroed (no standard handle) and
    // sized, and the two handles returned are closed
    unsafe {
        let mut si: STARTUPINFOW = std::mem::zeroed();
        si.cb = size_of::<STARTUPINFOW>() as u32;
        si.dwFlags = STARTF_USESTDHANDLES;
        let mut pi: PROCESS_INFORMATION = std::mem::zeroed();
        let ok = CreateProcessW(
            application.as_ptr(),
            line.as_mut_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            0,
            DETACHED_PROCESS,
            std::ptr::null(),
            std::ptr::null(),
            &si,
            &mut pi,
        );
        if ok == 0 {
            return Err(std::io::Error::last_os_error());
        }
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
    }
    Ok(())
}

#[cfg(not(windows))]
pub fn start_window(exe: &std::path::Path) -> std::io::Result<()> {
    use std::os::unix::process::CommandExt;
    use std::process::Stdio;
    let mut cmd = std::process::Command::new(exe);
    cmd.arg("--for-request").process_group(0);
    cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    cmd.spawn().map(drop)
}

/// The folder (or file) in the system's file manager.
pub fn open_in_explorer(path: &str) {
    #[cfg(windows)]
    let opener = "explorer";
    #[cfg(target_os = "macos")]
    let opener = "open";
    #[cfg(all(unix, not(target_os = "macos")))]
    let opener = "xdg-open";
    let _ = std::process::Command::new(opener).arg(path).spawn();
}
