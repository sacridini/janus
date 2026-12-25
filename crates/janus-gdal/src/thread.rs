//! Janus' threads: `std::thread`'s `spawn`, `Builder` and `scope`, and rayon's pools, whose threads give back what
//! GDAL keeps for each thread before they end.
//!
//! GDAL frees it by itself when a thread ends, but on Windows it does so in its DllMain, under the lock of the
//! system's loader. Among what it frees are the thread's connections (/vsicurl/, /vsiaz/, /vsis3/), and libcurl
//! (8.24 does, 8.17 does not) waits there for a thread of its own to end, which needs the same lock: from then on no
//! thread of the process starts or ends. Every read, every window that waits for one and the exit itself hang. Freed
//! by the thread itself, before it ends, nothing waits under the lock.
//!
//! Only on Windows: elsewhere GDAL frees it in the destructor of a pthread key, under no lock, and a call of
//! CPLCleanupTLS before anything used GDAL would take the key 0, not created yet, for its own (on macOS it is the
//! system's: SIGBUS).
//!
//! So every thread that may use GDAL is made here; `clippy.toml` refuses the others.

use std::sync::OnceLock;
use std::thread::{JoinHandle, ScopedJoinHandle};

#[cfg(windows)]
unsafe extern "C" {
    fn CPLCleanupTLS();
}

/// What closes the files a thread keeps open (janus-cube's readers).
static FILES: OnceLock<fn()> = OnceLock::new();

/// Has `close` called at the end of each thread, before GDAL's own cleanup.
pub fn close_files_with(close: fn()) {
    let _ = FILES.set(close);
}

/// Frees what the current thread keeps: its files, then GDAL's (connections, thread-local options, last error), which
/// GDAL frees by itself, right after, where it is not Windows.
pub fn end() {
    if let Some(close) = FILES.get() {
        close();
    }
    // SAFETY: no GDAL call is under way on this thread; a later one makes its own again
    #[cfg(windows)]
    unsafe {
        CPLCleanupTLS()
    };
}

/// `end` when it goes out of scope, a panic included.
struct End;

impl Drop for End {
    fn drop(&mut self) {
        end();
    }
}

fn ending<T>(f: impl FnOnce() -> T) -> impl FnOnce() -> T {
    // `f`, with all it holds, is gone before `_end`
    move || {
        let _end = End;
        f()
    }
}

/// `std::thread::spawn`.
#[allow(clippy::disallowed_methods)]
pub fn spawn<F, T>(f: F) -> JoinHandle<T>
where
    F: FnOnce() -> T + Send + 'static,
    T: Send + 'static,
{
    std::thread::spawn(ending(f))
}

/// `std::thread::Builder`.
#[derive(Debug)]
pub struct Builder(std::thread::Builder);

impl Builder {
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Builder(std::thread::Builder::new())
    }

    pub fn name(self, name: String) -> Self {
        Builder(self.0.name(name))
    }

    pub fn stack_size(self, size: usize) -> Self {
        Builder(self.0.stack_size(size))
    }

    #[allow(clippy::disallowed_methods)]
    pub fn spawn<F, T>(self, f: F) -> std::io::Result<JoinHandle<T>>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        self.0.spawn(ending(f))
    }
}

/// `std::thread::Scope`.
#[derive(Clone, Copy, Debug)]
pub struct Scope<'scope, 'env: 'scope>(&'scope std::thread::Scope<'scope, 'env>);

impl<'scope> Scope<'scope, '_> {
    pub fn spawn<F, T>(self, f: F) -> ScopedJoinHandle<'scope, T>
    where
        F: FnOnce() -> T + Send + 'scope,
        T: Send + 'scope,
    {
        self.0.spawn(ending(f))
    }
}

/// `std::thread::scope`.
#[allow(clippy::disallowed_methods)]
pub fn scope<'env, F, T>(f: F) -> T
where
    F: for<'scope> FnOnce(Scope<'scope, 'env>) -> T,
{
    std::thread::scope(|s| f(Scope(s)))
}

/// `rayon::ThreadPoolBuilder::new()`: a pool's threads end when it is dropped.
#[allow(clippy::disallowed_methods)]
pub fn pool() -> rayon::ThreadPoolBuilder {
    rayon::ThreadPoolBuilder::new().exit_handler(|_| end())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static CLOSED: AtomicUsize = AtomicUsize::new(0);

    /// Every way of making a thread closes its files once, at its end, a panic's too, with what it moved in gone.
    #[test]
    fn each_thread_ends_clean() {
        struct Held(std::sync::Arc<AtomicUsize>);
        impl Drop for Held {
            fn drop(&mut self) {
                self.0.store(CLOSED.load(Ordering::SeqCst), Ordering::SeqCst);
            }
        }
        close_files_with(|| {
            CLOSED.fetch_add(1, Ordering::SeqCst);
        });
        let n = || CLOSED.load(Ordering::SeqCst);
        let when = std::sync::Arc::new(AtomicUsize::new(99));
        let held = Held(when.clone());
        assert_eq!(spawn(move || held.0.load(Ordering::SeqCst)).join().unwrap(), 99);
        assert_eq!((n(), when.load(Ordering::SeqCst)), (1, 0), "what the closure held goes first");
        assert_eq!(Builder::new().name("t".into()).spawn(|| 7).unwrap().join().unwrap(), 7);
        assert_eq!(n(), 2);
        let sum: i32 = scope(|s| {
            (0..3).map(|i| s.spawn(move || i)).collect::<Vec<_>>().into_iter().map(|h| h.join().unwrap()).sum()
        });
        assert_eq!((sum, n()), (3, 5));
        assert!(spawn(|| panic!("on purpose")).join().is_err());
        assert_eq!(n(), 6);
        let p = pool().num_threads(2).build().unwrap();
        assert_eq!(p.install(|| 1), 1);
        drop(p);
        let t = std::time::Instant::now();
        while n() < 8 && t.elapsed().as_secs() < 10 {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(n(), 8);
    }
}
