//! Parallel file hashing for the duplicate finder.
//!
//! [`hash_file`] computes the `blake2b(digest_length=16)` hex digest of a
//! file exactly like the Python duplicate finder: with `prefix_only` it
//! reads the first [`PARTIAL_SIZE`] bytes (fewer if the file is
//! shorter), without it it reads the whole file in [`CHUNK_SIZE`] chunks.
//!
//! [`hash_paths`] runs those hashes for a list of files on a bounded pool
//! of worker threads.  Every worker takes the next free index from a
//! shared counter, so the outcomes come back aligned with the input
//! paths (no reordering, no work-stealing bookkeeping).  A worker checks
//! the stop probe before starting each file; the results are published
//! under one lock, which also counts the kept files and fires the
//! progress callback at the exact counts [`PROGRESS_INTERVAL`],
//! 2 * it, ..., and the total.
//!
//! Cancellation is deterministic: the worker whose publication observes
//! a set stop flag (its own progress emission or an external set) keeps
//! its result — exactly the file a serial run would still finish — and
//! marks the boundary; every result published after it is dropped and
//! reported as [`HashOutcome::Cancelled`], and no progress emission
//! fires past the boundary.  A cancelled run therefore counts exactly
//! the files hashed before the stop, and the cache written from the kept
//! results holds exactly those.
//!
//! This module is `unsafe`-free.

#![forbid(unsafe_code)]

use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::thread;

use blake2b_simd::Params;

/// Size of the prefix (bytes) hashed to rule most candidates out early
/// (`duplitree.dupes.PARTIAL_SIZE`).
pub const PARTIAL_SIZE: usize = 64 * 1024;

/// Chunk size (bytes) when hashing a whole file: the 1 MiB chunk size
/// the duplicate finder hashed with.
const CHUNK_SIZE: usize = 1024 * 1024;

/// Progress is fired at most once per this many hashed files
/// (`duplitree.dupes.PROGRESS_INTERVAL`).
pub const PROGRESS_INTERVAL: usize = 50;

/// Upper bound of the worker pool: prefix reads are seek-bound and whole
/// reads throughput-bound, so more than eight threads only adds lock
/// traffic.
pub const MAX_WORKERS: usize = 8;

/// One file's hashing outcome, aligned with the input path order.
#[derive(Debug)]
pub enum HashOutcome {
    /// `(hex digest, bytes read)` of the file (of its prefix).
    Ok { digest: String, read: u64 },
    /// OS error reported by the failed file operation.
    Error(io::Error),
    /// The stop flag was set before the file started (or its result was
    /// published after the cancelling emission); not hashed.
    Cancelled,
}

/// Stop probe: `true` once the stop event is set.  Called from the
/// worker threads. Probe failures abort the run like progress failures.
pub type StopProbe = Arc<dyn Fn() -> pyo3::PyResult<bool> + Send + Sync>;

/// `(done, total)` progress sink, fired under the publication gate; an
/// `Err` is a callback that raised (the run aborts with it after the
/// partial results are returned).
pub type ProgressProbe =
    Arc<dyn Fn(usize, usize) -> Result<(), pyo3::PyErr> + Send + Sync>;

/// The `blake2b(digest_length=16)` hex digest of the file at `path`.
///
/// `prefix_only = true` hashes the first [`PARTIAL_SIZE`] bytes (fewer if
/// the file is shorter); `false` hashes the whole file in
/// [`CHUNK_SIZE`] chunks.  Returns the hex digest and the bytes read.
pub fn hash_file(path: &Path, prefix_only: bool) -> Result<(String, u64), io::Error> {
    let limit = if prefix_only { PARTIAL_SIZE as u64 } else { u64::MAX };
    let mut file = std::fs::File::open(path)?.take(limit);
    let mut hasher = Params::new().hash_length(16).to_state();
    let mut read = 0u64;
    let mut buf = vec![0u8; limit.min(CHUNK_SIZE as u64) as usize];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        read += n as u64;
    }
    Ok((hasher.finalize().to_hex().to_string(), read))
}

/// The hashing pool's publication gate: the kept-file count, the
/// cancellation mark, the first progress-callback error and the one
/// outcome per input path (kept under the gate lock, so no other thread
/// ever touches it concurrently).
struct Gate {
    /// Files kept (published at or before the cancellation boundary).
    done: usize,
    /// True once a publication observed a set stop flag: later
    /// publications are dropped and no progress emission fires after the
    /// boundary.
    cancelled: bool,
    /// The first raised progress callback, if any.
    error: Option<pyo3::PyErr>,
    /// One outcome per input path; an index keeps `Cancelled` iff its
    /// file never started or was published past the boundary.
    outcomes: Vec<HashOutcome>,
}

impl Gate {
    fn stopped(&mut self, stop: &StopProbe) -> bool {
        if !self.cancelled && self.error.is_none() {
            match stop() {
                Ok(set) => self.cancelled = set,
                Err(err) => self.error = Some(err),
            }
        }
        self.cancelled || self.error.is_some()
    }
}

/// Hash `paths` with `prefix_only` on a pool of at most `workers`
/// threads (clamped to `1..=min(len, [`MAX_WORKERS`])`).
///
/// Returns the per-path outcomes (aligned with `paths`) and the first
/// raised progress callback, if any.  The stop probe is checked before
/// each file starts and at each publication; see the module docs for the
/// deterministic cancellation boundary.
pub fn hash_paths(
    paths: &[PathBuf],
    prefix_only: bool,
    workers: usize,
    stop: &StopProbe,
    progress: Option<ProgressProbe>,
) -> (Vec<HashOutcome>, Option<pyo3::PyErr>) {
    let total = paths.len();
    if total == 0 {
        return (Vec::new(), None);
    }
    let next = Arc::new(AtomicUsize::new(0));
    let gate = Arc::new(Mutex::new(Gate {
        done: 0,
        cancelled: false,
        error: None,
        outcomes: (0..total).map(|_| HashOutcome::Cancelled).collect(),
    }));
    let n_workers = workers.clamp(1, total.min(MAX_WORKERS));
    thread::scope(|scope| {
        for _ in 0..n_workers {
            let next = Arc::clone(&next);
            let progress = progress.clone();
            let gate = Arc::clone(&gate);
            scope.spawn(move || {
                loop {
                    // Gate first, so a worker cannot start a file between
                    // the stop probe and the cancellation mark of the
                    // cancelling publication (or after a raised progress
                    // callback).
                    {
                        let mut gate = gate.lock().unwrap_or_else(|p| p.into_inner());
                        if gate.stopped(stop) {
                            return;
                        }
                    }
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    if idx >= total {
                        return;
                    }
                    let outcome = match hash_file(&paths[idx], prefix_only) {
                        Ok((digest, read)) => HashOutcome::Ok { digest, read },
                        Err(err) => HashOutcome::Error(err),
                    };
                    // Publish under the gate lock so the done count, the
                    // progress emission and the cancellation mark are one
                    // atomic step: exactly one worker fires each boundary,
                    // and the worker whose emission (or external set)
                    // raised the stop flag is the last result kept.
                    let mut gate = gate.lock().unwrap_or_else(|p| p.into_inner());
                    if gate.cancelled || gate.error.is_some() {
                        // The run is over (cancelled or the progress
                        // callback raised): this result is dropped and the
                        // slot keeps `Cancelled`.
                        return;
                    }
                    gate.done += 1;
                    gate.outcomes[idx] = outcome;
                    let fire = gate.done % PROGRESS_INTERVAL == 0 || gate.done == total;
                    if fire {
                        if let Some(cb) = &progress {
                            if let Err(err) = cb(gate.done, total) {
                                if gate.error.is_none() {
                                    gate.error = Some(err);
                                }
                                return;
                            }
                        }
                    }
                    if gate.stopped(stop) {
                        return;
                    }
                }
            });
        }
    });
    let mut gate = gate.lock().unwrap_or_else(|p| p.into_inner());
    let error = gate.error.take();
    (std::mem::take(&mut gate.outcomes), error)
}

// ---------------------------------------------------------------------------
// unit tests (temp-file fixtures, no GIL)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// The fixture digests, computed with Python's
    /// `hashlib.blake2b(data, digest_size=16)` (the duplicate finder's
    /// exact construction).
    const EMPTY: &str = "cae66941d9efbd404e4d88758ea67670";
    const SMALL: &str = "e9a804b2e527fd3601d2ffc0bb023cd6";
    const PREFIX_64K: &str = "8ef62b2ef978c44a1533541be2eac1af";
    const BIG_WHOLE: &str = "13a7eb8c4d158ca97d04a2e568b4c9e4";

    /// The duplicate finder's 64 KiB test prefix: `bytes(range(256)) * 256`.
    fn prefix_64k() -> Vec<u8> {
        let mut v = Vec::with_capacity(PARTIAL_SIZE);
        for i in 0..(PARTIAL_SIZE / 256) {
            v.extend((0..256).map(|b| (i * 256 + b) as u8));
        }
        v
    }

    fn big_file() -> Vec<u8> {
        let mut v = prefix_64k();
        v.extend(std::iter::repeat(b'A').take(1024 * 1024 + 12345));
        v
    }

    fn fixture_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "duplitree-rust-hash-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// N files of known content under `dir`, returning their paths in
    /// creation order.
    fn write_files(dir: &Path, n: usize, size: usize) -> Vec<PathBuf> {
        (0..n)
            .map(|i| {
                let path = dir.join(format!("f{i:03}.bin"));
                std::fs::write(&path, vec![b'a' + (i % 26) as u8; size]).unwrap();
                path
            })
            .collect()
    }

    fn probe(flag: &Arc<std::sync::atomic::AtomicBool>) -> StopProbe {
        let flag = Arc::clone(flag);
        Arc::new(move || Ok(flag.load(Ordering::SeqCst)))
    }

    #[test]
    fn empty_file_digest_matches_python() {
        let dir = fixture_dir("empty");
        let path = dir.join("empty.bin");
        std::fs::write(&path, b"").unwrap();
        let (digest, read) = hash_file(&path, false).unwrap();
        assert_eq!(digest, EMPTY);
        assert_eq!(read, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn file_below_prefix_hashes_once_and_matches_python() {
        let dir = fixture_dir("small");
        let path = dir.join("small.txt");
        std::fs::write(&path, b"hello world").unwrap();
        let (digest, read) = hash_file(&path, false).unwrap();
        assert_eq!(digest, SMALL);
        assert_eq!(read, 11);
        // The prefix of a short file is the file itself.
        let (p_digest, p_read) = hash_file(&path, true).unwrap();
        assert_eq!((p_digest, p_read), (SMALL.to_string(), 11));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn file_exactly_at_prefix_matches_python() {
        let dir = fixture_dir("exact");
        let path = dir.join("exact.bin");
        std::fs::write(&path, prefix_64k()).unwrap();
        let (digest, read) = hash_file(&path, false).unwrap();
        assert_eq!(digest, PREFIX_64K);
        assert_eq!(read, PARTIAL_SIZE as u64);
        // Prefix and whole hash coincide at the prefix boundary.
        let (p_digest, p_read) = hash_file(&path, true).unwrap();
        assert_eq!((p_digest, p_read), (PREFIX_64K.to_string(), PARTIAL_SIZE as u64));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn file_above_one_mib_whole_and_prefix_match_python() {
        let dir = fixture_dir("big");
        let path = dir.join("big.bin");
        let data = big_file();
        std::fs::write(&path, &data).unwrap();
        let (digest, read) = hash_file(&path, false).unwrap();
        assert_eq!(digest, BIG_WHOLE);
        assert_eq!(read, data.len() as u64);
        let (p_digest, p_read) = hash_file(&path, true).unwrap();
        assert_eq!((p_digest, p_read), (PREFIX_64K.to_string(), PARTIAL_SIZE as u64));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unreadable_path_reports_the_os_error() {
        let dir = fixture_dir("missing");
        let path = dir.join("absent.bin");
        let err = hash_file(&path, false).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pool_returns_every_digest_aligned_with_the_input_order() {
        let dir = fixture_dir("pool");
        let paths = write_files(&dir, 23, 1000);
        let flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (outcomes, err) = hash_paths(&paths, false, 4, &probe(&flag), None);
        assert!(err.is_none());
        assert_eq!(outcomes.len(), paths.len());
        for (path, outcome) in paths.iter().zip(outcomes) {
            match outcome {
                HashOutcome::Ok { digest, read } => {
                    assert_eq!(read, 1000, "{path:?}");
                    let (want, _) = hash_file(path, false).unwrap();
                    assert_eq!(digest, want, "{path:?}");
                }
                other => panic!("{path:?}: {other:?}"),
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unreadable_file_is_an_error_and_the_others_still_hash() {
        let dir = fixture_dir("error");
        let paths = write_files(&dir, 5, 50);
        let missing = dir.join("missing.bin");
        let all = std::iter::once(missing).chain(paths).collect::<Vec<_>>();
        let flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (outcomes, _) = hash_paths(&all, false, 2, &probe(&flag), None);
        match &outcomes[0] {
            HashOutcome::Error(err) => assert_eq!(err.kind(), io::ErrorKind::NotFound),
            other => panic!("expected the missing file to error, got {other:?}"),
        }
        assert!(outcomes[1..].iter().all(|o| matches!(o, HashOutcome::Ok { .. })));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn preset_stop_cancels_every_file() {
        let dir = fixture_dir("preset");
        let paths = write_files(&dir, 10, 100);
        let flag = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let (outcomes, _) = hash_paths(&paths, false, 4, &probe(&flag), None);
        assert!(outcomes.iter().all(|o| matches!(o, HashOutcome::Cancelled)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn progress_stop_keeps_exactly_the_files_before_the_boundary() {
        // 100 files, a progress callback that sets the stop flag once 50
        // files are done: exactly 50 kept results, 50 cancelled, progress
        // fired at 50 (and never after the boundary).
        let dir = fixture_dir("midstop");
        let paths = write_files(&dir, 100, 200);
        let flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let marks: Arc<Mutex<Vec<usize>>> = Arc::new(Mutex::new(Vec::new()));
        let marks_cb = Arc::clone(&marks);
        let flag_cb = Arc::clone(&flag);
        let progress: ProgressProbe = Arc::new(move |done, _total| {
            marks_cb.lock().unwrap().push(done);
            if done >= 50 {
                flag_cb.store(true, Ordering::SeqCst);
            }
            Ok(())
        });
        let (outcomes, err) = hash_paths(&paths, false, 4, &probe(&flag), Some(progress));
        assert!(err.is_none());
        let kept = outcomes
            .iter()
            .filter(|o| matches!(o, HashOutcome::Ok { .. }))
            .count();
        assert_eq!(kept, 50, "exactly the files hashed before the stop");
        assert_eq!(
            outcomes
                .iter()
                .filter(|o| matches!(o, HashOutcome::Cancelled))
                .count(),
            50
        );
        assert_eq!(
            *marks.lock().unwrap(),
            vec![50],
            "no emission past the boundary"
        );
        // Every kept digest is the right one (alignment with the input
        // order held under the parallel pool).
        for (path, outcome) in paths.iter().zip(&outcomes) {
            if let HashOutcome::Ok { digest, read } = outcome {
                assert_eq!(*read, 200);
                let (want, _) = hash_file(path, false).unwrap();
                assert_eq!(*digest, want);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_raising_progress_callback_aborts_but_returns_the_partial_results() {
        let dir = fixture_dir("raise");
        let paths = write_files(&dir, 100, 100);
        let flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let progress: ProgressProbe = Arc::new(|_, _| {
            Err(pyo3::PyErr::new::<pyo3::exceptions::PyRuntimeError, _>("boom"))
        });
        let (outcomes, err) = hash_paths(&paths, false, 4, &probe(&flag), Some(progress));
        // The first boundary (50) raises: the error is returned ...
        assert!(err.is_some(), "the raised callback must be returned");
        // ... with exactly the files published up to the boundary; every
        // later slot stays `Cancelled` (no publish past the raise).
        let kept = outcomes
            .iter()
            .filter(|o| matches!(o, HashOutcome::Ok { .. }))
            .count();
        assert_eq!(kept, 50, "nothing published past the raised emission");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
