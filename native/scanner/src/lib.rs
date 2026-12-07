//! The `_duplitree_scan` native scanner module: the native Windows
//! filesystem walker and the immutable arena it produces, plus the
//! parallel duplicate-file hashing the finder runs on a worker pool.
//!
//! All Win32 FFI is confined to `winfs.rs`; `walk.rs` and `hash.rs` are
//! `unsafe`-free; this file only wires them to Python (GIL handling
//! included).

use std::os::windows::ffi::OsStringExt;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyString};

mod hash;
mod walk;
mod winfs;
mod writer;

use hash::{hash_paths, HashOutcome, StopProbe};
use walk::{walk as walk_tree, WalkError, WalkHooks, WalkRoot};
use winfs::Win32Enumerator;
use writer::{write_snapshot, PhaseTimings, ProgressFn, StopFn, WriteError};

create_exception!(
    _duplitree_scan,
    NativeScanCancelled,
    PyException,
    "Raised from walk_native or write_native when the stop event is set \
     before or during the operation."
);

/// Build info of the native scanner (version, architecture, SQLite).
#[pyfunction]
fn build_info() -> PyResult<(String, String, String)> {
    Ok((
        env!("CARGO_PKG_VERSION").to_string(),
        std::env::consts::ARCH.to_string(),
        rusqlite::version().to_string(),
    ))
}

/// The immutable result of a native walk (see `walk::ScanArena` for the
/// layout): `len` is the entry count including the root.
#[pyclass(frozen)]
pub struct NativeScanResult {
    pub(crate) arena: Arc<walk::ScanArena>,
}

#[pymethods]
impl NativeScanResult {
    fn __len__(&self) -> usize {
        self.arena.entries.len()
    }

    /// Number of recorded scan errors.
    fn error_count(&self) -> usize {
        self.arena.errors.len()
    }

    /// Absolute path of the scan root, as preflighted by the caller.
    fn root_abs(&self, py: Python<'_>) -> PyResult<Py<PyString>> {
        u16_to_pystring(py, &self.arena.root_abs)
    }

    /// Display name of the root entry.
    fn root_name(&self, py: Python<'_>) -> PyResult<Py<PyString>> {
        u16_to_pystring(py, &self.arena.root_name)
    }

    /// The scan errors as `(rel_path, message)` pairs; the relative
    /// paths are Python `str` objects (unpaired surrogates, if any,
    /// are preserved via `surrogatepass`).
    fn errors(&self, py: Python<'_>) -> PyResult<Vec<(Py<PyString>, String)>> {
        Ok(self
            .arena
            .errors
            .iter()
            .map(|(p, m)| Ok((u16_to_pystring(py, p)?, m.clone())))
            .collect::<PyResult<Vec<_>>>()?)
    }

    /// `(ids, parents, is_dirs, sizes, mtimes, rel_paths)` for the entry
    /// slice `start..min(start + count, len)` (1-based ids; the root's
    /// parent is -1).  Empty tuples when `start >= len`; an oversized
    /// `count` (e.g. `sys.maxsize`) simply yields the remaining entries
    /// (it can never overflow).
    fn export_chunk(
        &self,
        py: Python<'_>,
        start: usize,
        count: usize,
    ) -> PyResult<(Vec<i64>, Vec<i64>, Vec<i8>, Vec<i64>, Vec<f64>, Vec<Py<PyString>>)>
    {
        let len = self.arena.entries.len();
        if start >= len {
            return Ok((
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            ));
        }
        let end = start.saturating_add(count).min(len);
        let mut ids = Vec::with_capacity(end - start);
        let mut parents = Vec::with_capacity(end - start);
        let mut is_dirs = Vec::with_capacity(end - start);
        let mut sizes = Vec::with_capacity(end - start);
        let mut mtimes = Vec::with_capacity(end - start);
        let mut rel_paths = Vec::with_capacity(end - start);
        for idx in start..end {
            let e = &self.arena.entries[idx];
            ids.push((idx + 1) as i64);
            parents.push(e.parent.map(|p| (p + 1) as i64).unwrap_or(-1));
            is_dirs.push(i8::from(e.is_dir));
            sizes.push(e.size);
            mtimes.push(e.mtime);
            rel_paths.push(u16_to_pystring(py, self.arena.rel_u16(idx))?);
        }
        Ok((ids, parents, is_dirs, sizes, mtimes, rel_paths))
    }

    /// `(id, rel_path, parent_id, name, is_dir, size, mtime)` for every
    /// entry (the root keeps the name the walk gave it); for the Python
    /// parity tests.
    fn entries_for_test(
        &self,
        py: Python<'_>,
    ) -> PyResult<Vec<(i64, Py<PyString>, Option<i64>, Py<PyString>, i8, i64, f64)>> {
        Ok((0..self.arena.entries.len())
            .map(|idx| {
                let e = &self.arena.entries[idx];
                let rel_u = self.arena.rel_u16(idx);
                let rel = u16_to_pystring(py, rel_u)?;
                let name = if rel_u.is_empty() {
                    u16_to_pystring(py, &self.arena.root_name)?
                } else {
                    u16_to_pystring(py, self.arena.name_u16(idx))?
                };
                Ok((
                    (idx + 1) as i64,
                    rel,
                    e.parent.map(|p| (p + 1) as i64),
                    name,
                    i8::from(e.is_dir),
                    e.size,
                    e.mtime,
                ))
            })
            .collect::<PyResult<Vec<_>>>()?)
    }
}

/// Walk `root_abs` natively (Win32 FindFirstFile enumeration) into the
/// immutable arena behind a `NativeScanResult`.
///
/// `root_abs`, `root_name` and `root_mtime` are preflighted in Python
/// (`os.path.abspath`, `os.path.basename`, `os.lstat(root).st_mtime`).
/// The GIL is released for the whole walk; the coordinator polls
/// `stop_event` (anything with `.is_set()`) and fires `progress_cb(n,
/// rel_path)` at the exact entry counts 200, 400, ... (the root counts
/// as entry 1).  A set stop event raises `NativeScanCancelled`; a
/// callback raising re-raises that Python exception.
#[pyfunction]
#[pyo3(signature = (root_abs, root_name, root_mtime, workers=1, stop_event=None, progress_cb=None))]
fn walk_native(
    py: Python<'_>,
    root_abs: &Bound<'_, PyString>,
    root_name: &Bound<'_, PyString>,
    root_mtime: f64,
    workers: usize,
    stop_event: Option<Py<PyAny>>,
    progress_cb: Option<Py<PyAny>>,
) -> PyResult<NativeScanResult> {
    // An embedded NUL would make Win32 truncate every query path at
    // the NUL (and the walk would re-enumerate the same prefix
    // endlessly): reject the root before any enumeration starts.
    let root_abs_u16 = pystring_to_u16(root_abs)?;
    if root_abs_u16.contains(&0) {
        return Err(PyValueError::new_err(
            "root_abs contains embedded NUL",
        ));
    }
    let root_name_u16 = pystring_to_u16(root_name)?;
    if root_name_u16.contains(&0) {
        return Err(PyValueError::new_err(
            "root_name contains embedded NUL",
        ));
    }
    let root = WalkRoot {
        root_abs: root_abs_u16,
        root_name: root_name_u16,
        root_mtime,
    };
    let workers = workers.max(1);
    let enumerator = Win32Enumerator;
    // The GIL is released for the whole walk.  The coordinator (this
    // thread) may briefly re-acquire it to poll the stop event, fire a
    // progress mark or casefold a batch of paths; the worker threads
    // only run the enumerator and never touch Python.
    let result = py.detach(move || {
        let cancel = AtomicBool::new(false);
        let mut hooks = WalkHooks {
            stop: Box::new(move || poll_stop(&stop_event).map_err(WalkError::PythonError)),
            progress: progress_cb
                .map(|cb| {
                    let f: Box<dyn FnMut(usize, &[u16]) -> Result<(), WalkError> + Sync> =
                        Box::new(move |n: usize, rel: &[u16]| {
                            call_progress(&cb, n, rel).map_err(WalkError::PythonError)
                        });
                    f
                }),
            casefold_batch: Box::new(|paths: &[&[u16]]| {
                casefold_batch_python(paths).map_err(WalkError::PythonError)
            }),
        };
        walk_tree(&enumerator, &root, workers, &cancel, &mut hooks)
    });
    match result {
        Ok(arena) => Ok(NativeScanResult { arena }),
        Err(WalkError::Cancelled) => Err(NativeScanCancelled::new_err(
            "scan stopped before completion",
        )),
        Err(WalkError::WorkerFailed(msg)) => Err(PyRuntimeError::new_err(msg)),
        Err(WalkError::PythonError(err)) => Err(err),
    }
}

/// Hash `paths` (absolute, in input order) with `blake2b(digest_length=16)`:
/// `prefix_only = true` reads the first 64 KiB of each file, `false` reads
/// the whole file in 1 MiB chunks.
/// The GIL is released for the whole run; it is re-acquired only to poll
/// `stop_event` (anything with `.is_set()`) before each file starts and at
/// each publication, and to fire `progress_cb(done, total)` at the exact
/// counts 50, 100, ... and the total.  A set stop event cancels between
/// files: the files hashed before the stop keep their results, the rest
/// come back as `(None, 0, None)`, and no emission fires past the
/// boundary.  Unreadable files come back as `(None, 0, message)` with the
/// same filename and errno message that Python's file open reports.
/// Returns `(rows, raised)` where `rows` holds one
/// `(digest, bytes_read, error)` tuple per input path and `raised` is the
/// first exception from a progress callback or stop probe (or `None`).
#[pyfunction]
#[pyo3(signature = (paths, prefix_only, workers, stop_event=None, progress_cb=None))]
fn hash_files(
    py: Python<'_>,
    paths: Vec<Bound<'_, PyString>>,
    prefix_only: bool,
    workers: usize,
    stop_event: Option<Py<PyAny>>,
    progress_cb: Option<Py<PyAny>>,
) -> PyResult<(Vec<(Option<String>, u64, Option<String>)>, Option<PyErr>)> {
    let file_paths: Vec<PathBuf> = paths
        .iter()
        .map(pystring_to_u16)
        .collect::<PyResult<Vec<_>>>()?
        .into_iter()
        .map(|units| PathBuf::from(std::ffi::OsString::from_wide(&units)))
        .collect();
    let stop_probe: StopProbe = Arc::new(move || poll_stop(&stop_event));
    let progress = progress_cb.map(|cb| {
        let f: hash::ProgressProbe = Arc::new(move |done, total| {
            Python::attach(|py| -> PyResult<()> {
                let _ = cb.bind(py).call1((done, total))?;
                Ok(())
            })
        });
        f
    });
    // The GIL is released for the whole run; the pool may briefly
    // re-acquire it for the shared probes only (the stop poll and the
    // progress emission), exactly like the walk and the writer.
    let (outcomes, raised) = py.detach(move || {
        hash_paths(&file_paths, prefix_only, workers, &stop_probe, progress)
    });
    let mut rows = Vec::with_capacity(outcomes.len());
    for (outcome, path) in outcomes.into_iter().zip(paths) {
        rows.push(match outcome {
            HashOutcome::Ok { digest, read } => (Some(digest), read, None),
            HashOutcome::Error(err) => {
                let os_error = py.get_type::<pyo3::exceptions::PyOSError>();
                let message = if let Some(code) = err.raw_os_error() {
                    let errno = os_error.call1((0, "", &path, code))?.getattr("errno")?;
                    let detail = py.import("os")?.call_method1("strerror", (&errno,))?;
                    os_error.call1((errno, detail, path))?.str()?.to_string()
                } else {
                    err.to_string()
                };
                (None, 0, Some(message))
            }
            HashOutcome::Cancelled => (None, 0, None),
        });
    }
    Ok((rows, raised))
}

/// Poll the Python stop event (anything with `.is_set()`); re-acquires
/// the GIL briefly.
fn poll_stop(stop_event: &Option<Py<PyAny>>) -> PyResult<bool> {
    let Some(ev) = stop_event else {
        return Ok(false);
    };
    Python::attach(|py| -> PyResult<bool> {
        let is_set = ev.bind(py).getattr("is_set")?;
        Ok(is_set.call0()?.is_truthy()?)
    })
}

/// Convert UTF-16 code units to a Python `str` with zero lossy
/// replacement: the fast path decodes to a Rust `String` (valid when all
/// surrogates are paired), the fallback round-trips through UTF-16-LE
/// with `surrogatepass` so unpaired surrogates survive into the Python
/// string.
fn u16_to_pystring(py: Python<'_>, units: &[u16]) -> PyResult<Py<PyString>> {
    if let Ok(s) = String::from_utf16(units) {
        return Ok(PyString::new(py, &s).into());
    }
    let le: Vec<u8> = units.iter().flat_map(|u| u.to_le_bytes()).collect();
    let text = PyBytes::new(py, &le)
        .call_method1("decode", ("utf-16-le", "surrogatepass"))?
        .cast_into::<PyString>()?;
    Ok(text.into())
}

/// UTF-16 code units of a Python `str` with zero lossy replacement: the
/// fast path reads the string as a Rust `str` (no unpaired surrogates)
/// and encodes it; the fallback uses `("utf-16-le", "surrogatepass")`.
fn pystring_to_u16(s: &Bound<'_, PyString>) -> PyResult<Vec<u16>> {
    if let Ok(text) = s.to_str() {
        return Ok(text.encode_utf16().collect());
    }
    let bytes = s
        .call_method1("encode", ("utf-16-le", "surrogatepass"))?
        .cast_into::<PyBytes>()?;
    let bytes = bytes.as_bytes().to_vec();
    if bytes.len() % 2 != 0 {
        return Err(PyValueError::new_err(
            "root path is an odd-length UTF-16 byte sequence",
        ));
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect())
}

/// Fire the Python progress callback with `(n, rel_path)`; the UTF-16
/// relative path is converted to `str` inside the GIL window (the
/// conversion is lossless for unpaired surrogates).
fn call_progress(cb: &Py<PyAny>, n: usize, rel: &[u16]) -> PyResult<()> {
    Python::attach(|py| -> PyResult<()> {
        let rel = u16_to_pystring(py, rel)?;
        cb.bind(py).call1((n, rel))?;
        Ok(())
    })
}

/// `str.casefold` (code points) of each UTF-16 relative path, one
/// `casefold` call per path under the GIL.  The folded string is read
/// back as UTF-16-LE code units (`surrogatepass`), so unpaired
/// surrogates — which `casefold` passes through untouched — keep their
/// own code-unit values in the sort keys.
fn casefold_batch_python(paths: &[&[u16]]) -> PyResult<Vec<Vec<u32>>> {
    Python::attach(|py| -> PyResult<Vec<Vec<u32>>> {
        let mut out = Vec::with_capacity(paths.len());
        for path in paths {
            let text = u16_to_pystring(py, path)?;
            let folded = text
                .bind(py)
                .call_method1("casefold", ())?
                .call_method1("encode", ("utf-16-le", "surrogatepass"))?
                .cast_into::<PyBytes>()?;
            let bytes = folded.as_bytes();
            let units: Vec<u16> = bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            out.push(winfs::utf16_codepoints(&units));
        }
        Ok(out)
    })
}

/// Write the complete scan snapshot of `result` (as produced by
/// [`walk_native`]) to the SQLite database at `db_path` in one
/// transaction: the `schema_tables` statements reset the snapshot
/// tables (any other objects of an existing database survive), the
/// entries and the scan errors are inserted, the folder stats are
/// aggregated bottom-up, the `schema_indexes` run and the scan
/// metadata is stored, all inside one `BEGIN ... COMMIT`.
///
/// The GIL is released for the whole write; it is re-acquired only to
/// poll `stop_event` (anything with `.is_set()`), to fire
/// `phase_progress(phase, frac, detail)` (the `detail` of the final
/// emission carries the phase timings), to set the `committed` slot
/// (`committed[0] = True` once the `COMMIT` ran, before any further
/// callback) and to run `before_commit_hook()`.  A set stop event
/// before the commit raises `NativeScanCancelled` and rolls the whole
/// rescan back (the previous snapshot stays intact); a callback raising
/// after the commit keeps the new snapshot live and re-raises that
/// exception.
///
/// Paths and names with unpaired surrogates cannot be stored in SQLite
/// (and are never replaced lossily by U+FFFD): the write aborts with a
/// `ValueError` and a clean rollback before the commit.  The
/// `fail_after_inserts` and `before_commit_hook` parameters are test
/// hooks.
///
/// Returns the per-phase wall times in seconds:
/// `walk, insert, stats, index, commit, close`.
#[pyfunction]
#[pyo3(signature = (
    result,
    db_path,
    schema_tables,
    schema_indexes,
    walk_s = 0.0,
    stop_event = None,
    phase_progress = None,
    committed = None,
    fail_after_inserts = None,
    before_commit_hook = None,
))]
fn write_native(
    py: Python<'_>,
    result: Bound<'_, NativeScanResult>,
    db_path: &Bound<'_, PyString>,
    schema_tables: Vec<String>,
    schema_indexes: Vec<String>,
    walk_s: f64,
    stop_event: Option<Py<PyAny>>,
    phase_progress: Option<Py<PyAny>>,
    committed: Option<Py<PyAny>>,
    fail_after_inserts: Option<usize>,
    before_commit_hook: Option<Py<PyAny>>,
) -> PyResult<Py<PyAny>> {
    // The destination path may carry unpaired surrogates (like every
    // other filesystem path of this app): keep them as UTF-16 code
    // units and rebuild the OS path from them.
    let db_path_os = {
        let units = pystring_to_u16(db_path)?;
        std::path::absolute(std::ffi::OsString::from_wide(&units))?
    };
    let stop: StopFn = Arc::new(move || poll_stop(&stop_event).map_err(WriteError::PythonError));
    let progress: Option<ProgressFn> = phase_progress.map(|cb| {
        let f: ProgressFn = Arc::new(move |phase: &str, frac: f64, detail: Option<&PhaseTimings>| {
            call_phase_progress(&cb, phase, frac, detail).map_err(WriteError::PythonError)
        });
        f
    });
    let mark_committed: Option<Box<dyn Fn() -> Result<(), WriteError> + Send + Sync>> =
        committed.map(|slot| {
            let f: Box<dyn Fn() -> Result<(), WriteError> + Send + Sync> =
                Box::new(move || -> Result<(), WriteError> {
                    Python::attach(|py| -> PyResult<()> {
                        slot.bind(py).set_item(0, true)?;
                        Ok(())
                    })
                    .map_err(WriteError::PythonError)
                });
            f
        });
    let before_commit_hook: Option<Box<dyn Fn() -> Result<(), WriteError> + Send + Sync>> =
        before_commit_hook.map(|cb| {
            let f: Box<dyn Fn() -> Result<(), WriteError> + Send + Sync> =
                Box::new(move || -> Result<(), WriteError> {
                    Python::attach(|py| -> PyResult<()> {
                        let _ = cb.bind(py).call0()?;
                        Ok(())
                    })
                    .map_err(WriteError::PythonError)
                });
            f
        });
    // The pyclass value is read through the (immutable) class guard;
    // the arena is shared, so cloning it out of the guard is all the
    // writer thread needs.
    let guard = result.extract::<pyo3::PyClassGuard<'_, NativeScanResult>>()?;
    let arena = Arc::clone(&guard.arena);
    // The GIL is released for the whole write.  The writer may briefly
    // re-acquire it for the shared probes only (the stop poll and the
    // phase-progress emission, the latter also from SQLite's progress
    // handler, always on this same thread); the Python callbacks must
    // never hold a Rust lock while they run.
    let outcome = py.detach(move || {
        write_snapshot(
            &arena,
            &db_path_os,
            &schema_tables,
            &schema_indexes,
            walk_s,
            &stop,
            progress.as_ref(),
            mark_committed.as_deref(),
            fail_after_inserts,
            before_commit_hook.as_deref(),
        )
    });
    match outcome {
        Ok(outcome) => {
            use pyo3::types::PyDictMethods;
            let dict = pyo3::types::PyDict::new(py);
            dict.set_item("walk", outcome.phases.walk)?;
            dict.set_item("insert", outcome.phases.insert)?;
            dict.set_item("stats", outcome.phases.stats)?;
            dict.set_item("index", outcome.phases.index)?;
            dict.set_item("commit", outcome.phases.commit)?;
            dict.set_item("close", outcome.phases.close)?;
            Ok(dict.unbind().into())
        }
        Err(WriteError::Cancelled) => Err(NativeScanCancelled::new_err(
            "save stopped before completion",
        )),
        Err(WriteError::PythonError(e)) => Err(e),
        Err(WriteError::Io(e)) => Err(e.into()),
        Err(WriteError::Sqlite(e)) => Err(PyRuntimeError::new_err(format!(
            "SQLite write failed: {e}"
        ))),
        Err(WriteError::InvalidUtf8(msg)) => Err(PyValueError::new_err(msg)),
        Err(WriteError::Overflow(msg)) => Err(PyRuntimeError::new_err(msg)),
        Err(WriteError::InjectedFailure(msg)) => Err(PyRuntimeError::new_err(msg)),
    }
}

/// Fire the Python phase-progress callback with `(phase, frac,
/// detail)`; `detail` (the phase timings of the final emission) is
/// reported with the same five keys the Python writer uses.
fn call_phase_progress(
    cb: &Py<PyAny>,
    phase: &str,
    frac: f64,
    detail: Option<&PhaseTimings>,
) -> PyResult<()> {
    Python::attach(|py| -> PyResult<()> {
        use pyo3::types::PyDictMethods;
        let phase = PyString::new(py, phase);
        let detail: Option<Py<PyAny>> = match detail {
            // The same shape the Python writer reports: the five phase
            // timings wrapped in a "phases" key ("close" is never part
            // of the callback detail, only of the returned dict).
            Some(t) => {
                let phases = pyo3::types::PyDict::new(py);
                phases.set_item("walk", t.walk)?;
                phases.set_item("insert", t.insert)?;
                phases.set_item("stats", t.stats)?;
                phases.set_item("index", t.index)?;
                phases.set_item("commit", t.commit)?;
                let dict = pyo3::types::PyDict::new(py);
                dict.set_item("phases", phases)?;
                Some(dict.unbind().into())
            }
            None => None,
        };
        let _ = cb.bind(py).call1((phase, frac, detail))?;
        Ok(())
    })
}

#[pymodule]
fn _duplitree_scan(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(build_info, m)?)?;
    m.add_function(wrap_pyfunction!(walk_native, m)?)?;
    m.add_function(wrap_pyfunction!(write_native, m)?)?;
    m.add_function(wrap_pyfunction!(hash_files, m)?)?;
    m.add_class::<NativeScanResult>()?;
    m.add("NativeScanCancelled", m.py().get_type::<NativeScanCancelled>())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn sqlite_version_non_empty() {
        assert!(!rusqlite::version().is_empty());
    }
}
