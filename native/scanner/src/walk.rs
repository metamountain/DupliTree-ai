//! Breadth-first tree walk over a [`DirEnumerator`].
//!
//! This module is `unsafe`-free: all Win32 access lives behind the
//! [`DirEnumerator`] trait in `winfs.rs`, so the walk logic is unit-tested
//! with injected mock enumerators.  The walk mirrors the contract of the
//! Python scanner exactly:
//!
//! * one-based contiguous ids, parent before child, breadth-first (the
//!   root is entry 1 with `parent = None` and the empty relative path),
//! * links (symlinks and junctions, never other reparse points) are
//!   neither followed nor listed: they are recorded as
//!   `(rel_path, "skipped link")` in the errors, even when their name is
//!   excluded or the link is dangling (link classification happens before
//!   the skip-name check),
//! * `SKIP_DIRS` / `SKIP_FILES` are matched case-insensitively and
//!   type-sensitive: a directory named `desktop.ini` is not skipped, a
//!   file named `@eaDir` is not skipped,
//! * an unreadable directory keeps its entry and records the error on the
//!   directory's own relative path; a mid-listing failure discards the
//!   directory's partial items and records the error the same way,
//! * progress is reported at the exact entry counts 200, 400, ... (the
//!   root counts as entry 1), with the relative path of the entry that
//!   crossed the mark,
//! * with `workers > 1` the levels are walked by a fixed pool of worker
//!   threads: the workers only enumerate directories and classify
//!   entries, the coordinator owns the arena and assigns the ids of each
//!   level in the deterministic order (casefolded full path, then raw
//!   full path compared in code points), so the result is identical to
//!   the serial walk.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, TrySendError};
use std::sync::Arc;
use std::time::Duration;

use crate::winfs::{utf16_codepoints, DirEnumerator, RawDirItem};
#[cfg(test)]
use crate::winfs::{IO_REPARSE_TAG_MOUNT_POINT, IO_REPARSE_TAG_SYMLINK};

/// Entries are reported at most once per this many scanned entries.
const PROGRESS_INTERVAL: usize = 200;

/// Directory names that are never scanned (compared case-insensitively,
/// type-sensitive: only directories are matched against this list).
const SKIP_DIRS: &[&str] = &[
    ".synologyworkingdirectory",
    "@eadir",
    "#recycle",
    "$recycle.bin",
    "duplitree-bin",
    "duplikill-bin",
    ".duplitree-bin",
    ".duplitree-quarantine",
];

/// File names that are never scanned (compared case-insensitively,
/// type-sensitive: only files are matched against this list).
const SKIP_FILES: &[&str] = &["desktop.ini", "thumbs.db"];

/// Seconds a coordinator or worker waits on a channel before re-checking
/// the cancel flag (keeps a cancelled walk responsive on huge directories).
const CHANNEL_POLL: Duration = Duration::from_millis(100);

/// One accepted entry in the arena.  The entry's relative path is a slice
/// of [`ScanArena::path_u16`]: [`RawEntry::path_start`]..
/// `path_start + path_len`; the name starts `name_start` UTF-16 code
/// units after `path_start` (zero for root-level entries).
#[derive(Debug, Clone, Copy)]
pub struct RawEntry {
    /// Arena index of the parent entry; `None` for the root at index 0.
    pub parent: Option<usize>,
    /// Start index in `ScanArena::path_u16`.
    pub path_start: usize,
    /// Length of the relative path in UTF-16 code units.
    pub path_len: u32,
    /// Offset of the entry name within the relative path.
    pub name_start: u32,
    /// `0` for directories, the file size in bytes for files.
    pub size: i64,
    /// Unix seconds, the exact CPython `st_mtime` value.
    pub mtime: f64,
    pub is_dir: bool,
}

/// The immutable result of one walk: a single arena of entries whose
/// relative paths live in one growable UTF-16 buffer (surrogate-safe)
/// plus the scan errors.  Arena index 0 is the root entry (empty relative
/// path, `parent = None`, `is_dir = true`, `size = 0`).
#[derive(Debug)]
pub struct ScanArena {
    /// Absolute path of the scan root, as preflighted by the caller
    /// (UTF-16: unpaired surrogates, if any, are preserved).
    pub root_abs: Vec<u16>,
    /// Display name of the root entry (UTF-16).
    pub root_name: Vec<u16>,
    /// Single growable UTF-16 buffer holding every relative path.
    pub path_u16: Vec<u16>,
    /// Entries in id order (arena index = id - 1).
    pub entries: Vec<RawEntry>,
    /// `(rel_path_utf16, message)`; discovery order for the serial walk,
    /// sorted by path code points then message for the parallel walk.
    pub errors: Vec<(Vec<u16>, String)>,
}

impl ScanArena {
    /// The relative path of `entry_idx` in UTF-16 code units.
    pub fn rel_u16(&self, entry_idx: usize) -> &[u16] {
        let e = &self.entries[entry_idx];
        &self.path_u16[e.path_start..e.path_start + e.path_len as usize]
    }

    /// The entry name of `entry_idx` in UTF-16 code units.
    pub fn name_u16(&self, entry_idx: usize) -> &[u16] {
        let e = &self.entries[entry_idx];
        &self.path_u16[e.path_start + e.name_start as usize..e.path_start + e.path_len as usize]
    }

    /// Append one entry; returns its arena index.
    fn append_entry(
        &mut self,
        parent: Option<usize>,
        rel_u16: &[u16],
        name_start: u32,
        size: i64,
        mtime: f64,
        is_dir: bool,
    ) -> usize {
        let path_start = self.path_u16.len();
        self.path_u16.extend_from_slice(rel_u16);
        let idx = self.entries.len();
        self.entries.push(RawEntry {
            parent,
            path_start,
            path_len: rel_u16.len() as u32,
            name_start,
            size,
            mtime,
            is_dir,
        });
        idx
    }
}

/// Failure of a walk.
#[derive(Debug)]
pub enum WalkError {
    /// The stop flag was set before or during the walk.
    Cancelled,
    /// A parallel worker thread failed (panic or channel disconnect).
    WorkerFailed(String),
    /// A Python callback (stop poll, progress mark, casefold batch)
    /// raised.
    PythonError(pyo3::PyErr),
}

/// Python-facing hooks of the walk.  The `stop` and `progress` hooks may
/// briefly re-acquire the GIL (they run on the coordinator thread only);
/// worker threads never invoke them.  `casefold_batch` converts a batch of
/// non-ASCII relative paths (UTF-16) into `str.casefold` code-point
/// vectors; pure-ASCII paths are casefolded in Rust and never reach it.
pub struct WalkHooks {
    /// True once the Python stop event is set; an error (a Python
    /// exception raised by the poll) aborts the walk.
    pub stop: Box<dyn Fn() -> Result<bool, WalkError> + Send + Sync>,
    /// Progress mark hook: `(entries seen incl. root, rel path of the
    /// entry that crossed the mark)`.
    pub progress: Option<Box<dyn FnMut(usize, &[u16]) -> Result<(), WalkError> + Sync>>,
    /// Casefold a batch of non-ASCII relative paths (UTF-16).
    pub casefold_batch:
        Box<dyn FnMut(&[&[u16]]) -> Result<Vec<Vec<u32>>, WalkError> + Sync>,
}

/// Root of the walk, preflighted by the caller (absolute path, display
/// name and mtime from `os.lstat` in Python).  Both strings are UTF-16
/// code units so unpaired surrogates survive the walk (they cannot be
/// represented in a `String`).
#[derive(Debug, Clone)]
pub struct WalkRoot {
    pub root_abs: Vec<u16>,
    pub root_name: Vec<u16>,
    pub root_mtime: f64,
}

/// One directory of the frontier: its arena index, its relative path and
/// the absolute path handed to the enumerator.
#[derive(Debug, Clone)]
struct DirTask {
    arena_idx: usize,
    rel_u16: Vec<u16>,
    abs_u16: Vec<u16>,
}

/// One directory's classified listing, as produced by a worker.
struct DirBatch {
    task: DirTask,
    /// Accepted entries of the directory, in enumeration order:
    /// `(name, is_dir, size, mtime)`.
    entries: Vec<(Vec<u16>, bool, i64, f64)>,
    /// Errors recorded while listing this directory.
    errors: Vec<(Vec<u16>, String)>,
}

/// Whether a directory entry is scanned at all.
enum Verdict {
    /// Excluded by the skip-name rules (silently dropped).
    Dropped,
    /// A link: recorded as `(rel, "skipped link")`, never followed.
    Link,
    /// Scanned as an ordinary entry.
    Kept,
}

/// Classify one directory entry: links first (even when the name is
/// excluded or the target is missing), then the type-sensitive
/// case-insensitive skip-name check.
fn classify(item: &RawDirItem) -> Verdict {
    if item.is_link {
        return Verdict::Link;
    }
    if is_skipped_name(&item.name_utf16, item.is_dir) {
        return Verdict::Dropped;
    }
    Verdict::Kept
}

/// Case-insensitive match of a name against the skip lists (parity with
/// Python's `name.lower()`): pure-ASCII names take the zero-allocation
/// ASCII fast path; a name with non-ASCII code units falls back to
/// Unicode lowercasing (`char::to_lowercase`, e.g. the Kelvin sign
/// U+212A lowercases to `k`, so `des\u{212A}top.ini` is excluded like
/// `desktop.ini`).  The lists themselves are ASCII; unpaired surrogates
/// decode to U+FFFD and can never match them.
fn is_skipped_name(name_utf16: &[u16], is_dir: bool) -> bool {
    let set = if is_dir { SKIP_DIRS } else { SKIP_FILES };
    let ascii = name_utf16.iter().all(|&u| u < 0x80);
    if ascii {
        return set.iter().any(|s| {
            let b = s.as_bytes();
            b.len() == name_utf16.len()
                && b.iter()
                    .zip(name_utf16)
                    .all(|(&eb, &u)| eb == (u as u8).to_ascii_lowercase())
        });
    }
    let lowered: String = crate::winfs::utf16_to_string(name_utf16)
        .chars()
        .flat_map(|c| c.to_lowercase())
        .collect();
    set.iter().any(|s| *s == lowered)
}

/// `true` when every code unit of `units` is ASCII (fast-path casefold).
fn is_ascii(units: &[u16]) -> bool {
    units.iter().all(|&u| u < 0x80)
}

/// ASCII casefold of a pure-ASCII relative path, in code points.
fn ascii_casefold(units: &[u16]) -> Vec<u32> {
    units
        .iter()
        .map(|&u| (u as u8).to_ascii_lowercase() as u32)
        .collect()
}

/// Casefolded full-path keys of `rels`: pure-ASCII paths are lowercased
/// in Rust (zero Python calls); the other paths go through the injected
/// `casefold_batch` (Python `str.casefold`, code points).
fn casefold_keys(
    rels: &[Vec<u16>],
    casefold_batch: &mut dyn FnMut(&[&[u16]]) -> Result<Vec<Vec<u32>>, WalkError>,
) -> Result<Vec<Vec<u32>>, WalkError> {
    let slices: Vec<&[u16]> = rels.iter().map(|r| r.as_slice()).collect();
    let mut keys: Vec<Option<Vec<u32>>> = Vec::with_capacity(slices.len());
    let mut batch_idx: Vec<usize> = Vec::new();
    let mut batch_paths: Vec<&[u16]> = Vec::new();
    for (i, rel) in slices.iter().enumerate() {
        if is_ascii(rel) {
            keys.push(Some(ascii_casefold(rel)));
        } else {
            keys.push(None);
            batch_idx.push(i);
            batch_paths.push(rel);
        }
    }
    if !batch_paths.is_empty() {
        let folded = casefold_batch(&batch_paths)?;
        if folded.len() != batch_paths.len() {
            return Err(WalkError::WorkerFailed(format!(
                "casefold batch returned {} keys for {} paths",
                folded.len(),
                batch_paths.len()
            )));
        }
        for (slot, key) in batch_idx.into_iter().zip(folded) {
            keys[slot] = Some(key);
        }
    }
    Ok(keys
        .into_iter()
        .map(|k| k.expect("every path got a casefold key"))
        .collect())
}

/// Sort positions of `n` level entries by the deterministic full-path
/// key: casefolded path (code points), then raw path (code points).
/// Stable, like Python's `sorted`.
fn sort_key_order(n: usize, casefold: &[Vec<u32>], raw: &[Vec<u32>]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        casefold[a]
            .cmp(&casefold[b])
            .then_with(|| raw[a].cmp(&raw[b]))
    });
    order
}

/// The raw code points of every relative path (the tie-breaking half of
/// the sort key: Unicode code points, not raw UTF-16 code units).
fn raw_keys(rels: &[Vec<u16>]) -> Vec<Vec<u32>> {
    rels.iter().map(|r| utf16_codepoints(r)).collect()
}

/// Build the next level's relative paths: `parent_rel/` + name (`name`
/// alone for root-level entries).
fn join_rel(parent_rel: &[u16], name: &[u16]) -> Vec<u16> {
    let mut rel = Vec::with_capacity(parent_rel.len() + name.len() + 1);
    rel.extend_from_slice(parent_rel);
    if !parent_rel.is_empty() {
        rel.push('/' as u16);
    }
    rel.extend_from_slice(name);
    rel
}

/// The `name_start` offset of a child under `parent_rel` (UTF-16 units).
fn name_offset(parent_rel: &[u16]) -> u32 {
    parent_rel.len() as u32 + u32::from(!parent_rel.is_empty())
}

/// Join an absolute directory path and a name with `\` (the Win32
/// separator used for enumerator queries only; stored paths keep `/`).
fn join_abs(parent_abs: &[u16], name: &[u16]) -> Vec<u16> {
    let mut abs = parent_abs.to_vec();
    if !abs.is_empty() && *abs.last().unwrap() != '\\' as u16 {
        abs.push('\\' as u16);
    }
    abs.extend_from_slice(name);
    abs
}

/// Poll the stop flag; an error from the stop hook (a Python
/// exception) is propagated, and a set flag cancels the walk.
fn check_stop(cancel: &AtomicBool, hooks: &WalkHooks) -> Result<(), WalkError> {
    if cancel.load(Ordering::SeqCst) {
        return Err(cancelled(cancel));
    }
    if (hooks.stop)()? {
        return Err(cancelled(cancel));
    }
    Ok(())
}

/// Flip the cancel flag and return the matching error.
fn cancelled(cancel: &AtomicBool) -> WalkError {
    cancel.store(true, Ordering::SeqCst);
    WalkError::Cancelled
}

/// The whole walk: serial for `workers <= 1`, pooled BFS otherwise.
pub fn walk(
    enumerator: &dyn DirEnumerator,
    root: &WalkRoot,
    workers: usize,
    cancel: &AtomicBool,
    hooks: &mut WalkHooks,
) -> Result<Arc<ScanArena>, WalkError> {
    // An embedded NUL would truncate every Win32 query path at the NUL
    // and make each child query re-enumerate the same prefix: reject the
    // root up front instead of traversing infinitely.
    if root.root_abs.contains(&0) {
        return Err(WalkError::WorkerFailed(
            "root_abs contains embedded NUL".to_string(),
        ));
    }
    if root.root_name.contains(&0) {
        return Err(WalkError::WorkerFailed(
            "root_name contains embedded NUL".to_string(),
        ));
    }
    let mut arena = ScanArena {
        root_abs: root.root_abs.clone(),
        root_name: root.root_name.clone(),
        path_u16: Vec::new(),
        entries: Vec::new(),
        errors: Vec::new(),
    };
    // The root is entry 1: empty relative path, no parent.
    arena.entries.push(RawEntry {
        parent: None,
        path_start: 0,
        path_len: 0,
        name_start: 0,
        size: 0,
        mtime: root.root_mtime,
        is_dir: true,
    });

    check_stop(cancel, hooks)?;
    if workers <= 1 {
        walk_serial(enumerator, &mut arena, &root.root_abs, cancel, hooks)?;
    } else {
        walk_parallel(enumerator, &mut arena, &root.root_abs, workers, cancel, hooks)?;
        // The parallel walk collects the errors in worker order; sort
        // them by path code points, then message (the serial walk keeps
        // the discovery order).
        arena.errors.sort_by(|a, b| {
            utf16_codepoints(&a.0)
                .cmp(&utf16_codepoints(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        });
    }
    Ok(Arc::new(arena))
}

/// Serial walk: one thread pops directories from a FIFO frontier and
/// appends each directory's entries to the arena in enumeration order,
/// keeping the discovery order of the errors.
fn walk_serial(
    enumerator: &dyn DirEnumerator,
    arena: &mut ScanArena,
    root_abs_u16: &[u16],
    cancel: &AtomicBool,
    hooks: &mut WalkHooks,
) -> Result<(), WalkError> {
    let mut frontier: VecDeque<DirTask> = VecDeque::new();
    frontier.push_back(DirTask {
        arena_idx: 0,
        rel_u16: Vec::new(),
        abs_u16: root_abs_u16.to_vec(),
    });
    let mut next_mark = PROGRESS_INTERVAL;
    while let Some(task) = frontier.pop_front() {
        check_stop(cancel, hooks)?;
        let parent_idx = task.arena_idx;
        let parent_rel = task.rel_u16.as_slice();
        let parent_abs = task.abs_u16.as_slice();
        match enumerator.list_dir_cancellable(parent_abs, cancel) {
            Err((_code, msg)) => {
                check_stop(cancel, hooks)?;
                arena.errors.push((parent_rel.to_vec(), msg));
            }
            Ok(items) => {
                check_stop(cancel, hooks)?;
                for item in items {
                    let rel = join_rel(parent_rel, &item.name_utf16);
                    match classify(&item) {
                        Verdict::Dropped => {}
                        Verdict::Link => {
                            arena.errors.push((rel, "skipped link".to_string()));
                        }
                        Verdict::Kept => {
                            let idx = arena.append_entry(
                                Some(parent_idx),
                                &rel,
                                name_offset(parent_rel),
                                if item.is_dir { 0 } else { item.size },
                                item.mtime,
                                item.is_dir,
                            );
                            fire_marks(arena, &mut next_mark, hooks)?;
                            if item.is_dir {
                                frontier.push_back(DirTask {
                                    arena_idx: idx,
                                    rel_u16: rel,
                                    abs_u16: join_abs(parent_abs, &item.name_utf16),
                                });
                            }
                        }
                    }
                }
            }
        }
        check_stop(cancel, hooks)?;
    }
    Ok(())
}

/// Fire the progress marks crossed by the entries appended so far: the
/// hook is called once per mark at `200, 400, ...` with the relative
/// path of the entry that crossed the mark (no final remainder call).
fn fire_marks(
    arena: &ScanArena,
    next_mark: &mut usize,
    hooks: &mut WalkHooks,
) -> Result<(), WalkError> {
    while *next_mark <= arena.entries.len() {
        let rel = arena.rel_u16(*next_mark - 1);
        if let Some(cb) = hooks.progress.as_deref_mut() {
            cb(*next_mark, rel)?;
        }
        *next_mark += PROGRESS_INTERVAL;
    }
    Ok(())
}

/// One accepted entry of a level before its id is assigned.
struct LevelEntry {
    /// Arena index of the parent directory (unique per level task).
    parent_arena: usize,
    name: Vec<u16>,
    is_dir: bool,
    size: i64,
    mtime: f64,
}

/// Pool worker: pull directories, classify their listings, send the
/// batches back.  The worker exits on the cancel flag, on the pool
/// failure flag (set when any worker panicked) or when the coordinator
/// drops its task sender; a worker in the middle of listing a directory
/// finishes that listing before it stops.
fn worker_loop(
    en: &dyn DirEnumerator,
    task_rx: &Receiver<DirTask>,
    batch_tx: &std::sync::mpsc::SyncSender<DirBatch>,
    cancel: &AtomicBool,
    fail: &AtomicBool,
) {
    loop {
        if cancel.load(Ordering::SeqCst) || fail.load(Ordering::SeqCst) {
            return;
        }
        let task = match task_rx.recv_timeout(CHANNEL_POLL) {
            Ok(task) => task,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => return,
        };
        if cancel.load(Ordering::SeqCst) || fail.load(Ordering::SeqCst) {
            return;
        }
        let mut entries: Vec<(Vec<u16>, bool, i64, f64)> = Vec::new();
        let mut errors: Vec<(Vec<u16>, String)> = Vec::new();
        match en.list_dir_cancellable(&task.abs_u16, cancel) {
            Err((_code, msg)) => {
                errors.push((task.rel_u16.clone(), msg));
            }
            Ok(items) => {
                for item in items {
                    let rel = join_rel(&task.rel_u16, &item.name_utf16);
                    match classify(&item) {
                        Verdict::Dropped => {}
                        Verdict::Link => {
                            errors.push((rel, "skipped link".to_string()));
                        }
                        Verdict::Kept => {
                            entries.push((
                                item.name_utf16,
                                item.is_dir,
                                if item.is_dir { 0 } else { item.size },
                                item.mtime,
                            ));
                        }
                    }
                }
            }
        }
        if cancel.load(Ordering::SeqCst) || fail.load(Ordering::SeqCst) {
            return;
        }
        if batch_tx
            .send(DirBatch {
                task,
                entries,
                errors,
            })
            .is_err()
        {
            return;
        }
    }
}

/// Flags the workers that have not exited yet; each worker thread clears
/// its flag on the way out (a panic unwinds through the guard as well),
/// so the coordinator detects a dead worker even while other workers
/// still hold the batch queue open.
struct WorkerGuard {
    alive: Arc<AtomicBool>,
}

impl Drop for WorkerGuard {
    fn drop(&mut self) {
        self.alive.store(false, Ordering::SeqCst);
    }
}

/// Parallel walk: a fixed pool of `workers` scoped threads; the pool is
/// wound down (cancel flag, batch receiver and task senders dropped)
/// before the scope ends, so the scope's implicit join cannot deadlock
/// on a full channel.
fn walk_parallel(
    enumerator: &dyn DirEnumerator,
    arena: &mut ScanArena,
    root_abs_u16: &[u16],
    workers: usize,
    cancel: &AtomicBool,
    hooks: &mut WalkHooks,
) -> Result<(), WalkError> {
    std::thread::scope(|s| {
        // Each worker owns a dedicated bounded task queue (a
        // `sync_channel` receiver is not shareable); results flow back
        // over one BOUNDED batch queue, so a stalled coordinator can
        // never be hidden behind an unbounded buffer.
        let (task_txs, task_rxs): (Vec<_>, Vec<_>) = (0..workers)
            .map(|_| std::sync::mpsc::sync_channel::<DirTask>(2))
            .unzip();
        let (batch_tx, batch_rx) =
            std::sync::mpsc::sync_channel::<DirBatch>(std::cmp::max(16, workers * 4));
        let alive: Vec<Arc<AtomicBool>> = (0..workers)
            .map(|_| Arc::new(AtomicBool::new(true)))
            .collect();
        // Pool-wide failure: any worker panic sets the flag (plus its
        // message), the other workers bail out on their next check, and
        // the coordinator fails the walk on its next event.
        let fail = Arc::new(AtomicBool::new(false));
        let fail_msg = Arc::new(std::sync::Mutex::new(std::sync::OnceLock::new()));
        for (i, task_rx) in task_rxs.into_iter().enumerate() {
            let flag = alive[i].clone();
            let batch_tx = batch_tx.clone();
            let fail = fail.clone();
            let fail_msg = fail_msg.clone();
            s.spawn(move || {
                // A panicking worker is not a crash of the walk: its
                // guard marks it dead, the panic message is recorded in
                // the shared failure slot and the coordinator fails the
                // walk with `WorkerFailed` on its next check.  Swallow
                // the panic here so the scope's join cannot re-panic it
                // on this thread.
                if let Err(box_any) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _guard = WorkerGuard { alive: flag };
                    worker_loop(enumerator, &task_rx, &batch_tx, cancel, &fail);
                })) {
                    let msg = box_any
                        .downcast_ref::<String>()
                        .cloned()
                        .or_else(|| box_any.downcast_ref::<&str>().map(|s| s.to_string()))
                        .unwrap_or_else(|| "walk worker panicked".to_string());
                    fail_msg.lock().unwrap().set(msg).ok();
                    fail.store(true, Ordering::SeqCst);
                }
            });
        }
        drop(batch_tx);

        let result = parallel_levels(
            arena,
            root_abs_u16,
            &task_txs,
            &batch_rx,
            alive.as_slice(),
            &fail,
            &fail_msg,
            cancel,
            hooks,
        );
        // Wind the pool down BEFORE the scope joins: flag the cancel,
        // drop the batch receiver (a worker blocked on the bounded
        // send unblocks with `SendError` and exits) and the task
        // senders (waiting workers see the disconnect).
        cancel.store(true, Ordering::SeqCst);
        drop(batch_rx);
        drop(task_txs);
        result
    })
}

/// True while at least one worker has not exited.
fn any_alive(worker_alive: &[Arc<AtomicBool>]) -> bool {
    worker_alive.iter().any(|a| a.load(Ordering::SeqCst))
}

/// How many workers have not exited.
fn count_alive(worker_alive: &[Arc<AtomicBool>]) -> usize {
    worker_alive.iter().filter(|a| a.load(Ordering::SeqCst)).count()
}

/// Fail the walk when a worker panicked: the message recorded by the
/// first failure (plus its panic payload) is propagated, so a scan can
/// never report success after a worker panic.
fn check_worker_fail(
    worker_fail: &AtomicBool,
    worker_fail_msg: &std::sync::Mutex<std::sync::OnceLock<String>>,
) -> Result<(), WalkError> {
    if !worker_fail.load(Ordering::SeqCst) {
        return Ok(());
    }
    let msg = worker_fail_msg
        .lock()
        .unwrap()
        .get()
        .cloned()
        .unwrap_or_else(|| "unknown worker panic".to_string());
    Err(WalkError::WorkerFailed(format!("walk worker panicked: {msg}")))
}

/// Try to hand `task` to the next surviving worker (round-robin); a full
/// queue or no free worker returns `false` (the caller retries after the
/// poll timeout).  A queue whose worker has exited is remembered as dead.
fn try_dispatch(
    task_txs: &[std::sync::mpsc::SyncSender<DirTask>],
    worker_alive: &[Arc<AtomicBool>],
    task: &DirTask,
    next: &mut usize,
) -> bool {
    let workers = task_txs.len();
    for i in 0..workers {
        let idx = (*next + i) % workers;
        if !worker_alive[idx].load(Ordering::SeqCst) {
            continue;
        }
        match task_txs[idx].try_send(task.clone()) {
            Ok(()) => {
                *next = (idx + 1) % workers;
                return true;
            }
            Err(TrySendError::Disconnected(_)) => {
                worker_alive[idx].store(false, Ordering::SeqCst);
            }
            Err(TrySendError::Full(_)) => {}
        }
    }
    false
}

fn parallel_levels(
    arena: &mut ScanArena,
    root_abs_u16: &[u16],
    task_txs: &[std::sync::mpsc::SyncSender<DirTask>],
    batch_rx: &Receiver<DirBatch>,
    worker_alive: &[Arc<AtomicBool>],
    worker_fail: &AtomicBool,
    worker_fail_msg: &std::sync::Mutex<std::sync::OnceLock<String>>,
    cancel: &AtomicBool,
    hooks: &mut WalkHooks,
) -> Result<(), WalkError> {
    let mut next_mark = PROGRESS_INTERVAL;
    let mut frontier: Vec<DirTask> = vec![DirTask {
        arena_idx: 0,
        rel_u16: Vec::new(),
        abs_u16: root_abs_u16.to_vec(),
    }];
    loop {
        check_stop(cancel, hooks)?;
        let level_tasks = std::mem::take(&mut frontier);
        // Directories whose batch has not been received yet; a task
        // leaves the set only when its batch arrives (a stale duplicate
        // of an already-received task is discarded).
        let mut pending: HashMap<usize, DirTask> = level_tasks
            .iter()
            .map(|t| (t.arena_idx, t.clone()))
            .collect();
        // Hand every directory of the level to the surviving workers
        // (bounded queues; a full queue means the worker is still
        // draining it).
        let mut next = 0usize;
        let last_alive = count_alive(worker_alive);
        let mut dispatched = 0usize;
        // Collect every batch of the level.  Dispatch and collect are
        // interleaved: the pool is kept saturated (tasks handed out until
        // every worker queue is full) and a completed batch is what frees
        // a queue slot, so the coordinator blocks on the batch queue
        // instead of polling; the poll timeout only elapses when the
        // pool is genuinely quiet (a slow directory) and keeps a
        // flagged cancel, a dead pool or a worker-reported error
        // responsive.
        let mut level_entries: Vec<LevelEntry> = Vec::new();
        while !pending.is_empty() {
            while dispatched < level_tasks.len()
                && try_dispatch(
                    task_txs,
                    worker_alive,
                    &level_tasks[dispatched],
                    &mut next,
                )
            {
                dispatched += 1;
            }
            let batch = match batch_rx.recv_timeout(CHANNEL_POLL) {
                Ok(batch) => batch,
                Err(RecvTimeoutError::Timeout) => {
                    check_stop(cancel, hooks)?;
                    check_worker_fail(worker_fail, worker_fail_msg)?;
                    let alive_now = count_alive(worker_alive);
                    if !any_alive(worker_alive) {
                        return Err(WalkError::WorkerFailed(
                            "every walk worker exited before the level completed"
                                .to_string(),
                        ));
                    }
                    if alive_now < last_alive {
                        return Err(WalkError::WorkerFailed(
                            "walk worker exited before the level completed".to_string(),
                        ));
                    }
                    continue;
                }
                Err(RecvTimeoutError::Disconnected) => {
                    // Every batch sender dropped: no worker is alive.
                    check_worker_fail(worker_fail, worker_fail_msg)?;
                    return Err(WalkError::WorkerFailed(
                        "every walk worker exited before the level completed"
                            .to_string(),
                    ));
                }
            };
            // A stop or a worker panic must fail the walk on the very
            // next event: check both on every received batch, not only
            // on the poll timeout (continuous batch arrival must not
            // delay cancellation).
            check_stop(cancel, hooks)?;
            check_worker_fail(worker_fail, worker_fail_msg)?;
            if pending.remove(&batch.task.arena_idx).is_none() {
                // Stale duplicate (a worker died and its task was
                // re-dispatched: both listings arrived).
                continue;
            }
            arena.errors.extend(batch.errors);
            for (name, is_dir, size, mtime) in &batch.entries {
                level_entries.push(LevelEntry {
                    parent_arena: batch.task.arena_idx,
                    name: name.clone(),
                    is_dir: *is_dir,
                    size: *size,
                    mtime: *mtime,
                });
            }
        }
        // Deterministic order of the level: casefolded full path (code
        // points), ties broken by the raw full path (code points); the
        // ids are assigned in that order.
        let task_pos: HashMap<usize, usize> = level_tasks
            .iter()
            .enumerate()
            .map(|(i, t)| (t.arena_idx, i))
            .collect();
        let mut rels: Vec<Vec<u16>> = Vec::with_capacity(level_entries.len());
        let mut parents: Vec<usize> = Vec::with_capacity(level_entries.len());
        for e in &level_entries {
            let pos = task_pos[&e.parent_arena];
            parents.push(pos);
            rels.push(join_rel(&level_tasks[pos].rel_u16, &e.name));
        }
        let folded = casefold_keys(&rels, &mut hooks.casefold_batch)?;
        let raw = raw_keys(&rels);
        let order = sort_key_order(level_entries.len(), &folded, &raw);
        let mut next_frontier: Vec<DirTask> = Vec::new();
        for pos in order {
            let e = &level_entries[pos];
            let task = &level_tasks[parents[pos]];
            let rel = &rels[pos];
            let idx = arena.append_entry(
                Some(task.arena_idx),
                rel,
                name_offset(&task.rel_u16),
                e.size,
                e.mtime,
                e.is_dir,
            );
            if e.is_dir {
                next_frontier.push(DirTask {
                    arena_idx: idx,
                    rel_u16: rel.clone(),
                    abs_u16: join_abs(&task.abs_u16, &e.name),
                });
            }
            fire_marks(arena, &mut next_mark, hooks)?;
        }
        // The level is complete: re-check the stop flag and the worker
        // failure flag before deciding the walk is over (a cancel or a
        // panic may have landed while it ran).
        check_stop(cancel, hooks)?;
        check_worker_fail(worker_fail, worker_fail_msg)?;
        frontier = next_frontier;
        if frontier.is_empty() {
            break;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// unit tests (mock enumerator, no GIL, no filesystem)                   //
// ---------------------------------------------------------------------------

#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct MockEntry {
    name: String,
    /// Raw UTF-16 name override (for names a `String` cannot hold,
    /// e.g. unpaired surrogates); takes precedence over `name`.
    name_utf16: Option<Vec<u16>>,
    is_dir: bool,
    is_link: bool,
    reparse_tag: u32,
    size: i64,
    mtime: f64,
}

#[cfg(test)]
impl MockEntry {
    fn file(name: &str, size: i64) -> Self {
        MockEntry {
            name: name.to_string(),
            name_utf16: None,
            is_dir: false,
            is_link: false,
            reparse_tag: 0,
            size,
            mtime: 1_000_000.0,
        }
    }

    /// A file with an arbitrary raw UTF-16 name.
    fn file_raw(name_utf16: Vec<u16>, size: i64) -> Self {
        MockEntry {
            name: String::new(),
            name_utf16: Some(name_utf16),
            is_dir: false,
            is_link: false,
            reparse_tag: 0,
            size,
            mtime: 1_000_000.0,
        }
    }

    fn dir(name: &str) -> Self {
        MockEntry {
            name: name.to_string(),
            name_utf16: None,
            is_dir: true,
            is_link: false,
            reparse_tag: 0,
            size: 0,
            mtime: 2_000_000.0,
        }
    }

    fn link(name: &str, tag: u32) -> Self {
        MockEntry {
            name: name.to_string(),
            name_utf16: None,
            is_dir: true, // junctions report as directories
            is_link: true,
            reparse_tag: tag,
            size: 0,
            mtime: 3_000_000.0,
        }
    }

    fn to_raw(&self) -> RawDirItem {
        // A mock "link" becomes a real link only when its reparse tag
        // classifies as one (symlink or mount point).
        let is_link = self.is_link
            && crate::winfs::reparse_tag_is_link(
                crate::winfs::FILE_ATTRIBUTE_REPARSE_POINT,
                self.reparse_tag,
            );
        RawDirItem {
            name_utf16: self
                .name_utf16
                .clone()
                .unwrap_or_else(|| self.name.encode_utf16().collect()),
            is_dir: self.is_dir,
            is_link,
            size: self.size,
            mtime: self.mtime,
        }
    }
}

/// Mock `DirEnumerator` for the unit tests: a static tree map from
/// absolute path to entries, plus error and behaviour overrides.
#[cfg(test)]
#[derive(Default)]
pub struct MockEnumerator {
    pub dirs: std::collections::HashMap<String, Vec<MockEntry>>,
    /// Directories whose listing fails with the given Win32 code.
    pub listing_errors: std::collections::HashMap<String, u32>,
    /// Directories whose listing sleeps first (slow enumeration).
    pub slow_dirs: std::collections::HashMap<String, Duration>,
    /// Directories that make the worker panic.
    pub panic_dirs: std::collections::HashMap<String, ()>,
    /// Counts of `list_dir` calls per directory (test observability).
    pub calls: std::sync::Mutex<std::collections::HashMap<String, usize>>,
}

#[cfg(test)]
impl MockEnumerator {
    pub fn new() -> Self {
        MockEnumerator::default()
    }

    pub fn dir(&mut self, path: &str, entries: Vec<MockEntry>) {
        self.dirs.insert(path.to_string(), entries);
    }
}

#[cfg(test)]
impl DirEnumerator for MockEnumerator {
    fn list_dir(&self, dir_utf16: &[u16]) -> Result<Vec<RawDirItem>, (u32, String)> {
        let key = crate::winfs::utf16_to_string(dir_utf16);
        {
            let mut calls = self.calls.lock().unwrap();
            *calls.entry(key.clone()).or_insert(0) += 1;
        }
        if let Some(d) = self.slow_dirs.get(&key) {
            std::thread::sleep(*d);
        }
        if self.panic_dirs.contains_key(&key) {
            panic!("mock panic in {key}");
        }
        if let Some(code) = self.listing_errors.get(&key) {
            return Err((*code, crate::winfs::format_os_error(*code)));
        }
        match self.dirs.get(&key) {
            Some(entries) => Ok(entries.iter().map(|e| e.to_raw()).collect()),
            // A directory absent from the mock behaves like a missing
            // one: FileNotFoundError.
            None => Err((
                windows_sys::Win32::Foundation::ERROR_FILE_NOT_FOUND,
                crate::winfs::format_os_error(windows_sys::Win32::Foundation::ERROR_FILE_NOT_FOUND),
            )),
        }
    }
}

/// No-op hooks for the walk unit tests: no stop event, no progress, a
/// pure-Rust casefold (ASCII lowercase plus the `ß -> ss` mapping Python
/// applies) so the tests need no GIL.
#[cfg(test)]
pub fn noop_hooks() -> WalkHooks {
    WalkHooks {
        stop: Box::new(|| Ok(false)),
        progress: None,
        casefold_batch: Box::new(|paths: &[&[u16]]| {
            Ok(paths
                .iter()
                .map(|p| {
                    crate::winfs::utf16_to_string(p)
                        .chars()
                        .flat_map(|c| {
                            if c == '\u{df}' {
                                vec![b's' as u32, b's' as u32]
                            } else {
                                c.to_lowercase().map(|x| x as u32).collect()
                            }
                        })
                        .collect::<Vec<u32>>()
                })
                .collect::<Vec<_>>()
            )
        }),
    }
}

/// The standard fixture: nested folders, an empty folder, zero-byte
/// files, skipped names (type-sensitive), links (one under a skipped
/// name), a non-link reparse point and an unreadable directory.
#[cfg(test)]
fn fixture_enumerator() -> MockEnumerator {
    let mut m = MockEnumerator::new();
    m.dir(
        "R",
        vec![
            MockEntry::dir("a"),
            MockEntry::file("one.txt", 4),
            MockEntry::file("two.txt", 8),
            MockEntry::file("empty.bin", 0),
            MockEntry::file("Desktop.INI", 1),
            MockEntry::file("Thumbs.db", 2),
            MockEntry::dir("desktop.ini"),
            MockEntry::file("@eaDir", 1),
            MockEntry::dir("@EAdir"),
            MockEntry::dir("$RECYCLE.BIN"),
            MockEntry::dir("duplikill-bin"),
            MockEntry::link("loop", IO_REPARSE_TAG_MOUNT_POINT),
            MockEntry::link("@eadir", IO_REPARSE_TAG_SYMLINK),
            MockEntry::dir("locked"),
            MockEntry::dir("cloud"),
        ],
    );
    m.dir("R\\a", vec![
        MockEntry::dir("b"),
        MockEntry::file("b2.txt", 10),
    ]);
    m.dir("R\\a\\b", vec![MockEntry::file("leaf.txt", 5)]);
    m.dir("R\\cloud", vec![MockEntry::file("data.dat", 9)]);
    // The directory named like a skip-file lists empty.
    m.dir("R\\desktop.ini", Vec::new());
    m.listing_errors.insert("R\\locked".to_string(), 5);
    m
}

/// UTF-16 units of an ASCII test string (a helper for `WalkRoot`).
#[cfg(test)]
fn u16s(s: &str) -> Vec<u16> {
    s.encode_utf16().collect()
}

/// Run the walk over `en`; returns the arena and the errors as
/// `(String, String)` pairs.
#[cfg(test)]
fn run_walk(en: &MockEnumerator, workers: usize) -> (Arc<ScanArena>, Vec<(String, String)>) {
    let root = WalkRoot {
        root_abs: u16s("R"),
        root_name: u16s("R"),
        root_mtime: 123.0,
    };
    let cancel = AtomicBool::new(false);
    let mut hooks = noop_hooks();
    let arena = walk(en, &root, workers, &cancel, &mut hooks).unwrap();
    let errors = arena
        .errors
        .iter()
        .map(|(p, m)| (crate::winfs::utf16_to_string(p), m.clone()))
        .collect();
    (arena, errors)
}

/// Rel paths in id order.
#[cfg(test)]
fn rels_of(arena: &ScanArena) -> Vec<String> {
    (0..arena.entries.len())
        .map(|i| crate::winfs::utf16_to_string(arena.rel_u16(i)))
        .collect()
}

/// Rel -> arena index.
#[cfg(test)]
fn index_by_rel(arena: &ScanArena) -> std::collections::HashMap<String, usize> {
    (0..arena.entries.len())
        .map(|i| (crate::winfs::utf16_to_string(arena.rel_u16(i)), i))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    /// The standard fixture's topology: breadth-first order, parent
    /// before child, type-sensitive exclusions, link skips (even under a
    /// skipped name), non-link reparse points kept, unreadable directory
    /// kept with its error, and zero-byte files as ordinary entries.
    #[test]
    fn serial_fixture_topology() {
        let en = fixture_enumerator();
        let (arena, errors) = run_walk(&en, 1);
        let rels = rels_of(&arena);
        let by_rel = index_by_rel(&arena);

        // The root is entry 1: empty path, no parent.
        assert_eq!(rels[0], "");
        assert!(arena.entries[0].parent.is_none());
        assert!(arena.entries[0].is_dir);
        assert_eq!(arena.entries[0].size, 0);
        assert_eq!(arena.entries[0].mtime, 123.0);

        // Breadth-first: the depth (number of path segments) never
        // decreases by id.
        let depths: Vec<usize> = rels.iter().map(|r| r.split('/').count()).collect();
        let mut sorted_depths = depths.clone();
        sorted_depths.sort();
        assert_eq!(depths, sorted_depths, "not breadth-first: {rels:?}");

        // Parent ids always precede child ids (contiguous 1-based ids).
        for (i, e) in arena.entries.iter().enumerate() {
            if let Some(p) = e.parent {
                assert!(p < i);
            }
        }

        // The expected accepted set: skipped names dropped (case-
        // insensitive, type-sensitive), links recorded as errors.
        for expected in [
            "a", "a/b", "a/b/leaf.txt", "a/b2.txt", "cloud", "cloud/data.dat",
            "empty.bin", "locked", "one.txt", "two.txt", "desktop.ini", "@eaDir",
        ] {
            assert!(rels.contains(&expected.to_string()), "missing {expected}");
        }
        for absent in [
            "Desktop.INI", "Thumbs.db", "@EAdir", "$RECYCLE.BIN", "duplikill-bin",
            "loop", "@eadir", "locked/secret.txt",
        ] {
            assert!(!rels.contains(&absent.to_string()), "unexpected {absent}");
        }
        // Type-sensitive skip rules: the DIRECTORY named desktop.ini is
        // kept (it is not in SKIP_DIRS); the FILE named @eaDir is kept
        // (it is not in SKIP_FILES).
        let di = &arena.entries[by_rel["desktop.ini"]];
        assert!(di.is_dir);
        let ead = &arena.entries[by_rel["@eaDir"]];
        assert!(!ead.is_dir);
        assert_eq!(ead.size, 1);

        // The unreadable directory keeps its entry and records the
        // error on its own relative path (its children are not listed).
        assert!(by_rel.contains_key("locked"));
        assert!(errors.iter().any(
            |(p, m)| p == "locked" && m.starts_with("PermissionError:")
        ));
        // The links are recorded as errors, even the one under a
        // skipped name.
        assert!(errors.iter().any(|(p, m)| p == "loop" && m == "skipped link"));
        assert!(errors
            .iter()
            .any(|(p, m)| p == "@eadir" && m == "skipped link"));
        // Zero-byte files are ordinary entries.
        let eb = &arena.entries[by_rel["empty.bin"]];
        assert_eq!(eb.size, 0);
        assert!(!eb.is_dir);

        // Parent links: a/b2.txt sits below a, a/b below a, leaf below
        // a/b, and each root-level entry below the root (id 1 ->
        // arena index 0).
        assert_eq!(arena.entries[by_rel["a/b2.txt"]].parent, Some(by_rel["a"]));
        assert_eq!(arena.entries[by_rel["a/b"]].parent, Some(by_rel["a"]));
        assert_eq!(arena.entries[by_rel["a/b/leaf.txt"]].parent, Some(by_rel["a/b"]));
        assert_eq!(arena.entries[by_rel["one.txt"]].parent, Some(0));
    }

    #[test]
    fn serial_and_parallel_rows_identical() {
        let en = fixture_enumerator();
        let (serial, mut serial_errors) = run_walk(&en, 1);
        let (parallel, mut parallel_errors) = run_walk(&en, 4);
        assert_eq!(serial.entries.len(), parallel.entries.len());

        // Same entry set (the serial walk uses enumeration order within
        // a level, the pool the deterministic sorted order: the id
        // order may differ, the entries and their metadata must not).
        let serial_by_rel = index_by_rel(&serial);
        let parallel_by_rel = index_by_rel(&parallel);
        let serial_set: std::collections::BTreeSet<&String> =
            serial_by_rel.keys().collect();
        let parallel_set: std::collections::BTreeSet<&String> =
            parallel_by_rel.keys().collect();
        assert_eq!(serial_set, parallel_set);
        for (rel, i) in &serial_by_rel {
            let s = &serial.entries[*i];
            let p = &parallel.entries[parallel_by_rel[rel]];
            assert_eq!(s.size, p.size, "{rel}");
            assert_eq!(s.is_dir, p.is_dir, "{rel}");
            assert_eq!(s.mtime, p.mtime, "{rel}");
            // Both walks agree on the parent RELATION (the parent id
            // differs with the within-level order, the parent path
            // must not).
            let s_parent = serial.rel_u16(s.parent.unwrap_or(0));
            let p_parent = parallel.rel_u16(p.parent.unwrap_or(0));
            assert_eq!(
                crate::winfs::utf16_to_string(s_parent),
                crate::winfs::utf16_to_string(p_parent),
                "{rel}"
            );
        }
        // Both walks stay breadth-first.
        for arena in [&serial, &parallel] {
            let depths: Vec<usize> = rels_of(arena).iter().map(|r| r.split('/').count()).collect();
            let mut sorted_depths = depths.clone();
            sorted_depths.sort();
            assert_eq!(depths, sorted_depths);
        }
        // Same errors (the serial walk keeps the discovery order, the
        // pool the sorted one).
        serial_errors.sort();
        parallel_errors.sort();
        assert_eq!(serial_errors, parallel_errors);
    }

    #[test]
    fn parallel_deterministic_order_with_umlauts() {
        // A flat level whose casefolded names collide: the raw
        // code-point order breaks the ties (A.TXT < a.txt,
        // Apple.txt < apple.txt, STRASSE < Straße via the ss casefold).
        let mut m = MockEnumerator::new();
        m.dir(
            "R",
            vec![
                MockEntry::file("Apple.txt", 1),
                MockEntry::file("apple.txt", 1),
                MockEntry::file("A.TXT", 1),
                MockEntry::file("a.txt", 1),
                MockEntry::file("Straße", 1),
                MockEntry::file("STRASSE", 1),
            ],
        );
        let (arena, _) = run_walk(&m, 4);
        let names = rels_of(&arena);
        assert_eq!(
            &names[1..],
            &["A.TXT", "a.txt", "Apple.txt", "apple.txt", "STRASSE", "Straße"],
            "casefold tie-break must compare raw code points"
        );
    }

    #[test]
    fn unreadable_dir_keeps_entry_records_error() {
        let mut m = MockEnumerator::new();
        m.dir(
            "R",
            vec![
                MockEntry::dir("locked"),
                MockEntry::file("ok.txt", 1),
            ],
        );
        m.listing_errors.insert("R\\locked".to_string(), 5);
        let (arena, errors) = run_walk(&m, 4);
        let rels = rels_of(&arena);
        assert!(rels.contains(&"locked".to_string()));
        assert!(!rels.contains(&"locked/secret.txt".to_string()));
        assert!(errors
            .iter()
            .any(|(p, m)| p == "locked" && m.starts_with("PermissionError:")));
    }

    #[test]
    fn listing_error_discards_partial_items() {
        // A mid-listing failure discards the directory's partial items
        // (the mock models it as an error) and records the error on the
        // directory's own relative path.
        let mut m = MockEnumerator::new();
        m.dir(
            "R",
            vec![
                MockEntry::dir("partial"),
                MockEntry::file("top.txt", 1),
            ],
        );
        m.listing_errors.insert("R\\partial".to_string(), 87);
        let (arena, errors) = run_walk(&m, 2);
        let rels = rels_of(&arena);
        assert!(rels.contains(&"partial".to_string()));
        assert!(errors
            .iter()
            .any(|(p, m)| p == "partial" && m.starts_with("OSError:")));
    }

    #[test]
    fn progress_marks_450_files() {
        // 450 files below the root: 451 entries in total, so the marks
        // fire at 200 and 400 only (no remainder call).
        let mut m = MockEnumerator::new();
        let entries: Vec<MockEntry> = (0..450)
            .map(|i| MockEntry::file(&format!("f{i:03}.txt"), 0))
            .collect();
        m.dir("R", entries);
        let root = WalkRoot {
            root_abs: u16s("R"),
            root_name: u16s("R"),
            root_mtime: 1.0,
        };
        for workers in [1usize, 4] {
            let marks = Arc::new(std::sync::Mutex::new(Vec::<usize>::new()));
            let marks_cb = marks.clone();
            let mut hooks = WalkHooks {
                stop: Box::new(|| Ok(false)),
                progress: Some(Box::new(
                    move |n: usize, _rel: &[u16]| -> Result<(), WalkError> {
                        marks_cb.lock().unwrap().push(n);
                        Ok(())
                    },
                )),
                casefold_batch: noop_hooks().casefold_batch,
            };
            let cancel = AtomicBool::new(false);
            let arena = walk(&m, &root, workers, &cancel, &mut hooks).unwrap();
            assert_eq!(arena.entries.len(), 451);
            assert_eq!(*marks.lock().unwrap(), vec![200, 400]);
        }
    }

    #[test]
    fn cancel_presets_before_walk() {
        let en = fixture_enumerator();
        let root = WalkRoot {
            root_abs: u16s("R"),
            root_name: u16s("R"),
            root_mtime: 1.0,
        };
        let cancel = AtomicBool::new(true);
        let mut hooks = noop_hooks();
        assert!(matches!(
            walk(&en, &root, 1, &cancel, &mut hooks).unwrap_err(),
            WalkError::Cancelled
        ));
        assert!(matches!(
            walk(&en, &root, 4, &cancel, &mut hooks).unwrap_err(),
            WalkError::Cancelled
        ));
    }

    #[test]
    fn cancel_mid_walk_via_stop_hook() {
        // The stop hook flips after a few polls: the walk must stop
        // promptly in both modes without hanging the workers.
        let m = fixture_enumerator();
        let root = WalkRoot {
            root_abs: u16s("R"),
            root_name: u16s("R"),
            root_mtime: 1.0,
        };
        for workers in [1usize, 4] {
            let cancel = AtomicBool::new(false);
            let polls = Arc::new(AtomicUsize::new(0));
            let polls_cb = polls.clone();
            let mut hooks = noop_hooks();
            hooks.stop = Box::new(move || {
                let n = polls_cb.fetch_add(1, Ordering::SeqCst) + 1;
                Ok(n > 5)
            });
            let deadline = std::time::Instant::now() + Duration::from_secs(10);
            let result = walk(&m, &root, workers, &cancel, &mut hooks);
            assert!(std::time::Instant::now() < deadline, "walk hung");
            assert!(matches!(result, Err(WalkError::Cancelled)));
        }
    }

    #[test]
    fn slow_directory_does_not_break_the_parallel_walk() {
        // A directory slower than the channel poll timeout: the
        // coordinator must keep waiting for its batch.
        let mut m = MockEnumerator::new();
        m.dir(
            "R",
            vec![
                MockEntry::dir("slow"),
                MockEntry::file("fast.txt", 1),
            ],
        );
        m.dir("R\\slow", vec![MockEntry::file("s.txt", 1)]);
        m.slow_dirs
            .insert("R\\slow".to_string(), CHANNEL_POLL * 3);
        let (arena, _) = run_walk(&m, 4);
        let rels = rels_of(&arena);
        assert!(rels.contains(&"slow/s.txt".to_string()));
    }

    #[test]
    fn worker_failure_propagates_without_hanging() {
        // Every worker panics on its first directory: the coordinator
        // must fail the walk (not hang) once the pool is gone.
        let mut m = fixture_enumerator();
        m.panic_dirs.insert("R".to_string(), ());
        let root = WalkRoot {
            root_abs: u16s("R"),
            root_name: u16s("R"),
            root_mtime: 1.0,
        };
        let cancel = AtomicBool::new(false);
        let mut hooks = noop_hooks();
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        let result = walk(&m, &root, 2, &cancel, &mut hooks);
        assert!(std::time::Instant::now() < deadline, "walk hung");
        assert!(
            matches!(result, Err(WalkError::WorkerFailed(_))),
            "expected WorkerFailed, got {result:?}"
        );
    }

    #[test]
    fn non_link_reparse_points_are_scanned() {
        // A directory with a reparse tag that is neither a symlink nor a
        // mount point (e.g. a cloud placeholder) is a normal entry.
        let mut m = MockEnumerator::new();
        m.dir(
            "R",
            vec![
                MockEntry::link("cloud", 0x9000_001A),
                MockEntry::file("plain.txt", 1),
            ],
        );
        // The non-link reparse directory exists and lists empty: it is
        // scanned like any other directory.
        m.dir("R\\cloud", Vec::new());
        let (arena, errors) = run_walk(&m, 1);
        assert_eq!(arena.entries.len(), 3);
        assert!(errors.is_empty());
    }

    #[test]
    fn single_worker_panic_fails_the_walk() {
        // Exactly one of two workers panics (on the root) while the
        // other stays healthy: the walk must still fail with
        // `WorkerFailed` (a panic is never swallowed and never lets the
        // scan report success), promptly.
        let mut m = fixture_enumerator();
        m.panic_dirs.insert("R".to_string(), ());
        let root = WalkRoot {
            root_abs: u16s("R"),
            root_name: u16s("R"),
            root_mtime: 1.0,
        };
        let cancel = AtomicBool::new(false);
        let mut hooks = noop_hooks();
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        let result = walk(&m, &root, 2, &cancel, &mut hooks);
        assert!(std::time::Instant::now() < deadline, "walk hung");
        match result {
            Err(WalkError::WorkerFailed(msg)) => {
                assert!(msg.contains("walk worker panicked"), "{msg}");
            }
            other => panic!("expected WorkerFailed, got {other:?}"),
        }
    }

    #[test]
    fn cancel_stops_promptly_with_continuous_batch_arrival() {
        // Slow directories keep the bounded batch queue busy, so the
        // coordinator receives a batch at nearly every wakeup and never
        // times out between arrivals: the stop event must still be
        // noticed on every received batch, not only on poll timeouts.
        // The stop hook counts more calls than a batch-blind loop could
        // ever make (pre-walk + one per level start), so this walk only
        // cancels if per-batch checks exist.
        let mut m = MockEnumerator::new();
        m.dir(
            "R",
            (0..12).map(|i| MockEntry::dir(&format!("d{i:02}"))).collect(),
        );
        for i in 0..12 {
            m.dir(&format!("R\\d{i:02}"), vec![MockEntry::file("f.txt", 1)]);
            m.slow_dirs
                .insert(format!("R\\d{i:02}"), CHANNEL_POLL);
        }
        let root = WalkRoot {
            root_abs: u16s("R"),
            root_name: u16s("R"),
            root_mtime: 1.0,
        };
        let cancel = AtomicBool::new(false);
        let polls = Arc::new(AtomicUsize::new(0));
        let polls_cb = polls.clone();
        let mut hooks = noop_hooks();
        hooks.stop = Box::new(move || {
            let n = polls_cb.fetch_add(1, Ordering::SeqCst) + 1;
            Ok(n > 5)
        });
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        let result = walk(&m, &root, 4, &cancel, &mut hooks);
        assert!(std::time::Instant::now() < deadline, "walk hung");
        assert!(matches!(result, Err(WalkError::Cancelled)));
    }

    #[test]
    fn unicode_lowercase_match_excludes_non_ascii_names() {
        // Parity with Python's name.lower(): the Kelvin sign U+212A
        // lowercases to 'k', so `des\u{212A}top.ini` is excluded exactly
        // like `desktop.ini`; a non-ASCII name whose lowercase is not a
        // skip name stays.
        let mut m = MockEnumerator::new();
        m.dir(
            "R",
            vec![
                MockEntry::file("des\u{212A}top.ini", 1),
                MockEntry::file("Desktop.INI", 1),
                MockEntry::file("other\u{212A}.ini", 1),
                MockEntry::file("ok.txt", 1),
            ],
        );
        for workers in [1usize, 4] {
            let (arena, _) = run_walk(&m, workers);
            let rels = rels_of(&arena);
            assert!(rels.contains(&"ok.txt".to_string()));
            assert!(rels.contains(&"other\u{212A}.ini".to_string()));
            for absent in ["des\u{212A}top.ini", "Desktop.INI"] {
                assert!(!rels.contains(&absent.to_string()), "unexpected {absent}");
            }
        }
    }

    #[test]
    fn unpaired_surrogates_stay_distinct_and_sort_stably() {
        // Two files that differ only by their lone surrogate (0xD800
        // vs 0xD801): the code units must survive the arena untouched
        // (no U+FFFD collapse), and the code-point tie-break must keep
        // the distinct order (0xD800 < 0xD801) in the parallel walk.
        let mut m = MockEnumerator::new();
        let a = vec![0xD800, 0x41];
        let b = vec![0xD801, 0x41];
        // Insert in reverse order: the sorted result, not the
        // enumeration order, must decide the ids.
        m.dir(
            "R",
            vec![MockEntry::file_raw(b.clone(), 1), MockEntry::file_raw(a.clone(), 2)],
        );
        let (arena, _) = run_walk(&m, 4);
        let names: Vec<&[u16]> = (0..arena.entries.len())
            .map(|i| arena.name_u16(i))
            .collect();
        let ia = names
            .iter()
            .position(|n| *n == a.as_slice())
            .expect("name with 0xD800 lost or mangled");
        let ib = names
            .iter()
            .position(|n| *n == b.as_slice())
            .expect("name with 0xD801 lost or mangled");
        assert!(
            ia < ib,
            "0xD800 must sort before 0xD801: {names:?}"
        );
    }

    #[test]
    fn non_string_worker_panic_fails_walk_with_surviving_worker() {
        struct PanicAnyEnum {
            tripped: AtomicBool,
        }
        impl DirEnumerator for PanicAnyEnum {
            fn list_dir(&self, dir_utf16: &[u16]) -> Result<Vec<RawDirItem>, (u32, String)> {
                let s = String::from_utf16_lossy(dir_utf16);
                if s == "R" {
                    return Ok(vec![
                        RawDirItem {
                            name_utf16: "a".encode_utf16().collect(),
                            is_dir: true,
                            is_link: false,
                            size: 0,
                            mtime: 1.0,
                        },
                        RawDirItem {
                            name_utf16: "b".encode_utf16().collect(),
                            is_dir: true,
                            is_link: false,
                            size: 0,
                            mtime: 1.0,
                        },
                    ]);
                }
                if s.ends_with("\\a") && !self.tripped.swap(true, Ordering::SeqCst) {
                    std::panic::panic_any(42_u32);
                }
                Ok(Vec::new())
            }
        }
        let en = PanicAnyEnum {
            tripped: AtomicBool::new(false),
        };
        let cancel = AtomicBool::new(false);
        let mut hooks = noop_hooks();
        let root = WalkRoot {
            root_abs: "R".encode_utf16().collect(),
            root_name: "R".encode_utf16().collect(),
            root_mtime: 0.0,
        };
        let result = walk(&en, &root, 2, &cancel, &mut hooks);
        assert!(
            matches!(result, Err(WalkError::WorkerFailed(_))),
            "expected WorkerFailed on non-string panic, got {result:?}"
        );
    }
}
