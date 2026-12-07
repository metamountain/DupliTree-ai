//! Transactional SQLite writer: the complete scan snapshot from an
//! immutable [`ScanArena`] into one database file.
//!
//! The destination decides the build strategy: a fresh destination
//! is built into a private temp file next to the target with
//! relaxed durability (an in-RAM journal, no fsync during the build)
//! and atomically renamed onto the target after the commit, so a killed
//! or cancelled build never leaves a half-written database at the final
//! path.  A real snapshot is rescanned in place, where the whole write
//! (schema reset, entry and error inserts, the bottom-up folder stats,
//! the index statements and the metadata) runs inside a single
//! `BEGIN ... COMMIT` transaction, so a cancelled or failed rescan rolls
//! back atomically and the previous snapshot (and any other objects of
//! the database) stays intact.  The schema DDL is supplied by the
//! caller (the Python module owns the single source of truth).
//!
//! Paths and names are encoded strictly at the SQLite boundary: a UTF-16
//! buffer with an unpaired surrogate is an error (clean rollback), never
//! a lossy U+FFFD replacement, which could merge distinct names.
//!
//! This module is `unsafe`-free.  The shared stop/progress probes (the
//! caller decides what they do; they may briefly re-acquire the Python
//! GIL) are invoked without any Rust lock held: during a long statement
//! they run synchronously on the writer thread through SQLite's own
//! progress handler (registered per statement and cleared before the
//! statement's `execute` returns), so the probes can never outlive the
//! write, never run on another thread, and never touch a later
//! statement.

#![forbid(unsafe_code)]

use std::os::raw::c_int;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rusqlite::{params, Connection, ErrorCode};

use crate::walk::ScanArena;

/// Throttle for save-progress emissions (seconds), as in the Python writer.
const SAVE_PROGRESS_INTERVAL: Duration = Duration::from_millis(80);

/// Rows per insert batch: the cancellation and progress boundary.
const INSERT_BATCH_SIZE: usize = 1000;

/// Entries between cancellation/progress checks of the stats fold
/// (2^16, like the Python writer).
const STATS_CHECK_EVERY: usize = 0x10_000;

/// SQLite VM instructions between progress-handler invocations (the
/// Python writer's `conn.set_progress_handler(handler, 50_000)`).
const PROGRESS_OPCODES: c_int = 50_000;

/// A writer failure.
#[derive(Debug)]
pub enum WriteError {
    /// The stop event was set before the commit (or interrupted a
    /// statement mid-flight).
    Cancelled,
    /// A SQLite failure unrelated to cancellation.
    Sqlite(rusqlite::Error),
    Io(std::io::Error),
    /// A path or name at the SQLite boundary is not strictly UTF-8 text
    /// (an unpaired UTF-16 surrogate).
    InvalidUtf8(String),
    /// A 64-bit folder-stats total overflowed.
    Overflow(String),
    /// A test-only failure injected before the commit.
    InjectedFailure(String),
    /// A Python callback (stop poll, phase progress, committed slot,
    /// pre-commit hook) raised.
    PythonError(pyo3::PyErr),
}

impl WriteError {
    fn overflow(what: &str) -> Self {
        WriteError::Overflow(format!(
            "folder stats total overflowed i64 while aggregating {what}"
        ))
    }
}

/// Per-phase wall times in seconds.
#[derive(Debug, Clone, Copy)]
pub struct PhaseTimings {
    /// Wall time of the walk, reported by the caller (the native walk
    /// runs separately).
    pub walk: f64,
    /// Entry and error inserts.
    pub insert: f64,
    /// The bottom-up stats fold and the stats inserts.
    pub stats: f64,
    /// The index statements.
    pub index: f64,
    /// The `COMMIT` itself.
    pub commit: f64,
    /// Closing the write connection (in-place rescan), or finalizing
    /// and renaming the private build file (fresh build).
    pub close: f64,
}

/// The outcome of [`write_snapshot`].
#[derive(Debug)]
pub struct WriteOutcome {
    /// True only once `COMMIT` succeeded; it is set before any
    /// post-commit callback runs, so a callback raising after the commit
    /// cannot make a durable database look uncommitted.  The Python
    /// facing contract reports the same fact through the `committed`
    /// slot callback; this field is read by the unit tests.
    #[allow(dead_code)]
    pub committed: bool,
    /// Per-phase wall times.
    pub phases: PhaseTimings,
}

/// Shared stop probe: `Ok(true)` once the stop event is set; an `Err`
/// (e.g. a Python exception raised by the poll) aborts the write with
/// that error.  Callable from any thread; the probe may briefly
/// re-acquire the Python GIL but must never hold a Rust lock while it
/// does.
pub type StopFn = Arc<dyn Fn() -> Result<bool, WriteError> + Send + Sync>;

/// Shared phase-progress sink `(phase, fraction, detail)`: the fraction
/// is clamped monotonic in `0..=1`; `detail` carries the phase timings
/// only for the final `("done", 1.0, ...)` emission.  Like [`StopFn`],
/// callable from any thread without a Rust lock held.
pub type ProgressFn =
    Arc<dyn Fn(&str, f64, Option<&PhaseTimings>) -> Result<(), WriteError> + Send + Sync>;

/// The probes that never fire (no stop event / no progress sink given).
#[cfg(test)]
pub fn inactive_stop() -> StopFn {
    Arc::new(|| Ok(false))
}

/// Monotonic progress emissions: every emitted fraction is at least the
/// largest fraction emitted before it (like the Python writer's
/// `emit`); the callbacks are only invoked when a sink is present.
pub struct EmitState {
    progress: Option<ProgressFn>,
    last_frac: Mutex<f64>,
}

impl EmitState {
    pub fn new(progress: Option<&ProgressFn>) -> Self {
        EmitState {
            progress: progress.cloned(),
            last_frac: Mutex::new(0.0),
        }
    }

    /// Emit `(phase, frac, detail)`, clamped monotonic like the Python
    /// writer's `emit` (`max(last, min(1.0, frac))`).
    pub fn emit(
        &self,
        phase: &str,
        frac: f64,
        detail: Option<&PhaseTimings>,
    ) -> Result<(), WriteError> {
        let clamped = {
            let mut last = self.last_frac.lock().unwrap_or_else(|p| p.into_inner());
            let c = (*last).max(frac.min(1.0));
            *last = c;
            c
        };
        match &self.progress {
            Some(p) => (p)(phase, clamped, detail),
            None => Ok(()),
        }
    }
}

/// Record `e` as the first progress-handler error of a watched statement.
fn record_errors(slot: &Mutex<Option<WriteError>>, e: WriteError) {
    if let Ok(mut slot) = slot.lock() {
        if slot.is_none() {
            *slot = Some(e);
        }
    }
}

/// Take the first progress-handler error of a watched statement (if any).
fn take_recorded(slot: &Mutex<Option<WriteError>>) -> Option<WriteError> {
    slot.lock().unwrap_or_else(|p| p.into_inner()).take()
}

/// Run one (possibly long) SQLite statement under SQLite's own progress
/// handler: every [`PROGRESS_OPCODES`] VM instructions the handler runs
/// **synchronously on this thread** and probes the stop event first (a
/// set stop or a raising probe aborts the statement and the write); it
/// then emits the throttled (80 ms) tick-based progress of `phase`
/// (mapped to the global fraction by `frac`), exactly like the Python
/// writer's `set_progress_handler` tick curve
/// `min(0.95, 1.0 - exp(-ticks / 40))`.
///
/// The stop probe is also checked synchronously *before* the statement
/// starts (short statements, `COMMIT` among them, run fewer than
/// [`PROGRESS_OPCODES`] VM instructions and would never reach a handler
/// tick).  The handler is cleared before `execute` returns, so it can
/// never interrupt a later statement of this write, can never outlive
/// it, and can never run on another thread.  A set stop is reported as
/// [`WriteError::Cancelled`] and a raising probe as the recorded error
/// (the exact Python exception type is preserved).
fn run_with_progress(
    conn: &Connection,
    sql: &str,
    phase: &'static str,
    frac: Arc<dyn Fn(f64) -> f64 + Send + Sync>,
    stop: &StopFn,
    emit: &Arc<EmitState>,
) -> Result<(), WriteError> {
    // Short statements (notably COMMIT) run fewer than PROGRESS_OPCODES
    // VM instructions: probe the stop event before starting them.
    check_stop(stop)?;
    let errors = Arc::new(Mutex::new(None::<WriteError>));
    let h_errors = Arc::clone(&errors);
    let stop = Arc::clone(stop);
    let emit = Arc::clone(emit);
    let mut last_emit = Instant::now();
    let mut ticks = 0usize;
    conn.progress_handler(
        PROGRESS_OPCODES,
        Some(move || {
            match (stop)() {
                Ok(true) => true,
                Err(e) => {
                    record_errors(&h_errors, e);
                    true
                }
                Ok(false) => {
                    ticks += 1;
                    let now = Instant::now();
                    if now.duration_since(last_emit) >= SAVE_PROGRESS_INTERVAL {
                        last_emit = now;
                        // The Python handler's tick curve:
                        // `min(0.95, 1.0 - exp(-ticks / 40))`.
                        let p = 0.95_f64
                            .min(1.0 - (-(ticks as f64 / 40.0)).exp());
                        if let Err(e) = emit.emit(phase, (frac)(p), None) {
                            record_errors(&h_errors, e);
                            return true;
                        }
                    }
                    false
                }
            }
        }),
    )
    .map_err(WriteError::Sqlite)?;
    let r = conn.execute(sql, []).map_err(|e| {
        if let Some(rec) = take_recorded(&errors) {
            rec
        } else if matches!(
            e,
            rusqlite::Error::SqliteFailure(err, _)
                if err.code == ErrorCode::OperationInterrupted
        ) {
            WriteError::Cancelled
        } else {
            WriteError::Sqlite(e)
        }
    });
    // The statement is finished: clear the handler before anything else
    // can run on this connection, so it can never fire during a later
    // statement of this write.
    let _ = conn.progress_handler(0, None::<fn() -> bool>);
    match r {
        Ok(_) => match take_recorded(&errors) {
            // The statement ran to completion, but the handler raised on
            // its last tick: the write still aborts with that error.
            Some(e) => Err(e),
            None => Ok(()),
        },
        Err(e) => Err(e),
    }
}

/// The writer connection's scanner PRAGMAs (the Python side's effective
/// settings on this host), applied before `BEGIN`.  Five of them
/// (`cache_size`, `busy_timeout`, `synchronous`, `foreign_keys`,
/// `wal_autocheckpoint`) are connection-local and can only be observed
/// on the active writer connection; `journal_mode` persists in the
/// database file and is visible on any reopened connection.
fn writer_pragmas(conn: &Connection) -> Result<(), WriteError> {
    // `execute_batch` (not `execute`) because `journal_mode` returns a
    // result row, which `execute` would reject.
    for pragma in [
        "PRAGMA cache_size = -65536",
        "PRAGMA journal_mode = WAL",
        "PRAGMA busy_timeout = 5000",
        "PRAGMA synchronous = FULL",
        "PRAGMA foreign_keys = OFF",
        "PRAGMA wal_autocheckpoint = 1000",
    ] {
        conn.execute_batch(pragma).map_err(WriteError::Sqlite)?;
    }
    Ok(())
}

/// The PRAGMAs of a fresh build: the destination is a private temp
/// file that gets renamed onto the target after the commit, so
/// durability may be relaxed during the build (an in-RAM journal, no
/// fsync, no lock traffic).  The in-RAM journal keeps the build
/// transactional: a mid-build failure still rolls back cleanly before
/// the temp file is removed.
fn fresh_build_pragmas(conn: &Connection) -> Result<(), WriteError> {
    for pragma in [
        "PRAGMA cache_size = -262144",
        "PRAGMA journal_mode = MEMORY",
        "PRAGMA busy_timeout = 5000",
        "PRAGMA synchronous = OFF",
        "PRAGMA foreign_keys = OFF",
        "PRAGMA temp_store = MEMORY",
        "PRAGMA locking_mode = EXCLUSIVE",
    ] {
        conn.execute_batch(pragma).map_err(WriteError::Sqlite)?;
    }
    Ok(())
}

/// Write the complete snapshot of `arena` to the SQLite database at
/// `db_path` in one transaction.
///
/// * `schema_tables` / `schema_indexes` are the caller's DDL (the
///   single source of truth); the table statements reset only the
///   snapshot tables and leave any other objects of an existing
///   database untouched.
/// * `stop` is probed at the batch boundaries of the insert phase,
///   every 65,536 entries of the stats fold, before each stats row
///   batch, (via SQLite's progress handler) during the index and commit
///   statements, and synchronously right before `COMMIT` (after the
///   `("commit", 0.94, ...)` emission and the `before_commit_hook`),
///   so a stop set by either of those callbacks still cancels a short
///   commit.
/// * `mark_committed` runs once the destination contains the committed
///   snapshot, before any post-commit progress emission.
/// * `fail_after_inserts` (test-only) aborts with
///   [`WriteError::InjectedFailure`] once that many entries were
///   inserted, before the commit.
/// * `before_commit_hook` (test-only) runs right before `COMMIT`.
pub fn write_snapshot(
    arena: &ScanArena,
    db_path: &Path,
    schema_tables: &[String],
    schema_indexes: &[String],
    walk_s: f64,
    stop: &StopFn,
    phase_progress: Option<&ProgressFn>,
    mark_committed: Option<&(dyn Fn() -> Result<(), WriteError> + Send + Sync)>,
    fail_after_inserts: Option<usize>,
    before_commit_hook: Option<&(dyn Fn() -> Result<(), WriteError> + Send + Sync)>,
) -> Result<WriteOutcome, WriteError> {
    let mut phases = PhaseTimings {
        walk: walk_s,
        insert: 0.0,
        stats: 0.0,
        index: 0.0,
        commit: 0.0,
        close: 0.0,
    };
    let emit = Arc::new(EmitState::new(phase_progress));
    // Existing files, including databases containing only views, retain their
    // identity and are updated under SQLite's normal transaction locks.
    let temp = if db_path.try_exists().map_err(WriteError::Io)? {
        None
    } else {
        let parent = db_path.parent().filter(|p| !p.as_os_str().is_empty());
        Some(tempfile::Builder::new()
            .prefix(".duplitree-scan-")
            .tempfile_in(parent.unwrap_or(Path::new(".")))
            .map_err(WriteError::Io)?)
    };
    let conn = Connection::open_with_flags(
        temp.as_ref().map_or(db_path, |file| file.path()),
        rusqlite::OpenFlags::SQLITE_OPEN_READ_WRITE,
    )
    .map_err(WriteError::Sqlite)?;
    if temp.is_some() {
        fresh_build_pragmas(&conn)?;
    } else {
        writer_pragmas(&conn)?;
    }
    conn.execute_batch("BEGIN").map_err(WriteError::Sqlite)?;
    for stmt in schema_tables {
        conn.execute(stmt, []).map_err(WriteError::Sqlite)?;
    }

    // --- insert phase: entries, then errors (0.0 -> 0.68) ---------
    let t_insert = {
        let t0 = Instant::now();
        emit.emit("insert", 0.0, None)?;
        let mut stmt = conn
            .prepare(
                "INSERT INTO entries (id, path, parent_id, name, is_dir, size, mtime) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            )
            .map_err(WriteError::Sqlite)?;
        let total = arena.entries.len();
        let mut last_emit = t0;
        let mut inserted = 0usize;
        for idx in 0..total {
            if idx % INSERT_BATCH_SIZE == 0 {
                // The Python writer checks the stop event before
                // each 1,000-row batch.
                check_stop(stop)?;
            }
            let e = &arena.entries[idx];
            let (path, name) = if e.parent.is_none() {
                // The root row: the empty path keeps the root name
                // the walk reported (strictly decoded).
                (String::new(), strict_utf8(&arena.root_name, "root name")?)
            } else {
                (
                    strict_utf8(arena.rel_u16(idx), "entry path")?,
                    strict_utf8(arena.name_u16(idx), "entry name")?,
                )
            };
            stmt.execute(params![
                (idx + 1) as i64,
                path,
                e.parent.map(|p| (p + 1) as i64),
                name,
                i64::from(e.is_dir),
                e.size,
                e.mtime,
            ])
            .map_err(WriteError::Sqlite)?;
            inserted += 1;
            if let Some(limit) = fail_after_inserts {
                if inserted >= limit {
                    return Err(WriteError::InjectedFailure(format!(
                        "injected failure after {inserted} entry inserts (test hook)"
                    )));
                }
            }
            if idx % INSERT_BATCH_SIZE == INSERT_BATCH_SIZE - 1 || idx == total - 1 {
                // End of a 1,000-row batch (or of all entries): the
                // Python writer emits when the batch closed the whole
                // table or the 80 ms throttle elapsed.
                let now = Instant::now();
                if idx == total - 1 || now.duration_since(last_emit) >= SAVE_PROGRESS_INTERVAL
                {
                    last_emit = now;
                    emit.emit(
                        "insert",
                        0.68 * (inserted as f64 / total.max(1) as f64),
                        None,
                    )?;
                }
            }
        }
        // The scan errors (strict UTF-8 conversion of the paths).
        let mut err_stmt = conn
            .prepare("INSERT INTO errors (path, message) VALUES (?1, ?2)")
            .map_err(WriteError::Sqlite)?;
        for (rel, message) in &arena.errors {
            let path = strict_utf8(rel, "error path")?;
            err_stmt
                .execute(params![path, message])
                .map_err(WriteError::Sqlite)?;
        }
        t0.elapsed().as_secs_f64()
    };
    phases.insert = t_insert;

    // --- stats phase: bottom-up fold, then the rows (0.68 -> 0.84)
    let t_stats = {
        let t0 = Instant::now();
        emit.emit("stats", 0.68, None)?;
        let n = arena.entries.len();
        // Directory arena index -> compact slot (assigned in entry
        // id order, so the slots are already in id order).
        let mut dir_slot: Vec<u32> = vec![u32::MAX; n];
        let mut dir_ids = Vec::with_capacity(arena.entries.iter().filter(|e| e.is_dir).count());
        let mut slot = 0u32;
        for (idx, e) in arena.entries.iter().enumerate() {
            if e.is_dir {
                dir_slot[idx] = slot;
                dir_ids.push((idx + 1) as i64);
                slot += 1;
            }
        }
        let num_dirs = dir_ids.len();
        // (files, subfolders, bytes) per directory slot.
        let mut totals: Vec<[i64; 3]> = vec![[0, 0, 0]; num_dirs];
        // Single reverse pass: descendants always carry higher ids,
        // so a folder is fully aggregated before it rolls up.
        // (The Python writer keeps one throttle clock across the
        // fold and the row inserts; `last_emit` mirrors it.)
        let mut last_emit = t0;
        // Ascending `processed` counter over the reversed arena
        // (the Python writer's `enumerate(reversed(entries))`): the
        // check interval and the progress fraction both count
        // entries processed, not the descending arena index.
        for (processed, idx) in (0..n).rev().enumerate() {
            if processed % STATS_CHECK_EVERY == 0 {
                check_stop(stop)?;
                if n > 0 {
                    let now = Instant::now();
                    if now.duration_since(last_emit) >= SAVE_PROGRESS_INTERVAL {
                        last_emit = now;
                        emit.emit(
                            "stats",
                            0.68 + 0.16 * (0.5 * (processed as f64 / n as f64)),
                            None,
                        )?;
                    }
                }
            }
            let e = &arena.entries[idx];
            let parent_idx = match e.parent {
                Some(parent_idx) => parent_idx,
                None => continue,
            };
            // Copy the child's totals before taking the parent's
            // mutable borrow (a directory's parent is always a
            // distinct entry, so the two slots never alias).
            let child = if e.is_dir {
                Some(totals[dir_slot[idx] as usize])
            } else {
                None
            };
            let parent = &mut totals[dir_slot[parent_idx] as usize];
            match child {
                Some([files, subfolders, bytes]) => {
                    parent[0] = parent[0]
                        .checked_add(files)
                        .ok_or_else(|| WriteError::overflow("files"))?;
                    let sub = subfolders
                        .checked_add(1)
                        .ok_or_else(|| WriteError::overflow("subfolders"))?;
                    parent[1] = parent[1]
                        .checked_add(sub)
                        .ok_or_else(|| WriteError::overflow("subfolders"))?;
                    parent[2] = parent[2]
                        .checked_add(bytes)
                        .ok_or_else(|| WriteError::overflow("bytes"))?;
                }
                None => {
                    parent[0] = parent[0]
                        .checked_add(1)
                        .ok_or_else(|| WriteError::overflow("files"))?;
                    parent[2] = parent[2]
                        .checked_add(e.size)
                        .ok_or_else(|| WriteError::overflow("bytes"))?;
                }
            }
        }
        emit.emit("stats", 0.68 + 0.16 * 0.5, None)?;
        // One row per directory, in ascending entry id order.
        let mut stmt = conn
            .prepare(
                "INSERT INTO stats (entry_id, files, subfolders, bytes) VALUES (?1, ?2, ?3, ?4)",
            )
            .map_err(WriteError::Sqlite)?;
        let total_rows = num_dirs;
        for s in 0..total_rows {
            if s % INSERT_BATCH_SIZE == 0 {
                check_stop(stop)?;
            }
            stmt.execute(params![dir_ids[s], totals[s][0], totals[s][1], totals[s][2]])
                .map_err(WriteError::Sqlite)?;
            let end = s + 1;
            if end == total_rows || s % INSERT_BATCH_SIZE == INSERT_BATCH_SIZE - 1 {
                if total_rows > 0 {
                    let now = Instant::now();
                    if end == total_rows || now.duration_since(last_emit) >= SAVE_PROGRESS_INTERVAL
                    {
                        last_emit = now;
                        emit.emit(
                            "stats",
                            0.68 + 0.16 * (0.5 + 0.5 * (end as f64 / total_rows as f64)),
                            None,
                        )?;
                    }
                }
            }
        }
        emit.emit("stats", 0.68 + 0.16, None)?;
        t0.elapsed().as_secs_f64()
    };
    phases.stats = t_stats;

    // --- index phase (0.84 -> 0.94) -------------------------------
    let t_index = {
        let t0 = Instant::now();
        emit.emit("index", 0.84, None)
            .map_err(|e| finish_rollback(&conn, true, e))?;
        let n_idx = schema_indexes.len().max(1) as f64;
        for (i, statement) in schema_indexes.iter().enumerate() {
            let frac = Arc::new(move |p: f64| 0.84 + 0.10 * ((i as f64 + p) / n_idx));
            run_with_progress(&conn, statement, "index", frac, stop, &emit)
                .map_err(|e| finish_rollback(&conn, true, e))?;
            emit.emit("index", 0.84 + 0.10 * ((i as f64 + 1.0) / n_idx), None)
                .map_err(|e| finish_rollback(&conn, true, e))?;
        }
        t0.elapsed().as_secs_f64()
    };
    phases.index = t_index;

    // --- meta ------------------------------------------------------
    let root_abs = strict_utf8(&arena.root_abs, "stored root path")?;
    conn.execute(
        "INSERT INTO meta (key, value) VALUES ('root', ?1)",
        params![root_abs],
    )
    .map_err(WriteError::Sqlite)?;
    conn.execute(
        "INSERT INTO meta (key, value) VALUES ('scanned_at', strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))",
        [],
    )
    .map_err(WriteError::Sqlite)?;

    // --- commit phase (0.94 -> 1.00) ------------------------------
    // All pre-commit steps (this emission, the hook, the stop probe
    // and the COMMIT itself) roll back on failure; a stop set by
    // any of the callbacks is caught by the synchronous probe right
    // before COMMIT, even for a COMMIT too short to reach a
    // progress-handler tick.
    emit.emit("commit", 0.94, None)
        .map_err(|e| finish_rollback(&conn, true, e))?;
    if let Some(hook) = before_commit_hook {
        hook().map_err(|e| finish_rollback(&conn, true, e))?;
    }
    check_stop(stop).map_err(|e| finish_rollback(&conn, true, e))?;
    let t_commit = {
        let t0 = Instant::now();
        let frac = Arc::new(|p: f64| 0.94 + 0.06 * p);
        run_with_progress(&conn, "COMMIT", "commit", frac, stop, &emit)
            .map_err(|e| finish_rollback(&conn, true, e))?;
        t0.elapsed().as_secs_f64()
    };
    phases.commit = t_commit;

    let t_close = Instant::now();
    if temp.is_some() {
        // The build committed to the main file. Set the reader's journal mode
        // and flush the file itself before publishing it.
        let mode: String = conn.query_row("PRAGMA journal_mode=WAL", [], |row| row.get(0))
            .map_err(WriteError::Sqlite)?;
        if mode != "wal" {
            return Err(WriteError::Io(std::io::Error::other("could not enable WAL")));
        }
        conn.close().map_err(|(_, e)| WriteError::Sqlite(e))?;
    } else {
        drop(conn);
    }
    if let Some(file) = temp {
        file.as_file().sync_all().map_err(WriteError::Io)?;
        // A second writer may have published while we built this snapshot.
        file.persist_noclobber(db_path).map_err(|e| WriteError::Io(e.error))?;
    }
    phases.close = t_close.elapsed().as_secs_f64();
    if let Some(mark) = mark_committed {
        mark()?;
    }
    emit.emit("commit", 1.0, None)?;
    emit.emit("done", 1.0, Some(&phases))?;
    Ok(WriteOutcome { committed: true, phases })
}

/// Best-effort rollback of a failed (pre-commit) write: the whole
/// rescan, schema reset included, is undone so the previous snapshot
/// stays intact.
fn finish_rollback(conn: &Connection, in_tx: bool, err: WriteError) -> WriteError {
    if in_tx {
        let _ = conn.execute_batch("ROLLBACK");
    }
    err
}

/// Probe the stop event: a set event cancels, a probe error aborts.
fn check_stop(stop: &StopFn) -> Result<(), WriteError> {
    match (stop)() {
        Ok(true) => Err(WriteError::Cancelled),
        Err(e) => Err(e),
        Ok(false) => Ok(()),
    }
}

/// Strict UTF-8 decoding of a UTF-16 buffer at the SQLite boundary: an
/// unpaired surrogate is an error (never a lossy U+FFFD replacement).
fn strict_utf8(units: &[u16], what: &str) -> Result<String, WriteError> {
    String::from_utf16(units).map_err(|_| {
        WriteError::InvalidUtf8(format!(
            "{what} is not valid UTF-16 text (unpaired surrogate)"
        ))
    })
}

// ---------------------------------------------------------------------------
// unit tests (temp-file databases, no GIL, no filesystem walk)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

    use crate::walk::RawEntry;

    fn u16s(s: &str) -> Vec<u16> {
        s.encode_utf16().collect()
    }

    /// Build a small arena: the root entry plus `entries`
    /// `(parent_index, rel_path, is_dir, size, mtime)` rows in id order
    /// (the root is index 0 / id 1).  `name_start` is the UTF-16 code
    /// unit offset of the name inside the relative path (zero for
    /// root-level entries), as the walk stores it.
    fn build_arena(
        root_name: &str,
        entries: &[(Option<usize>, &str, bool, i64, f64)],
        errors: &[(&str, &str)],
    ) -> ScanArena {
        let mut arena = ScanArena {
            root_abs: u16s("R"),
            root_name: u16s(root_name),
            path_u16: Vec::new(),
            entries: Vec::new(),
            errors: errors
                .iter()
                .map(|(p, m)| (u16s(p), m.to_string()))
                .collect(),
        };
        arena.entries.push(RawEntry {
            parent: None,
            path_start: 0,
            path_len: 0,
            name_start: 0,
            size: 0,
            mtime: 123.0,
            is_dir: true,
        });
        for (parent, rel, is_dir, size, mtime) in entries {
            let units = u16s(rel);
            let name_start = match units.iter().rposition(|&u| u == ('/' as u16)) {
                Some(pos) => (pos + 1) as u32,
                None => 0,
            };
            let path_start = arena.path_u16.len();
            arena.path_u16.extend_from_slice(&units);
            arena.entries.push(RawEntry {
                parent: *parent,
                path_start,
                path_len: units.len() as u32,
                name_start,
                size: if *is_dir { 0 } else { *size },
                mtime: *mtime,
                is_dir: *is_dir,
            });
        }
        arena
    }

    fn schema_tables() -> Vec<String> {
        vec![
            "DROP TABLE IF EXISTS entries".to_string(),
            "DROP TABLE IF EXISTS errors".to_string(),
            "DROP TABLE IF EXISTS stats".to_string(),
            "DROP TABLE IF EXISTS meta".to_string(),
            "CREATE TABLE entries (\
                id INTEGER PRIMARY KEY,\
                path TEXT UNIQUE NOT NULL,\
                parent_id INTEGER,\
                name TEXT NOT NULL,\
                is_dir INTEGER NOT NULL,\
                size INTEGER NOT NULL,\
                mtime REAL NOT NULL,\
                FOREIGN KEY (parent_id) REFERENCES entries (id)\
            )"
            .to_string(),
            "CREATE TABLE errors (path TEXT, message TEXT)".to_string(),
            "CREATE TABLE stats (\
                entry_id INTEGER PRIMARY KEY,\
                files INTEGER,\
                subfolders INTEGER,\
                bytes INTEGER\
            )"
            .to_string(),
            "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)".to_string(),
        ]
    }

    fn schema_indexes() -> Vec<String> {
        vec!["CREATE INDEX entries_parent_id ON entries (parent_id)".to_string()]
    }

    fn temp_db(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "duplitree-rust-writer-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("snap.sqlite")
    }

    fn cleanup(path: &Path) {
        let dir = path.parent().unwrap();
        let file = path.file_name().unwrap().to_string_lossy().into_owned();
        for suffix in ["", "-wal", "-shm"] {
            let _ = std::fs::remove_file(dir.join(format!("{file}{suffix}")));
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    /// The standard fixture mirrored from the Python snapshot tests:
    /// 15 entries (root + 14), root stats (7 files, 7 subfolders, 198
    /// bytes).  One-based entry ids: root 1, a 2, a/b 3, a/b/c 4,
    /// leaf.txt 5, a/b2.txt 6, one.txt 7, two.txt 8, sub 9,
    /// sub/three.txt 10, sub/deep 11, sub/deep/four.txt 12, empty 13,
    /// Pr\x{fc}fstatik 14, Bericht  doppelt.pdf 15.
    fn standard_arena() -> ScanArena {
        build_arena(
            "scanroot",
            &[
                (Some(0), "a", true, 0, 20.0),
                (Some(1), "a/b", true, 0, 21.0),
                (Some(2), "a/b/c", true, 0, 22.0),
                (Some(3), "a/b/c/leaf.txt", false, 5, 23.0),
                (Some(1), "a/b2.txt", false, 10, 24.0),
                (Some(0), "one.txt", false, 4, 25.0),
                (Some(0), "two.txt", false, 8, 26.0),
                (Some(0), "sub", true, 0, 27.0),
                (Some(8), "sub/three.txt", false, 16, 28.0),
                (Some(8), "sub/deep", true, 0, 29.0),
                (Some(10), "sub/deep/four.txt", false, 32, 30.0),
                (Some(0), "empty", true, 0, 31.0),
                (Some(0), "Pr\u{fc}fstatik", true, 0, 32.0),
                (Some(13), "Pr\u{fc}fstatik/Bericht  doppelt.pdf", false, 123, 33.0),
            ],
            &[],
        )
    }

    fn write_plain(arena: &ScanArena, db: &Path, stop: &StopFn) -> Result<WriteOutcome, WriteError> {
        write_snapshot(
            arena,
            db,
            &schema_tables(),
            &schema_indexes(),
            0.0,
            stop,
            None,
            None,
            None,
            None,
        )
    }

    fn no_stop() -> StopFn {
        inactive_stop()
    }

    /// The stop event is already set (a cancelled write).
    fn stopped() -> StopFn {
        Arc::new(|| Ok(true))
    }

    #[test]
    fn standard_fixture_writes_exactly_the_python_rows_and_stats() {
        let db = temp_db("standard");
        let arena = standard_arena();
        let outcome = write_snapshot(
            &arena,
            &db,
            &schema_tables(),
            &schema_indexes(),
            0.5,
            &no_stop(),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(outcome.committed);
        assert_eq!(outcome.phases.walk, 0.5);

        let conn = Connection::open(&db).unwrap();
        // Entries: root row and every field of the rows.
        let rows: Vec<(i64, String, Option<i64>, String, i64, i64, f64)> = conn
            .prepare(
                "SELECT id, path, parent_id, name, is_dir, size, mtime \
                 FROM entries ORDER BY id",
            )
            .unwrap()
            .query_map([], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, Option<i64>>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, i64>(4)?,
                    r.get::<_, i64>(5)?,
                    r.get::<_, f64>(6)?,
                ))
            })
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(rows.len(), 15);
        assert_eq!(
            rows[0],
            (
                1,
                "".to_string(),
                None,
                "scanroot".to_string(),
                1,
                0,
                123.0
            )
        );
        let leaf = rows.iter().find(|r| r.1 == "a/b/c/leaf.txt").unwrap();
        assert_eq!(leaf.2, Some(4), "leaf.txt sits under a/b/c (id 4)");
        assert_eq!(leaf.4, 0);
        assert_eq!(leaf.5, 5);
        assert_eq!(leaf.6, 23.0);
        let pdf = rows.iter().find(|r| r.1 == "Pr\u{fc}fstatik/Bericht  doppelt.pdf").unwrap();
        assert_eq!(
            pdf.3, "Bericht  doppelt.pdf",
            "the name is the UTF-16-sliced tail of the path"
        );

        // The stats rows: exact bottom-up totals per directory.
        let stats: Vec<(i64, i64, i64, i64)> = conn
            .prepare("SELECT entry_id, files, subfolders, bytes FROM stats ORDER BY entry_id")
            .unwrap()
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        let by_id = |id: i64| -> (i64, i64, i64) {
            let (_, f, s, b) = stats.iter().find(|s| s.0 == id).unwrap();
            (*f, *s, *b)
        };
        assert_eq!(stats.len(), 8, "8 directories incl. the root");
        assert_eq!(by_id(1), (7, 7, 198), "root stats");
        assert_eq!(by_id(2), (2, 2, 15), "a");
        assert_eq!(by_id(3), (1, 1, 5), "a/b");
        assert_eq!(by_id(4), (1, 0, 5), "a/b/c");
        assert_eq!(by_id(9), (2, 1, 48), "sub");
        assert_eq!(by_id(11), (1, 0, 32), "sub/deep");
        assert_eq!(by_id(13), (0, 0, 0), "empty folder");
        assert_eq!(by_id(14), (1, 0, 123), "Pr\u{fc}fstatik");

        // The meta rows.
        let meta: Vec<(String, String)> = conn
            .prepare("SELECT key, value FROM meta ORDER BY key")
            .unwrap()
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        let root = meta.iter().find(|(k, _)| k == "root").unwrap().1.clone();
        assert_eq!(root, "R", "the strictly decoded root_abs");
        let scanned_at = meta.iter().find(|(k, _)| k == "scanned_at").unwrap().1.clone();
        assert!(
            scanned_at.len() == 20 && scanned_at.ends_with('Z'),
            "scanned_at must be UTC ISO-8601, got {scanned_at:?}"
        );
        cleanup(&db);
    }

    #[test]
    fn unpaired_surrogate_is_rejected_at_the_sqlite_boundary() {
        // A file whose name carries a lone surrogate cannot reach
        // SQLite: the write fails before the commit (and the error
        // names the entry, not a U+FFFD replacement).
        let units = vec![0xD800, 0x61]; // lone high surrogate + 'a'
        let len = units.len() as u32;
        let arena = ScanArena {
            root_abs: u16s("R"),
            root_name: u16s("R"),
            path_u16: units,
            entries: vec![
                RawEntry {
                    parent: None,
                    path_start: 0,
                    path_len: 0,
                    name_start: 0,
                    size: 0,
                    mtime: 1.0,
                    is_dir: true,
                },
                RawEntry {
                    parent: Some(0),
                    path_start: 0,
                    path_len: len,
                    name_start: 0,
                    size: 1,
                    mtime: 2.0,
                    is_dir: false,
                },
            ],
            errors: Vec::new(),
        };
        let db = temp_db("surrogate");
        // A previous scan makes the rollback observable.
        let prev = standard_arena();
        write_plain(&prev, &db, &no_stop()).unwrap();
        let err = write_plain(&arena, &db, &no_stop()).unwrap_err();
        match &err {
            WriteError::InvalidUtf8(msg) => {
                assert!(msg.contains("not valid UTF-16"), "{msg}");
            }
            other => panic!("expected InvalidUtf8, got {other:?}"),
        }
        // The previous scan survived the failed rescan.
        let conn = Connection::open(&db).unwrap();
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM entries", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 15);
        cleanup(&db);
    }

    #[test]
    fn extra_table_of_an_existing_database_survives_the_rescan() {
        let db = temp_db("extra");
        let first = standard_arena();
        write_plain(&first, &db, &no_stop()).unwrap();
        // The user adds an object outside the snapshot schema.
        let conn = Connection::open(&db).unwrap();
        conn.execute_batch("CREATE TABLE extra (x INT); INSERT INTO extra VALUES (42);")
            .unwrap();
        conn.close().unwrap();
        let second = build_arena("scanroot", &[(Some(0), "one.txt", false, 4, 25.0)], &[]);
        write_plain(&second, &db, &no_stop()).unwrap();
        let conn = Connection::open(&db).unwrap();
        // The snapshot tables were reset to the new scan...
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM entries", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 2, "root + one.txt");
        // ...and the foreign object is untouched.
        let x: i64 = conn
            .query_row("SELECT x FROM extra", [], |r| r.get(0))
            .unwrap();
        assert_eq!(x, 42);
        cleanup(&db);
    }

    /// The root, one directory and `n_files` files in it (1200 files by
    /// default: enough for the 1,000-row failure hook to land inside the
    /// insert loop of a rescan).
    fn large_arena(n_files: usize) -> ScanArena {
        let names: Vec<String> = (0..n_files).map(|i| format!("sub/f{i:04}.txt")).collect();
        let rows: Vec<(Option<usize>, &str, bool, i64, f64)> = {
            let mut v = vec![(Some(0), "sub", true, 0, 90.0)];
            for (i, n) in names.iter().enumerate() {
                v.push((Some(1), n.as_str(), false, 1, 100.0 + i as f64));
            }
            v
        };
        build_arena("bigroot", &rows, &[])
    }

    #[test]
    fn injected_failure_after_1000_inserts_rolls_back_the_rescan() {
        let db = temp_db("inject");
        let big = large_arena(1200);
        // A good first write commits 1202 entries.
        write_plain(&big, &db, &no_stop()).unwrap();
        let before: i64 = {
            let conn = Connection::open(&db).unwrap();
            let c: i64 = conn
                .query_row("SELECT COUNT(*) FROM entries", [], |r| r.get(0))
                .unwrap();
            conn.close().unwrap();
            c
        };
        assert_eq!(before, 1202);
        // A rescan over the same (changed) tree aborts after 1,000
        // inserts: the transaction rolls back, the seeded rows survive.
        let big2 = large_arena(1200);
        let err = write_snapshot(
            &big2,
            &db,
            &schema_tables(),
            &schema_indexes(),
            0.0,
            &no_stop(),
            None,
            None,
            Some(1000),
            None,
        )
        .unwrap_err();
        assert!(
            matches!(err, WriteError::InjectedFailure(_)),
            "expected InjectedFailure, got {err:?}"
        );
        let conn = Connection::open(&db).unwrap();
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM entries", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, before, "the partial rescan must not leak rows");
        // A later healthy rescan still commits.
        drop(conn);
        write_plain(&big2, &db, &no_stop()).unwrap();
        let conn = Connection::open(&db).unwrap();
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM entries", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 1202);
        cleanup(&db);
    }

    #[test]
    fn fresh_destination_injected_failure_leaves_no_rows() {
        let db = temp_db("inject_fresh");
        let big = large_arena(1200);
        let err = write_snapshot(
            &big,
            &db,
            &schema_tables(),
            &schema_indexes(),
            0.0,
            &no_stop(),
            None,
            None,
            Some(1000),
            None,
        )
        .unwrap_err();
        assert!(matches!(err, WriteError::InjectedFailure(_)));
        // The rolled-back fresh database keeps none of the schema reset
        // (the tables created inside the transaction are gone too).
        let conn = Connection::open(&db).unwrap();
        let table: Option<String> = conn
            .query_row(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'entries'",
                [],
                |r| r.get(0),
            )
            .ok();
        assert!(table.is_none(), "the schema reset must roll back too");
        cleanup(&db);
    }

    #[test]
    fn cancelled_during_insert_rolls_back_and_preserves_the_old_scan() {
        let db = temp_db("cancel");
        let prev = standard_arena();
        write_plain(&prev, &db, &no_stop()).unwrap();
        // The stop event is already set: the writer stops at the very
        // first insert batch.
        let big = large_arena(1200);
        let err = write_plain(&big, &db, &stopped()).unwrap_err();
        assert!(matches!(err, WriteError::Cancelled), "{err:?}");
        let conn = Connection::open(&db).unwrap();
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM entries", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 15, "the previous scan must be intact");
        cleanup(&db);
    }

    #[test]
    fn phase_progress_is_monotonic_and_reports_the_phases() {
        let db = temp_db("phases");
        let calls: Arc<Mutex<Vec<(String, f64)>>> = Arc::new(Mutex::new(Vec::new()));
        let calls_cb = Arc::clone(&calls);
        let progress: ProgressFn = Arc::new(move |phase: &str, frac: f64, _detail| {
            calls_cb.lock().unwrap().push((phase.to_string(), frac));
            Ok(())
        });
        let arena = large_arena(5000);
        let outcome = write_snapshot(
            &arena,
            &db,
            &schema_tables(),
            &schema_indexes(),
            0.25,
            &no_stop(),
            Some(&progress),
            None,
            None,
            None,
        )
        .unwrap();
        assert!(outcome.committed);
        assert!(outcome.phases.insert > 0.0);
        assert!(outcome.phases.commit > 0.0);
        let log = calls.lock().unwrap().clone();
        // Monotonic overall (the clamped fractions never decrease).
        let mut last = 0.0_f64;
        for (_, frac) in &log {
            assert!(*frac >= last - 1e-9, "fraction decreased: {log:?}");
            last = *frac;
        }
        // The phase order and the fixed boundaries are respected.
        let phases_seen: Vec<&str> = log.iter().map(|(p, _)| p.as_str()).collect();
        let first = |p: &str| phases_seen.iter().position(|q| *q == p).unwrap();
        assert!(first("insert") < first("stats"));
        assert!(first("stats") < first("index"));
        assert!(first("index") < first("commit"));
        assert_eq!(*phases_seen.last().unwrap(), "done");
        assert!(log.last().unwrap().1 >= 1.0);
        // The commit phase starts at 0.94 and ends at 1.0.
        let commit = log
            .iter()
            .filter(|(p, _)| p == "commit")
            .map(|(_, f)| *f)
            .collect::<Vec<_>>();
        assert!((commit.first().unwrap() - 0.94).abs() < 1e-9);
        assert!((commit.last().unwrap() - 1.0).abs() < 1e-9);
        cleanup(&db);
    }

    #[test]
    fn before_commit_hook_and_mark_committed_run_around_the_commit() {
        let db = temp_db("hooks");
        let committed = Arc::new(AtomicUsize::new(0));
        let hook_order = Arc::new(Mutex::new(Vec::<String>::new()));
        let mark = {
            let committed = Arc::clone(&committed);
            move || {
                committed.fetch_add(1, AtomicOrdering::SeqCst);
                Ok(())
            }
        };
        let hook = {
            let hook_order = Arc::clone(&hook_order);
            move || {
                hook_order.lock().unwrap().push("hook".to_string());
                Ok(())
            }
        };
        let progress: ProgressFn = Arc::new({
            let hook_order = Arc::clone(&hook_order);
            move |phase: &str, frac: f64, _detail| {
                if phase == "commit" && (frac - 1.0).abs() < 1e-9 {
                    hook_order.lock().unwrap().push(format!("commit-{frac}"));
                }
                Ok(())
            }
        });
        let arena = standard_arena();
        let outcome = write_snapshot(
            &arena,
            &db,
            &schema_tables(),
            &schema_indexes(),
            0.0,
            &no_stop(),
            Some(&progress),
            Some(&mark),
            None,
            Some(&hook),
        )
        .unwrap();
        assert!(outcome.committed);
        assert_eq!(committed.load(AtomicOrdering::SeqCst), 1);
        // Order: the pre-commit hook, then the durable commit, then the
        // ("commit", 1.0) emission.
        let order = hook_order.lock().unwrap().clone();
        let hook_pos = order.iter().position(|s| s == "hook").unwrap();
        let commit_pos = order.iter().position(|s| s.starts_with("commit-")).unwrap();
        assert!(hook_pos < commit_pos, "{order:?}");
        cleanup(&db);
    }

    #[test]
    fn progress_callback_error_during_commit_still_reports_committed() {
        // The writer cannot return both an error and committed=true; the
        // contract is that the durable flag is set (via mark_committed)
        // before the post-commit emission fails.
        let db = temp_db("postcommit");
        let committed = Arc::new(AtomicUsize::new(0));
        let mark = {
            let committed = Arc::clone(&committed);
            move || {
                committed.fetch_add(1, AtomicOrdering::SeqCst);
                Ok(())
            }
        };
        let progress: ProgressFn = {
            let committed = Arc::clone(&committed);
            Arc::new(move |phase: &str, frac: f64, _detail| {
                if phase == "commit" && frac >= 1.0 {
                    // The commit already ran when this callback runs:
                    // the durable flag must be set right now, not only
                    // after the error propagates.
                    assert_eq!(
                        committed.load(AtomicOrdering::SeqCst),
                        1,
                        "committed must be set inside the raising callback"
                    );
                    Err(WriteError::PythonError(pyo3::PyErr::new::<
                        pyo3::exceptions::PyRuntimeError,
                        _,
                    >("boom")))
                } else {
                    Ok(())
                }
            })
        };
        let arena = standard_arena();
        let err = write_snapshot(
            &arena,
            &db,
            &schema_tables(),
            &schema_indexes(),
            0.0,
            &no_stop(),
            Some(&progress),
            Some(&mark),
            None,
            None,
        )
        .unwrap_err();
        assert!(matches!(err, WriteError::PythonError(_)), "{err:?}");
        assert_eq!(
            committed.load(AtomicOrdering::SeqCst),
            1,
            "committed must be recorded before the post-commit callback"
        );
        // And the database is fully readable.
        let conn = Connection::open(&db).unwrap();
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM entries", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 15);
        cleanup(&db);
    }

    #[test]
    fn writer_connection_pragmas_match_the_spec() {
        // The connection-local PRAGMAs (cache_size, busy_timeout,
        // synchronous, foreign_keys, wal_autocheckpoint) exist only on
        // the active writer connection: apply the writer's pragma block
        // (the same code path write_snapshot uses) to a live connection
        // and read the values back from it.
        let db = temp_db("pragma");
        let conn = Connection::open(&db).unwrap();
        writer_pragmas(&conn).unwrap();
        let value = |sql: &str| {
            conn.query_row(sql, [], |r| r.get::<_, i64>(0)).unwrap()
        };
        assert_eq!(value("PRAGMA cache_size"), -65536);
        assert_eq!(value("PRAGMA busy_timeout"), 5000);
        assert_eq!(value("PRAGMA synchronous"), 2, "synchronous = FULL");
        assert_eq!(value("PRAGMA foreign_keys"), 0);
        assert_eq!(value("PRAGMA wal_autocheckpoint"), 1000);
        let mode: String = conn
            .query_row("PRAGMA journal_mode", [], |r| r.get(0))
            .unwrap();
        assert_eq!(mode, "wal");
        drop(conn);
        // journal_mode is the one file-level setting: it persists and is
        // visible on a reopened connection.
        let conn = Connection::open(&db).unwrap();
        let mode: String = conn
            .query_row("PRAGMA journal_mode", [], |r| r.get(0))
            .unwrap();
        assert_eq!(mode, "wal");
        cleanup(&db);
    }

    #[test]
    fn fresh_build_pragmas_match_the_spec() {
        // The connection-local PRAGMAs of the fresh build exist only on
        // the active build connection: apply the fresh pragma block (the
        // same code path write_snapshot uses) to a live connection and
        // read the values back from it.
        let db = temp_db("fresh_pragma");
        let conn = Connection::open(&db).unwrap();
        fresh_build_pragmas(&conn).unwrap();
        let value = |sql: &str| {
            conn.query_row(sql, [], |r| r.get::<_, i64>(0)).unwrap()
        };
        assert_eq!(value("PRAGMA cache_size"), -262144);
        assert_eq!(value("PRAGMA busy_timeout"), 5000);
        assert_eq!(value("PRAGMA synchronous"), 0, "synchronous = OFF");
        assert_eq!(value("PRAGMA foreign_keys"), 0);
        assert_eq!(value("PRAGMA temp_store"), 2, "temp_store = MEMORY");
        let lock: String = conn
            .query_row("PRAGMA locking_mode", [], |r| r.get(0))
            .unwrap();
        assert_eq!(lock, "exclusive", "locking_mode = EXCLUSIVE");
        let mode: String = conn
            .query_row("PRAGMA journal_mode", [], |r| r.get(0))
            .unwrap();
        assert_eq!(mode, "memory", "journal_mode = MEMORY (in-RAM)");
        drop(conn);
        cleanup(&db);
    }

    #[test]
    fn fresh_build_leaves_a_wal_database_and_no_leftovers() {
        // A fresh destination is built through the private temp file and
        // renamed onto the target: the destination must open in WAL mode
        // (the readers' journal mode), carry the full snapshot, and no
        // build temp file may survive next to it.
        let db = temp_db("fresh_handoff");
        let arena = standard_arena();
        let outcome = write_plain(&arena, &db, &no_stop()).unwrap();
        assert!(outcome.committed);
        let conn = Connection::open(&db).unwrap();
        let mode: String = conn
            .query_row("PRAGMA journal_mode", [], |r| r.get(0))
            .unwrap();
        assert_eq!(mode, "wal", "the destination opens in WAL mode");
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM entries", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 15);
        drop(conn);
        // No build temp file (or sidecar) may be left next to the target.
        let mut files = std::fs::read_dir(db.parent().unwrap()).unwrap();
        assert_eq!(files.next().unwrap().unwrap().path(), db);
        assert!(files.next().is_none());
        // The rescan over the committed snapshot still commits (in
        // place, over the same file).
        write_plain(&arena, &db, &no_stop()).unwrap();
        cleanup(&db);
    }

    #[test]
    fn fresh_build_preserves_similarly_named_files() {
        let db = temp_db("neighbors");
        let neighbor = db.with_file_name("snap.sqlite.write-99999");
        std::fs::write(&neighbor, b"user data").unwrap();
        write_plain(&standard_arena(), &db, &no_stop()).unwrap();
        assert_eq!(std::fs::read(neighbor).unwrap(), b"user data");
        cleanup(&db);
    }

    #[test]
    fn stop_seen_by_the_progress_machinery_cancels_and_rolls_back() {
        let db = temp_db("longstmt");
        // A good first write commits the standard fixture (15 entries).
        let prev = standard_arena();
        write_plain(&prev, &db, &no_stop()).unwrap();
        // The stop probe reports true from its 15th invocation on: the
        // first 14 are the deterministic pre-statement checks (11 insert
        // batch boundaries, the stats fold, the stats rows, and the
        // synchronous pre-statement check of the long index statement)
        // and all of them still pass; the 15th is the first
        // progress-handler tick inside the index statement, which
        // interrupts it.  Whichever of the two later paths (a handler
        // tick or the pre-COMMIT check) trips the probe, the write must
        // abort before the commit and roll back.
        let probes = Arc::new(AtomicUsize::new(0));
        let stop: StopFn = {
            let probes = Arc::clone(&probes);
            Arc::new(move || Ok(probes.fetch_add(1, AtomicOrdering::SeqCst) >= 14))
        };
        // 10,000 files: the CREATE INDEX statement runs far more than
        // 50,000 VM instructions, so the handler gets several ticks.
        let big = large_arena(10_000);
        let err = write_plain(&big, &db, &stop).unwrap_err();
        assert!(matches!(err, WriteError::Cancelled), "{err:?}");
        let conn = Connection::open(&db).unwrap();
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM entries", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 15, "the previous scan must be intact");
        cleanup(&db);
    }
}
