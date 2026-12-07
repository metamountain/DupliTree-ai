"""Snapshot scanner: the native (Rust) filesystem walk into a SQLite database.

This module is the scan layer of Duplitree AI and has no Qt dependency.
A scan of ``root`` produces a SQLite database at ``db_path`` with four
tables:

* ``entries``  - one row per file or folder, paths relative to the root
  with ``/`` as separator (the root itself has the empty path),
* ``errors``   - paths that could not be read (with a message),
* ``stats``    - recursive folder totals (files, subfolders, bytes) for
  every directory,
* ``meta``     - scan metadata (``root`` and ``scanned_at``).

The walk and the database write both run in the native scanner module
``_duplitree_scan``: a breadth-first Win32 walk (all top-level folders
complete before any subfolder is entered; entry ids assigned in
deterministic order, level then casefolded name) and a transactional
SQLite writer.  Rescanning into an existing database replaces the
previous content in a single transaction, so a cancelled or failed
rescan leaves the old snapshot intact.  ``_duplitree_scan`` is a hard
dependency. The Everything index scanner writes its
database through the shared :func:`_write_snapshot_body` path, so the
schema and the writer's single-transaction contract stay identical for
both scanners.
"""

from __future__ import annotations

import array
import logging
import math
import os
import sqlite3
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import _duplitree_scan as native

from duplitree.execute.paths import BIN_NAME, OLD_BIN_NAME

_log = logging.getLogger("duplitree.snapshot")

__all__ = [
    "Entry",
    "EntryArrays",
    "FolderStats",
    "LiveProgress",
    "ScanCancelled",
    "SKIP_DIRS",
    "SKIP_FILES",
    "Snapshot",
    "default_worker_count",
    "scan",
]

#: Directory names that are never scanned (compared case-insensitively).
#: The app's bin folder is the in-tree home of removed items for a
#: volume-root scan (the root has no parent on its volume), so scans and
#: empty-folder detection must never list it or show it as an empty
#: folder.  Both the current name and the pre-rename name are skipped:
#: an old folder on a volume the start-up migration did not reach must
#: not show up in a scan either.
SKIP_DIRS = {
    ".synologyworkingdirectory",
    "@eadir",
    "#recycle",
    "$recycle.bin",
    "duplitree-bin",
    "duplikill-bin",
    BIN_NAME,
    OLD_BIN_NAME,
}

#: File names that are never scanned (compared case-insensitively).
SKIP_FILES = {"desktop.ini", "thumbs.db"}


def _is_junction(entry) -> bool:
    """``entry.is_junction()`` on Windows, a no-op on other platforms.

    ``os.DirEntry.is_junction`` only exists on Windows (3.12+); a junction
    reports ``is_dir() == True`` even with ``follow_symlinks=False``, so
    Windows must keep the check.  Symlinks are caught separately by
    ``is_symlink`` everywhere.
    """
    return os.name == "nt" and entry.is_junction()


def _skip_dir_name(name: str) -> bool:
    """True if ``name`` (lowered) is a never-scanned directory."""
    return name in SKIP_DIRS


#: ``progress`` is called at most once per this many scanned entries.
PROGRESS_INTERVAL = 200

#: Flush the entry buffer to SQLite every this many rows.
_BATCH_SIZE = 1000

#: Tuning pragmas for a scan connection.  ``journal_mode=WAL`` keeps the
#: previous snapshot readable by other connections while the rescan
#: transaction is open (the single writer commits it in one go); the mode
#: persists in the database file, which stays a plain single file between
#: scans (the journal is checkpointed and removed when the connection
#: closes).
_SCAN_PRAGMAS = ("PRAGMA cache_size = -65536", "PRAGMA journal_mode=WAL")

# Executed one statement at a time inside the scan transaction
# (``Connection.executescript`` would commit the open transaction and
# break the atomic rescan).
_SCHEMA_TABLES = (
    "DROP TABLE IF EXISTS entries",
    "DROP TABLE IF EXISTS errors",
    "DROP TABLE IF EXISTS stats",
    "DROP TABLE IF EXISTS meta",
    """
    CREATE TABLE entries (
        id INTEGER PRIMARY KEY,
        path TEXT UNIQUE NOT NULL,
        parent_id INTEGER,
        name TEXT NOT NULL,
        is_dir INTEGER NOT NULL,
        size INTEGER NOT NULL,
        mtime REAL NOT NULL,
        FOREIGN KEY (parent_id) REFERENCES entries (id)
    )
    """,
    "CREATE TABLE errors (path TEXT, message TEXT)",
    """
    CREATE TABLE stats (
        entry_id INTEGER PRIMARY KEY,
        files INTEGER,
        subfolders INTEGER,
        bytes INTEGER
    )
    """,
    "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)",
)

_SCHEMA_INDEXES = (
    "CREATE INDEX entries_parent_id ON entries (parent_id)",
)

class ScanCancelled(Exception):
    """Raised when the stop event is set while a scan is running."""


@dataclass(frozen=True)
class Entry:
    """One file or folder of a snapshot.

    ``path`` is relative to the scan root, ``/``-separated, ``""`` for the
    root itself.  ``size`` is 0 for directories; both files and directories
    are stat'ed without following symlinks.
    """

    id: int
    path: str
    parent_id: int | None
    name: str
    is_dir: bool
    size: int
    mtime: float


@dataclass(frozen=True)
class FolderStats:
    """Recursive totals below a folder (the folder itself is not counted)."""

    files: int
    subfolders: int
    bytes: int


def default_worker_count() -> int:
    """Default number of walk threads: one (the serial walk).

    A larger pool can still be requested with ``workers > 1``: the native
    walk then runs a fixed pool of worker threads with the same
    deterministic per-level entry order as the serial walk.
    """
    return 1




def _copy_state(state: dict) -> dict:
    """A private copy of a progress state (the walk keeps updating the maps).

    The top-level dict and every per-folder mapping are copied; the nested
    level-2 mappings get a one-level copy, which is all the structure has.
    """
    out = dict(state)
    for key in ("top", "top_files", "top_done", "top_depth", "top_wave"):
        if key in out:
            out[key] = dict(out[key])
    for key in ("sub", "sub_files", "sub_done"):
        if key in out:
            out[key] = {parent: dict(folders) for parent, folders in out[key].items()}
    return out


class LiveProgress:
    """~10 Hz, thread-safe publisher of progress states over a queue.

    The walk (any thread) calls :meth:`publish` at its progress marks with
    the same state dict it hands to ``tree_progress``; at most one state is
    handed to the consumer per ``interval`` (default 0.1 s, i.e. 10 Hz).
    ``force=True`` bypasses the throttle for milestone states: the moment
    the top-level folder list is complete and the end of the scan.  The
    consumer receives copies (see :func:`_copy_state`), so it may keep a
    state without racing the walk's in-place counter updates.  The class
    only uses a ``queue.Queue`` and a timestamp: no per-file signals ever
    cross the thread boundary.
    """

    def __init__(self, out, interval: float = 0.1) -> None:
        self.out = out
        self.interval = max(0.0, interval)
        self._last = float("-inf")

    def publish(self, state: dict, force: bool = False) -> None:
        """Queue ``state`` unless the throttle suppresses it."""
        now = time.monotonic()
        if not force and now - self._last < self.interval:
            return
        self._last = now
        self.out.put(_copy_state(state))


def _preflight_destination(path: str) -> None:
    """Check writability before walking, without leaving an empty target."""
    if not os.path.lexists(path):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_TEMPORARY)
        except FileExistsError:
            pass  # Another writer created the destination. Validate it below.
        except OSError as exc:
            raise sqlite3.OperationalError(str(exc)) from exc
        else:
            os.close(fd)
            return
    uri = Path(path).absolute().as_uri() + "?mode=rw"
    conn = sqlite3.connect(uri, uri=True, isolation_level=None)
    try:
        for pragma in _SCAN_PRAGMAS:
            conn.execute(pragma)
        conn.execute("BEGIN")
        for statement in _SCHEMA_TABLES:
            conn.execute(statement)
    finally:
        conn.close()  # Rolls back the preflight DDL.


def scan(root: str, db_path: str, progress=None, stop=None,
         tree_progress=None, workers=None,
         progress_queue=None, phase_progress=None,
         background_write: bool = False) -> "Snapshot":
    """Scan ``root`` into the SQLite database at ``db_path``.

    The walk and the write run in the native scanner (``_duplitree_scan``):
    a breadth-first Win32 walk that never follows symlinks or junctions
    (they are recorded as ``skipped link`` errors), drops the
    :data:`SKIP_DIRS` / :data:`SKIP_FILES` names case-insensitively, and a
    transactional SQLite writer with the same single-transaction contract
    as the old Python writer (a cancel or failure before the commit rolls
    the whole rescan back and keeps the previous snapshot; a failure after
    the commit keeps the new snapshot live).

    ``progress(n_entries, current_rel_path)`` is called at most once per
    :data:`PROGRESS_INTERVAL` entries, if given.  If the ``stop`` event
    (a ``threading.Event``) is set, :class:`ScanCancelled` is raised.
    ``tree_progress`` and ``progress_queue`` are accepted for the index
    scanners' callback shape; the native walk does not emit per-level tree
    states, so they are not called by a filesystem scan.

    With ``workers > 1`` (the default is one thread, see
    :func:`default_worker_count`) the native walk runs a pool of worker
    threads; the entry order within a level is deterministic (casefolded
    name, ties broken by the raw name), so the result is identical to the
    serial walk.  ``workers=1`` forces the serial walk.

    If ``db_path`` already exists, its content is replaced by this scan.
    Returns a :class:`Snapshot` over the written database.

    With ``background_write=True`` the function returns as soon as the
    walk finished: the :class:`Snapshot` then carries the compact in
    memory result in :attr:`Snapshot.arrays` (an :class:`EntryArrays`), a
    daemon thread writes the database with the same single-transaction
    contract, and the thread sets :attr:`Snapshot.write_done` once the
    write finished: a commit failure lands in :attr:`Snapshot.write_error`
    with the previous snapshot intact and the arrays kept, while a failure
    after the commit keeps the new snapshot as the live one and reports no
    error.  Callers may read the arrays while the write runs and switch to
    the database once ``write_done`` is set; the database only shows the
    new scan from that point on (before, a rescanned file still holds the
    previous snapshot).
    """
    root_abs = os.path.abspath(root)
    if workers is None:
        workers = default_worker_count()
    workers = max(1, int(workers))
    _log.info(
        "Scanner: rust native filesystem walk of %s (%d worker threads)",
        root_abs, workers,
    )
    db_path_str = os.path.abspath(db_path)
    root_lstat = os.lstat(root_abs)
    if not (root_lstat.st_mode & 0o170000) == 0o040000:
        raise NotADirectoryError(f"scan root is not a directory: {root_abs}")
    root_name = os.path.basename(root_abs) or root_abs
    _preflight_destination(db_path_str)
    if stop is not None and stop.is_set():
        raise ScanCancelled("scan stopped before completion")
    t_walk0 = time.perf_counter()
    try:
        result = native.walk_native(
            root_abs, root_name, root_lstat.st_mtime,
            workers=workers, stop_event=stop, progress_cb=progress,
        )
    except native.NativeScanCancelled as exc:
        raise ScanCancelled("scan stopped before completion") from exc
    t_walk = time.perf_counter() - t_walk0
    if background_write:
        # RAM-first: hand back the compact in-memory result now; a
        # daemon thread writes the database (the same
        # single-transaction contract) while the caller works on the
        # arrays.
        arrays = EntryArrays(result)
        snap = Snapshot(db_path_str)
        write_done = threading.Event()
        snap.arrays = arrays
        snap.write_done = write_done
        _log.info(
            "RAM-first rust scan of %s: %d entries, database write "
            "runs in the background", root_abs, len(result),
        )

        def _write_native_db_background() -> None:
            failed: "BaseException | None" = None
            committed: "list[bool]" = [False]
            try:
                phases = native.write_native(
                    result, db_path_str,
                    list(_SCHEMA_TABLES), list(_SCHEMA_INDEXES),
                    walk_s=t_walk, stop_event=stop,
                    phase_progress=phase_progress,
                    committed=committed,
                )
                _log.info(
                    "Background DB write for %s: insert %.3f s, "
                    "stats %.3f s, index %.3f s, commit %.3f s "
                    "(%d entries)",
                    root_abs, phases["insert"], phases["stats"],
                    phases["index"], phases["commit"],
                    len(arrays),
                )
            except native.NativeScanCancelled:
                failed = ScanCancelled("scan stopped before completion")
            except BaseException as exc:
                failed = exc
            finally:
                try:
                    if failed is not None and not committed[0]:
                        snap.write_error = failed
                        _log.error(
                            "Background DB write of %s failed: %s "
                            "(the previous snapshot is intact, the "
                            "in-memory result is kept)", db_path_str,
                            failed,
                        )
                    elif failed is not None:
                        _log.warning(
                            "Background DB write of %s committed, "
                            "then a progress callback raised: %s "
                            "(the new snapshot is the live one)",
                            db_path_str, failed,
                        )
                except Exception:
                    # A logging or cleanup failure must never block the
                    # completion signal below.
                    pass
                finally:
                    # Signal completion before releasing the arrays so a
                    # reader that started before the handoff keeps its
                    # buffers (EntryArrays captures its columns at the
                    # start of each operation).
                    write_done.set()
                    if failed is None or committed[0]:
                        arrays.release()

        threading.Thread(
            target=_write_native_db_background,
            name="Snapshot DB write", daemon=True,
        ).start()
        return snap
    try:
        phases = native.write_native(
            result, db_path_str,
            list(_SCHEMA_TABLES), list(_SCHEMA_INDEXES),
            walk_s=t_walk, stop_event=stop, phase_progress=phase_progress,
        )
    except native.NativeScanCancelled as exc:
        raise ScanCancelled("scan stopped before completion") from exc
    _log.info(
        "Scan phases for %s: walk %.3f s, insert %.3f s, stats %.3f s, "
        "index %.3f s, commit %.3f s, close %.3f s (total %.3f s, %d entries)",
        root_abs, phases["walk"], phases["insert"], phases["stats"],
        phases["index"], phases["commit"], phases["close"],
        sum(phases.values()),
        len(result),
    )
    return Snapshot(db_path_str)


def _progress_state(seen: int, total_bytes: int, level: int,
                    top: dict[str, int],
                    sub: dict[str, dict[str, int]],
                    files: int = 0,
                    top_files: dict[str, int] | None = None,
                    sub_files: dict[str, dict[str, int]] | None = None,
                    top_done: dict[str, bool] | None = None,
                    sub_done: dict[str, dict[str, bool]] | None = None,
                    top_complete: bool = False,
                    scan_done: bool = False,
                    top_depth: dict[str, int] | None = None,
                    top_wave: dict[str, float] | None = None,
                    wave_frac: float | None = None) -> dict:
    """The plain dict handed to ``tree_progress`` callbacks.

    ``top`` and ``sub`` are the counters' live state: a callback that
    keeps the state must copy them before the call returns (the counters
    keep updating them as the scan goes on).  ``top_depth`` maps each top
    folder to the deepest level a subfolder of it sits at (the frontier
    needs to pass that level for the folder to be complete); progress
    views use the ``level`` / ``top_depth`` ratio to show how far the walk
    has moved into a folder that is not done yet.  ``top_wave`` maps each
    top folder to how far the wave in flight has gone (the share of the
    folder's directories of the level being listed that have reported),
    and ``wave_frac`` the same share for the whole wave (all top folders
    pooled); views interpolate the ratios with them so a long level wave
    still moves continuously.  The extra per-folder counters (files, done
    flags, depths, wave shares) default to empty when the caller does not
    track them (e.g. the Everything index walk), which keeps the state
    layout uniform for consumers.
    """
    return {
        "entries": seen,
        "bytes": total_bytes,
        "files": files,
        "level": level,
        "top": top,
        "sub": sub,
        "top_files": {} if top_files is None else top_files,
        "sub_files": {} if sub_files is None else sub_files,
        "top_done": {} if top_done is None else top_done,
        "sub_done": {} if sub_done is None else sub_done,
        "top_depth": {} if top_depth is None else top_depth,
        "top_wave": {} if top_wave is None else top_wave,
        "wave_frac": wave_frac,
        "top_complete": top_complete,
        "scan_done": scan_done,
    }


def ro_uri(path: str) -> str:
    """The read-only file URI of the snapshot database at ``path``.

    Absolute and percent-encoded, so a name with ``#`` (or ``?`` or a
    space) is read as part of the file name, never as a URI fragment,
    query or option.  Every read-only open of a snapshot uses it.
    """
    return Path(path).resolve().as_uri() + "?mode=ro"


def _counts_file() -> str:
    from duplitree.platform import app_data_dir
    return str(app_data_dir() / "scan_counts.json")


def remember_entries(folder: str, count: int, path: str | None = None) -> None:
    """Store the entry count of a finished scan of ``folder``; errors are ignored.

    The read-modify-replace is serialized on a lock file and written
    through a unique temporary file, so concurrent scans of different
    folders never lose each other's counts or leave a broken file.
    """
    import json
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        return
    target = path or _counts_file()
    key = os.path.normcase(os.path.abspath(folder))
    try:
        directory = os.path.dirname(target)
        if directory:
            os.makedirs(directory, exist_ok=True)
        lock = os.open(target + ".lock", os.O_RDWR | os.O_CREAT, 0o666)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock, msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX)
            data = {}
            try:
                with open(target, encoding="utf-8") as fh:
                    data = json.load(fh)
                if not isinstance(data, dict):
                    data = {}
            except (OSError, ValueError):
                data = {}
            data[key] = count
            directory = os.path.dirname(target) or "."
            fd, tmp = tempfile.mkstemp(dir=directory, prefix=".scan-counts-", suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh)
                fh.flush()
                os.fsync(fh.fileno())
            try:
                os.replace(tmp, target)
            except OSError:
                # Do not leave the temporary file behind on failure.
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
        finally:
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(lock, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(lock, fcntl.LOCK_UN)
            finally:
                os.close(lock)
    except OSError:
        _log.debug("Could not store the scan count of %s", folder, exc_info=True)


def _volume_root(folder_abs: str) -> str | None:
    """The volume root of ``folder_abs`` if it *is* a volume root.

    Recognised on Windows are drive roots (``D:\\`` or ``D:/``) and UNC
    share roots (``\\\\server\\share``); on macOS the filesystem root
    ``/`` and the mount points of external volumes
    (``/Volumes/<name>``).  Deeper paths return ``None``.
    """
    if sys.platform == "darwin":
        normalized = folder_abs.replace(os.sep, "/")
        if normalized == "/":
            return "/"
        if normalized.startswith("/Volumes/"):
            rest = normalized[len("/Volumes/"):].rstrip("/")
            if rest and "/" not in rest:
                return "/Volumes/" + rest
        return None
    normalized = folder_abs.replace("/", os.sep)
    drive, rest = os.path.splitdrive(normalized)
    if drive.startswith("\\") and rest in ("", os.sep):
        return drive + os.sep  # a UNC share root such as \\server\share
    if len(drive) == 2 and rest in ("", os.sep):
        return drive + os.sep  # a drive root such as D:\
    return None


_SAVE_PROGRESS_INTERVAL = 0.08


# --------------------------------------------------------------------------- #
# the snapshot database write: the shared Python path of the index          #
# importers (Everything writes its rows through these helpers; the          #
# filesystem scan writes through the native writer)                          #
# --------------------------------------------------------------------------- #


def _flush_entries(conn: sqlite3.Connection, entries: list[tuple],
                   on_progress=None, stop=None) -> None:
    """Insert the entry rows in batches inside the open transaction."""
    total = len(entries)
    if on_progress is not None:
        on_progress(0, total)
    last_emit = time.monotonic()
    for start in range(0, total, _BATCH_SIZE):
        if stop is not None and stop.is_set():
            raise ScanCancelled("scan stopped before completion")
        end = min(total, start + _BATCH_SIZE)
        conn.executemany(
            "INSERT INTO entries (id, path, parent_id, name, is_dir, size, mtime) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            entries[start:end],
        )
        if on_progress is not None:
            now = time.monotonic()
            if end >= total or now - last_emit >= _SAVE_PROGRESS_INTERVAL:
                last_emit = now
                on_progress(end, total)


def _flush_errors(conn: sqlite3.Connection, errors: list[tuple[str, str]]) -> None:
    if errors:
        conn.executemany("INSERT INTO errors (path, message) VALUES (?, ?)", errors)


def _store_stats(conn: sqlite3.Connection, entries: list[tuple],
                 on_progress=None, stop=None) -> None:
    """Aggregate recursive folder totals bottom-up and store them in ``stats``.

    A single reverse pass over the entry list is enough: descendants always
    carry higher ids than their ancestors, so every folder is fully
    aggregated before it is rolled into its parent.
    """
    totals: dict[int, list[int]] = {}
    for entry_id, _path, _parent_id, _name, is_dir, _size, _mtime in entries:
        if is_dir:
            totals[entry_id] = [0, 0, 0]  # files, subfolders, bytes
    total_entries = len(entries)
    last_emit = time.monotonic()
    if on_progress is not None:
        on_progress(0.0)
    for idx, (_entry_id, _path, parent_id, _name, is_dir, size, _mtime) in enumerate(reversed(entries)):
        if idx & 0xFFFF == 0:
            if stop is not None and stop.is_set():
                raise ScanCancelled("scan stopped before completion")
            if on_progress is not None and total_entries > 0:
                now = time.monotonic()
                if now - last_emit >= _SAVE_PROGRESS_INTERVAL:
                    last_emit = now
                    on_progress(0.5 * idx / total_entries)
        if parent_id is None:
            continue
        parent = totals[parent_id]
        if is_dir:
            files, subfolders, nbytes = totals[_entry_id]
            parent[0] += files
            parent[1] += 1 + subfolders
            parent[2] += nbytes
        else:
            parent[0] += 1
            parent[2] += size
    rows = [
        (entry_id, t[0], t[1], t[2]) for entry_id, t in sorted(totals.items())
    ]
    total_rows = len(rows)
    if on_progress is not None:
        on_progress(0.5)
    for start in range(0, total_rows, _BATCH_SIZE):
        if stop is not None and stop.is_set():
            raise ScanCancelled("scan stopped before completion")
        end = min(total_rows, start + _BATCH_SIZE)
        conn.executemany(
            "INSERT INTO stats (entry_id, files, subfolders, bytes) "
            "VALUES (?, ?, ?, ?)",
            rows[start:end],
        )
        if on_progress is not None and total_rows > 0:
            now = time.monotonic()
            if end >= total_rows or now - last_emit >= _SAVE_PROGRESS_INTERVAL:
                last_emit = now
                on_progress(0.5 + 0.5 * end / total_rows)
    if on_progress is not None:
        on_progress(1.0)


def _run_sqlite_with_progress(conn: sqlite3.Connection, sql: str,
                              on_progress=None, stop=None) -> None:
    """Execute one long SQLite statement while streaming progress and checking cancel."""
    if on_progress is None and stop is None:
        conn.execute(sql)
        return
    ticks = 0
    last_emit = time.monotonic()

    def handler() -> int:
        nonlocal ticks, last_emit
        if stop is not None and stop.is_set():
            return 1
        ticks += 1
        if on_progress is not None:
            now = time.monotonic()
            if now - last_emit >= _SAVE_PROGRESS_INTERVAL:
                last_emit = now
                on_progress(min(0.95, 1.0 - math.exp(-ticks / 40.0)))
        return 0

    conn.set_progress_handler(handler, 50_000)
    try:
        conn.execute(sql)
    except sqlite3.OperationalError as exc:
        if stop is not None and stop.is_set() and "interrupted" in str(exc).lower():
            raise ScanCancelled("scan stopped before completion") from exc
        raise
    finally:
        conn.set_progress_handler(None, 0)
    if on_progress is not None:
        on_progress(1.0)


def _write_snapshot_body(conn: sqlite3.Connection, root_abs: str,
                         entries: list[tuple], errors: list[tuple[str, str]], *,
                         walk_s: float = 0.0, stop=None,
                         phase_progress=None,
                         committed: "list[bool] | None" = None
                         ) -> dict[str, float]:
    """Flush entries, errors, stats, indexes, meta and commit with phase timings.

    ``committed`` is an optional one-slot list; when given, its slot is set
    to ``True`` only once the ``COMMIT`` statement has run to success.
    Callers must not infer that from ``conn.in_transaction``: an automatic
    SQLite rollback also clears it, which would report a failed write as
    committed.
    """
    last_frac = 0.0

    def emit(phase: str, frac: float, detail: dict | None = None) -> None:
        nonlocal last_frac
        if phase_progress is None:
            return
        clamped = max(last_frac, min(1.0, float(frac)))
        last_frac = clamped
        phase_progress(phase, clamped, detail)

    t0 = time.perf_counter()
    if phase_progress is None and stop is None:
        _flush_entries(conn, entries)
    else:
        emit("insert", 0.0)
        _flush_entries(
            conn, entries,
            on_progress=(
                (lambda done, total: emit("insert", 0.68 * (done / max(total, 1))))
                if phase_progress is not None else None
            ),
            stop=stop,
        )
    _flush_errors(conn, errors)
    t_insert = time.perf_counter() - t0

    t0 = time.perf_counter()
    emit("stats", 0.68)
    _store_stats(
        conn, entries,
        on_progress=(
            (lambda p: emit("stats", 0.68 + 0.16 * p))
            if phase_progress is not None else None
        ),
        stop=stop,
    )
    t_stats = time.perf_counter() - t0

    t0 = time.perf_counter()
    emit("index", 0.84)
    n_idx = max(1, len(_SCHEMA_INDEXES))
    for i, statement in enumerate(_SCHEMA_INDEXES):
        _run_sqlite_with_progress(
            conn, statement,
            on_progress=(
                (lambda p, idx=i: emit("index", 0.84 + 0.10 * ((idx + p) / n_idx)))
                if phase_progress is not None else None
            ),
            stop=stop,
        )
    t_index = time.perf_counter() - t0

    conn.execute(
        "INSERT INTO meta (key, value) VALUES ('root', ?)", (root_abs,)
    )
    # ISO timestamp from the SQLite clock; keeps this module within
    # the allowed standard-library modules.
    conn.execute(
        "INSERT INTO meta (key, value) "
        "VALUES ('scanned_at', strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))"
    )

    t0 = time.perf_counter()
    emit("commit", 0.94)

    def commit_progress(p: float) -> None:
        # p reaches 1.0 only once the COMMIT has executed: mark the database
        # durable at that moment, before the progress callback runs (a caller
        # may raise from it after the commit is already durable).
        if committed is not None and p >= 1.0:
            committed[0] = True
        emit("commit", 0.94 + 0.06 * p)

    _run_sqlite_with_progress(
        conn, "COMMIT",
        on_progress=commit_progress if phase_progress is not None else None,
        stop=stop,
    )
    if committed is not None:
        committed[0] = True      # the no-callback path: the COMMIT ran
    t_commit = time.perf_counter() - t0

    phases = {
        "walk": walk_s,
        "insert": t_insert,
        "stats": t_stats,
        "index": t_index,
        "commit": t_commit,
    }
    emit("done", 1.0, {"phases": phases})
    return phases


_ENTRY_COLUMNS = "id, path, parent_id, name, is_dir, size, mtime"


class EntryArrays:
    """The compact in-memory form of a scan result (RAM-first).

    The walk's result is folded into one typed array per column --
    ids and parent ids as 64-bit integers (the root's parent is -1,
    which writes as ``NULL``), ``is_dir`` as a byte, sizes as unsigned
    64-bit, mtimes as doubles -- plus the relative paths, the only
    per-entry strings.  An entry's name is the last segment of its
    path, so it is derived instead of stored; the root keeps the name
    the walk gave it.  Versus one tuple (and its three int objects)
    per entry, this is what the overview and the open-folder path read
    while a background thread still writes the SQLite database;
    :meth:`memory_bytes` reports the footprint for the scan report.

    The arrays are immutable after construction: a writer thread may
    consume them as rows (:meth:`iter_rows`, slicing, ``reversed``)
    while a :class:`Snapshot` reads them.  :meth:`release` drops the
    buffers once the database has committed; readers capture their
    columns under :attr:`_lock` at the start of an operation, so a
    reader that began before the handoff keeps its buffers for the
    rest of the operation.
    """

    __slots__ = ("root_abs", "root_name", "_ids", "_parents", "_is_dir",
                 "_sizes", "_mtimes", "_paths", "_errors", "_released",
                 "_by_id", "_by_path", "_children", "_stats", "_lock")

    def __init__(self, native_result, *, chunk_size: int = 65_536) -> None:
        """Export the native arena in bounded chunks into typed columns."""
        if chunk_size <= 0:
            # A non-positive chunk size would export an empty first
            # chunk and silently build empty arrays for a non-empty
            # result.
            raise ValueError("chunk_size must be positive")
        self.root_abs = str(native_result.root_abs())
        self.root_name = str(native_result.root_name())
        self._errors = list(native_result.errors())
        self._by_id = None
        self._by_path = None
        self._children = None
        self._stats = None
        self._released = False
        self._lock = threading.Lock()
        ids = array.array("q")
        parents = array.array("q")
        is_dir = array.array("b")
        sizes = array.array("q")
        mtimes = array.array("d")
        paths: list[str] = []
        total = len(native_result)
        start = 0
        while start < total:
            chunk = native_result.export_chunk(start, chunk_size)
            if not chunk[0]:
                break
            ids.extend(chunk[0])
            parents.extend(chunk[1])
            is_dir.extend(chunk[2])
            sizes.extend(chunk[3])
            mtimes.extend(chunk[4])
            paths.extend(chunk[5])
            start += len(chunk[0])
        self._ids = ids
        self._parents = parents
        self._is_dir = is_dir
        self._sizes = sizes
        self._mtimes = mtimes
        self._paths = paths

    def _columns(self):
        """The typed columns, or ``None`` when released.

        The capture happens under :attr:`_lock`: a reader that gets the
        columns keeps the immutable buffers through a later
        :meth:`release` (the writer releases only after ``write_done``
        is set, and a reader that started before that keeps its
        columns for the rest of its operation).
        """
        with self._lock:
            if self._released:
                return None
            return (self._ids, self._parents, self._is_dir,
                    self._sizes, self._mtimes, self._paths)

    def _require_columns(self):
        cols = self._columns()
        if cols is None:
            raise RuntimeError("entry arrays were released after the write")
        return cols

    def release(self) -> None:
        """Drop the buffers (the database holds everything now).

        Called by the background writer only after ``write_done`` is
        set; see :meth:`_columns` for the reader side of the handoff.
        """
        with self._lock:
            if self._released:
                return
            self._released = True
            self._ids = None
            self._parents = None
            self._is_dir = None
            self._sizes = None
            self._mtimes = None
            self._paths = []
            self._by_id = None
            self._by_path = None
            self._children = None
            self._stats = None

    def __len__(self) -> int:
        ids = self._require_columns()[0]
        return len(ids)

    def _path_index(self, cols) -> "dict[str, int]":
        """Path-to-position index over the snapshot ``cols`` came from.

        The index is built into a local dict and published to
        :attr:`_by_path` only once fully populated, so a concurrent
        reader never observes a half-built dict.  It is built from the
        columns the caller already holds (identical to ``self._paths``
        until the release): a release that lands after the caller's
        capture drops the cache but not this call's dict, and after a
        release nothing is re-published.
        """
        cached = self._by_path
        if cached is not None:
            return cached
        with self._lock:
            cached = self._by_path
            if cached is None:
                index = {}
                for i, path in enumerate(cols[5]):
                    index.setdefault(path, i)
                cached = index
                if not self._released:
                    self._by_path = index
        return cached

    def _id_index(self, cols) -> "dict[int, int]":
        """Entry-id-to-position index over the snapshot ``cols`` came
        from (see :meth:`_path_index`)."""
        cached = self._by_id
        if cached is not None:
            return cached
        with self._lock:
            cached = self._by_id
            if cached is None:
                index = {}
                for i, eid in enumerate(cols[0]):
                    index.setdefault(int(eid), i)
                cached = index
                if not self._released:
                    self._by_id = index
        return cached

    def by_path(self, rel_path: str) -> int | None:
        """Position of ``rel_path`` (with either ``/`` or the OS separator) or None."""
        cols = self._require_columns()
        return self._path_index(cols).get(rel_path.replace(os.sep, "/"))

    def root_id(self) -> int:
        # Capture the immutable columns first, then the path index: a
        # release that lands in between can no longer drop the buffers the
        # lookup reads (the index is built from the captured columns).
        cols = self._require_columns()
        index = self._path_index(cols)
        return int(cols[0][index[""]])

    @staticmethod
    def _entry_from(cols, pos: int, root_name: str) -> "Entry":
        ids, parents, is_dir, sizes, mtimes, paths = cols
        path = paths[pos]
        return Entry(
            id=int(ids[pos]),
            path=path,
            parent_id=None if parents[pos] < 0 else int(parents[pos]),
            name=root_name if path == "" else path.rsplit("/", 1)[-1],
            is_dir=bool(is_dir[pos]),
            size=int(sizes[pos]),
            mtime=float(mtimes[pos]),
        )

    def entry_at(self, pos: int) -> Entry:
        return self._entry_from(self._require_columns(), pos, self.root_name)

    def entry_by_id(self, entry_id: int) -> Entry:
        # Capture the columns before the id-index lookup so a release that
        # lands in between cannot drop the buffers the entry is read from.
        cols = self._require_columns()
        pos = self._id_index(cols).get(entry_id)
        if pos is None:
            raise KeyError(f"no entry with id {entry_id}")
        return self._entry_from(cols, pos, self.root_name)

    def children_positions(self, entry_id: int) -> "list[int]":
        """Positions of the direct children of the folder ``entry_id``."""
        cached = self._children
        if cached is not None:
            return cached.get(entry_id, [])
        with self._lock:
            if self._released:
                raise RuntimeError(
                    "entry arrays were released after the write")
            if self._children is None:
                parents = self._parents
                children = {}
                for i in range(len(parents)):
                    parent = parents[i]
                    if parent >= 0:
                        children.setdefault(int(parent), []).append(i)
                self._children = children
            # Capture the cache before leaving the lock: a release that lands
            # after it drops the attribute, not the dict this call returns.
            cached = self._children
        return cached.get(entry_id, [])

    @staticmethod
    def _row(cols, pos: int, root_name: str) -> tuple:
        ids, parents, is_dir, sizes, mtimes, paths = cols
        path = paths[pos]
        return (
            int(ids[pos]),
            path,
            None if parents[pos] < 0 else int(parents[pos]),
            root_name if path == "" else path.rsplit("/", 1)[-1],
            bool(is_dir[pos]),
            int(sizes[pos]),
            float(mtimes[pos]),
        )

    def row_at(self, pos: int) -> tuple:
        """The database-shaped row ``(id, path, parent, name, dir, size, mtime)``."""
        return self._row(self._require_columns(), pos, self.root_name)

    def __getitem__(self, idx) -> tuple | "list[tuple]":
        if isinstance(idx, slice):
            # Capture the columns once for the whole slice: building each row
            # from a fresh _require_columns() would let a release that lands
            # mid-slice drop the buffers part-way through.
            cols = self._require_columns()
            root_name = self.root_name
            return [self._row(cols, i, root_name)
                    for i in range(*idx.indices(len(cols[0])))]
        return self.row_at(idx)

    def iter_rows(self) -> "Iterator[tuple]":
        """The rows in the database's shape, in id order.

        The columns are captured before the first yield, so an
        iteration that started before a :meth:`release` finishes over
        the captured buffers.
        """
        cols = self._require_columns()
        for i in range(len(cols[0])):
            yield self._row(cols, i, self.root_name)

    def __iter__(self) -> "Iterator[tuple]":
        return self.iter_rows()

    def stats_map(self) -> "dict[int, tuple[int, int, int]]":
        """Recursive totals per folder id: files, subfolders, bytes.

        The same bottom-up aggregation the database writer performs
        (descendants always carry higher ids), over the typed arrays.
        """
        cached = self._stats
        if cached is not None:
            return cached
        with self._lock:
            if self._released:
                raise RuntimeError(
                    "entry arrays were released after the write")
            if self._stats is None:
                ids, parents, is_dir, sizes = (
                    self._ids, self._parents, self._is_dir, self._sizes)
                totals: dict[int, list[int]] = {}
                for i in range(len(ids)):
                    if is_dir[i]:
                        totals[int(ids[i])] = [0, 0, 0]
                for i in range(len(ids) - 1, -1, -1):
                    parent = parents[i]
                    if parent < 0:
                        continue
                    target = totals.get(int(parent))
                    if target is None:
                        continue
                    if is_dir[i]:
                        sub = totals.get(int(ids[i]), (0, 0, 0))
                        target[0] += sub[0]
                        target[1] += 1 + sub[1]
                        target[2] += sub[2]
                    else:
                        target[0] += 1
                        target[2] += int(sizes[i])
                self._stats = {k: tuple(v) for k, v in totals.items()}
            # Capture the cache before leaving the lock: a release that lands
            # after it drops the attribute, not the dict this call returns.
            cached = self._stats
        return cached

    def errors(self) -> "list[tuple[str, str]]":
        return list(self._errors)

    def memory_bytes(self) -> int:
        """Rough heap footprint: the typed buffers plus the path strings."""
        total = sys.getsizeof(self)
        for buf in (self._ids, self._parents, self._is_dir, self._sizes,
                    self._mtimes):
            if buf is not None:
                total += sys.getsizeof(buf)
        if self._paths is not None:
            total += sys.getsizeof(self._paths)
            total += sum(map(sys.getsizeof, self._paths))
        total += sys.getsizeof(self.root_name)
        return total


def _to_entry(row: sqlite3.Row) -> Entry:
    return Entry(
        id=int(row["id"]),
        path=str(row["path"]),
        parent_id=None if row["parent_id"] is None else int(row["parent_id"]),
        name=str(row["name"]),
        is_dir=bool(row["is_dir"]),
        size=int(row["size"]),
        mtime=float(row["mtime"]),
    )


def root_of(con: sqlite3.Connection) -> tuple[int, str]:
    """The root id and absolute root path of the snapshot in ``con``.

    The one way to read the root from a bare connection (any row factory:
    only positional indexing is used); the :class:`Snapshot` properties
    and the thread-safe readers share it."""
    row = con.execute("SELECT id FROM entries WHERE path = ''").fetchone()
    root_id = int(row[0])
    row = con.execute("SELECT value FROM meta WHERE key = 'root'").fetchone()
    return root_id, str(row[0])


class Snapshot:
    """Read access to a scan database created by :func:`scan`."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        # The read connection opens on first use, not here: a scan with
        # ``background_write`` hands this object back before the database
        # is complete, and an early file handle would keep a failed first
        # write from removing the empty destination file.
        self._conn = None
        self._closed = False
        # _db() and close() run on any thread (the UI paints while the
        # loader still delivers): the lock keeps one thread from closing
        # the connection while another is mid-query, and _db() publishes
        # a fully configured connection (row_factory set on the local
        # before self._conn) so no reader ever sees a half-set-up one.
        self._conn_lock = threading.Lock()
        # RAM-first extras of a :func:`scan` with ``background_write``:
        # ``arrays`` is the compact in-memory result, usable while the
        # background thread writes the database; ``write_done`` is set
        # once that write has finished, and ``write_error`` holds a
        # failure that kept the previous snapshot intact (a failure
        # after the commit makes the new snapshot live instead).
        # For a scan without ``background_write`` both stay ``None``.
        self.arrays: "EntryArrays | None" = None
        self.write_done: "threading.Event | None" = None
        self.write_error: "BaseException | None" = None

    def close(self) -> None:
        """Close the underlying database connection (a no-op when it is
        still open-lazy, i.e. never connected)."""
        with self._conn_lock:
            self._closed = True
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def _db(self) -> sqlite3.Connection:
        with self._conn_lock:
            if self._closed:
                raise sqlite3.ProgrammingError("snapshot is closed")
            if self._conn is None:
                # read access only: a missing file (a failed background
                # scan removed it) must not be recreated as an empty
                # database, which would masquerade as an empty scan
                if self.db_path != ":memory:" \
                        and not os.path.exists(self.db_path):
                    raise FileNotFoundError(self.db_path)
                conn = sqlite3.connect(self.db_path)
                conn.row_factory = sqlite3.Row
                self._conn = conn
            return self._conn

    def __enter__(self) -> "Snapshot":
        return self

    def __exit__(self, *exc_info) -> bool:
        self.close()
        return False

    @property
    def root_id(self) -> int:
        """Id of the root entry (the one with the empty relative path)."""
        return root_of(self._db())[0]

    @property
    def root(self) -> str:
        """Absolute path of the scanned root, from ``meta``."""
        return root_of(self._db())[1]

    def get(self, entry_id: int) -> Entry:
        """Return the entry with ``entry_id``; raise ``KeyError`` if absent."""
        row = self._db().execute(
            f"SELECT {_ENTRY_COLUMNS} FROM entries WHERE id = ?", (entry_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"no entry with id {entry_id}")
        return _to_entry(row)

    def by_path(self, rel_path: str) -> Entry | None:
        """Return the entry with the given relative path, or ``None``.

        Accepts ``/`` or ``\\`` as separator; the root is the empty string.
        """
        normalized = rel_path.replace("\\", "/")
        row = self._db().execute(
            f"SELECT {_ENTRY_COLUMNS} FROM entries WHERE path = ?", (normalized,)
        ).fetchone()
        return None if row is None else _to_entry(row)

    def children(self, entry_id: int) -> list[Entry]:
        """Direct children of a folder: directories first, then files,
        each group sorted by name case-insensitively."""
        rows = self._db().execute(
            f"SELECT {_ENTRY_COLUMNS} FROM entries WHERE parent_id = ?",
            (entry_id,),
        ).fetchall()
        # Sorted in Python: SQLite's NOCASE only folds ASCII, so umlauts
        # (Ä/ä, Ö/ö) would end up out of order.
        entries = [_to_entry(row) for row in rows]
        entries.sort(key=lambda e: (not e.is_dir, e.name.casefold()))
        return entries

    def iter_entries(self) -> list[Entry]:
        """All entries in id order, which is parent-before-child order."""
        rows = self._db().execute(
            f"SELECT {_ENTRY_COLUMNS} FROM entries ORDER BY id"
        ).fetchall()
        return [_to_entry(row) for row in rows]

    def stats(self, entry_id: int) -> FolderStats:
        """Recursive totals below the folder with ``entry_id``.

        Files (and unknown ids) yield zeros, since only directories have a
        ``stats`` row.
        """
        row = self._db().execute(
            "SELECT files, subfolders, bytes FROM stats WHERE entry_id = ?",
            (entry_id,),
        ).fetchone()
        if row is None:
            return FolderStats(files=0, subfolders=0, bytes=0)
        return FolderStats(
            files=int(row["files"]),
            subfolders=int(row["subfolders"]),
            bytes=int(row["bytes"]),
        )

    def errors(self) -> list[tuple[str, str]]:
        """All recorded read errors as ``(path, message)`` pairs."""
        rows = self._db().execute("SELECT path, message FROM errors").fetchall()
        return [(str(row["path"]), str(row["message"])) for row in rows]
