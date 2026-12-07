"""Tests of the native ``_duplitree_scan`` scanner (the only backend of
``duplitree.snapshot``) and of the public :func:`snapshot.scan`.

The writer tests feed ``walk_native`` results into ``write_native`` and
check the resulting databases directly.  The transactional contract is
covered first: a cancelled or failed rescan rolls back
  atomically (the previous snapshot and any foreign objects of the
  database stay intact) — including a stop set inside the
  pre-commit ``("commit", 0.94)`` callback, which must cancel even a
  short COMMIT —, a durable commit is remembered in the ``committed``
  slot before any post-commit callback runs, and an open WAL reader
  sees the old snapshot until the commit lands.

The public-scan tests exercise :func:`snapshot.scan` end to end
(preflight failures, preset and mid-walk cancellation, fault injection,
pathlib destinations, the RAM-first ``background_write`` handoff).

Host note (mtime stability): on this machine the first enumeration of
a freshly created directory rewrites its last-write time, so every
tree is settled with a throwaway enumeration (:func:`_settle_tree`,
never following links or junctions) before the walks.

Windows-only: the native scanner (and the junction rule it implements)
is platform-specific.
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import threading
from pathlib import Path

import pytest

import _duplitree_scan as rust
from duplitree import snapshot
from duplitree.snapshot import FolderStats, Snapshot

pytestmark = pytest.mark.skipif(os.name != "nt", reason="native scanner is Windows-only")


def _preflight(root: Path) -> tuple[str, str, float]:
    """The root values the Python side preflights (``os.lstat`` based)."""
    root_abs = str(root)
    root_name = os.path.basename(root_abs) or root_abs
    root_mtime = os.lstat(root_abs).st_mtime
    return root_abs, root_name, root_mtime


def _rust_walk(root: Path, workers: int = 1,
               stop=None, progress_cb=None):
    root_abs, root_name, root_mtime = _preflight(root)
    return rust.walk_native(
        root_abs, root_name, root_mtime, workers,
        stop_event=stop, progress_cb=progress_cb,
    )


def _rust_write(result, db, walk_s: float = 0.0,
                stop=None, phase_progress=None, committed=None,
                fail_after_inserts=None, before_commit_hook=None):
    """write_native with the Python module's own DDL as the oracle."""
    return rust.write_native(
        result, str(db),
        list(snapshot._SCHEMA_TABLES), list(snapshot._SCHEMA_INDEXES),
        walk_s,
        stop_event=stop,
        phase_progress=phase_progress,
        committed=committed,
        fail_after_inserts=fail_after_inserts,
        before_commit_hook=before_commit_hook,
    )


def _settle_tree(root: Path) -> None:
    """Trigger the one-shot first-enumeration update of every real dir.

    The first FindFirstFile pass over a freshly created directory
    rewrites its last-write time, so two sequential walks would read
    different directory mtimes.  Listing every directory once up front
    (never following links or junctions, which the walkers also never
    follow) stabilises the tree before the parity walks.
    """
    seen = {str(root)}
    stack = [str(root)]
    while stack:
        d = stack.pop()
        try:
            entries = list(os.scandir(d))
        except OSError:
            continue
        for e in entries:
            try:
                is_link = e.is_symlink() or snapshot._is_junction(e)
                is_dir = e.is_dir(follow_symlinks=False)
            except OSError:
                continue
            if is_dir and not is_link and e.path not in seen:
                seen.add(e.path)
                stack.append(e.path)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

def _build_writer_tree(base: Path) -> Path:
    """Nesting, unicode names, empty dirs, zero-byte files, the skip
    rules and a junction loop in one tree.

    The root of this tree carries 9 files / 7 subfolders / 199 bytes
    (zero.bin contributes a file with 0 bytes; the junction is an
    error, never an entry).
    """
    import _winapi

    root = base / "wroot"
    root.mkdir()
    (root / "a" / "b").mkdir(parents=True)
    (root / "a" / "b" / "c").mkdir()
    (root / "a" / "b" / "c" / "leaf.txt").write_bytes(b"12345")     # 5
    (root / "a" / "b2.txt").write_bytes(b"0123456789")             # 10
    (root / "one.txt").write_bytes(b"1234")                        # 4
    (root / "two.txt").write_bytes(b"12345678")                    # 8
    (root / "sub").mkdir()
    (root / "sub" / "three.txt").write_bytes(b"1234567890123456")  # 16
    (root / "sub" / "deep").mkdir()
    (root / "sub" / "deep" / "four.txt").write_bytes(b"x" * 32)    # 32
    (root / "empty").mkdir()
    (root / "zero.bin").write_bytes(b"")                           # 0
    (root / "Pr\u00fcfstatik").mkdir()
    (root / "Pr\u00fcfstatik" / "Bericht  doppelt.pdf").write_bytes(b"p" * 123)
    (root / "emoji \U0001F4C1 \u6570\u636e \U0001F4C4.txt").write_bytes(b"e")
    # Skipped names (matched case-insensitively, type-sensitive).
    (root / "desktop.ini").write_bytes(b"id")
    (root / "Thumbs.db").write_bytes(b"t")
    (root / ".SynologyWorkingDirectory").mkdir()
    (root / ".SynologyWorkingDirectory" / "hidden.txt").write_bytes(b"h")
    (root / "@eaDir").mkdir()
    (root / "@eaDir" / "hidden.txt").write_bytes(b"h")
    # A junction pointing at the scan root: following it would loop.
    _winapi.CreateJunction(str(root), str(root / "loop"))
    return root


def _build_1200_tree(base: Path) -> Path:
    """1,200 zero-byte files in 12 directories (root + 12 dirs +
    1,200 files = 1,213 entries: well past the 1,000-row fault hook)."""
    root = base / "big1200"
    root.mkdir()
    for d in range(12):
        sub = root / f"d{d:02d}"
        sub.mkdir()
        for i in range(100):
            (sub / f"f{i:03d}.txt").write_bytes(b"")
    return root


# ---------------------------------------------------------------------------
# 1. preserved extra table on rescan
# ---------------------------------------------------------------------------

def test_extra_table_survives_native_rescan(tmp_path):
    root = _build_writer_tree(tmp_path)
    _settle_tree(root)
    db = str(tmp_path / "extra.sqlite")
    _rust_write(_rust_walk(root, workers=1), db)

    # The user adds an object outside the snapshot schema.
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE extra (x INT)")
    conn.execute("INSERT INTO extra VALUES (42)")
    conn.commit()
    conn.close()

    # The tree changes; the rescan must replace the snapshot content...
    (root / "extra-file.txt").write_bytes(b"123")
    _settle_tree(root)
    _rust_write(_rust_walk(root, workers=1), db)

    conn = sqlite3.connect(db)
    assert conn.execute("SELECT x FROM extra").fetchall() == [(42,)]
    conn.close()
    with Snapshot(db) as snap:
        assert snap.by_path("extra-file.txt") is not None
        assert snap.by_path("one.txt") is not None
        assert snap.stats(snap.root_id) == FolderStats(
            files=10, subfolders=7, bytes=202)


# ---------------------------------------------------------------------------
# 2. concurrent reader isolation via before_commit_hook
# ---------------------------------------------------------------------------

def test_concurrent_reader_sees_old_snapshot_until_commit(tmp_path):
    import _winapi

    root = tmp_path / "concroot"
    root.mkdir()
    (root / "real").mkdir()
    (root / "real" / "data.txt").write_bytes(b"abc")
    _winapi.CreateJunction(str(root / "real"), str(root / "loop"))
    _settle_tree(root)
    db = str(tmp_path / "conc.sqlite")

    # v1: a good native scan.
    _rust_write(_rust_walk(root, workers=1), db)
    reader = Snapshot(db)
    v1 = {
        "count": len(reader.children(reader.root_id)),
        "root_stats": reader.stats(reader.root_id),
        "real": reader.by_path("real/data.txt"),
    }
    assert v1["root_stats"] == FolderStats(files=1, subfolders=1, bytes=3)

    # v2: the tree changes (a junction's target gains a file).
    (root / "real" / "more.txt").write_bytes(b"xyz")
    _settle_tree(root)
    res2 = _rust_walk(root, workers=1)
    v2_count = len(res2.entries_for_test())
    assert v2_count > v1["count"]

    parked = threading.Event()
    release = threading.Event()
    hook_ran = threading.Event()

    def before_commit_hook() -> None:
        # Park the writer inside the transaction: v2 is inserted but not
        # committed, while the open reader must still see v1.
        hook_ran.set()
        parked.set()
        assert release.wait(10.0), "the test did not release the hook"

    def writer() -> None:
        _rust_write(res2, db, before_commit_hook=before_commit_hook)

    wt = threading.Thread(target=writer, name="rust-writer", daemon=True)
    wt.start()
    assert parked.wait(10.0), "the writer never reached the hook"
    # The writer is parked before the commit: the open reader still sees
    # v1 (the WAL snapshot it started from), not the uncommitted v2.
    assert reader.stats(reader.root_id) == v1["root_stats"]
    assert len(reader.children(reader.root_id)) == v1["count"]
    assert reader.by_path("real/more.txt") is None

    release.set()
    wt.join(10)
    assert not wt.is_alive(), "the writer thread did not finish"

    # After the commit a fresh reader sees all of v2.
    reader.close()
    with Snapshot(db) as snap:
        assert len(snap.children(snap.root_id)) == v1["count"]
        assert snap.by_path("real/more.txt") is not None
        assert snap.stats(snap.root_id) == FolderStats(
            files=2, subfolders=1, bytes=6)


# ---------------------------------------------------------------------------
# 3. fault injection: partial insert (fresh DB and seeded rescan)
# ---------------------------------------------------------------------------

def test_fail_after_inserts_rolls_back_fresh_and_seeded(tmp_path):
    root = _build_1200_tree(tmp_path)
    _settle_tree(root)
    db = str(tmp_path / "fault.sqlite")

    # Fresh destination: the abort must leave no committed rows behind
    # (the schema reset rolls back with the inserts).
    res = _rust_walk(root, workers=1)
    committed = [False]
    with pytest.raises(RuntimeError):
        _rust_write(res, db, fail_after_inserts=1000, committed=committed)
    assert committed[0] is False
    conn = sqlite3.connect(db)
    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert "entries" not in tables
    conn.close()

    # A good write seeds v1 (1,213 entries).
    committed = [False]
    _rust_write(res, db, committed=committed)
    assert committed[0] is True
    conn = sqlite3.connect(db)
    v1_count = conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0]
    v1_rows = conn.execute(
        "SELECT id, path, parent_id, name, is_dir, size, mtime "
        "FROM entries ORDER BY id").fetchall()
    conn.close()
    assert v1_count == 1213

    # A rescan over the seeded DB aborts mid-insert: the partial
    # transaction rolls back, the v1 rows stay 100% intact.
    res2 = _rust_walk(root, workers=1)
    committed = [False]
    with pytest.raises(RuntimeError):
        _rust_write(res2, db, fail_after_inserts=1000, committed=committed)
    assert committed[0] is False
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0] == v1_count
    assert conn.execute(
        "SELECT id, path, parent_id, name, is_dir, size, mtime "
        "FROM entries ORDER BY id").fetchall() == v1_rows
    conn.close()

    # And a later healthy rescan still commits.
    _rust_write(res2, db)
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0] == v1_count
    conn.close()


# ---------------------------------------------------------------------------
# 4. cancellation during save
# ---------------------------------------------------------------------------

def test_cancelled_save_keeps_previous_snapshot(tmp_path):
    root = _build_writer_tree(tmp_path)
    _settle_tree(root)
    db = str(tmp_path / "cancel.sqlite")
    _rust_write(_rust_walk(root, workers=1), db)

    stop = threading.Event()
    committed = [False]

    def cancel_at_stats(phase: str, frac: float, detail=None) -> None:
        # Cancel the save inside the stats phase: the writer must stop
        # at the next stop check, roll back, and keep v1 intact.
        if phase == "stats":
            stop.set()

    res2 = _rust_walk(root, workers=1)
    with pytest.raises(rust.NativeScanCancelled):
        _rust_write(
            res2, db, stop=stop,
            phase_progress=cancel_at_stats, committed=committed,
        )
    assert committed[0] is False
    # The cancelled rescan left the previous snapshot intact.
    with Snapshot(db) as snap:
        assert snap.by_path("one.txt") is not None
        assert snap.stats(snap.root_id) == FolderStats(
            files=9, subfolders=7, bytes=199)
        assert ("loop", "skipped link") in snap.errors()


# ---------------------------------------------------------------------------
# 4b. stop set by the pre-commit callback cancels a short commit
# ---------------------------------------------------------------------------

def test_stop_set_by_commit_094_callback_cancels_before_commit(tmp_path):
    """Regression: a stop event set inside the ``("commit", 0.94)``
    emission must cancel the write *before* COMMIT.  The writer
    re-checks the stop event synchronously right before COMMIT, so even
    a commit too short to reach a progress-handler tick is cancelled —
    the seeded snapshot stays 100% intact and ``committed`` never says
    durable."""
    root = _build_writer_tree(tmp_path)
    _settle_tree(root)
    db = str(tmp_path / "stop_commit.sqlite")
    _rust_write(_rust_walk(root, workers=1), db)

    # The tree changes: v1 stays the truth until the rescan commits.
    (root / "added.txt").write_bytes(b"new")
    _settle_tree(root)
    conn = sqlite3.connect(db)
    v1_rows = conn.execute(
        "SELECT id, path, parent_id, name, is_dir, size, mtime "
        "FROM entries ORDER BY id").fetchall()
    conn.close()

    stop = threading.Event()
    committed = [False]

    def stop_at_commit_094(phase: str, frac: float, detail=None) -> None:
        # Set the stop event inside the pre-commit emission — the last
        # callback that runs before COMMIT.
        if phase == "commit" and frac < 1.0:
            stop.set()

    with pytest.raises(rust.NativeScanCancelled):
        _rust_write(
            _rust_walk(root, workers=1), db,
            stop=stop, phase_progress=stop_at_commit_094,
            committed=committed,
        )
    assert stop.is_set()
    assert committed[0] is False
    # The seeded v1 rows are 100% intact: no new row, no partial v2.
    conn = sqlite3.connect(db)
    rows = conn.execute(
        "SELECT id, path, parent_id, name, is_dir, size, mtime "
        "FROM entries ORDER BY id").fetchall()
    conn.close()
    assert rows == v1_rows
    with Snapshot(db) as snap:
        assert snap.by_path("added.txt") is None
        assert snap.stats(snap.root_id) == FolderStats(
            files=9, subfolders=7, bytes=199)


# ---------------------------------------------------------------------------
# 5. post-commit callback exception keeps the durable database
# ---------------------------------------------------------------------------

class _Boom(RuntimeError):
    """A custom exception: proves the original type propagates."""


def test_postcommit_phase_progress_exception_at_done(tmp_path):
    root = _build_writer_tree(tmp_path)
    _settle_tree(root)
    db = str(tmp_path / "boom_done.sqlite")
    res = _rust_walk(root, workers=1)
    committed = [False]

    def boom_done(phase: str, frac: float, detail=None) -> None:
        if phase == "done":
            # The commit already ran: the durable flag must be set
            # *inside* this callback, not only after it raises.
            assert committed[0] is True
            raise _Boom("boom")

    with pytest.raises(_Boom):
        _rust_write(res, db, phase_progress=boom_done, committed=committed)
    # The commit ran before the callback raised: the slot says durable...
    assert committed[0] is True
    # ...and the newly committed database is fully readable.
    with Snapshot(db) as snap:
        assert snap.by_path("one.txt") is not None
        assert snap.stats(snap.root_id) == FolderStats(
            files=9, subfolders=7, bytes=199)
        assert ("loop", "skipped link") in snap.errors()


def test_postcommit_phase_progress_exception_at_commit(tmp_path):
    root = _build_writer_tree(tmp_path)
    _settle_tree(root)
    db = str(tmp_path / "boom_commit.sqlite")
    res = _rust_walk(root, workers=1)
    committed = [False]

    def boom_commit(phase: str, frac: float, detail=None) -> None:
        if phase == "commit" and frac >= 1.0:
            # The commit already ran: the durable flag must be set
            # *inside* this callback, not only after it raises.
            assert committed[0] is True
            raise _Boom("boom")

    with pytest.raises(_Boom):
        _rust_write(res, db, phase_progress=boom_commit, committed=committed)
    assert committed[0] is True
    with Snapshot(db) as snap:
        assert snap.by_path("Pr\u00fcfstatik/Bericht  doppelt.pdf") is not None
        assert snap.stats(snap.root_id) == FolderStats(
            files=9, subfolders=7, bytes=199)


# ---------------------------------------------------------------------------
# 6. phase progress monotonicity and the final phase detail
# ---------------------------------------------------------------------------

def test_phase_progress_monotonic_with_detail_phases(tmp_path):
    root = _build_1200_tree(tmp_path)
    _settle_tree(root)
    db = str(tmp_path / "phases.sqlite")
    res = _rust_walk(root, workers=1)
    calls: list[tuple[str, float, dict | None]] = []

    def track(phase: str, frac: float, detail=None) -> None:
        calls.append((phase, frac, detail))

    phases = _rust_write(res, db, walk_s=0.125, phase_progress=track)

    # The returned per-phase wall times (six phases, all non-negative).
    assert set(phases) == {"walk", "insert", "stats", "index", "commit",
                           "close"}
    assert phases["walk"] == 0.125
    for value in phases.values():
        assert isinstance(value, float) and value >= 0.0

    # The emitted fractions are monotonic and bounded.
    fracs = [f for _, f, _ in calls]
    assert fracs, "the phase progress sink never fired"
    for a, b in zip(fracs, fracs[1:]):
        assert b >= a - 1e-9, f"fractions decreased: {calls}"
    assert all(0.0 <= f <= 1.0 for f in fracs)

    # The phases arrive in order and end at "done" with fraction 1.0.
    names = [p for p, _, _ in calls]
    for earlier, later in (("insert", "stats"), ("stats", "index"),
                           ("index", "commit"), ("commit", "done")):
        assert names.index(earlier) < names.index(later), names
    assert names[-1] == "done"
    assert calls[-1][1] == 1.0

    # The commit phase starts exactly at 0.94 and ends at 1.0.
    commit = [f for p, f, _ in calls if p == "commit"]
    assert abs(commit[0] - 0.94) < 1e-9
    assert commit[-1] == 1.0

    # The final emission carries the phase timings (the five phases the
    # Python writer reports; "close" is extra in the returned dict).
    detail = calls[-1][2]
    assert detail is not None and "phases" in detail
    assert set(detail["phases"]) == {"walk", "insert", "stats", "index",
                                     "commit"}
    assert detail["phases"]["walk"] == 0.125
    for key in ("insert", "stats", "index", "commit"):
        assert detail["phases"][key] >= 0.0


# ---------------------------------------------------------------------------
# 7. the public scan(): preflight, cancellation, fault injection,
#    background_write
# ---------------------------------------------------------------------------


def _no_db_files(db: str) -> None:
    """A rolled-back fresh scan left no database or journal file behind."""
    assert not os.path.exists(db), "the fresh database file survived"
    assert not os.path.exists(db + "-wal")
    assert not os.path.exists(db + "-shm")


def test_public_scan_preset_stop_cleans_fresh_db(tmp_path):
    root = _build_writer_tree(tmp_path)
    _settle_tree(root)
    db = str(tmp_path / "preset.sqlite")
    stop = threading.Event()
    stop.set()
    with pytest.raises(snapshot.ScanCancelled):
        snapshot.scan(str(root), db, stop=stop)
    _no_db_files(db)


def test_rescan_preserves_a_view_only_database(tmp_path):
    root = _build_writer_tree(tmp_path)
    db = tmp_path / "view.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE VIEW external AS SELECT 42 AS value")
    conn.close()
    snapshot.scan(str(root), db).close()
    conn = sqlite3.connect(db)
    try:
        assert conn.execute("SELECT value FROM external").fetchone() == (42,)
    finally:
        conn.close()


@pytest.mark.parametrize("cancel", [True, False])
def test_first_scan_preserves_a_competing_publication(tmp_path, cancel):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    db = tmp_path / "shared.sqlite"
    stop = threading.Event()

    def publish_competitor(phase, fraction, detail=None):
        if phase == "insert" and fraction == 0:
            assert not db.exists()
            snapshot.scan(str(second), db).close()
            if cancel:
                stop.set()

    with pytest.raises(snapshot.ScanCancelled if cancel else FileExistsError):
        snapshot.scan(str(first), db, stop=stop, phase_progress=publish_competitor)
    with Snapshot(str(db)) as winner:
        assert winner.root == str(second)
    assert set(tmp_path.iterdir()) == {first, second, db}


@pytest.mark.parametrize("seed", [False, True])
def test_process_exit_before_publication_preserves_destination(tmp_path, seed):
    root = tmp_path / "source"
    root.mkdir()
    db = tmp_path / "scan.sqlite"
    if seed:
        snapshot.scan(str(root), db).close()
    (root / "added").touch()
    child = """
import os
import sys
from duplitree.snapshot import scan
def crash(phase, fraction, detail=None):
    if phase == "commit" and fraction < 1:
        os._exit(73)
scan(sys.argv[1], sys.argv[2], phase_progress=crash)
"""
    proc = subprocess.run([sys.executable, "-c", child, str(root), str(db)], timeout=30)
    assert proc.returncode == 73
    if seed:
        with Snapshot(str(db)) as previous:
            assert previous.by_path("added") is None
    else:
        assert not db.exists()
    with snapshot.scan(str(root), db) as recovered:
        assert recovered.by_path("added") is not None


def test_public_scan_cancel_mid_walk_keeps_old_snapshot(tmp_path):
    """A stop set from the progress callback mid-walk cancels the scan
    (ScanCancelled, never the native exception type) and leaves the
    destination untouched."""
    root = _build_1200_tree(tmp_path)
    _settle_tree(root)
    db = str(tmp_path / "midwalk.sqlite")
    # Seed v1 first: a cancelled rescan must not touch it.
    snap = snapshot.scan(str(root), db, workers=1)
    conn = sqlite3.connect(db)
    v1_rows = conn.execute(
        "SELECT id, path, parent_id, name, is_dir, size, mtime "
        "FROM entries ORDER BY id").fetchall()
    conn.close()
    snap.close()

    stop = threading.Event()

    def stop_at_mark(n, rel):
        stop.set()

    with pytest.raises(snapshot.ScanCancelled):
        snapshot.scan(str(root), db, workers=1, stop=stop,
                      progress=stop_at_mark)
    assert stop.is_set()
    conn = sqlite3.connect(db)
    rows = conn.execute(
        "SELECT id, path, parent_id, name, is_dir, size, mtime "
        "FROM entries ORDER BY id").fetchall()
    conn.close()
    assert rows == v1_rows


def test_public_scan_precommit_stop_fresh_and_seeded(tmp_path):
    """A stop set inside the pre-commit insert phase cancels the write:
    a fresh destination is left with no file at all, a seeded rescan
    keeps the v1 rows 100% intact."""
    root = _build_1200_tree(tmp_path)
    _settle_tree(root)
    db = str(tmp_path / "precommit.sqlite")

    def stop_at_insert():
        stop = threading.Event()

        def cancel(phase, frac, detail=None):
            if phase == "insert" and frac > 0.0:
                stop.set()
        return stop, cancel

    # Fresh destination: nothing survives the cancelled first scan.
    stop, cancel = stop_at_insert()
    with pytest.raises(snapshot.ScanCancelled):
        snapshot.scan(str(root), db, stop=stop, phase_progress=cancel)
    assert stop.is_set()
    _no_db_files(db)

    # A healthy scan seeds v1 ...
    snap = snapshot.scan(str(root), db, workers=1)
    conn = sqlite3.connect(db)
    v1_rows = conn.execute(
        "SELECT id, path, parent_id, name, is_dir, size, mtime "
        "FROM entries ORDER BY id").fetchall()
    conn.close()
    snap.close()
    assert len(v1_rows) == 1213

    # ... and a cancelled rescan over it keeps every v1 row.
    stop, cancel = stop_at_insert()
    with pytest.raises(snapshot.ScanCancelled):
        snapshot.scan(str(root), db, stop=stop, phase_progress=cancel)
    conn = sqlite3.connect(db)
    rows = conn.execute(
        "SELECT id, path, parent_id, name, is_dir, size, mtime "
        "FROM entries ORDER BY id").fetchall()
    conn.close()
    assert rows == v1_rows


def test_public_scan_pathlib_db_path_foreground_and_background(tmp_path):
    """The public scan accepts a ``pathlib.Path`` destination: the
    foreground scan and the background scan both succeed cleanly, and the
    committed database carries the scan's rows."""
    root = _build_writer_tree(tmp_path)
    _settle_tree(root)
    root_abs, _, _ = _preflight(root)

    db_fg = tmp_path / "scan_fg.sqlite"
    snap_fg = snapshot.scan(str(root), db_fg, workers=1)
    assert snap_fg.db_path == str(db_fg)
    snap_fg.close()
    with Snapshot(str(db_fg)) as snap:
        assert snap.root == root_abs
        assert snap.stats(snap.root_id) == FolderStats(
            files=9, subfolders=7, bytes=199)

    db_bg = tmp_path / "scan_bg.sqlite"
    snap_bg = snapshot.scan(str(root), db_bg, workers=1,
                            background_write=True)
    assert snap_bg.db_path == str(db_bg)
    assert snap_bg.arrays is not None
    assert snap_bg.write_done.wait(30), "the background write never finished"
    assert snap_bg.write_error is None
    with pytest.raises(RuntimeError, match="released"):
        len(snap_bg.arrays)
    snap_bg.close()
    with Snapshot(str(db_bg)) as snap:
        assert snap.root == root_abs
        assert snap.stats(snap.root_id) == FolderStats(
            files=9, subfolders=7, bytes=199)


def test_public_scan_rust_preflight_missing_parent_dir(tmp_path):
    """A missing destination directory fails synchronously before any
    walk or progress callback, in both foreground and background mode
    (the background mode must raise, not hand back a Snapshot that only
    fails later in the writer thread)."""
    root = _build_1200_tree(tmp_path)
    _settle_tree(root)
    for background in (False, True):
        calls: list = []
        db = str(tmp_path / "nodir" / f"scan{int(background)}.sqlite")
        with pytest.raises(sqlite3.OperationalError):
            snapshot.scan(str(root), db, workers=1,
                          progress=lambda n, rel: calls.append(n),
                          background_write=background)
        assert calls == [], "the walk ran before the preflight failed"
        assert not os.path.exists(db)


def test_public_scan_rust_preflight_corrupt_destination(tmp_path):
    """A non-SQLite destination file fails synchronously with a
    DatabaseError and zero progress callbacks in both modes, and the
    existing file is preserved intact."""
    root = _build_1200_tree(tmp_path)
    _settle_tree(root)
    for background in (False, True):
        db = str(tmp_path / f"corrupt{int(background)}.sqlite")
        with open(db, "wb") as fh:
            fh.write(b"this is not a sqlite database at all")
        before = open(db, "rb").read()
        calls: list = []
        with pytest.raises(sqlite3.DatabaseError):
            snapshot.scan(str(root), db, workers=1,
                          progress=lambda n, rel: calls.append(n),
                          background_write=background)
        assert calls == [], "the walk ran before the preflight failed"
        assert open(db, "rb").read() == before




# --- 7.2 background_write through the public scan() -------------------------

def test_public_background_scan_arrays_match_the_committed_db(tmp_path):
    """The arrays handed back before the write agree with the committed
    SQLite database row for row (ids, parents, names, sizes, mtimes),
    then get released while the Snapshot reads the database cleanly.

    Both handoff directions are race-free: the writer is parked inside
    the insert phase (a ``phase_progress`` callback waits on an event)
    until the test has captured ``_columns()``, and a hook around
    ``release`` signals a second event only after the real release ran,
    so the test never assumes ``release()`` finished the moment
    ``write_done`` returned."""
    root = _build_writer_tree(tmp_path)
    _settle_tree(root)
    root_abs, _, _ = _preflight(root)
    db = str(tmp_path / "bg.sqlite")
    captured = threading.Event()
    released = threading.Event()

    def park(phase, frac, detail=None):
        if phase == "insert":
            assert captured.wait(30.0), \
                "the test never captured the columns"

    # The release hook signals only after the real release() ran; it is
    # installed before the writer is unparked, so it cannot miss the
    # release (a release can only happen after the parked insert phase).
    original_release = snapshot.EntryArrays.release

    def release_and_signal(self):
        original_release(self)
        released.set()

    snapshot.EntryArrays.release = release_and_signal
    try:
        snap = snapshot.scan(str(root), db, background_write=True,
                             phase_progress=park)
        # The lazy Snapshot carries the arrays and the done event right
        # away, with no error yet; the arrays are fully readable before
        # the write has a chance to start.
        assert snap.arrays is not None and snap.write_done is not None
        assert snap.write_error is None
        # 9 files + 7 subfolders + the root = 17 entries (the junction
        # and the skipped names are never entries).
        assert len(snap.arrays) == 17
        root_id = snap.arrays.root_id()
        assert root_id == 1
        assert snap.arrays.root_name == os.path.basename(root_abs)

        # The writer is parked inside the insert phase now: the capture
        # cannot race the release (no commit, no release before the
        # unpark).
        cols_box: list = [None]

        def capture() -> None:
            cols_box[0] = snap.arrays._columns()
            captured.set()

        capture_thread = threading.Thread(target=capture, daemon=True)
        capture_thread.start()
        capture_thread.join(30)
        assert cols_box[0] is not None, "the capture ran after the release"
        # The array rows equal the database rows, row for row (built
        # from the captured columns after the commit).
        assert snap.write_done.wait(30), "the background write never finished"
        assert released.wait(30), "the writer never released the arrays"
        assert snap.write_error is None
        ids, parents, is_dir, sizes, mtimes, paths = cols_box[0]
        array_rows = [
            (int(ids[i]), paths[i],
             None if parents[i] < 0 else int(parents[i]),
             snap.arrays.root_name if paths[i] == ""
             else paths[i].rsplit("/", 1)[-1],
             int(is_dir[i]), int(sizes[i]), float(mtimes[i]))
            for i in range(len(ids))
        ]
        conn = sqlite3.connect(db)
        db_rows = conn.execute(
            "SELECT id, path, parent_id, name, is_dir, size, mtime "
            "FROM entries ORDER BY id").fetchall()
        conn.close()
        assert array_rows == db_rows
        # The write finished: the arrays are released ...
        with pytest.raises(RuntimeError, match="released"):
            len(snap.arrays)
        # ... and the Snapshot reads the committed database.
        assert snap.stats(snap.root_id) == FolderStats(
            files=9, subfolders=7, bytes=199)
        assert snap.by_path("one.txt") is not None
        assert ("loop", "skipped link") in snap.errors()
        snap.close()
    finally:
        snapshot.EntryArrays.release = original_release


def test_public_background_capture_before_release(tmp_path):
    """A reader that captured the columns before the release keeps the
    buffers for the rest of its operation (the handoff race).

    The capture runs in a dedicated thread while the writer is parked
    inside the insert phase, and the release is signalled by a hook
    only after it actually ran (waiting on ``write_done`` alone would
    race a release that has not finished yet)."""
    root = _build_1200_tree(tmp_path)
    _settle_tree(root)
    db = str(tmp_path / "bg_race.sqlite")
    captured = threading.Event()
    released = threading.Event()

    def park(phase, frac, detail=None):
        if phase == "insert":
            assert captured.wait(30.0), \
                "the test never captured the columns"

    original_release = snapshot.EntryArrays.release

    def release_and_signal(self):
        original_release(self)
        released.set()

    snapshot.EntryArrays.release = release_and_signal
    try:
        snap = snapshot.scan(str(root), db, background_write=True,
                             phase_progress=park)
        assert snap.arrays is not None and snap.write_done is not None
        cols_box: list = [None]

        def capture() -> None:
            cols_box[0] = snap.arrays._columns()
            captured.set()

        capture_thread = threading.Thread(target=capture, daemon=True)
        capture_thread.start()
        capture_thread.join(30)
        cols = cols_box[0]
        assert cols is not None and len(cols[0]) == 1213
        assert snap.write_done.wait(30), "the background write never finished"
        assert released.wait(30), "the writer never released the arrays"
        assert snap.write_error is None
        # The captured snapshot of the buffers survives the release.
        assert len(cols[0]) == 1213
        assert int(cols[0][0]) == 1 and cols[5][0] == ""
        with pytest.raises(RuntimeError, match="released"):
            len(snap.arrays)
        snap.close()
    finally:
        snapshot.EntryArrays.release = original_release


def test_public_background_precommit_failure_fresh_db(tmp_path):
    """A pre-commit failure on a fresh destination: the error lands in
    write_error, the arrays stay readable, the fresh files are removed,
    and the lazy database access fails without recreating the file."""
    root = _build_1200_tree(tmp_path)
    _settle_tree(root)
    db = str(tmp_path / "bg_fail_fresh.sqlite")

    def cancel(phase, frac, detail=None):
        if phase == "insert" and frac > 0.0:
            stop.set()

    stop = threading.Event()
    snap = snapshot.scan(str(root), db, background_write=True,
                         stop=stop, phase_progress=cancel)
    assert snap.write_done.wait(30), "the background write never finished"
    assert isinstance(snap.write_error, snapshot.ScanCancelled)
    # The in-memory result is kept readable through the failure.
    assert len(snap.arrays) == 1213
    assert snap.arrays.root_name == os.path.basename(str(root))
    # No fresh database (or journal) file survives the cancelled write,
    # and a lazy database access reports the missing file instead of
    # recreating it as an empty database.
    _no_db_files(db)
    with pytest.raises(FileNotFoundError):
        snap.root_id
    _no_db_files(db)
    snap.arrays.release()
    snap.close()


def test_public_background_precommit_failure_seeded_rescan(tmp_path):
    """A pre-commit failure of a background rescan over a seeded v1: the
    v1 rows stay intact, write_error is set, the new arrays stay readable."""
    root = _build_1200_tree(tmp_path)
    _settle_tree(root)
    db = str(tmp_path / "bg_fail_seeded.sqlite")
    snap_v1 = snapshot.scan(str(root), db, workers=1)
    conn = sqlite3.connect(db)
    v1_rows = conn.execute(
        "SELECT id, path, parent_id, name, is_dir, size, mtime "
        "FROM entries ORDER BY id").fetchall()
    conn.close()
    snap_v1.close()

    def cancel(phase, frac, detail=None):
        if phase == "insert" and frac > 0.0:
            stop.set()

    stop = threading.Event()
    snap = snapshot.scan(str(root), db, background_write=True,
                         stop=stop, phase_progress=cancel)
    assert snap.write_done.wait(30), "the background write never finished"
    assert isinstance(snap.write_error, snapshot.ScanCancelled)
    assert len(snap.arrays) == 1213
    conn = sqlite3.connect(db)
    rows = conn.execute(
        "SELECT id, path, parent_id, name, is_dir, size, mtime "
        "FROM entries ORDER BY id").fetchall()
    conn.close()
    assert rows == v1_rows
    snap.arrays.release()
    snap.close()


def test_public_background_postcommit_failure_keeps_new_db(tmp_path):
    """A phase_progress exception after the commit: write_error stays
    None, the new database is the live one and the arrays are released."""
    root = _build_writer_tree(tmp_path)
    _settle_tree(root)
    db = str(tmp_path / "bg_boom.sqlite")

    def boom_done(phase, frac, detail=None):
        if phase == "done":
            raise _Boom("boom")

    snap = snapshot.scan(str(root), db, background_write=True,
                         phase_progress=boom_done)
    assert snap.write_done.wait(30), "the background write never finished"
    assert snap.write_error is None
    with pytest.raises(RuntimeError, match="released"):
        len(snap.arrays)
    # The committed database is the live snapshot, fully readable.
    assert snap.stats(snap.root_id) == FolderStats(
        files=9, subfolders=7, bytes=199)
    assert snap.by_path("one.txt") is not None
    snap.close()


# ---------------------------------------------------------------------------
# Native entry array export
# ---------------------------------------------------------------------------

def test_entry_array_chunk_validation(tmp_path):
    root = _build_writer_tree(tmp_path)
    res = _rust_walk(root)
    for size in (0, -1):
        with pytest.raises(ValueError, match="chunk_size must be positive"):
            snapshot.EntryArrays(res, chunk_size=size)


@pytest.mark.parametrize("file_count", [0, 7])
def test_entry_array_export_matches_native_rows(tmp_path, file_count):
    for i in range(file_count):
        (tmp_path / str(i)).touch()
    res = _rust_walk(tmp_path)
    arrays = snapshot.EntryArrays(res, chunk_size=3)
    assert len(arrays) == file_count + 1
    assert arrays.root_name == tmp_path.name
    assert list(arrays.iter_rows()) == res.entries_for_test()
    assert arrays.errors() == res.errors()
    assert arrays.stats_map()[1] == (file_count, 0, 0)
