"""Tests for the snapshot scanner (duplitree.snapshot).

All trees are built in pytest's ``tmp_path``; nothing outside the project
directory is touched.
"""

from __future__ import annotations

import json
import os
import queue
import sqlite3
import threading
import time

import pytest

import duplitree.snapshot as snapshot_module

from duplitree.snapshot import (
    Entry,
    FolderStats,
    ScanCancelled,
    Snapshot,
    remember_entries,
    scan,
)


@pytest.fixture()
def tree(tmp_path):
    """A small tree covering nesting, special names, and skipped names."""
    root = tmp_path / "scanroot"
    root.mkdir()
    (root / "a").mkdir()
    (root / "a" / "b").mkdir()
    (root / "a" / "b" / "c").mkdir()
    (root / "a" / "b" / "c" / "leaf.txt").write_bytes(b"12345")
    (root / "a" / "b2.txt").write_bytes(b"0123456789")
    (root / "one.txt").write_bytes(b"1234")
    (root / "two.txt").write_bytes(b"12345678")
    (root / "sub").mkdir()
    (root / "sub" / "three.txt").write_bytes(b"1234567890123456")
    (root / "sub" / "deep").mkdir()
    (root / "sub" / "deep" / "four.txt").write_bytes(b"x" * 32)
    (root / "empty").mkdir()
    (root / "Prüfstatik").mkdir()
    (root / "Prüfstatik" / "Bericht  doppelt.pdf").write_bytes(b"p" * 123)
    # Skipped names (compared case-insensitively).
    (root / "desktop.ini").write_bytes(b"id")
    (root / "Thumbs.db").write_bytes(b"t")
    (root / ".SynologyWorkingDirectory").mkdir()
    (root / ".SynologyWorkingDirectory" / "hidden.txt").write_bytes(b"h")
    (root / "@eaDir").mkdir()
    (root / "@eaDir" / "hidden.txt").write_bytes(b"h")
    # The app's bin folder: for a volume-root scan it lives inside
    # the scanned tree, so a scan must never list it (or show it as an
    # empty folder) even when it holds binned runs.
    (root / ".duplitree-bin" / "deadbeef").mkdir(parents=True)
    (root / ".duplitree-bin" / "deadbeef" / "top.txt").write_bytes(b"t")
    return root


@pytest.fixture()
def snapshot(tree, tmp_path):
    snap = scan(str(tree), str(tmp_path / "snapshot.sqlite"))
    yield snap
    snap.close()


def test_root_entry(snapshot):
    root = snapshot.get(snapshot.root_id)
    assert root.path == ""
    assert root.parent_id is None
    assert root.is_dir is True
    assert root.size == 0
    assert root.name == "scanroot"
    assert root.mtime >= 0.0
    # The absolute root is stored in meta.
    assert snapshot.root.endswith("scanroot")


def test_nested_folders_three_levels_deep(snapshot):
    root_id = snapshot.root_id
    level1 = snapshot.by_path("a")
    level2 = snapshot.by_path("a/b")
    level3 = snapshot.by_path("a/b/c")
    leaf = snapshot.by_path("a/b/c/leaf.txt")
    assert level1 is not None and level2 is not None
    assert level3 is not None and leaf is not None
    assert level1.parent_id == root_id
    assert level2.parent_id == level1.id
    assert level3.parent_id == level2.id
    assert leaf.parent_id == level3.id
    assert [e.name for e in (level1, level2, level3, leaf)] == [
        "a", "b", "c", "leaf.txt",
    ]
    assert level3.is_dir is True and level3.size == 0
    assert leaf.is_dir is False and leaf.size == 5
    # The sibling file of b/ sits directly below a/.
    b2 = snapshot.by_path("a/b2.txt")
    assert b2 is not None and b2.parent_id == level1.id and b2.size == 10


def test_special_names_survive_unchanged(snapshot):
    folder = snapshot.by_path("Prüfstatik")
    report = snapshot.by_path("Prüfstatik/Bericht  doppelt.pdf")
    assert folder is not None and folder.name == "Prüfstatik"
    assert report is not None
    assert report.name == "Bericht  doppelt.pdf"
    assert report.parent_id == folder.id
    assert report.size == 123


def test_empty_folder_has_zero_stats(snapshot):
    empty = snapshot.by_path("empty")
    assert empty is not None and empty.is_dir is True
    assert snapshot.stats(empty.id) == FolderStats(files=0, subfolders=0, bytes=0)


def test_skipped_names_are_not_in_snapshot(snapshot):
    for skipped in ("desktop.ini", "Thumbs.db",
                    ".SynologyWorkingDirectory", "@eaDir",
                    ".duplitree-bin", ".duplitree-bin/deadbeef"):
        assert snapshot.by_path(skipped) is None, skipped
    # Nothing skipped leaked into the root's children either.
    names = {e.name for e in snapshot.children(snapshot.root_id)}
    assert not ({"desktop.ini", "Thumbs.db",
                 ".SynologyWorkingDirectory", "@eaDir",
                 ".duplitree-bin"} & names)
    assert snapshot.errors() == []


def test_bin_folder_of_a_volume_root_scan_is_never_scanned(snapshot):
    """A volume root (``D:\\``) has no parent folder on its volume, so its
    bin folder lives inside the scanned tree; the walk must skip it
    (and everything below it) so a rescan never shows the binned
    items or the folder itself as an empty folder."""
    assert snapshot.by_path(".duplitree-bin") is None
    assert snapshot.by_path(".duplitree-bin/deadbeef") is None
    assert snapshot.by_path(".duplitree-bin/deadbeef/top.txt") is None
    # The root's recursive stats count the rest of the tree only.
    stats = snapshot.stats(snapshot.root_id)
    assert stats == FolderStats(files=7, subfolders=7, bytes=198)


def test_recursive_stats_totals(snapshot):
    root_id = snapshot.root_id
    root_stats = snapshot.stats(root_id)
    # Files: leaf 5, b2 10, one 4, two 8, three 16, four 32, Bericht 123
    assert root_stats == FolderStats(files=7, subfolders=7, bytes=198)
    sub = snapshot.by_path("sub")
    assert snapshot.stats(sub.id) == FolderStats(files=2, subfolders=1, bytes=48)
    a = snapshot.by_path("a")
    assert snapshot.stats(a.id) == FolderStats(files=2, subfolders=2, bytes=15)
    # Files have no stats row: zeros.
    leaf = snapshot.by_path("a/b/c/leaf.txt")
    assert snapshot.stats(leaf.id) == FolderStats(files=0, subfolders=0, bytes=0)


def test_children_ordering(tmp_path):
    root = tmp_path / "orderroot"
    (root / "Beta").mkdir(parents=True)
    (root / "alpha").mkdir()
    (root / "Zeta.txt").write_bytes(b"z")
    (root / "apple.txt").write_bytes(b"a")
    with Snapshot(scan(str(root), str(tmp_path / "order.sqlite")).db_path) as snap:
        names = [e.name for e in snap.children(snap.root_id)]
    # Directories first, then files, each sorted case-insensitively.
    assert names == ["alpha", "Beta", "apple.txt", "Zeta.txt"]


def test_by_path_accepts_both_separators(snapshot):
    with_slash = snapshot.by_path("Prüfstatik/Bericht  doppelt.pdf")
    with_backslash = snapshot.by_path("Prüfstatik\\Bericht  doppelt.pdf")
    assert with_slash is not None
    assert with_backslash is not None
    assert with_slash.id == with_backslash.id
    root_entry = snapshot.by_path("")
    assert root_entry is not None and root_entry.id == snapshot.root_id
    assert snapshot.by_path("does/not/exist") is None
    assert snapshot.by_path("does\\not\\exist") is None


def test_cancellation_with_pre_set_stop_event(tree, tmp_path):
    db = str(tmp_path / "cancel.sqlite")
    scan(str(tree), db)  # a good scan first
    stop = threading.Event()
    stop.set()
    with pytest.raises(ScanCancelled):
        scan(str(tree), db, stop=stop)
    # The cancelled rescan must leave the old snapshot intact.
    with Snapshot(db) as snap:
        assert snap.by_path("one.txt") is not None
        assert snap.stats(snap.root_id) == FolderStats(files=7, subfolders=7, bytes=198)


def test_rescan_replaces_old_content(tmp_path):
    root = tmp_path / "rescanroot"
    root.mkdir()
    (root / "old.txt").write_bytes(b"old")
    db = str(tmp_path / "rescan.sqlite")
    scan(str(root), db)
    (root / "old.txt").unlink()
    (root / "new.txt").write_bytes(b"new new")
    snap = scan(str(root), db)
    assert snap.by_path("new.txt") is not None
    assert snap.by_path("old.txt") is None
    assert snap.stats(snap.root_id) == FolderStats(files=1, subfolders=0, bytes=7)
    snap.close()


def test_progress_callback(tmp_path):
    root = tmp_path / "bigroot"
    root.mkdir()
    for i in range(450):
        (root / f"f{i:03d}.txt").write_bytes(b"")
    calls: list[tuple[int, str]] = []
    db = str(tmp_path / "big.sqlite")
    scan(str(root), db, progress=lambda n, p: calls.append((n, p)))
    # 451 entries in total: the callback fires at 200 and 400 only.
    assert [n for n, _ in calls] == [200, 400]
    with Snapshot(db) as snap:
        assert len(snap.children(snap.root_id)) == 450
        for _n, path in calls:
            assert snap.by_path(path) is not None


def test_children_ordering_with_umlauts(tmp_path):
    root = tmp_path / "umlautroot"
    root.mkdir()
    for name in ("Ö.txt", "ä.txt", "Z.txt", "a.txt"):
        (root / name).write_bytes(b"")
    with scan(str(root), str(tmp_path / "u.sqlite")) as snap:
        names = [e.name for e in snap.children(snap.root_id)]
    assert names == sorted(names, key=str.casefold) == ["a.txt", "Z.txt", "ä.txt", "Ö.txt"]


@pytest.mark.skipif(os.name != "nt", reason="needs Windows junctions")
def test_junction_is_not_followed(tmp_path):
    import _winapi

    root = tmp_path / "linkroot"
    (root / "real").mkdir(parents=True)
    (root / "real" / "data.txt").write_bytes(b"abc")
    _winapi.CreateJunction(str(root / "real"), str(root / "loop"))
    with scan(str(root), str(tmp_path / "link.sqlite")) as snap:
        assert snap.by_path("loop") is None
        assert snap.by_path("loop/data.txt") is None
        assert snap.stats(snap.root_id) == FolderStats(files=1, subfolders=1, bytes=3)
        assert ("loop", "skipped link") in snap.errors()


def test_cancel_mid_walk_from_progress_callback_keeps_old_snapshot(tmp_path):
    """Changing the tree and stopping a rescan from the progress
    callback (mid-walk) leaves the previously committed snapshot intact:
    entries, stats and errors of the old scan survive the cancellation.
    """
    root = tmp_path / "growroot"
    root.mkdir()
    for i in range(500):
        (root / f"f{i:03d}.txt").write_bytes(b"")
    (root / "sub").mkdir()
    for i in range(50):
        (root / "sub" / f"g{i:03d}.txt").write_bytes(b"x")
    db = str(tmp_path / "grow.sqlite")
    scan(str(root), db)

    with Snapshot(db) as old:
        old_root = old.root
        old_entries = [(e.path, e.name, e.is_dir, e.size)
                       for e in old.iter_entries()]
        old_stats = old.stats(old.root_id)
        old_errors = old.errors()
    # The old snapshot committed 552 entries (root, 500 files, sub, 50).
    assert len(old_entries) == 552
    assert old_stats == FolderStats(files=550, subfolders=1, bytes=50)

    # Change the tree before the rescan.
    (root / "f000.txt").unlink()
    (root / "neu").mkdir()
    (root / "neu" / "extra.txt").write_bytes(b"new")

    stop = threading.Event()

    def progress(n, rel):
        stop.set()

    with pytest.raises(ScanCancelled):
        scan(str(root), db, progress=progress, stop=stop)
    # the walk was really interrupted mid-scan, not before it
    assert stop.is_set()

    # Reopening gives the previous snapshot, unchanged.
    with Snapshot(db) as snap:
        assert snap.root == old_root
        assert [(e.path, e.name, e.is_dir, e.size)
                for e in snap.iter_entries()] == old_entries
        assert snap.stats(snap.root_id) == old_stats
        assert snap.errors() == old_errors
        # none of the changes leaked into the old snapshot
        assert snap.by_path("neu/extra.txt") is None
        assert snap.by_path("f000.txt") is not None


def test_background_write_parity_and_deferred_commit(tree, tmp_path):
    """RAM-first scan: the in-memory arrays are complete and readable
    while the daemon thread is still writing, the database switches to
    the new scan only once ``write_done`` is set, and the written
    rows equal the arrays row for row.
    """
    db = str(tmp_path / "bg.sqlite")
    before = scan(str(tree), db)
    old_rows = [(e.id, e.path, e.parent_id, e.name, e.is_dir, e.size,
                 e.mtime)
                for e in sorted(before.iter_entries(), key=lambda e: e.id)]
    before.close()

    # The tree changes after the first scan: the new scan must hold
    # one entry more than the database currently does.
    (tree / "late.txt").write_bytes(b"new")

    gate = threading.Event()

    def hold_at_first_phase(phase, frac, detail):
        if not gate.is_set():
            gate.wait(30)

    snap = scan(str(tree), db, background_write=True,
                phase_progress=hold_at_first_phase)
    try:
        assert snap.arrays is not None
        assert snap.write_done is not None
        # The writer is parked on the gate: no commit can have happened.
        assert not snap.write_done.is_set()

        # The arrays are complete while the write is pending: they hold
        # the new file, the database still does not.
        live_rows = list(snap.arrays.iter_rows())
        assert "late.txt" in [r[1] for r in live_rows]
        assert len(live_rows) == len(old_rows) + 1

        old = Snapshot(db)
        try:
            db_rows = [(e.id, e.path, e.parent_id, e.name, e.is_dir,
                        e.size, e.mtime)
                       for e in sorted(old.iter_entries(),
                                       key=lambda e: e.id)]
            assert db_rows == old_rows
        finally:
            old.close()

        live_stats = snap.arrays.stats_map()  # all folders of the new scan
        live_errors = snap.arrays.errors()

        gate.set()  # release the writer
        assert snap.write_done.wait(30)
        assert snap.write_error is None

        after = Snapshot(db)
        try:
            new_rows = [(e.id, e.path, e.parent_id, e.name, e.is_dir,
                         e.size, e.mtime)
                        for e in sorted(after.iter_entries(),
                                        key=lambda e: e.id)]
            new_stats = {e.id: after.stats(e.id)
                         for e in after.iter_entries() if e.is_dir}
            new_errors = after.errors()
        finally:
            after.close()
        # The database now holds exactly the arrays' result.
        assert new_rows == live_rows
        assert new_errors == live_errors
        for fid, totals in live_stats.items():
            stats = new_stats[fid]
            assert (stats.files, stats.subfolders, stats.bytes) == totals
    finally:
        snap.close()


def test_background_read_survives_buffer_release(tree, tmp_path):
    """A reader that started iterating the arrays before the background
    write finished keeps the captured buffers through the release: the
    iteration completes even though the writer commits, signals
    ``write_done`` and drops the buffers in between.
    """
    db = str(tmp_path / "bg_release.sqlite")
    gate = threading.Event()

    def hold_at_first_phase(phase, frac, detail):
        if not gate.is_set():
            gate.wait(30)

    snap = scan(str(tree), db, background_write=True,
                phase_progress=hold_at_first_phase)
    try:
        assert not snap.write_done.is_set()

        rows = []
        pre = {}

        def reader():
            # Capture a slice and a root lookup first (both finish before any
            # release can land: the release only starts once the main thread
            # sees the first iter_rows row, which is produced after these).
            # Then run the long iteration that straddles the writer's
            # commit + release.
            pre["slice"] = snap.arrays[1:3]
            pre["root"] = snap.arrays.root_id()
            rows.extend(snap.arrays.iter_rows())

        # The writer is parked before the commit, so the reader starts
        # and captures its buffers well before any release; wait until
        # the first row proves the capture happened.
        t = threading.Thread(target=reader, name="arrays-reader",
                             daemon=True)
        t.start()
        deadline = time.monotonic() + 5
        while not rows and time.monotonic() < deadline:
            time.sleep(0.01)
        assert rows, "reader thread never started"

        gate.set()  # writer commits, signals write_done, releases
        assert snap.write_done.wait(30)
        assert snap.write_error is None
        t.join(30)
        assert not t.is_alive()

        # The release really happened: fresh reads now fail, but the
        # in-flight iteration above finished over the captured buffers.
        with pytest.raises(RuntimeError, match="released"):
            len(snap.arrays)

        # The slice and the root lookup the reader captured before the
        # release match the in-flight iteration's rows (themselves checked
        # against the database below): the buffers each call captured at the
        # start of it served the whole operation.
        assert pre["slice"] == rows[1:3]
        assert pre["root"] == rows[0][0]

        after = Snapshot(db)
        try:
            db_rows = sorted(
                ((e.id, e.path, e.parent_id, e.name, e.is_dir, e.size,
                  e.mtime) for e in after.iter_entries()),
                key=lambda r: r[0])
        finally:
            after.close()
        assert sorted(rows, key=lambda r: r[0]) == db_rows
    finally:
        snap.close()


@pytest.fixture
def native_rows(tmp_path):
    from _duplitree_scan import walk_native

    for name in ("a.txt", "b.txt"):
        (tmp_path / name).touch()
    return walk_native(str(tmp_path), tmp_path.name, tmp_path.stat().st_mtime)


def test_slice_survives_a_release_landing_mid_build(monkeypatch, native_rows):
    """A slice that started before a release builds every row from the
    columns it captured at the start of the call: the writer's release
    (dropping the buffers and the caches) can land in the middle of the
    row build and must not abort the slice or drop the rows it already
    owes (I8).  The same start-capture serves the indexed lookups, which
    now fail cleanly once the release has happened."""
    from duplitree.snapshot import EntryArrays

    arrays = EntryArrays(native_rows)
    expected = [arrays.row_at(i) for i in range(len(arrays))]

    # fire the release in the middle of the slice's row build
    original_row = EntryArrays._row

    def release_mid_slice(cols, pos, root_name):
        if pos == 2:
            arrays.release()
        return original_row(cols, pos, root_name)

    monkeypatch.setattr(EntryArrays, "_row",
                        staticmethod(release_mid_slice))

    rows = arrays[:]      # full slice; the release lands mid-build
    assert rows == expected, \
        "the slice finished over the buffers it captured at the start"

    # once the release has landed, a fresh read or lookup fails cleanly
    with pytest.raises(RuntimeError, match="released"):
        arrays[0]
    with pytest.raises(RuntimeError, match="released"):
        arrays.root_id()
    with pytest.raises(RuntimeError, match="released"):
        arrays.by_path("a.txt")


def test_index_lookups_survive_a_release_landing_mid_build(monkeypatch, native_rows):
    """An index lookup builds its index from the columns it captured at
    the start of the call: a release landing between the column capture
    and the index build drops the buffers and the cache behind the
    in-flight call, which still finishes over its captured columns (I8).
    The path-index and the id-index builds are checked the same way; once
    the release has landed, a fresh lookup fails cleanly."""
    from duplitree.snapshot import EntryArrays


    # fire the release right after the column capture of the lookup the
    # test names in ``target`` (at most once per call)
    original_require = EntryArrays._require_columns
    target = {}

    def release_mid_lookup():
        cols = original_require(target["arrays"])
        if target.get("fire"):
            target["fire"] = False
            target["arrays"].release()
        return cols

    monkeypatch.setattr(EntryArrays, "_require_columns",
                        staticmethod(release_mid_lookup))

    # the path-index build straddles the release
    target.update(arrays=EntryArrays(native_rows), fire=True)
    assert target["arrays"].root_id() == 1
    # the id-index build straddles the release
    target.update(arrays=EntryArrays(native_rows), fire=True)
    assert target["arrays"].entry_by_id(3).path == "b.txt"

    # once the release has landed, a fresh lookup fails cleanly
    with pytest.raises(RuntimeError, match="released"):
        target["arrays"].root_id()


def test_background_first_scan_failure_leaves_no_database(tree, tmp_path):
    """A background write that fails before the commit on a brand-new
    destination reports the failure, keeps the in-memory result, and
    leaves no usable (schema-less) database behind.
    """
    db = str(tmp_path / "bg_fail.sqlite")

    def fail_at_insert(phase, frac, detail):
        if phase == "insert":
            raise sqlite3.OperationalError("injected write failure")

    snap = scan(str(tree), db, background_write=True,
                phase_progress=fail_at_insert)
    try:
        assert snap.write_done.wait(30)
        assert isinstance(snap.write_error, sqlite3.OperationalError)
        # The in-memory result is kept as the fallback.
        assert len(snap.arrays) > 0

        # The caller's snapshot connects lazily and the scan closed its
        # own connection before the writer thread started, so no handle
        # survived the unlink: nothing may be left at the path.
        assert not os.path.exists(db), \
            "the failed first background write left a file behind"

        # The next scan can reuse the destination and commits fully.
        again = scan(str(tree), db)
        try:
            assert len(list(again.iter_entries())) == len(snap.arrays)
        finally:
            again.close()
    finally:
        snap.close()


def test_snapshot_query_refuses_to_recreate_a_removed_database_file(tree, tmp_path):
    """The first background scan fails and removes its empty destination
    file; the reader holding the Snapshot handed out by that scan must not
    recreate a new (empty) database at the path on its first lazy query,
    which would masquerade as an empty scan result.  The query raises
    FileNotFoundError and leaves no file behind."""
    db = str(tmp_path / "gone.sqlite")

    def fail_at_insert(phase, frac, detail):
        if phase == "insert":
            raise sqlite3.OperationalError("injected write failure")

    snap = scan(str(tree), db, background_write=True,
                phase_progress=fail_at_insert)
    try:
        assert snap.write_done.wait(30)
        assert isinstance(snap.write_error, sqlite3.OperationalError)
        assert not os.path.exists(db)
        with pytest.raises(FileNotFoundError):
            snap.root_id
        assert not os.path.exists(db), \
            "the reader recreated the deleted database file"
    finally:
        snap.close()


def test_foreground_first_scan_failure_leaves_no_database(tree, tmp_path):
    """A foreground scan that fails before the commit on a brand-new
    destination rolls the whole transaction back and removes the
    destination: the write connection is closed before the unlink
    (I9), so on Windows the file lock is gone and no schema-less
    database (or its journals) survives at the path."""
    db = str(tmp_path / "fg_fail.sqlite")

    def fail_at_insert(phase, frac, detail):
        if phase == "insert":
            raise RuntimeError("injected write failure")

    with pytest.raises(RuntimeError, match="injected write failure"):
        scan(str(tree), db, phase_progress=fail_at_insert)
    assert not os.path.exists(db), \
        "the failed first scan left a file behind at the destination"

    # The next scan of the same destination commits fully.
    again = scan(str(tree), db)
    try:
        assert len(list(again.iter_entries())) > 0
    finally:
        again.close()


def test_background_post_commit_failure_keeps_new_snapshot(tree, tmp_path):
    """A progress callback that raises after the commit must not be
    reported as a write failure: the new snapshot is the live one, so
    ``write_error`` stays empty and the arrays are released.
    """
    db = str(tmp_path / "bg_postcommit.sqlite")

    def fail_after_commit(phase, frac, detail):
        if phase == "commit" and frac >= 1.0:
            raise RuntimeError("injected callback failure after commit")

    snap = scan(str(tree), db, background_write=True,
                phase_progress=fail_after_commit)
    try:
        assert snap.write_done.wait(30)
        assert snap.write_error is None
        # The write committed: the arrays were released.
        with pytest.raises(RuntimeError, match="released"):
            len(snap.arrays)

        after = Snapshot(db)
        try:
            count = len(list(after.iter_entries()))
        finally:
            after.close()
        assert count > 0
    finally:
        snap.close()


def test_get_returns_entry_and_keyerror(snapshot):
    entry = snapshot.get(snapshot.root_id)
    assert isinstance(entry, Entry)
    assert entry.path == ""
    with pytest.raises(KeyError):
        snapshot.get(999999)


def test_snapshot_context_manager(tree, tmp_path):
    scan(str(tree), str(tmp_path / "ctx.sqlite"))
    with Snapshot(str(tmp_path / "ctx.sqlite")) as snap:
        assert snap.by_path("one.txt") is not None
    # Reopening after close still works (a fresh connection).
    with Snapshot(str(tmp_path / "ctx.sqlite")) as snap:
        assert snap.root_id == snap.by_path("").id


# --------------------------------------------------------------------------- #
# breadth-first walk                                                           #
# --------------------------------------------------------------------------- #


def _entry_depth(rel_path: str) -> int:
    """Depth below the scan root (0 for the root itself)."""
    return len(rel_path.split("/")) if rel_path else 0


def test_walk_visits_levels_breadth_first(snapshot):
    """All depth-1 entries come before any depth-2, and so on."""
    entries = snapshot.iter_entries()  # id order
    depths = [_entry_depth(e.path) for e in entries]
    # Breadth-first: depth never decreases along the id sequence.
    assert depths == sorted(depths)
    by_level: dict[int, set[str]] = {}
    for entry in entries:
        by_level.setdefault(_entry_depth(entry.path), set()).add(entry.path)
    assert by_level[0] == {""}
    # Skipped names stay out of every level.
    assert by_level[1] == {"a", "one.txt", "two.txt", "sub", "empty",
                           "Prüfstatik"}
    assert by_level[2] == {"a/b", "a/b2.txt", "sub/three.txt", "sub/deep",
                           "Prüfstatik/Bericht  doppelt.pdf"}
    assert by_level[3] == {"a/b/c", "sub/deep/four.txt"}
    assert by_level[4] == {"a/b/c/leaf.txt"}


def _reference_dfs_walk(root_abs: str) -> tuple[list[tuple], list[tuple[str, str]]]:
    """Entries/errors of the pre-BFS depth-first walk, as a reference.

    Replicates the old scanner: an explicit LIFO stack over ``os.scandir``,
    ids assigned when a folder is pushed, the same skip and link rules.
    """
    import duplitree.snapshot as m

    root_lstat = os.lstat(root_abs)
    root_name = os.path.basename(root_abs) or root_abs
    entries: list[tuple] = [
        (1, "", None, root_name, 1, 0, root_lstat.st_mtime)
    ]
    errors: list[tuple[str, str]] = []
    stack: list[tuple[int, str, str]] = [(1, "", root_abs)]
    next_id = 2
    while stack:
        parent_id, parent_rel, parent_abs = stack.pop()
        try:
            with os.scandir(parent_abs) as it:
                children = list(it)
        except OSError as exc:
            errors.append((parent_rel, f"{type(exc).__name__}: {exc}"))
            continue
        for child in children:
            try:
                st = child.stat(follow_symlinks=False)
            except OSError as exc:
                errors.append((
                    f"{parent_rel}/{child.name}" if parent_rel else child.name,
                    f"{type(exc).__name__}: {exc}",
                ))
                continue
            name = child.name
            if child.is_symlink() or child.is_junction():
                errors.append((
                    f"{parent_rel}/{name}" if parent_rel else name,
                    "skipped link",
                ))
                continue
            is_dir = child.is_dir(follow_symlinks=False)
            lowered = name.lower()
            if is_dir:
                if lowered in m.SKIP_DIRS:
                    continue
            elif lowered in m.SKIP_FILES:
                continue
            rel = f"{parent_rel}/{name}" if parent_rel else name
            size = 0 if is_dir else st.st_size
            entries.append((next_id, rel, parent_id, name,
                            1 if is_dir else 0, size, st.st_mtime))
            if is_dir:
                stack.append((next_id, rel, os.path.join(parent_abs, name)))
            next_id += 1
    return entries, errors


def _write_reference_db(db_path: str, root_abs: str,
                        entries: list[tuple], errors: list[tuple[str, str]]) -> None:
    """Write reference-walk entries into a snapshot database file."""
    conn = sqlite3.connect(db_path, isolation_level=None)
    try:
        conn.execute("BEGIN")
        for statement in snapshot_module._SCHEMA_TABLES + snapshot_module._SCHEMA_INDEXES:
            conn.execute(statement)
        snapshot_module._flush_entries(conn, entries)
        snapshot_module._flush_errors(conn, errors)
        snapshot_module._store_stats(conn, entries)
        conn.execute("INSERT INTO meta (key, value) VALUES ('root', ?)",
                     (root_abs,))
        conn.execute("COMMIT")
    finally:
        conn.close()


def test_bfs_db_rows_identical_to_depth_first_reference(tree, tmp_path):
    """The BFS walk yields the same database content as the old DFS walk.

    Entry ids are assigned in walk order and therefore differ between the
    two walks; every other row attribute and the parent relationships must
    match once ids are resolved through relative paths.
    """
    root_abs = os.path.abspath(str(tree))
    scan(str(tree), str(tmp_path / "bfs.sqlite"))
    ref_entries, ref_errors = _reference_dfs_walk(root_abs)
    _write_reference_db(str(tmp_path / "dfs.sqlite"), root_abs,
                        ref_entries, ref_errors)
    with Snapshot(str(tmp_path / "bfs.sqlite")) as bfs, \
         Snapshot(str(tmp_path / "dfs.sqlite")) as dfs:
        assert len(bfs.iter_entries()) == len(dfs.iter_entries())
        bfs_by_path = {e.path: e for e in bfs.iter_entries()}
        dfs_by_path = {e.path: e for e in dfs.iter_entries()}
        for path, entry in dfs_by_path.items():
            twin = bfs_by_path[path]
            assert (twin.name, twin.is_dir, twin.size) == \
                (entry.name, entry.is_dir, entry.size)
            # File mtimes are stable; directory mtimes can be refreshed by
            # the OS between the two walks, so they are not compared.
            if not entry.is_dir:
                assert twin.mtime == entry.mtime
            # Parent ids are valid: they resolve to the same parent path in
            # both databases (only the root itself has no parent).
            if path == "":
                assert twin.parent_id is None and entry.parent_id is None
            else:
                parent = path.rsplit("/", 1)[0] if "/" in path else ""
                assert twin.parent_id == bfs_by_path[parent].id
                assert entry.parent_id == dfs_by_path[parent].id
        # Every folder aggregates to the same recursive totals.
        for path, entry in bfs_by_path.items():
            assert bfs.stats(entry.id) == dfs.stats(dfs_by_path[path].id), path
    # The walk's error handling is unchanged as well.
    with Snapshot(str(tmp_path / "bfs.sqlite")) as bfs:
        assert sorted(bfs.errors()) == sorted(ref_errors)


# --------------------------------------------------------------------------- #
# live queue progress: throttle, copies, forced milestones                    #
# --------------------------------------------------------------------------- #


def _drain(out: "queue.Queue") -> list[dict]:
    states = []
    while True:
        try:
            states.append(out.get_nowait())
        except queue.Empty:
            return states


def test_live_progress_throttles_and_publishes_copies():
    out: "queue.Queue" = queue.Queue()
    live = snapshot_module.LiveProgress(out, interval=0.05)
    state = {"entries": 0, "bytes": 0, "files": 0, "level": 1,
             "top": {}, "top_files": {}, "top_done": {}}

    def feed():
        # Marks for ~0.5 s of wall time: the 50 ms throttle drops most
        # of them, whatever the machine's timer granularity.
        i = 0
        end = time.monotonic() + 0.5
        while time.monotonic() < end:
            i += 1
            state["entries"] = i
            live.publish(state)
            time.sleep(0.02)

    # The walk publishes from its own thread; the queue is the only
    # channel that crosses the thread boundary.
    thread = threading.Thread(target=feed, daemon=True)
    thread.start()
    thread.join()
    # The walk force-publishes the final state once it is done.
    final_entries = state["entries"]
    live.publish(state, force=True)
    states = _drain(out)
    assert 4 <= len(states) <= 16
    assert [s["entries"] for s in states] == sorted(s["entries"] for s in states)
    assert states[-1]["entries"] == final_entries
    # Published states are copies: the walk's dict keeps moving on.
    state["top"] = {"hacked": 1}
    assert all(s["top"] != {"hacked": 1} for s in states)


def test_live_progress_force_bypasses_the_throttle():
    out: "queue.Queue" = queue.Queue()
    live = snapshot_module.LiveProgress(out, interval=100.0)
    state = {"entries": 1, "bytes": 0, "files": 0, "level": 1, "top": {}}
    live.publish(state)             # first publish always goes through
    live.publish(state)             # throttled away
    live.publish(state, force=True)  # milestone: always published
    states = _drain(out)
    assert len(states) == 2
    assert all(s["entries"] == 1 for s in states)


# --------------------------------------------------------------------------- #
# worker pool: identical rows to the serial scan                              #
# --------------------------------------------------------------------------- #


def _build_identity_tree(base):
    """A generated tree for the serial/parallel identity check.

    Covers nesting, unicode names (incl. a case-only-differing pair on a
    case-insensitive file system), empty folders at two levels, a long
    relative path (well over the old 260-char limit), skipped names inside
    a subfolder, and -- on Windows -- a junction that neither walk may
    follow.
    """
    root = base / "identroot"
    (root / "alpha").mkdir(parents=True)
    (root / "alpha" / "β-unicode").mkdir()
    (root / "alpha" / "β-unicode" / "leaf.txt").write_bytes(b"123")
    (root / "alpha" / "ümlaut file.txt").write_bytes(b"12345")
    (root / "alpha" / "empty2").mkdir()
    (root / "alpha" / "desktop.ini").write_bytes(b"id")
    (root / "top.txt").write_bytes(b"0123456789")
    (root / "empty").mkdir()
    (root / "Apple.txt").write_bytes(b"A")
    if os.name == "nt":
        # "apple.txt" differs from "Apple.txt" by case only: the pair
        # exists on NTFS and stresses the case-sensitive tie-break.
        (root / "apple.txt").write_bytes(b"a")
    # A deep, long relative path under root (roughly 380 chars).
    cur = root / "long"
    cur.mkdir()
    for i in range(13):
        cur = cur / f"L{i:02d}-{'x' * 24}"
        cur.mkdir()
    (cur / "deep.txt").write_bytes(b"deep" * 10)
    assert len(str(cur)) > 260  # really beyond the old MAX_PATH limit
    if os.name == "nt":
        import _winapi

        (root / "target").mkdir()
        (root / "target" / "data.bin").write_bytes(b"t" * 7)
        _winapi.CreateJunction(str(root / "target"), str(root / "link"))
    return root



def test_parallel_scan_rows_identical_to_serial_scan(tmp_path):
    """End to end: scan() with the worker pool and with workers=1 commit
    the same snapshot content (entries, stats, errors) for the same tree."""
    root = _build_identity_tree(tmp_path)
    serial_db = str(tmp_path / "ident-serial.sqlite")
    parallel_db = str(tmp_path / "ident-parallel.sqlite")
    scan(str(root), serial_db, workers=1)
    scan(str(root), parallel_db, workers=8)
    with Snapshot(serial_db) as serial, Snapshot(parallel_db) as parallel:
        serial_by_path = {e.path: e for e in serial.iter_entries()}
        parallel_by_path = {e.path: e for e in parallel.iter_entries()}
        assert set(serial_by_path) == set(parallel_by_path)
        for path, s in serial_by_path.items():
            p = parallel_by_path[path]
            assert (s.name, s.is_dir, s.size) == (p.name, p.is_dir, p.size)
            if not s.is_dir:
                assert s.mtime == p.mtime
            # Every folder aggregates to the same recursive totals.
            assert serial.stats(s.id) == parallel.stats(p.id), path
        # The committed error sets match.
        assert sorted(serial.errors()) == sorted(parallel.errors())
    # The default is one worker (serial walk); a pool can still be requested.
    default = snapshot_module.default_worker_count()
    assert default == 1


@pytest.mark.skipif(os.name != "nt", reason="drive roots are a Windows concept")
def test_volume_root_recognition():
    assert snapshot_module._volume_root("d:\\") == "d:\\"
    assert snapshot_module._volume_root("d:/") == "d:\\"
    assert snapshot_module._volume_root("d:\\sub") is None
    assert snapshot_module._volume_root("d:") == "d:\\"
    assert snapshot_module._volume_root("\\\\server\\share") == \
        "\\\\server\\share\\"
    assert snapshot_module._volume_root("\\\\server\\share\\a") is None
    assert snapshot_module._volume_root("relative\\path") is None


# --------------------------------------------------------------------------- #
# Remembered scan counts: concurrent writers, strict validation               #
# --------------------------------------------------------------------------- #


def test_remember_entries_from_concurrent_writers_keeps_every_count(tmp_path):
    """Two (here four) writers racing on one counts file: the lock file
    serializes the read-modify-replace, every count survives, the file stays
    valid JSON and no temporary file is left behind."""
    path = tmp_path / "scan_counts.json"

    def writer(n: int) -> None:
        for i in range(25):
            remember_entries(f"/w{n}/{i}", 1000 + i, path=str(path))

    threads = [threading.Thread(target=writer, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert len(data) == 100
    assert list(tmp_path.glob(".scan-counts-*.tmp")) == []


def test_remember_entries_rejects_invalid_counts(tmp_path):
    path = tmp_path / "scan_counts.json"
    for bad in (True, 0, -4, 1.5, "4"):
        remember_entries("/f", bad, path=str(path))
    assert not path.exists()      # nothing was written



