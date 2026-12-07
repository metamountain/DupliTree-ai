"""Behaviour tests of the native ``_duplitree_scan`` walk (the only walk
of ``duplitree.snapshot``).

The walker is pointed at real temporary Windows trees and the tests
check its rows (ids, relative paths, parent links, names, types, sizes,
exact mtimes), error lists, progress marks, cancellation behaviour and
the ``export_chunk`` arena view.

Contract: one-based contiguous ids (``1`` = root) in breadth-first
order; links (symlinks and junctions, never other reparse points) are
never followed or listed and are recorded as ``(rel_path, "skipped
link")`` even when the link is dangling or its name is an excluded one;
``SKIP_DIRS`` / ``SKIP_FILES`` are matched case-insensitively and
type-sensitive.

Host note (mtime stability): on this machine the first enumeration of a
freshly created directory rewrites its last-write time (short-name /
index bookkeeping), so every tree is settled with a throwaway safe
enumeration (:func:`_settle_tree`, never following links or junctions)
before the walks, which stabilises all directory mtimes.  The mtime
conversion itself is verified independently by the cargo unit tests and
a ctypes ``SetFileTime`` probe against the CPython interpreter.

Windows-only: the native walker and the junction / reparse-tag rules it
implements are platform-specific.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import pytest

import _duplitree_scan as rust
from duplitree import snapshot

pytestmark = pytest.mark.skipif(os.name != "nt", reason="native walker is Windows-only")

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
    time.sleep(0.1)


def _rows(result) -> list[tuple]:
    """``(id, rel, parent_id, name, is_dir, size, mtime)`` for all rows."""
    return result.entries_for_test()


# ---------------------------------------------------------------------------
# 1. serial vs. pooled walk: identical entry sets                          #
# ---------------------------------------------------------------------------

def _build_standard_tree(base: Path) -> Path:
    """A small tree covering normal entries plus the skip-name rules.

    Type-sensitive rules: a DIRECTORY named like a skip-file name is kept
    (``desktop.ini/``), a FILE named like a skip-dir name is kept
    (``@eaDir``, ``#Recycle``).  Case-insensitive rules: a FILE named
    ``Thumbs.db`` is dropped, a DIRECTORY named ``$RECYCLE.BIN`` is
    dropped.  Sibling names never collide case-insensitively (NTFS).
    """
    root = base / "stdroot"
    (root / "a" / "b").mkdir(parents=True)
    (root / "a" / "b" / "leaf.txt").write_bytes(b"12345")     # 5 bytes
    (root / "a" / "b2.txt").write_bytes(b"1234567890")        # 10 bytes
    (root / "cloud").mkdir()
    (root / "cloud" / "data.dat").write_bytes(b"123456789")   # 9 bytes
    (root / "one.txt").write_bytes(b"1234")                   # 4 bytes
    (root / "two.txt").write_bytes(b"12345678")               # 8 bytes
    (root / "empty.bin").write_bytes(b"")                     # 0 bytes
    # Type-sensitive: directory with a skip-FILE name -> kept, descended.
    (root / "desktop.ini").mkdir()
    (root / "desktop.ini" / "kept-child.txt").write_bytes(b"k")
    # Type-sensitive: files with skip-DIR names -> kept.
    (root / "@eaDir").write_bytes(b"xx")
    (root / "#Recycle").write_bytes(b"y")
    # Case-insensitive skips (other spellings of the skip names).
    (root / "Thumbs.db").write_bytes(b"x")
    for name in ("$RECYCLE.BIN", "duplikill-bin",
                 ".synologyworkingdirectory"):
        (root / name).mkdir()
        (root / name / "junk.txt").write_bytes(b"x")
    return root


def test_serial_and_native_parallel_keep_the_same_rows(tmp_path):
    # Both modes keep the same ENTRY SET (the id order of a level may
    # differ between enumeration order and sorted order).
    root = _build_standard_tree(tmp_path)
    _settle_tree(root)

    def content(rows):
        # (rel, name, is_dir, size, mtime)
        return {(r[1], r[3], r[4], r[5], r[6]) for r in rows}

    serial = content(_rust_walk(root, workers=1).entries_for_test())
    parallel = content(_rust_walk(root, workers=4).entries_for_test())
    assert serial == parallel


# ---------------------------------------------------------------------------
# 2. cancellation                                                          #
# ---------------------------------------------------------------------------

def test_cancel_preset_before_walk(tmp_path):
    root = _build_standard_tree(tmp_path)
    stop = threading.Event()
    stop.set()
    fired: list[int] = []

    def progress_cb(n: int, rel: str) -> None:
        fired.append(n)

    with pytest.raises(rust.NativeScanCancelled):
        _rust_walk(root, workers=1, stop=stop, progress_cb=progress_cb)
    assert fired == []  # the stop event was polled before any entry


def test_cancel_mid_walk_via_progress_callback(tmp_path):
    # One level of 10 dirs x 30 files: the level-1 listing (310 entries
    # plus the root) crosses the 200 mark, the callback sets the stop
    # event there, and the walk stops at the next directory boundary
    # before any level-2 directory is entered.
    root = tmp_path / "cancelroot"
    root.mkdir()
    for d in range(10):
        sub = root / f"sub{d}"
        sub.mkdir()
        for i in range(30):
            (sub / f"f{i:02d}.txt").write_bytes(b"")

    stop = threading.Event()
    fired: list[int] = []

    def progress_cb(n: int, rel: str) -> None:
        fired.append(n)
        if n == 200:
            stop.set()

    with pytest.raises(rust.NativeScanCancelled):
        _rust_walk(root, workers=1, stop=stop, progress_cb=progress_cb)
    assert fired == [200]  # the walk stopped right after the mark
    assert stop.is_set()


def test_cancel_preset_parallel(tmp_path):
    root = _build_standard_tree(tmp_path)
    stop = threading.Event()
    stop.set()
    with pytest.raises(rust.NativeScanCancelled):
        _rust_walk(root, workers=4, stop=stop)


# ---------------------------------------------------------------------------
# 3. export_chunk bounded chunking                                         #
# ---------------------------------------------------------------------------

def test_export_chunk_covers_the_whole_arena(tmp_path):
    root = _build_standard_tree(tmp_path)
    res = _rust_walk(root, workers=4)
    n = len(res)
    full = {row[0]: row for row in res.entries_for_test()}
    # ``entries_for_test`` reports the root's parent as None,
    # ``export_chunk`` as -1 (the SQL convention).
    assert full[1][2] is None
    assert full[1][1] == "" and full[1][3] == res.root_name()
    assert full[1][4] == 1 and full[1][5] == 0

    # Walk the arena in bounded chunks that do not divide the length.
    chunk = 7
    all_ids: list[int] = []
    start = 0
    while start < n:
        ids, parents, is_dirs, sizes, mtimes, rels = \
            res.export_chunk(start, chunk)
        assert len(ids) == len(parents) == len(is_dirs) == len(sizes) == \
            len(mtimes) == len(rels)
        assert len(ids) == min(chunk, n - start)
        for i, p, d, s, m, rel in zip(ids, parents, is_dirs, sizes,
                                      mtimes, rels):
            f = full[i]  # (id, rel, parent, name, is_dir, size, mtime)
            assert rel == f[1], f"rel mismatch at id {i}"
            assert p == (-1 if f[2] is None else f[2]), f"parent at id {i}"
            assert d == f[4] and s == f[5], f"dir/size at id {i}"
            assert m == f[6], f"mtime at id {i}"
        all_ids.extend(ids)
        start += chunk
    # Contiguous 1-based ids over the whole arena, in row order.
    assert all_ids == list(range(1, n + 1))
    # Past the end: empty tuples.
    assert res.export_chunk(n, 5) == ([], [], [], [], [], [])
    assert res.export_chunk(n + 40, 1) == ([], [], [], [], [], [])


# ---------------------------------------------------------------------------
# 4. native-only edge cases: NUL roots, surrogate roots, chunk overflow    #
# ---------------------------------------------------------------------------

def test_root_abs_with_embedded_nul_raises_value_error(tmp_path):
    root = _build_standard_tree(tmp_path)
    root_abs, root_name, root_mtime = _preflight(root)
    with pytest.raises(ValueError, match="root_abs contains embedded NUL"):
        rust.walk_native(root_abs + "\x00", root_name, root_mtime, 4)
    with pytest.raises(ValueError, match="root_name contains embedded NUL"):
        rust.walk_native(root_abs, root_name + "\x00", root_mtime, 4)


def test_root_name_with_unpaired_surrogate_round_trips(tmp_path):
    # A root display name carrying an unpaired surrogate (only possible
    # via surrogatepass on the Python side) must survive the walk
    # untouched: no U+FFFD replacement anywhere on the round trip.
    root = _build_standard_tree(tmp_path)
    root_abs, _, root_mtime = _preflight(root)
    name = "\ud800R"
    res = rust.walk_native(root_abs, name, root_mtime, 4)
    assert res.root_name() == name
    # The row view must carry the same name for the root row.
    assert _rows(res)[0][3] == name


def test_root_abs_with_unpaired_surrogate_keeps_units(tmp_path):
    # A scan root that contains an unpaired surrogate cannot name a real
    # directory: the root listing is recorded as an error, but the code
    # units must still survive the round trip into result.root_abs()
    # (zero U+FFFD replacement).
    root = _build_standard_tree(tmp_path)
    _, _, root_mtime = _preflight(root)
    base = str(root)
    weird = base[: -len("stdroot")] + "\\" + "\ud800root"
    res = rust.walk_native(weird, "\ud800name", root_mtime, 4)
    assert res.root_abs() == weird
    assert res.root_name() == "\ud800name"
    assert res.errors(), "the bogus root listing must be recorded as an error"


def test_export_chunk_with_huge_count(tmp_path):
    # count = sys.maxsize (2**63 - 1) with start > 0 must not overflow:
    # it simply yields the remaining entries.
    root = _build_standard_tree(tmp_path)
    res = _rust_walk(root, workers=4)
    n = len(res)
    ids, parents, is_dirs, sizes, mtimes, rels = res.export_chunk(3, 2**63 - 1)
    assert len(ids) == n - 3
    assert ids == list(range(4, n + 1))
    # Past the end: still empty, even with the huge count.
    assert res.export_chunk(n, 2**63 - 1) == ([], [], [], [], [], [])



