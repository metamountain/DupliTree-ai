"""Tests for the duplicate file finder (duplitree.dupes).

All trees are built in pytest's ``tmp_path``; the finder itself only reads
the scanned files and never modifies them.  Where a test simulates the
real world (a file deleted or touched *after* the scan), the tree is
changed after the scan, never during.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import threading
import time
from pathlib import Path

import pytest

from duplitree.dupes import (
    PARTIAL_SIZE,
    DupesCancelled,
    find_duplicates,
)
from duplitree.snapshot import scan


def build_tree(tmp_path, spec) -> Path:
    """Create the tree described by ``{relative path: bytes}`` under tmp_path.

    Paths use ``/`` as separator, exactly as the snapshot stores them.
    Returns the absolute root.
    """
    root = tmp_path / "root"
    root.mkdir()
    for rel, data in spec.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return root


def make_snapshot(tmp_path, spec, db_name="snapshot.sqlite"):
    """Build ``spec`` under tmp_path, scan it, return ``(root, snapshot)``."""
    root = build_tree(tmp_path, spec)
    snap = scan(str(root), str(tmp_path / db_name))
    return root, snap


def db_tables(db_path):
    conn = sqlite3.connect(db_path)
    try:
        return {
            row[0] for row in conn.execute("SELECT name FROM sqlite_master")
        }
    finally:
        conn.close()


def table_rows(db_path, table):
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute(f"SELECT * FROM {table}").fetchall()
    finally:
        conn.close()


def blake(data: bytes) -> str:
    """The same blake2b(digest_size=16) hex digest the finder uses."""
    return hashlib.blake2b(data, digest_size=16).hexdigest()


# ---------------------------------------------------------------------- #
# basic grouping                                                         #
# ---------------------------------------------------------------------- #


def test_identical_files_in_different_folders_are_grouped(tmp_path):
    root, snap = make_snapshot(
        tmp_path,
        {
            "a/report.pdf": b"hello world",
            "b/report.pdf": b"hello world",
            "c/deep/report.pdf": b"hello world",
            "b/other.txt": b"something else entirely",
            "top/unique.bin": b"u" * 123,
        },
    )
    try:
        result = find_duplicates(snap)
    finally:
        snap.close()
    assert [group.paths for group in result.groups] == [
        ("a/report.pdf", "b/report.pdf", "c/deep/report.pdf"),
    ]
    group = result.groups[0]
    assert group.size == 11
    # Small files reuse the partial hash, which covers the whole file.
    assert group.digest == blake(b"hello world")
    assert result.errors == []
    assert result.files_hashed == 3
    assert result.bytes_read == 33
    assert result.wasted_bytes == 22


def test_same_size_different_content_is_not_grouped(tmp_path):
    root, snap = make_snapshot(
        tmp_path,
        {
            "x1.bin": b"a" * 100,
            "x2.bin": b"b" * 100,
            "y1.bin": b"c" * 50,
            "y2.bin": b"c" * 50,
        },
    )
    try:
        result = find_duplicates(snap)
    finally:
        snap.close()
    # The size-100 pair differs in content; only the size-50 pair is a group.
    assert [group.paths for group in result.groups] == [("y1.bin", "y2.bin")]
    assert result.files_hashed == 4
    assert result.bytes_read == 300
    assert result.wasted_bytes == 50


def test_equal_prefix_but_different_tail_is_not_grouped(tmp_path):
    # Two files share their first 64 KiB exactly and differ afterwards
    # (each ~96 KiB in total); the identical copy of one of them must
    # still be found.
    prefix = bytes(range(256)) * 256  # exactly 64 KiB
    assert len(prefix) == PARTIAL_SIZE
    data_a = prefix + b"A" * 32768
    data_b = prefix + b"B" * 32768
    root, snap = make_snapshot(
        tmp_path,
        {"long/a.bin": data_a, "long/b.bin": data_b, "long/a_copy.bin": data_a},
    )
    try:
        result = find_duplicates(snap)
    finally:
        snap.close()
    assert [group.paths for group in result.groups] == [
        ("long/a.bin", "long/a_copy.bin"),
    ]
    group = result.groups[0]
    assert group.size == len(data_a)
    assert group.digest == blake(data_a)
    assert result.files_hashed == 3
    # Each file is read twice: the 64 KiB prefix, then the whole file for
    # the full hash (only files <= 64 KiB reuse the partial hash).
    assert result.bytes_read == 3 * (len(data_a) + PARTIAL_SIZE)
    assert result.wasted_bytes == len(data_a)


def test_different_sizes_with_equal_prefix_are_not_mixed(tmp_path):
    # Two files of exactly the prefix length and three longer files that
    # start with the same 64 KiB: the prefix hash collides across the size
    # buckets, so the buckets must stay separate and the longer files must
    # only be grouped by their full digest.  l2 differs after the prefix
    # and remains ungrouped.
    prefix = bytes(range(256)) * 256  # exactly 64 KiB
    assert len(prefix) == PARTIAL_SIZE
    tail_a = b"A" * 32768
    root, snap = make_snapshot(
        tmp_path,
        {
            # Created first so the scan reaches them before the files of
            # the other size bucket.
            "s1.bin": prefix,
            "s2.bin": prefix,
            "d/l1.bin": prefix + tail_a,
            "d/l2.bin": prefix + b"B" * 32768,
            "d/l3.bin": prefix + tail_a,
        },
    )
    try:
        result = find_duplicates(snap)
    finally:
        snap.close()
    # Exactly two groups, one per size bucket; a group never mixes sizes.
    assert [
        (group.size, group.paths, group.digest)
        for group in result.groups
    ] == [
        (PARTIAL_SIZE + 32768, ("d/l1.bin", "d/l3.bin"),
         blake(prefix + tail_a)),
        (PARTIAL_SIZE, ("s1.bin", "s2.bin"), blake(prefix)),
    ]
    assert result.errors == []
    assert result.files_hashed == 5
    # The prefix-sized files are read once; the longer files are read as
    # prefix plus whole file.
    assert result.bytes_read == (
        2 * PARTIAL_SIZE + 3 * (PARTIAL_SIZE + PARTIAL_SIZE + 32768)
    )
    assert result.wasted_bytes == (PARTIAL_SIZE + 32768) + PARTIAL_SIZE


# ---------------------------------------------------------------------- #
# ordering and wasted bytes                                              #
# ---------------------------------------------------------------------- #


def test_groups_ordered_by_wasted_bytes_then_digest(tmp_path):
    root, snap = make_snapshot(
        tmp_path,
        {
            "big/one.bin": b"B" * 1000,
            "big/two.bin": b"B" * 1000,  # wasted 1000
            "mid/one.bin": b"m" * 300,
            "mid/two.bin": b"m" * 300,  # wasted 300
            "tie/one.bin": b"t111111111",  # 10 bytes
            "tie/two.bin": b"t111111111",  # wasted 10
            "tie/one2.bin": b"u111111111",  # 10 bytes
            "tie/two2.bin": b"u111111111",  # wasted 10
        },
    )
    try:
        result = find_duplicates(snap)
    finally:
        snap.close()
    assert len(result.groups) == 4
    assert [g.size * (len(g.paths) - 1) for g in result.groups] == [
        1000,
        300,
        10,
        10,
    ]
    assert result.wasted_bytes == 1320
    # The two tied groups (equal wasted bytes) are ordered by digest.
    assert [g.digest for g in result.groups[2:]] == sorted(
        (blake(b"t111111111"), blake(b"u111111111"))
    )


def test_paths_inside_a_group_are_sorted_case_insensitively(tmp_path):
    root, snap = make_snapshot(
        tmp_path,
        {
            "Zeta/keep.txt": b"same content",
            "alpha/keep.txt": b"same content",
            "Mixed/KEEP.txt": b"same content",
        },
    )
    try:
        result = find_duplicates(snap)
    finally:
        snap.close()
    assert len(result.groups) == 1
    # Casefold order: alpha/keep.txt, Mixed/KEEP.txt, Zeta/keep.txt.
    assert result.groups[0].paths == (
        "alpha/keep.txt",
        "Mixed/KEEP.txt",
        "Zeta/keep.txt",
    )


# ---------------------------------------------------------------------- #
# min_size                                                               #
# ---------------------------------------------------------------------- #


def test_min_size_zero_groups_empty_files(tmp_path):
    root, snap = make_snapshot(
        tmp_path,
        {
            "e1.txt": b"",
            "e2.txt": b"",
            "e3.txt": b"",
            "one.bin": b"x",  # size 1, no twin
        },
    )
    try:
        default = find_duplicates(snap)  # min_size=1: empty files are skipped
        with_empty = find_duplicates(snap, min_size=0)
    finally:
        snap.close()
    assert default.groups == []
    assert len(with_empty.groups) == 1
    group = with_empty.groups[0]
    assert group.size == 0
    assert group.paths == ("e1.txt", "e2.txt", "e3.txt")
    assert group.digest == blake(b"")
    assert with_empty.wasted_bytes == 0
    assert with_empty.files_hashed == 3
    assert with_empty.bytes_read == 0


def test_min_size_below_file_size_keeps_the_group(tmp_path):
    root, snap = make_snapshot(
        tmp_path,
        {
            "small/one.txt": b"xy",  # size 2
            "small/two.txt": b"xy",
            "big/one.bin": b"z" * 100,
            "big/two.bin": b"z" * 100,
        },
    )
    try:
        result = find_duplicates(snap, min_size=50)
    finally:
        snap.close()
    # Only the size-100 pair survives min_size=50.
    assert [group.paths for group in result.groups] == [
        ("big/one.bin", "big/two.bin"),
    ]
    assert result.files_hashed == 2


def test_negative_min_size_is_rejected(tmp_path):
    root, snap = make_snapshot(tmp_path, {"a.txt": b"x"})
    try:
        with pytest.raises(ValueError, match="min_size"):
            find_duplicates(snap, min_size=-1)
    finally:
        snap.close()


# ---------------------------------------------------------------------- #
# unreadable files                                                       #
# ---------------------------------------------------------------------- #


def test_file_deleted_after_scan_is_an_error_and_others_still_grouped(
    tmp_path,
):
    data = b"payload that appears twice"
    root, snap = make_snapshot(
        tmp_path,
        {
            "a.bin": data,
            "b.bin": data,  # deleted after the scan
            "c.bin": data,
            "unique.bin": b"only once here",
        },
    )
    (root / "b.bin").unlink()  # simulated post-scan deletion
    try:
        result = find_duplicates(snap)
    finally:
        snap.close()
    assert len(result.errors) == 1
    path, message = result.errors[0]
    assert path == "b.bin"  # recorded as the snapshot-relative path
    assert message  # non-empty reason
    # The surviving copies are still grouped together.
    assert [group.paths for group in result.groups] == [("a.bin", "c.bin")]
    assert result.files_hashed == 2
    assert result.bytes_read == 2 * len(data)


# ---------------------------------------------------------------------- #
# hash cache                                                             #
# ---------------------------------------------------------------------- #


def test_cache_second_run_hashes_nothing_and_touched_file_rehashed(tmp_path):
    root, snap = make_snapshot(
        tmp_path,
        {
            "a1.txt": b"one",
            "a2.txt": b"one",
            "b1.txt": b"two",
            "b2.txt": b"two",
        },
    )
    db_path = snap.db_path
    first = find_duplicates(snap)
    assert first.files_hashed == 4
    assert first.bytes_read == 12
    # A second run trusts the cache and reads nothing from disk.
    second = find_duplicates(snap)
    assert second.files_hashed == 0
    assert second.bytes_read == 0
    assert second.groups == first.groups
    assert second.wasted_bytes == first.wasted_bytes
    snap.close()

    # Touch the file (same length, new mtime) and rescan so that the
    # snapshot reflects the change: only the touched file is re-hashed.
    (root / "a2.txt").write_bytes(b"ONE")
    stamp = time.time() + 100  # guaranteed different from the scan time
    os.utime(root / "a2.txt", (stamp, stamp))
    snap2 = scan(str(root), str(db_path))
    try:
        third = find_duplicates(snap2)
    finally:
        snap2.close()
    assert third.files_hashed == 1
    # a1 and a2 no longer match; only the b pair is still a group.
    assert [group.paths for group in third.groups] == [("b1.txt", "b2.txt")]


def test_cache_false_neither_reads_nor_creates_the_table(tmp_path):
    root, snap = make_snapshot(
        tmp_path,
        {
            "p1.txt": b"same",
            "p2.txt": b"same",
            "solo.txt": b"unique content",
        },
    )
    db_path = snap.db_path
    try:
        disabled = find_duplicates(snap, cache=False)
        assert disabled.files_hashed == 2  # the size-collision pair only
        assert [group.paths for group in disabled.groups] == [("p1.txt", "p2.txt")]
        # No hashes table was created by the cache-disabled run.
        assert "hashes" not in db_tables(db_path)

        # An enabled run creates and fills the table ...
        enabled = find_duplicates(snap)
        assert enabled.files_hashed == 2
        assert "hashes" in db_tables(db_path)
        rows_before = table_rows(db_path, "hashes")
        assert len(rows_before) == 2

        # ... and a later cache-disabled run re-hashes everything without
        # touching the stored rows.
        again = find_duplicates(snap, cache=False)
        assert again.files_hashed == 2
        assert again.groups == enabled.groups
        assert table_rows(db_path, "hashes") == rows_before
    finally:
        snap.close()


# ---------------------------------------------------------------------- #
# progress and cancellation                                              #
# ---------------------------------------------------------------------- #


def test_progress_reported_at_most_every_fifty_files(tmp_path):
    spec = {f"dup/file_{i:03d}.txt": b"x" * 500 for i in range(100)}
    root, snap = make_snapshot(tmp_path, spec)
    calls = []
    try:
        result = find_duplicates(
            snap, progress=lambda done, total: calls.append((done, total))
        )
    finally:
        snap.close()
    assert calls == [(50, 100), (100, 100)]
    assert len(result.groups) == 1
    assert len(result.groups[0].paths) == 100
    assert result.files_hashed == 100


def test_preset_stop_event_cancels_before_any_file(tmp_path):
    root, snap = make_snapshot(
        tmp_path,
        {"d1.txt": b"dup", "d2.txt": b"dup"},
    )
    stop = threading.Event()
    stop.set()
    with pytest.raises(DupesCancelled):
        find_duplicates(snap, stop=stop)
    # Nothing was hashed, so the (created but empty) cache has no rows.
    assert table_rows(snap.db_path, "hashes") == []
    snap.close()


def test_stop_mid_run_cancels_and_cache_still_flushed(tmp_path):
    spec = {f"dup/file_{i:03d}.txt": b"y" * 200 for i in range(100)}
    root, snap = make_snapshot(tmp_path, spec)
    stop = threading.Event()

    def progress(done, total):
        if done >= 50:
            stop.set()

    with pytest.raises(DupesCancelled):
        find_duplicates(snap, progress=progress, stop=stop)
    # The run cancelled after 50 files, and the hashes computed so far were
    # still written to the cache in one transaction.
    assert len(table_rows(snap.db_path, "hashes")) == 50
    snap.close()


def test_callback_failure_flushes_large_files_and_cached_progress(tmp_path):
    data = b"x" * (PARTIAL_SIZE + 1)
    _, snap = make_snapshot(tmp_path, {f"{i:03}.bin": data for i in range(60)})
    calls = []

    def fail(done, total):
        assert (done, total) == (50, 60)
        raise LookupError("progress failed")

    with snap:
        with pytest.raises(LookupError, match="progress failed"):
            find_duplicates(snap, progress=fail)
        assert len(table_rows(snap.db_path, "hashes")) == 50
        result = find_duplicates(snap, progress=lambda n, total: calls.append((n, total)))
        assert result.files_hashed == 10
        assert calls == [(50, 60), (60, 60)]
        stop = threading.Event()
        stop.set()
        with pytest.raises(DupesCancelled):
            find_duplicates(snap, stop=stop)


# ---------------------------------------------------------------------- #
# special names                                                          #
# ---------------------------------------------------------------------- #


def test_umlauts_and_double_spaces_in_names(tmp_path):
    report = "Bericht  doppelt.pdf"  # name with a double space
    root, snap = make_snapshot(
        tmp_path,
        {
            f"Pr\u00fcfung/{report}": b"same content here",
            f"Other copy/{report}": b"same content here",
            f"pruefung/BERICHT  DOPPELT.PDF": b"same content here",
            "Solo/Einzig  artig.txt": b"unique",
        },
    )
    try:
        result = find_duplicates(snap)
    finally:
        snap.close()
    assert len(result.groups) == 1
    # Casefold order of the three copies: "Other copy/..." < "pruefung/..."
    # < "Pr\u00fcfung/...".
    assert result.groups[0].paths == (
        f"Other copy/{report}",
        "pruefung/BERICHT  DOPPELT.PDF",
        f"Pr\u00fcfung/{report}",
    )
