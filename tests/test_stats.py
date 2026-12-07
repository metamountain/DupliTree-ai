"""Tests for the statistics layer (duplitree.stats).

Small trees are built in pytest's ``tmp_path`` with explicit ``os.utime``
mtimes so the age buckets are deterministic; the 100k-entry performance
test writes the snapshot database directly (the same schema the scanner
produces) to stay fast and independent of filesystem speed.
"""

from __future__ import annotations

import os
import sqlite3
import time

import pytest

from duplitree.snapshot import Snapshot, scan
from duplitree.stats import (
    AGE_BUCKETS,
    NO_EXT,
    OTHERS,
    FolderRow,
    age_histogram,
    folder_table,
    top_files,
    type_breakdown,
)

#: Fixed reference time; every mtime below is set relative to it.
NOW = time.time()
DAY = 86400.0


def _touch(path: os.PathLike, age_days: float) -> None:
    """Set mtime (and atime) of ``path`` to NOW minus age_days."""
    mtime = NOW - age_days * DAY
    os.utime(path, (mtime, mtime))


@pytest.fixture()
def tree(tmp_path):
    """A small tree with controlled sizes, ages, and names.

    Ages in days: 10, 100, 400, 800, 15000.  Total: 13 files, 156 bytes.
    Includes two distinct folders (``Straße``, ``Strasse``) that casefold
    to the same string.
    """
    root = tmp_path / "statsroot"
    root.mkdir()
    (root / "one.txt").write_bytes(b"12345678")
    (root / "two.txt").write_bytes(b"1234567890abcdef")
    (root / "archive.tar.gz").write_bytes(b"a" * 32)
    (root / ".hidden").write_bytes(b"hidd")
    (root / "notes").write_bytes(b"n")
    (root / "sub").mkdir()
    (root / "sub" / "big.bin").write_bytes(b"b" * 64)
    (root / "sub" / "older.log").write_bytes(b"o" * 4)
    (root / "sub" / "deep").mkdir()
    (root / "sub" / "deep" / "newest.dat").write_bytes(b"x" * 2)
    (root / "sub" / "deep" / "oldest.dat").write_bytes(b"z" * 1)
    (root / "empty").mkdir()
    (root / "Prüfstelle").mkdir()
    (root / "Prüfstelle" / "Bericht.PDF").write_bytes(b"p" * 7)
    (root / "Upper").mkdir()
    (root / "Upper" / "inner.txt").write_bytes(b"ii")
    # Two folders that casefold to the same string but are distinct
    # entries: they must stay separate rows and scopes.
    (root / "Straße").mkdir()
    (root / "Straße" / "a.txt").write_bytes(b"s" * 10)
    (root / "Strasse").mkdir()
    (root / "Strasse" / "b.txt").write_bytes(b"t" * 5)

    _touch(root / "one.txt", 10)
    _touch(root / "two.txt", 100)
    _touch(root / "archive.tar.gz", 400)
    _touch(root / ".hidden", 10)
    _touch(root / "notes", 100)
    _touch(root / "sub" / "big.bin", 400)
    _touch(root / "sub" / "older.log", 800)
    _touch(root / "sub" / "deep" / "newest.dat", 10)
    _touch(root / "sub" / "deep" / "oldest.dat", 15000)
    _touch(root / "Prüfstelle" / "Bericht.PDF", 100)
    _touch(root / "Upper" / "inner.txt", 10)
    _touch(root / "Straße" / "a.txt", 100)
    _touch(root / "Strasse" / "b.txt", 100)
    return root


@pytest.fixture()
def snapshot(tree, tmp_path):
    snap = scan(str(tree), str(tmp_path / "stats.sqlite"))
    yield snap
    snap.close()


def test_age_histogram_buckets(snapshot):
    result = age_histogram(snapshot, now=NOW)
    # 10 d: one.txt 8, .hidden 4, newest.dat 2, inner.txt 2 -> 4 files, 16 B
    # 100 d: two.txt 16, notes 1, Bericht.PDF 7, a.txt 10, b.txt 5
    #        -> 5 files, 39 B
    # 400 d: archive.tar.gz 32, big.bin 64 -> 2 files, 96 B
    # 800 d: older.log 4 -> 1 file, 4 B
    # 15000 d: oldest.dat 1 -> 1 file, 1 B
    assert [row[0] for row in result] == [label for label, _upper in AGE_BUCKETS]
    assert result == [
        ("<1 month", 4, 16),
        ("<6 months", 5, 39),
        ("<1 year", 0, 0),
        ("<2 years", 2, 96),
        ("<5 years", 1, 4),
        ("<10 years", 0, 0),
        (">=10 years", 1, 1),
    ]
    # The buckets cover every file exactly once.
    assert sum(files for _label, files, _bytes in result) == 13
    assert sum(bytes_ for _label, _files, bytes_ in result) == 156


def test_age_histogram_path_filter(snapshot):
    # Only the four files below sub/: newest.dat, oldest.dat, big.bin, older.log.
    result = age_histogram(snapshot, "sub", now=NOW)
    assert result == [
        ("<1 month", 1, 2),
        ("<6 months", 0, 0),
        ("<1 year", 0, 0),
        ("<2 years", 1, 64),
        ("<5 years", 1, 4),
        ("<10 years", 0, 0),
        (">=10 years", 1, 1),
    ]


def test_age_histogram_future_mtime_goes_youngest(tmp_path):
    root = tmp_path / "futroot"
    root.mkdir()
    future = root / "future.txt"
    future.write_bytes(b"12")
    mtime = NOW + 10 * DAY  # ten days in the future
    os.utime(future, (mtime, mtime))
    with scan(str(root), str(tmp_path / "future.sqlite")) as snap:
        result = age_histogram(snap, now=NOW)
    assert result[0] == ("<1 month", 1, 2)
    assert all(files == 0 for _label, files, _bytes in result[1:])


def test_age_histogram_unknown_path_is_all_zeros(snapshot):
    result = age_histogram(snapshot, "does/not/exist", now=NOW)
    assert result == [(label, 0, 0) for label, _upper in AGE_BUCKETS]


def test_type_breakdown_full(snapshot):
    # bin 64 > txt 41 > gz 32 > pdf 7 > (none) 5 > log 4 > dat 3
    result = type_breakdown(snapshot)
    assert result == [
        ("bin", 1, 64),
        ("txt", 5, 41),
        ("gz", 1, 32),
        ("pdf", 1, 7),
        (NO_EXT, 2, 5),
        ("log", 1, 4),
        ("dat", 2, 3),
    ]


def test_type_breakdown_dotfile_and_no_extension_count_none(snapshot):
    # .hidden is a dotfile and notes has no dot at all: both are "(none)".
    by_ext = {ext: (files, nbytes) for ext, files, nbytes in type_breakdown(snapshot)}
    assert by_ext[NO_EXT] == (2, 5)
    # Uppercase extensions are casefolded.
    assert by_ext["pdf"] == (1, 7)
    # Only the last extension counts: archive.tar.gz is "gz", not "tar".
    assert by_ext["gz"] == (1, 32)
    assert "tar" not in by_ext


def test_type_breakdown_top_groups_rest_as_andere(snapshot):
    result = type_breakdown(snapshot, top=3)
    # Rest: pdf 1 + (none) 2 + log 1 + dat 2 -> 6 files, 7 + 5 + 4 + 3 B.
    assert result == [
        ("bin", 1, 64),
        ("txt", 5, 41),
        ("gz", 1, 32),
        (OTHERS, 6, 19),
    ]


def test_type_breakdown_top_zero_is_single_andere_row(snapshot):
    assert type_breakdown(snapshot, top=0) == [(OTHERS, 13, 156)]


def test_type_breakdown_top_negative_raises(snapshot):
    with pytest.raises(ValueError):
        type_breakdown(snapshot, top=-1)


def test_type_breakdown_path_filter(snapshot):
    result = type_breakdown(snapshot, "sub")
    assert result == [("bin", 1, 64), ("log", 1, 4), ("dat", 2, 3)]


def test_type_breakdown_empty(snapshot):
    assert type_breakdown(snapshot, "does/not/exist") == []
    assert type_breakdown(snapshot, "empty") == []


def test_top_files_by_size(snapshot):
    result = top_files(snapshot, n=7)
    # Sizes: 64, 32, 16, 10, 8, 7, 5; no ties among the top seven.
    assert [e.path for e in result] == [
        "sub/big.bin",
        "archive.tar.gz",
        "two.txt",
        "Straße/a.txt",
        "one.txt",
        "Prüfstelle/Bericht.PDF",
        "Strasse/b.txt",
    ]
    # The remaining files are not in the first seven.
    assert {e.path for e in result} & {
        "notes", "Upper/inner.txt", ".hidden", "sub/older.log",
        "sub/deep/newest.dat", "sub/deep/oldest.dat",
    } == set()


def test_top_files_by_oldest_and_newest(snapshot):
    # Oldest first: 15000 d, 800 d, then the 400 d tie (path: archive first).
    oldest = top_files(snapshot, n=3, by="oldest")
    assert [e.path for e in oldest] == [
        "sub/deep/oldest.dat",
        "sub/older.log",
        "archive.tar.gz",
    ]
    # Newest first: the three 10 d files, in path order.
    newest = top_files(snapshot, n=3, by="newest")
    assert [e.path for e in newest] == [
        ".hidden",
        "one.txt",
        "sub/deep/newest.dat",
    ]


def test_top_files_path_filter_and_limits(snapshot):
    result = top_files(snapshot, "sub", n=3)
    assert [e.path for e in result] == [
        "sub/big.bin",
        "sub/older.log",
        "sub/deep/newest.dat",
    ]
    assert top_files(snapshot, n=0) == []
    # n larger than the file count returns everything.
    assert len(top_files(snapshot, n=100)) == 13


def test_top_files_invalid_arguments(snapshot):
    with pytest.raises(ValueError):
        top_files(snapshot, by="bogus")
    with pytest.raises(ValueError):
        top_files(snapshot, n=-1)


def test_folder_table_root(snapshot):
    rows = folder_table(snapshot)
    # Folders first (case-insensitively), then files; the two folders
    # whose names casefold to the same string keep two separate rows.
    names = [r.entry.name for r in rows]
    assert len(names) == 11
    assert set(names) == {
        "empty", "Prüfstelle", "Straße", "Strasse", "sub", "Upper",
        ".hidden", "archive.tar.gz", "notes", "one.txt", "two.txt",
    }
    assert [r.entry.is_dir for r in rows] == [True] * 6 + [False] * 5
    by_name = {r.entry.name: r for r in rows}
    # 13 files / 156 bytes below the root.
    assert sum(r.files for r in rows) == 13
    assert sum(r.bytes for r in rows) == 156
    # Shares sum to 100 % (rounded per row).
    assert abs(sum(r.share for r in rows) - 100.0) < 0.1

    sub = by_name["sub"]
    assert (sub.files, sub.folders, sub.bytes) == (4, 1, 71)
    assert sub.share == pytest.approx(100.0 * 71 / 156, abs=0.005)
    # Newest/oldest are the stored mtimes of the extreme files below sub/.
    # (Comparing against the database, not the os.utime values: Windows
    # file times are rounded to 100 ns, so exact epoch equality would
    # depend on the rounding.)
    assert sub.newest == snapshot.by_path("sub/deep/newest.dat").mtime
    assert sub.oldest == snapshot.by_path("sub/deep/oldest.dat").mtime
    assert sub.newest > sub.oldest

    pruef = by_name["Prüfstelle"]
    assert (pruef.files, pruef.folders, pruef.bytes) == (1, 0, 7)
    bericht = snapshot.by_path("Prüfstelle/Bericht.PDF").mtime
    assert pruef.newest == pruef.oldest == bericht

    empty = by_name["empty"]
    assert (empty.files, empty.folders, empty.bytes) == (0, 0, 0)
    assert empty.share == 0.0
    assert empty.newest is None and empty.oldest is None

    hidden = by_name[".hidden"]
    assert (hidden.files, hidden.folders, hidden.bytes) == (1, 0, 4)
    hidden_mtime = snapshot.by_path(".hidden").mtime
    assert hidden.newest == hidden.oldest == hidden_mtime


def test_folder_table_subpath_and_file_path(snapshot):
    rows = folder_table(snapshot, "sub")
    assert [r.entry.path for r in rows] == [
        "sub/deep",
        "sub/big.bin",
        "sub/older.log",
    ]
    by_name = {r.entry.name: r for r in rows}
    # Shares are relative to sub's 71 B, not the root's 141 B.
    assert by_name["deep"].share == pytest.approx(100.0 * 3 / 71, abs=0.005)
    assert by_name["deep"].files == 2
    assert by_name["big.bin"].share == pytest.approx(100.0 * 64 / 71, abs=0.005)
    big_mtime = snapshot.by_path("sub/big.bin").mtime
    assert by_name["big.bin"].newest == by_name["big.bin"].oldest == big_mtime

    # A file path has no children; an unknown path yields nothing.
    assert folder_table(snapshot, "sub/big.bin") == []
    assert folder_table(snapshot, "does/not/exist") == []


def test_folder_table_casefold_path_match(snapshot):
    # The folder is spelled "Upper"; the query is casefolded.
    rows = folder_table(snapshot, "upper")
    assert [r.entry.path for r in rows] == ["Upper/inner.txt"]
    assert rows[0].files == 1 and rows[0].bytes == 2
    assert rows[0].share == pytest.approx(100.0, abs=0.005)
    # Backslashes are accepted as separators too.
    assert len(folder_table(snapshot, "sub\\deep")) == 2


def test_folder_table_keeps_casefold_colliding_folders_separate(snapshot):
    # Straße and Strasse casefold to the same string but are distinct
    # entries: they must produce two rows with their own entries,
    # totals and shares (the old string-keyed buckets merged them).
    rows = folder_table(snapshot)
    by_name = {r.entry.name: r for r in rows}
    strasse = by_name["Straße"]
    str_a = by_name["Strasse"]
    assert strasse.entry.id != str_a.entry.id
    assert (strasse.files, strasse.folders, strasse.bytes) == (1, 0, 10)
    assert (str_a.files, str_a.folders, str_a.bytes) == (1, 0, 5)
    a_mtime = snapshot.by_path("Straße/a.txt").mtime
    assert strasse.newest == strasse.oldest == a_mtime
    b_mtime = snapshot.by_path("Strasse/b.txt").mtime
    assert str_a.newest == str_a.oldest == b_mtime
    assert strasse.share == pytest.approx(100.0 * 10 / 156, abs=0.005)
    assert str_a.share == pytest.approx(100.0 * 5 / 156, abs=0.005)


def test_age_histogram_scoped_to_one_side_of_a_casefold_collision(snapshot):
    # Scoping to Straße must count only its own file: the file of the
    # distinct folder Strasse must not leak into the scope.
    result = age_histogram(snapshot, "Straße", now=NOW)
    assert sum(files for _label, files, _bytes in result) == 1
    assert sum(bytes_ for _label, _files, bytes_ in result) == 10
    # a.txt is 100 days old: the single file lands in the second bucket.
    assert result[1] == ("<6 months", 1, 10)
    assert all(
        files == 0
        for label, files, _bytes in result
        if label != "<6 months"
    )
    # The other side of the collision scopes to its own 5-byte file.
    other = age_histogram(snapshot, "Strasse", now=NOW)
    assert sum(bytes_ for _label, _files, bytes_ in other) == 5


def test_type_breakdown_scoped_to_one_side_of_a_casefold_collision(snapshot):
    assert type_breakdown(snapshot, "Straße") == [("txt", 1, 10)]
    assert type_breakdown(snapshot, "Strasse") == [("txt", 1, 5)]


def test_top_files_scoped_to_one_side_of_a_casefold_collision(snapshot):
    assert [e.path for e in top_files(snapshot, "Straße")] == ["Straße/a.txt"]
    assert [e.path for e in top_files(snapshot, "Strasse")] == ["Strasse/b.txt"]


def test_folder_rows_are_folder_rows(snapshot):
    for row in folder_table(snapshot):
        assert isinstance(row, FolderRow)
        assert 0.0 <= row.share <= 100.0
        if row.files:
            assert row.newest is not None and row.oldest is not None
            assert row.oldest <= row.newest


def _build_big_snapshot(tmp_path, n_files: int, per_folder: int = 1000) -> Snapshot:
    """Write a snapshot database with ``n_files`` files directly into SQLite.

    The files are spread over ``n_files // per_folder`` folders.  The
    schema mirrors :mod:`duplitree.snapshot` exactly, but rows are
    inserted without touching the filesystem, which keeps the test fast
    and independent of disk speed.
    """
    db = tmp_path / "big.sqlite"
    conn = sqlite3.connect(str(db))
    try:
        conn.executescript(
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
            );
            CREATE INDEX entries_parent_id ON entries (parent_id);
            CREATE TABLE errors (path TEXT, message TEXT);
            CREATE TABLE stats (
                entry_id INTEGER PRIMARY KEY,
                files INTEGER,
                subfolders INTEGER,
                bytes INTEGER
            );
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
            """
        )
        now = time.time()
        rows = [(1, "", None, "bigroot", 1, 0, now)]
        folder_ids = []
        # folders = n_files // per_folder folders with per_folder files
        # each; each folder block owns per_folder + 1 ids (the folder
        # plus its files), so ids never collide.  The files carry 40
        # distinct extensions and ages spread over 0..999 days so every
        # age bucket below 5 years fills.
        folders = n_files // per_folder
        for folder in range(folders):
            folder_path = f"dir{folder:02d}"
            folder_id = 2 + folder * (per_folder + 1)
            folder_ids.append(folder_id)
            rows.append((folder_id, folder_path, 1, folder_path, 1, 0, now))
            for i in range(per_folder):
                rows.append((
                    folder_id + i + 1,
                    f"{folder_path}/f{i:03d}.x{i % 40:02d}",
                    folder_id,
                    f"f{i:03d}.x{i % 40:02d}",
                    0,
                    i % 1024,
                    now - (i % 4000) * DAY,
                ))
        conn.executemany(
            "INSERT INTO entries (id, path, parent_id, name, is_dir, size, mtime) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        # Folder totals (1000 files of sizes 0..999 -> 499500 B per folder).
        conn.execute(
            "INSERT INTO stats (entry_id, files, subfolders, bytes) "
            "VALUES (1, ?, ?, ?)",
            (n_files, folders, folders * 499500),
        )
        conn.executemany(
            "INSERT INTO stats (entry_id, files, subfolders, bytes) "
            "VALUES (?, ?, 0, 499500)",
            [(folder_id, per_folder) for folder_id in folder_ids],
        )
        conn.execute(
            "INSERT INTO meta (key, value) VALUES ('root', ?)", ("bigroot",)
        )
        conn.commit()
    finally:
        conn.close()
    return Snapshot(str(db))


@pytest.mark.slow
def test_one_hundred_thousand_entries_under_three_seconds(tmp_path):
    n_files = 100 * 1000
    with _build_big_snapshot(tmp_path, n_files) as snap:
        started = time.perf_counter()
        histogram = age_histogram(snap, now=time.time())
        elapsed_hist = time.perf_counter() - started
        started = time.perf_counter()
        breakdown = type_breakdown(snap, top=5)
        elapsed_break = time.perf_counter() - started
        started = time.perf_counter()
        top = top_files(snap, n=10, by="oldest")
        elapsed_top = time.perf_counter() - started
        started = time.perf_counter()
        table = folder_table(snap)
        elapsed_table = time.perf_counter() - started

    assert len(histogram) == len(AGE_BUCKETS)
    assert sum(files for _label, files, _bytes in histogram) == n_files
    # 40 distinct extensions -> 5 rows plus the aggregated remainder.
    assert len(breakdown) == 6 and breakdown[-1][0] == OTHERS
    assert sum(files for _ext, files, _bytes in breakdown) == n_files
    assert len(top) == 10 and all(not e.is_dir for e in top)
    assert len(table) == 100
    # Every single pass over the 100k entries must stay under 3 s.
    for name, elapsed in (
        ("age_histogram", elapsed_hist),
        ("type_breakdown", elapsed_break),
        ("top_files", elapsed_top),
        ("folder_table", elapsed_table),
    ):
        assert elapsed < 3.0, f"{name} over {n_files} entries took {elapsed:.2f} s"


def test_one_thousand_entries_compute_the_same_facts(tmp_path):
    # Small unmarked counterpart of the slow 100k-entry benchmark: the
    # same correctness facts on a 1000-file database, no wall-clock budget.
    n_files = 1000
    with _build_big_snapshot(tmp_path, n_files) as snap:
        histogram = age_histogram(snap, now=time.time())
        breakdown = type_breakdown(snap, top=5)
        top = top_files(snap, n=10, by="oldest")
        table = folder_table(snap)

    assert len(histogram) == len(AGE_BUCKETS)
    assert sum(files for _label, files, _bytes in histogram) == n_files
    # 40 distinct extensions -> 5 rows plus the aggregated remainder.
    assert len(breakdown) == 6 and breakdown[-1][0] == OTHERS
    assert sum(files for _ext, files, _bytes in breakdown) == n_files
    assert len(top) == 10 and all(not e.is_dir for e in top)
    assert len(table) == 1
