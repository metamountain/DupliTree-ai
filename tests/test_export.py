"""Tests for the duplicate export (duplitree.export) and its CLI command.

All trees are built in pytest's ``tmp_path``; the export only reads the
snapshot database (and the scanned files' content) and never writes to
either, which the read-only tests assert directly.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sqlite3

import pytest

from duplitree.cli import main
from duplitree.export import COLUMNS, duplicate_rows, write_csv, write_json
from duplitree.snapshot import scan


def blake(data: bytes) -> str:
    """The same blake2b(digest_size=16) hex digest the finder uses."""
    return hashlib.blake2b(data, digest_size=16).hexdigest()


def build_tree(tmp_path, spec) -> str:
    """Create the tree described by ``{relative path: bytes}`` under
    ``tmp_path/root``; return the absolute root."""
    root = tmp_path / "root"
    root.mkdir()
    for rel, data in spec.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return str(root)


@pytest.fixture()
def db(tmp_path):
    """A snapshot with two duplicate groups, umlaut names, and a unique file.

    Group 1 (three 100-byte copies, 200 wasted bytes):
        a/big1.bin, b/big2.bin, b/big3.bin   (all b"x" * 100)
    Group 2 (two 11-byte copies, 11 wasted bytes, umlaut folder):
        a/report.pdf, Prüfung/report.pdf     (both b"hello world")
    a/unique.txt has no duplicate and is never exported.
    """
    spec = {
        "a/big1.bin": b"x" * 100,
        "b/big2.bin": b"x" * 100,
        "b/big3.bin": b"x" * 100,
        "a/report.pdf": b"hello world",
        "Prüfung/report.pdf": b"hello world",
        "a/unique.txt": b"only once",
    }
    root = build_tree(tmp_path, spec)
    path = str(tmp_path / "s.sqlite")
    scan(root, path)
    return path


def db_tables(db_path: str) -> set[str]:
    """Table names of the database at ``db_path``."""
    conn = sqlite3.connect(db_path)
    try:
        return {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}
    finally:
        conn.close()


# ---------------------------------------------------------------------- #
# duplicate_rows                                                         #
# ---------------------------------------------------------------------- #


class TestDuplicateRows:
    def test_rows_cover_groups_sorted_by_waste(self, db):
        rows = duplicate_rows(db)
        assert [row["group_id"] for row in rows] == [1, 1, 1, 2, 2]
        assert rows[0]["size"] == 100
        assert rows[0]["hash"] == blake(b"x" * 100)
        assert rows[0]["wasted_bytes"] == 200
        assert [row["path"] for row in rows[:3]] == [
            "a/big1.bin", "b/big2.bin", "b/big3.bin",
        ]
        assert rows[3]["size"] == 11
        assert rows[3]["hash"] == blake(b"hello world")
        assert rows[3]["wasted_bytes"] == 11
        assert [row["path"] for row in rows[3:]] == [
            "a/report.pdf", "Prüfung/report.pdf",
        ]
        # Every row carries its group's keys; sorted by wasted bytes desc.
        for row in rows:
            assert tuple(row) == COLUMNS
        wasted = [row["wasted_bytes"] for row in rows]
        assert wasted == sorted(wasted, reverse=True)
        # The group's wasted bytes are repeated on every row of the group.
        assert rows[0]["wasted_bytes"] == rows[2]["wasted_bytes"]
        # A file without a duplicate is not exported.
        assert all(row["path"] != "a/unique.txt" for row in rows)

    def test_min_size_filters_groups(self, db):
        # The 11-byte group drops out below min_size=12; both survive at 11.
        assert {row["group_id"] for row in duplicate_rows(db, min_size=12)} == {1}
        assert {row["group_id"] for row in duplicate_rows(db, min_size=11)} == {1, 2}
        with pytest.raises(ValueError):
            duplicate_rows(db, min_size=-1)

    def test_min_size_zero_groups_empty_files(self, tmp_path):
        root = build_tree(tmp_path, {
            "e1.bin": b"",
            "e2.bin": b"",
            "solo.bin": b"",
        })
        path = str(tmp_path / "empty.sqlite")
        scan(root, path)
        # The default min_size=1 skips empty files.
        assert duplicate_rows(path) == []
        rows = duplicate_rows(path, min_size=0)
        assert [row["path"] for row in rows] == ["e1.bin", "e2.bin", "solo.bin"]
        assert rows[0]["wasted_bytes"] == 0
        assert len({row["group_id"] for row in rows}) == 1

    def test_no_duplicates_yields_no_rows(self, tmp_path):
        root = build_tree(tmp_path, {
            "one.txt": b"first",
            "two.txt": b"second",
            "triple.bin": b"t" * 64,
        })
        path = str(tmp_path / "solo.sqlite")
        scan(root, path)
        assert duplicate_rows(path) == []

    def test_waste_ties_sorted_by_digest(self, tmp_path):
        root = build_tree(tmp_path, {
            "p1.bin": b"aaaa",
            "p2.bin": b"aaaa",
            "q1.bin": b"bbbb",
            "q2.bin": b"bbbb",
        })
        path = str(tmp_path / "tie.sqlite")
        scan(root, path)
        rows = duplicate_rows(path)
        # Both groups waste 4 bytes; the finder then orders by digest.
        assert [row["wasted_bytes"] for row in rows] == [4, 4, 4, 4]
        by_group = {}
        for row in rows:
            by_group.setdefault(row["group_id"], row["hash"])
        assert list(by_group.values()) == sorted(by_group.values())

    def test_deleted_file_drops_out_of_its_group(self, db, tmp_path):
        # Simulate a copy deleted after the scan: the remaining pair of the
        # 100-byte group still exports; the deleted path is gone.
        (tmp_path / "root" / "b" / "big3.bin").unlink()
        rows = duplicate_rows(db)
        big = [row for row in rows if row["group_id"] == 1]
        assert [row["path"] for row in big] == ["a/big1.bin", "b/big2.bin"]
        assert big[0]["wasted_bytes"] == 100


# ---------------------------------------------------------------------- #
# writers                                                                #
# ---------------------------------------------------------------------- #


class TestWriters:
    def test_write_csv(self, db, tmp_path):
        rows = duplicate_rows(db)
        target = tmp_path / "out.csv"
        with open(target, "w", encoding="utf-8", newline="") as fh:
            write_csv(rows, fh)
        with open(target, newline="", encoding="utf-8") as fh:
            parsed = list(csv.reader(fh))
        assert parsed[0] == list(COLUMNS)
        # The CSV reader yields strings; compare against stringified rows.
        assert parsed[1:] == [
            [str(row[column]) for column in COLUMNS] for row in rows
        ]
        # The umlaut path survives the round trip.
        assert "Prüfung/report.pdf" in {row[3] for row in parsed[1:]}

    def test_write_csv_empty(self, tmp_path):
        target = tmp_path / "empty.csv"
        with open(target, "w", encoding="utf-8", newline="") as fh:
            write_csv([], fh)
        assert target.read_text(encoding="utf-8") == "group_id,hash,size,path,wasted_bytes\n"

    def test_write_json(self, db, tmp_path):
        rows = duplicate_rows(db)
        target = tmp_path / "out.json"
        with open(target, "w", encoding="utf-8", newline="") as fh:
            write_json(rows, fh)
        parsed = json.loads(target.read_text(encoding="utf-8"))
        assert parsed == rows
        # Umlauts are stored as literal characters, not escapes.
        assert "Prüfung/report.pdf" in target.read_text(encoding="utf-8")

    def test_write_json_empty(self, tmp_path):
        target = tmp_path / "empty.json"
        with open(target, "w", encoding="utf-8", newline="") as fh:
            write_json([], fh)
        assert json.loads(target.read_text(encoding="utf-8")) == []


# ---------------------------------------------------------------------- #
# CLI: export-dupes                                                      #
# ---------------------------------------------------------------------- #


class TestCli:
    def test_stdout_csv_by_default(self, db, capsys):
        rc = main(["export-dupes", "--db", db])
        out = capsys.readouterr().out
        assert rc == 0
        lines = out.splitlines()
        assert lines[0] == "group_id,hash,size,path,wasted_bytes"
        assert len(lines) == 6  # header + 5 file rows
        parsed = list(csv.reader(lines))
        assert parsed[1] == ["1", blake(b"x" * 100), "100", "a/big1.bin", "200"]
        # Sorted by wasted bytes descending; the umlaut row is intact.
        assert [row[4] for row in parsed[1:]] == ["200", "200", "200", "11", "11"]
        assert "Prüfung/report.pdf" in out

    def test_out_file_json(self, db, tmp_path, capsys):
        target = str(tmp_path / "nested" / "dir" / "dupes.json")
        rc = main(["export-dupes", "--db", db, "--out", target, "--format", "json"])
        out = capsys.readouterr().out
        assert rc == 0
        assert out == ""  # nothing on stdout when --out is given
        rows = duplicate_rows(db)
        parsed = json.loads((tmp_path / "nested" / "dir" / "dupes.json").read_text(
            encoding="utf-8"))
        assert parsed == rows

    def test_out_file_csv(self, db, tmp_path):
        target = str(tmp_path / "dupes.csv")
        rc = main(["export-dupes", "--db", db, "--out", target])
        assert rc == 0
        with open(target, newline="", encoding="utf-8") as fh:
            parsed = list(csv.reader(fh))
        assert parsed[0] == list(COLUMNS)
        assert len(parsed) == 6
        assert parsed[1][4] == "200" and parsed[5][4] == "11"

    def test_min_size_flag(self, db, capsys):
        rc = main(["export-dupes", "--db", db, "--min-size", "50"])
        lines = capsys.readouterr().out.splitlines()
        assert rc == 0
        # Only the 100-byte group remains: header + 3 rows.
        assert len(lines) == 4
        assert {row[0] for row in lines[1:]} == {"1"}

    def test_negative_min_size_rejected(self, db, capsys):
        assert main(["export-dupes", "--db", db, "--min-size", "-5"]) == 2
        assert "export error" in capsys.readouterr().err

    def test_missing_database(self, capsys, tmp_path):
        rc = main(["export-dupes", "--db", str(tmp_path / "no.sqlite")])
        err = capsys.readouterr().err
        assert rc == 2
        assert "database error" in err

    def test_unreadable_database(self, capsys, tmp_path):
        # A file that is not a snapshot database.
        bad = tmp_path / "fake.sqlite"
        bad.write_text("not a database", encoding="utf-8")
        rc = main(["export-dupes", "--db", str(bad)])
        assert rc == 2
        assert "database error" in capsys.readouterr().err

    def test_unwritable_out(self, capsys, db, tmp_path):
        # The output parent is an existing file, so it cannot be created.
        blocker = tmp_path / "block"
        blocker.write_text("x", encoding="utf-8")
        rc = main(["export-dupes", "--db", db, "--out", str(blocker / "d.csv")])
        assert rc == 2
        assert "export error" in capsys.readouterr().err

    def test_database_stays_read_only(self, db):
        # The export must neither create nor populate the hash cache table.
        assert "hashes" not in db_tables(db)
        before = open(db, "rb").read()
        main(["export-dupes", "--db", db, "--min-size", "0"])
        assert "hashes" not in db_tables(db)
        assert open(db, "rb").read() == before

    def test_help_lists_export_dupes(self, capsys):
        rc = main([])
        out = capsys.readouterr().out
        assert rc == 0
        assert "export-dupes" in out
