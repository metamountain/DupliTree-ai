"""Tests for the command line interface (duplitree.cli).

All trees are built in pytest's ``tmp_path``; the default snapshot database
path is exercised after ``monkeypatch.chdir(tmp_path)``, so nothing outside
the temporary directory is touched.
"""

from __future__ import annotations

import os

import pytest

from duplitree.cli import human_size, main
from duplitree.plan import Operation, Plan
from duplitree.snapshot import scan


def make_plan(*ops: Operation) -> Plan:
    plan = Plan()
    for op in ops:
        plan.add(op)
    return plan


@pytest.fixture()
def tree(tmp_path):
    """A small tree with nesting, umlaut names, and known sizes.

    5 files (12 bytes) in 5 folders below the root.
    """
    root = tmp_path / "root"
    (root / "A" / "sub").mkdir(parents=True)
    (root / "A" / "a.txt").write_bytes(b"aaaa")
    (root / "A" / "sub" / "s.txt").write_bytes(b"ss")
    (root / "B").mkdir()
    (root / "B" / "b.txt").write_bytes(b"bbb")
    (root / "Prüfung" / "Tief").mkdir(parents=True)
    (root / "Prüfung" / "Tief" / "t.txt").write_bytes(b"tt")
    (root / "top.txt").write_bytes(b"t")
    return root


@pytest.fixture()
def db(tree, tmp_path):
    path = str(tmp_path / "s.sqlite")
    scan(str(tree), path)
    return path


# ---------------------------------------------------------------------- #
# human_size                                                             #
# ---------------------------------------------------------------------- #


def test_human_size():
    assert human_size(0) == "0 B"
    assert human_size(512) == "512 B"
    assert human_size(1024) == "1.0 KB"
    assert human_size(1536) == "1.5 KB"
    assert human_size(1024 * 1024) == "1.0 MB"
    assert human_size(5 * 1024 * 1024 * 1024) == "5.0 GB"
    assert human_size(40 * 1024**3) == "40.0 GB"


# ---------------------------------------------------------------------- #
# scan                                                                   #
# ---------------------------------------------------------------------- #


def test_scan_report(capsys, tree, tmp_path):
    db = str(tmp_path / "s.sqlite")
    rc = main(["scan", str(tree), "--db", db])
    out = capsys.readouterr().out
    assert rc == 0
    lines = [line for line in out.splitlines() if line]
    assert lines[0] == f"root: {tree}"
    assert lines[1] == f"db: {db}"
    assert lines[2] == "files: 5"
    assert lines[3] == "folders: 5"
    assert lines[4] == "bytes: 12"
    assert lines[5] == "errors: 0"
    assert lines[6].startswith("seconds: ")
    assert 0 <= float(lines[6].split()[1]) < 10


def test_scan_default_db_path(capsys, monkeypatch, tree, tmp_path):
    monkeypatch.chdir(tmp_path)
    rc = main(["scan", str(tree)])
    out = capsys.readouterr().out
    assert rc == 0
    assert f"db: {os.path.join('tmp', 'root.sqlite')}" in out
    assert (tmp_path / "tmp" / "root.sqlite").is_file()


def test_scan_not_a_directory(capsys, tmp_path):
    a_file = tmp_path / "plain.txt"
    a_file.write_text("x")
    assert main(["scan", str(a_file)]) == 2
    assert main(["scan", str(tmp_path / "nope")]) == 2
    captured = capsys.readouterr()
    assert "not a directory" in captured.err
    assert captured.out == ""


# ---------------------------------------------------------------------- #
# validate                                                               #
# ---------------------------------------------------------------------- #


def test_validate_clean_plan(capsys, db, tmp_path):
    plan = make_plan(Operation("move", "top.txt", "B/top2.txt"))
    plan.save(str(tmp_path / "plan.json"))
    rc = main(["validate", str(tmp_path / "plan.json"), "--db", db])
    out = capsys.readouterr().out
    assert rc == 0
    assert out.splitlines() == [
        "ops: 1",
        "conflicts: 0",
        "new tree: files 5, folders 5, bytes 12",
    ]


def test_validate_conflicting_plan(capsys, db, tmp_path):
    plan = make_plan(Operation("move", "top.txt", "B/b.txt", id="op1"))
    plan.save(str(tmp_path / "plan.json"))
    rc = main(["validate", str(tmp_path / "plan.json"), "--db", db])
    out = capsys.readouterr().out
    assert rc == 1
    lines = out.splitlines()
    assert "conflicts: 1" in lines
    assert [line for line in lines if line.startswith("conflict: ")] == [
        "conflict: op1 B/b.txt: target already exists"
    ]


def test_validate_missing_plan_file(capsys, db):
    rc = main(["validate", "no-such-plan.json", "--db", db])
    err = capsys.readouterr().err
    assert rc == 2
    assert "plan error" in err


def test_validate_unreadable_plan(capsys, db, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    rc = main(["validate", str(bad), "--db", db])
    err = capsys.readouterr().err
    assert rc == 2
    assert "plan error" in err


def test_validate_missing_database(capsys, db, tmp_path):
    plan = make_plan(Operation("remove", "top.txt"))
    plan.save(str(tmp_path / "plan.json"))
    rc = main(["validate", str(tmp_path / "plan.json"),
               "--db", str(tmp_path / "no.sqlite")])
    err = capsys.readouterr().err
    assert rc == 2
    assert "database error" in err


def test_validate_accepted_only(capsys, db, tmp_path):
    plan = make_plan(
        Operation("move", "top.txt", "B/top2.txt", status="accepted", id="acc"),
        Operation("remove", "A", id="prop"),
    )
    plan_path = str(tmp_path / "plan.json")
    plan.save(plan_path)
    # By default the proposed removal of A is applied.
    rc = main(["validate", plan_path, "--db", db])
    out = capsys.readouterr().out
    assert rc == 0
    assert "ops: 2" in out
    # A is gone: B (b.txt, top2.txt) and Prüfung (t.txt) remain.
    assert "new tree: files 3, folders 3, bytes 6" in out
    # With --accepted-only the proposed removal of A is ignored.
    rc = main(["validate", plan_path, "--db", db, "--accepted-only"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "ops: 1" in out
    assert "new tree: files 5, folders 5, bytes 12" in out


# ---------------------------------------------------------------------- #
# tree                                                                   #
# ---------------------------------------------------------------------- #


def test_tree_old_depth_1(capsys, db):
    rc = main(["tree", "--db", db, "--depth", "1"])
    out = capsys.readouterr().out
    assert rc == 0
    assert out.splitlines() == [
        "root  [5 files, 12 B]",
        "  A  [2 files, 6 B]",
        "  B  [1 files, 3 B]",
        "  Prüfung  [1 files, 2 B]",
        "  top.txt  1 B",
    ]


def test_tree_old_depth_2(capsys, db):
    rc = main(["tree", "--db", db, "--depth", "2"])
    out = capsys.readouterr().out
    assert rc == 0
    assert out.splitlines() == [
        "root  [5 files, 12 B]",
        "  A  [2 files, 6 B]",
        "    sub  [1 files, 2 B]",
        "    a.txt  4 B",
        "  B  [1 files, 3 B]",
        "    b.txt  3 B",
        "  Prüfung  [1 files, 2 B]",
        "    Tief  [1 files, 2 B]",
        "  top.txt  1 B",
    ]


def test_tree_new_with_marks(capsys, db, tmp_path):
    plan = make_plan(
        Operation("move", "top.txt", "Archiv/top.txt", id="op1"),
        Operation("mkdir", "Neu", id="op2"),
    )
    plan_path = str(tmp_path / "plan.json")
    plan.save(plan_path)
    rc = main(["tree", "--db", db, "--plan", plan_path, "--depth", "1"])
    out = capsys.readouterr().out
    assert rc == 0
    assert out.splitlines() == [
        "root  [5 files, 12 B]",
        "  A  [2 files, 6 B]",
        "  Archiv  [1 files, 1 B] {ghost}",
        "  B  [1 files, 3 B]",
        "  Neu  [0 files, 0 B] {ghost}",
        "  Prüfung  [1 files, 2 B]",
    ]
    # A deeper level shows the moved file and its mark.
    rc = main(["tree", "--db", db, "--plan", plan_path, "--depth", "2"])
    out = capsys.readouterr().out
    assert rc == 0
    lines = out.splitlines()
    assert "    top.txt  1 B {moved_in}" in lines
    # An untouched subtree appears without marks.
    assert "    Tief  [1 files, 2 B]" in lines


def test_tree_umlaut_names(capsys, db):
    rc = main(["tree", "--db", db, "--depth", "2"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "  Prüfung  [1 files, 2 B]" in out
    assert "    Tief  [1 files, 2 B]" in out


def test_tree_missing_database(capsys, tmp_path):
    rc = main(["tree", "--db", str(tmp_path / "no.sqlite")])
    err = capsys.readouterr().err
    assert rc == 2
    assert "database error" in err


# ---------------------------------------------------------------------- #
# view                                                                   #
# ---------------------------------------------------------------------- #


def test_view_missing_database(capsys, tmp_path):
    rc = main(["view", "--db", str(tmp_path / "no.sqlite")])
    err = capsys.readouterr().err
    assert rc == 2
    assert "file not found" in err


def test_view_routes_to_run_gui(db, monkeypatch):
    calls = []

    def run(db_path, plan_path):
        calls.append((db_path, plan_path))
        return 5

    import duplitree.ui.app as ui_app

    monkeypatch.setattr(ui_app, "run_gui", run)
    assert main(["view", "--db", db]) == 5
    assert main(["view"]) == 5
    assert calls == [(db, None), (None, None)]


# ---------------------------------------------------------------------- #
# help / version                                                         #
# ---------------------------------------------------------------------- #


def test_no_argument_help(capsys):
    rc = main([])
    out = capsys.readouterr().out
    assert rc == 0
    assert "duplitree" in out
    for command in ("scan", "validate", "tree", "view", "gui"):
        assert command in out


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert out.startswith("duplitree ")
