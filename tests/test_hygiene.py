"""Tests for the folder-hygiene rules (duplitree.hygiene).

All trees are built in pytest's ``tmp_path``; nothing outside the project
directory is touched.  Names that the OS would mangle (trailing dots or
spaces) and unreadable scan content (error rows the scanner records for
unreadable folders, files, and skipped links) are tested against a
snapshot database written directly (``fake_snapshot``).
"""

from __future__ import annotations

import sqlite3

import pytest

from duplitree.hygiene import (
    COPY_SUFFIXES,
    CONFIDENCE_MERGE,
    CONFIDENCE_REMOVE,
    CONFIDENCE_RENAME,
    SOURCE,
    STAGE,
    clean_name,
    find_copy_names,
    propose_hygiene,
)
from duplitree.plan import Plan
from duplitree.snapshot import Snapshot, scan
from duplitree.vtree import build


def snap(tmp_path, folders, files, root_name="root"):
    """Scan a tree built from ``folders`` / ``files`` (relative paths)."""
    root = tmp_path / root_name
    for name in folders:
        (root / name).mkdir(parents=True, exist_ok=True)
    for name in files:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    s = scan(str(root), str(tmp_path / "hy.sqlite"))
    return s


def fake_snapshot(tmp_path, entries, db_name="fake.sqlite", errors=()):
    """Build a snapshot database directly from ``entries``.

    ``entries`` is a list of ``(rel_path, name, is_dir, size)`` in
    parent-before-child order; the root entry is added automatically.
    ``errors`` is a list of ``(path, message)`` pairs stored in the
    ``errors`` table, mirroring what :func:`duplitree.snapshot.scan`
    records for unreadable folders, unreadable entries, and skipped
    links.  This also exercises names (trailing dots / spaces, umlauts)
    that the operating system would mangle if created on disk.
    """
    db = str(tmp_path / db_name)
    conn = sqlite3.connect(db)
    try:
        for statement in (
            "DROP TABLE IF EXISTS entries",
            "CREATE TABLE entries (id INTEGER PRIMARY KEY, "
            "path TEXT UNIQUE NOT NULL, parent_id INTEGER, name TEXT NOT NULL, "
            "is_dir INTEGER NOT NULL, size INTEGER NOT NULL, mtime REAL NOT NULL)",
            "CREATE TABLE errors (path TEXT, message TEXT)",
            "CREATE TABLE stats (entry_id INTEGER PRIMARY KEY, files INTEGER, "
            "subfolders INTEGER, bytes INTEGER)",
            "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)",
        ):
            conn.execute(statement)
        ids = {"": 1}
        for index, (rel, *_rest) in enumerate(entries):
            ids[rel] = index + 2
        rows = [(1, "", None, "root", 1, 0, 0.0)]
        totals = {1: [0, 0, 0]}
        for index, (rel, name, is_dir, size) in enumerate(entries, start=2):
            parent_rel = rel.rsplit("/", 1)[0] if "/" in rel else ""
            rows.append((index, rel, ids[parent_rel], name,
                         1 if is_dir else 0, size, 0.0))
            if is_dir:
                totals[index] = [0, 0, 0]
        # Aggregate bottom-up (reverse order), like the real scanner does.
        for position in range(len(entries) - 1, -1, -1):
            rel, name, is_dir, size = entries[position]
            index = position + 2
            parent_rel = rel.rsplit("/", 1)[0] if "/" in rel else ""
            parent = totals[ids[parent_rel]]
            if is_dir:
                files, subfolders, nbytes = totals[index]
                parent[0] += files
                parent[1] += 1 + subfolders
                parent[2] += nbytes
            else:
                parent[0] += 1
                parent[2] += size
        conn.executemany("INSERT INTO entries VALUES (?,?,?,?,?,?,?)", rows)
        conn.executemany("INSERT INTO stats VALUES (?,?,?,?)",
                         [(entry_id, *value) for entry_id, value in
                          sorted(totals.items())])
        conn.executemany("INSERT INTO errors VALUES (?,?)", list(errors))
        conn.execute("INSERT INTO meta VALUES ('root', 'fake')")
        conn.execute(
            "INSERT INTO meta VALUES ('scanned_at', '1970-01-01T00:00:00Z')"
        )
        conn.commit()
    finally:
        conn.close()
    return Snapshot(db)


def by_kind(ops, kind):
    return [op for op in ops if op.kind == kind]


# ---------------------------------------------------------------------- #
# clean_name                                                             #
# ---------------------------------------------------------------------- #


@pytest.mark.parametrize("raw, cleaned", [
    ("a  b", "a b"),
    (" a", "a"),
    ("a ", "a"),
    (" a . ", "a"),
    ("d.", "d"),
    ("e..", "e"),
    (".hidden", ".hidden"),   # a leading dot is kept
    ("a..b", "a..b"),         # inner dots stay
    ("Prüfstatik  doppelt", "Prüfstatik doppelt"),
    (".", ""),
    (" ", ""),
])
def test_clean_name(raw, cleaned):
    assert clean_name(raw) == cleaned


# ---------------------------------------------------------------------- #
# empty folders                                                          #
# ---------------------------------------------------------------------- #


def test_childless_empty_folders_are_removed(tmp_path):
    s = snap(tmp_path,
             folders=["full", "full/empty", "full/empty/deep",
                      "solo", "solo/sub"],
             files=["full/a.txt", "keep.txt"])
    try:
        ops = propose_hygiene(s)
    finally:
        s.close()
    # The empty runs collapse level by level from the leaf up (deepest
    # first): each leaf folder is the single subfolder of its parent, so
    # the flattening rule owns the removals.  "full/empty" and "solo"
    # still hold a subfolder in the snapshot and are left for the next
    # scan.
    assert [op.src for op in by_kind(ops, "remove")] == [
        "full/empty/deep", "solo/sub",
    ]
    for op in by_kind(ops, "remove"):
        assert op.dst is None
        assert op.stage == STAGE and op.source == SOURCE
        assert op.status == "proposed" and op.confidence == CONFIDENCE_MERGE
        assert op.reason  # an English reason is present


def test_nested_empty_run_collapses_toward_the_root(tmp_path):
    s = snap(tmp_path, folders=["a", "a/b", "a/b/c"], files=["top.txt"])
    try:
        ops = propose_hygiene(s)
    finally:
        s.close()
    # a > a/b > a/b/c is empty all the way: the run collapses level by
    # level from the leaf up, one folder per operation.  The top folder
    # "a" is left in place (now empty) for the next scan.
    assert [op.src for op in by_kind(ops, "remove")] == ["a/b/c", "a/b"]


def test_folder_with_only_skipped_files_counts_as_empty(tmp_path):
    root = tmp_path / "root"
    (root / "ghost").mkdir(parents=True)
    (root / "ghost" / "desktop.ini").write_bytes(b"id")
    (root / "ghost" / "Thumbs.db").write_bytes(b"t")
    (root / "real.txt").write_bytes(b"r")
    s = scan(str(root), str(tmp_path / "hy.sqlite"))
    try:
        ops = propose_hygiene(s)
    finally:
        s.close()
    # The scanner skips desktop.ini / Thumbs.db, so "ghost" is empty.
    removes = by_kind(ops, "remove")
    assert [op.src for op in removes] == ["ghost"]
    assert all(op.confidence == CONFIDENCE_REMOVE for op in removes)


def test_folder_with_unreadable_descendant_is_not_removed(tmp_path):
    # "parent/secret" could not be listed, so it may still hold files
    # that are missing from the snapshot; "parent" must not be removed.
    s = fake_snapshot(tmp_path, [
        ("parent", "parent", True, 0),
        ("parent/secret", "secret", True, 0),
        ("empty", "empty", True, 0),
    ], errors=[("parent/secret", "PermissionError: access denied")])
    try:
        ops = propose_hygiene(s)
    finally:
        s.close()
    # Only the fully read, childless folder is removed.
    assert [op.src for op in by_kind(ops, "remove")] == ["empty"]


def test_folder_with_unreadable_file_is_not_removed(tmp_path):
    # The scanner could not stat the file, so it left no entry behind;
    # "ghost" looks empty in the snapshot but is not.
    s = fake_snapshot(tmp_path, [
        ("ghost", "ghost", True, 0),
        ("empty", "empty", True, 0),
    ], errors=[("ghost/locked.bin", "PermissionError: access denied")])
    try:
        ops = propose_hygiene(s)
    finally:
        s.close()
    assert [op.src for op in by_kind(ops, "remove")] == ["empty"]


def test_folder_with_skipped_link_descendant_is_not_removed(tmp_path):
    # The scanner records skipped links in the errors table but no entry,
    # so "top" looks empty while the link still exists on disk.
    s = fake_snapshot(tmp_path, [
        ("top", "top", True, 0),
        ("empty", "empty", True, 0),
    ], errors=[("top/link", "skipped link")])
    try:
        ops = propose_hygiene(s)
    finally:
        s.close()
    assert [op.src for op in by_kind(ops, "remove")] == ["empty"]


def test_folder_below_unreadable_folder_is_not_removed(tmp_path):
    # The unreadable folder itself must not be removed either.
    s = fake_snapshot(tmp_path, [
        ("blocked", "blocked", True, 0),
        ("empty", "empty", True, 0),
    ], errors=[("blocked", "PermissionError: access denied")])
    try:
        ops = propose_hygiene(s)
    finally:
        s.close()
    assert [op.src for op in by_kind(ops, "remove")] == ["empty"]


def test_clean_tree_gets_no_proposals(tmp_path):
    s = snap(tmp_path, folders=["a"], files=["a/f.txt", "top.txt"])
    try:
        assert propose_hygiene(s) == []
    finally:
        s.close()


# ---------------------------------------------------------------------- #
# single-child chain flattening                                          #
# ---------------------------------------------------------------------- #


def test_single_child_chain_flattened_by_moves(tmp_path):
    s = snap(tmp_path,
             folders=["A", "A/A", "A/A/A", "Z", "Z/Z"],
             files=["A/A/A/files.txt", "top.txt"])
    try:
        ops = propose_hygiene(s)
    finally:
        s.close()
    # A merge of a subfolder into its ancestor is rejected by vtree, so
    # the chain is flattened level by level: the deepest level first.
    assert by_kind(ops, "merge_folder") == []
    assert [(op.src, op.dst) for op in by_kind(ops, "move")] == [
        ("A/A/A/files.txt", "A/A/files.txt"),
        ("A/A/files.txt", "A/files.txt"),
    ]
    # Z/Z is empty, so the flattening rule removes it without any moves.
    assert [op.src for op in by_kind(ops, "remove")] == ["A/A/A", "A/A", "Z/Z"]
    for op in ops:
        assert op.stage == STAGE and op.source == SOURCE
        assert op.status == "proposed"
        assert op.reason
    for op in by_kind(ops, "move") + by_kind(ops, "remove"):
        assert op.confidence == CONFIDENCE_MERGE


def test_single_child_chain_flattens_without_build_conflicts(tmp_path):
    # The A/B/f chain from the review: it must build through
    # vtree.build without any conflict.
    s = snap(tmp_path, folders=["A", "A/B"], files=["A/B/f.txt"])
    try:
        ops = propose_hygiene(s)
        plan = Plan()
        plan.add_many(ops)
        vt = build(s, plan)
    finally:
        s.close()
    assert ops  # the tree really exercises the rule
    assert vt.conflicts == []
    assert vt.find_new("A/f.txt") is not None
    assert vt.find_new("A/B") is None


def test_folder_whose_only_child_is_a_file_is_no_chain(tmp_path):
    s = snap(tmp_path,
             folders=["a", "b"],
             files=["a/only.txt", "b/c.txt"])
    try:
        ops = propose_hygiene(s)
        assert by_kind(ops, "merge_folder") == []
        assert by_kind(ops, "move") == []
    finally:
        s.close()


def test_chain_level_with_content_clash_is_still_flattened(tmp_path):
    # a also holds a file, so a is not a single-child folder; b/y is.
    s = snap(tmp_path,
             folders=["a", "a/x", "b", "b/y"],
             files=["a/extra.txt", "a/x/f.txt", "b/y/g.txt"])
    try:
        ops = propose_hygiene(s)
    finally:
        s.close()
    assert [(op.src, op.dst) for op in by_kind(ops, "move")] == [
        ("b/y/g.txt", "b/g.txt"),
    ]
    assert [op.src for op in by_kind(ops, "remove")] == ["b/y"]


def test_flatten_keeps_subfolder_on_name_clash(tmp_path):
    # B's child file "B" takes the name B itself has inside A, so moving
    # it up would collide; the subfolder is kept in place instead of
    # being flattened (no data is lost).
    s = fake_snapshot(tmp_path, [
        ("A", "A", True, 0),
        ("A/B", "B", True, 0),
        ("A/B/B", "B", False, 1),
    ])
    try:
        assert propose_hygiene(s) == []
    finally:
        s.close()


def test_flattened_child_is_not_removed_twice(tmp_path):
    # A's only child B is empty: the flattening rule removes B (there is
    # nothing to move), and the empty-folder rule must not propose the
    # same removal a second time.  A itself is left in place.
    s = fake_snapshot(tmp_path, [
        ("A", "A", True, 0),
        ("A/B", "B", True, 0),
    ])
    try:
        ops = propose_hygiene(s)
    finally:
        s.close()
    assert [(op.kind, op.src) for op in ops] == [("remove", "A/B")]
    assert ops[0].confidence == CONFIDENCE_MERGE


# ---------------------------------------------------------------------- #
# messy names (rename)                                                   #
# ---------------------------------------------------------------------- #


def test_messy_names_renamed(tmp_path):
    # Trailing dots/spaces are mangled by most file systems, so they are
    # fed through a snapshot database written directly.
    s = fake_snapshot(tmp_path, [
        ("a  b", "a  b", True, 0),
        (" c ", " c ", True, 0),
        ("d.", "d.", True, 0),
        ("e..", "e..", False, 3),
        (".hidden", ".hidden", False, 1),
    ])
    try:
        ops = propose_hygiene(s)
        renames = {op.src: op.dst for op in by_kind(ops, "rename")}
        assert renames == {"a  b": "a b", " c ": "c", "d.": "d", "e..": "e"}
        for op in by_kind(ops, "rename"):
            assert op.stage == STAGE and op.source == SOURCE
            assert op.status == "proposed" and op.confidence == CONFIDENCE_RENAME
            assert op.reason
    finally:
        s.close()


def test_rename_skipped_when_cleaned_name_clashes_with_sibling(tmp_path):
    s = fake_snapshot(tmp_path, [
        ("dup", "dup", False, 1),
        ("dup ", "dup ", False, 2),   # cleaned to "dup": clash, skipped
        ("ok", "ok ", True, 0),       # cleaned to "ok" ...
        ("OK", "OK", True, 0),        # ... case-insensitively clashing
    ])
    try:
        ops = propose_hygiene(s)
        renames = {op.src: op.dst for op in by_kind(ops, "rename")}
        assert renames == {}
    finally:
        s.close()


def test_rename_reserved_by_earlier_proposal(tmp_path):
    # Both names clean to "x"; the earlier proposal reserves it, so the
    # later sibling is skipped instead of producing a second rename.
    s = fake_snapshot(tmp_path, [
        ("x ", "x ", False, 1),
        ("x  ", "x  ", False, 2),
    ])
    try:
        ops = propose_hygiene(s)
    finally:
        s.close()
    assert [(op.src, op.dst) for op in by_kind(ops, "rename")] == [
        ("x ", "x"),
    ]


def test_renames_are_applied_deepest_first(tmp_path):
    s = fake_snapshot(tmp_path, [
        ("a ", "a ", True, 0),
        ("a /b ", "b ", True, 0),
        ("a /b /c ", "c ", True, 0),
    ])
    try:
        ops = propose_hygiene(s)
        renames = by_kind(ops, "rename")
        assert [op.src for op in renames] == ["a /b /c ", "a /b ", "a "]
    finally:
        s.close()


def test_renamed_tree_builds_without_conflicts(tmp_path):
    root = tmp_path / "root"
    (root / "a  b").mkdir(parents=True)
    (root / "a  b" / "inner.txt").write_bytes(b"x")
    s = scan(str(root), str(tmp_path / "hy.sqlite"))
    try:
        ops = propose_hygiene(s)
        plan = Plan()
        plan.add_many(ops)
        vt = build(s, plan)
    finally:
        s.close()
    assert vt.conflicts == []
    assert vt.find_new("a b/inner.txt") is not None
    assert "renamed" in vt.find_new("a b").marks


def test_later_ops_carry_the_path_left_by_renames(tmp_path):
    # The empty folder "leer " is renamed and then removed: the removal
    # must carry the cleaned path, not the stale source, or vtree.build
    # would report a conflict.
    s = fake_snapshot(tmp_path, [
        ("leer ", "leer ", True, 0),
        ("top.txt", "top.txt", False, 1),
    ])
    try:
        ops = propose_hygiene(s)
        plan = Plan()
        plan.add_many(ops)
        vt = build(s, plan)
    finally:
        s.close()
    assert [(op.kind, op.src, op.dst) for op in ops] == [
        ("rename", "leer ", "leer"),
        ("remove", "leer", None),
    ]
    assert vt.conflicts == []
    assert vt.find_new("leer") is None


def test_umlaut_names_are_cleaned(tmp_path):
    root = tmp_path / "root"
    (root / "Ärger  Raum").mkdir(parents=True)
    (root / "Ärger  Raum" / "notiz.txt").write_bytes(b"n")
    s = scan(str(root), str(tmp_path / "hy.sqlite"))
    try:
        ops = propose_hygiene(s)
    finally:
        s.close()
    renames = by_kind(ops, "rename")
    assert [(op.src, op.dst) for op in renames] == [("Ärger  Raum", "Ärger Raum")]


# ---------------------------------------------------------------------- #
# copy-name hints                                                        #
# ---------------------------------------------------------------------- #


@pytest.mark.parametrize("pattern", [
    "- Kopie", "Kopie von ", " (1)", "_alt", "_old", " - Copy",
])
def test_find_copy_names_detects_every_pattern(tmp_path, pattern):
    name = "Dokument" + pattern + "pdf"
    s = fake_snapshot(tmp_path, [
        (name, name, False, 1),
        ("plain.txt", "plain.txt", False, 1),
    ])
    try:
        assert find_copy_names(s) == [name]
    finally:
        s.close()


def test_find_copy_names_is_case_insensitive_and_lists_paths(tmp_path):
    s = fake_snapshot(tmp_path, [
        ("a", "a", True, 0),
        ("DOKUMENT - kopie", "DOKUMENT - kopie", False, 1),
        ("a/alt_1 (1).pdf", "alt_1 (1).pdf", False, 2),
        ("clean", "clean", True, 0),
    ])
    try:
        assert find_copy_names(s) == ["DOKUMENT - kopie", "a/alt_1 (1).pdf"]
    finally:
        s.close()


def test_copy_names_carry_no_operation(tmp_path):
    s = fake_snapshot(tmp_path, [
        ("Bau Kopie von x", "Bau Kopie von x", True, 0),
        ("Bau Kopie von x/f", "f", False, 1),
        ("alt_old.pdf", "alt_old.pdf", False, 1),
    ])
    try:
        # The copy-suffixed names produce no operation...
        assert propose_hygiene(s) == []
        # ...but they are reported as hints.
        assert find_copy_names(s) == ["Bau Kopie von x", "alt_old.pdf"]
    finally:
        s.close()


# ---------------------------------------------------------------------- #
# ordering and build integration                                         #
# ---------------------------------------------------------------------- #


def test_proposals_are_ordered_renames_flattening_removals(tmp_path):
    s = fake_snapshot(tmp_path, [
        ("A", "A", True, 0),
        ("A/A", "A", True, 0),
        ("A/A/files.txt", "files.txt", False, 1),
        ("leer ", "leer ", True, 0),
        ("leer /tiefer", "tiefer", True, 0),
    ])
    try:
        ops = propose_hygiene(s)
        kinds = [op.kind for op in ops]
        # Deepest renames first, then the flattening moves and removals,
        # then the (childless) empty-folder removals.  The two removals
        # below carry the paths the renames leave behind ("leer",
        # "leer/tiefer").
        assert kinds == ["rename", "move", "remove", "remove"]
        assert (ops[0].kind, ops[0].src, ops[0].dst) == ("rename", "leer ", "leer")
        assert (ops[1].kind, ops[1].src, ops[1].dst) == (
            "move", "A/A/files.txt", "A/files.txt",
        )
        assert ops[2].src == "A/A" and ops[2].dst is None
        # "leer" itself still holds the (empty) subfolder "tiefer" in the
        # snapshot, so only the childless leaf is removed by the
        # empty-folder rule; its source carries the renamed parent path.
        assert ops[3].src == "leer/tiefer" and ops[3].dst is None
        assert all(op.stage == STAGE and op.source == SOURCE
                   and op.status == "proposed" for op in ops)
    finally:
        s.close()


def test_build_of_all_proposals_has_no_conflicts(tmp_path):
    root = tmp_path / "root"
    (root / "a  b").mkdir(parents=True)
    (root / "a  b" / "inner.txt").write_bytes(b"x")
    (root / "leer").mkdir()
    (root / "leer" / "tiefer").mkdir()
    (root / "Kopie von Alt").mkdir()
    (root / "Kopie von Alt" / "k.txt").write_bytes(b"k")
    (root / "top.txt").write_bytes(b"t")
    s = scan(str(root), str(tmp_path / "hy.sqlite"))
    try:
        ops = propose_hygiene(s)
        plan = Plan()
        plan.add_many(ops)
        vt = build(s, plan)
    finally:
        s.close()
    assert ops  # the tree really exercises the rules
    assert vt.conflicts == []
    # The flattening removes the childless leaf; the now-empty parent
    # stays (removals are never recursive) until the next scan.
    assert vt.find_new("leer/tiefer") is None
    assert vt.find_new("leer") is not None
    assert vt.find_new("a b/inner.txt") is not None
    # Copy names are hints only: the folder is still there.
    assert vt.find_new("Kopie von Alt/k.txt") is not None
