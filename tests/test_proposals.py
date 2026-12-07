"""Tests for the duplicate removal proposals (duplitree.proposals).

Trees are built in pytest's ``tmp_path`` with explicit ``os.utime`` stamps so
that the mtime rule of :func:`duplitree.proposals.choose_keeper` is fully
deterministic; the snapshots are read by ``find_duplicates`` (with the hash
cache disabled) and then fed to ``propose_dupe_removals``.  The unit tests
modify nothing on disk: that module only builds plan operations.  The final
section runs one accepted proposal end to end through
:func:`duplitree.execute.execute` to show that a kept file which changed
after the scan is caught by the byte-by-byte verification.
"""

from __future__ import annotations

import os

import pytest

from duplitree.dupes import DupGroup, DupResult, find_duplicates
from duplitree.execute import execute
from duplitree.plan import Operation, Plan
from duplitree.proposals import (
    apply_to_plan,
    choose_keeper,
    in_copy_folder,
    propose_dupe_removals,
    summary,
)
from duplitree.snapshot import scan
from duplitree.vtree import build

#: The size-4 payload of the dupe trio in the shared snapshot fixture.
NOTIZ = b"same content"


def make_snapshot(tmp_path, spec, db_name="snapshot.sqlite"):
    """Create ``spec`` under ``tmp_path`` and scan it.

    ``spec`` maps ``/``-separated relative paths to a ``(bytes, mtime)``
    pair; the mtime is applied before the scan, so the snapshot stores the
    exact stamps used by the tests.  Returns the (root, snapshot) pair.
    """
    root = tmp_path / "root"
    root.mkdir()
    for rel, (data, stamp) in spec.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        os.utime(path, (stamp, stamp))
    snap = scan(str(root), str(tmp_path / db_name))
    return root, snap


@pytest.fixture()
def snap(tmp_path):
    """A scanned tree with three dupe groups and two unique files.

    The groups are never derived from a find_duplicates run here: the tests
    pass the groups explicitly so each keeper rule is tested in isolation.
    """
    root, s = make_snapshot(
        tmp_path,
        {
            # Group 1: one copy outside a copy folder, two inside.
            "05_Dokumente/notiz.txt": (NOTIZ, 1000.0),
            "Kopie/notiz.txt": (NOTIZ, 2000.0),
            "05_Dokumente/alt/notiz.txt": (NOTIZ, 3000.0),
            # Group 2: same name, equal depth, differing mtimes.
            "a/notiz.txt": (b"aaaaaaaaaa", 1111.0),
            "b/notiz.txt": (b"aaaaaaaaaa", 2222.0),
            # Group 3: three same-named files at the root, differing mtimes.
            "x.pdf": (b"pppppppppppppppppppp", 100.0),
            "y.pdf": (b"pppppppppppppppppppp", 200.0),
            "z.pdf": (b"pppppppppppppppppppp", 300.0),
            # Same-named pair with different-case names plus unique files.
            "a/x.pdf": (b"only once a", 1500.0),
            "b/anders.pdf": (b"only once b", 1500.0),
            "top.txt": (b"t", 1500.0),
            "Prüfbericht.pdf": (b"p", 1500.0),
        },
    )
    yield s
    s.close()


def dupe_result(*groups):
    """A DupResult with the given groups and no errors (cache-bypassing)."""
    return DupResult(list(groups), [], 0, 0)


# ---------------------------------------------------------------------- #
# in_copy_folder                                                         #
# ---------------------------------------------------------------------- #


def test_in_copy_folder_matches_each_marker_as_substring():
    # Every marker is a substring of the folder name.
    for path in (
        "Kopie/x.pdf",
        "Kopien/05_Dokumente/x.pdf",
        "Copy of x/x.pdf",
        "Meine Backup/x.pdf",
        "alt/x.pdf",
        "Old Stuff/x.pdf",
        "Temporaer/x.pdf",
        "tmp/x.pdf",
        "Papierkorb/x.pdf",
    ):
        assert in_copy_folder(path), path
    # The marker may sit anywhere on the path, not only in the first folder.
    assert in_copy_folder("05_Dokumente/Kopien/x.pdf")
    # Case-insensitive matching.
    assert in_copy_folder("KOPIE/x.pdf")


def test_in_copy_folder_rejects_plain_and_ehemalige_folders():
    assert not in_copy_folder("x.pdf")
    assert not in_copy_folder("05_Dokumente/x.pdf")
    # _Ehemalige (former documents) is not a copy or backup location.
    assert not in_copy_folder("_Ehemalige/x.pdf")
    assert not in_copy_folder("_Ehemalige/2015/x.pdf")


# ---------------------------------------------------------------------- #
# choose_keeper: the rules, one by one                                   #
# ---------------------------------------------------------------------- #


def test_keeper_prefers_the_path_outside_a_copy_folder(tmp_path):
    # The copy is both older (would win rule 3) and casefold-smaller (would
    # win rule 4); only rule 1 can select the original.
    _, snap2 = make_snapshot(
        tmp_path,
        {
            "Kopie/bericht.pdf": (b"same", 1000.0),
            "05_Dokumente/bericht.pdf": (b"same", 2000.0),
        },
        db_name="s2.sqlite",
    )
    try:
        assert choose_keeper(
            ("Kopie/bericht.pdf", "05_Dokumente/bericht.pdf"), snap2
        ) == "05_Dokumente/bericht.pdf"
    finally:
        snap2.close()


def test_keeper_prefers_the_shallowest_path(tmp_path):
    _, snap2 = make_snapshot(
        tmp_path,
        {
            "a/notiz.txt": (b"same", 2000.0),
            "a/b/notiz.txt": (b"same", 1000.0),  # older but deeper
        },
        db_name="s3.sqlite",
    )
    try:
        assert choose_keeper(("a/notiz.txt", "a/b/notiz.txt"), snap2) == "a/notiz.txt"
    finally:
        snap2.close()


def test_keeper_prefers_the_oldest_mtime(tmp_path):
    _, snap2 = make_snapshot(
        tmp_path,
        {
            "b/notiz.txt": (b"same", 2000.0),
            "a/notiz.txt": (b"same", 1000.0),  # same depth, older mtime
        },
        db_name="s4.sqlite",
    )
    try:
        assert choose_keeper(("b/notiz.txt", "a/notiz.txt"), snap2) == "a/notiz.txt"
    finally:
        snap2.close()


def test_keeper_breaks_full_ties_by_casefold_order(tmp_path):
    # Same depth and identical mtime: the casefold-smaller path wins.
    _, snap2 = make_snapshot(
        tmp_path,
        {
            "z/notiz.txt": (b"same", 1000.0),
            "a/notiz.txt": (b"same", 1000.0),
        },
        db_name="s5.sqlite",
    )
    try:
        assert choose_keeper(("z/notiz.txt", "a/notiz.txt"), snap2) == "a/notiz.txt"
    finally:
        snap2.close()


def test_keeper_all_inside_copy_folders_falls_back_to_later_rules(tmp_path):
    # Every path is inside a copy folder: rule 1 keeps all of them, so the
    # mtime rule decides (the older backup copy wins).
    _, snap2 = make_snapshot(
        tmp_path,
        {
            "Kopie/x.pdf": (b"same", 2000.0),
            "Backup/x.pdf": (b"same", 1000.0),
        },
        db_name="s6.sqlite",
    )
    try:
        assert choose_keeper(("Kopie/x.pdf", "Backup/x.pdf"), snap2) == "Backup/x.pdf"
    finally:
        snap2.close()


def test_keeper_does_not_treat_ehemalige_as_a_copy_folder(tmp_path):
    # _Ehemalige survives rule 1, so it beats the Kopie path although that
    # one is the older file.
    _, snap2 = make_snapshot(
        tmp_path,
        {
            "Kopie/x.pdf": (b"same", 1000.0),
            "_Ehemalige/x.pdf": (b"same", 2000.0),
        },
        db_name="s7.sqlite",
    )
    try:
        assert choose_keeper(("Kopie/x.pdf", "_Ehemalige/x.pdf"), snap2) == "_Ehemalige/x.pdf"
    finally:
        snap2.close()


def test_keeper_rejects_empty_paths_and_unknown_paths(snap):
    with pytest.raises(ValueError, match="paths"):
        choose_keeper((), snap)
    with pytest.raises(LookupError, match="keine.txt"):
        choose_keeper(("keine.txt",), snap)


# ---------------------------------------------------------------------- #
# propose_dupe_removals                                                  #
# ---------------------------------------------------------------------- #


def test_propsals_per_group_with_german_reason_and_confidence(snap):
    ops = propose_dupe_removals(snap, dupe_result(
        DupGroup(10, "digest-a", ("a/notiz.txt", "b/notiz.txt")),
        DupGroup(20, "digest-b", ("x.pdf", "y.pdf", "z.pdf")),
    ))
    # A group of two members yields one operation; a group of three yields
    # two, in the groups' (here: given) order.
    assert [op.src for op in ops] == ["b/notiz.txt", "y.pdf", "z.pdf"]
    assert all(op.kind == "remove" for op in ops)
    assert all(op.dst is None for op in ops)
    assert all(op.stage == "dupes" for op in ops)
    assert all(op.source == "rule" for op in ops)
    assert all(op.status == "proposed" for op in ops)
    # Same-name group: 0.95, keeper a/notiz.txt (oldest mtime).  The root
    # group has different file names (x.pdf, y.pdf, z.pdf): 0.8, keeper
    # x.pdf (oldest mtime).
    by_src = {op.src: op for op in ops}
    assert by_src["b/notiz.txt"].confidence == 0.95
    assert by_src["b/notiz.txt"].reason == "Duplicate of a/notiz.txt"
    assert by_src["y.pdf"].confidence == 0.8
    assert by_src["y.pdf"].reason == "Duplicate of x.pdf"
    assert by_src["z.pdf"].confidence == 0.8
    assert by_src["z.pdf"].reason == "Duplicate of x.pdf"


def test_propsals_on_a_real_scan(tmp_path):
    # find_duplicates (cache disabled) sees one three-member group; the
    # group paths are casefold-sorted and the keeper is the only copy that
    # is not inside a copy-like folder.
    _, snap2 = make_snapshot(
        tmp_path,
        {
            "05_Dokumente/notiz.txt": (NOTIZ, 1000.0),
            "Kopie/notiz.txt": (NOTIZ, 2000.0),
            "05_Dokumente/alt/notiz.txt": (NOTIZ, 3000.0),
            "einzig.txt": (b"unique", 1500.0),
        },
        db_name="s10.sqlite",
    )
    try:
        result = find_duplicates(snap2, cache=False)
        assert [group.paths for group in result.groups] == [
            ("05_Dokumente/alt/notiz.txt", "05_Dokumente/notiz.txt",
             "Kopie/notiz.txt"),
        ]
        ops = propose_dupe_removals(snap2, result)
        assert [op.src for op in ops] == [
            "05_Dokumente/alt/notiz.txt",
            "Kopie/notiz.txt",
        ]
        assert all(op.reason == "Duplicate of 05_Dokumente/notiz.txt" for op in ops)
        assert all(op.confidence == 0.95 for op in ops)  # all three names match
    finally:
        snap2.close()


def test_confidence_095_when_all_copies_have_the_same_name(snap):
    ops = propose_dupe_removals(
        snap, dupe_result(DupGroup(10, "d", ("a/notiz.txt", "b/notiz.txt")))
    )
    assert [op.src for op in ops] == ["b/notiz.txt"]
    assert [op.confidence for op in ops] == [0.95]


def test_confidence_08_when_names_differ(snap):
    # No copy folder is involved; the older file a/x.pdf is kept and the
    # differently named copy gets the lower confidence.
    ops = propose_dupe_removals(
        snap, dupe_result(DupGroup(10, "d", ("a/x.pdf", "b/anders.pdf")))
    )
    assert [op.src for op in ops] == ["b/anders.pdf"]
    assert [op.confidence for op in ops] == [0.8]
    assert ops[0].reason == "Duplicate of a/x.pdf"


def test_min_size_skips_smaller_groups_and_rejects_negative(snap):
    result = dupe_result(
        DupGroup(3, "d-small", ("a/notiz.txt", "b/notiz.txt")),
        DupGroup(50, "d-big", ("x.pdf", "y.pdf")),
    )
    # The default min_size=1 keeps both groups.
    assert len(propose_dupe_removals(snap, result)) == 2
    # min_size=10 skips the size-3 group.
    assert [
        op.src for op in propose_dupe_removals(snap, result, min_size=10)
    ] == ["y.pdf"]
    with pytest.raises(ValueError, match="min_size"):
        propose_dupe_removals(snap, result, min_size=-1)


def test_propsals_with_umlauts_in_paths(tmp_path):
    _, snap2 = make_snapshot(
        tmp_path,
        {
            "Prüfung/Über  Prüfung.pdf": (b"selbe", 2000.0),
            "Kopie/Über  Prüfung.pdf": (b"selbe", 3000.0),
        },
        db_name="s11.sqlite",
    )
    try:
        ops = propose_dupe_removals(
            snap2,
            dupe_result(DupGroup(
                5, "d",
                ("Kopie/Über  Prüfung.pdf", "Prüfung/Über  Prüfung.pdf"),
            )),
        )
        assert [op.src for op in ops] == ["Kopie/Über  Prüfung.pdf"]
        assert ops[0].reason == "Duplicate of Prüfung/Über  Prüfung.pdf"
    finally:
        snap2.close()


# ---------------------------------------------------------------------- #
# plan-aware proposals                                                   #
# ---------------------------------------------------------------------- #


def test_plan_removed_or_moved_members_are_ignored(tmp_path):
    # Four identical copies; the current plan already removes one copy and
    # moves another away, so the proposal may only cover the copies that
    # are still at their origin.
    _, snap2 = make_snapshot(
        tmp_path,
        {
            "05_Dokumente/notiz.txt": (NOTIZ, 1000.0),
            "Kopie/notiz.txt": (NOTIZ, 2000.0),
            "05_Dokumente/alt/notiz.txt": (NOTIZ, 3000.0),
            "temp/notiz.txt": (NOTIZ, 4000.0),
        },
        db_name="s20.sqlite",
    )
    try:
        result = find_duplicates(snap2, cache=False)
        plan = Plan()
        plan.add(Operation(
            kind="remove", src="Kopie/notiz.txt",
            stage="manual", source="user", status="accepted",
        ))
        plan.add(Operation(
            kind="move", src="05_Dokumente/alt/notiz.txt",
            dst="archiv/notiz.txt",
            stage="manual", source="user", status="proposed",
        ))
        ops = propose_dupe_removals(snap2, result, plan=plan)
        # Only the untouched copies remain in the group; the keeper is the
        # only copy outside a copy-like folder.
        assert [op.src for op in ops] == ["temp/notiz.txt"]
        assert ops[0].reason == "Duplicate of 05_Dokumente/notiz.txt"
        assert ops[0].confidence == 0.95
        # The combined plan is conflict-free and shows the expected tree.
        combined = Plan()
        combined.add_many(list(plan) + ops)
        vt = build(snap2, combined)
        assert vt.conflicts == []
        assert vt.find_new("Kopie/notiz.txt") is None
        assert vt.find_new("05_Dokumente/alt/notiz.txt") is None
        assert vt.find_new("archiv/notiz.txt") is not None
        assert vt.find_new("temp/notiz.txt") is None
        assert vt.find_new("05_Dokumente/notiz.txt") is not None
    finally:
        snap2.close()


def test_never_proposes_removing_the_last_surviving_copy(tmp_path):
    # Two identical copies; the current plan removes one of them.  The
    # remaining copy is the last of its content, so no proposal may be
    # made for the group at all.
    _, snap2 = make_snapshot(
        tmp_path,
        {
            "a/einzel.pdf": (b"same content here", 1000.0),
            "b/einzel.pdf": (b"same content here", 2000.0),
        },
        db_name="s21.sqlite",
    )
    try:
        result = find_duplicates(snap2, cache=False)
        # The plan removes the copy the keeper rules would keep (the
        # older file): the other copy is now the last surviving copy.
        plan = Plan()
        plan.add(Operation(
            kind="remove", src="a/einzel.pdf",
            stage="manual", source="user", status="accepted",
        ))
        assert propose_dupe_removals(snap2, result, plan=plan) == []
        # The same holds when the plan removes the younger copy: the
        # surviving older copy must not be proposed either (that would
        # duplicate the plan's own removal).
        plan2 = Plan()
        plan2.add(Operation(
            kind="remove", src="b/einzel.pdf",
            stage="manual", source="user", status="accepted",
        ))
        assert propose_dupe_removals(snap2, result, plan=plan2) == []
    finally:
        snap2.close()


def test_inconsistent_group_sizes_are_rejected(tmp_path):
    # A group mixing different sizes is not a duplicate group (the old
    # prefix-hash bug could produce exactly this shape): no proposal may
    # be made for it, even though two of its members really are equal.
    _, snap2 = make_snapshot(
        tmp_path,
        {
            "klein.pdf": (b"same start", 1000.0),
            "gross1.pdf": (b"same start" + b"x" * 100, 2000.0),
            "gross2.pdf": (b"same start" + b"x" * 100, 3000.0),
        },
        db_name="s22.sqlite",
    )
    try:
        group = DupGroup(
            10, "mixed", ("gross1.pdf", "gross2.pdf", "klein.pdf")
        )
        assert propose_dupe_removals(snap2, dupe_result(group)) == []
    finally:
        snap2.close()


def test_conflicting_proposals_are_dropped_after_validation(tmp_path):
    # Overlapping groups both propose a removal of b/x.pdf: in the
    # combined plan the second one targets a file that no longer exists
    # and must be dropped by the validation pass.
    _, snap2 = make_snapshot(
        tmp_path,
        {
            "a/x.pdf": (b"same content here", 1000.0),
            "b/x.pdf": (b"same content here", 2000.0),
            "c/x.pdf": (b"same content here", 1500.0),
            "d/x.pdf": (b"same content here", 2500.0),
        },
        db_name="s23.sqlite",
    )
    try:
        # Group 1 keeps a (oldest) and removes b; group 2 keeps c (its
        # oldest member) and removes b and d, so b/x.pdf is proposed
        # twice.
        result = dupe_result(
            DupGroup(17, "g1", ("a/x.pdf", "b/x.pdf")),
            DupGroup(17, "g2", ("b/x.pdf", "c/x.pdf", "d/x.pdf")),
        )
        ops = propose_dupe_removals(snap2, result)
        # Only one removal of b/x.pdf may survive the validation pass.
        assert sorted(op.src for op in ops) == ["b/x.pdf", "d/x.pdf"]
        combined = Plan()
        combined.add_many(ops)
        vt = build(snap2, combined)
        assert vt.conflicts == []
        # The keepers a/x.pdf and c/x.pdf survive.
        assert vt.find_new("a/x.pdf") is not None
        assert vt.find_new("c/x.pdf") is not None
        assert vt.find_new("b/x.pdf") is None
        assert vt.find_new("d/x.pdf") is None
    finally:
        snap2.close()


# ---------------------------------------------------------------------- #
# summary                                                                #
# ---------------------------------------------------------------------- #


def test_summary_counts_operations_and_freed_bytes(snap):
    ops = propose_dupe_removals(
        snap,
        dupe_result(
            DupGroup(10, "d1", ("a/notiz.txt", "b/notiz.txt")),
            DupGroup(20, "d2", ("x.pdf", "y.pdf", "z.pdf")),
        ),
    )
    # Freed bytes come from the snapshot entries: 10 bytes for
    # b/notiz.txt, 20 bytes each for y.pdf and z.pdf.
    assert summary(ops, snap) == {"count": 3, "bytes_freed": 10 + 20 * 2}


def test_summary_ignores_kinds_that_free_nothing(snap):
    ops = propose_dupe_removals(
        snap, dupe_result(DupGroup(10, "d", ("a/notiz.txt", "b/notiz.txt")))
    )
    # A move frees no bytes even though its source is a file.
    mixed = ops + [Operation("move", "top.txt", "B/top.txt")]
    assert summary(mixed, snap) == {"count": 2, "bytes_freed": 10}
    # A remove of a file that is not in the snapshot frees nothing.
    missing = ops + [Operation("remove", "fehlend.txt")]
    assert summary(missing, snap) == {"count": 2, "bytes_freed": 10}
    assert summary([], snap) == {"count": 0, "bytes_freed": 0}


# ---------------------------------------------------------------------- #
# applying the proposals with vtree.build                                #
# ---------------------------------------------------------------------- #


def test_build_applies_all_propsals_without_conflicts(tmp_path):
    _, snap2 = make_snapshot(
        tmp_path,
        {
            "05_Dokumente/notiz.txt": (NOTIZ, 1000.0),
            "Kopie/notiz.txt": (NOTIZ, 2000.0),
            "05_Dokumente/alt/notiz.txt": (NOTIZ, 3000.0),
            "top.txt": (b"t", 1500.0),
        },
        db_name="s12.sqlite",
    )
    try:
        result = find_duplicates(snap2, cache=False)
        ops = propose_dupe_removals(snap2, result)
        assert len(ops) == 2
        plan = Plan()
        plan.add_many(ops)
        vt = build(snap2, plan)
        assert vt.conflicts == []
        # Both proposed files are gone from the new tree, the keeper remains.
        assert vt.find_new("Kopie/notiz.txt") is None
        assert vt.find_new("05_Dokumente/alt/notiz.txt") is None
        assert vt.find_new("05_Dokumente/notiz.txt") is not None
        # The old tree marks exactly the proposed files as removed.
        assert "removed" in vt.find_old("Kopie/notiz.txt").marks
        assert "removed" in vt.find_old("05_Dokumente/alt/notiz.txt").marks
        assert not vt.find_old("05_Dokumente/notiz.txt").marks
        # The removed copies no longer count towards the totals.
        assert vt.new.files == vt.old.files - 2
        assert vt.new.bytes == vt.old.bytes - 2 * len(NOTIZ)
        # Undoing the batch takes all operations out of the plan again;
        # redo restores them.
        assert plan.undo()
        assert len(plan) == 0
        assert plan.redo()
        assert [op.id for op in plan] == [op.id for op in ops]
    finally:
        snap2.close()


def test_build_with_umlaut_paths_and_conflicting_case_names(tmp_path):
    # "x.pdf" and "x.PDF" are different paths on disk but the same name for
    # vtree; the plan must stay conflict-free (the keeper is not removed).
    _, snap2 = make_snapshot(
        tmp_path,
        {
            "A/x.pdf": (b"same", 1000.0),
            "B/x.PDF": (b"same", 2000.0),
        },
        db_name="s13.sqlite",
    )
    try:
        result = find_duplicates(snap2, cache=False)
        assert [group.paths for group in result.groups] == [
            ("A/x.pdf", "B/x.PDF"),
        ]
        ops = propose_dupe_removals(snap2, result)
        assert [op.src for op in ops] == ["B/x.PDF"]
        assert ops[0].confidence == 0.95  # same name, different case
        plan = Plan()
        plan.add_many(ops)
        vt = build(snap2, plan)
        assert vt.conflicts == []
        assert vt.find_new("B/x.PDF") is None
        assert vt.find_new("A/x.pdf") is not None
    finally:
        snap2.close()


# ---------------------------------------------------------------------- #
# end-to-end: execute catches a keeper that changed after the scan       #
# ---------------------------------------------------------------------- #


def test_execute_skips_a_removal_when_the_keeper_changed_after_the_scan(
        tmp_path):
    """scan -> find_duplicates -> propose -> accept -> execute, with the
    kept file rewritten in between: same size, and the exact timestamps
    of the scan restored, so only the byte-by-byte verification can see
    the change.  The stale proposal is skipped and both byte sets
    survive; nothing is binned.
    """
    root, snap = make_snapshot(
        tmp_path,
        {
            # the keeper: outside a copy folder and the older copy
            "05_Dokumente/notiz.txt": (NOTIZ, 1000.0),
            "Kopie/notiz.txt": (NOTIZ, 2000.0),
        },
        db_name="s30.sqlite",
    )
    qroot = tmp_path / "bin"
    qroot.mkdir()
    result = find_duplicates(snap, cache=False)
    ops = propose_dupe_removals(snap, result)
    assert [op.src for op in ops] == ["Kopie/notiz.txt"]
    # the kept file is named in the reason the proposal carries
    keeper = ops[0].reason.removeprefix("Duplicate of ")
    assert keeper == "05_Dokumente/notiz.txt"

    plan = Plan()
    apply_to_plan(plan, ops)
    plan.set_status(ops[0].id, "accepted")
    # the snapshot has served its purpose; execute reads the disk
    snap.close()

    # the kept file changes after the scan: different bytes of the same
    # size, and the exact timestamps the scan saw are restored
    keeper_path = root / keeper
    stat = keeper_path.stat()
    stamps = (stat.st_atime_ns, stat.st_mtime_ns)
    tampered = NOTIZ[:8] + b"XX" + NOTIZ[10:]
    assert len(tampered) == len(NOTIZ) and tampered != NOTIZ
    keeper_path.write_bytes(tampered)
    os.utime(keeper_path, ns=stamps)

    out = execute(
        str(root),
        plan,
        bin_root=str(qroot),
        dry_run=False,
        verify_dupes={ops[0].id: keeper},
    )
    # the byte comparison catches the change: the removal is refused ...
    assert out.done == []
    assert out.skipped == [(ops[0].id, "kept and removed file differ")]
    # ... and both byte sets are untouched in the tree
    assert keeper_path.read_bytes() == tampered
    assert (root / "Kopie" / "notiz.txt").read_bytes() == NOTIZ
    # nothing was binned: the run directory holds only its journal
    run_dirs = [p for p in qroot.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    assert [p.name for p in run_dirs[0].iterdir()] == ["journal.jsonl"]
