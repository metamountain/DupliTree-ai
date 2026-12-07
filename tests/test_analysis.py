"""Tests for the background analysis orchestrator (duplitree.analysis).

Trees are built in pytest's ``tmp_path`` with explicit ``os.utime`` stamps
so that the mtime rule of the keeper choice is fully deterministic; the
snapshots are scanned with :func:`duplitree.snapshot.scan` and fed to
:func:`duplitree.analysis.run_analysis`.  The orchestrator only builds plan
operations and badge marks; nothing on disk is modified.
"""

from __future__ import annotations

import os
import threading

import pytest

from duplitree.analysis import (
    SET_DELETE_DUPLICATES,
    SET_MOVE_MERGE,
    SET_RESTRUCTURE,
    STAGES,
    AnalysisResult,
    badges,
    run_analysis,
)
from duplitree.dupes import find_duplicates
from duplitree.hygiene import propose_hygiene
from duplitree.plan import Operation, Plan
from duplitree.similar import normalize_name
from duplitree.snapshot import scan
from duplitree.vtree import build


def make_snapshot(tmp_path, spec, db_name="snapshot.sqlite"):
    """Create ``spec`` under ``tmp_path`` and scan it.

    ``spec`` maps ``/``-separated relative paths to either a
    ``(bytes, mtime)`` pair (a file; the mtime is applied before the scan,
    so the snapshot stores the exact stamps used by the tests) or to
    ``None`` (an empty folder).  Returns the (root, snapshot) pair.
    """
    root = tmp_path / "root"
    root.mkdir()
    for rel, value in spec.items():
        path = root / rel
        if value is None:
            path.mkdir(parents=True, exist_ok=True)
        else:
            data, stamp = value
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            os.utime(path, (stamp, stamp))
    snap = scan(str(root), str(tmp_path / db_name))
    return root, snap


def full_spec():
    """The shared test tree (see the individual tests for the meaning)."""
    notiz = b"same content"  # 12 bytes, one dupe group of three
    return {
        # Exact duplicates, three copies (notiz group of 12-byte files).
        "05_Dokumente/notiz.txt": (notiz, 1000.0),
        "Kopie/notiz.txt": (notiz, 2000.0),
        "alt2020/notiz.txt": (notiz, 3000.0),
        # Folder duplicate: same content, different file names, so the
        # merge of one side into the other has no name clash.
        "Projekt/Bericht.txt": (b"quarterly report", 100.0),
        "Projekt/Daten.csv": (b"1,2,3", 100.0),
        "Projekt/Bilder/logo.png": (b"PNGDATA", 100.0),
        "Projekt - Kopie/Absatz.txt": (b"quarterly report", 200.0),
        "Projekt - Kopie/tabelle.csv": (b"1,2,3", 200.0),
        "Projekt - Kopie/Grafik/logo.png": (b"PNGDATA", 200.0),
        # Hygiene: an empty folder, a single-child chain, a messy name.
        "leer": None,
        "Eins/zw": None,
        "  a b.txt": (b"messy", 100.0),
        # Similar names with umlauts (not duplicates: different content).
        "Arger.pdf": (b"hhhhhh", 400.0),
        "Ärger.pdf": (b"gggggg", 500.0),
        # Plain unique files.
        "x.pdf": (b"xxxx", 100.0),
        "y.pdf": (b"yyyy", 200.0),
        "z.pdf": (b"pppppppppppppppp", 300.0),
    }


@pytest.fixture()
def snap(tmp_path):
    root, s = make_snapshot(tmp_path, full_spec())
    yield s
    s.close()


def merge_ops(ops):
    """The (src, dst) pairs of the merge_folder operations in ``ops``."""
    return {(op.src, op.dst) for op in ops if op.kind == "merge_folder"}


def remove_ops(ops):
    """The source paths of the remove operations in ``ops``."""
    return {op.src for op in ops if op.kind == "remove"}


# ---------------------------------------------------------------------- #
# run_analysis: stages, results, callbacks                               #
# ---------------------------------------------------------------------- #


def test_full_run_produces_all_stage_results(snap):
    events = []
    done = []
    result = run_analysis(
        snap,
        progress=lambda stage, d, t: events.append((stage, d, t)),
        on_stage_done=lambda stage, value: done.append((stage, value)),
    )
    assert result.cancelled is False
    assert result.failures == {}
    assert set(result.results) == set(STAGES)
    # The raw results come from the stage functions of this same run.
    assert result.results["dupes"] == find_duplicates(snap, cache=False)
    # Operations carry fresh ids per construction, so compare their shape.
    shape = lambda ops: [(op.kind, op.src, op.dst) for op in ops]
    assert shape(result.results["hygiene"]) == shape(propose_hygiene(snap))
    # Every stage starts at 0/1 and finishes at 1/1, and the stages run
    # one after another in the canonical order.
    starts = {stage: events.index((stage, 0, 1)) for stage in STAGES}
    ends = {stage: events.index((stage, 1, 1)) for stage in STAGES}
    for stage in STAGES:
        assert starts[stage] < ends[stage]
    for earlier, later in zip(STAGES, STAGES[1:]):
        assert ends[earlier] < starts[later]
    assert [stage for stage, _value in done] == list(STAGES)
    # on_stage_done delivers the raw results of the finished stages.
    by_stage = dict(done)
    assert by_stage["dupes"] is result.results["dupes"]
    assert by_stage["hygiene"] is result.results["hygiene"]


def test_stages_subset_runs_only_the_requested_stages(snap):
    done = []
    result = run_analysis(snap, stages=["similar"], on_stage_done=lambda s, v: done.append(s))
    assert [s for s in done] == ["similar"]
    assert set(result.results) == {"similar"}
    assert result.failures == {}
    # The similar stage finds the umlaut folder and file pairs.
    similar = result.results["similar"]
    assert ("Projekt", "Projekt - Kopie") in {(p.a, p.b) for p in similar.folders}
    assert ("Arger.pdf", "Ärger.pdf") in {(p.a, p.b) for p in similar.files}


def test_stages_subset_rejects_unknown_names_before_running_any_stage(snap):
    done = []
    with pytest.raises(ValueError, match="unknown stage"):
        run_analysis(snap, stages=["dupes", "nope"],
                     on_stage_done=lambda s, v: done.append(s))
    assert done == []


def test_stages_subset_in_given_order_runs_canonical_order(snap):
    events = []
    # The (stage, 0, 1) start event fires once per stage, in run order.
    run_analysis(snap, stages=["similar", "dupes"],
                 progress=lambda stage, d, t: events.append(stage)
                 if (d, t) == (0, 1) else None)
    # The canonical order is kept: dupes before similar.
    assert events == ["dupes", "similar"]


def test_empty_stage_selection_runs_nothing(snap):
    result = run_analysis(snap, stages=[])
    assert result.results == {}
    assert result.failures == {}
    assert result.cancelled is False
    sets = result.proposal_sets(Plan())
    assert [set_ for set_ in (s.title for s in sets)] == [
        SET_DELETE_DUPLICATES, SET_MOVE_MERGE, SET_RESTRUCTURE
    ]
    assert all(s.ops == [] and s.count == 0 and s.bytes_saved == 0 for s in sets)


# ---------------------------------------------------------------------- #
# failure isolation                                                      #
# ---------------------------------------------------------------------- #


def test_stage_failure_is_recorded_and_later_stages_still_run(snap, monkeypatch):
    import duplitree.analysis as analysis

    def boom(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(analysis, "find_folder_duplicates", boom)
    result = run_analysis(snap)
    assert result.failures == {
        "folderdupes": "RuntimeError: boom"
    }
    # The stages after the failed one still ran.
    assert set(result.results) == {"dupes", "hygiene", "similar"}
    # A dependent stage without its dependency is recorded, not guessed.
    result2 = run_analysis(snap, stages=["folderdupes"])
    assert result2.failures["folderdupes"].startswith(
        "RuntimeError: skipped: the dupes stage"
    )
    assert "folderdupes" not in result2.results


def test_dupe_failure_still_yields_a_valid_empty_deletion_set(snap, monkeypatch):
    import duplitree.analysis as analysis

    def raise_on_dupes(*_args, **_kwargs):
        raise OSError("disk gone")

    monkeypatch.setattr(analysis, "find_duplicates", raise_on_dupes)
    result = run_analysis(snap)
    assert "dupes" in result.failures
    assert "folderdupes" in result.failures  # its dependency failed
    sets = result.proposal_sets(Plan())
    by_title = {s.title: s for s in sets}
    assert by_title[SET_DELETE_DUPLICATES].ops == []
    # The move set degrades to the similar-name merges only (the folder
    # duplicates are unknown because the dupes stage failed).
    move = by_title[SET_MOVE_MERGE]
    assert move.count == 1
    assert move.ops[0].stage == "similar"
    assert by_title[SET_RESTRUCTURE].count == 3


# ---------------------------------------------------------------------- #
# cancellation via stop                                                  #
# ---------------------------------------------------------------------- #


def test_stop_before_first_stage_cancels_without_running_anything(snap):
    done = []
    result = run_analysis(snap, stop=lambda: True,
                          on_stage_done=lambda s, v: done.append(s))
    assert result.cancelled is True
    assert result.results == {}
    assert result.failures == {}
    assert done == []


def test_stop_between_stages_cancels_the_run(snap):
    state = {"cancel": False, "done": []}

    def on_stage_done(stage, value):
        state["done"].append(stage)
        if stage == "dupes":
            state["cancel"] = True

    result = run_analysis(snap, stop=lambda: state["cancel"],
                          on_stage_done=on_stage_done)
    assert result.cancelled is True
    assert state["done"] == ["dupes"]
    assert set(result.results) == {"dupes"}  # only the stage that finished
    assert result.failures == {}
    # The finished stage still yields its proposals.
    sets = result.proposal_sets(Plan())
    by_title = {s.title: s for s in sets}
    assert len(by_title[SET_DELETE_DUPLICATES].ops) == 5


def test_stop_inside_the_dupes_stage_cancels_mid_run(snap):
    state = {"polls": 0}

    def stop():
        state["polls"] += 1
        return state["polls"] > 3  # the run is cancelled mid-pass

    result = run_analysis(snap, stop=stop)
    assert result.cancelled is True
    assert "dupes" not in result.results  # the pass did not return a result
    assert result.failures == {}  # a cancel is not recorded as a failure
    assert state["polls"] > 3  # the predicate was polled inside the stage


def test_stop_predicate_is_polled_inside_the_dupes_stage(snap, monkeypatch):
    import duplitree.analysis as analysis

    calls = []
    real = analysis.find_duplicates

    def spy(snapshot, *args, **kwargs):
        if kwargs.get("stop") is not None:
            calls.append(kwargs["stop"].is_set())
        return real(snapshot, *args, **kwargs)

    monkeypatch.setattr(analysis, "find_duplicates", spy)
    stop = threading.Event()
    run_analysis(snap, stop=lambda: stop.is_set())
    # The stage function received the predicate (wrapped in an is_set()
    # proxy) and polled it while running.
    assert calls
    assert all(call is False for call in calls)


# ---------------------------------------------------------------------- #
# proposal sets                                                          #
# ---------------------------------------------------------------------- #


def test_set_delete_duplicates_counts_bytes_and_keeps_the_last_copy(snap):
    sets = snap_result_sets(snap)
    delete = sets[SET_DELETE_DUPLICATES]
    # The notiz trio loses its two copies in the copy-like folders; the
    # renamed report, logo and csv files lose their copies in the copy
    # side (same content, different names on the two sides).
    assert remove_ops(delete.ops) == {
        "alt2020/notiz.txt",
        "Kopie/notiz.txt",
        "Projekt - Kopie/Absatz.txt",
        "Projekt - Kopie/Grafik/logo.png",
        "Projekt - Kopie/tabelle.csv",
    }
    assert delete.count == 5
    assert delete.bytes_saved == 12 + 12 + 16 + 7 + 5
    # Every operation of the set is proposed and from the dupe stage.
    assert all(op.status == "proposed" and op.stage == "dupes"
               for op in delete.ops)
    # The kept copies stay out of the set.
    kept = {"05_Dokumente/notiz.txt", "Projekt/Bericht.txt",
            "Projekt/Bilder/logo.png", "Projekt/Daten.csv"}
    assert kept.isdisjoint(remove_ops(delete.ops))


def snap_result_sets(snap):
    """The three sets of a full run, keyed by title."""
    result = run_analysis(snap)
    return {set_.title: set_ for set_ in result.proposal_sets(Plan())}


def test_set_move_merge_offers_one_merge_per_folder_duplicate(snap):
    sets = snap_result_sets(snap)
    move = sets[SET_MOVE_MERGE]
    # The copy-like side is merged into the keeper side.
    assert merge_ops(move.ops) == {("Projekt - Kopie", "Projekt")}
    assert move.count == 1
    # The redundant shared content of the duplicate is what the set frees.
    assert move.bytes_saved == 16 + 5 + 7
    op = move.ops[0]
    assert (op.status, op.stage, op.source) == ("proposed", "folderdupes", "rule")
    assert op.confidence == 0.9  # identical multisets
    # The similar-folder pair is the same folders: it must not add a
    # second merge operation for them.
    assert len(move.ops) == 1


def test_set_restructure_carries_the_hygiene_operations(snap):
    sets = snap_result_sets(snap)
    restructure = sets[SET_RESTRUCTURE]
    assert [(op.kind, op.src, op.dst) for op in restructure.ops] == [
        ("rename", "  a b.txt", "a b.txt"),
        ("remove", "Eins/zw", None),
        ("remove", "leer", None),
    ]
    assert restructure.count == 3
    assert all(op.stage == "hygiene" and op.status == "proposed"
               for op in restructure.ops)


def test_sets_never_introduce_conflicts_into_the_given_plan(snap):
    plan = Plan()
    # Accepted: remove one copy of the notiz group and move a unique file.
    plan.add(Operation("remove", "alt2020/notiz.txt", stage="manual"))
    plan.add(Operation("move", "x.pdf", "x2.pdf", stage="manual"))
    result = run_analysis(snap)
    sets = result.proposal_sets(plan)
    for set_ in sets:
        combined = Plan()
        combined.add_many(list(plan) + set_.ops)
        assert build(snap, combined).conflicts == []
    # The plan is left untouched by the set building.
    assert [op.kind for op in plan] == ["remove", "move"]
    # The dupe set no longer removes the copy the plan already removed,
    # and never the last surviving copy of the group.
    delete = {s.title: s for s in sets}[SET_DELETE_DUPLICATES]
    assert "alt2020/notiz.txt" not in remove_ops(delete.ops)
    assert "05_Dokumente/notiz.txt" not in remove_ops(delete.ops)


def test_plan_that_removes_the_keeper_still_never_removes_the_last_copy(snap):
    plan = Plan()
    plan.add(Operation("remove", "05_Dokumente/notiz.txt", stage="manual"))
    result = run_analysis(snap)
    delete = {s.title: s for s in result.proposal_sets(plan)}[SET_DELETE_DUPLICATES]
    removed = remove_ops(delete.ops)
    assert "05_Dokumente/notiz.txt" not in removed  # the plan's removal stands
    # For the notiz group the keeper is chosen from the surviving copies
    # and kept out of the set, so exactly one copy still lives.
    survivors = {"Kopie/notiz.txt", "alt2020/notiz.txt"}
    notiz_removed = removed & survivors
    assert notiz_removed
    assert len(survivors - notiz_removed) == 1


def test_conflicting_merge_is_dropped_from_the_move_set(tmp_path):
    # Both sides hold same-named files: one pair with identical content
    # (a duplicate, so the folders match) and one pair with different
    # content.  Merging the sides would lose a file, so the merge
    # conflicts and is dropped.
    root, s = make_snapshot(
        tmp_path,
        {
            "daten/a.txt": (b"a" * 90, 100.0),
            "daten/b.txt": (b"b" * 10, 100.0),
            "daten - kopie/a.txt": (b"a" * 90, 200.0),
            "daten - kopie/b.txt": (b"c" * 10, 200.0),
        },
    )
    try:
        result = run_analysis(s, stages=["dupes", "folderdupes", "similar"])
        move = {x.title: x for x in result.proposal_sets(Plan())}[SET_MOVE_MERGE]
    finally:
        s.close()
    # The folder duplicate is found (90 of 100 shared bytes), but the
    # conflicting merge is dropped by the validation.
    assert result.results["folderdupes"]
    assert move.ops == []
    assert move.bytes_saved == 0


def test_similar_folders_contribute_a_merge_for_identical_names_only(tmp_path):
    root, s = make_snapshot(
        tmp_path,
        {
            # Same normalized name (the copy marker is stripped), different
            # content: a similar-name merge without a name clash.  A pair
            # differing in case only would merge a folder into itself and
            # is therefore not offered.
            "Rechnungen/alt1.txt": (b"old receipts one", 100.0),
            "Rechnungen/alt2.txt": (b"old receipts two", 100.0),
            "Rechnungen (1)/neu1.txt": (b"new receipts one", 100.0),
            "Rechnungen (1)/neu2.txt": (b"new receipts two", 100.0),
            # Only partly similar names: below the threshold, no merge.
            "Werkplanung/plan1.txt": (b"plan one", 100.0),
            "Werkplanung/plan2.txt": (b"plan two", 100.0),
            "Werkplanung 2019/v1.txt": (b"plan three", 100.0),
            "Werkplanung 2019/v2.txt": (b"plan four", 100.0),
        },
    )
    try:
        result = run_analysis(s, stages=["similar"])
        move = {x.title: x for x in result.proposal_sets(Plan())}[SET_MOVE_MERGE]
    finally:
        s.close()
    # The pair is identical after normalization (the " (1)" marker is
    # stripped); the copy-like side is merged into the plain side.  The
    # below-threshold pair contributes nothing.
    assert merge_ops(move.ops) == {("Rechnungen (1)", "Rechnungen")}
    op = move.ops[0]
    assert (op.stage, op.confidence) == ("similar", 0.5)
    assert move.bytes_saved == 0  # no content is duplicated there
    assert move.count == 1


# ---------------------------------------------------------------------- #
# badges                                                                 #
# ---------------------------------------------------------------------- #


def test_badges_mark_paths_of_all_finished_stages(snap):
    result = run_analysis(snap)
    marks = badges(result)
    assert marks["05_Dokumente/notiz.txt"] == {"dup"}
    assert marks["Kopie/notiz.txt"] == {"dup"}
    assert marks["Projekt"] == {"folderdup", "similar"}
    assert marks["Projekt - Kopie"] == {"folderdup", "similar"}
    assert marks["leer"] == {"hygiene"}
    assert marks["  a b.txt"] == {"hygiene"}
    assert marks["Ärger.pdf"] == {"similar"}
    # Unique paths are not marked at all.
    assert "x.pdf" not in marks
    # The marks propose nothing: badges are pure path-to-marks mappings.
    assert all(isinstance(v, set) and v <= {"dup", "folderdup", "hygiene",
                                            "similar"} for v in marks.values())


def test_badges_skip_failed_stages(snap, monkeypatch):
    import duplitree.analysis as analysis

    def broken(*_args, **_kwargs):
        raise RuntimeError("x")

    monkeypatch.setattr(analysis, "find_duplicates", broken)
    result = run_analysis(snap)
    marks = badges(result)
    assert "dup" not in {m for v in marks.values() for m in v}
    assert "folderdup" not in {m for v in marks.values() for m in v}
    # The independent stages still mark.
    assert marks["leer"] == {"hygiene"}


# ---------------------------------------------------------------------- #
# edge cases: empty tree, umlauts                                        #
# ---------------------------------------------------------------------- #


def test_empty_folder_tree_runs_all_stages_and_yields_empty_sets(tmp_path):
    # A root that holds only one empty subfolder.
    root = tmp_path / "root"
    (root / "leer").mkdir(parents=True)
    s = scan(str(root), str(tmp_path / "empty.sqlite"))
    try:
        result = run_analysis(s)
        sets = result.proposal_sets(Plan())
        # The combined plan of every set builds without conflicts.
        for set_ in sets:
            combined = Plan()
            combined.add_many(set_.ops)
            assert build(s, combined).conflicts == []
    finally:
        s.close()
    assert result.cancelled is False
    assert result.failures == {}
    assert [set_ for set_ in (s.title for s in sets)] == [
        SET_DELETE_DUPLICATES, SET_MOVE_MERGE, SET_RESTRUCTURE
    ]
    delete, move, restructure = sets
    assert delete.ops == [] and delete.count == 0 and delete.bytes_saved == 0
    assert move.ops == [] and move.bytes_saved == 0
    # The empty folder is the only hygiene finding.
    assert [(op.kind, op.src) for op in restructure.ops] == [("remove", "leer")]
    assert restructure.count == 1
    marks = badges(result)
    assert marks == {"leer": {"hygiene"}}


def test_umlaut_names_are_found_and_merged_consistently(tmp_path):
    # Umlaut and transliterated spellings normalize to the same name, so
    # the folders are a similar-name pair (and, with equal content, a
    # folder duplicate).
    root, s = make_snapshot(
        tmp_path,
        {
            "Färbe/ein.txt": (b"color one", 100.0),
            "Färbe/zwei.txt": (b"color two", 100.0),
            "Faerbe/eins.txt": (b"color one", 200.0),
            "Faerbe/zwei2.txt": (b"color two", 200.0),
        },
    )
    try:
        result = run_analysis(s)
        sets = result.proposal_sets(Plan())
    finally:
        s.close()
    by_title = {set_.title: set_ for set_ in sets}
    # The folder duplicate stage sees the identical content signatures.
    matches = result.results["folderdupes"]
    assert {(m.a, m.b) for m in matches} == {("Faerbe", "Färbe")}
    # Neither name is copy-like, so the casefold order picks the keeper.
    move = by_title[SET_MOVE_MERGE]
    assert merge_ops(move.ops) == {("Färbe", "Faerbe")}
    assert move.bytes_saved == 9 + 9  # both shared files
    # The similar stage found the umlaut pair as well (same pair, so no
    # second merge operation is added).
    similar_pairs = {(p.a, p.b) for p in result.results["similar"].folders}
    assert ("Faerbe", "Färbe") in similar_pairs
    assert normalize_name("Färbe") == normalize_name("Faerbe")
    marks = badges(result)
    assert "similar" in marks["Färbe"]
    assert "similar" in marks["Faerbe"]


def test_umlaut_file_paths_survive_scan_and_badges(tmp_path):
    root, s = make_snapshot(
        tmp_path,
        {
            "Ärger/alt.txt": (b"aaaa", 100.0),
            "Ärger/neu.txt": (b"aaaa", 200.0),
            "Müller/beric  ht.txt": (b"unique umlaut tree", 100.0),
        },
    )
    try:
        result = run_analysis(s)
        sets = {x.title: x for x in result.proposal_sets(Plan())}
    finally:
        s.close()
    marks = badges(result)
    # The dupe group lives below an umlaut folder name.
    assert marks["Ärger/alt.txt"] == {"dup"}
    assert marks["Ärger/neu.txt"] == {"dup"}
    delete = sets[SET_DELETE_DUPLICATES]
    # The keeper is the oldest copy; only the younger copy is removed.
    assert remove_ops(delete.ops) == {"Ärger/neu.txt"}
    assert delete.bytes_saved == 4
    # The umlaut folder holds the messy (double-space) name: hygiene
    # proposes the rename, marked below its original source path.
    assert marks["Müller/beric  ht.txt"] == {"hygiene"}
    restructure = sets[SET_RESTRUCTURE]
    assert [(op.kind, op.src, op.dst) for op in restructure.ops] == [
        ("rename", "Müller/beric  ht.txt", "beric ht.txt")
    ]
