"""Tests for the plan model (duplitree.plan).

Nothing here touches the filesystem outside pytest's ``tmp_path``.
"""

from __future__ import annotations

import json
import os

import pytest

from duplitree.plan import (
    KINDS,
    PLAN_VERSION,
    SOURCES,
    STATUSES,
    Operation,
    Plan,
    norm_path,
)


def op(
    kind: str = "move",
    src: str = "a",
    dst: str | None = "b",
    **kwargs,
) -> Operation:
    """Convenience factory for an operation.

    The ``dst`` default only suits kinds that require one; pass ``dst=None``
    for ``mkdir``/``remove``.
    """
    if dst is None and kind in ("move", "rename", "merge_folder", "copy"):
        dst = src + "_new"
    return Operation(kind=kind, src=src, dst=dst, **kwargs)


def filled_plan(n: int = 4) -> Plan:
    """A plan with ``n`` operations, ids "op-0" .. "op-(n-1)".

    Every operation moves ``a/i`` to ``b/i`` (one add_many step).
    """
    plan = Plan()
    plan.add_many([op(src=f"a/{i}", dst=f"b/{i}", id=f"op-{i}") for i in range(n)])
    return plan


# ---------------------------------------------------------------------- #
# norm_path                                                              #
# ---------------------------------------------------------------------- #


def test_norm_path_backslashes():
    assert norm_path("a\\b\\c.txt") == "a/b/c.txt"
    assert norm_path("mixed\\slash/folder/x") == "mixed/slash/folder/x"


def test_norm_path_leading_trailing_and_double_slashes():
    assert norm_path("/a//b///c/") == "a/b/c"
    assert norm_path("///") == ""
    assert norm_path("") == ""


def test_norm_path_keeps_umlauts_and_double_spaces():
    assert norm_path("Prüfstatik\\a.pdf") == "Prüfstatik/a.pdf"
    assert norm_path("P r ü/f  g  h") == "P r ü/f  g  h"


def test_norm_path_rejects_dot_segments():
    for bad in (".", "..", "a/./b", "a/../b", "a\\.\\b", "..x/../y"):
        with pytest.raises(ValueError, match="segment"):
            norm_path(bad)
    # Names that merely contain dots are fine.
    assert norm_path("a..b/c.txt") == "a..b/c.txt"
    assert norm_path("archive./x") == "archive./x"


# ---------------------------------------------------------------------- #
# Operation validation                                                   #
# ---------------------------------------------------------------------- #


def test_operation_valid_for_every_kind():
    valid = [
        Operation(kind="mkdir", src="new folder"),
        Operation(kind="move", src="a/b.txt", dst="c/b.txt"),
        Operation(kind="rename", src="a/b.txt", dst="other name.pdf"),
        Operation(kind="merge_folder", src="dup/a", dst="keep/a"),
        Operation(kind="copy", src="x.txt", dst="backup/x.txt"),
        Operation(kind="remove", src="old/stuff"),
    ]
    for o in valid:
        assert o.kind in KINDS
        assert o.status == "proposed"
        assert o.source == "user"
        assert o.confidence == 1.0
        assert o.stage == "manual"
        assert o.reason == ""
        assert o.id
    assert len({o.id for o in valid}) == len(valid)  # unique default ids


def test_operation_normalizes_src_and_dst():
    o = Operation(kind="move", src="\\a\\b.txt", dst="\\c\\d\\e.txt")
    assert o.src == "a/b.txt"
    assert o.dst == "c/d/e.txt"
    o2 = Operation(kind="rename", src="a/x.txt", dst="x  y.txt")
    assert o2.dst == "x  y.txt"
    # Dotted names survive normalization.
    o3 = Operation(kind="move", src="a..b/c.txt", dst="x.")
    assert o3.src == "a..b/c.txt"
    assert o3.dst == "x."


@pytest.mark.parametrize("kind", ["mkdir", "remove"])
def test_operation_dstless_kinds_reject_dst(kind):
    with pytest.raises(ValueError, match="no dst"):
        Operation(kind=kind, src="a", dst="b")


def test_operation_move_and_copy_reject_empty_dst():
    for kind in ("move", "merge_folder", "copy"):
        with pytest.raises(ValueError, match="empty"):
            Operation(kind=kind, src="a/x.txt", dst="///")
    for kind in ("move", "rename", "merge_folder", "copy"):
        with pytest.raises(ValueError, match="requires a dst"):
            Operation(kind=kind, src="a/x.txt", dst=None)


def test_operation_rename_dst_must_be_bare_name():
    with pytest.raises(ValueError, match="bare name"):
        Operation(kind="rename", src="a/x.txt", dst="a/y.txt")
    with pytest.raises(ValueError, match="bare name"):
        Operation(kind="rename", src="a/x.txt", dst="x\\y.txt")
    with pytest.raises(ValueError, match="empty"):
        Operation(kind="rename", src="a/x.txt", dst="")
    assert Operation(kind="rename", src="a/x.txt", dst="y.txt").dst == "y.txt"


def test_operation_rejects_empty_or_dot_src():
    for bad_src in ("", "/", "\\", "///", ".", "..", "a/./b", "..x/.."):
        with pytest.raises(ValueError):
            Operation(kind="move", src=bad_src, dst="b/x.txt")


@pytest.mark.parametrize("kind", ["mkdir", "remove"])
def test_operation_rejects_empty_src_for_dstless_kinds(kind):
    with pytest.raises(ValueError):
        Operation(kind=kind, src="")


@pytest.mark.parametrize("confidence", [-0.1, 1.0001, 2.0])
def test_operation_rejects_bad_confidence(confidence):
    with pytest.raises(ValueError, match="confidence"):
        Operation(kind="move", src="a", dst="b", confidence=confidence)


def test_operation_rejects_bad_kind_status_source():
    with pytest.raises(ValueError, match="kind"):
        Operation(kind="delete", src="a", dst="b")
    with pytest.raises(ValueError, match="status"):
        Operation(kind="move", src="a", dst="b", status="done!")
    with pytest.raises(ValueError, match="source"):
        Operation(kind="move", src="a", dst="b", source="gpt")
    # Valid boundary values are accepted.
    assert Operation(kind="move", src="a", dst="b", confidence=0.0).confidence == 0.0
    assert Operation(kind="move", src="a", dst="b", confidence=1.0).confidence == 1.0
    for status in STATUSES:
        assert Operation(kind="move", src="a", dst="b", status=status).status == status
    for source in SOURCES:
        assert Operation(kind="move", src="a", dst="b", source=source).source == source


def test_operation_to_dict_from_dict_round_trip():
    original = Operation(
        kind="merge_folder",
        src="Pr\\üfstatik/Al t",
        dst="Ziele/Prüfstatik/Al t",
        stage="auto",
        source="rule",
        reason="duplicate of same report,  doppelt",
        confidence=0.85,
        status="accepted",
        id="fixed-id",
    )
    restored = Operation.from_dict(original.to_dict())
    assert restored.to_dict() == original.to_dict()
    for name in ("kind", "src", "dst", "stage", "source", "reason",
                 "confidence", "status", "id"):
        assert getattr(restored, name) == getattr(original, name)
    # A dict without the id field would generate a new one (not a round trip).
    d = original.to_dict()
    del d["id"]
    assert Operation.from_dict(d).id != "fixed-id"


# ---------------------------------------------------------------------- #
# access: get / len / iter / contains / ops                              #
# ---------------------------------------------------------------------- #


def test_plan_access_basics():
    plan = filled_plan(3)
    assert len(plan) == 3
    assert [o.id for o in plan] == ["op-0", "op-1", "op-2"]
    assert "op-0" in plan and "op-9" not in plan
    stored = plan.get("op-1")
    assert stored.kind == "move" and stored.src == "a/1" and stored.dst == "b/1"
    # get returns the stored object by reference.
    added = op(src="a/3", dst="b/3", id="op-3")
    plan.add(added)
    assert plan.get("op-3") is added
    with pytest.raises(KeyError):
        plan.get("nope")
    with pytest.raises(KeyError):
        plan.remove("nope")


def test_ops_filters_by_status_single_and_tuple_and_stage():
    plan = filled_plan(4)
    plan.set_status("op-0", "accepted")
    plan.set_status_many(["op-1", "op-2"], "rejected")
    assert [o.id for o in plan.ops()] == ["op-0", "op-1", "op-2", "op-3"]
    assert [o.id for o in plan.ops(status="rejected")] == ["op-1", "op-2"]
    assert [o.id for o in plan.ops(status=("accepted", "rejected"))] == [
        "op-0", "op-1", "op-2",
    ]
    assert [o.id for o in plan.ops(status="done")] == []
    assert [o.id for o in plan.ops(status="proposed")] == ["op-3"]
    # Stage filter (all ops default to the "manual" stage).
    assert len(plan.ops(stage="manual")) == 4
    assert plan.ops(stage="auto") == []
    plan.add(op(src="a/4", dst="b/4", id="op-4", stage="auto"))
    assert [o.id for o in plan.ops(stage="auto")] == ["op-4"]
    # Combined filters.
    plan.set_status("op-4", "accepted")
    assert [o.id for o in plan.ops(status="accepted", stage="auto")] == ["op-4"]
    assert [o.id for o in plan.ops(status="rejected", stage="auto")] == []


# ---------------------------------------------------------------------- #
# edits and undo/redo                                                    #
# ---------------------------------------------------------------------- #


def test_add_and_undo():
    plan = Plan()
    a = op(id="op-a")
    b = op(src="x", dst="y", id="op-b")
    assert plan.can_undo is False
    assert plan.undo() is False
    assert plan.add(a) is a
    assert len(plan) == 1 and "op-a" in plan
    assert plan.add(b) is b
    assert len(plan) == 2
    assert plan.can_undo
    assert plan.undo() is True
    assert len(plan) == 1 and "op-a" in plan and "op-b" not in plan
    assert plan.undo() is True
    assert len(plan) == 0
    assert plan.undo() is False


def test_add_many_is_one_undo_step():
    plan = filled_plan(3)  # 3 ops via one add_many
    assert len(plan) == 3
    assert plan.undo() is True
    assert len(plan) == 0
    assert plan.redo() is True
    assert len(plan) == 3
    assert [o.id for o in plan] == ["op-0", "op-1", "op-2"]
    assert plan.redo() is False


def test_remove_restores_original_position_on_undo():
    plan = filled_plan(4)
    plan.remove("op-1")  # remove from the middle
    assert [o.id for o in plan] == ["op-0", "op-2", "op-3"]
    assert plan.undo() is True
    assert [o.id for o in plan] == ["op-0", "op-1", "op-2", "op-3"]
    # The restored operation is a fully intact operation again.
    assert plan.get("op-1").kind == "move"
    assert plan.get("op-1").src == "a/1"
    # Removing from the edges also restores the right position.
    plan.remove("op-0")
    assert [o.id for o in plan] == ["op-1", "op-2", "op-3"]
    plan.remove("op-3")
    assert [o.id for o in plan] == ["op-1", "op-2"]
    assert plan.undo() is True
    assert [o.id for o in plan] == ["op-1", "op-2", "op-3"]
    assert plan.undo() is True
    assert [o.id for o in plan] == ["op-0", "op-1", "op-2", "op-3"]


def test_set_status_and_set_status_many_undo_redo():
    plan = filled_plan(3)
    plan.set_status("op-0", "accepted")
    assert plan.get("op-0").status == "accepted"
    plan.set_status_many(["op-1", "op-2"], "rejected")
    assert plan.get("op-1").status == "rejected"
    assert plan.get("op-2").status == "rejected"
    # One undo reverts the whole batch.
    assert plan.undo() is True
    assert [plan.get(f"op-{i}").status for i in range(3)] == [
        "accepted", "proposed", "proposed",
    ]
    assert plan.undo() is True
    assert [plan.get(f"op-{i}").status for i in range(3)] == [
        "proposed", "proposed", "proposed",
    ]
    # Redo re-applies both edits in order.
    assert plan.redo() is True
    assert plan.get("op-0").status == "accepted"
    assert plan.get("op-1").status == "proposed"
    assert plan.redo() is True
    assert [plan.get(f"op-{i}").status for i in range(3)] == [
        "accepted", "rejected", "rejected",
    ]
    assert plan.redo() is False


def test_mixed_edits_undo_redo_sequence():
    plan = filled_plan(3)
    plan.add(op(src="a/9", dst="b/9", id="op-9"))
    plan.set_status("op-0", "done")
    plan.remove("op-1")
    assert [o.id for o in plan] == ["op-0", "op-2", "op-9"]
    assert plan.get("op-0").status == "done"
    # Undo in reverse order: remove, status, add, add_many.
    assert plan.undo() is True
    assert [o.id for o in plan] == ["op-0", "op-1", "op-2", "op-9"]
    assert plan.undo() is True
    assert plan.get("op-0").status == "proposed"
    assert plan.undo() is True
    assert [o.id for o in plan] == ["op-0", "op-1", "op-2"]
    assert plan.undo() is True
    assert len(plan) == 0
    assert plan.undo() is False
    # Redo in forward order: add_many, add, status, remove.
    for _ in range(4):
        assert plan.redo() is True
    assert [o.id for o in plan] == ["op-0", "op-2", "op-9"]
    assert plan.get("op-0").status == "done"
    assert plan.redo() is False


def test_new_edit_clears_redo_stack():
    plan = filled_plan(1)
    plan.set_status("op-0", "accepted")
    assert plan.can_redo is False
    plan.undo()
    assert plan.can_redo
    plan.add(op(src="a/1", dst="b/1", id="op-1"))  # a new edit
    assert plan.can_redo is False
    # The new edit itself can be undone.
    assert plan.undo() is True
    assert len(plan) == 1


def test_undo_history_limited_to_500():
    plan = Plan()
    for i in range(505):
        plan.add(op(src=f"a/{i}", dst=f"b/{i}", id=f"op-{i}"))
    assert plan.can_undo
    for _ in range(500):  # undo the most recent 500 edits
        assert plan.undo() is True
    assert plan.undo() is False  # the oldest 5 steps were dropped
    assert [o.id for o in plan] == [f"op-{i}" for i in range(5)]


def test_unknown_id_errors_leave_plan_unchanged():
    plan = filled_plan(3)
    before = [plan.get(o.id).status for o in plan]
    with pytest.raises(KeyError):
        plan.set_status("nope", "accepted")
    with pytest.raises(KeyError):
        plan.set_status_many(["op-0", "nope"], "accepted")
    with pytest.raises(KeyError):
        plan.remove("nope")
    assert [plan.get(o.id).status for o in plan] == before
    assert [o.id for o in plan] == ["op-0", "op-1", "op-2"]
    # A failed edit neither records an undo step nor clears the redo stack.
    plan.set_status("op-0", "accepted")
    plan.undo()
    assert plan.can_redo
    with pytest.raises(KeyError):
        plan.set_status("nope", "accepted")
    assert plan.can_redo


def test_invalid_status_rejected_and_plan_unchanged():
    plan = filled_plan(2)
    before = plan.can_undo
    with pytest.raises(ValueError, match="status"):
        plan.set_status("op-0", "maybe")
    with pytest.raises(ValueError, match="status"):
        plan.set_status_many(["op-0"], "nope")
    assert plan.get("op-0").status == "proposed"
    assert plan.can_undo is before


def test_duplicate_id_rejected_and_plan_unchanged():
    plan = filled_plan(2)
    before = plan.can_undo  # the add_many of filled_plan
    with pytest.raises(ValueError, match="already exists"):
        plan.add(op(src="a/x", dst="b/x", id="op-0"))
    # A failed add records nothing and keeps undo/redo untouched.
    assert plan.can_undo is before
    with pytest.raises(ValueError, match="already exists"):
        plan.add_many([op(src="a/y", dst="b/y", id="new-1"),
                       op(src="a/z", dst="b/z", id="op-1")])
    with pytest.raises(ValueError, match="duplicate"):
        plan.add_many([op(src="a/y", dst="b/y", id="new-2"),
                       op(src="a/z", dst="b/z", id="new-2")])
    assert [o.id for o in plan] == ["op-0", "op-1"]
    assert plan.can_undo is before


def test_failed_add_many_adds_nothing():
    plan = filled_plan(1)
    ops = [op(src="a/x", dst="b/x", id="n1"),
           op(src="a/y", dst="b/y", id="op-0"),  # already in the plan
           op(src="a/z", dst="b/z", id="n3")]
    with pytest.raises(ValueError):
        plan.add_many(ops)
    assert len(plan) == 1


def test_subscribe_unsubscribe_call_counts():
    plan = Plan()
    calls_a: list[str] = []
    calls_b: list[str] = []
    cb_a = lambda: calls_a.append("a")
    cb_b = lambda: calls_b.append("b")

    plan.subscribe(cb_a)
    plan.add(op(id="x1"))
    plan.set_status("x1", "accepted")
    assert plan.undo() is True
    assert plan.redo() is True
    assert calls_a == ["a"] * 4
    assert calls_b == []
    # A failed edit does not notify.
    with pytest.raises(KeyError):
        plan.set_status("nope", "accepted")
    assert calls_a == ["a"] * 4
    # A subscriber added later only observes later edits.
    plan.subscribe(cb_b)
    plan.add(op(id="y1"))
    assert calls_a == ["a"] * 5
    assert calls_b == ["b"]
    plan.unsubscribe(cb_a)
    plan.add(op(id="z1"))
    assert calls_a == ["a"] * 5  # unchanged: cb_a was unsubscribed
    assert calls_b == ["b", "b"]
    # Unsubscribing an absent callback is a no-op.
    plan.unsubscribe(cb_a)
    plan.add(op(id="w1"))
    assert calls_b == ["b"] * 3


def test_subscriber_can_unsubscribe_itself_mid_dispatch():
    plan = Plan()
    seen: list[str] = []

    def self_unsub():
        seen.append("s")
        plan.unsubscribe(self_unsub)

    plan.subscribe(self_unsub)
    plan.add(op(id="one"))
    plan.add(op(id="two"))
    # The callback ran once, then removed itself; the second edit is quiet.
    assert seen == ["s"]


# ---------------------------------------------------------------------- #
# save / load                                                            #
# ---------------------------------------------------------------------- #


def test_save_load_round_trip_with_umlauts_and_double_spaces(tmp_path):
    plan = Plan()
    plan.add_many([
        op(src="Pr\\üfstatik\\Alt e", dst="Ziele/Prüfstatik/Alt e", id="r1"),
        op(src="Bau/Statik  doppelt", dst="Ziele/Bau/Statik  doppelt", id="r2"),
        op(kind="rename", src="Bau/x.pdf", dst="x  final.pdf", id="r3"),
        op(kind="mkdir", src="Neu/Unterordner", dst=None, id="r4"),
        op(kind="remove", src="Alt/müll.bin", dst=None, id="r5"),
    ])
    plan.set_status("r1", "accepted")
    path = tmp_path / "plan.json"
    plan.save(path)
    raw = path.read_text(encoding="utf-8")
    # ensure_ascii=False: non-ASCII characters are stored verbatim.
    assert "Prüfstatik" in raw
    assert "Statik  doppelt" in raw
    loaded = Plan.load(path)
    assert len(loaded) == len(plan) == 5
    assert [o.id for o in loaded] == [o.id for o in plan]
    for original, restored in zip(plan, loaded):
        assert restored.to_dict() == original.to_dict()
    assert loaded.get("r1").status == "accepted"
    assert loaded.get("r4").dst is None
    assert loaded.get("r3").dst == "x  final.pdf"
    # The temporary file is gone after the atomic replace.
    assert not (tmp_path / "plan.json.tmp").exists()


def test_saved_document_shape(tmp_path):
    plan = Plan()
    plan.add(op(src="a/b.txt", dst="c/b.txt", id="s1"))
    path = tmp_path / "shape.json"
    plan.save(path)
    document = json.loads(path.read_text(encoding="utf-8"))
    assert set(document) == {"version", "ops"}
    assert document["version"] == PLAN_VERSION
    assert set(document["ops"][0]) == {
        "kind", "src", "dst", "stage", "source", "reason",
        "confidence", "status", "id",
    }
    # An empty plan saves and loads as an empty list of ops.
    empty = tmp_path / "empty.json"
    Plan().save(empty)
    assert json.loads(empty.read_text(encoding="utf-8")) == {
        "version": PLAN_VERSION, "ops": [],
    }
    assert len(Plan.load(empty)) == 0


def test_load_rejects_unknown_version(tmp_path):
    path = tmp_path / "v9.json"
    path.write_text(json.dumps({"version": 9, "ops": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="version"):
        Plan.load(path)
    missing = tmp_path / "nover.json"
    missing.write_text(json.dumps({"ops": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="version"):
        Plan.load(missing)


def test_loaded_plan_has_no_undo_history(tmp_path):
    plan = filled_plan(2)
    plan.set_status("op-0", "accepted")
    assert plan.can_undo
    path = tmp_path / "hist.json"
    plan.save(path)
    loaded = Plan.load(path)
    assert loaded.can_undo is False
    assert loaded.can_redo is False
    assert loaded.undo() is False
    # Editing after loading builds a fresh history that works normally.
    loaded.set_status("op-1", "accepted")
    assert loaded.undo() is True
    assert loaded.get("op-1").status == "proposed"


# ---------------------------------------------------------------------- #
# save / load: independent fixtures and failure over an existing plan    #
# ---------------------------------------------------------------------- #


def test_load_independent_bom_prefixed_fixture(tmp_path):
    """A v1 document written by hand (BOM prefix, literal non-ASCII
    text, every field present) loads into exactly the operations it
    describes, independent of :meth:`Plan.save`.
    """
    document = (
        '{"version": 1, "ops": ['
        '{"kind": "move", "src": "Bau  Statik/Bericht 2020.pdf", '
        '"dst": "Ziele/Bau  Statik/Bericht 2020.pdf", '
        '"stage": "auto", "source": "rule", '
        '"reason": "doppeltes Protokoll 2020", "confidence": 0.9, '
        '"status": "accepted", "id": "ext-1"},'
        '{"kind": "rename", "src": "Bau/x.pdf", "dst": "x  final.pdf", '
        '"stage": "manual", "source": "user", "reason": "", '
        '"confidence": 1.0, "status": "proposed", "id": "ext-2"},'
        '{"kind": "mkdir", "src": "Ziele/Neu", "dst": null, '
        '"stage": "manual", "source": "user", "reason": "", '
        '"confidence": 1.0, "status": "proposed", "id": "ext-3"},'
        '{"kind": "remove", "src": "Alt/muell.bin", "dst": null, '
        '"stage": "manual", "source": "rule", "reason": "leer", '
        '"confidence": 0.5, "status": "rejected", "id": "ext-4"}'
        ']}'
    )
    path = tmp_path / "foreign.json"
    with open(path, "wb") as fh:
        fh.write(b"\xef\xbb\xbf" + document.encode("utf-8"))

    plan = Plan.load(path)
    assert [o.id for o in plan] == ["ext-1", "ext-2", "ext-3", "ext-4"]
    first = plan.get("ext-1")
    assert first.kind == "move"
    assert first.src == "Bau  Statik/Bericht 2020.pdf"
    assert first.dst == "Ziele/Bau  Statik/Bericht 2020.pdf"
    assert (first.stage, first.source, first.status) == (
        "auto", "rule", "accepted")
    assert first.reason == "doppeltes Protokoll 2020"
    assert first.confidence == 0.9
    assert plan.get("ext-2").dst == "x  final.pdf"
    assert plan.get("ext-3").kind == "mkdir" and plan.get("ext-3").dst is None
    assert plan.get("ext-4").status == "rejected"
    # the loaded plan keeps working: editing builds a fresh undo history
    plan.set_status("ext-1", "rejected")
    assert plan.undo() is True
    assert plan.get("ext-1").status == "accepted"


@pytest.mark.parametrize("text", [
    # truncated JSON: the document is cut off mid-line
    '{"version": 1, "ops": [{"kind": "move", "src": "a", "dst": "b",',
    # valid JSON, wrong shape: the ops entry is not an object
    '{"version": 1, "ops": ["move"]}',
    # valid JSON, wrong shape: an op without the kind field
    '{"version": 1, "ops": [{"src": "a", "dst": "b", "id": "x"}]}',
    # valid JSON, wrong shape: an unknown kind
    '{"version": 1, "ops": [{"kind": "delete", "src": "a", "id": "x"}]}',
    # valid JSON, wrong shape: a dst on a dstless kind
    '{"version": 1, "ops": [{"kind": "remove", "src": "a", "dst": "b", '
    '"id": "x"}]}',
    # valid JSON, wrong shape: the rename dst is not a bare name
    '{"version": 1, "ops": [{"kind": "rename", "src": "a", '
    '"dst": "a/b.txt", "id": "x"}]}',
    # valid JSON, wrong shape: two ops with one id
    '{"version": 1, "ops": [{"kind": "mkdir", "src": "n1", "id": "dup"},'
    '{"kind": "mkdir", "src": "n2", "id": "dup"}]}',
    # valid JSON but no document at all
    '"just a string"',
])
def test_load_rejects_truncated_and_wrong_shapes(tmp_path, text):
    """Every malformed input is refused with a clear error."""
    path = tmp_path / "bad.json"
    path.write_text(text, encoding="utf-8")
    # every malformed shape is refused with a clear ValueError (the
    # truncated document fails as its JSONDecodeError subclass)
    with pytest.raises(ValueError,
                       match=r"JSON object|missing|kind|no dst|bare name|"
                             r"duplicate|Expecting|version"):
        Plan.load(path)


def test_save_failure_over_existing_plan_keeps_old_bytes(tmp_path,
                                                         monkeypatch):
    """When the atomic replace fails, the pre-existing plan stays byte
    for byte identical and no temporary file is left behind.
    """
    path = tmp_path / "existing.json"
    plan = filled_plan(3)
    plan.set_status("op-0", "accepted")
    plan.save(path)
    old_bytes = path.read_bytes()

    def broken_replace(src, dst, **kwargs):
        raise OSError("injected replace failure")

    monkeypatch.setattr(os, "replace", broken_replace)
    plan.add(op(src="a/3", dst="b/3", id="op-3"))
    with pytest.raises(OSError, match="injected replace failure"):
        plan.save(path)
    # the on-disk plan is byte for byte the old one ...
    assert path.read_bytes() == old_bytes
    # ... and the temporary file was cleaned up
    assert not os.path.exists(str(path) + ".tmp")
