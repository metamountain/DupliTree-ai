"""Tests for duplitree.execute: the plan executor with bin.

Every test runs inside pytest's ``tmp_path`` only; nothing outside it is
ever touched.  The executor is never run manually.
"""

import inspect
import json
import os
import subprocess
import threading

import pytest

import duplitree.execute as execute_module
from duplitree.execute import ExecResult, execute, undo
from duplitree.plan import Operation, Plan


# --------------------------------------------------------------------------- #
# helpers                                                                      #
# --------------------------------------------------------------------------- #

def make_plan(*ops) -> Plan:
    plan = Plan()
    for op in ops:
        plan.add(op)
    return plan


def accepted_plan(*ops) -> Plan:
    plan = make_plan(*ops)
    for op in plan:
        plan.set_status(op.id, "accepted")
    return plan


def test_execute_has_no_link_dupes_parameter():
    """The duplicate panel offers only keep-left / keep-right: execute()
    takes no ``link_dupes`` parameter (the symlink action is gone)."""
    assert "link_dupes" not in inspect.signature(execute).parameters


def snapshot_tree(root) -> dict:
    """Map every relative path under ``root`` to ``(is_dir, bytes or None)``."""
    result: dict = {}
    for dirpath, dirnames, filenames in os.walk(root):
        base = os.path.relpath(dirpath, root).replace(os.sep, "/")
        for name in dirnames:
            rel = name if base == "." else f"{base}/{name}"
            result[rel] = (True, None)
        for name in filenames:
            rel = name if base == "." else f"{base}/{name}"
            with open(os.path.join(dirpath, name), "rb") as fh:
                result[rel] = (False, fh.read())
    return result


@pytest.fixture()
def env(tmp_path):
    """A small tree with umlauts and double spaces, plus a bin root."""
    root = tmp_path / "root"
    (root / "A" / "sub").mkdir(parents=True)
    (root / "A" / "a.txt").write_bytes(b"aaaa")
    (root / "A" / "sub" / "s.txt").write_bytes(b"ss")
    (root / "B").mkdir()
    (root / "B" / "b.txt").write_bytes(b"bbb")
    (root / "X" / "same").mkdir(parents=True)
    (root / "Y" / "same").mkdir(parents=True)
    (root / "X" / "same" / "x1.txt").write_bytes(b"1")
    (root / "Y" / "same" / "y1.txt").write_bytes(b"2")
    (root / "X" / "dup.txt").write_bytes(b"x")
    (root / "Y" / "dup.txt").write_bytes(b"y")
    (root / "X" / "only.txt").write_bytes(b"o")
    (root / "Übung  Daten").mkdir(parents=True)
    (root / "Übung  Daten" / "ältere  datei.txt").write_bytes(b"uum")
    (root / "top.txt").write_bytes(b"t")
    qroot = tmp_path / "bin"
    qroot.mkdir()
    return str(root), str(qroot)


def run(root, qroot, plan, **kwargs):
    kwargs.setdefault("dry_run", False)
    return execute(root, plan, bin_root=qroot, **kwargs)


# --------------------------------------------------------------------------- #
# each kind is applied                                                         #
# --------------------------------------------------------------------------- #

def test_mkdir_creates_folder(env):
    root, qroot = env
    before = snapshot_tree(root)
    op = Operation("mkdir", "N")
    plan = accepted_plan(op)
    result = run(root, qroot, plan)
    assert result.done == [op.id] and not result.skipped
    after = snapshot_tree(root)
    assert "N" in after
    assert set(after) == set(before) | {"N"}
    assert plan.get(op.id).status == "done"


def test_move_relocates_tree(env):
    root, qroot = env
    op = Operation("move", "A", "N/A")
    plan = accepted_plan(op)
    result = run(root, qroot, plan)
    assert result.done == [op.id] and not result.skipped
    after = snapshot_tree(root)
    assert after["N/A"] == (True, None)
    assert after["N/A/a.txt"] == (False, b"aaaa")
    assert after["N/A/sub/s.txt"] == (False, b"ss")
    assert not any(key.startswith("A/") or key == "A" for key in after)


def test_rename_changes_name_in_place(env):
    root, qroot = env
    op = Operation("rename", "top.txt", "ober.txt")
    plan = accepted_plan(op)
    result = run(root, qroot, plan)
    assert result.done == [op.id] and not result.skipped
    after = snapshot_tree(root)
    assert after["ober.txt"] == (False, b"t")
    assert "top.txt" not in after


def test_rename_case_only(env):
    root, qroot = env
    op = Operation("rename", "top.txt", "TOP.TXT")
    plan = accepted_plan(op)
    result = run(root, qroot, plan)
    assert result.done == [op.id] and not result.skipped
    after = snapshot_tree(root)
    assert "TOP.TXT" in after and after["TOP.TXT"] == (False, b"t")


def test_merge_folder_moves_children_without_overwrite(env):
    root, qroot = env
    op = Operation("merge_folder", "X", "Y")
    plan = accepted_plan(op)
    result = run(root, qroot, plan)
    assert result.done == [op.id] and not result.skipped
    after = snapshot_tree(root)
    assert after["Y/only.txt"] == (False, b"o")          # moved in
    assert after["Y/same/x1.txt"] == (False, b"1")       # merged into subfolder
    assert after["Y/dup.txt"] == (False, b"y")           # never overwritten
    assert after["X/dup.txt"] == (False, b"x")           # clash kept in place
    assert "X/only.txt" not in after
    assert after["X"] == (True, None)                    # keeps its clash


def test_copy_duplicates_tree(env):
    root, qroot = env
    op = Operation("copy", "A", "Z")
    plan = accepted_plan(op)
    result = run(root, qroot, plan)
    assert result.done == [op.id] and not result.skipped
    after = snapshot_tree(root)
    assert after["Z/a.txt"] == (False, b"aaaa")
    assert after["Z/sub/s.txt"] == (False, b"ss")
    assert after["A/a.txt"] == (False, b"aaaa")          # original intact


def test_copy_of_file_round_trips(env):
    root, qroot = env
    original = snapshot_tree(root)
    # the target path has no existing parent folders
    op = Operation("copy", "top.txt", "N/deep/top2.txt")
    plan = accepted_plan(op)
    result = run(root, qroot, plan)
    assert result.done == [op.id] and not result.skipped
    with open(os.path.join(root, "N", "deep", "top2.txt"), "rb") as fh:
        assert fh.read() == b"t"
    assert os.path.isfile(os.path.join(root, "top.txt"))  # original intact

    result2 = undo(result.journal_path)
    assert result2.done == [op.id] and not result2.skipped
    assert snapshot_tree(root) == original, \
        "undo must also remove the folders the run created"


def test_move_creates_missing_parents_and_undo_removes_them(env):
    root, qroot = env
    original = snapshot_tree(root)
    op = Operation("move", "top.txt", "N/deep/top.txt")
    plan = accepted_plan(op)
    result = run(root, qroot, plan)
    assert result.done == [op.id] and not result.skipped
    with open(os.path.join(root, "N", "deep", "top.txt"), "rb") as fh:
        assert fh.read() == b"t"

    result2 = undo(result.journal_path)
    assert result2.done == [op.id] and not result2.skipped
    assert snapshot_tree(root) == original


def test_merge_into_new_target_folder_round_trips(env):
    root, qroot = env
    original = snapshot_tree(root)
    op = Operation("merge_folder", "X", "N/X")
    plan = accepted_plan(op)
    result = run(root, qroot, plan)
    assert result.done == [op.id] and not result.skipped
    after = snapshot_tree(root)
    assert after["N/X/dup.txt"] == (False, b"x")
    assert after["N/X/only.txt"] == (False, b"o")
    assert after["N/X/same/x1.txt"] == (False, b"1")
    assert "X" not in after and not any(k.startswith("X/") for k in after)

    result2 = undo(result.journal_path)
    assert result2.done == [op.id] and not result2.skipped
    assert snapshot_tree(root) == original


def test_remove_bins_instead_of_deleting(env):
    root, qroot = env
    op = Operation("remove", "top.txt")
    plan = accepted_plan(op)
    result = run(root, qroot, plan)
    assert result.done == [op.id] and not result.skipped
    after = snapshot_tree(root)
    assert "top.txt" not in after
    # the item is binned under the run directory with its relative path
    run_dir = os.path.dirname(result.journal_path)
    assert os.path.isdir(run_dir) and run_dir.startswith(qroot + os.sep)
    binned = os.path.join(run_dir, "top.txt")
    with open(binned, "rb") as fh:
        assert fh.read() == b"t"


def test_full_plan_applies_in_order(env):
    root, qroot = env
    ops = [
        Operation("mkdir", "N"),
        Operation("move", "A", "N/A"),
        Operation("rename", "top.txt", "ober.txt"),
        Operation("merge_folder", "X", "Y"),
        Operation("copy", "N/A", "Z"),
        Operation("remove", "ober.txt"),
    ]
    plan = accepted_plan(*ops)
    before = snapshot_tree(root)
    result = run(root, qroot, plan, batch=2)
    assert result.done == [op.id for op in ops]
    assert not result.skipped
    assert all(plan.get(op.id).status == "done" for op in ops)
    after = snapshot_tree(root)
    assert after["N/A/a.txt"] == (False, b"aaaa")
    assert after["Z/a.txt"] == (False, b"aaaa")
    assert "ober.txt" not in after
    assert after["Y/only.txt"] == (False, b"o")
    run_dir = os.path.dirname(result.journal_path)
    with open(os.path.join(run_dir, "ober.txt"), "rb") as fh:
        assert fh.read() == b"t"
    assert set(before) - set(after) == {
        "A", "A/sub", "A/a.txt", "A/sub/s.txt", "top.txt",
        "X/only.txt", "X/same", "X/same/x1.txt",
    }


# --------------------------------------------------------------------------- #
# dry run                                                                      #
# --------------------------------------------------------------------------- #

def test_dry_run_touches_nothing(env):
    root, qroot = env
    before = snapshot_tree(root)
    ops = [
        Operation("mkdir", "N"),
        Operation("move", "A", "N/A"),
        Operation("rename", "top.txt", "ober.txt"),
        Operation("merge_folder", "X", "Y"),
        Operation("copy", "A", "Z"),
        Operation("remove", "top.txt"),
    ]
    plan = accepted_plan(*ops)
    result = run(root, qroot, plan, dry_run=True)
    # the report is produced (each op checked against the untouched tree),
    # nothing on disk is touched
    assert result.done == [op.id for op in ops]
    assert not result.skipped
    assert snapshot_tree(root) == before
    assert os.listdir(qroot) == []          # no run directory, no journal
    assert not os.path.exists(result.journal_path)
    assert all(plan.get(op.id).status == "accepted" for op in ops)


# --------------------------------------------------------------------------- #
# precondition skips                                                           #
# --------------------------------------------------------------------------- #

def test_precondition_mismatches_skip_with_reason(env):
    root, qroot = env
    ops = [
        Operation("mkdir", "A"),              # folder already exists
        Operation("mkdir", "A/a.txt"),        # a file blocks the path
        Operation("move", "ghost.txt", "N/ghost.txt"),   # no source
        Operation("move", "top.txt", "B/b.txt"),         # target taken
        Operation("rename", "top.txt", "top.txt"),       # unchanged name
        Operation("rename", "top.txt", "a"),             # clashes with folder A
        Operation("merge_folder", "top.txt", "Y"),       # source not a folder
        Operation("merge_folder", "X", "Y/dup.txt"),     # target is a file
        Operation("remove", "ghost.txt"),                # no source
        Operation("copy", "top.txt", "B/b.txt"),         # target taken
    ]
    plan = accepted_plan(*ops)
    before = snapshot_tree(root)
    result = run(root, qroot, plan)
    assert result.done == []
    assert [op_id for op_id, _ in result.skipped] == [op.id for op in ops]
    reasons = {op_id: reason for op_id, reason in result.skipped}
    assert reasons[ops[0].id] == "folder already exists"
    assert reasons[ops[1].id] == "a file exists at the path"
    assert reasons[ops[2].id] == "source does not exist"
    assert reasons[ops[3].id] == "target already exists"
    assert reasons[ops[4].id] == "name is unchanged"
    assert reasons[ops[5].id] == "target already exists"
    assert reasons[ops[6].id] == "source is not a folder"
    assert reasons[ops[7].id] == "target is not a folder"
    assert reasons[ops[8].id] == "source does not exist"
    assert reasons[ops[9].id] == "target already exists"
    # nothing changed: no ops ran, nothing binned
    assert snapshot_tree(root) == before
    # the journal exists but only carries skipped lines
    run_dirs = os.listdir(qroot)
    assert len(run_dirs) == 1
    run_dir = os.path.join(qroot, run_dirs[0])
    assert os.listdir(run_dir) == ["journal.jsonl"]
    lines = [json.loads(raw) for raw in
             open(os.path.join(run_dir, "journal.jsonl"), encoding="utf-8")
             if raw.strip()]
    assert all(l["phase"] == "after" and l["status"] == "skipped"
               for l in lines)
    assert {l["op_id"] for l in lines} == {op.id for op in ops}
    assert all(plan.get(op.id).status == "accepted" for op in ops)


def test_mkdir_blocked_by_file(env):
    root, qroot = env
    op = Operation("mkdir", "top.txt/N")
    plan = accepted_plan(op)
    result = run(root, qroot, plan)
    assert result.done == []
    assert result.skipped == [(op.id, "a file blocks the path")]
    assert os.path.isdir(os.path.join(root, "top.txt")) is False


# --------------------------------------------------------------------------- #
# never overwrite                                                              #
# --------------------------------------------------------------------------- #

def test_move_never_overwrites_target(env):
    root, qroot = env
    op = Operation("move", "top.txt", "B/b.txt")
    plan = accepted_plan(op)
    result = run(root, qroot, plan)
    assert result.skipped == [(op.id, "target already exists")]
    with open(os.path.join(root, "B", "b.txt"), "rb") as fh:
        assert fh.read() == b"bbb"
    assert os.path.isfile(os.path.join(root, "top.txt"))


def test_merge_never_overwrites_clashing_child(env):
    root, qroot = env
    op = Operation("merge_folder", "Y", "X")
    plan = accepted_plan(op)
    result = run(root, qroot, plan)
    assert result.done == [op.id]
    after = snapshot_tree(root)
    assert after["X/dup.txt"] == (False, b"x")          # X's own file kept
    assert after["Y/dup.txt"] == (False, b"y")          # Y's own file kept
    assert after["X/only.txt"] == (False, b"o")
    assert after["X/same/x1.txt"] == (False, b"1")      # subfolders merged
    assert after["X/same/y1.txt"] == (False, b"2")
    assert "Y/same" not in after                        # emptied and removed


# --------------------------------------------------------------------------- #
# byte-by-byte duplicate verification                                          #
# --------------------------------------------------------------------------- #

def test_verify_dupes_identical_files_are_removed(env):
    root, qroot = env
    with open(os.path.join(root, "a.txt"), "wb") as fh:
        fh.write(b"same content")
    with open(os.path.join(root, "b.txt"), "wb") as fh:
        fh.write(b"same content")
    op = Operation("remove", "b.txt")
    plan = accepted_plan(op)
    result = run(root, qroot, plan, verify_dupes={op.id: "a.txt"})
    assert result.done == [op.id] and not result.skipped
    assert not os.path.exists(os.path.join(root, "b.txt"))
    run_dir = os.path.dirname(result.journal_path)
    assert open(os.path.join(run_dir, "b.txt"), "rb").read() == b"same content"


def test_verified_remove_rechecks_file_signatures_after_journaling(env, monkeypatch):
    root, qroot = env
    victim, keeper = os.path.join(root, "X", "dup.txt"), os.path.join(root, "Y", "dup.txt")
    with open(keeper, "wb") as stream:
        stream.write(b"x")
    op = Operation("remove", "X/dup.txt", stage="dupes")
    write_line = execute_module._Journal.line

    def replace_keeper_after_journal(self, record, op_id, kind, src, dst, phase, *args):
        result = write_line(self, record, op_id, kind, src, dst, phase, *args)
        if record == "step" and kind == "bin" and phase == "before":
            with open(keeper, "wb") as stream:
                stream.write(b"fresh data")
        return result

    monkeypatch.setattr(execute_module._Journal, "line", replace_keeper_after_journal)
    result = run(root, qroot, accepted_plan(op), verify_dupes={op.id: "Y/dup.txt"})
    assert not result.done
    assert result.skipped == [(op.id, "kept or removed file changed after verification")]
    with open(victim, "rb") as stream:
        assert stream.read() == b"x"


def test_verify_dupes_differing_files_are_skipped(env):
    root, qroot = env
    with open(os.path.join(root, "a.txt"), "wb") as fh:
        fh.write(b"one")
    with open(os.path.join(root, "b.txt"), "wb") as fh:
        fh.write(b"two")
    op = Operation("remove", "b.txt")
    plan = accepted_plan(op)
    result = run(root, qroot, plan, verify_dupes={op.id: "a.txt"})
    assert result.done == []
    assert result.skipped == [(op.id, "kept and removed file differ")]
    assert open(os.path.join(root, "b.txt"), "rb").read() == b"two"
    # nothing was binned
    run_dirs = os.listdir(qroot)
    assert len(run_dirs) == 1
    assert os.listdir(os.path.join(qroot, run_dirs[0])) == ["journal.jsonl"]


def test_verify_dupes_same_size_different_bytes(env):
    root, qroot = env
    with open(os.path.join(root, "a.txt"), "wb") as fh:
        fh.write(b"abc")
    with open(os.path.join(root, "b.txt"), "wb") as fh:
        fh.write(b"abd")
    op = Operation("remove", "b.txt")
    plan = accepted_plan(op)
    result = run(root, qroot, plan, verify_dupes={op.id: "a.txt"})
    assert result.skipped == [(op.id, "kept and removed file differ")]
    assert os.path.isfile(os.path.join(root, "b.txt"))


# --------------------------------------------------------------------------- #
# journal                                                                      #
# --------------------------------------------------------------------------- #

def test_journal_step_records_carry_exact_paths_and_identity(env):
    """Before every filesystem step a ``"step"`` record with the exact
    absolute source and destination (for ``remove``: the final,
    collision-free bin path) is written and flushed, followed by a
    result record.  Operation summaries are ``"op"`` records."""
    root, qroot = env
    ops = [
        Operation("mkdir", "N"),
        Operation("move", "top.txt", "N/top.txt"),
        Operation("remove", "B/b.txt"),
    ]
    plan = accepted_plan(*ops)
    result = run(root, qroot, plan)
    assert result.done == [op.id for op in ops]
    assert os.path.isfile(result.journal_path)
    records = [json.loads(raw) for raw in
               open(result.journal_path, encoding="utf-8") if raw.strip()]
    assert records, "journal is empty"
    # every record is a step record or an operation summary record
    assert all(r.get("record") in ("step", "op") for r in records)
    for record in records:
        assert set(record) >= {"record", "op_id", "kind", "src", "dst",
                               "phase", "status"}
        assert record["phase"] in ("before", "after")
        assert record["status"] in ("running", "done", "skipped")
    steps = [r for r in records if r["record"] == "step"]
    op_lines = [r for r in records if r["record"] == "op"]
    # one operation summary result record per operation
    assert sorted(l["op_id"] for l in op_lines) == sorted(op.id for op in ops)
    assert all(l["phase"] == "after" and l["status"] == "done"
               for l in op_lines)
    # the move step records the exact absolute source and destination
    # before it runs, plus the item's identity, and its result record
    # is a successful one
    move = [r for r in steps
            if r["kind"] == "move" and r["phase"] == "before"]
    assert len(move) == 1
    move = move[0]
    assert move["src"] == os.path.abspath(os.path.join(root, "top.txt"))
    assert move["dst"] == os.path.abspath(os.path.join(root, "N", "top.txt"))
    assert move["ident"]["size"] == 1
    assert "mtime_ns" in move["ident"]
    assert "ino" in move["ident"]
    move_after = [r for r in steps if r["kind"] == "move"
                  and r["src"] == move["src"] and r["dst"] == move["dst"]
                  and r["phase"] == "after"]
    assert move_after and move_after[0]["status"] == "done"
    # the remove step records the final, collision-free bin path
    bin = [r for r in steps
                  if r["kind"] == "bin" and r["phase"] == "before"]
    assert len(bin) == 1
    assert bin[0]["src"] == os.path.abspath(
        os.path.join(root, "B", "b.txt"))
    assert bin[0]["dst"] == os.path.join(
        os.path.dirname(result.journal_path), "B", "b.txt")


def test_journal_is_flushed_per_line(env):
    root, qroot = env
    ops = [Operation("remove", f"f{n}.txt") for n in range(5)]
    for n in range(5):
        with open(os.path.join(root, f"f{n}.txt"), "wb") as fh:
            fh.write(bytes([n]))
    plan = accepted_plan(*ops)
    result = run(root, qroot, plan, batch=2)
    assert result.done == [op.id for op in ops]
    raw = open(result.journal_path, encoding="utf-8").read()
    assert raw.endswith("\n")
    lines = [l for l in raw.split("\n") if l]
    for line in lines:
        json.loads(line)      # every line is a complete JSON object


# --------------------------------------------------------------------------- #
# undo                                                                         #
# --------------------------------------------------------------------------- #

def test_undo_restores_the_exact_original_tree(env):
    root, qroot = env
    original = snapshot_tree(root)
    ops = [
        Operation("mkdir", "N"),
        Operation("move", "A", "N/A"),
        Operation("rename", "top.txt", "ober.txt"),
        Operation("merge_folder", "X", "Y"),
        Operation("copy", "N/A", "Z"),
        Operation("remove", "ober.txt"),
    ]
    plan = accepted_plan(*ops)
    result = run(root, qroot, plan, batch=3)
    assert result.done == [op.id for op in ops]
    changed = snapshot_tree(root)
    assert changed != original
    # all accepted operations are now done on the plan
    assert all(plan.get(op.id).status == "done" for op in ops)

    result2 = undo(result.journal_path)
    assert set(result2.done) == {op.id for op in ops}
    assert not result2.skipped
    assert result2.journal_path == result.journal_path

    restored = snapshot_tree(root)
    assert restored == original, "undo must restore files and folders exactly"
    # spot checks: binned file back, merge undone, copy gone
    assert open(os.path.join(root, "top.txt"), "rb").read() == b"t"
    assert snapshot_tree(root)["A/sub/s.txt"] == (False, b"ss")
    assert snapshot_tree(root)["X/only.txt"] == (False, b"o")
    assert snapshot_tree(root)["Y/dup.txt"] == (False, b"y")
    assert "Z" not in restored and "N" not in restored
    # the run folder holds the journal, the undo log and the undo folder
    # (the copy's kept copy), nothing of the tree
    run_dir = os.path.dirname(result.journal_path)
    assert [n for n in os.listdir(run_dir)
            if n not in ("journal.jsonl", "undo.jsonl", "undo")] == []
    # the copy was not deleted but kept in the undo folder
    assert open(os.path.join(run_dir, "undo", "Z", "sub", "s.txt"),
                "rb").read() == b"ss"


def test_undo_of_partial_run(env):
    root, qroot = env
    original = snapshot_tree(root)
    ops = [Operation("move", "top.txt", "B/top.txt"),
           Operation("remove", "B/b.txt")]
    plan = accepted_plan(*ops)
    stop = threading.Event()

    def progress(done, skipped):
        stop.set()

    result = run(root, qroot, plan, batch=1, stop=stop, progress=progress)
    assert result.done == [ops[0].id]
    assert plan.get(ops[1].id).status == "accepted"
    result2 = undo(result.journal_path)
    assert set(result2.done) == {ops[0].id}
    assert not result2.skipped
    assert snapshot_tree(root) == original


def test_undo_missing_journal_raises(env):
    root, qroot = env
    with pytest.raises(FileNotFoundError):
        undo(os.path.join(qroot, "nope", "journal.jsonl"))


# --------------------------------------------------------------------------- #
# undo safety (review A, fix F3)                                               #
# --------------------------------------------------------------------------- #

def test_undo_of_copy_never_deletes_even_if_original_exists(env):
    """Undo of a copy never deletes the copy: it is moved into
    <run>/undo/<relative path>, even when the original still exists."""
    root, qroot = env
    op = Operation("copy", "top.txt", "N/top2.txt")
    plan = accepted_plan(op)
    result = run(root, qroot, plan)
    assert result.done == [op.id] and not result.skipped
    run_dir = os.path.dirname(result.journal_path)
    copy_path = os.path.join(root, "N", "top2.txt")
    assert open(copy_path, "rb").read() == b"t"

    result2 = undo(result.journal_path)
    assert result2.done == [op.id] and not result.skipped
    # the copy left the tree but is kept in the run's undo folder
    assert not os.path.exists(copy_path)
    assert open(os.path.join(root, "top.txt"), "rb").read() == b"t"
    kept = os.path.join(run_dir, "undo", "N", "top2.txt")
    assert open(kept, "rb").read() == b"t"


def test_undo_of_copy_keeps_the_copy_when_the_original_is_gone(env):
    """Undo of a copy whose original is gone must not delete the copy
    either: it goes into the undo folder with its relative path."""
    root, qroot = env
    ops = [Operation("copy", "top.txt", "N/top2.txt"),
           Operation("remove", "top.txt")]
    plan = accepted_plan(*ops)
    result = run(root, qroot, plan)
    assert result.done == [op.id for op in ops] and not result.skipped
    run_dir = os.path.dirname(result.journal_path)

    result2 = undo(result.journal_path)
    assert result2.done and not result2.skipped
    # the original is restored from the bin ...
    assert open(os.path.join(root, "top.txt"), "rb").read() == b"t"
    # ... and the copy is kept in the undo folder, not deleted
    kept = os.path.join(run_dir, "undo", "N", "top2.txt")
    assert open(kept, "rb").read() == b"t"


def test_undo_of_copy_uses_a_collision_free_name(env):
    """When the plain undo location is occupied, the copy goes to a
    unique collision-free name; the occupant is never overwritten."""
    root, qroot = env
    ops = [Operation("copy", "top.txt", "N/top2.txt"),
           Operation("remove", "top.txt")]
    plan = accepted_plan(*ops)
    result = run(root, qroot, plan)
    assert result.done == [op.id for op in ops]
    run_dir = os.path.dirname(result.journal_path)
    blocked = os.path.join(run_dir, "undo", "N", "top2.txt")
    os.makedirs(os.path.dirname(blocked), exist_ok=True)
    with open(blocked, "wb") as fh:
        fh.write(b"other")

    result2 = undo(result.journal_path)
    assert result2.done and not result2.skipped
    assert open(blocked, "rb").read() == b"other"      # never overwritten
    kept = os.path.join(run_dir, "undo", "N", "top2__1.txt")
    assert open(kept, "rb").read() == b"t"


@pytest.mark.skipif(os.name != "nt",
                    reason="case-only rename semantics are Windows-specific")
def test_undo_of_case_only_rename_restores_the_old_spelling(env):
    """Undo of a case-only rename works on a case-insensitive folder:
    both spellings are the same entry, so the old spelling is restored
    without replacing anything."""
    root, qroot = env
    op = Operation("rename", "top.txt", "TOP.TXT")
    plan = accepted_plan(op)
    result = run(root, qroot, plan)
    assert result.done == [op.id] and not result.skipped
    assert "TOP.TXT" in os.listdir(root)

    result2 = undo(result.journal_path)
    assert result2.done == [op.id] and not result2.skipped
    assert open(os.path.join(root, "top.txt"), "rb").read() == b"t"
    assert [n for n in os.listdir(root) if n.casefold() == "top.txt"] \
        == ["top.txt"]


def test_undo_of_nested_mkdir_removes_created_parents(env):
    """Creating a nested folder records every created parent as its own
    step; undo removes them again (only while empty)."""
    root, qroot = env
    original = snapshot_tree(root)
    op = Operation("mkdir", "N/deep")
    plan = accepted_plan(op)
    result = run(root, qroot, plan)
    assert result.done == [op.id] and not result.skipped
    assert os.path.isdir(os.path.join(root, "N", "deep"))

    result2 = undo(result.journal_path)
    assert result2.done == [op.id] and not result2.skipped
    assert snapshot_tree(root) == original
    # neither of the folders the run created remains
    assert not os.path.exists(os.path.join(root, "N", "deep"))
    assert not os.path.exists(os.path.join(root, "N"))


def test_nested_rename_undo_restores_the_nested_path(env):
    """Undo of a nested rename (``folder/old.txt`` -> ``new.txt``)
    restores ``folder/old.txt``; a root-level ``new.txt`` is never
    touched.  Operation summary records carry the plan's root-level
    destination and must not be reversed as filesystem steps."""
    root, qroot = env
    os.makedirs(os.path.join(root, "folder"))
    with open(os.path.join(root, "folder", "old.txt"), "wb") as fh:
        fh.write(b"nested")
    with open(os.path.join(root, "new.txt"), "wb") as fh:
        fh.write(b"decoy")
    original = snapshot_tree(root)
    op = Operation("rename", "folder/old.txt", "new.txt")
    plan = accepted_plan(op)
    result = run(root, qroot, plan)
    assert result.done == [op.id] and not result.skipped
    assert open(os.path.join(root, "folder", "new.txt"), "rb").read() \
        == b"nested"

    result2 = undo(result.journal_path)
    assert result2.done == [op.id] and not result2.skipped
    assert open(os.path.join(root, "folder", "old.txt"), "rb").read() \
        == b"nested"
    # the root-level decoy was never touched
    assert open(os.path.join(root, "new.txt"), "rb").read() == b"decoy"
    assert snapshot_tree(root) == original


def test_undo_skips_when_the_moved_item_no_longer_matches(env):
    """Undo verifies the recorded identity (size, mtime_ns, and for
    files st_ino): when the item at the recorded location no longer
    matches, the step is skipped with a reason and nothing is moved."""
    root, qroot = env
    op = Operation("move", "top.txt", "N/top.txt")
    plan = accepted_plan(op)
    result = run(root, qroot, plan)
    assert result.done == [op.id] and not result.skipped
    # replace the moved file at its new location with different data
    replaced = os.path.join(root, "N", "top.txt")
    with open(replaced, "wb") as fh:
        fh.write(b"other data")

    result2 = undo(result.journal_path)
    assert result2.done == []
    # the move-back is refused (identity mismatch); because the file then
    # stays in N, the created parent folder is not empty and is kept too
    assert result2.skipped == [(op.id,
                                "the item at the recorded location no "
                                "longer matches the journal"),
                               (op.id, "the folder is not empty")]
    # nothing was moved back or overwritten
    assert open(replaced, "rb").read() == b"other data"
    assert not os.path.exists(os.path.join(root, "top.txt"))
    assert os.path.isdir(os.path.join(root, "N"))


def test_undo_tolerates_a_truncated_last_journal_line(env):
    """A truncated final journal line is reported and ignored; the
    completed steps before it are still reversed.  The second operation's
    step keeps its before line while its result line is truncated away:
    the bin rename had already happened, so undo recovers the item
    from the bin instead of leaving it stranded."""
    root, qroot = env
    ops = [Operation("move", "top.txt", "N/top.txt"),
           Operation("remove", "B/b.txt")]
    plan = accepted_plan(*ops)
    result = run(root, qroot, plan)
    assert result.done == [op.id for op in ops]
    run_dir = os.path.dirname(result.journal_path)
    raw = open(result.journal_path, "rb").read()
    lines = raw.split(b"\n")          # last element is b"" (trailing \n)
    # keep both operations' before lines, then a fragment of the second
    # operation's step result line without a terminating newline
    truncated = lines[0:-3] + [lines[-3][:20]]
    with open(result.journal_path, "wb") as fh:
        fh.write(b"\n".join(truncated))

    result2 = undo(result.journal_path)
    problems = [reason for op_id, reason in result2.skipped if not op_id]
    assert any(p.startswith("the journal ends with a truncated line")
               for p in problems)
    # both operations are reversed: the first from its complete record
    # pair, the second although its result line was lost
    assert set(result2.done) == {op.id for op in ops}
    assert not [op_id for op_id, _ in result2.skipped if op_id]
    assert open(os.path.join(root, "top.txt"), "rb").read() == b"t"
    # the recovered item is back at its original location ...
    assert open(os.path.join(root, "B", "b.txt"), "rb").read() == b"bbb"
    # ... and is no longer in the bin
    assert not os.path.exists(os.path.join(run_dir, "B", "b.txt"))


def test_undo_tolerates_a_broken_utf8_tail(env):
    """A final line with a broken UTF-8 tail is reported and ignored;
    the completed steps before it are still reversed."""
    root, qroot = env
    original = snapshot_tree(root)
    op = Operation("remove", "top.txt")
    plan = accepted_plan(op)
    result = run(root, qroot, plan)
    assert result.done == [op.id] and not result.skipped
    with open(result.journal_path, "ab") as fh:
        fh.write(b'{"record": "op", "op_id": "\xff\xfe')

    result2 = undo(result.journal_path)
    assert any("truncated" in reason
               for _, reason in result2.skipped)
    assert result2.done == [op.id]
    assert snapshot_tree(root) == original


def test_undo_rerun_recognises_already_restored_steps(env):
    """Running undo again after a successful undo is not an error: the
    already-restored steps are recognised and skipped, and each run
    appends its own records to undo.jsonl next to the journal."""
    root, qroot = env
    original = snapshot_tree(root)
    ops = [
        Operation("mkdir", "N"),
        Operation("copy", "top.txt", "N/top2.txt"),
        Operation("remove", "B/b.txt"),
    ]
    plan = accepted_plan(*ops)
    result = run(root, qroot, plan)
    assert result.done == [op.id for op in ops] and not result.skipped

    first = undo(result.journal_path)
    assert not first.skipped
    assert snapshot_tree(root) == original
    run_dir = os.path.dirname(result.journal_path)
    undo_journal = os.path.join(run_dir, "undo.jsonl")
    assert os.path.isfile(undo_journal)
    first_lines = [json.loads(line) for line in
                   open(undo_journal, encoding="utf-8") if line.strip()]
    assert first_lines
    assert all(line["record"] == "undo" and line["status"] == "done"
               for line in first_lines)

    second = undo(result.journal_path)
    # the re-run recognises the restored state instead of erroring
    assert set(second.done) == {op.id for op in ops}
    assert not second.skipped
    assert snapshot_tree(root) == original
    # the run's copy is still kept in the undo folder, not deleted again
    assert open(os.path.join(run_dir, "undo", "N", "top2.txt"), "rb").read() \
        == b"t"
    # the second run appended its (already) records to undo.jsonl
    second_lines = [json.loads(line) for line in
                    open(undo_journal, encoding="utf-8") if line.strip()]
    assert len(second_lines) > len(first_lines)
    appended = second_lines[len(first_lines):]
    assert all(line["record"] == "undo" and line["status"] == "already"
               for line in appended)


# --------------------------------------------------------------------------- #
# stop between batches                                                         #
# --------------------------------------------------------------------------- #

def test_stop_between_batches_stops_the_run(env):
    root, qroot = env
    ops = [Operation("move", f"m{n}", f"M/m{n}") for n in range(6)]
    for n in range(6):
        with open(os.path.join(root, f"m{n}"), "wb") as fh:
            fh.write(bytes([n]))
    plan = accepted_plan(*ops)
    before = snapshot_tree(root)
    stop = threading.Event()
    calls = []

    def progress(done, skipped):
        calls.append((done, skipped))
        if done >= 2:
            stop.set()

    result = run(root, qroot, plan, batch=2, stop=stop, progress=progress)
    assert result.done == [op.id for op in ops[:2]]
    assert calls == [(2, 0)]
    after = snapshot_tree(root)
    assert after["M/m0"] == (False, b"\x00")
    assert after["M/m1"] == (False, b"\x01")
    for n in range(2, 6):
        assert after[f"m{n}"] == (False, bytes([n]))
        assert f"M/m{n}" not in after
    assert plan.get(ops[0].id).status == "done"
    assert plan.get(ops[1].id).status == "done"
    assert plan.get(ops[2].id).status == "accepted"


def test_pre_set_stop_runs_nothing(env):
    root, qroot = env
    plan = accepted_plan(Operation("remove", "top.txt"))
    stop = threading.Event()
    stop.set()
    before = snapshot_tree(root)
    result = run(root, qroot, plan, stop=stop)
    assert result.done == [] and result.skipped == []
    assert snapshot_tree(root) == before
    # an empty run still opens its journal, bins nothing
    run_dirs = os.listdir(qroot)
    assert len(run_dirs) == 1
    run_dir = os.path.join(qroot, run_dirs[0])
    assert os.listdir(run_dir) == ["journal.jsonl"]
    assert open(os.path.join(run_dir, "journal.jsonl"),
                encoding="utf-8").read() == ""


# --------------------------------------------------------------------------- #
# umlauts and double spaces                                                    #
# --------------------------------------------------------------------------- #

def test_umlauts_and_double_spaces_round_trip(env):
    root, qroot = env
    ops = [
        Operation("mkdir", "Archiv"),
        Operation("move", "Übung  Daten", "Archiv/Übung  Daten"),
        Operation("rename", "top.txt", "To p  Datei.txt"),
        Operation("remove", "Archiv/Übung  Daten/ältere  datei.txt"),
    ]
    plan = accepted_plan(*ops)
    original = snapshot_tree(root)
    result = run(root, qroot, plan)
    assert result.done == [op.id for op in ops] and not result.skipped
    after = snapshot_tree(root)
    # the moved folder is under the new parent; its file was binned
    assert after["Archiv/Übung  Daten"] == (True, None)
    assert "Archiv/Übung  Daten/ältere  datei.txt" not in after
    assert after["To p  Datei.txt"] == (False, b"t")
    assert "top.txt" not in after

    # the bin kept the item with its relative path and its name
    run_dir = os.path.dirname(result.journal_path)
    binned = os.path.join(run_dir, "Archiv", "Übung  Daten",
                               "ältere  datei.txt")
    assert open(binned, "rb").read() == b"uum"

    result2 = undo(result.journal_path)
    assert result2.done and not result2.skipped
    assert snapshot_tree(root) == original
    # the item is back on the tree and gone from the bin
    assert open(os.path.join(root, "Übung  Daten", "ältere  datei.txt"),
                "rb").read() == b"uum"
    assert not os.path.exists(binned)
    # the journal stored the non-ASCII names as real UTF-8 text
    raw = open(result.journal_path, encoding="utf-8").read()
    assert "Übung  Daten" in raw
    assert "ältere  datei.txt" in raw


def test_umlaut_collision_in_bin(env):
    root, qroot = env
    with open(os.path.join(root, "Fächer.txt"), "wb") as fh:
        fh.write(b"1")
    ops = [
        Operation("remove", "Fächer.txt"),
    ]
    plan = accepted_plan(*ops)
    result = run(root, qroot, plan)
    assert result.done == [ops[0].id]
    run_dir = os.path.dirname(result.journal_path)
    assert open(os.path.join(run_dir, "Fächer.txt"), "rb").read() == b"1"


# --------------------------------------------------------------------------- #
# forward-run safety (review A, fix F2)                                       #
# --------------------------------------------------------------------------- #

def test_move_rechecks_target_before_the_move(env, monkeypatch):
    """A move must never overwrite a target that appeared after the
    operation was planned (no-replace: re-check, then os.rename)."""
    root, qroot = env
    real_apply_step = execute_module._apply_step
    state = {"poisoned": False}

    def poisoned_step(kind, src, dst):
        if kind == "move" and not state["poisoned"]:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, "wb") as fh:
                fh.write(b"late")
            state["poisoned"] = True
        return real_apply_step(kind, src, dst)

    monkeypatch.setattr(execute_module, "_apply_step", poisoned_step)
    op = Operation("move", "top.txt", "N/top.txt")
    plan = accepted_plan(op)
    result = run(root, qroot, plan)
    assert result.done == []
    assert result.skipped == [(op.id, "target already exists")]
    # the late target is intact and the source was not moved
    with open(os.path.join(root, "N", "top.txt"), "rb") as fh:
        assert fh.read() == b"late"
    assert os.path.isfile(os.path.join(root, "top.txt"))


def test_merge_rechecks_child_moves_before_the_move(env, monkeypatch):
    """Every merge child move is re-checked at application time: a child
    target that appears after planning must not be overwritten, and the
    merge stops before it touches anything further."""
    root, qroot = env
    real_apply_step = execute_module._apply_step
    state = {"poisoned": False}

    def poisoned_step(kind, src, dst):
        if (kind == "move" and not state["poisoned"]
                and dst.endswith(os.path.join("Y", "only.txt"))):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, "wb") as fh:
                fh.write(b"late")
            state["poisoned"] = True
        return real_apply_step(kind, src, dst)

    monkeypatch.setattr(execute_module, "_apply_step", poisoned_step)
    op = Operation("merge_folder", "X", "Y")
    plan = accepted_plan(op)
    result = run(root, qroot, plan)
    assert result.done == []
    assert result.skipped == [(op.id, "target already exists")]
    # the late target is intact and no child was moved into Y
    with open(os.path.join(root, "Y", "only.txt"), "rb") as fh:
        assert fh.read() == b"late"
    assert open(os.path.join(root, "X", "only.txt"), "rb").read() == b"o"
    assert open(os.path.join(root, "X", "same", "x1.txt"), "rb").read() == b"1"


@pytest.mark.skipif(os.name != "nt",
                    reason="case-only rename semantics are Windows-specific")
def test_case_only_rename_is_refused_for_distinct_entries(tmp_path, monkeypatch):
    """A case-only rename is only allowed when both spellings resolve to
    the same entry; distinct entries must be skipped, not replaced."""
    root = tmp_path / "r"
    root.mkdir()
    (root / "a.txt").write_bytes(b"1")
    monkeypatch.setattr(execute_module, "_same_entry", lambda a, b: False)
    reason = execute_module._move_no_replace(str(root / "a.txt"),
                                             str(root / "A.TXT"))
    assert reason == "target already exists"
    assert (root / "a.txt").read_bytes() == b"1"
    assert os.listdir(root) == ["a.txt"]  # nothing moved or created


def test_bin_inside_scan_root_is_refused(env):
    """A bin root at or inside the scan root is refused before
    anything is created, with a refusal reason and no exception."""
    root, qroot = env
    inner = os.path.join(root, "bin")
    ops = [Operation("remove", "top.txt"), Operation("move", "A", "N/A")]
    plan = accepted_plan(*ops)
    before = snapshot_tree(root)
    result = execute(root, plan, bin_root=inner)
    assert result.done == []
    assert [reason for _, reason in result.skipped] == [
        "bin is inside the scanned folder",
        "bin is inside the scanned folder",
    ]
    # the refusal happens before anything is created
    assert snapshot_tree(root) == before
    assert not os.path.exists(result.journal_path)
    assert all(plan.get(op.id).status == "accepted" for op in ops)


def test_bin_equal_to_scan_root_is_refused(env):
    root, qroot = env
    op = Operation("remove", "top.txt")
    plan = accepted_plan(op)
    result = execute(root, plan, bin_root=root)
    assert result.done == []
    assert result.skipped == [(op.id, "bin is inside the scanned folder")]
    assert not os.path.exists(result.journal_path)


def test_volume_root_bin_folder_inside_the_root_is_accepted(env):
    """A volume root has no parent folder on its volume, so its bin
    is the top-level .duplitree-bin folder inside the scan root:
    the executor accepts exactly that folder (case-insensitively), the
    removal and its undo work, and anything deeper inside it is still
    refused as an in-tree bin."""
    root, qroot = env
    inner = os.path.join(root, ".duplitree-bin")
    op = Operation("remove", "top.txt")
    plan = accepted_plan(op)
    result = execute(root, plan, bin_root=inner, dry_run=False)
    assert result.done == [op.id] and not result.skipped
    run_dir = os.path.dirname(result.journal_path)
    assert os.path.normcase(os.path.dirname(run_dir)) == os.path.normcase(inner)
    binned = os.path.join(run_dir, "top.txt")
    assert open(binned, "rb").read() == b"t"
    assert not os.path.exists(os.path.join(root, "top.txt"))
    # undo restores the item from the in-tree bin
    undone = undo(result.journal_path)
    assert undone.done == [op.id] and not undone.skipped
    assert open(os.path.join(root, "top.txt"), "rb").read() == b"t"
    assert not os.path.exists(binned)
    # on a case-insensitive filesystem the spelling names the same folder
    if os.name == "nt":
        op2 = Operation("remove", "A/a.txt")
        plan2 = accepted_plan(op2)
        spelling = root + os.sep + ".DUPLITREE-BIN"
        result2 = execute(root, plan2, bin_root=spelling, dry_run=False)
        assert result2.done == [op2.id] and not result2.skipped
    # a deeper folder below the allowed one is still inside the tree
    deep = os.path.join(inner, "sub")
    plan3 = accepted_plan(Operation("remove", "B/b.txt"))
    result3 = execute(root, plan3, bin_root=deep, dry_run=False)
    assert result3.done == []
    assert [reason for _, reason in result3.skipped] == [
        "bin is inside the scanned folder"]
    assert not os.path.exists(result3.journal_path)


@pytest.mark.skipif(os.name != "nt",
                    reason="drive-letter volumes are Windows-specific")
def test_bin_on_other_volume_is_refused(env):
    """A bin on another volume is refused up front; same-volume
    renames cannot reach it.  Z: is not a drive on this machine, so the
    old code crashed on the journal open instead of refusing."""
    root, qroot = env
    other = "Z:" + qroot[len(os.path.splitdrive(qroot)[0]):]
    ops = [Operation("remove", "top.txt"), Operation("remove", "A/a.txt")]
    plan = accepted_plan(*ops)
    result = execute(root, plan, bin_root=other)
    assert result.done == []
    assert [reason for _, reason in result.skipped] == [
        "bin is on another drive",
        "bin is on another drive",
    ]
    assert not os.path.exists(result.journal_path)


def test_malformed_plan_paths_are_skipped_and_the_run_continues(env):
    """Malformed plan paths (NUL, drive-qualified) skip their operation
    with a reason; the run continues with the remaining operations."""
    root, qroot = env
    ops = [
        Operation("mkdir", "bad\0folder"),
        Operation("move", "C:/elsewhere/file.txt", "N/file.txt"),
        Operation("remove", "top.txt"),   # a valid op still runs
    ]
    plan = accepted_plan(*ops)
    result = run(root, qroot, plan)
    assert result.done == [ops[2].id]
    reasons = {op_id: reason for op_id, reason in result.skipped}
    assert reasons[ops[0].id] == "path contains a NUL byte"
    assert reasons[ops[1].id] == "path is drive-qualified"
    after = snapshot_tree(root)
    assert "top.txt" not in after                      # binned
    assert "bad\0folder" not in after and "N" not in after


def test_roots_and_parent_segments_are_rejected():
    """The plan path guards reject rooted paths and ``..`` segments,
    which could otherwise escape the tree root."""
    assert execute_module._invalid_rel_path("/absolute") == "path is rooted"
    assert execute_module._invalid_rel_path(r"\absolute") == "path is rooted"
    assert execute_module._invalid_rel_path("..") == "path leaves the tree"
    assert execute_module._invalid_rel_path("a/../b") == "path leaves the tree"
    assert execute_module._invalid_rel_path("a\0b") == "path contains a NUL byte"
    assert execute_module._invalid_rel_path("C:/x") == "path is drive-qualified"
    assert execute_module._invalid_rel_path("Übung  Daten/x.txt") is None


def _make_junction(link: str, target: str) -> None:
    """Create a directory junction ``link`` pointing at ``target``."""
    result = subprocess.run(["cmd", "/c", "mklink", "/J", link, target],
                            capture_output=True)
    assert result.returncode == 0, "mklink /J failed"


@pytest.mark.skipif(os.name != "nt",
                    reason="junctions are Windows-specific")
def test_move_through_junction_outside_root_is_skipped(env, tmp_path):
    """A source or target that resolves (through an existing junction)
    outside the scan root is skipped, never moved to or from."""
    root, qroot = env
    outside = tmp_path / "outside"
    (outside / "data").mkdir(parents=True)
    (outside / "data" / "inner.txt").write_bytes(b"in")
    link = os.path.join(root, "link")
    _make_junction(link, str(outside / "data"))

    ops = [
        Operation("move", "link/inner.txt", "B/inner.txt"),  # src outside
        Operation("move", "top.txt", "link/out.txt"),        # dst outside
    ]
    plan = accepted_plan(*ops)
    # taken after the junction exists: the link entry itself is part of
    # the tree, nothing below it is walked (os.walk does not follow links)
    before = snapshot_tree(root)
    try:
        result = run(root, qroot, plan)
        assert result.done == []
        reasons = {op_id: reason for op_id, reason in result.skipped}
        assert reasons[ops[0].id] == "source resolves outside the scan root"
        assert reasons[ops[1].id] == "target resolves outside the scan root"
        # neither the foreign tree nor the scanned root changed
        assert (outside / "data" / "inner.txt").read_bytes() == b"in"
        assert not (outside / "data" / "out.txt").exists()
        assert os.path.isfile(os.path.join(root, "top.txt"))
        assert snapshot_tree(root) == before
    finally:
        # remove the junction so pytest's tmp_path cleanup cannot
        # recurse through it into the foreign tree
        os.rmdir(link)


def test_operation_exception_is_caught_and_the_run_continues(env, monkeypatch):
    """An unexpected exception inside one operation (OSError, ValueError,
    TypeError) skips that operation with the error text; the run
    continues with the following operations."""
    root, qroot = env
    real_steps = execute_module._Steps

    def flaky_steps(op, root_, bin_):
        # let only the second operation explode during planning
        if op.src == "A/a.txt":
            raise ValueError("broken plan data")
        return real_steps(op, root_, bin_)

    monkeypatch.setattr(execute_module, "_Steps", flaky_steps)
    ops = [
        Operation("remove", "top.txt"),
        Operation("remove", "A/a.txt"),      # planning explodes here
        Operation("remove", "B/b.txt"),      # still runs afterwards
    ]
    plan = accepted_plan(*ops)
    result = run(root, qroot, plan)
    assert result.done == [ops[0].id, ops[2].id]
    assert result.skipped == [(ops[1].id, "broken plan data")]
    # the first and third removal were binned
    run_dir = os.path.dirname(result.journal_path)
    assert open(os.path.join(run_dir, "top.txt"), "rb").read() == b"t"
    assert open(os.path.join(run_dir, "B", "b.txt"), "rb").read() == b"bbb"


def test_journal_write_failure_stops_the_run_cleanly(env, monkeypatch):
    """When the journal can no longer be written, the run stops before
    any further filesystem change and returns the result so far."""
    root, qroot = env

    class _BrokenHandle:
        """A journal handle whose write raises after the first 3 writes:
        operation one writes its step-before, step-after and op-result
        line, the next write (operation two's step-before line) fails."""

        def __init__(self, real):
            self._real = real
            self._remaining = 3

        def write(self, text):
            if self._remaining <= 0:
                raise OSError("disk full")
            self._remaining -= 1
            return self._real.write(text)

        def flush(self):
            self._real.flush()

        def close(self):
            self._real.close()

    real_open = execute_module._Journal.open

    def failing_open(self):
        real_open(self)
        if self._fh is not None:
            self._fh = _BrokenHandle(self._fh)

    monkeypatch.setattr(execute_module._Journal, "open", failing_open)
    ops = [
        Operation("remove", "top.txt"),
        Operation("remove", "A/a.txt"),
        Operation("remove", "B/b.txt"),
    ]
    plan = accepted_plan(*ops)
    before = snapshot_tree(root)
    result = run(root, qroot, plan)
    # the first operation completed before the journal broke; the second
    # one is reported as skipped because its step could not be journaled
    assert result.done == [ops[0].id]
    assert result.skipped == [(ops[1].id, "journal write failed")]
    # no operation after the journal failure was touched
    assert os.path.isfile(os.path.join(root, "A", "a.txt"))
    assert os.path.isfile(os.path.join(root, "B", "b.txt"))
    changed = snapshot_tree(root)
    assert set(changed) - set(before) == set()
    assert set(before) - set(changed) == {"top.txt"}


def test_journal_write_failure_mid_operation_stops_remaining_steps(env,
                                                                   monkeypatch):
    """A journal write failure in the middle of a multi-step operation
    stops it after the last journaled step: the remaining steps (the
    move itself) are not applied unjournaled, the operation is reported
    as skipped and the run stops before the next operation."""
    root, qroot = env

    class _BrokenHandle:
        """Journal handle whose write raises after the first 2 writes:
        the before line and the first step's after line succeed, the
        third write (the second step's after line) fails."""

        def __init__(self, real):
            self._real = real
            self._remaining = 2

        def write(self, text):
            if self._remaining <= 0:
                raise OSError("disk full")
            self._remaining -= 1
            return self._real.write(text)

        def flush(self):
            self._real.flush()

        def close(self):
            self._real.close()

    real_open = execute_module._Journal.open

    def failing_open(self):
        real_open(self)
        if self._fh is not None:
            self._fh = _BrokenHandle(self._fh)

    monkeypatch.setattr(execute_module._Journal, "open", failing_open)
    ops = [
        Operation("move", "top.txt", "N/deep/top.txt"),  # multi-step op
        Operation("remove", "B/b.txt"),                  # must not run
    ]
    plan = accepted_plan(*ops)
    result = run(root, qroot, plan)
    # the operation is reported as skipped, not as done
    assert result.done == []
    assert result.skipped == [(ops[0].id, "journal write failed")]
    # no further mutation after the journal failure: the move (third
    # step) was never applied
    assert os.path.isfile(os.path.join(root, "top.txt"))
    assert not os.path.exists(os.path.join(root, "N", "deep", "top.txt"))
    # the run stopped before the next operation
    assert os.path.isfile(os.path.join(root, "B", "b.txt"))
    # the journal holds exactly what was journaled: the before line and
    # the first step's after line
    lines = [json.loads(raw) for raw in
             open(result.journal_path, encoding="utf-8") if raw.strip()]
    assert [l["phase"] for l in lines] == ["before", "after"]
    assert all(l["status"] in ("running", "done") for l in lines)


def test_failed_tree_copy_leaves_partial_folder_and_free_target(env,
                                                                monkeypatch):
    """A tree copy that fails partway is staged in a sibling partial
    folder: the target stays free, the partial folder is kept (never
    deleted) and its path is reported in the skip reason."""
    root, qroot = env
    real_copytree = execute_module.shutil.copytree

    def failing_copytree(src, dst, **kwargs):
        os.makedirs(dst, exist_ok=True)
        with open(os.path.join(dst, os.path.basename(src) + ".part"), "wb") as fh:
            fh.write(b"partial")
        raise OSError("simulated copy failure")

    monkeypatch.setattr(execute_module.shutil, "copytree", failing_copytree)
    op = Operation("copy", "A", "Z")
    plan = accepted_plan(op)
    result = run(root, qroot, plan)
    assert result.done == []
    assert len(result.skipped) == 1
    reason = result.skipped[0][1]
    assert "simulated copy failure" in reason
    partial = [name for name in os.listdir(root)
               if name.startswith("Z.duplitree-partial-")]
    assert len(partial) == 1
    assert os.path.join(root, partial[0]) in reason
    # the partial folder is kept on disk
    assert open(os.path.join(root, partial[0], "A.part"), "rb").read() \
        == b"partial"
    # the target is free and the source is intact
    assert not os.path.exists(os.path.join(root, "Z"))
    assert open(os.path.join(root, "A", "a.txt"), "rb").read() == b"aaaa"


def test_failed_tree_copy_publishes_only_after_success(env, monkeypatch):
    """A successful staged copy ends with a rename of the partial folder
    to the target; no partial folder is left behind."""
    root, qroot = env
    real_copytree = execute_module.shutil.copytree
    staged = []

    def observing_copytree(src, dst, *args, **kwargs):
        # record the top-level stage, then restore the real copytree so
        # the recursive directory copies inside shutil stay unpatched
        staged.append(dst)
        execute_module.shutil.copytree = real_copytree
        return real_copytree(src, dst, *args, **kwargs)

    monkeypatch.setattr(execute_module.shutil, "copytree", observing_copytree)
    op = Operation("copy", "A", "Z")
    plan = accepted_plan(op)
    result = run(root, qroot, plan)
    assert result.done == [op.id] and not result.skipped
    assert len(staged) == 1
    assert staged[0].startswith(os.path.join(root, "Z.duplitree-partial-"))
    after = snapshot_tree(root)
    assert after["Z/a.txt"] == (False, b"aaaa")
    assert not any(name.startswith("Z.duplitree-partial-")
                   for name in os.listdir(root))


# --------------------------------------------------------------------------- #
# duplicate verification must never leave zero live copies                    #
# --------------------------------------------------------------------------- #

def test_verify_dupes_refuses_a_self_keeper(env):
    """A kept file that is the removed file itself would leave no live
    copy once binned: the removal is refused and nothing is
    moved."""
    root, qroot = env
    for name in ("a.txt", "b.txt"):
        with open(os.path.join(root, name), "wb") as fh:
            fh.write(b"same content")
    op = Operation("remove", "b.txt", stage="dupes", source="rule")
    plan = accepted_plan(op)
    result = run(root, qroot, plan, verify_dupes={op.id: "b.txt"})
    assert result.done == []
    assert result.skipped == [(op.id,
                               "the kept file is the removed file itself")]
    # both copies stay in the tree, nothing was binned
    assert open(os.path.join(root, "a.txt"), "rb").read() == b"same content"
    assert open(os.path.join(root, "b.txt"), "rb").read() == b"same content"
    run_dirs = os.listdir(qroot)
    assert len(run_dirs) == 1
    assert os.listdir(os.path.join(qroot, run_dirs[0])) == ["journal.jsonl"]


def test_verify_dupes_refuses_a_rule_removal_without_a_keeper(env):
    """A rule-generated dupe removal (``stage="dupes"``) without an entry
    in ``verify_dupes`` could only trust stale scan data, so it is
    refused; a manual removal without a keeper entry keeps the old
    behaviour (it is binned without a byte comparison)."""
    root, qroot = env
    for name in ("a.txt", "b.txt"):
        with open(os.path.join(root, name), "wb") as fh:
            fh.write(b"same content")
    rule_op = Operation("remove", "b.txt", stage="dupes", source="rule")
    plan = accepted_plan(rule_op)
    result = run(root, qroot, plan, verify_dupes={})
    assert result.done == []
    assert result.skipped == [(rule_op.id, "no kept file to verify against")]
    assert open(os.path.join(root, "b.txt"), "rb").read() == b"same content"
    # a manual removal without a keeper entry is still binned
    manual_op = Operation("remove", "a.txt")
    plan2 = accepted_plan(manual_op)
    result2 = run(root, qroot, plan2, verify_dupes={})
    assert result2.done == [manual_op.id] and not result2.skipped
    assert not os.path.exists(os.path.join(root, "a.txt"))
    assert open(os.path.join(root, "b.txt"), "rb").read() == b"same content"
    run_dir = os.path.dirname(result2.journal_path)
    assert open(os.path.join(run_dir, "a.txt"), "rb").read() \
        == b"same content"


def test_verify_dupes_refuses_a_keeper_removed_by_the_same_run(env):
    """An accepted operation that removes the kept file of an earlier
    dupe removal would leave no live copy if both ran: the earlier
    removal is refused, the later one runs against a keeper that this
    run keeps, and the bytes of every copy survive the run plus undo."""
    root, qroot = env
    content = b"same content"
    for name in ("k1.txt", "k2.txt", "k3.txt"):
        with open(os.path.join(root, name), "wb") as fh:
            fh.write(content)
    ops = [
        Operation("remove", "k2.txt", stage="dupes", source="rule"),
        Operation("remove", "k1.txt", stage="manual", source="user"),
    ]
    plan = accepted_plan(*ops)
    result = run(root, qroot, plan, verify_dupes={ops[0].id: "k1.txt",
                                                  ops[1].id: "k3.txt"})
    # op one's keeper is removed by op two of the same run ...
    assert result.skipped == [(ops[0].id,
                               "the kept file is removed by the same run")]
    # ... so only the removal of k1 (keeper k3, not touched by the run)
    # runs
    assert result.done == [ops[1].id]
    # never zero live copies: k2 and k3 stay in the tree, k1 is binned
    assert open(os.path.join(root, "k2.txt"), "rb").read() == content
    assert open(os.path.join(root, "k3.txt"), "rb").read() == content
    assert not os.path.exists(os.path.join(root, "k1.txt"))
    run_dir = os.path.dirname(result.journal_path)
    assert open(os.path.join(run_dir, "k1.txt"), "rb").read() == content
    # undo restores k1, so all three byte sets are back
    result2 = undo(result.journal_path)
    assert result2.done == [ops[1].id] and not result2.skipped
    assert open(os.path.join(root, "k1.txt"), "rb").read() == content
    assert open(os.path.join(root, "k2.txt"), "rb").read() == content
    assert open(os.path.join(root, "k3.txt"), "rb").read() == content


# --------------------------------------------------------------------------- #
# undo recovery of a lost step result line                                     #
# --------------------------------------------------------------------------- #

def test_undo_recovers_a_step_whose_result_write_failed(env, monkeypatch):
    """When the journal result line is lost right after a successful
    bin rename, undo still finds the payload in the bin
    and restores it; a retry recognises the restored state and never
    displaces the item again."""
    root, qroot = env
    op = Operation("remove", "B/b.txt")
    plan = accepted_plan(op)
    real_line = execute_module._Journal.line

    def failing_line(self, record, op_id, kind, src, dst, phase, status,
                     extra=None):
        if (record == execute_module._RECORD_STEP
                and kind == "bin" and phase == "after"
                and status == "done"):
            # the bin rename has already happened; the result line
            # is lost and the journal cannot be written any more
            self.failed = True
            if self._fh is not None:
                self._fh.close()
                self._fh = None
            return
        real_line(self, record, op_id, kind, src, dst, phase, status, extra)

    monkeypatch.setattr(execute_module._Journal, "line", failing_line)
    result = run(root, qroot, plan)
    # the rename ran, but its result could not be journaled: the op is
    # reported as skipped and the run stops
    assert result.done == []
    assert result.skipped == [(op.id, "journal write failed")]
    run_dir = os.path.dirname(result.journal_path)
    assert open(os.path.join(run_dir, "B", "b.txt"), "rb").read() == b"bbb"
    assert not os.path.exists(os.path.join(root, "B", "b.txt"))
    # the journal holds exactly the flushed before line
    lines = [json.loads(line) for line in
             open(result.journal_path, encoding="utf-8") if line.strip()]
    assert [line["phase"] for line in lines] == ["before"]
    assert all(line["status"] == "running" for line in lines)

    # undo recovers the payload from the bin
    result2 = undo(result.journal_path)
    assert result2.done == [op.id] and not result2.skipped
    assert open(os.path.join(root, "B", "b.txt"), "rb").read() == b"bbb"
    assert not os.path.exists(os.path.join(run_dir, "B", "b.txt"))

    # a retry finds the item back at the original location and does not
    # move it again
    result3 = undo(result.journal_path)
    assert result3.done == [op.id] and not result3.skipped
    assert open(os.path.join(root, "B", "b.txt"), "rb").read() == b"bbb"
    assert not os.path.exists(os.path.join(run_dir, "B", "b.txt"))


def test_undo_recognises_a_step_that_never_moved(env, monkeypatch):
    """When a step's before line was journaled, its filesystem change
    never happened, and its result line was lost, undo recognises the
    item at its original location, leaves it there, and a retry does
    not move it either."""
    root, qroot = env
    ops = [Operation("remove", "B/b.txt"),
           Operation("remove", "top.txt")]
    plan = accepted_plan(*ops)
    real_apply = execute_module._apply_step
    real_line = execute_module._Journal.line
    calls = {"n": 0}

    def half_broken(kind, src, dst):
        calls["n"] += 1
        if calls["n"] == 2:
            # the second bin rename never runs
            return True, None
        return real_apply(kind, src, dst)

    def failing_line(self, record, op_id, kind, src, dst, phase, status,
                     extra=None):
        if (record == execute_module._RECORD_STEP
                and kind == "bin" and phase == "after"
                and status == "done" and calls["n"] >= 2):
            # operation two's before line was journaled, but its result
            # line is lost
            self.failed = True
            if self._fh is not None:
                self._fh.close()
                self._fh = None
            return
        real_line(self, record, op_id, kind, src, dst, phase, status, extra)

    monkeypatch.setattr(execute_module, "_apply_step", half_broken)
    monkeypatch.setattr(execute_module._Journal, "line", failing_line)
    result = run(root, qroot, plan)
    assert result.done == [ops[0].id]
    assert result.skipped == [(ops[1].id, "journal write failed")]
    # the second operation never moved its file: it is still in the tree
    assert open(os.path.join(root, "top.txt"), "rb").read() == b"t"
    # the journal holds operation two's before line without a result
    lines = [json.loads(line) for line in
             open(result.journal_path, encoding="utf-8") if line.strip()]
    assert [line["phase"] for line in lines] == \
        ["before", "after", "after", "before"]

    result2 = undo(result.journal_path)
    # the completed removal is reversed; the never-applied step is
    # recognised by its item still at the original location
    assert set(result2.done) == {op.id for op in ops}
    assert not result2.skipped
    assert open(os.path.join(root, "B", "b.txt"), "rb").read() == b"bbb"
    assert open(os.path.join(root, "top.txt"), "rb").read() == b"t"

    # a retry finds the same state and moves nothing again
    result3 = undo(result.journal_path)
    assert set(result3.done) == {op.id for op in ops}
    assert not result3.skipped
    assert open(os.path.join(root, "top.txt"), "rb").read() == b"t"


# --------------------------------------------------------------------------- #
# undo through a redirected parent (junction)                                  #
# --------------------------------------------------------------------------- #

@pytest.mark.skipif(os.name != "nt",
                    reason="junctions are Windows-specific")
def test_undo_refuses_a_parent_replaced_by_a_junction(env, tmp_path):
    """After a run, the parent folder of a binned item is replaced
    with a junction to a sibling folder: undo refuses the step that
    would write through the redirection, the external tree and the
    binned payload keep their bytes, and the steps of the run that
    do not touch the redirected folder are still undone."""
    root, qroot = env
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    (sandbox / "sentinel.txt").write_bytes(b"sentinel")
    ops = [Operation("remove", "B/b.txt"),
           Operation("move", "A", "N/A")]
    plan = accepted_plan(*ops)
    result = run(root, qroot, plan)
    assert result.done == [op.id for op in ops] and not result.skipped

    # replace the original parent folder with a junction to the sandbox
    os.rmdir(os.path.join(root, "B"))
    link = os.path.join(root, "B")
    proc = subprocess.run(["cmd", "/c", "mklink", "/J", link,
                           str(sandbox)], capture_output=True)
    if proc.returncode != 0 or not os.path.isdir(link):
        os.makedirs(link, exist_ok=True)
        pytest.skip("junctions are not available on this system")
    try:
        result2 = undo(result.journal_path)
        # the step redirected outside the tree is refused ...
        assert (ops[0].id, "the recorded location now resolves outside "
                           "the scan root") in result2.skipped
        # ... while the step that stays inside the tree is still undone
        assert result2.done == [ops[1].id]
        # the external tree was never written to
        assert (sandbox / "sentinel.txt").read_bytes() == b"sentinel"
        assert sorted(os.listdir(sandbox)) == ["sentinel.txt"]
        # the binned payload kept its bytes
        run_dir = os.path.dirname(result.journal_path)
        assert open(os.path.join(run_dir, "B", "b.txt"), "rb").read() \
            == b"bbb"
        # the folder move was reversed
        assert open(os.path.join(root, "A", "a.txt"), "rb").read() == b"aaaa"
        assert open(os.path.join(root, "A", "sub", "s.txt"), "rb").read() \
            == b"ss"
        assert not os.path.exists(os.path.join(root, "N"))
    finally:
        # remove the junction so pytest's tmp_path cleanup cannot
        # recurse through it into the sandbox
        os.rmdir(link)


# --------------------------------------------------------------------------- #
# undo refuses to replace or overwrite what changed in the meantime            #
# --------------------------------------------------------------------------- #

def test_undo_refuses_when_the_original_name_was_recreated(env):
    """When the original name was recreated with different bytes before
    undo, restoring the binned item would overwrite the new file:
    the step is refused and both byte sets are kept."""
    root, qroot = env
    op = Operation("remove", "B/b.txt")
    plan = accepted_plan(op)
    result = run(root, qroot, plan)
    assert result.done == [op.id] and not result.skipped
    # recreate the original name with different bytes
    with open(os.path.join(root, "B", "b.txt"), "wb") as fh:
        fh.write(b"new data")
    result2 = undo(result.journal_path)
    assert result2.done == []
    assert result2.skipped == [(op.id,
                                "the original location is occupied by a "
                                "different item")]
    # neither byte set was touched
    assert open(os.path.join(root, "B", "b.txt"), "rb").read() == b"new data"
    run_dir = os.path.dirname(result.journal_path)
    assert open(os.path.join(run_dir, "B", "b.txt"), "rb").read() == b"bbb"


def test_undo_refuses_to_empty_a_folder_that_got_a_new_file(env):
    """Undo only removes a folder the run created while it is empty: a
    file added to it in the meantime is preserved together with the
    folder."""
    root, qroot = env
    op = Operation("mkdir", "N")
    plan = accepted_plan(op)
    result = run(root, qroot, plan)
    assert result.done == [op.id] and not result.skipped
    # a new file appears in the created folder before undo
    with open(os.path.join(root, "N", "extra.txt"), "wb") as fh:
        fh.write(b"extra")
    result2 = undo(result.journal_path)
    assert result2.done == []
    assert result2.skipped == [(op.id, "the folder is not empty")]
    # the folder and its new file are kept
    assert os.path.isdir(os.path.join(root, "N"))
    assert open(os.path.join(root, "N", "extra.txt"), "rb").read() == b"extra"


def test_undo_refuses_a_replaced_copy_destination(env):
    """When the file a run copied was replaced in the meantime, undo
    would move the wrong item into the undo folder: the step is refused
    and both the replacement and the original keep their bytes."""
    root, qroot = env
    op = Operation("copy", "top.txt", "N/top2.txt")
    plan = accepted_plan(op)
    result = run(root, qroot, plan)
    assert result.done == [op.id] and not result.skipped
    # replace the copy at its destination with different bytes
    with open(os.path.join(root, "N", "top2.txt"), "wb") as fh:
        fh.write(b"other")
    result2 = undo(result.journal_path)
    assert result2.done == []
    assert result2.skipped == [
        (op.id, "the item at the recorded location no longer matches the "
                "journal"),
        (op.id, "the folder is not empty"),
    ]
    # the replacement is preserved at the destination ...
    assert open(os.path.join(root, "N", "top2.txt"), "rb").read() == b"other"
    # ... and the original kept its bytes
    assert open(os.path.join(root, "top.txt"), "rb").read() == b"t"


# --------------------------------------------------------------------------- #
# long paths (over the 260 character limit)                                    #
# --------------------------------------------------------------------------- #

def test_long_path_with_umlauts_and_double_spaces_round_trips(tmp_path):
    """A real path longer than 260 characters, full of umlauts and double
    spaces, survives an execute move plus undo with the exact spelling
    and the exact bytes.  Windows needs the extended-length prefix for
    the test's own access to such paths; the executor adds it on its
    own, so the run goes through the public API with a plain path."""
    root = tmp_path / "root"
    root.mkdir()
    qroot = tmp_path / "bin"
    qroot.mkdir()
    # build a relative path that pushes the absolute path past the limit
    folder = "Übung  Daten"
    depth = max(1, 261 // (len(folder) + 1) + 2)
    src_rel = "/".join([folder] * depth) + "/alte  datei.txt"
    dst_rel = "/".join([folder] * depth) + "/Archiv  Neu/alte  datei.txt"
    src_full = str(root / src_rel.replace("/", os.sep))
    dst_full = str(root / dst_rel.replace("/", os.sep))
    assert len(src_full) > 260 and len(dst_full) > 260
    long_src = execute_module._with_prefix(src_full)
    long_dst = execute_module._with_prefix(dst_full)
    os.makedirs(os.path.dirname(long_src), exist_ok=True)
    os.makedirs(os.path.dirname(long_dst), exist_ok=True)
    with open(long_src, "wb") as fh:
        fh.write(b"uum  deep")
    original = snapshot_tree(root)

    op = Operation("move", src_rel, dst_rel)
    plan = accepted_plan(op)
    result = run(str(root), str(qroot), plan)
    assert result.done == [op.id] and not result.skipped
    # the exact destination spelling holds the exact bytes ...
    assert open(long_dst, "rb").read() == b"uum  deep"
    # ... and the source spelling is gone
    assert not os.path.exists(long_src)

    result2 = undo(result.journal_path)
    assert result2.done == [op.id] and not result2.skipped
    # the exact source spelling is back with the exact bytes
    assert open(long_src, "rb").read() == b"uum  deep"
    assert not os.path.exists(long_dst)
    assert snapshot_tree(root) == original
