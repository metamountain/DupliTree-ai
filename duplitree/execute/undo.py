"""Undo of the plan executor.

``undo`` reverses the step records of a run journal in the reverse
order they were applied; each reversal reads the disk state, so an
already reversed step is recognised and skipped, not treated as an
error.  The outcome of each reversed step is appended to
``undo.jsonl`` next to the journal.  ``restore_item`` restores one
single item from the Duplitree bin back to its original place
through the same reversal path.
"""

from __future__ import annotations

import os

from .journal import (
    UNDO_NAME,
    _RECORD_STEP,
    _RECORD_UNDO,
    _journal_records,
    _write_json_line,
)
from .migration import _is_redirect, migrate_bin_parent, remap_bin_path
from .paths import BIN_NAME, _within_abs
from .revert import _undo_step
from .run import ExecResult


def _run_migrated(bin_dir: str) -> bool:
    """True if the run folder ``bin_dir`` sits below the new bin folder
    name: only then has the run been migrated, and only then may the bin
    steps' recorded locations be remapped from the pre-rename spelling.
    A run kept in the pre-rename folder (a name clash during the
    migration) never moved: remapping its payload could resolve it to
    its namesake in the colliding new folder."""
    parent = os.path.dirname(os.path.normpath(os.path.abspath(bin_dir)))
    return os.path.basename(os.path.normcase(parent)) == os.path.normcase(BIN_NAME)


# --------------------------------------------------------------------------- #
# restoring one item from the bin                                              #
# --------------------------------------------------------------------------- #

def restore_item(journal_path: str, src_path: str) -> ExecResult:
    """Restore one single item of the Duplitree bin to its original place.

    ``src_path`` is the item's original absolute location as the journal
    recorded it.  As with :func:`undo`, the bin folder the journal sits
    in is migrated first (beside it, not at the volume root) and the
    steps of the operation that binned the item are reversed in the
    reverse order they were applied, each through the same reversal
    path (identity match, the original location free, no write outside
    the scan root): the item is moved back only when it still matches
    the journal at its bin location, a step whose effect is already
    visible (or never happened) is recognised and skipped, not treated
    as an error, and the companion steps of the operation are reversed
    too.  The outcome of every step is appended to ``undo.jsonl`` next
    to the journal and reported on the result: the op id is in
    ``done`` when no step was skipped and in ``skipped`` with a reason
    when one of them could not be restored.  Nothing is deleted and no
    other item is touched.
    """
    # remap before the existence check: the bin folder may already have
    # been migrated (at start-up), so an old-spelling path is not on
    # disk yet while its new spelling is
    journal_path = remap_bin_path(journal_path)
    if not os.path.isfile(journal_path):
        raise FileNotFoundError(f"no journal at {journal_path!r}")
    # the run folder may still carry its pre-rename name: migrate the
    # bin folder the journal sits in first, so the items the journal
    # points at exist
    migrate_bin_parent(journal_path)
    # after the rename the journal sits under the new name: re-read it
    # (and append undo.jsonl next to it) at its new location
    journal_path = remap_bin_path(journal_path)
    bin_dir = os.path.dirname(os.path.abspath(journal_path))
    undo_path = os.path.join(bin_dir, UNDO_NAME)
    result = ExecResult(journal_path=journal_path)
    # a run folder or its bin folder replaced by a link or junction
    # after the journal was written points the reversal into an
    # external tree (both the run folder and its payloads resolve into
    # it, so the payload's containment in the run folder passes
    # there): refuse before the journal is read or a step is reversed
    if _is_redirect(bin_dir) or _is_redirect(os.path.dirname(bin_dir)):
        result.skipped.append(
            ("", "the run folder or its bin folder is a redirect "
                 "(link or junction); it cannot be reversed safely"))
        return result
    records, problems = _journal_records(journal_path)
    for problem in problems:
        result.skipped.append(("", problem))
    want = os.path.normcase(os.path.normpath(src_path))
    chosen = None
    for record in records:
        if record.get("record") != _RECORD_STEP:
            continue
        # both spellings: pre-rename journals say "quarantine"
        if record.get("kind") not in ("bin", "quarantine"):
            continue
        if record.get("phase") != "before":
            continue
        if os.path.normcase(os.path.normpath(str(record.get("src") or ""))) != want:
            continue
        chosen = record
    if chosen is None:
        result.skipped.append(("", f"no bin step for {src_path} in the journal"))
        return result
    op_id = str(chosen.get("op_id", ""))
    # every step of that operation (the bin step and its companions),
    # in application order
    order: list[tuple] = []
    seen: dict[tuple, dict] = {}
    for record in records:
        if record.get("record") != _RECORD_STEP:
            continue
        if str(record.get("op_id", "")) != op_id:
            continue
        try:
            src = str(record["src"])
        except (KeyError, TypeError):
            continue
        # only the bin steps point into the bin folder: the recorded
        # destination of any other step (an ordinary move) is never
        # remapped, and neither is the destination of a run that was
        # kept in the pre-rename folder
        dst = record.get("dst")
        if dst is not None \
                and str(record.get("kind", "")) in ("bin", "quarantine") \
                and _run_migrated(bin_dir):
            dst = remap_bin_path(str(dst))
        key = (op_id, str(record.get("kind", "")), src,
               "" if dst is None else dst)
        if record.get("phase") == "before" and key not in seen:
            order.append(key)
            seen[key] = record
    step_skips: list[str] = []
    bin_dir_real = os.path.realpath(bin_dir)
    for key in reversed(order):
        before = seen[key]
        ident = before.get("ident")
        if not isinstance(ident, dict):
            ident = None
        rel = before.get("rel")
        if not isinstance(rel, str) or not rel:
            rel = None
        # the binned payload must still sit inside the run folder it was
        # recorded in: a redirected parent (a run folder replaced by a
        # link or junction) would move an external file instead
        if key[1] in ("bin", "quarantine") and key[3] \
                and not _within_abs(os.path.realpath(key[3]), bin_dir_real):
            step_skips.append(
                "the binned item no longer sits in its run folder")
            continue
        status, moved_to, reason = _undo_step(
            key[1], key[2], key[3] or None, ident, bin_dir, rel)
        doc = {"record": _RECORD_UNDO, "op_id": op_id,
               "kind": key[1], "src": key[2], "dst": key[3] or None,
               "status": status}
        if moved_to:
            doc["moved_to"] = moved_to
        if reason:
            doc["reason"] = reason
        try:
            _write_json_line(undo_path, doc)
        except (OSError, ValueError, TypeError):
            # the filesystem reversal already happened; a failed
            # undo.jsonl write must not change the outcome
            pass
        if status == "skipped":
            step_skips.append(reason or "the step could not be reversed")
    if step_skips:
        for reason in step_skips:
            result.skipped.append((op_id, reason))
    else:
        result.done.append(op_id)
    return result


# --------------------------------------------------------------------------- #
# undo                                                                         #
# --------------------------------------------------------------------------- #

def undo(journal_path: str, *, dry_run: bool = False) -> ExecResult:
    """Reverse the steps journaled at ``journal_path``.

    Every ``"step"`` record is reversed in the reverse order the steps
    were applied, and each reversal reads the disk state: the item at
    the recorded destination is moved back to its original location (or,
    for a ``copy``, into the undo folder), and a step whose effect is
    already visible (or never happened, with the item still at the
    original location) is recognised and skipped, not treated as an
    error.  A step whose before line survived but whose result line was
    lost is recovered the same way: when its rename had already happened
    the payload is found at the recorded destination and restored, and a
    retry of the undo finds the item back at its original location and
    does not move it again.  ``"op"`` summary records are
    ignored, so a nested rename is undone against the step's own paths
    (``folder/old.txt`` -> ``folder/new.txt``) and never against the
    plan's root-level destination spelling.  Steps that move an item are
    verified against the identity recorded in their journal line (size,
    ``mtime_ns`` and, for files, ``st_ino``): when the item at the
    recorded location no longer matches, the step is skipped with a
    reason.  When a step's in-tree paths now resolve (through a junction
    or symlink) outside the scan root it was recorded under, the step is
    refused, so undo never writes into a tree that replaced the scanned
    one.  The parent folder of the journal (the run directory) is used
    as the bin location: reversing a ``remove`` moves the item
    back from the bin to its original place, and reversing a
    ``copy`` moves the copy into ``<run id>/undo/<relative path>`` (a
    unique, collision-free name) even when the original still exists, so
    nothing is deleted permanently.  A truncated final journal line
    (including a broken UTF-8 tail) is reported and ignored.  The
    reversal is re-runnable: a step whose effect is already visible on
    disk (the item back in place, the folder gone, the copy already in
    the undo folder) is recognised and skipped, not treated as an error.
    Each run appends its own records to ``undo.jsonl`` in the run
    directory.  Before the run the bin folder the journal sits in is
    migrated (beside it, not at the volume root), so an old journal
    that points into the pre-rename bin folder still finds its items
    after the folder rename; a recorded location spelled under the old
    folder name is remapped to the new spelling at read time.  A dry
    run only reads: it migrates nothing and never repairs the journal.

    Returns an :class:`ExecResult` whose ``done`` / ``skipped`` entries
    refer to the op ids whose steps were reversed (an op is reported as
    done when a successful step of it was reversed or already reversed)
    and whose ``journal_path`` is the journal that was processed.
    """
    # remap before the existence check: the volume may already have been
    # migrated (at start-up), so an old-spelling path is not on disk yet
    # while its new spelling is
    journal_path = remap_bin_path(journal_path)
    if not os.path.isfile(journal_path):
        raise FileNotFoundError(f"no journal at {journal_path!r}")
    if not dry_run:
        # the run folder may still carry its pre-rename name: migrate
        # the bin folder the journal sits in first, so the items the
        # journal points at exist
        migrate_bin_parent(journal_path)
        # after the rename the journal sits under the new name: re-read
        # it (and append undo.jsonl next to it) at its new location
        journal_path = remap_bin_path(journal_path)
    bin_dir = os.path.dirname(os.path.abspath(journal_path))
    undo_path = os.path.join(bin_dir, UNDO_NAME)
    result = ExecResult(journal_path=journal_path)
    # a run folder or its bin folder replaced by a link or junction
    # after the journal was written points the reversal into an
    # external tree (both the run folder and its payloads resolve into
    # it, so the payload's containment in the run folder passes
    # there): refuse before the journal is read or a step is reversed
    if _is_redirect(bin_dir) or _is_redirect(os.path.dirname(bin_dir)):
        result.skipped.append(
            ("", "the run folder or its bin folder is a redirect "
                 "(link or junction); it cannot be reversed safely"))
        return result

    # a dry run only reads: it must not repair a truncated journal tail
    # (repairing it would make the ignored record eligible on the next
    # read and change what a later real undo reverses)
    records, problems = _journal_records(journal_path, repair=not dry_run)
    for problem in problems:
        result.skipped.append(("", problem))

    # steps in application order, from the step records: a step is known
    # from its before record.  An after record with status "done" marks
    # the step as completed; a step without such a result record (the run
    # died mid-step, or the result write was lost) is still reversed:
    # its single filesystem change either happened (the item sits at the
    # recorded destination and is moved back) or did not (the item is
    # still at the original location and is recognised as already
    # restored), and a step whose effect could not be located is skipped
    # with a reason instead of being silently ignored.  After records are
    # otherwise not needed: the reversal reads the disk state, so a lost
    # result line changes nothing about what is reversed
    seen: dict[tuple, dict] = {}
    order: list[tuple] = []
    for record in records:
        if record.get("record") != _RECORD_STEP:
            continue
        try:
            src = str(record["src"])
        except (KeyError, TypeError):
            continue
        # old journals spell the bin locations under the pre-rename
        # folder name: after the migration the items sit under the new
        # name, so the recorded destination of a bin step is remapped at
        # read time - never the destination of any other step (an
        # ordinary move), and never the destination of a run kept in
        # the pre-rename folder (its payload never moved)
        dst = record.get("dst")
        if dst is not None \
                and str(record.get("kind", "")) in ("bin", "quarantine") \
                and _run_migrated(bin_dir):
            dst = remap_bin_path(str(dst))
        key = (str(record.get("op_id", "")),
               str(record.get("kind", "")), src,
               "" if dst is None else dst)
        if record.get("phase") == "before" and key not in seen:
            order.append(key)
            seen[key] = record
    done_ops: dict[str, None] = {}
    for key in reversed(order):
        before = seen[key]
        ident = before.get("ident")
        if not isinstance(ident, dict):
            ident = None
        rel = before.get("rel")
        if not isinstance(rel, str) or not rel:
            rel = None
        _reverse_successful_step(key, ident, rel, bin_dir, undo_path,
                                 dry_run, result, done_ops)
    result.done = list(done_ops)
    return result


def _reverse_successful_step(key: tuple, ident: dict | None,
                             rel: str | None, bin_dir: str,
                             undo_path: str, dry_run: bool,
                             result: ExecResult,
                             done_ops: dict[str, None]) -> None:
    """Reverse one journaled step (or recognise it as already reversed).

    The outcome is appended to ``undo.jsonl`` so every undo run leaves
    its own trail next to the run journal.  An op counts as done in the
    result once when any of its steps was reversed (or was already
    reversed); a step that could not be reversed is reported as skipped
    with its reason.
    """
    op_id, kind, src, dst = key
    if dry_run:
        done_ops[op_id] = None
        return
    status, moved_to, reason = _undo_step(
        kind, src, dst or None, ident, bin_dir, rel)
    doc = {"record": _RECORD_UNDO, "op_id": op_id, "kind": kind,
           "src": src, "dst": dst, "status": status}
    if moved_to:
        doc["moved_to"] = moved_to
    if reason:
        doc["reason"] = reason
    try:
        _write_json_line(undo_path, doc)
    except (OSError, ValueError, TypeError):
        # the filesystem reversal already happened; a failed undo.jsonl
        # write must not change the outcome
        pass
    if status == "skipped":
        result.skipped.append(
            (op_id, reason or "the step could not be reversed"))
    else:
        done_ops[op_id] = None
