"""Filesystem step primitives of the plan executor (apply side).

Applying one journaled step without ever replacing an existing entry:
the no-replace move (including the case-only rename rule), the staged
tree copy and the dispatch of a step kind to the filesystem call.
``_apply_op`` runs the steps of one operation and journals the
outcome.
"""

from __future__ import annotations

import os
import shutil

from .journal import (
    _JOURNAL_FAILED,
    _RECORD_OP,
    _RECORD_STEP,
    _identity,
    _step_rel,
)
from .paths import (
    abs_path,
    _bin_dest,
    _ensure_parent,
    _escapes_root,
    target_taken,
    _with_prefix,
)
from .verify import _empty_directory, _still_verified

# The package self-reference resolves ``_same_entry`` and
# ``_apply_step`` through the package namespace at call time, so a test
# that patches ``duplitree.execute._same_entry`` or
# ``duplitree.execute._apply_step`` is honoured.
import duplitree.execute as _pkg  # noqa: E402


# --------------------------------------------------------------------------- #
# step primitives: (kind, src, dst)                                            #
# --------------------------------------------------------------------------- #
#
#   move       src -> dst            (reverses by moving dst back to src)
#   rename     src -> dst            (same mechanics as move)
#   copy       src -> dst            (reverses by moving the copy into
#                                     <run>/undo/<relative path>; it is
#                                     never deleted)
#   bin          src -> dst            (remove; reverses by moving it back)
#   rmdir      src -> None           (a folder the run emptied and removed;
#                                     reverses by recreating the folder)
#   makedirs   src -> None           (a folder the run created; reverses by
#                                     removing it if empty)


def _exc_text(exc: BaseException) -> str:
    """Short, printable description of an exception."""
    text = str(exc)
    return text if text else exc.__class__.__name__


def _move_no_replace(src: str, dst: str) -> str | None:
    """Move ``src`` to ``dst`` without ever replacing an existing entry.

    Returns ``None`` on success, otherwise the skip reason.  On Windows a
    case-only rename (``a.txt`` -> ``A.txt``) targets the source's own
    entry and is allowed only when both spellings resolve to the same
    file; two distinct entries under the same name (case-sensitive file
    systems, mirrored pairs) are refused.  In every other case the target
    is re-checked immediately before the move; on Windows ``os.rename``
    itself raises ``FileExistsError`` if the target exists in the
    meantime, on other platforms the re-check is the guard.
    """
    if os.name == "nt" and os.path.dirname(src) == os.path.dirname(dst) \
            and os.path.basename(src).casefold() == os.path.basename(dst).casefold() \
            and os.path.basename(src) != os.path.basename(dst):
        # case-only rename: only the source's own entry may change its
        # spelling, a distinct entry under the other spelling is refused
        if not _pkg._same_entry(src, dst):
            return "target already exists"
        os.rename(src, dst)
        return None
    if target_taken(dst):
        return "target already exists"
    os.rename(src, dst)
    return None


def _copy_tree_safe(src: str, dst: str) -> str | None:
    """Copy the tree ``src`` to ``dst`` without ever overwriting.

    The copy is staged in a temporary sibling folder
    ``<dst>.duplitree-partial-<n>`` and renamed to ``dst`` only after it
    is complete, so a failed copy leaves the target free.  On failure the
    partial folder is kept (never deleted) and its path is reported.
    Returns ``None`` on success, otherwise the failure reason.
    """
    if target_taken(dst):
        return None
    parent = os.path.dirname(dst)
    base = os.path.basename(dst)
    stage: str | None = None
    for n in range(1, 1000):
        candidate = _with_prefix(os.path.join(parent, f"{base}.duplitree-partial-{n}"))
        if not os.path.exists(candidate):
            stage = candidate
            break
    if stage is None:
        return "no free partial copy name"
    try:
        shutil.copytree(src, stage)
    except (OSError, ValueError, TypeError) as exc:
        return (f"tree copy failed ({_exc_text(exc)}); "
                f"partial copy left at {stage}")
    if target_taken(dst):
        return f"target appeared before the rename; partial copy left at {stage}"
    try:
        os.rename(stage, dst)
    except (OSError, ValueError, TypeError) as exc:
        return (f"publishing the copy failed ({_exc_text(exc)}); "
                f"partial copy left at {stage}")
    return None


def _apply_step(kind: str, src: str, dst: str | None) -> tuple[bool, str | None]:
    """Apply one filesystem step.

    Returns ``(True, None)`` on success; on failure ``(False, reason)``
    where the reason is the error text (``None`` for checked
    preconditions such as an occupied target).  Moves and renames never
    overwrite an existing entry.
    """
    try:
        if kind in ("move", "rename", "bin"):
            _ensure_parent(dst)
            detail = _move_no_replace(src, dst)
            if detail is not None:
                return False, detail
        elif kind == "copy":
            _ensure_parent(dst)
            if os.path.isdir(src):
                detail = _copy_tree_safe(src, dst)
                if detail is not None:
                    return False, detail
            else:
                if target_taken(dst):
                    return False, None
                shutil.copy2(src, dst)
        elif kind == "rmdir":
            os.rmdir(src)
        elif kind == "makedirs":
            _ensure_parent(src)
            os.makedirs(src, exist_ok=True)
        else:
            return False, "unknown step"
    except (OSError, ValueError, TypeError) as exc:
        return False, _exc_text(exc)
    return True, None


def _apply_op(steps: "_Steps", root: str, dry: bool,
              journal: "_Journal", *, require_empty: bool = False,
              verified: tuple | None = None) -> tuple[bool, str | None]:
    """Run one operation's steps and journal the outcome.

    Before each filesystem step a ``"step"`` record (with the exact
    absolute source and destination, the item identity for steps that
    move an item, and the mirror-relative path) is written and flushed; a
    result record (``"done"`` or ``"skipped"``) follows it.  The
    operation summary records are ``"op"`` records; undo ignores them.

    A failed step aborts the remaining steps of the operation (the
    operation is reported as skipped with the failure detail); completed
    steps are kept, so the journal always mirrors what is on disk.  A
    journal write failure stops the operation the same way: the already
    journaled steps stay on disk, no further step of the operation is
    applied, and the run returns the result collected so far.
    """
    op = steps.op
    src_abs = abs_path(root, op.src)
    dst_abs = None if op.dst is None else abs_path(root, op.dst)
    all_done = True
    detail: str | None = None
    for kind, src, dst in steps.steps:
        if kind == "bin":
            if require_empty and not _empty_directory(src):
                return False, "not empty anymore"
            rel = _step_rel(root, kind, src, dst)
            target = _bin_dest(steps.bin_dir, rel) \
                if rel is not None else None
            if target is None:
                return False, "no free bin name"
            if dry:
                continue
            ident = _identity(src)
            journal.line(_RECORD_STEP, op.id, "bin", src, target,
                         "before", "running", {"ident": ident, "rel": rel})
            if journal.failed:
                return False, _JOURNAL_FAILED
            try:
                if (require_empty or verified is not None) and _escapes_root(steps.root_real, src):
                    ok, step_detail = False, "source now resolves outside the scan root"
                elif require_empty and not _empty_directory(src):
                    ok, step_detail = False, "not empty anymore"
                elif verified is not None and (not _still_verified(verified)
                        or _escapes_root(steps.root_real, verified[1][0])):
                    ok, step_detail = False, "kept or removed file changed after verification"
                else:
                    ok, step_detail = _pkg._apply_step("bin", src, target)
            except OSError as exc:
                ok, step_detail = False, _exc_text(exc)
            if not ok:
                journal.line(_RECORD_STEP, op.id, "bin", src, target,
                             "after", "skipped")
                if journal.failed:
                    return False, _JOURNAL_FAILED
                all_done = False
                detail = step_detail
                break
            journal.line(_RECORD_STEP, op.id, "bin", src, target,
                         "after", "done", {"rel": rel})
            if journal.failed:
                return False, _JOURNAL_FAILED
            continue
        if dry:
            continue
        # move, rename, copy, rmdir, makedirs: the step record carries the
        # exact absolute paths of the step itself
        if kind in ("move", "rename"):
            ident = _identity(src)
        elif kind == "copy" and os.path.isfile(src):
            # a file copy preserves size and mtime but has its own ino,
            # so the ino is dropped from the recorded identity
            base = _identity(src)
            ident = ({k: v for k, v in base.items() if k != "ino"}
                     if base is not None else None)
        else:
            ident = None
        rel = _step_rel(root, kind, src, dst)
        extra: dict = {}
        if ident is not None:
            extra["ident"] = ident
        if rel is not None:
            extra["rel"] = rel
        journal.line(_RECORD_STEP, op.id, kind, src, dst, "before",
                     "running", extra or None)
        if journal.failed:
            return False, _JOURNAL_FAILED
        ok, step_detail = _pkg._apply_step(kind, src, dst)
        if not ok:
            journal.line(_RECORD_STEP, op.id, kind, src, dst,
                         "after", "skipped")
            if journal.failed:
                return False, _JOURNAL_FAILED
            all_done = False
            detail = step_detail
            break
        journal.line(_RECORD_STEP, op.id, kind, src, dst, "after", "done",
                     {"rel": rel} if rel is not None else None)
        if journal.failed:
            return False, _JOURNAL_FAILED
    if all_done:
        journal.line(_RECORD_OP, op.id, op.kind, src_abs, dst_abs,
                     "after", "done")
    else:
        extra = {"reason": detail or "a filesystem step failed"}
        journal.line(_RECORD_OP, op.id, op.kind, src_abs, dst_abs,
                     "after", "skipped", extra)
    if journal.failed:
        return False, _JOURNAL_FAILED
    if not all_done:
        return False, detail or "a filesystem step failed"
    return True, None
