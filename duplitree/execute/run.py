"""Execution of the plan executor.

``execute`` applies the accepted operations of a plan under a root
directory in batches, journaled step by step.
"""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass, field
from typing import Callable

from .journal import JOURNAL_NAME, _Journal, _RECORD_OP
from .migration import migrate_bin_parent
from .ops import _Steps
from .paths import (
    abs_path,
    _bin_problem,
    _fold_rel,
    _same_entry,
    _with_prefix,
)
from .steps import _apply_op, _exc_text
from .verify import _verify

# The package self-reference resolves ``_Steps`` through the package
# namespace at call time, so a test that patches
# ``duplitree.execute._Steps`` is honoured by the run.
import duplitree.execute as _pkg  # noqa: E402

__all__ = ["ExecResult", "execute"]


@dataclass
class ExecResult:
    """Outcome of one :func:`execute` or :func:`undo` run.

    ``done`` holds the op ids that were applied (or, in a dry run, would
    be applied) in plan order; ``skipped`` holds ``(op_id, reason)``
    pairs; ``journal_path`` is the journal of the run (in a dry run: the
    path it would have had, no file is created; for :func:`undo`: the
    journal that was processed, next to the ``undo.jsonl`` the run
    appended).
    """

    done: list[str] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)
    journal_path: str = ""


def _is_stop(stop) -> bool:
    return stop is not None and stop.is_set()


# --------------------------------------------------------------------------- #
# execute                                                                      #
# --------------------------------------------------------------------------- #

def execute(
    root: str,
    plan,
    *,
    bin_root: str,
    batch: int = 50,
    dry_run: bool = True,
    verify_dupes: dict[str, str] | None = None,
    empty_folders: set[str] | None = None,
    progress: Callable[[int, int], None] | None = None,
    stop=None,
) -> ExecResult:
    """Apply the accepted operations of ``plan`` under ``root``.

    ``bin_root`` receives a ``<run id>`` folder per run holding the
    binned items of ``remove`` operations and the journal
    (``journal.jsonl``).  With ``dry_run=True`` (the default) nothing on
    disk is touched: the preconditions are still checked, read-only, and
    the report says what would be done or skipped.  Before a real run the
    pre-rename bin folder beside the bin root is migrated (at the volume
    root for a volume scan, in the bin root's own parent for a subfolder
    scan or a POSIX mount), so old folders are renamed to the new name
    first.

    Operations are applied in plan order in batches of ``batch``; after
    each batch the done op ids are marked ``done`` on the plan via
    ``plan.set_status_many`` and ``progress(len(done), len(skipped))`` is
    called.  When the ``stop`` event is set, the run stops before the next
    operation.

    ``verify_dupes`` maps op ids of ``remove`` operations to the relative
    path of the kept duplicate; for such an operation both files are
    compared byte by byte before the bin move and the operation is
    skipped on any difference.  A dupe removal (``stage="dupes"``) without
    an entry is skipped because it could not be verified against a kept
    file, and a removal is also skipped when the kept file is the removed
    file itself or is itself removed by the same run (either case could
    leave no live copy of the file).

    ``empty_folders`` lists removes that require an empty directory on disk.
    """
    if batch < 1:
        raise ValueError(f"batch must be >= 1, got {batch}")
    verify = verify_dupes or {}
    empty_folders = empty_folders or set()
    root = _with_prefix(os.path.abspath(os.fspath(root)))
    bin_root = os.path.abspath(os.fspath(bin_root))

    accepted = plan.ops(status="accepted")
    # every relative source of a remove op of this run (casefolded): a
    # kept file that this same run also removes could leave no live copy
    removed_sources = {
        _fold_rel(op.src) for op in accepted if op.kind == "remove"
    }
    run_id = uuid.uuid4().hex
    bin_dir = os.path.join(bin_root, run_id)
    journal_path = os.path.join(bin_dir, JOURNAL_NAME)
    result = ExecResult(journal_path=journal_path)

    # refuse a bin inside (or at) the scan root, or on another
    # volume, before anything is created: such a bin would keep
    # removed items inside the tree or cannot be reached by same-volume
    # renames.  Exception: the top-level .duplitree-bin folder of
    # a volume-root scan (the scanners never list it)
    problem = _bin_problem(root, bin_root)
    if problem is not None:
        for op in accepted:
            result.skipped.append((op.id, problem))
        return result

    if not dry_run:
        # a pre-rename bin folder is renamed to its new name before the
        # first real run: beside the bin root itself (the volume root
        # for a volume scan, the scan folder for a subfolder scan or a
        # POSIX mount)
        migrate_bin_parent(bin_root)

    journal = _Journal(journal_path, dry_run)
    journal.open()
    try:
        for start in range(0, len(accepted), batch):
            batch_done: list[str] = []
            for op in accepted[start : start + batch]:
                if _is_stop(stop) or journal.failed:
                    break
                src_abs = abs_path(root, op.src)
                dst_abs = None if op.dst is None else abs_path(root, op.dst)
                verified = None
                try:
                    steps = _pkg._Steps(op, root, bin_dir)
                    if steps.reason is None and op.kind == "remove":
                        keeper = verify.get(op.id)
                        if op.stage == "dupes" and keeper is None:
                            # a rule-generated dupe removal may only run
                            # when the kept file can be verified against:
                            # without an entry it would trust stale scan
                            # data
                            steps.reason = "no kept file to verify against"
                        elif keeper is not None and _same_entry(
                                abs_path(root, op.src), abs_path(root, keeper)):
                            # the kept file is the removed file itself:
                            # bining it would leave no live copy
                            steps.reason = (
                                "the kept file is the removed file itself")
                        elif keeper is not None and (
                                _fold_rel(keeper) in removed_sources
                                and _fold_rel(keeper) != _fold_rel(op.src)):
                            # the kept file is removed by this same run:
                            # bining both could leave no live copy
                            steps.reason = (
                                "the kept file is removed by the same run")
                        elif keeper is not None \
                                and (verified := _verify(op, root, keeper)) is None:
                            steps.reason = "kept and removed file differ"
                except (OSError, ValueError, TypeError) as exc:
                    journal.line(_RECORD_OP, op.id, op.kind, src_abs, dst_abs,
                                 "after", "skipped")
                    result.skipped.append((op.id, _exc_text(exc)))
                    if journal.failed:
                        break
                    continue
                if steps.reason is not None:
                    journal.line(_RECORD_OP, op.id, op.kind, src_abs, dst_abs,
                                 "after", "skipped")
                    result.skipped.append((op.id, steps.reason))
                    if journal.failed:
                        break
                    continue
                ok, detail = _apply_op(steps, root, dry_run, journal,
                                       require_empty=op.id in empty_folders, verified=verified)
                if not ok:
                    result.skipped.append((op.id, detail
                                           or "filesystem change failed"))
                    if journal.failed:
                        break
                    continue
                batch_done.append(op.id)
            if not dry_run and batch_done:
                plan.set_status_many(batch_done, "done")
            result.done.extend(batch_done)
            if progress is not None:
                progress(len(result.done), len(result.skipped))
            if journal.failed or _is_stop(stop):
                break
    finally:
        journal.close()
    return result
