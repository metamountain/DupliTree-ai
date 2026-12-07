"""Background analysis orchestrator: runs the stages in sequence
and packages their results for the UI.

This module is the glue between the analysis stages
(:mod:`duplitree.dupes`, :mod:`duplitree.folderdupes`,
:mod:`duplitree.hygiene`, :mod:`duplitree.similar`) and the rest of the
application.  It has no Qt dependency and performs no threading of its
own: the UI runs :func:`run_analysis` in a worker thread, which makes the
synchronous stage loop the "background" part.

Stages (canonical order, see :data:`STAGES`)
---------------------------------------------
* ``dupes``       - :func:`duplitree.dupes.find_duplicates` (the only stage
  that honours the ``stop`` predicate inside its run; a cancel surfaces as
  :class:`duplitree.dupes.DupesCancelled`),
* ``folderdupes`` - :func:`duplitree.folderdupes.find_folder_duplicates`,
  which needs the ``dupes`` result; when that stage failed or was not run,
  the stage is recorded as failed with a clear message instead of guessing,
* ``hygiene``     - :func:`duplitree.hygiene.propose_hygiene`,
* ``similar``     - :func:`duplitree.similar.find_similar_folders` and
  :func:`duplitree.similar.find_similar_files` (both, in one
  :class:`SimilarResult`).

:func:`run_analysis` runs the requested stages one after another and never
lets one stage break the others: a stage that raises is recorded in
``AnalysisResult.failures`` with its error text, and the remaining stages
still run.  The ``progress(stage, done, total)`` callback is invoked with
``(stage, 0, 1)`` before each stage starts and with ``(stage, 1, 1)`` after
it finishes; the ``dupes`` stage additionally reports its own finer
``(done, total)`` progress under its stage name.  ``stop`` is a zero-argument
predicate; when it returns true the run is cancelled: no further stage is
started, and a stage currently inside the ``dupes`` pass is stopped through
the predicate it receives.  ``on_stage_done(stage, result)`` is called with
the raw result after every stage that finished without an error (failed and
skipped stages only appear in ``failures``).

Proposal sets
-------------
:meth:`AnalysisResult.proposal_sets` turns the finished stages into exactly
three :class:`ProposalSet` objects, always in this order (a set whose stages
did not run or failed is empty; the "Move/merge" set degrades
gracefully and keeps offering the merges of the stages that did finish):

* ``"Remove duplicates"`` - the removal operations of
  :func:`duplitree.proposals.propose_dupe_removals` built against the given
  plan.  That builder already chooses the keeper among the copies that
  survive the plan (so it never removes the last copy), validates the
  combined plan with :func:`duplitree.vtree.build`, and drops the
  conflicting operations.
* ``"Move/merge"`` - one ``merge_folder`` operation per
  folder duplicate (the copy-like or less complete side is merged into the
  other side; the confidence is ``0.9`` for identical multisets and ``0.7``
  otherwise) plus, for the similar stage, one ``merge_folder`` operation
  per folder pair whose names are identical after normalization
  (``score == 1.0``) and which the folder duplicate stage did not already
  cover.  A merge never removes a file: children with a name clash simply
  make the operation conflict, so they are dropped by the validation below
  instead of being lost.
* ``"New folder structure"`` - the operations of the ``hygiene`` stage as
  produced by :func:`duplitree.hygiene.propose_hygiene` (renames, flattening
  moves, removals of childless empty folders).

For each set, the given plan plus the set's operations is validated with
:func:`duplitree.vtree.build` and operations that create a conflict are
dropped (repeatedly, until the remainder builds cleanly), so appending a
set to the user's plan can never introduce a conflict.  All operations carry
``status="proposed"``.  The function only *returns* the sets; it never adds
anything to the plan and never touches the scanned files.

``bytes_saved`` is the number of bytes the set would free (the sources of
the ``remove`` operations, as in :func:`duplitree.proposals.summary`) plus,
for the "Move/merge" set only, the ``shared_bytes`` of the
folder duplicates its surviving merges consolidate: that shared content is
the redundancy the merge eliminates.

Badges
------
:func:`badges` maps snapshot-relative paths to the set of stage marks the
finished stages report for that path, for the single-tree view
(``dup``, ``folderdup``, ``hygiene``, ``similar``).  It only marks; it
proposes nothing.

Only the standard library and the sibling modules listed above are used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

from duplitree.dupes import find_duplicates
from duplitree.folderdupes import FolderMatch, find_folder_duplicates
from duplitree.hygiene import COPY_SUFFIXES, propose_hygiene
from duplitree.plan import Operation, Plan
from duplitree.proposals import COPY_FOLDERS, propose_dupe_removals, summary
from duplitree.similar import SimilarPair, find_similar_files, find_similar_folders
from duplitree.vtree import build

if TYPE_CHECKING:
    from duplitree.snapshot import Snapshot

__all__ = [
    "STAGES",
    "SET_DELETE_DUPLICATES",
    "SET_MOVE_MERGE",
    "SET_RESTRUCTURE",
    "AnalysisResult",
    "ProposalSet",
    "SimilarResult",
    "badges",
    "run_analysis",
]

#: Stage names in canonical execution order.
STAGES = ("dupes", "folderdupes", "hygiene", "similar")

#: User-facing titles of the three proposal sets.
SET_DELETE_DUPLICATES = "Remove duplicates"
SET_MOVE_MERGE = "Move/merge"
SET_RESTRUCTURE = "New folder structure"

#: Confidences of the "Move/merge" merge operations.
_CONFIDENCE_IDENTICAL = 0.9
_CONFIDENCE_PARTIAL = 0.7
_CONFIDENCE_SIMILAR = 0.5

#: Substrings (casefolded) that mark a folder name as a copy or backup
#: location: the markers of :data:`duplitree.proposals.COPY_FOLDERS` plus
#: the copy suffixes of :data:`duplitree.hygiene.COPY_SUFFIXES`.
_COPY_MARKERS = tuple(COPY_FOLDERS) + tuple(
    suffix.casefold() for suffix in COPY_SUFFIXES
)


@dataclass(frozen=True)
class SimilarResult:
    """Pairs found by the ``similar`` stage, folders and files separately."""

    folders: tuple[SimilarPair, ...]
    files: tuple[SimilarPair, ...]


@dataclass
class ProposalSet:
    """One offer of the proposal bar.

    ``title`` is the user-facing label, ``ops`` the plan operations the
    set adds when the user chooses it (all with ``status="proposed"``),
    ``count`` the number of operations, and ``bytes_saved`` the bytes the
    set frees or makes redundant (see the module docstring).
    """

    title: str
    ops: list[Operation]
    count: int
    bytes_saved: int


@dataclass
class AnalysisResult:
    """Outcome of :func:`run_analysis`.

    ``snapshot`` is the scanned tree the analysis ran on (kept so that
    :meth:`proposal_sets` can validate operations against it).
    ``results`` maps a stage name to the raw result of that stage
    (``dupes``: ``DupResult``, ``folderdupes``: ``list[FolderMatch]``,
    ``hygiene``: ``list[Operation]``, ``similar``: :class:`SimilarResult`);
    ``failures`` maps a stage name to the error text of a stage that
    raised or could not run; ``cancelled`` is set when the stop predicate
    returned true before all requested stages had run.
    """

    snapshot: "Snapshot"
    results: dict[str, object] = field(default_factory=dict)
    failures: dict[str, str] = field(default_factory=dict)
    cancelled: bool = False

    def proposal_sets(self, plan: "Plan | None" = None) -> list[ProposalSet]:
        """Build the three proposal sets against ``plan`` (or an empty plan).

        Each set is produced and validated independently: the given plan
        plus the set's operations is built with :func:`duplitree.vtree.build`
        and operations that create a conflict are dropped, so appending any
        set to ``plan`` stays conflict-free.  The sets are returned in the
        fixed order "Remove duplicates", "Move/merge",
        "New folder structure"; a set whose stage did not run or failed is
        empty, and the "Move/merge" set degrades
        gracefully (it keeps offering the merges of the stages that did
        finish).  Nothing is added to ``plan``.
        """
        snapshot = self.snapshot
        dupe_ops, dupe_saved = _set_delete_duplicates(snapshot, plan, self.results)
        move_ops, move_saved = _set_move_merge(snapshot, plan, self.results)
        hygiene_ops = _set_restructure(snapshot, plan, self.results)
        return [
            ProposalSet(SET_DELETE_DUPLICATES, dupe_ops, len(dupe_ops), dupe_saved),
            ProposalSet(SET_MOVE_MERGE, move_ops, len(move_ops), move_saved),
            ProposalSet(SET_RESTRUCTURE, hygiene_ops, len(hygiene_ops), 0),
        ]


class _StopProxy:
    """Expose a ``stop() -> bool`` predicate as the ``is_set()`` interface
    that :func:`duplitree.dupes.find_duplicates` expects for its stop
    event."""

    def __init__(self, stop: Callable[[], object]) -> None:
        self._stop = stop

    def is_set(self) -> bool:
        return bool(self._stop())


def _error_text(exc: Exception) -> str:
    """``Name: message`` text of an exception, like the snapshot errors."""
    return f"{type(exc).__name__}: {exc}"


def run_analysis(
    snapshot: "Snapshot",
    *,
    stages: "list[str] | tuple[str, ...] | None" = None,
    progress: Callable[[str, int, int], None] | None = None,
    stop: Callable[[], bool] | None = None,
    on_stage_done: Callable[[str, object], None] | None = None,
) -> AnalysisResult:
    """Run the requested analysis stages on ``snapshot`` in sequence.

    ``stages`` is a subset of :data:`STAGES` (``None`` runs all of them);
    the stages run in the canonical order regardless of the order given,
    and an unknown stage name raises :class:`ValueError` before any stage
    runs.  A stage that raises is recorded in the result's ``failures``
    (with its error text) and the remaining stages still run; when the
    ``stop`` predicate returns true, the run is cancelled: the current
    ``dupes`` pass stops through it, and no later stage is started
    (``cancelled`` is set on the result).  ``progress(stage, done, total)``
    is called with ``(stage, 0, 1)`` before each stage and ``(stage, 1, 1)``
    after it finished; the ``dupes`` stage reports its own progress under
    its stage name as well.  ``on_stage_done(stage, result)`` is invoked
    after every stage that finished without an error.

    The analysis is read-only: nothing on disk is changed and nothing is
    added to any plan.
    """
    if stages is None:
        selected = list(STAGES)
    else:
        names = set(stages)
        for name in names:
            if name not in STAGES:
                raise ValueError(
                    f"unknown stage {name!r}; expected one of {STAGES}"
                )
        selected = [name for name in STAGES if name in names]

    result = AnalysisResult(snapshot=snapshot)
    if stop is not None and stop():
        result.cancelled = True
        return result

    stop_event = None if stop is None else _StopProxy(stop)
    for stage in selected:
        if progress is not None:
            progress(stage, 0, 1)
        try:
            value = _run_stage(stage, snapshot, result, stop_event, progress)
        except Exception as exc:
            if stop is not None and stop():
                result.cancelled = True
                break
            result.failures[stage] = _error_text(exc)
            continue
        result.results[stage] = value
        if progress is not None:
            progress(stage, 1, 1)
        if on_stage_done is not None:
            on_stage_done(stage, value)
        if stop is not None and stop():
            result.cancelled = True
            break
    return result


def _run_stage(
    stage: str,
    snapshot: "Snapshot",
    result: AnalysisResult,
    stop_event: _StopProxy | None,
    progress: Callable[[str, int, int], None] | None,
) -> object:
    """Run one stage and return its raw result.

    ``folderdupes`` needs the ``dupes`` result of this run; when that is
    missing (the stage failed or was not selected) it raises instead of
    running without the content groups it relies on.
    """
    if stage == "dupes":
        if progress is None:
            return find_duplicates(snapshot, stop=stop_event, cache=False)
        return find_duplicates(
            snapshot,
            progress=lambda done, total: progress("dupes", done, total),
            stop=stop_event,
            cache=False,  # the analysis stays read-only: no hash cache writes
        )
    if stage == "folderdupes":
        dupes = result.results.get("dupes")
        if dupes is None:
            raise RuntimeError(
                "skipped: the dupes stage did not produce a result"
            )
        return find_folder_duplicates(snapshot, dupes)
    if stage == "hygiene":
        return propose_hygiene(snapshot)
    if stage == "similar":
        return SimilarResult(
            folders=tuple(find_similar_folders(snapshot)),
            files=tuple(find_similar_files(snapshot)),
        )
    raise ValueError(f"unknown stage {stage!r}; expected one of {STAGES}")


def _drop_conflicting(
    snapshot: "Snapshot", plan: "Plan | None", ops: list[Operation]
) -> list[Operation]:
    """Return the operations of ``ops`` that keep ``plan`` conflict-free.

    Mirrors the validation of
    :func:`duplitree.proposals.propose_dupe_removals`: the combined plan
    (``plan`` plus the pending operations) is repeatedly built with
    :func:`duplitree.vtree.build`, and operations that create a conflict
    are dropped until the remainder builds cleanly (dropping one operation
    may unconflict a later one).
    """
    if not ops:
        return []
    base = plan if plan is not None else Plan()
    pending = list(ops)
    while True:
        combined = Plan()
        combined.add_many(list(base) + pending)
        conflicted = {
            conflict.op_id for conflict in build(snapshot, combined).conflicts
        }
        remaining = [op for op in pending if op.id not in conflicted]
        if len(remaining) == len(pending):
            break  # this pass dropped nothing; the remainder is clean
        pending = remaining
    return pending


def _copy_like(path: str) -> bool:
    """True if the folder name or any of its ancestor names looks like a
    copy or backup location.

    Unlike :func:`duplitree.proposals.in_copy_folder`, which ignores the
    last path segment, the folder's own name is considered here.
    """
    segments = [segment.casefold() for segment in path.split("/") if segment]
    return any(
        any(marker in segment for marker in _COPY_MARKERS)
        for segment in segments
    )


def _folder_sides(match: "FolderMatch") -> tuple[str, str]:
    """``(keeper, copy)`` sides of a folder duplicate match.

    The keeper is the side whose path is not named like a copy or backup
    (if exactly one side is); then the side with more files that exist on
    its side only; then the path that comes first in ``str.casefold``
    order (``match.a``).
    """
    a, b = match.a, match.b
    a_copy, b_copy = _copy_like(a), _copy_like(b)
    if a_copy != b_copy:
        return (a, b) if b_copy else (b, a)
    if match.only_a != match.only_b:
        return (a, b) if match.only_a > match.only_b else (b, a)
    return a, b


def _similar_sides(pair: "SimilarPair") -> tuple[str, str]:
    """``(keeper, copy)`` sides of a similar folder pair (no file counts
    are known here, so the tie-break is the path order)."""
    a, b = pair.a, pair.b
    a_copy, b_copy = _copy_like(a), _copy_like(b)
    if a_copy != b_copy:
        return (a, b) if b_copy else (b, a)
    return a, b


def _set_delete_duplicates(
    snapshot: "Snapshot", plan: "Plan | None", results: dict[str, object]
) -> tuple[list[Operation], int]:
    """Removals of the exact duplicates (builder of ``proposals.py``, which
    already validates against ``plan`` and keeps the last surviving copy)."""
    if "dupes" not in results:
        return [], 0
    ops = propose_dupe_removals(snapshot, results["dupes"], plan=plan)
    return ops, summary(ops, snapshot)["bytes_freed"]


def _set_move_merge(
    snapshot: "Snapshot", plan: "Plan | None", results: dict[str, object]
) -> tuple[list[Operation], int]:
    """Merges for the folder duplicates and the similar folder pairs.

    Every folder duplicate yields one ``merge_folder`` operation (the copy
    side is merged into the keeper side).  The similar stage contributes a
    merge only for folder pairs whose names are identical after
    normalization (``score == 1.0``) and which the folder duplicate stage
    did not already cover.  Operations that conflict with ``plan`` or with
    each other are dropped; a merge that would lose a file (a name clash
    in the target) conflicts and is dropped as well, never executed.
    """
    ops: list[Operation] = []
    saved_by_id: dict[str, int] = {}
    covered: set[tuple[str, str]] = set()
    matches = results.get("folderdupes")
    if matches:
        for match in matches:
            keeper, copy = _folder_sides(match)
            ops.append(Operation(
                "merge_folder", copy, keeper,
                stage="folderdupes", source="rule", status="proposed",
                reason=(
                    f"Duplicate folder: '{copy}' is merged into '{keeper}'."
                ),
                confidence=(
                    _CONFIDENCE_IDENTICAL
                    if match.identical
                    else _CONFIDENCE_PARTIAL
                ),
            ))
            saved_by_id[ops[-1].id] = match.shared_bytes
            covered.add((copy, keeper))
    similar = results.get("similar")
    if similar is not None:
        for pair in similar.folders:
            if pair.score < 1.0:
                continue  # only identical names after normalization
            keeper, copy = _similar_sides(pair)
            if (copy, keeper) in covered:
                continue  # already offered as a folder duplicate
            ops.append(Operation(
                "merge_folder", copy, keeper,
                stage="similar", source="rule", status="proposed",
                reason=(
                    f"Similar folder names: '{copy}' is merged into "
                    f"'{keeper}'."
                ),
                confidence=_CONFIDENCE_SIMILAR,
            ))
            saved_by_id[ops[-1].id] = 0
    ops = _drop_conflicting(snapshot, plan, ops)
    saved = sum(saved_by_id[op.id] for op in ops)
    return ops, saved


def _set_restructure(
    snapshot: "Snapshot", plan: "Plan | None", results: dict[str, object]
) -> list[Operation]:
    """The hygiene operations as produced by the stage, re-validated
    against ``plan``: an operation whose source the plan already removed
    or moved away conflicts and is dropped."""
    ops = list(results.get("hygiene", []))
    return _drop_conflicting(snapshot, plan, ops)


def badges(result: AnalysisResult) -> dict[str, set[str]]:
    """Mark the paths of the single tree with the stages' findings.

    Returns a mapping from snapshot-relative path to the set of stage
    marks: ``dup`` for every file of a duplicate group, ``folderdup`` for
    both folders of every folder duplicate match, ``hygiene`` for the
    source of every hygiene operation, and ``similar`` for both paths of
    every similar folder or file pair.  Paths are marked only when the
    corresponding stage finished successfully; the function proposes
    nothing.
    """
    marks: dict[str, set[str]] = {}

    def mark(path: str, label: str) -> None:
        marks.setdefault(path, set()).add(label)

    dupes = result.results.get("dupes")
    if dupes is not None:
        for group in dupes.groups:
            for path in group.paths:
                mark(path, "dup")
    matches = result.results.get("folderdupes")
    if matches:
        for match in matches:
            mark(match.a, "folderdup")
            mark(match.b, "folderdup")
    hygiene = result.results.get("hygiene")
    if hygiene:
        for op in hygiene:
            mark(op.src, "hygiene")
    similar = result.results.get("similar")
    if similar is not None:
        for pair in similar.folders:
            mark(pair.a, "similar")
            mark(pair.b, "similar")
        for pair in similar.files:
            mark(pair.a, "similar")
            mark(pair.b, "similar")
    return marks
