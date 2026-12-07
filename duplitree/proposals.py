"""Duplicate removal proposals: rule-based keeper choice and remove operations.

This module turns the duplicate groups of
:func:`duplitree.dupes.find_duplicates` into plan operations for
:mod:`duplitree.plan`.  Like every other layer it never touches the scanned
files: a proposal is only a :class:`~duplitree.plan.Operation` with
``status="proposed"``, so applying the plan stays the user's decision
(:func:`duplitree.vtree.build` shows the effect, the executor runs it).

For every duplicate group exactly one file is kept (the *keeper*, chosen by
:func:`choose_keeper`) and every other copy gets a ``remove`` operation with
``stage="dupes"``, ``source="rule"`` and an English reason that names the
kept file (``"Duplicate of 05_Dokumente/x.pdf"``).  All proposals of one group
carry the same confidence: ``0.95`` when every copy has the same file name,
``0.8`` otherwise.  Groups whose size is below ``min_size`` are skipped, so
proposals for a result computed with ``find_duplicates(snap, min_size=0)``
can be restricted to files of a certain size.

Proposals are made against the *combined* plan: the operations of the plan
passed as ``plan`` (accepted and proposed alike) are applied to the
snapshot first with :func:`duplitree.vtree.build`, and a group member that
the plan already removed or moved away is ignored.  A group whose
surviving members do not all have the same size is rejected, and the keeper
of each group is chosen among the surviving members, so a proposal never
removes the last surviving copy of a group.  Before returning, the combined
plan (the given ``plan`` plus the new operations) is validated with
:func:`duplitree.vtree.build`, and operations that still create a conflict
are dropped.

:func:`summary` counts the operations and the bytes they would free, and
:func:`apply_to_plan` adds the operations to a
:class:`~duplitree.plan.Plan` as one undo step.  The returned operations
were validated against the combined plan, so adding them to that same plan
introduces no new conflicts.

Only the standard library is used: ``os`` and ``typing`` plus the sibling
modules ``dupes``, ``plan``, ``snapshot`` and ``vtree``.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from duplitree.dupes import DupResult
from duplitree.plan import Operation, Plan
from duplitree.vtree import build

if TYPE_CHECKING:
    from duplitree.snapshot import Snapshot

__all__ = [
    "COPY_FOLDERS",
    "apply_to_plan",
    "choose_keeper",
    "in_copy_folder",
    "propose_dupe_removals",
    "summary",
]

#: Substrings that mark a folder name as a copy, backup, or temporary
#: location (compared, casefolded, against the folder name).  A folder is
#: *copy-like* if any of these occurs anywhere in its name, so "Kopien", "My Backup",
#: "alt_2024", and "Temporaer" all match.  The former-documents folder
#: ``_Ehemalige`` contains none of the markers and is *not* a copy folder.
COPY_FOLDERS = ("kopie", "copy", "backup", "alt", "old", "temp", "tmp",
                "papierkorb")


def _folder_segments(path: str) -> tuple[str, ...]:
    """The folder names below the scan root; ``""`` (the root) has none.

    Paths are ``/``-separated as stored in the snapshot (``\\`` is accepted
    and normalized, like :meth:`Snapshot.by_path`); the last segment is the
    file itself and not a folder.
    """
    parts = [part for part in path.replace("\\", "/").split("/") if part]
    return tuple(parts[:-1])


def in_copy_folder(path: str) -> bool:
    """True if any folder on the path is named like a copy or backup.

    Every folder name below the scan root is compared (casefolded) against
    the substrings of :data:`COPY_FOLDERS`.  The scan root's own name is not
    visible in a relative path and therefore not considered; a file directly
    in the root is never inside a copy folder.
    """
    return any(
        any(marker in folder.casefold() for marker in COPY_FOLDERS)
        for folder in _folder_segments(path)
    )


def choose_keeper(paths: tuple[str, ...], snapshot: "Snapshot") -> str:
    """Choose the file to keep in a group of identical files.

    ``paths`` are the snapshot-relative paths of the group members (as in
    ``DupGroup.paths``, ``/``-separated) and each of them must be a file of
    ``snapshot``.  The rules are applied in this order; each rule only looks
    at the paths that survived the previous one:

    1. prefer a path that is *not* inside a copy-like folder (see
       :data:`COPY_FOLDERS`); if every path is inside one, all remain,
    2. the shallowest path (fewest ``/`` separators),
    3. the oldest modification time (the original),
    4. the smallest path in ``str.casefold`` order.

    Returns the keeper's snapshot-relative path.  An empty ``paths`` tuple
    raises :class:`ValueError`; a path missing from ``snapshot`` raises
    :class:`LookupError` before any path is returned.
    """
    if not paths:
        raise ValueError("paths must not be empty")
    mtimes = {}
    for path in paths:
        entry = snapshot.by_path(path)
        if entry is None:
            raise LookupError(f"snapshot has no file {path!r}")
        mtimes[path] = entry.mtime
    # Rule 1: paths outside copy-like folders; fall back to all paths.
    kept = [p for p in paths if not in_copy_folder(p)] or list(paths)
    # Rule 2: the shallowest of the remaining paths.
    shallowest = min(p.count("/") for p in kept)
    kept = [p for p in kept if p.count("/") == shallowest]
    # Rule 3: the oldest modification time of the remaining paths.
    oldest = min(mtimes[p] for p in kept)
    kept = [p for p in kept if mtimes[p] == oldest]
    # Rule 4: deterministic tie-break by casefold order.
    return min(kept, key=str.casefold)


def propose_dupe_removals(
    snapshot: "Snapshot",
    dupes: DupResult,
    *,
    plan: Plan | None = None,
    min_size: int = 1,
) -> list[Operation]:
    """Propose a ``remove`` for every non-keeper file of every dupe group.

    The groups of ``dupes`` are processed in their given order (largest waste
    first, as produced by :func:`duplitree.dupes.find_duplicates`); groups
    whose ``size`` is below ``min_size`` are skipped, and a negative
    ``min_size`` raises :class:`ValueError` (as in ``find_duplicates``).

    The proposals are made against the *combined* plan: ``plan`` (the
    accepted and proposed operations of the current plan, or no operations
    if it is ``None``) is applied to the snapshot first with
    :func:`duplitree.vtree.build`.  A group member that this virtual tree
    reports as removed or moved away from its origin is ignored, and a group
    whose surviving members do not all have the same size is rejected
    (it is not a duplicate group).  For each kept group, :func:`choose_keeper`
    picks the file to keep among the surviving members and every other
    surviving member yields one ``remove`` operation with ``stage="dupes"``,
    ``source="rule"``, ``status="proposed"`` and the English reason
    ``"Duplicate of <path of the keeper>"``.  Choosing the keeper among the
    surviving members means a proposal never removes the last surviving copy
    of a group.  Every operation of one group carries confidence ``0.95`` if
    all group members have the same file name (case-insensitive, as on
    Windows), else ``0.8``.

    Before returning, the combined plan (``plan`` plus the new operations)
    is validated with :func:`duplitree.vtree.build` and operations that
    still create a conflict are dropped.

    Returns the operations as a plain list (not yet in a plan); use
    :func:`apply_to_plan` to add them.  Nothing on disk is changed.
    """
    if min_size < 0:
        raise ValueError(f"min_size {min_size!r} must be >= 0")
    base_plan = plan if plan is not None else Plan()
    # Virtual tree of the current plan: for every origin path it says where
    # the file ends up (None if the plan removes it).
    virtual = build(snapshot, base_plan)
    ops: list[Operation] = []
    for group in dupes.groups:
        if group.size < min_size:
            continue
        # Keep only members that the current plan leaves at their origin;
        # members the plan removed or moved away are ignored.
        surviving = [
            path for path in group.paths
            if virtual.mapping(path) == path
        ]
        if not surviving:
            continue
        # A duplicate group can only consist of files of identical size;
        # anything else is rejected rather than partially trusted.  The
        # surviving paths are members of the snapshot (the origins of the
        # virtual tree), so by_path is always found for them.
        if len({snapshot.by_path(path).size for path in surviving}) > 1:
            continue
        keeper = choose_keeper(tuple(surviving), snapshot)
        same_name = len({os.path.basename(p).casefold()
                         for p in group.paths}) == 1
        confidence = 0.95 if same_name else 0.8
        for path in surviving:
            if path == keeper:
                continue
            ops.append(Operation(
                kind="remove",
                src=path,
                stage="dupes",
                source="rule",
                reason=f"Duplicate of {keeper}",
                confidence=confidence,
                status="proposed",
            ))
    if ops:
        # Validate the combined plan (current plan plus the new proposals)
        # and drop the proposals that create a conflict; dropping one may
        # unconflict a later proposal, so repeat until no remaining
        # proposal is the cause of a conflict.
        pending = list(ops)
        while True:
            combined = Plan()
            combined.add_many(list(base_plan) + pending)
            conflicted = {
                conflict.op_id
                for conflict in build(snapshot, combined).conflicts
            }
            dropped = [op for op in pending if op.id in conflicted]
            if not dropped:
                break
            pending = [op for op in pending if op.id not in conflicted]
        ops = pending
    return ops


def summary(ops: list[Operation], snapshot: "Snapshot") -> dict:
    """Count operations and the bytes they would free.

    Returns ``{"count": ..., "bytes_freed": ...}`` where ``count`` is the
    number of operations in ``ops`` and ``bytes_freed`` is the total size of
    the source files of the ``remove`` operations, looked up in ``snapshot``
    (other operation kinds free nothing).  A remove whose source is not in
    the snapshot frees nothing instead of failing, so a summary can be
    computed for plans that mix rule and manual operations.
    """
    freed = 0
    for op in ops:
        if op.kind != "remove":
            continue
        entry = snapshot.by_path(op.src)
        if entry is not None:
            freed += entry.size
    return {"count": len(ops), "bytes_freed": freed}


def apply_to_plan(plan: "Plan", ops: list[Operation]) -> None:
    """Add all operations to ``plan`` as one undo step.

    Convenience for building a :class:`~duplitree.plan.Plan` from the result
    of :func:`propose_dupe_removals`; with an empty ``ops`` nothing happens.
    """
    if ops:
        plan.add_many(ops)
