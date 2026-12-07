"""Folder hygiene: rule-based cleanup proposals derived from a snapshot.

This module is the folder-hygiene layer of Duplitree AI and has no Qt
dependency.  :func:`propose_hygiene` inspects a
:class:`~duplitree.snapshot.Snapshot` (read-only; the scanned files are
never modified) and returns :class:`~duplitree.plan.Operation` objects
that a plan can apply.  Every proposal carries ``stage="hygiene"``,
``source="rule"``, ``status="proposed"``, an English ``reason`` and a
confidence:

* **Empty folders** — a folder that has no child of any kind in the
  snapshot (the scanner skips ``desktop.ini`` / ``Thumbs.db``, so a
  folder that holds nothing but those files also counts as empty) yields
  a ``remove`` (confidence 0.95).  Removals are never recursive: a
  nested run of empty folders yields one proposal per childless folder.
  A folder is never proposed while the scan recorded an error for it or
  a descendant (an unread folder or a skipped link may still hold
  files), and folders that are emptied by the flattening rule are
  removed by that rule instead, so no folder is proposed twice.
  Children the scanner silently skips by name (``SKIP_DIRS``) are not
  visible to the snapshot, so a folder whose only child is such a
  skipped directory still counts as empty.
* **Single-child chains** — a folder whose only content is one
  subfolder (e.g. ``A/A/files``) is flattened (confidence 0.7): the
  subfolder's children are moved into the outer folder with ``move``
  operations; when a name is already taken in the target the whole
  level is kept instead of being flattened, and the emptied subfolder
  is removed.  A subfolder that is empty in that state is removed
  without any moves, so a run of empty folders collapses level by level
  from the leaf up (the top folder of the run is left for the next
  scan).  The innermost level of a chain is processed first, and
  every operation is computed from the state the preceding operations
  (the renames and the inner flattening levels) leave behind, so the
  proposals apply without conflicts in
  :func:`duplitree.vtree.build` (a ``merge_folder`` into an ancestor is
  rejected there and is therefore never emitted).
* **Messy names** — names with leading or trailing spaces, double
  spaces, or trailing dots yield a ``rename`` to the cleaned name
  (confidence 0.9).  A rename is skipped when it would not change the
  name or when the cleaned name is already occupied (case-insensitively)
  among the siblings or by an earlier proposal; the occupied names are
  tracked in a per-parent set that is updated with every proposal, so
  each sibling is visited once.  Folders that are removed later (by the
  flattening rule or as empty folders) are renamed as well: every later
  operation carries the cleaned path, so no source becomes stale.
* **Copy-suffix names** — names containing ``- Kopie``, ``Kopie von ``,
  `` (1)``, ``_alt``, ``_old`` or `` - Copy`` (case-insensitive) carry
  no operation; :func:`find_copy_names` lists their paths as hints for
  the other analysis stages.

The returned operations are ordered so that applying them to the
snapshot with :func:`duplitree.vtree.build` is conflict-free: renames
first (deepest first), then the flattening moves and removals (deepest
first), then the removals of childless empty folders (deepest first).

Only the standard library and the sibling modules :mod:`duplitree.plan`
and :mod:`duplitree.snapshot` are used.
"""

from __future__ import annotations

from duplitree.plan import Operation
from duplitree.snapshot import Entry, Snapshot

__all__ = [
    "COPY_SUFFIXES",
    "STAGE",
    "SOURCE",
    "clean_name",
    "find_copy_names",
    "propose_hygiene",
]

#: Stage / source fields shared by every hygiene proposal.
STAGE = "hygiene"
SOURCE = "rule"

#: Confidences of the individual hygiene rules.
CONFIDENCE_REMOVE = 0.95
CONFIDENCE_MERGE = 0.7
CONFIDENCE_RENAME = 0.9

#: Name patterns that mark a copy (compared case-insensitively, as a
#: substring of the entry name).
COPY_SUFFIXES = ("- Kopie", "Kopie von ", " (1)", "_alt", "_old", " - Copy")


def clean_name(name: str) -> str:
    """Return the cleaned form of ``name``.

    Runs of spaces are collapsed to a single space, leading spaces are
    dropped, and trailing dots (and the spaces a removed dot exposes)
    are dropped as well.  A leading dot is kept, so hidden names such as
    ``.hidden`` are unchanged.
    """
    while "  " in name:
        name = name.replace("  ", " ")
    name = name.lstrip(" ")
    while name and name[-1] in (" ", "."):
        name = name[:-1].lstrip(" ")
    return name


def find_copy_names(snapshot: Snapshot) -> list[str]:
    """Return the relative paths of entries whose names look like copies.

    An entry counts when its name contains one of :data:`COPY_SUFFIXES`
    (case-insensitive).  The root is not listed.  These names produce
    no operation; the result serves as a reason hint for the other
    analysis stages.
    """
    patterns = [pattern.casefold() for pattern in COPY_SUFFIXES]
    result: list[str] = []
    for entry in snapshot.iter_entries():
        if entry.path == "":
            continue
        lowered = entry.name.casefold()
        if any(pattern in lowered for pattern in patterns):
            result.append(entry.path)
    return result


def _siblings_by_parent(snapshot: Snapshot) -> dict[int, list[Entry]]:
    """All entries grouped by parent id (the root group holds root-level items)."""
    by_parent: dict[int, list[Entry]] = {}
    for entry in snapshot.iter_entries():
        if entry.parent_id is None:
            continue
        by_parent.setdefault(entry.parent_id, []).append(entry)
    return by_parent


def _depth(path: str) -> int:
    return path.count("/")


def _unread_paths(snapshot: Snapshot) -> set[str]:
    """Paths the scan could not fully read: every recorded error path.

    The scanner records an error for a folder it could not list, for an
    entry it could not stat, and for every link or junction it skips.
    A folder with an error on its own path or below it may still hold
    files that are missing from the snapshot, so it must never be
    proposed for removal.
    """
    return {path for path, _message in snapshot.errors()}


def _has_unread(unread: set[str], path: str) -> bool:
    """True if an unread path is ``path`` itself or a descendant of it."""
    prefix = path + "/"
    for other in unread:
        if other == path or other.startswith(prefix):
            return True
    return False


def _propose_renames(
    entries: list[Entry], by_parent: dict[int, list[Entry]]
) -> tuple[list[Operation], dict[str, str]]:
    """Propose renames for messy names, deepest first.

    A rename is skipped when the cleaned name would not change anything
    or when it is already occupied (case-insensitively) among the
    siblings or by an earlier proposal.  The occupied names are tracked
    in a per-parent set that is updated with every proposal, so each
    sibling is visited once.  Returns the operations and the new bare
    name of every renamed entry.
    """
    occupied: dict[int, set[str]] = {
        parent_id: {sibling.name.casefold() for sibling in group}
        for parent_id, group in by_parent.items()
    }
    new_names: dict[str, str] = {}
    renames: list[Operation] = []
    for entry in sorted(entries, key=lambda e: (-_depth(e.path), e.path.casefold())):
        cleaned = clean_name(entry.name)
        if not cleaned or cleaned == entry.name:
            continue
        names = occupied.setdefault(entry.parent_id, set())
        if cleaned.casefold() in names:
            # A sibling or an earlier proposal already takes the name.
            continue
        names.discard(entry.name.casefold())
        names.add(cleaned.casefold())
        new_names[entry.path] = cleaned
        renames.append(Operation(
            "rename", entry.path, cleaned,
            stage=STAGE, source=SOURCE, status="proposed",
            reason=f"Name cleaned: \"{entry.name}\" becomes \"{cleaned}\" "
                   f"(edge spaces/dots removed).",
            confidence=CONFIDENCE_RENAME,
        ))
    return renames, new_names


def _resolve_paths(entries: list[Entry], new_names: dict[str, str]) -> dict[str, str]:
    """Map every entry path to the path the renames leave behind.

    Entries are walked in id order (parents before children), so when a
    child is resolved its parent's new path is already known, whether
    the parent itself was renamed or not.  Entries that are untouched
    by the renames map to their snapshot path.
    """
    resolved: dict[str, str] = {}
    for entry in entries:
        head = entry.path.rsplit("/", 1)[0] if "/" in entry.path else ""
        new_head = resolved.get(head, head) if head else ""
        name = new_names.get(entry.path, entry.name)
        resolved[entry.path] = f"{new_head}/{name}" if new_head else name
    return resolved


def _flatten(
    entries: list[Entry],
    unread: set[str],
    resolved: dict[str, str],
) -> tuple[list[Operation], set[str]]:
    """Flatten single-child folder chains into moves and removals.

    Folders are processed from the deepest level up.  When a folder's
    only child is a subfolder, the subfolder's children are moved into
    the folder (the whole level is kept instead when a name is already
    taken in the target) and the emptied subfolder is removed.  A
    subfolder that is empty in that state is removed without any moves.
    Sources
    and targets are the paths the renames and the inner flattening
    levels leave behind, so the operations apply without conflicts in
    :func:`duplitree.vtree.build`.  Returns the operations (moves first,
    then removals) and the static paths of the removed subfolders.
    """
    entry_by_id = {e.id: e for e in entries}
    # Children of every kind: a file occupies a name as well, so it
    # counts both for the single-child check and for collision checks.
    kids: dict[int, list[int]] = {}
    # Paths as the renames leave them, for the operation sources.
    cur_path: dict[int, str] = {e.id: resolved[e.path] for e in entries}
    # Names as the renames leave them, per parent, for collision checks.
    occupied: dict[int, set[str]] = {}
    for entry in entries:
        kids.setdefault(entry.parent_id, []).append(entry.id)
        name = cur_path[entry.id].rsplit("/", 1)[-1]
        occupied.setdefault(entry.parent_id, set()).add(name.casefold())
    removed: set[int] = set()
    moves: list[Operation] = []
    removals: list[Operation] = []
    # Deepest folders first: the inner levels of a chain are flattened
    # before their outer levels, so an outer level sees the children the
    # inner levels have already moved up.
    for outer in sorted(
        (e for e in entries if e.is_dir),
        key=lambda e: (-_depth(e.path), e.path.casefold()),
    ):
        live = [cid for cid in kids.get(outer.id, []) if cid not in removed]
        if len(live) != 1 or not entry_by_id[live[0]].is_dir:
            continue  # only folders whose sole content is one subfolder
        inner = entry_by_id[live[0]]
        if _has_unread(unread, inner.path):
            # The subfolder holds unread content: it must not be merged
            # away, so it is kept in place.
            continue
        inner_children = [
            entry_by_id[cid] for cid in kids.get(inner.id, []) if cid not in removed
        ]
        # An empty subfolder (in the state the preceding operations
        # leave behind) is simply removed, without any moves.
        taken = occupied.setdefault(outer.id, set())
        # Names as the renames leave them, for the check and the targets.
        child_names = {c.id: cur_path[c.id].rsplit("/", 1)[-1]
                       for c in inner_children}
        if not taken.isdisjoint(n.casefold() for n in child_names.values()):
            continue  # a name clash would lose data: keep the subfolder
        for child in sorted(inner_children, key=lambda c: c.name.casefold()):
            moves.append(Operation(
                "move", cur_path[child.id],
                resolved[outer.path] + "/" + child_names[child.id],
                stage=STAGE, source=SOURCE, status="proposed",
                reason=f"Single level: '{child.path}' is moved to "
                       f"'{outer.path}' because '{inner.path}' "
                       f"is the only subfolder and is merged.",
                confidence=CONFIDENCE_MERGE,
            ))
        removals.append(Operation(
            "remove", cur_path[inner.id],
            stage=STAGE, source=SOURCE, status="proposed",
            reason=f"Single level: '{inner.path}' is merged into "
                   f"'{outer.path}' and removed as an empty folder.",
            confidence=CONFIDENCE_MERGE,
        ))
        # Apply the level to the simulation state so the outer levels
        # build on what these operations leave behind.
        removed.add(inner.id)
        kids[inner.id] = []
        for child in inner_children:
            kids[outer.id].append(child.id)
            new_name = child_names[child.id]
            cur_path[child.id] = resolved[outer.path] + "/" + new_name
            taken.add(new_name.casefold())
        occupied.pop(inner.id, None)
    return moves + removals, {entry_by_id[cid].path for cid in removed}


def propose_hygiene(snapshot: Snapshot) -> list[Operation]:
    """Propose hygiene operations for ``snapshot`` (see module docstring).

    The returned list is ordered for conflict-free application with
    :func:`duplitree.vtree.build`: renames (deepest first), then the
    flattening moves and removals (deepest first), then the removals of
    childless empty folders (deepest first).  Every operation after the
    renames carries the path the renames leave behind, so no source
    becomes stale.
    """
    root_id = snapshot.root_id
    by_parent = _siblings_by_parent(snapshot)
    unread = _unread_paths(snapshot)
    entries = [e for e in snapshot.iter_entries() if e.parent_id is not None]
    folders = [e for e in entries if e.is_dir and e.id != root_id]

    # -- renames: messy names to their cleaned form, deepest first ------- #
    renames, new_names = _propose_renames(entries, by_parent)
    resolved = _resolve_paths(entries, new_names)

    # -- flattening: single-child chains become moves plus removals ------ #
    flatten_ops, removed_paths = _flatten(entries, unread, resolved)

    # -- removals: childless empty folders, never below unread content --- #
    # A folder may only be removed when the snapshot lists no child of
    # any kind for it (the scanner's skip lists are not recorded, so a
    # folder holding nothing but skipped files counts as empty) and the
    # scan recorded no error on or below it.  Folders that the
    # flattening rule already removes are not proposed a second time.
    removes: list[Operation] = []
    for entry in sorted(folders, key=lambda e: (_depth(e.path), e.path.casefold())):
        if entry.path in removed_paths:
            continue  # already removed by the flattening rule
        if snapshot.stats(entry.id).files != 0:
            continue  # holds files, so it is not empty
        if _has_unread(unread, entry.path):
            continue  # unread content may hide below this folder
        if any(c.is_dir for c in by_parent.get(entry.id, [])):
            continue  # nested empty runs are removed one level at a time
        removes.append(Operation(
            "remove", resolved[entry.path],
            stage=STAGE, source=SOURCE, status="proposed",
            reason=f"Empty folder: '{entry.path}' contains "
                   f"no subfolders and no files.",
            confidence=CONFIDENCE_REMOVE,
        ))

    return renames + flatten_ops + removes
