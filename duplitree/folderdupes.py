"""Duplicate folder finder: match folder trees by the content of their files.

This module is the folder-duplicate layer of Duplitree AI and has no Qt
dependency.  It operates on a :class:`~duplitree.snapshot.Snapshot` plus the
:class:`~duplitree.dupes.DupResult` of
:func:`~duplitree.dupes.find_duplicates` (both read-only; the scanned files
are never modified).

Grown archives often contain whole copied folder trees (``Projekt``,
``Projekt - Kopie``, ``Projekt_alt``).  :func:`find_folder_duplicates` finds
those copies by comparing, for every folder, the multiset of content
signatures of all files below it (recursive):

* a file that has at least one identical twin in ``dupes`` carries the
  group's digest as signature, so all copies count as one shared token,
* a file without a duplicate partner gets the unique token ``size:path``,
  so it still counts as "only on one side" of a match.

The similarity of two folders is the byte-weighted Jaccard index
``shared bytes / union bytes``.  Folders are only ever compared when they
share at least one token (a token -> folders index, never all-pairs);
tokens that occur in more than :data:`MAX_TOKEN_FOLDERS` candidate folders
are too common to be discriminative and generate no candidate pairs.  Only
the top-most matches are reported: if ``A`` matches ``B`` and ``A/x`` also
matches ``B/x``, only ``A``~``B`` is kept, and a folder never matches its
own ancestor or descendant.

Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from duplitree.dupes import DupResult
    from duplitree.snapshot import Snapshot

__all__ = [
    "MAX_TOKEN_FOLDERS",
    "FolderMatch",
    "find_folder_duplicates",
    "match_children",
]

#: Tokens (content digests) that occur in more than this many candidate
#: folders are too common to be discriminative (a single shared file copied
#: into thousands of folders) and generate no candidate pairs.
MAX_TOKEN_FOLDERS = 64


@dataclass(frozen=True)
class FolderMatch:
    """Two folders with similar content.

    ``a`` and ``b`` are snapshot-relative folder paths with ``a`` before
    ``b`` in ``str.casefold`` order.  ``similarity`` is the byte-weighted
    Jaccard index of the two folders' file-content signatures (``1.0`` for
    identical multisets).  ``shared_bytes`` are the bytes that occur on
    both sides, ``only_a`` / ``only_b`` the number of files that exist on
    one side only (recursive), and ``identical`` whether both folders hold
    the same multiset of content signatures (the file names may differ).
    """

    a: str
    b: str
    similarity: float
    shared_bytes: int
    only_a: int
    only_b: int
    identical: bool


def _is_ancestor(ancestor: str, descendant: str) -> bool:
    """True if ``descendant`` lies strictly below ``ancestor``."""
    if ancestor == "":
        return descendant != ""
    return descendant.startswith(ancestor + "/")


def _ancestor_paths(path: str) -> tuple[str, ...]:
    """All proper ancestor folder paths of ``path``, shallowest first."""
    parts = path.split("/")
    return tuple("/".join(parts[:i]) for i in range(len(parts)))


def _token_of(entry, group_by_path: dict[str, tuple[str, int]]) -> tuple[str, int]:
    """Content signature of one file: ``(token, size of one copy)``.

    Files with a duplicate partner in the ``dupes`` result carry their
    group's digest (``size:digest``) as token, files without one the
    unique ``size:path`` token.
    """
    info = group_by_path.get(entry.path)
    if info is not None:
        return info
    return f"{entry.size}:{entry.path}", entry.size


def find_folder_duplicates(
    snapshot: "Snapshot",
    dupes: "DupResult",
    *,
    min_similarity: float = 0.8,
    min_files: int = 2,
) -> list[FolderMatch]:
    """Find folders whose trees of file contents are (nearly) identical.

    A folder's signature is the multiset of the content signatures of all
    files below it (recursive); each folder must contain at least
    ``min_files`` files to be a candidate.  Candidates that share at least
    one signature token are compared (token -> folders index, never
    all-pairs), and every pair with a byte-weighted Jaccard similarity of
    at least ``min_similarity`` becomes a :class:`FolderMatch`.  Matches
    whose folders are an ancestor/descendant pair are dropped, and matches
    hidden below a shallower match on both sides are dropped as well (only
    the top-most copy of a tree is reported).  The result is sorted by
    ``shared_bytes`` descending, then by the folder paths.
    """
    if not 0 <= min_similarity <= 1:
        raise ValueError(f"min_similarity {min_similarity!r} must be in [0, 1]")
    if min_files < 0:
        raise ValueError(f"min_files {min_files!r} must be >= 0")

    entries = snapshot.iter_entries()
    by_id = {entry.id: entry.path for entry in entries}

    # Path of every file that has a duplicate partner: (token, size).
    group_by_path: dict[str, tuple[str, int]] = {}
    for group in dupes.groups:
        token = f"{group.size}:{group.digest}"
        for path in group.paths:
            group_by_path[path] = (token, group.size)

    # ``direct[folder]`` maps token -> number of files stored directly in
    # the folder; ``sizes[token]`` is the size of one copy of the token.
    direct: dict[str, dict[str, int]] = {}
    sizes: dict[str, int] = {}
    for entry in entries:
        if entry.is_dir:
            direct[entry.path] = {}
        else:
            token, size = _token_of(entry, group_by_path)
            sizes.setdefault(token, size)
            counts = direct[by_id[entry.parent_id]]
            counts[token] = counts.get(token, 0) + 1

    # Recursive signatures, built bottom-up (entries are parent-before-
    # child, so reversed they are children-first): a folder's signature is
    # its own files plus the rolled-up signatures of its subfolders.  It
    # maps token -> number of files carrying it, covering every file below
    # the folder.
    sigs: dict[str, dict[str, int]] = {
        path: dict(counts) for path, counts in direct.items()
    }
    for entry in reversed(entries):
        if entry.is_dir and entry.parent_id is not None:
            parent = sigs[by_id[entry.parent_id]]
            for token, count in sigs[entry.path].items():
                parent[token] = parent.get(token, 0) + count

    # Recursive file counts and byte totals per folder (from the signature).
    file_counts = {path: sum(counts.values()) for path, counts in sigs.items()}
    totals = {
        path: sum(count * sizes[token] for token, count in counts.items())
        for path, counts in sigs.items()
    }

    # Token -> candidate folders index; folders below ``min_files`` are
    # never candidates and contribute no tokens.
    index: dict[str, list[str]] = {}
    for path, counts in sigs.items():
        if file_counts[path] < min_files:
            continue
        for token in counts:
            index.setdefault(token, []).append(path)

    # Candidate pairs: only folders that share at least one token are ever
    # compared (never all-pairs); over-common tokens are skipped.
    pairs: set[tuple[str, str]] = set()
    for folders in index.values():
        if len(folders) > MAX_TOKEN_FOLDERS:
            continue
        count = len(folders)
        for i in range(count):
            first = folders[i]
            for j in range(i + 1, count):
                second = folders[j]
                pairs.add(
                    (first, second)
                    if first.casefold() <= second.casefold()
                    else (second, first)
                )

    matches: list[FolderMatch] = []
    for a, b in pairs:
        if _is_ancestor(a, b) or _is_ancestor(b, a):
            continue  # a folder never matches its own ancestor or descendant
        sig_a, sig_b = sigs[a], sigs[b]
        small, big = (sig_a, sig_b) if len(sig_a) <= len(sig_b) else (sig_b, sig_a)
        shared = 0
        shared_files = 0
        for token, count in small.items():
            other = big.get(token)
            if other is not None:
                overlap = count if count < other else other
                shared += overlap * sizes[token]
                shared_files += overlap
        union = totals[a] + totals[b] - shared
        if union == 0:
            similarity = 1.0 if sig_a == sig_b else 0.0
        else:
            similarity = shared / union
        if similarity < min_similarity:
            continue
        matches.append(
            FolderMatch(
                a=a,
                b=b,
                similarity=similarity,
                shared_bytes=shared,
                only_a=file_counts[a] - shared_files,
                only_b=file_counts[b] - shared_files,
                identical=sig_a == sig_b,
            )
        )

    # Report only the top-most matches: a match hidden below a shallower
    # match on both sides (A/x~B/x under A~B) is dropped.  Matches are
    # processed shallowest first; a match is hidden iff a kept match sits
    # on the ancestor path of both of its folders, which is found by
    # checking the (few) path prefixes of each folder against the kept
    # matches.
    by_path: dict[str, list[FolderMatch]] = {}
    kept: list[FolderMatch] = []
    ordered = sorted(matches, key=lambda m: (m.a.count("/"), m.b.count("/"),
                                             m.a, m.b))
    for match in ordered:
        # A kept match hides this one when it sits on the ancestor path of
        # both of its folders (aligned or cross-aligned, since pair sides
        # are ordered independently).
        hidden = False
        for prefix in _ancestor_paths(match.a):
            for other in by_path.get(prefix, ()):
                if _is_ancestor(other.b, match.b):
                    hidden = True
                    break
            if hidden:
                break
        if not hidden:
            for prefix in _ancestor_paths(match.b):
                for other in by_path.get(prefix, ()):
                    if _is_ancestor(other.b, match.a):
                        hidden = True
                        break
                if hidden:
                    break
        if not hidden:
            kept.append(match)
            by_path.setdefault(match.a, []).append(match)
    kept.sort(key=lambda m: (-m.shared_bytes, m.a, m.b))
    return kept


def match_children(
    snapshot: "Snapshot",
    dupes: "DupResult",
    a: str,
    b: str,
) -> list[tuple[str | None, str | None, str]]:
    """Pair the files below ``a`` and below ``b`` by content (UI diff).

    ``a`` and ``b`` may use ``/`` or ``\\`` as separator; both are
    resolved through :meth:`~duplitree.snapshot.Snapshot.by_path` and
    their canonical forward-slash paths are used for the comparison and
    for collecting the descendant files.

    Returns one ``(path_a, path_b, status)`` row per group of files that
    share a content signature (group digest for files with a duplicate
    partner, ``size:path`` token otherwise): ``path_a`` / ``path_b`` are
    snapshot-relative paths (``None`` when the group exists on the other
    side only).  The row status is chosen from the two paths present in
    the row: ``same`` when both are set, otherwise ``only_a`` /
    ``only_b`` (a padded copy row of a group that exists on both sides
    is therefore not ``same``).  Files without a duplicate partner carry
    the unique ``size:path`` token, which cannot match a file below the
    other folder, so each of them forms a single-side group.  Rows are
    sorted by the group status (``same`` first), then by group size (most
    copies first), then by the available paths (``str.casefold``); a
    group is listed once per copy pair only when one side is missing a
    copy (the shorter list is padded with ``None``).
    """
    entry_a = snapshot.by_path(a)
    entry_b = snapshot.by_path(b)
    if entry_a is None or not entry_a.is_dir:
        raise ValueError(f"not a folder in the snapshot: {a!r}")
    if entry_b is None or not entry_b.is_dir:
        raise ValueError(f"not a folder in the snapshot: {b!r}")
    # Canonical forward-slash paths of the resolved entries: the arguments
    # may use backslashes (by_path accepts both), but the stored paths use
    # "/", so equality, ancestry and descendant collection all run on the
    # canonical paths.
    a = entry_a.path
    b = entry_b.path
    if a == b:
        raise ValueError(f"cannot diff a folder with itself: {a!r}")
    if _is_ancestor(a, b) or _is_ancestor(b, a):
        raise ValueError(f"cannot diff an ancestor with its descendant: {a!r}")

    group_by_path: dict[str, tuple[str, int]] = {}
    for group in dupes.groups:
        token = f"{group.size}:{group.digest}"
        for path in group.paths:
            group_by_path[path] = (token, group.size)

    def collect(folder: str) -> dict[str, list[str]]:
        """Groups of files below ``folder``, keyed by content token."""
        groups: dict[str, list[str]] = {}
        prefix = "" if folder == "" else folder + "/"
        for entry in snapshot.iter_entries():
            if entry.is_dir or not entry.path.startswith(prefix):
                continue
            info = group_by_path.get(entry.path)
            token = info[0] if info is not None else f"{entry.size}:{entry.path}"
            groups.setdefault(token, []).append(entry.path)
        return groups

    groups_a = collect(a)
    groups_b = collect(b)
    rows: list[tuple[str, int, list[str], list[str]]] = []
    for token in set(groups_a) | set(groups_b):
        list_a = sorted(groups_a.get(token, ()), key=str.casefold)
        list_b = sorted(groups_b.get(token, ()), key=str.casefold)
        if list_a and list_b:
            status = "same"
        elif list_a:
            status = "only_a"
        else:
            status = "only_b"
        rows.append((status, max(len(list_a), len(list_b)), list_a, list_b))

    # "same" first, then the groups with the most copies, then by path.
    status_rank = {"same": 0, "only_a": 1, "only_b": 2}
    rows.sort(
        key=lambda row: (
            status_rank[row[0]],
            -row[1],
            (row[2][0] if row[2] else row[3][0]),
        )
    )

    result: list[tuple[str | None, str | None, str]] = []
    for status, _copies, list_a, list_b in rows:
        for i in range(max(len(list_a), len(list_b))):
            path_a = list_a[i] if i < len(list_a) else None
            path_b = list_b[i] if i < len(list_b) else None
            # The row status is derived from the paths actually present
            # in the row: a padded copy row of a group that exists on
            # both sides is "only_a"/"only_b", not "same".
            if path_a is not None and path_b is not None:
                row_status = "same"
            elif path_a is not None:
                row_status = "only_a"
            else:
                row_status = "only_b"
            result.append((path_a, path_b, row_status))
    return result
