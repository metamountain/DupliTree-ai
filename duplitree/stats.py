"""Statistics for size-tree views over a snapshot.

This module is the read-only statistics layer of Duplitree AI and has no
Qt dependency.  All functions take a :class:`duplitree.snapshot.Snapshot`
plus an optional relative sub-path (``""`` is the scan root, ``/``- or
``\\``-separated) and compute their numbers in a single pass over
``iter_entries`` filtered by that prefix.  The prefix is resolved to a
folder by entry id, never by a casefolded string: the exact path is
tried first, then a unique casefolded match, so folders that only differ
by letter case still match (as on Windows) while distinct directories
such as ``Straße`` and ``Strasse`` are never merged.

* :func:`age_histogram` - file counts and bytes in fixed age buckets
  (size-tree style), measured against ``now`` (the current time unless
  passed explicitly),
* :func:`type_breakdown` - files and bytes per file extension (the part
  after the last dot, casefolded; ``.tar.gz`` counts as ``gz``), files
  without an extension under ``"(none)"``, everything beyond the top N
  grouped as ``"Others"``,
* :func:`top_files` - the N largest, oldest, or newest files,
* :func:`folder_table` - one :class:`FolderRow` per direct child of a
  folder with its recursive files, subfolders, and bytes, its share of
  the folder's total bytes, and the newest/oldest file below it.

Directories are never counted as files (their size is 0); a sub-path that
does not exist, or that names a file, simply yields empty results.

Only the standard library is used: ``os`` and ``time``.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

from duplitree.snapshot import Entry, Snapshot

__all__ = [
    "AGE_BUCKETS",
    "NO_EXT",
    "OTHERS",
    "FolderRow",
    "age_histogram",
    "type_breakdown",
    "top_files",
    "folder_table",
]

_SECONDS_PER_DAY = 86400.0
_YEAR_DAYS = 365.25

#: Average month length in days (for age buckets; exact calendar arithmetic
#: would need a reference date the snapshot does not store).
MONTH_DAYS = 30.44

#: Age buckets, oldest-first boundaries: a file of ``age`` days goes
#: into the first bucket whose upper bound is above ``age`` (negative ages
#: and the open-ended last bucket included).
AGE_BUCKETS = (
    ("<1 month", MONTH_DAYS),
    ("<6 months", 6 * MONTH_DAYS),
    ("<1 year", _YEAR_DAYS),
    ("<2 years", 2 * _YEAR_DAYS),
    ("<5 years", 5 * _YEAR_DAYS),
    ("<10 years", 10 * _YEAR_DAYS),
    (">=10 years", None),
)

#: Label for files without an extension.
NO_EXT = "(none)"

#: Label for extensions that did not make it into the top N.
OTHERS = "Others"


@dataclass(frozen=True)
class FolderRow:
    """One direct child of a folder with its recursive numbers.

    ``entry`` is the child itself (a file or folder); ``files`` and
    ``bytes`` count the child itself when it is a file, otherwise the
    recursive totals below it; ``folders`` counts recursive subfolders
    below it (0 for a file); ``share`` is its bytes as a percentage of
    the folder's total bytes (0.0 for an empty folder); ``newest`` and
    ``oldest`` are the max/min mtime of the files below it, ``None``
    when there is none.
    """

    entry: Entry
    files: int
    folders: int
    bytes: int
    share: float
    newest: float | None
    oldest: float | None


def _normalize_path(path: str) -> str:
    """Relative, ``/``-separated path without leading/trailing separators."""
    return "/".join(segment for segment in str(path).replace("\\", "/").split("/")
                    if segment)


def _resolve_prefix(snapshot: Snapshot, path: str) -> int | None:
    """Entry id of the folder at ``path``, or ``None`` when ambiguous.

    The requested folder is identified by its entry id, never by a
    casefolded string: the exact relative path is tried first (so
    ``/``- and ``\\``-separated spellings and different letter case still
    match), and a casefolded match is only accepted when it is unique.
    Two distinct directories that casefold to the same string (for
    example ``Straße`` and ``Strasse``) therefore stay separate, and a
    query that matches both of them yields ``None``.  A path that names
    a file, or that does not exist, also yields ``None``.
    """
    normalized = _normalize_path(path)
    if normalized == "":
        return snapshot.root_id
    entry = snapshot.by_path(normalized)
    if entry is not None:
        return entry.id if entry.is_dir else None
    # No exact entry: accept a unique casefolded match only.
    wanted = normalized.casefold()
    matches = {
        e.id
        for e in snapshot.iter_entries()
        if e.is_dir and e.path.casefold() == wanted
    }
    if len(matches) == 1:
        return next(iter(matches))
    return None


def _age_index(age_days: float) -> int:
    """Index of the age bucket that ``age_days`` falls into."""
    for index, (_label, upper) in enumerate(AGE_BUCKETS):
        if upper is None or age_days < upper:
            return index
    return len(AGE_BUCKETS) - 1


def _extension(name: str) -> str:
    """Extension of ``name`` without leading dot, casefolded; NO_EXT if none.

    Only the last extension counts (``archive.tar.gz`` -> ``gz``); a leading
    dot of a dotfile (``.gitignore``) does not start an extension.
    """
    _root, ext = os.path.splitext(name)
    if not ext:
        return NO_EXT
    return ext[1:].casefold()


def age_histogram(
    snapshot: Snapshot, path: str = "", *, now: float | None = None,
) -> list[tuple[str, int, int]]:
    """Age of the files below ``path`` as ``(label, files, bytes)`` rows.

    All seven :data:`AGE_BUCKETS` are always returned, in order, with
    zero counts for empty buckets.  Age is measured in days against
    ``now`` (epoch seconds, the current time when omitted); files with a
    future mtime fall into the youngest bucket.
    """
    if now is None:
        now = time.time()
    files = [0] * len(AGE_BUCKETS)
    nbytes = [0] * len(AGE_BUCKETS)
    folder_id = _resolve_prefix(snapshot, path)
    if folder_id is not None:
        # Entries are in parent-before-child order, so the set of entries
        # inside the prefix folder grows as the single pass runs.
        inside = {folder_id}
        for entry in snapshot.iter_entries():
            if entry.id == folder_id or entry.parent_id is None:
                continue
            if entry.parent_id in inside:
                inside.add(entry.id)
            if entry.is_dir or entry.parent_id not in inside:
                continue
            index = _age_index((now - entry.mtime) / _SECONDS_PER_DAY)
            files[index] += 1
            nbytes[index] += entry.size
    return [(label, f, b) for (label, _upper), f, b in zip(AGE_BUCKETS, files, nbytes)]


def type_breakdown(
    snapshot: Snapshot, path: str = "", top: int = 20,
) -> list[tuple[str, int, int]]:
    """Files and bytes per extension below ``path`` as ``(ext, files, bytes)``.

    Rows are sorted by bytes (then files) descending; at most ``top``
    extensions are returned, and the remainder is aggregated into a final
    ``OTHERS`` row (omitted when everything fits).  ``top < 0`` raises
    :class:`ValueError`; ``top = 0`` returns a single ``OTHERS`` row
    covering all extensions.
    """
    if top < 0:
        raise ValueError(f"top must be >= 0, got {top}")
    totals: dict[str, list[int]] = {}
    folder_id = _resolve_prefix(snapshot, path)
    if folder_id is not None:
        inside = {folder_id}
        for entry in snapshot.iter_entries():
            if entry.id == folder_id or entry.parent_id is None:
                continue
            if entry.parent_id in inside:
                inside.add(entry.id)
            if entry.is_dir or entry.parent_id not in inside:
                continue
            bucket = totals.setdefault(_extension(entry.name), [0, 0])
            bucket[0] += 1
            bucket[1] += entry.size
    if not totals:
        return []
    ranked = sorted(
        totals.items(),
        key=lambda item: (-item[1][1], -item[1][0], item[0]),
    )
    rows = [(ext, files, nbytes) for ext, (files, nbytes) in ranked[:top]]
    rest = ranked[top:]
    if rest:
        rows.append((
            OTHERS,
            sum(bucket[0] for _ext, bucket in rest),
            sum(bucket[1] for _ext, bucket in rest),
        ))
    return rows


def top_files(
    snapshot: Snapshot, path: str = "", n: int = 100,
    by: str = "size",
) -> list[Entry]:
    """The ``n`` files below ``path``, sorted by ``by``.

    ``by`` is one of ``"size"`` (largest first), ``"oldest"`` (lowest
    mtime first), or ``"newest"`` (highest mtime first); any other value
    raises :class:`ValueError`.  Ties keep a stable case-insensitive path
    order.  ``n < 0`` raises :class:`ValueError`.
    """
    if by == "size":
        def key(entry):
            return (-entry.size, entry.path.casefold())
    elif by == "oldest":
        def key(entry):
            return (entry.mtime, entry.path.casefold())
    elif by == "newest":
        def key(entry):
            return (-entry.mtime, entry.path.casefold())
    else:
        raise ValueError(
            f"unknown by mode {by!r} (expected 'size', 'oldest' or 'newest')"
        )
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    folder_id = _resolve_prefix(snapshot, path)
    files: list[Entry] = []
    if folder_id is not None:
        inside = {folder_id}
        for entry in snapshot.iter_entries():
            if entry.id == folder_id or entry.parent_id is None:
                continue
            if entry.parent_id in inside:
                inside.add(entry.id)
            if not entry.is_dir and entry.parent_id in inside:
                files.append(entry)
    files.sort(key=key)
    return files[:n]


def folder_table(snapshot: Snapshot, path: str = "") -> list[FolderRow]:
    """One :class:`FolderRow` per direct child of the folder at ``path``.

    Rows are ordered like :meth:`Snapshot.children`: folders first, then
    files, each by name case-insensitively.  ``share`` is the child's
    bytes as a percentage of the folder's total bytes, rounded to two
    decimals (0.0 for an empty folder).  A ``path`` that names a file or
    does not exist yields an empty list.
    """
    folder_id = _resolve_prefix(snapshot, path)
    if folder_id is None:
        return []

    # One pass: the first entry seen per child is the child itself
    # (entries are in parent-before-child order), later ones are its
    # descendants and feed the recursive totals.  Children are identified
    # by entry id and descendants are routed to their direct child via
    # the ids of the entries already seen, so casefolded spellings of
    # distinct folders (``Straße`` / ``Strasse``) can never merge rows.
    inside = {folder_id}
    owner_of: dict[int, int] = {}   # entry id -> id of its direct child
    buckets: dict[int, list] = {}   # child id -> [files, folders, bytes, newest, oldest, entry]
    total_bytes = 0
    for entry in snapshot.iter_entries():
        if entry.id == folder_id or entry.parent_id is None:
            continue
        if entry.parent_id not in inside:
            continue
        inside.add(entry.id)
        owner = entry.id if entry.parent_id == folder_id else owner_of[entry.parent_id]
        owner_of[entry.id] = owner
        bucket = buckets.get(owner)
        if bucket is None:
            # A file child counts itself; a folder child never does, only
            # its descendants (seen later) feed its totals.
            bucket = buckets[owner] = [0, 0, 0, None, None, entry]
            if not entry.is_dir:
                bucket[0] = 1
                bucket[2] = entry.size
                total_bytes += entry.size
                bucket[3] = entry.mtime
                bucket[4] = entry.mtime
            continue
        if entry.is_dir:
            bucket[1] += 1
        else:
            bucket[0] += 1
            bucket[2] += entry.size
            total_bytes += entry.size
            if bucket[3] is None or entry.mtime > bucket[3]:
                bucket[3] = entry.mtime
            if bucket[4] is None or entry.mtime < bucket[4]:
                bucket[4] = entry.mtime

    rows = []
    for _key, (files, folders, nbytes, newest, oldest, child) in buckets.items():
        share = round(100.0 * nbytes / total_bytes, 2) if total_bytes else 0.0
        rows.append(FolderRow(child, files, folders, nbytes, share, newest, oldest))
    rows.sort(key=lambda row: (not row.entry.is_dir, row.entry.name.casefold()))
    return rows
