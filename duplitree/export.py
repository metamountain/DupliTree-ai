"""Export of the duplicate groups of a snapshot database.

This module turns the duplicate groups of a snapshot into plain rows that
can be written to stdout or a file as CSV or JSON.  It is the data source
of the ``duplitree export-dupes`` command.

The groups come from :func:`duplitree.dupes.find_duplicates`, the
duplicate definition of the codebase: files of identical content, proven
by a full blake2b digest within one size bucket.  The snapshot database
is only ever read: the finder runs with the hash cache disabled, so no
``hashes`` table is created or updated and nothing else of the database is
touched.  The scanned files themselves are read (never modified) to
compute the digests; a file that no longer exists or is unreadable drops
out of its group, as in :mod:`duplitree.dupes`.

Only the standard library is used: ``csv``, ``json``, and the sibling
modules :mod:`duplitree.dupes` and :mod:`duplitree.snapshot`.
"""

from __future__ import annotations

import csv
import json
from typing import IO

from duplitree.dupes import find_duplicates
from duplitree.snapshot import Snapshot

__all__ = ["COLUMNS", "duplicate_rows", "write_csv", "write_json"]

#: Column order of the CSV output and key set of every row dict.
COLUMNS = ("group_id", "hash", "size", "path", "wasted_bytes")


def duplicate_rows(db_path: str, min_size: int = 1) -> list[dict]:
    """One row per file of a duplicate group of the snapshot at ``db_path``.

    The groups come from :func:`duplitree.dupes.find_duplicates` (identical
    content, full blake2b digest, hash cache disabled so the database stays
    read-only) run with the given ``min_size`` in bytes (``0`` also groups
    empty files; negative values raise :class:`ValueError`, like the
    finder).  The rows follow the finder's group order, which is wasted
    bytes descending, then digest, and inside a group the finder's path
    order (casefold-sorted), so the rows are sorted by the group's wasted
    bytes descending.

    Every row is a dict with the keys of :data:`COLUMNS`: ``group_id`` (1
    based, in that order), ``hash`` (the group's blake2b digest), ``size``
    (the shared file size in bytes), ``path`` (relative to the snapshot
    root, ``/`` separated), and ``wasted_bytes`` (``size * (copies - 1)``,
    the group's redundant bytes, repeated on every row of the group).
    """
    with Snapshot(db_path) as snapshot:
        result = find_duplicates(snapshot, min_size=min_size, cache=False)
        rows: list[dict] = []
        for group_id, group in enumerate(result.groups, start=1):
            wasted = group.size * (len(group.paths) - 1)
            for path in group.paths:
                rows.append(
                    {
                        "group_id": group_id,
                        "hash": group.digest,
                        "size": group.size,
                        "path": path,
                        "wasted_bytes": wasted,
                    }
                )
        return rows


def write_csv(rows: list[dict], target: IO[str]) -> None:
    """Write ``rows`` to ``target`` as CSV with a header line.

    The line break is ``\n`` (the caller opens file targets with
    ``newline=""``); fields containing special characters are quoted by
    the CSV dialect, and every row carries the :data:`COLUMNS` keys in
    that order.
    """
    writer = csv.writer(target, lineterminator="\n")
    writer.writerow(COLUMNS)
    for row in rows:
        writer.writerow([row[column] for column in COLUMNS])


def write_json(rows: list[dict], target: IO[str]) -> None:
    """Write ``rows`` to ``target`` as a JSON array of row objects.

    ``ensure_ascii=False`` keeps umlauts and other non-ASCII file names
    readable; the document ends with a newline.
    """
    target.write(json.dumps(rows, ensure_ascii=False, indent=2))
    target.write("\n")
