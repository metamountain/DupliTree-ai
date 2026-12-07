"""Duplicate file finder: group identical files of a snapshot by hash.

This module is the duplicate-detection layer of Duplitree AI and has no
Qt dependency.  It operates on a :class:`~duplitree.snapshot.Snapshot`
(the scan layer, ``duplitree.snapshot``) and never modifies, moves, or
deletes the scanned files: it only reads them.

:func:`find_duplicates` works in three cheap-to-expensive passes:

1. group the files by size (files below ``min_size`` and sizes that occur
   only once are dropped),
2. hash the first :data:`PARTIAL_SIZE` bytes of every candidate with
   ``blake2b(digest_size=16)`` and keep the sub-groups that still
   collide (the prefix is only a pre-filter: files of different sizes
   never share a sub-group),
3. for the remaining candidates of more than :data:`PARTIAL_SIZE` bytes,
   hash the whole file in 1 MiB chunks (smaller files reuse the partial
   hash, which already covers their full content) and keep the groups of
   two or more files with equal digests.

The hashing itself runs in the native scanner module
(``_duplitree_scan.hash_files``): the candidates that the cache does not
serve are hashed on a bounded pool of worker threads. The module is a hard
dependency — a missing ``_duplitree_scan`` is an import error, there is
no Python fallback.  The grouping and the cache handling stay in
Python (standard library only).

A file that cannot be read (for example deleted after the scan) is
recorded as ``(relative path, message)`` in the result's ``errors`` list
and skipped.

An optional hash cache speeds up repeated runs: the digests of the files
that were actually hashed are stored in a ``hashes`` table of the
snapshot database (own connection, one transaction at the end, also on
cancel).  A cached row is trusted only while size and mtime match.
Limitation: a file whose content changed while keeping the exact same
size and mtime is detected as unchanged and serves its stale hashes
until it is touched, and the cache survives rescans.  Results are
therefore candidates only: the executor must compare the files byte by
byte right before it removes or replaces anything.  Run with
``cache=False`` to bypass the cache (it neither reads nor writes the
table).
"""

from __future__ import annotations

import sqlite3
import threading
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import _duplitree_scan  # hard dependency: the only hashing backend

from duplitree.execute.paths import abs_path

if TYPE_CHECKING:
    from duplitree.snapshot import Snapshot

__all__ = [
    "PARTIAL_SIZE",
    "PROGRESS_INTERVAL",
    "DupGroup",
    "DupResult",
    "DupesCancelled",
    "find_duplicates",
]

#: Size of the prefix (bytes) hashed to rule most candidates out early.
PARTIAL_SIZE = 64 * 1024

#: Number of size-collision candidates between progress callbacks.
PROGRESS_INTERVAL = 50

#: Worker threads of the native hash pool: prefix reads are seek-bound
#: and whole reads throughput-bound, so four threads already saturate a
#: typical drive (the pool is bounded at eight on the Rust side).
HASH_WORKERS = 4

#: Executed when the cache is enabled and the table does not exist yet.
_CREATE_HASHES = (
    "CREATE TABLE IF NOT EXISTS hashes ("
    "path TEXT PRIMARY KEY, "
    "size INTEGER NOT NULL, "
    "mtime REAL NOT NULL, "
    "partial TEXT NOT NULL, "
    "full TEXT NOT NULL)"
)


class DupesCancelled(Exception):
    """Raised when the stop event is set while finding duplicates."""


@dataclass(frozen=True)
class DupGroup:
    """Files with identical content.

    ``size`` is the size in bytes (shared by all members).  ``digest`` is
    the ``blake2b(digest_size=16)`` hex digest of the complete file; for
    files of at most :data:`PARTIAL_SIZE` bytes the partial prefix hash
    already covers the whole file and is used as the digest.  ``paths``
    holds the members' snapshot-relative paths, sorted with
    ``str.casefold``.
    """

    size: int
    digest: str
    paths: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "paths", tuple(sorted(self.paths, key=str.casefold))
        )


@dataclass
class DupResult:
    """Outcome of :func:`find_duplicates`.

    ``groups`` is sorted by wasted bytes (largest first), then by digest.
    ``errors`` holds ``(relative path, message)`` pairs for files that
    could not be read.  ``files_hashed`` counts the files hashed during
    this run (files served from the cache do not count), and
    ``bytes_read`` the bytes read from disk while hashing them.
    """

    groups: list[DupGroup]
    errors: list[tuple[str, str]]
    files_hashed: int
    bytes_read: int

    @property
    def wasted_bytes(self) -> int:
        """Redundant bytes: per group, ``size * (copies - 1)``."""
        return sum(group.size * (len(group.paths) - 1) for group in self.groups)


def _flush_cache(
    conn: sqlite3.Connection | None, rows: dict[str, tuple[int, float, str, str]]
) -> None:
    """Write the newly computed hash rows in one transaction.

    Best effort: a failure (for example a locked database) only loses the
    cache update, never the duplicate result, so it is swallowed.
    """
    if conn is None or not rows:
        return
    try:
        conn.execute("BEGIN")
        conn.executemany(
            "INSERT INTO hashes (path, size, mtime, partial, full) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(path) DO UPDATE SET "
            "size = excluded.size, mtime = excluded.mtime, "
            "partial = excluded.partial, full = excluded.full",
            [(path,) + values for path, values in rows.items()],
        )
        conn.execute("COMMIT")
    except sqlite3.Error:
        try:
            conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass


def _hash_batch(root, entries, stop):
    """Yield complete cache rows and read errors before propagating a stop."""
    paths = [abs_path(root, entry.path) for entry in entries]
    prefixes, raised = _duplitree_scan.hash_files(paths, True, HASH_WORKERS, stop_event=stop)
    large_paths = [path for path, entry, (digest, _, _) in zip(paths, entries, prefixes)
                   if digest is not None and entry.size > PARTIAL_SIZE]
    whole = iter(())
    if large_paths and raised is None:
        rows, raised = _duplitree_scan.hash_files(large_paths, False, HASH_WORKERS, stop_event=stop)
        whole = iter(rows)
    cancelled = False
    for entry, (partial, read, error) in zip(entries, prefixes):
        full = partial
        if partial is not None and entry.size > PARTIAL_SIZE:
            full, extra, error = next(whole, (None, 0, None))
            read += extra
        if full is None and error is None:
            cancelled = True
        else:
            yield entry, partial, full, read, error
    if raised is not None:
        raise raised
    if cancelled:
        raise DupesCancelled("duplicate search stopped before completion")


def find_duplicates(
    snapshot: "Snapshot",
    *,
    min_size: int = 1,
    progress: Callable[[int, int], None] | None = None,
    stop: threading.Event | None = None,
    cache: bool = True,
) -> DupResult:
    """Find groups of identical files in a snapshot.

    The files of the snapshot are compared without modification; only
    their contents are read.  ``min_size`` is the smallest file size
    considered (``min_size=0`` also groups empty files; negative values
    are rejected with :class:`ValueError`).

    The hashing passes run in the native scanner module on a pool of
    :data:`HASH_WORKERS` threads. The calling thread reports
    ``progress(done, total)`` every :data:`PROGRESS_INTERVAL` candidates
    and at the end, including cache hits. If the ``stop`` event is set,
    :class:`DupesCancelled` is raised between files; the digests computed
    so far are still flushed to the cache (if enabled).

    With ``cache=True`` the digests of this run are written to the
    ``hashes`` table of the snapshot database in one transaction at the
    end (also on cancel), and rows whose size and mtime match an entry
    are reused instead of re-reading the file.  Limitation: the cache
    trusts size and mtime only, so content that changed with unchanged
    size and mtime is not detected.  ``cache=False`` neither reads nor
    creates the table.
    """
    if min_size < 0:
        raise ValueError(f"min_size {min_size!r} must be >= 0")

    # Pass 1: group files by size; drop files below min_size and sizes
    # that occur only once (they cannot have a duplicate).
    by_size: dict[int, list] = defaultdict(list)
    for entry in snapshot.iter_entries():
        if entry.is_dir or entry.size < min_size:
            continue
        by_size[entry.size].append(entry)
    candidates = [
        entry for entries in by_size.values() if len(entries) > 1 for entry in entries
    ]

    total = len(candidates)
    batch_size = PROGRESS_INTERVAL if progress is not None or stop is not None else max(1, total)
    root = snapshot.root
    to_write = {}
    paths_by_digest = defaultdict(list)
    errors = []
    files_hashed = 0
    bytes_read = 0
    cache_conn = sqlite3.connect(snapshot.db_path, isolation_level=None) if cache else None
    try:
        cached = {}
        if cache_conn is not None:
            cache_conn.execute(_CREATE_HASHES)
            for path, size, mtime, partial, full in cache_conn.execute(
                "SELECT path, size, mtime, partial, full FROM hashes"
            ):
                cached[path] = (size, mtime, partial, full)
        for start in range(0, total, batch_size):
            if stop is not None and stop.is_set():
                raise DupesCancelled("duplicate search stopped before completion")
            batch = candidates[start:start + batch_size]
            missing = []
            for entry in batch:
                row = cached.get(entry.path)
                if row is None or row[:2] != (entry.size, entry.mtime):
                    missing.append(entry)
            if missing:
                for entry, partial, full, read, error in _hash_batch(root, missing, stop):
                    if error is not None:
                        errors.append((entry.path, error))
                        continue
                    to_write[entry.path] = (entry.size, entry.mtime, partial, full)
                    files_hashed += 1
                    bytes_read += read
            for entry in batch:
                row = to_write.get(entry.path) or cached.get(entry.path)
                if row is not None and row[:2] == (entry.size, entry.mtime):
                    paths_by_digest[(entry.size, row[2], row[3])].append(entry.path)
            if progress is not None:
                progress(start + len(batch), total)
            if stop is not None and stop.is_set():
                raise DupesCancelled("duplicate search stopped before completion")
    finally:
        if cache_conn is not None:
            _flush_cache(cache_conn, to_write)
            cache_conn.close()

    groups = [DupGroup(size, full, tuple(paths))
              for (size, _partial, full), paths in paths_by_digest.items()
              if len(paths) >= 2]
    # Largest waste first; ties (equal wasted bytes) by digest.
    groups.sort(key=lambda group: (-(group.size * (len(group.paths) - 1)),
                                   group.digest))
    return DupResult(
        groups=groups,
        errors=errors,
        files_hashed=files_hashed,
        bytes_read=bytes_read,
    )
