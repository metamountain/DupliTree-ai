"""Snapshot reuse: open an existing scan database instead of rescanning.

When a folder is opened in the app, its snapshot database lives at
the default path (``tmp/<folder name>.sqlite``, see
:func:`duplitree.cli.default_db_path`).  This module decides whether
that database can be reused: if it is readable, carries a ``root``
entry, and the stored root matches the chosen folder (compared after
``os.path.normcase(os.path.abspath(...))``), the database is opened
directly and the cached data inside it stays valid.  Otherwise -- the
database is missing, unreadable, or belongs to a different folder --
the same path has to be (re)scanned.
"""

from __future__ import annotations

import calendar
import os
import sqlite3
import time

from duplitree.cli import default_db_path
from duplitree.snapshot import root_of, ro_uri

__all__ = ["scan_date", "snapshot_for", "stored_root"]


def _meta_value(db_path: str, key: str) -> str | None:
    """The ``meta`` value of ``key`` in the database at ``db_path``.

    ``None`` when the database cannot be read or has no such entry.
    """
    try:
        conn = sqlite3.connect(ro_uri(db_path), uri=True)
        try:
            row = conn.execute(
                "SELECT value FROM meta WHERE key = ?", (key,)
            ).fetchone()
        finally:
            conn.close()
    except sqlite3.Error:
        return None
    return None if row is None else str(row[0])


def stored_root(db_path: str) -> str | None:
    """The root stored in the snapshot database at ``db_path`` (or None).

    ``None`` when the database cannot be read or carries no root entry
    (``root_of`` then indexes an empty result, hence the ``TypeError``).
    """
    try:
        conn = sqlite3.connect(ro_uri(db_path), uri=True)
        try:
            return root_of(conn)[1]
        finally:
            conn.close()
    except (sqlite3.Error, TypeError):
        return None


def scan_date(db_path: str) -> str:
    """The snapshot's scan date as ``YYYY-MM-DD HH:MM`` in local time.

    ``""`` when the metadata has no readable ``scanned_at`` entry.
    """
    value = _meta_value(db_path, "scanned_at")
    if not value:
        return ""
    try:
        ts = calendar.timegm(time.strptime(value, "%Y-%m-%dT%H:%M:%SZ"))
    except ValueError:
        return ""
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))


def snapshot_for(folder: str) -> tuple[str, bool]:
    """Default database path of ``folder`` and whether it needs scanning.

    An existing database is reused only when it is a snapshot of exactly
    this folder; otherwise the database is missing, unreadable, or from
    another root, and the same path must be (re)scanned.
    """
    db_path = default_db_path(folder)
    if not os.path.isfile(db_path):
        return db_path, True
    root = stored_root(db_path)
    if root is None:
        return db_path, True
    want = os.path.normcase(os.path.abspath(folder))
    return db_path, os.path.normcase(root) != want
