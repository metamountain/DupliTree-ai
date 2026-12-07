"""The contents of the Duplitree bin: what is in it and where it came from.

A bin root is one ``.duplitree-bin`` folder (next to a scan root, or
inside it for a volume-root scan); it holds one folder per executor run
(``<run id>``) with the run's journal.  :func:`list_bin_items` reports
every item still in the bin - its original path, its location in the bin,
the journal that moved it there (the restore goes through that
journal's run folder), its size and its last modification time.  An item
whose bin location is gone (restored, trashed or moved away) is not
reported.  :func:`bin_roots` names the bin folders of every local fixed
volume; :func:`volume_totals` reports a volume's capacity and free space
(the bin size warning compares against both).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from .journal import JOURNAL_NAME, _RECORD_STEP, _journal_records
from .migration import _is_redirect, all_volumes, remap_bin_path
from .paths import BIN_NAME, _within_abs

__all__ = ["BinItem", "bin_roots", "bin_total_size", "list_bin_items",
           "volume_totals"]


@dataclass(frozen=True)
class BinItem:
    """One item of the Duplitree bin.

    ``original`` is the path the item had before it was binned (as the
    journal recorded it), ``path`` the location it has in the bin now,
    ``journal`` the journal that journaled the move, ``size`` the bytes
    of the item (a folder: all files below it) and ``mtime`` the item's
    last modification (epoch seconds).
    """

    original: str
    path: str
    journal: str
    size: int
    mtime: float


def bin_roots(volume_or_path: str | None = None) -> list[str]:
    """The bin folders to list: ``<volume>/.duplitree-bin`` of the volume
    ``volume_or_path`` lies on, or of every local fixed volume (the
    filesystem root's bin when the platform names no volumes).

    A path that already is a bin folder (its name is :data:`BIN_NAME`,
    as the in-tree bin of a non-volume-root scan) is returned as is
    instead of being stripped to the volume's bin.
    """
    if volume_or_path is not None:
        path = os.path.abspath(volume_or_path)
        if os.path.basename(os.path.normpath(path)) == BIN_NAME:
            return [path]
        drive, _rest = os.path.splitdrive(path)
        volume = drive + os.sep if drive else os.sep
        return [os.path.join(volume, BIN_NAME)]
    return [os.path.join(v, BIN_NAME) for v in (all_volumes() or [os.sep])]


def _size_of(path: str) -> int:
    """Bytes of the item: its own size for a file, all files below it
    for a folder (an unreadable entry counts as 0)."""
    if not os.path.isdir(path):
        try:
            return os.path.getsize(path)
        except OSError:
            return 0
    total = 0
    for dirpath, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(dirpath, name))
            except OSError:
                pass
    return total


def list_bin_items(bin_root: str) -> list[BinItem]:
    """Every item still in one bin root, in run-folder order.

    A run folder is a direct, non-redirected subdirectory of the bin
    root that holds ``journal.jsonl``; its remove steps (the current
    ``"bin"`` spelling and the pre-rename ``"quarantine"`` one) name
    the items.  An item only counts when the binned location it names
    resolves inside its own run folder: a payload that escaped the bin
    (a renamed file, a journal that points elsewhere) is not listed.
    The listing is read-only: a truncated journal tail is never
    repaired (a later writer may continue it).  A missing bin folder
    yields an empty list.
    """
    if not os.path.isdir(bin_root):
        return []
    bin_root_real = os.path.realpath(bin_root)
    items: list[BinItem] = []
    for name in sorted(os.listdir(bin_root)):
        run_dir = os.path.join(bin_root, name)
        journal = os.path.join(run_dir, JOURNAL_NAME)
        # a run is a direct child of the bin root that is neither a
        # symlink nor a junction: a redirecting or nested directory is
        # not a run of this bin and is never listed
        if _is_redirect(run_dir) or not os.path.isdir(run_dir):
            continue
        run_dir_real = os.path.realpath(run_dir)
        if not _within_abs(run_dir_real, bin_root_real):
            continue
        if not os.path.isfile(journal):
            continue
        records, _problems = _journal_records(journal, repair=False)
        for record in records:
            if record.get("record") != _RECORD_STEP:
                continue
            # both spellings: pre-rename journals say "quarantine"
            if record.get("kind") not in ("bin", "quarantine"):
                continue
            if record.get("phase") != "before":
                continue
            path = record.get("dst")
            if not path:
                continue
            # only a run below the new bin folder was remapped by the
            # migration: a run kept in the pre-rename folder never
            # moved, and remapping its payload could resolve it to its
            # namesake in the colliding new folder
            if os.path.basename(os.path.normcase(bin_root)) == os.path.normcase(BIN_NAME):
                path = remap_bin_path(str(path))
            if not os.path.lexists(path):
                continue
            # the binned payload must sit inside its own run folder: a
            # recorded location outside it (a hand-edited journal, a
            # redirecting parent) is not an item of this bin
            if not _within_abs(os.path.realpath(path), run_dir_real):
                continue
            try:
                mtime = os.stat(path).st_mtime
            except OSError:
                continue
            items.append(BinItem(
                original=str(record.get("src") or ""),
                path=path,
                journal=journal,
                size=_size_of(path),
                mtime=mtime,
            ))
    return items


def bin_total_size(bin_root: str) -> int:
    """All bytes below one bin root (items, journals, undo folders); a
    missing bin folder counts as 0."""
    if not os.path.isdir(bin_root):
        return 0
    return _size_of(bin_root)


def volume_totals(volume_or_path: str) -> tuple[int, int] | None:
    """(total bytes, free bytes) of the volume ``volume_or_path`` lies on,
    or ``None`` when the platform or volume does not report them.

    Windows asks the drive root through ``GetDiskFreeSpaceExW`` (it
    takes a drive root, not an arbitrary path); the other platforms
    use ``statvfs`` at the path itself, so an external mount reports
    its own capacity instead of ``/`` - when the folder does not exist
    yet the nearest existing ancestor is used.
    """
    if os.name == "nt":
        drive, _rest = os.path.splitdrive(os.path.abspath(volume_or_path))
        root = drive + os.sep if drive else os.sep
        import ctypes
        total, free = ctypes.c_uint64(), ctypes.c_uint64()
        if ctypes.windll.kernel32.GetDiskFreeSpaceExW(
                root, None, ctypes.byref(total), ctypes.byref(free)):
            return total.value, free.value
        return None
    node = os.path.abspath(volume_or_path)
    while node and not os.path.exists(node):
        parent = os.path.dirname(node)
        if not parent or parent == node:
            break
        node = parent
    try:
        st = os.statvfs(node)
    except (AttributeError, OSError):
        return None
    return st.f_blocks * st.f_frsize, st.f_bavail * st.f_frsize
