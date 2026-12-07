"""Migration of the pre-rename Duplitree bin folder to its new name.

Before the executor's per-volume folder was renamed to "bin" it was
called ``.duplitree-quarantine``.  On start-up and before any execute
or undo, :func:`migrate_volume` renames that folder to
``.duplitree-bin`` so every item - and every old journal pointing into
it - stays reachable.  When both folders exist on a volume the old
folder's run folders are moved into the new one one by one; a run
whose name is already taken in the new one is never merged (a
same-named run may belong to a different journal) but kept intact in
the old folder, with a warning.  :func:`migrate_bin_parent` migrates
the pre-rename folder beside an actual bin or journal folder instead
of at the volume root (legacy bins of subfolder scans and POSIX
mounts).  Every action is logged (through the ``log`` callback when
given, and always through the module logger).  Only the standard
library is used.
"""

from __future__ import annotations

import logging
import os

from .paths import BIN_NAME, OLD_BIN_NAME, _XLEN

_log = logging.getLogger(__name__)

#: ``GetDriveTypeW`` value for a local hard disk (the only volume kind
#: the start-up migration touches; the Recycle Bin does not exist on
#: other kinds, so neither did the app's bin).
_DRIVE_FIXED = 3


# --------------------------------------------------------------------------- #
# volumes                                                                      #
# --------------------------------------------------------------------------- #

def _is_drive(part: str) -> bool:
    """True for a drive letter spelling (``C:``)."""
    return len(part) == 2 and part[1] == ":" and part[0].isalpha()


def volume_root(path: str) -> str:
    """The root of the volume ``path`` lies on.

    A drive path returns its drive root (``D:\\`` on Windows), a UNC
    path its share (``\\\\server\\share``) and anything else the
    filesystem root.  A bare drive letter gains its root separator.
    Paths under the Windows extended-length prefix collapse to the
    same roots: ``\\\\?\\C:\\...`` is the drive root ``C:\\`` and
    ``\\\\?\\UNC\\server\\share\\...`` the share
    ``\\\\?\\UNC\\server\\share`` (the only spelling that reaches a
    share past ``MAX_PATH`` keeps the prefix).
    """
    if path.startswith(_XLEN):
        parts = [p for p in path[len(_XLEN):].replace("/", os.sep)
                 .split(os.sep) if p]
        if parts and _is_drive(parts[0]):
            return parts[0] + os.sep
        if len(parts) >= 3 and parts[0].upper() == "UNC":
            return _XLEN + "UNC" + os.sep + parts[1] + os.sep + parts[2]
        return path
    if path.startswith("//") or path.startswith("\\\\"):
        # A UNC share comes before any drive letter: splitdrive cannot
        # be trusted with it (it reads "//server/share" as a drive).  The
        # share may carry forward slashes (//server/share/...): normalize
        # before splitting.
        parts = [p for p in path.replace("/", "\\").strip("\\").split("\\") if p]
        if len(parts) >= 2:
            return "\\\\" + parts[0] + "\\" + parts[1]
        return path
    drive, _rest = os.path.splitdrive(path)
    if drive:
        return drive if drive.endswith(os.sep) else drive + os.sep
    return os.sep


def all_volumes() -> list[str]:
    """Every local fixed volume (one drive root per drive letter).

    Remote, removable and virtual volumes are not migrated on start-up:
    they are migrated on demand when an execute or undo touches them.
    """
    if os.name != "nt":
        return []
    import ctypes
    # GetLogicalDriveStringsW takes a character count (not a byte size)
    # and returns it; the result is NUL-separated and NUL-terminated, so
    # buffer[:n] - never buffer.value, which stops at the first NUL.
    buffer = ctypes.create_unicode_buffer(260)
    n = ctypes.windll.kernel32.GetLogicalDriveStringsW(len(buffer), buffer)
    if n == 0:
        return []
    if n > len(buffer):
        buffer = ctypes.create_unicode_buffer(n)
        n = ctypes.windll.kernel32.GetLogicalDriveStringsW(len(buffer), buffer)
        if n == 0:
            return []
    volumes = []
    for drive in buffer[:n].split("\0"):
        drive = drive.strip()
        if not drive:
            continue
        if ctypes.windll.kernel32.GetDriveTypeW(drive) == _DRIVE_FIXED:
            volumes.append(drive if drive.endswith("\\") else drive + "\\")
    return volumes


# --------------------------------------------------------------------------- #
# migration                                                                    #
# --------------------------------------------------------------------------- #

def _is_redirect(path: str) -> bool:
    """True if ``path`` is a symlink or (on Windows) a junction."""
    if os.path.islink(path):
        return True
    if os.name == "nt" and hasattr(os.path, "isjunction") \
            and os.path.isjunction(path):
        return True
    return False


def _migrate_parent(parent: str, log=None) -> list[str]:
    """Rename ``parent/OLD_BIN_NAME`` to ``parent/BIN_NAME``.

    With no old folder nothing happens; an old folder that is a symlink
    or junction is left as is (never followed or renamed), and a new
    name taken by anything but a plain folder raises
    :class:`OSError` instead of merging into it.  When the new folder
    is missing the old one is renamed as a whole; when both exist
    every entry of the old one is moved into the new one, except an
    entry whose name is already taken there: a same-named run may
    belong to a different journal, so it is never merged but kept
    intact in the old folder, with a warning.  Every performed action
    is returned and logged once (through ``log`` when given, else
    through the module logger).
    """
    old = os.path.join(parent, OLD_BIN_NAME)
    new = os.path.join(parent, BIN_NAME)
    actions: list[str] = []
    if not os.path.isdir(old) or _is_redirect(old):
        # no old folder, or it is a link: never follow or rename it
        return actions
    if os.path.lexists(new) and (not os.path.isdir(new) or _is_redirect(new)):
        raise OSError(f"cannot migrate {old}: {new} is not a plain folder")
    if not os.path.lexists(new):
        os.rename(old, new)
        actions.append(f"renamed {old} to {new}")
    else:
        for name in sorted(os.listdir(old)):
            source = os.path.join(old, name)
            target = os.path.join(new, name)
            if os.path.lexists(target):
                # never merge a same-named run into the other one: the
                # run stays in the old folder, journal and payload
                # together, until it can be remapped
                _log.warning(
                    "bin migration: %s already exists in %s, the run "
                    "%s is kept in %s as is", name, new, source, old)
                actions.append(
                    f"kept the run {source}: {name} already exists in {new}")
            else:
                os.rename(source, target)
                actions.append(f"moved {source} to {target}")
        try:
            os.rmdir(old)
        except OSError:
            _log.warning("old bin folder kept, it still holds runs: %s", old)
            actions.append(
                "the old folder is kept with the runs that could not be moved")
    for action in actions:
        _log.info("bin migration: %s", action)
        if log is not None:
            log(action)
    return actions


def migrate_volume(volume: str, log=None) -> list[str]:
    """Rename the old bin folder of ``volume`` to :data:`BIN_NAME`.

    ``volume`` may be any path on the volume; only its root is used
    (for a subfolder scan or a POSIX mount the legacy bin that sits
    beside the scan folder is reached through
    :func:`migrate_bin_parent`).  See :func:`_migrate_parent` for the
    rename rules.
    """
    return _migrate_parent(volume_root(volume), log=log)


def migrate_bin_parent(path: str, log=None) -> list[str]:
    """Migrate the pre-rename bin folder beside the bin folder
    ``path`` points into.

    ``path`` may be a bin folder or any path inside it (a run journal
    or a binned item): the nearest ancestor named :data:`BIN_NAME` or
    :data:`OLD_BIN_NAME` is that bin folder, and the pre-rename folder
    sits in its parent - a sibling of the bin, which is not the volume
    root for a scan of a subfolder or on a POSIX mount.  When ``path``
    is not inside any bin folder the migration falls back to the
    volume root of ``path`` (:func:`migrate_volume`).
    """
    node = os.path.abspath(path)
    while True:
        if os.path.basename(os.path.normpath(node)) in (BIN_NAME, OLD_BIN_NAME):
            return _migrate_parent(os.path.dirname(os.path.normpath(node)),
                                   log=log)
        parent = os.path.dirname(node)
        if not parent or parent == node:
            break
        node = parent
    return migrate_volume(volume_root(path), log=log)


def migrate_volumes(volumes=None, log=None) -> dict[str, list[str]]:
    """Migrate the old bin folder of every given volume.

    ``volumes`` defaults to :func:`all_volumes` (the local fixed drives).
    One failing volume never stops the rest: its error is logged once
    (the module logger; the callback too when given) and reported in
    the result as ``None``.  The result maps each volume root to the
    list of actions performed on it.
    """
    volumes = all_volumes() if volumes is None else [volume_root(v) for v in volumes]
    report: dict[str, list[str] | None] = {}
    for volume in volumes:
        try:
            report[volume] = migrate_volume(volume, log=log)
        except OSError as exc:
            message = f"migration of {volume} failed: {exc}"
            _log.error(message)
            if log is not None:
                log(message)
            report[volume] = None
    return report


# --------------------------------------------------------------------------- #
# old paths                                                                    #
# --------------------------------------------------------------------------- #

def remap_bin_path(path: str) -> str:
    """A recorded path under the old bin folder name, as it sits now.

    Journals written before the rename point into the old folder; after
    the migration the items sit below the new name, so the new spelling
    is returned when the item no longer exists at the old one.  While
    the item still sits at the old spelling (the volume was not
    migrated yet) that spelling is kept, and a path without the old
    name is returned unchanged.  Only a whole path component equal to
    the old folder name is rewritten - never a file name that merely
    contains it - and components are compared case-insensitively (the
    filesystems the bin lives on are case-insensitive or the check is
    gated on the new spelling existing on disk).
    """
    if not path:
        return path
    parts = path.replace("/", os.sep).split(os.sep)
    wanted = OLD_BIN_NAME.casefold()
    offset = 0
    while True:
        index = next(
            (i for i in range(offset, len(parts)) if parts[i].casefold() == wanted),
            None)
        if index is None:
            break
        parts[index] = BIN_NAME
        candidate = os.sep.join(parts)
        if not os.path.lexists(path) and os.path.lexists(candidate):
            return candidate
        offset = index + 1
    return path
