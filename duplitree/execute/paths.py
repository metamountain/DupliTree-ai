"""Path helpers of the plan executor.

Absolute path construction (with the Windows extended-length prefix
for paths longer than 260 characters), containment checks, case
handling on case-insensitive filesystems, plan path validation,
the bin-root checks and the collision-free bin/undo
destinations.  Everything here is read-only.
"""

from __future__ import annotations

import os

#: Windows' limit for paths without the extended-length prefix.
_WIN32_MAX = 260

#: Windows extended-length prefix for absolute paths (``\\?\``).
_XLEN = "\\\\?\\"

#: The Duplitree bin folder on each volume: the same-volume home the
#: executor moves removed items into (never deletes them).
BIN_NAME = ".duplitree-bin"

#: The pre-rename name of the bin folder (migration only, see
#: :mod:`duplitree.execute.migration`): old folders under this name are
#: renamed to :data:`BIN_NAME` on start-up and before any execute or
#: undo, and the scanners keep skipping both names so an old folder that
#: was not migrated yet never shows up in a scan.
OLD_BIN_NAME = ".duplitree-quarantine"


# --------------------------------------------------------------------------- #
# path helpers                                                                 #
# --------------------------------------------------------------------------- #

def abs_path(root: str, rel: str) -> str:
    """Absolute path for a ``/``-separated relative path under ``root``.

    On Windows an absolute path longer than 260 characters gains the
    ``\\\\?\\`` extended-length prefix (``\\\\?\\UNC\\`` for UNC paths) so
    deep trees work as well.
    """
    path = os.path.join(root, *rel.split("/")) if rel else os.path.join(root)
    return _with_prefix(path)


def _with_prefix(path: str) -> str:
    """Add the Windows extended-length prefix when the path needs it.

    The prefix is only added on Windows, only to absolute paths that are
    longer than ``_WIN32_MAX`` and do not carry the prefix yet.  UNC paths
    (``\\\\server\\share``) use the ``\\\\?\\UNC\\`` form, drive paths
    (``C:\\...``) the plain ``\\\\?\\`` form.  On other platforms the path
    is returned unchanged.
    """
    if os.name != "nt" or len(path) <= _WIN32_MAX:
        return path
    if path.startswith(_XLEN):
        return path
    if path.startswith("\\\\"):
        # UNC path: convert \\server\share to \\?\UNC\server\share
        # (a single backslash separates ``UNC`` from the server name).
        return _XLEN + "UNC\\" + path[2:]
    drive, _rest = os.path.splitdrive(path)
    if drive:
        return _XLEN + path
    return path


def _case_unique(path: str) -> str:
    """Return ``path`` or, if its name exists only under a different case
    (Windows), the spelling actually used on the filesystem."""
    if os.name != "nt" or not os.path.exists(path):
        return path
    try:
        siblings = os.listdir(os.path.dirname(path))
    except OSError:
        return path
    wanted = os.path.basename(path).casefold()
    for name in siblings:
        if name.casefold() == wanted:
            return os.path.join(os.path.dirname(path), name)
    return path


def _name_taken(parent: str, name: str) -> bool:
    """True if a child with the same name (case-insensitive) exists in
    ``parent``; False if the parent does not exist or cannot be listed."""
    try:
        siblings = os.listdir(parent)
    except OSError:
        return False
    return any(s.casefold() == name.casefold() for s in siblings)


def target_taken(path: str) -> bool:
    """True if the target location is occupied (case-insensitive)."""
    if os.path.exists(path):
        return True
    return _name_taken(os.path.dirname(path), os.path.basename(path))


def _dir_path(path: str) -> bool:
    """True if no existing ancestor of ``path`` is a file (the walk stops
    at the first existing ancestor)."""
    base = path
    while True:
        if os.path.exists(base):
            return os.path.isdir(base)
        parent = os.path.dirname(base)
        if not parent or parent == base:
            return True
        base = parent


def _within_abs(path: str, folder: str) -> bool:
    """True if ``path`` equals ``folder`` or lies below it."""
    p = path[len("\\\\?\\"):] if path.startswith("\\\\?\\") else path
    f = folder[len("\\\\?\\"):] if folder.startswith("\\\\?\\") else folder
    p, f = os.path.normcase(p), os.path.normcase(f)
    return p == f or p.startswith(f + os.sep)


def _invalid_rel_path(path: str) -> str | None:
    """Return a reason if a plan path is malformed, otherwise ``None``.

    Rejects NUL bytes, drive-letter prefixes, rooted paths (leading
    slash/backslash) and ``..`` segments: any of them could re-anchor the
    path outside the scan root.
    """
    if "\0" in path:
        return "path contains a NUL byte"
    if len(path) >= 2 and path[0].isalpha() and path[1] == ":":
        return "path is drive-qualified"
    if path.startswith("/") or path.startswith("\\"):
        return "path is rooted"
    if ".." in path.split("/"):
        return "path leaves the tree"
    return None


def _escapes_root(root_real: str, path: str) -> bool:
    """True if ``path`` resolves outside the resolved scan root.

    The deepest existing ancestor of ``path`` is resolved through junctions
    and symbolic links; if it lands outside ``root_real`` the path is
    redirected out of the tree.  A path with no existing ancestor is
    structurally under the root and therefore safe.
    """
    node = path
    while node and not os.path.exists(node):
        parent = os.path.dirname(node)
        if not parent or parent == node:
            break
        node = parent
    if not node or not os.path.exists(node):
        return False
    return not _within_abs(os.path.realpath(node), root_real)


def _in_tree_bin(root_real: str, q: str) -> bool:
    """The one allowed in-tree bin: the top-level ``.duplitree-bin``
    folder of the scan root itself.

    A volume root (``D:\\``, ``C:/``, a UNC share) has no parent folder
    on its volume, so the UI points its bin at that folder inside
    the tree; the scanners never list it (SKIP_DIRS), which is what keeps
    the binned items out of new scans.  Anything deeper or named
    differently is not this folder and stays refused.
    """
    root_bare = root_real[len(_XLEN):] if root_real.startswith(_XLEN) else root_real
    q_bare = q[len(_XLEN):] if q.startswith(_XLEN) else q
    wanted = os.path.join(os.path.normpath(root_bare), BIN_NAME)
    return (os.path.normcase(os.path.normpath(q_bare))
            == os.path.normcase(wanted))


def _bin_problem(root: str, bin_root: str) -> str | None:
    """Return a refusal reason for an unusable bin root.

    The bin root must not be the scanned root or lie inside it
    (otherwise binned items stay inside the tree and runs can
    relocate the active bin), and it must live on the same volume
    as the root, because bin moves are same-volume renames.  The
    one exception is the top-level ``.duplitree-bin`` folder of a
    volume-root scan, which the scanners never list.
    """
    root_real = os.path.realpath(root)
    q = os.path.abspath(bin_root)
    if os.name == "nt":
        root_drive = os.path.splitdrive(root_real)[0].lower()
        q_drive = os.path.splitdrive(q)[0].lower()
        if root_drive and q_drive and root_drive != q_drive:
            return "bin is on another drive"
    else:
        try:
            root_dev = os.stat(root_real).st_dev
        except OSError:
            root_dev = None
        if root_dev is not None:
            # the bin root may not exist yet: compare the volume of
            # its deepest existing ancestor
            node = q
            while node and not os.path.exists(node):
                parent = os.path.dirname(node)
                if not parent or parent == node:
                    break
                node = parent
            try:
                q_dev = os.stat(node).st_dev
            except OSError:
                q_dev = None
            if q_dev is not None and q_dev != root_dev:
                return "bin is on another volume"
    if (_within_abs(os.path.realpath(q), root_real)
            and not _in_tree_bin(root_real, q)):
        return "bin is inside the scanned folder"
    return None


def _same_entry(a: str, b: str) -> bool:
    """True if both paths resolve to the same filesystem entry.

    On a case-insensitive filesystem both spellings of a case-only
    rename resolve to the same entry; on a case-sensitive filesystem the
    spellings name distinct entries (or a missing one), so a rename
    between them would create or replace a second entry.
    """
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _ensure_parent(path: str) -> None:
    parent = os.path.dirname(path)
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)


def _undo_variants(base: str):
    """``base`` followed by its collision-free suffixes (``base__1`` ...)."""
    yield base
    stem, ext = os.path.splitext(base)
    for n in range(1, 1000):
        yield f"{stem}__{n}{ext}"


def _free_under(base: str, rel: str) -> str | None:
    """Collision-free location under ``base`` mirroring ``rel``.

    The location carries the Windows extended-length prefix when it is
    long.  Returns ``None`` if no free name can be found.
    """
    full = _with_prefix(os.path.join(_with_prefix(base), *rel.split("/")))
    for candidate in _undo_variants(full):
        if not os.path.lexists(candidate):
            return candidate
    return None


def _bin_dest(bin_dir: str, rel: str) -> str | None:
    """Collision-free bin location for a relative path.

    The location carries the Windows extended-length prefix when it is
    long.  Returns ``None`` if no free name can be found.
    """
    return _free_under(bin_dir, rel)


def rel_to_root(path: str, root: str) -> str:
    """``/``-separated relative path of an absolute path under ``root``."""
    bare = path[len("\\\\?\\"):] if path.startswith("\\\\?\\") else path
    root_bare = root[len("\\\\?\\"):] if root.startswith("\\\\?\\") else root
    return os.path.relpath(bare, root_bare).replace(os.sep, "/")


def _fold_rel(path: str) -> str:
    """A relative path normalised to ``/`` separators, casefolded."""
    return "/".join(
        part for part in path.replace("\\", "/").split("/") if part
    ).casefold()
