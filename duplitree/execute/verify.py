"""Duplicate verification of the plan executor.

Byte-by-byte comparison of the removed file and the kept duplicate: a
dupe removal is refused when the two differ, when the kept file is the
removed file itself (bining it would leave no live copy), or
when the kept file is removed by the same run.
"""

from __future__ import annotations

import os
import stat

from .paths import abs_path, _escapes_root, _invalid_rel_path

#: Chunk size for the byte-by-byte file comparison.
_CHUNK = 1024 * 1024


def _signature(st: os.stat_result) -> tuple:
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def _same_file(a: str, b: str) -> tuple | None:
    """Return the verified file signatures when both files match byte for byte."""
    with open(a, "rb") as fa, open(b, "rb") as fb:
        sa, sb = os.fstat(fa.fileno()), os.fstat(fb.fileno())
        if (not stat.S_ISREG(sa.st_mode) or not stat.S_ISREG(sb.st_mode)
                or (sa.st_dev, sa.st_ino) == (sb.st_dev, sb.st_ino) and sa.st_ino):
            return None
        while True:
            chunk_a = fa.read(_CHUNK)
            chunk_b = fb.read(_CHUNK)
            if chunk_a != chunk_b:
                return None
            if not chunk_a:
                verified = (a, _signature(sa)), (b, _signature(sb))
                return verified if _still_verified(verified) else None


def _still_verified(verified: tuple) -> bool:
    return all(_signature(os.stat(path, follow_symlinks=False)) == signature
               for path, signature in verified)


def _verify(op, root: str, kept: str) -> tuple | None:
    """Compare a removal and its in-tree keeper and capture their identities."""
    src = abs_path(root, op.src)
    try:
        if _invalid_rel_path(kept):
            return None
        kept_path = abs_path(root, kept)
        root_real = os.path.realpath(root)
        for path in (src, kept_path):
            st = os.stat(path, follow_symlinks=False)
            if (not stat.S_ISREG(st.st_mode)
                    or os.name == "nt" and os.path.isjunction(path)
                    or _escapes_root(root_real, path)):
                return None
        return _same_file(src, kept_path)
    except (OSError, ValueError, TypeError):
        return None


#: Windows file-attribute bit marking a reparse point (a symlink, a
#: junction, a mount point or any other filter tag).
_REPARSE_POINT = 0x0400

#: The recursive empty check treats a subtree with more entries than this
#: as not empty; the cap also bounds the walk on pathological trees.
_EMPTY_ENTRY_CAP = 10_000


def _reparse_tag(st: os.stat_result) -> bool:
    """True if ``st`` marks a reparse point (the attribute is 0 on
    other platforms, so the check only bites on Windows)."""
    return bool(getattr(st, "st_file_attributes", 0) & _REPARSE_POINT)


def _is_junction(entry) -> bool:
    """``entry.is_junction()`` on Windows, a no-op on other platforms
    (``os.DirEntry.is_junction`` only exists on Windows)."""
    return os.name == "nt" and entry.is_junction()


def _empty_directory(path: str) -> bool:
    """Verify a real directory holds no files anywhere in its subtree.

    The check is recursive and iterative (a stack of folders, no
    recursion depth to overflow): the first file (hidden or not), symlink,
    junction or other reparse point anywhere below ``path`` makes it not
    empty, as does any OSError along the walk (an unreadable part of the
    tree) or more than ``_EMPTY_ENTRY_CAP`` entries.  A folder that only
    holds empty folders is empty; the bin move takes the whole
    subtree and undo restores it.
    """
    try:
        if (os.path.islink(path)
                or os.name == "nt" and os.path.isjunction(path)
                or _reparse_tag(os.lstat(path))):
            return False
        seen = 0
        stack = [path]
        while stack:
            with os.scandir(stack.pop()) as it:
                for entry in it:
                    st = entry.stat(follow_symlinks=False)
                    if (entry.is_symlink() or _is_junction(entry)
                            or _reparse_tag(st)):
                        return False
                    seen += 1
                    if seen > _EMPTY_ENTRY_CAP:
                        return False
                    if not entry.is_dir(follow_symlinks=False):
                        return False      # a file (hidden or not) means not empty
                    stack.append(entry.path)
        return True
    except OSError:
        return False
