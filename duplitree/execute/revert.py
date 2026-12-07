"""Filesystem step primitives of the plan executor (reverse side).

Reversing one journaled step without ever deleting and never
overwriting: the collision-free undo destination and the reversal of a
step kind (move, rename, bin, copy, rmdir, makedirs).  Old journals
spell the remove step "quarantine" and are reversed the same way.
"""

from __future__ import annotations

import os

from .journal import _identity_matches, _step_root
from .paths import (
    _ensure_parent,
    _escapes_root,
    _free_under,
    _same_entry,
    _undo_variants,
    _with_prefix,
)
from .steps import _exc_text, _move_no_replace


def _undo_dest(bin_dir: str, rel: str) -> str | None:
    """Collision-free undo location (``<run id>/undo/<rel>``) for a
    relative path.  Returns ``None`` if no free name can be found."""
    return _free_under(os.path.join(bin_dir, "undo"), rel)


def _undo_step(kind: str, src: str, dst: str | None, ident: dict | None,
               bin_dir: str, rel: str | None) -> tuple[str, str, str | None]:
    """Reverse one journaled step.  Never deletes and never overwrites.

    Returns ``(status, moved_to, reason)`` where ``status`` is ``"done"``
    (the step was reversed now), ``"already"`` (the disk already shows
    the reversed state, e.g. when undo is run again) or ``"skipped"``
    (the reason explains why it could not be reversed).  ``moved_to`` is
    the location the item was moved to, if any.

    A step whose record carries its mirror-relative path is additionally
    checked against the scan root it was recorded under: when one of its
    in-tree paths now resolves (through a junction or symlink) outside
    that root, the reversal is refused, so undo never writes into a tree
    that replaced the scanned one.
    """
    try:
        root = _step_root(kind, src, dst, rel)
        if root is not None:
            root_real = os.path.realpath(root)
            # the in-tree paths of the step (the bin destination
            # of a remove is outside the root by design and is not
            # checked); a path redirected outside the root refuses the
            # whole step
            tree_paths = [src] if kind in ("bin", "quarantine") \
                else [src] + ([dst] if dst else [])
            for path in tree_paths:
                if _escapes_root(root_real, path):
                    return ("skipped", "",
                            "the recorded location now resolves outside "
                            "the scan root")
        if kind in ("move", "rename", "bin", "quarantine"):
            if not dst:
                return "skipped", "", "the journal step has no destination"
            if os.path.exists(dst):
                if ident is not None and not _identity_matches(ident, dst):
                    return ("skipped", "",
                            "the item at the recorded location no longer "
                            "matches the journal")
                if os.path.exists(src) and not _same_entry(src, dst):
                    return ("skipped", "",
                            "the original location is occupied by a "
                            "different item")
                # the original location is free (or, for a case-only
                # rename on a case-insensitive folder, is the same entry)
                _ensure_parent(src)
                detail = _move_no_replace(dst, src)
                if detail is not None:
                    return "skipped", "", detail
                return "done", src, None
            # the item is not at the recorded location: either it was
            # already restored (the re-run case) or it is missing
            if ident is not None and _identity_matches(ident, src):
                return "already", src, None
            return ("skipped", "",
                    "the item is missing from both the recorded location "
                    "and the original location")
        if kind == "copy":
            if not dst:
                return "skipped", "", "the journal step has no destination"
            if os.path.exists(dst):
                if ident is not None \
                        and not _identity_matches(ident, dst):
                    return ("skipped", "",
                            "the item at the recorded location no longer "
                            "matches the journal")
                if not rel:
                    return ("skipped", "",
                            "the journal step has no relative path; the "
                            "copy cannot be binned")
                target = _undo_dest(bin_dir, rel)
                if target is None:
                    return "skipped", "", "no free name for the undo location"
                _ensure_parent(target)
                if _move_no_replace(dst, target) is not None:
                    return "skipped", "", "the undo location is occupied"
                return "done", target, None
            # the copy is gone from the tree: it may already sit in the
            # undo folder from an earlier undo run
            if rel:
                base = _with_prefix(
                    os.path.join(_with_prefix(bin_dir), "undo"))
                full = _with_prefix(os.path.join(base, *rel.split("/")))
                for candidate in _undo_variants(full):
                    if os.path.exists(candidate) \
                            and _identity_matches(ident, candidate):
                        return "already", candidate, None
            return "skipped", "", "the copy is missing"
        if kind == "rmdir":
            if os.path.isdir(src):
                return "already", src, None
            os.makedirs(src, exist_ok=True)
            return "done", src, None
        if kind == "makedirs":
            if not os.path.isdir(src):
                return "already", src, None
            if os.listdir(src):
                return ("skipped", "", "the folder is not empty")
            os.rmdir(src)
            return "done", src, None
        return "skipped", "", f"unknown step kind {kind!r}"
    except (OSError, ValueError, TypeError) as exc:
        return "skipped", "", _exc_text(exc)
