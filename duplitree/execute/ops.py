"""Per-operation planning of the plan executor.

The filesystem steps of one operation, resolved by read-only
precondition checks: the planning phase never touches the filesystem.
"""

from __future__ import annotations

import os

from .paths import (
    abs_path,
    _case_unique,
    _dir_path,
    _escapes_root,
    _invalid_rel_path,
    _name_taken,
    _same_entry,
    target_taken,
    _within_abs,
)


# --------------------------------------------------------------------------- #
# per-operation planning (read-only precondition checks)                       #
# --------------------------------------------------------------------------- #

class _Steps:
    """The filesystem steps of one operation, resolved by read-only checks.

    ``reason`` is set when a precondition fails (the operation is then
    skipped); otherwise ``steps`` lists the filesystem steps to apply, in
    order.  The planning phase never touches the filesystem.
    """

    __slots__ = ("op", "root", "root_real", "bin_dir", "reason", "steps")

    def __init__(self, op, root: str, bin_dir: str):
        self.op = op
        self.root = root
        self.root_real = os.path.realpath(root)
        self.bin_dir = bin_dir
        self.reason: str | None = None
        self.steps: list[tuple[str, str, str | None]] = []
        if op.kind == "mkdir":
            self._mkdir()
        elif op.kind == "move":
            self._move()
        elif op.kind == "rename":
            self._rename()
        elif op.kind == "merge_folder":
            self._merge()
        elif op.kind == "remove":
            self._remove()
        elif op.kind == "copy":
            self._copy()

    # -- checks ------------------------------------------------------------- #

    def _guard_paths(self, src_abs: str, dst_abs: str | None) -> None:
        """Reject malformed plan paths and paths that leave the scan root.

        Runs before any disk access: a drive-qualified or rooted plan
        path would re-anchor the absolute path outside the root, and a
        source or target that resolves (through junctions or symlinks)
        outside the root would touch a foreign tree.
        """
        checks = [(self.op.src, src_abs)]
        if self.op.dst is not None:
            checks.append((self.op.dst, dst_abs))
        for plan_path, abs_path in checks:
            invalid = _invalid_rel_path(plan_path)
            if invalid is not None:
                self.reason = invalid
                return
            if _escapes_root(self.root_real, abs_path):
                self.reason = (
                    "source resolves outside the scan root"
                    if plan_path == self.op.src
                    else "target resolves outside the scan root"
                )
                return

    def _mkdir(self) -> None:
        path = abs_path(self.root, self.op.src)
        self._guard_paths(path, None)
        if self.reason is not None:
            return
        if os.path.exists(path):
            self.reason = (
                "folder already exists" if os.path.isdir(path)
                else "a file exists at the path"
            )
            return
        if not _dir_path(path):
            self.reason = "a file blocks the path"
            return
        # every parent the run creates is its own step, so undo removes
        # them again (only while empty), starting with the deepest
        self.steps.extend(self._parent_steps(path))
        self.steps.append(("makedirs", path, None))

    def _move(self) -> None:
        src = abs_path(self.root, self.op.src)
        dst = abs_path(self.root, self.op.dst)
        self._guard_paths(src, dst)
        if self.reason is not None:
            return
        src = _case_unique(src)
        if not os.path.exists(src):
            self.reason = "source does not exist"
            return
        if target_taken(dst):
            self.reason = "target already exists"
            return
        if _within_abs(dst, src):
            self.reason = "target is inside the source"
            return
        if not _dir_path(dst):
            self.reason = "a file blocks the target path"
            return
        self.steps.extend(self._parent_steps(dst))
        self.steps.append(("move", src, dst))

    def _rename(self) -> None:
        src = abs_path(self.root, self.op.src)
        dst = os.path.join(os.path.dirname(src), self.op.dst)
        self._guard_paths(src, dst)
        if self.reason is not None:
            return
        src = _case_unique(src)
        if not os.path.exists(src):
            self.reason = "source does not exist"
            return
        parent = os.path.dirname(src)
        current = os.path.basename(src)
        new = self.op.dst
        if new.casefold() == current.casefold():
            if new == current:
                self.reason = "name is unchanged"
            elif os.name == "nt":
                # case-only rename: allowed only when both spellings
                # resolve to the source's own entry, otherwise a distinct
                # entry under the other spelling would be replaced
                if not _same_entry(src, os.path.join(parent, new)):
                    self.reason = "target already exists"
                else:
                    self.steps = [("rename", src, os.path.join(parent, new))]
            elif _name_taken(parent, new):
                self.reason = "target already exists"
            else:
                self.steps = [("rename", src, os.path.join(parent, new))]
            return
        if _name_taken(parent, new):
            self.reason = "target already exists"
            return
        self.steps = [("rename", src, os.path.join(parent, new))]

    def _parent_steps(self, path: str) -> list[tuple[str, str, None]]:
        """``makedirs`` steps for the missing parent chain of ``path``,
        shallowest first, so ``undo`` can remove the folders the run
        created (an empty folder left over is removed, a non-empty one is
        kept)."""
        missing: list[str] = []
        node = os.path.dirname(path)
        while node and not os.path.exists(node):
            missing.append(node)
            parent = os.path.dirname(node)
            if parent == node:
                break
            node = parent
        missing.reverse()
        return [("makedirs", level, None) for level in missing]

    def _merge(self) -> None:
        src = abs_path(self.root, self.op.src)
        dst = abs_path(self.root, self.op.dst)
        self._guard_paths(src, dst)
        if self.reason is not None:
            return
        src = _case_unique(src)
        if not os.path.isdir(src):
            self.reason = "source is not a folder"
            return
        if _within_abs(dst, src) or _within_abs(src, dst):
            self.reason = "folders contain each other"
            return
        if os.path.exists(dst):
            if not os.path.isdir(dst):
                self.reason = "target is not a folder"
                return
        elif not _dir_path(dst):
            self.reason = "a file blocks the target path"
            return
        self.steps.extend(self._parent_steps(dst))
        if not os.path.exists(dst):
            self.steps.append(("makedirs", dst, None))
        if self._merge_into(src, dst):
            self.steps.append(("rmdir", src, None))

    def _merge_into(self, src: str, dst: str) -> bool:
        """Plan the child moves of ``src`` into ``dst`` (read-only).

        Returns True if ``src`` will be empty once the planned moves are
        applied; such folders are emptied and removed, matching the
        virtual tree, and undo recreates them.
        """
        try:
            children = sorted(os.listdir(src))
        except OSError:
            return True
        remaining = 0
        for name in children:
            child = os.path.join(src, name)
            target = os.path.join(dst, name)
            if os.path.isdir(child):
                if os.path.isdir(target):
                    if self._merge_into(child, target):
                        self.steps.append(("rmdir", child, None))
                elif target_taken(target):
                    remaining += 1
                else:
                    self.steps.append(("move", child, target))
            else:
                if target_taken(target):
                    remaining += 1
                else:
                    self.steps.append(("move", child, target))
        return remaining == 0

    def _remove(self) -> None:
        src = abs_path(self.root, self.op.src)
        self._guard_paths(src, None)
        if self.reason is not None:
            return
        src = _case_unique(src)
        if not os.path.exists(src):
            self.reason = "source does not exist"
            return
        self.steps = [("bin", src, None)]

    def _copy(self) -> None:
        src = abs_path(self.root, self.op.src)
        dst = abs_path(self.root, self.op.dst)
        self._guard_paths(src, dst)
        if self.reason is not None:
            return
        src = _case_unique(src)
        if not os.path.exists(src):
            self.reason = "source does not exist"
            return
        if target_taken(dst):
            self.reason = "target already exists"
            return
        if _within_abs(dst, src):
            self.reason = "target is inside the source"
            return
        if not _dir_path(dst):
            self.reason = "a file blocks the target path"
            return
        self.steps.extend(self._parent_steps(dst))
        self.steps.append(("copy", src, dst))
