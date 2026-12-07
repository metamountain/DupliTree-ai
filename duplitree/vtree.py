"""Virtual trees: the old tree from a snapshot and the new tree after a plan.

`build(snapshot, plan)` returns a `VTree` with two node trees:

* `old` mirrors the snapshot. Its nodes carry marks that say what the plan
  does to them (`moved_out`, `removed`, `renamed`, `merged_away`, `conflict`).
* `new` is the snapshot with the plan applied in plan order. Its nodes carry
  marks that say how they got there (`ghost`, `moved_in`, `renamed`, `merged`,
  `copied`, `conflict`).

Nothing here touches the filesystem. An operation that cannot be applied is
recorded as a `Conflict`, its nodes are marked, and it is skipped; building
never raises because of plan content.

Names are compared case-insensitively, as on Windows.
"""

from __future__ import annotations

from dataclasses import dataclass

from duplitree.plan import Operation, Plan
from duplitree.snapshot import Snapshot

@dataclass(frozen=True)
class Conflict:
    op_id: str
    path: str
    message: str


class Node:
    """One file or folder in a virtual tree."""

    __slots__ = ("name", "parent", "children", "entry_id", "is_dir", "size",
                 "origin", "marks", "op_ids", "files", "subfolders", "bytes",
                 "changed")

    def __init__(self, name: str, is_dir: bool, entry_id: int | None = None,
                 size: int = 0, origin: str | None = None):
        self.name = name
        self.parent: Node | None = None
        self.children: dict[str, Node] = {}
        self.entry_id = entry_id
        self.is_dir = is_dir
        self.size = size
        self.origin = origin        # path in the old tree, None for new items
        self.marks: set[str] = set()
        self.op_ids: list[str] = []
        self.files = 0              # recursive totals, filled by _finish
        self.subfolders = 0
        self.bytes = 0
        self.changed = False        # this node or a descendant carries a mark

    def __repr__(self) -> str:
        return f"Node({self.path!r}, marks={sorted(self.marks)})"

    @property
    def path(self) -> str:
        parts = []
        node = self
        while node.parent is not None:
            parts.append(node.name)
            node = node.parent
        return "/".join(reversed(parts))

    def sorted_children(self) -> list[Node]:
        """Folders first, then files, each by name case-insensitively."""
        return sorted(self.children.values(),
                      key=lambda n: (not n.is_dir, n.name.casefold()))

    def child(self, name: str) -> Node | None:
        return self.children.get(name.casefold())

    def attach(self, node: Node) -> None:
        node.parent = self
        self.children[node.name.casefold()] = node

    def detach(self) -> None:
        if self.parent is not None:
            del self.parent.children[self.name.casefold()]
            self.parent = None

    def walk(self):
        """This node and all descendants, parents before children."""
        stack = [self]
        while stack:
            node = stack.pop()
            yield node
            stack.extend(node.children.values())

    def is_inside(self, other: Node) -> bool:
        node = self
        while node is not None:
            if node is other:
                return True
            node = node.parent
        return False


def find(root: Node, path: str) -> Node | None:
    node = root
    for part in path.split("/") if path else []:
        node = node.child(part)
        if node is None:
            return None
    return node


def _split(path: str) -> tuple[str, str]:
    head, _, name = path.rpartition("/")
    return head, name


class VTree:
    """The old tree, the new tree, and how they map onto each other."""

    def __init__(self, old: Node, new: Node):
        self.old = old
        self.new = new
        self.conflicts: list[Conflict] = []
        self.merges: list[tuple[str, Node]] = []   # (old path of source, target node)
        self._by_origin: dict[str, Node] = {}

    def find_old(self, path: str) -> Node | None:
        return find(self.old, path)

    def find_new(self, path: str) -> Node | None:
        return find(self.new, path)

    def mapping(self, old_path: str) -> str | None:
        """Where an old item ends up in the new tree, or None if removed."""
        node = self._by_origin.get(old_path)
        if node is None or not self._attached(node):
            return None
        return node.path

    def origin(self, new_path: str) -> str | None:
        """Where an item of the new tree came from, or None for new items."""
        node = self.find_new(new_path)
        return None if node is None else node.origin

    def _attached(self, node: Node) -> bool:
        while node.parent is not None:
            node = node.parent
        return node is self.new


def _tree_from_snapshot(snapshot: Snapshot, with_origin: bool) -> tuple[Node, dict[int, Node]]:
    by_id: dict[int, Node] = {}
    root: Node | None = None
    for e in snapshot.iter_entries():
        node = Node(e.name, e.is_dir, e.id, e.size, e.path if with_origin else None)
        by_id[e.id] = node
        if e.parent_id is None:
            root = node
        else:
            by_id[e.parent_id].attach(node)
    assert root is not None, "snapshot without a root entry"
    if with_origin:
        root.origin = ""
    return root, by_id


def build(snapshot: Snapshot, plan: Plan, include_proposed: bool = True) -> VTree:
    """Apply the plan to the snapshot and return both trees.

    Accepted operations are always applied; proposed ones only when
    `include_proposed` is true. Rejected and done operations are ignored
    (done operations are expected to be in the snapshot after a rescan).
    """
    old, _ = _tree_from_snapshot(snapshot, with_origin=False)
    new, _ = _tree_from_snapshot(snapshot, with_origin=True)
    vt = VTree(old, new)
    vt._by_origin = {n.origin: n for n in new.walk()}
    statuses = ("accepted", "proposed") if include_proposed else ("accepted",)
    for op in plan.ops(status=statuses):
        _Applier(vt, op).run()
    _finish(old)
    _finish(new)
    return vt


class _Applier:
    def __init__(self, vt: VTree, op: Operation):
        self.vt = vt
        self.op = op

    # -- helpers ------------------------------------------------------------

    def conflict(self, path: str, message: str, *nodes: Node | None) -> None:
        self.vt.conflicts.append(Conflict(self.op.id, path, message))
        for node in nodes:
            if node is not None:
                self.mark_new(node, "conflict")
                if node.origin is not None:
                    self.mark_old(node.origin, "conflict")

    def mark_new(self, node: Node, mark: str) -> None:
        node.marks.add(mark)
        if self.op.id not in node.op_ids:
            node.op_ids.append(self.op.id)

    def mark_old(self, old_path: str, mark: str) -> None:
        node = self.vt.find_old(old_path)
        if node is not None:
            node.marks.add(mark)
            if self.op.id not in node.op_ids:
                node.op_ids.append(self.op.id)

    def ensure_folder(self, path: str) -> Node | None:
        """Return the folder at `path`, creating missing ghost folders.

        Returns None if a file blocks the way.
        """
        node = self.vt.new
        for part in path.split("/") if path else []:
            nxt = node.child(part)
            if nxt is None:
                nxt = Node(part, True)
                self.mark_new(nxt, "ghost")
                node.attach(nxt)
            elif not nxt.is_dir:
                return None
            node = nxt
        return node

    def folder_blocked(self, path: str) -> bool:
        """True if a file sits somewhere on `path` (nothing is created)."""
        node = self.vt.new
        for part in path.split("/") if path else []:
            node = node.child(part)
            if node is None:
                return False
            if not node.is_dir:
                return True
        return False

    def source(self) -> Node | None:
        node = self.vt.find_new(self.op.src)
        if node is None:
            self.conflict(self.op.src, "source does not exist", None)
        return node

    def relocate(self, node: Node, dst: str) -> Node | None:
        """Move `node` to path `dst`; return the node or None on conflict."""
        head, name = _split(dst)
        if self.vt.find_new(dst) is not None:
            self.conflict(dst, "target already exists", node, self.vt.find_new(dst))
            return None
        # Every check runs before ensure_folder, so a rejected operation
        # never leaves ghost folders behind.
        if _within(dst, node.path):
            self.conflict(dst, "target is inside the source", node)
            return None
        if self.folder_blocked(head):
            self.conflict(dst, "a file blocks the target folder", node)
            return None
        parent = self.ensure_folder(head)
        node.detach()
        node.name = name
        parent.attach(node)
        return node

    # -- operations ---------------------------------------------------------

    def run(self) -> None:
        getattr(self, "op_" + self.op.kind)()

    def op_mkdir(self) -> None:
        existing = self.vt.find_new(self.op.src)
        if existing is not None:
            self.conflict(self.op.src, "folder already exists", existing)
            return
        if self.folder_blocked(self.op.src):
            self.conflict(self.op.src, "a file blocks the target folder", None)
            return
        self.ensure_folder(self.op.src)
        self.mark_new(self.vt.find_new(self.op.src), "ghost")

    def op_move(self) -> None:
        node = self.source()
        if node is None:
            return
        if self.relocate(node, self.op.dst) is not None:
            self.mark_new(node, "moved_in")
            if node.origin is not None:
                self.mark_old(node.origin, "moved_out")

    def op_rename(self) -> None:
        node = self.source()
        if node is None:
            return
        head, _ = _split(self.op.src)
        dst = f"{head}/{self.op.dst}" if head else self.op.dst
        # Compare with the node's real spelling: the plan may spell src differently.
        if self.op.dst.casefold() == node.name.casefold():
            if self.op.dst == node.name:
                self.conflict(self.op.src, "name is unchanged", node)
                return
            node.name = self.op.dst                  # case-only rename
            node.parent.children.pop(node.name.casefold())
            node.parent.attach(node)
        elif self.relocate(node, dst) is None:
            return
        self.mark_new(node, "renamed")
        if node.origin is not None:
            self.mark_old(node.origin, "renamed")

    def op_remove(self) -> None:
        node = self.source()
        if node is None:
            return
        if node.parent is None:
            self.conflict(self.op.src, "cannot remove the root", node)
            return
        node.detach()
        if node.origin is not None:
            self.mark_old(node.origin, "removed")

    def op_copy(self) -> None:
        node = self.source()
        if node is None:
            return
        clone = _clone(node)
        if self.relocate(clone, self.op.dst) is not None:
            for n in clone.walk():
                n.origin = None
            self.mark_new(clone, "copied")

    def op_merge_folder(self) -> None:
        src = self.source()
        if src is None:
            return
        dst = self.vt.find_new(self.op.dst)
        if not src.is_dir or (dst is not None and not dst.is_dir):
            self.conflict(self.op.src, "merge needs two folders", src, dst)
            return
        if _within(self.op.dst, src.path) or (dst is not None and src.is_inside(dst)):
            self.conflict(self.op.dst, "merge folders must not contain each other", src, dst)
            return
        if dst is None:
            if self.folder_blocked(self.op.dst):
                self.conflict(self.op.dst, "a file blocks the target folder", src)
                return
            dst = self.ensure_folder(self.op.dst)
        if dst.is_inside(src) or src.is_inside(dst):
            self.conflict(self.op.dst, "merge folders must not contain each other", src, dst)
            return
        self._merge_into(src, dst)
        self.mark_new(dst, "merged")
        if src.origin is not None:
            self.mark_old(src.origin, "merged_away")
            self.vt.merges.append((src.origin, dst))
        if not src.children:
            src.detach()

    def _merge_into(self, src: Node, dst: Node) -> None:
        for child in list(src.children.values()):
            clash = dst.child(child.name)
            if clash is None:
                child.detach()
                dst.attach(child)
                self.mark_new(child, "moved_in")
                if child.origin is not None:
                    self.mark_old(child.origin, "moved_out")
            elif clash.is_dir and child.is_dir:
                self._merge_into(child, clash)
                if not child.children:
                    child.detach()
            else:
                self.conflict(f"{dst.path}/{child.name}",
                              "name exists in both folders", child, clash)


def _within(path: str, folder: str) -> bool:
    """True if `path` equals `folder` or lies below it (case-insensitive)."""
    p, f = path.casefold(), folder.casefold()
    return p == f or p.startswith(f + "/")


def _clone(node: Node) -> Node:
    copy = Node(node.name, node.is_dir, node.entry_id, node.size, node.origin)
    for child in node.children.values():
        copy.attach(_clone(child))
    return copy


def _finish(root: Node) -> None:
    """Fill recursive totals and the `changed` flag, bottom-up."""
    order = list(root.walk())
    for node in reversed(order):
        node.files = node.subfolders = node.bytes = 0
        node.changed = bool(node.marks)
        for child in node.children.values():
            if child.is_dir:
                node.files += child.files
                node.subfolders += 1 + child.subfolders
                node.bytes += child.bytes
            else:
                node.files += 1
                node.bytes += child.size
            node.changed = node.changed or child.changed
