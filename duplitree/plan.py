"""Plan model: an ordered list of proposed file operations with undo/redo.

This module is a pure data model for the new target tree of Duplitree AI:
a :class:`Plan` is an ordered list of :class:`Operation` objects (``mkdir``,
``move``, ``rename``, ``merge_folder``, ``remove``, ``copy``).  Nothing here
touches the filesystem.  Another module (``duplitree.vtree``) imports the API
of this module, so the names and signatures are a stable contract.

Plans can be saved to and loaded from a small JSON document::

    {"version": 1, "ops": [ {op fields...}, ... ]}

The undo history of a loaded plan is empty, and undo/redo are not persisted.

Only the standard library is used: ``dataclasses``, ``json``, ``os``,
``uuid``, ``collections`` and ``typing``.
"""

from __future__ import annotations

import json
import os
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Iterator

__all__ = [
    "KINDS",
    "STATUSES",
    "SOURCES",
    "PLAN_VERSION",
    "Operation",
    "Plan",
    "norm_path",
]

#: Kinds of file operations a plan can propose.
KINDS = ("mkdir", "move", "rename", "merge_folder", "remove", "copy")

#: Lifecycle states of an operation.
STATUSES = ("proposed", "accepted", "rejected", "done")

#: Where an operation was proposed from.
SOURCES = ("rule", "user")

#: Version of the JSON plan format written by :meth:`Plan.save`.
PLAN_VERSION = 1

#: Maximum number of undo steps kept in memory (oldest dropped).
UNDO_LIMIT = 500

#: Kinds that act on ``src`` only and therefore have no ``dst``.
_NO_DST_KINDS = ("mkdir", "remove")


def norm_path(path: str) -> str:
    """Normalize a relative tree path to forward-slash form.

    Backslashes are replaced with ``/``, leading and trailing slashes are
    stripped, and runs of ``/`` are collapsed.  The empty string stays the
    empty string (the root).  A ``.`` or ``..`` segment is rejected with
    :class:`ValueError` so that plan paths can never escape the tree root.
    """
    normalized = path.replace("\\", "/")
    for segment in normalized.split("/"):
        if segment in (".", ".."):
            raise ValueError(f"forbidden path segment {segment!r} in {path!r}")
    return "/".join(segment for segment in normalized.split("/") if segment)


@dataclass
class Operation:
    """One proposed file operation.

    ``src`` is always the relative path of the source item (never the root).
    For ``move``, ``merge_folder`` and ``copy`` the ``dst`` is the full new
    relative path of the item, not a parent folder.  For ``rename`` the
    ``dst`` is the new name only (no path separator).  ``mkdir`` and
    ``remove`` have no ``dst`` at all.
    """

    kind: str
    src: str
    dst: str | None = None
    stage: str = "manual"
    source: str = "user"
    reason: str = ""
    confidence: float = 1.0
    status: str = "proposed"
    id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"invalid kind {self.kind!r}; expected one of {KINDS}")
        if self.status not in STATUSES:
            raise ValueError(f"invalid status {self.status!r}; expected one of {STATUSES}")
        if self.source not in SOURCES:
            raise ValueError(f"invalid source {self.source!r}; expected one of {SOURCES}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence {self.confidence!r} must be within [0.0, 1.0]")
        self.src = norm_path(self.src)
        if self.src == "":
            raise ValueError("src must not be the root path")
        if self.kind in _NO_DST_KINDS:
            if self.dst is not None:
                raise ValueError(f"{self.kind} operations have no dst")
            self.dst = None
        else:
            if self.dst is None:
                raise ValueError(f"{self.kind} operation requires a dst")
            self.dst = norm_path(self.dst)
            if self.dst == "":
                raise ValueError(f"{self.kind} dst must not be empty")
            if self.kind == "rename" and "/" in self.dst:
                raise ValueError(
                    f"rename dst must be a bare name without '/': {self.dst!r}"
                )

    def to_dict(self) -> dict:
        """Return the JSON-ready dict form with all fields."""
        return {
            "kind": self.kind,
            "src": self.src,
            "dst": self.dst,
            "stage": self.stage,
            "source": self.source,
            "reason": self.reason,
            "confidence": self.confidence,
            "status": self.status,
            "id": self.id,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Operation":
        """Build an :class:`Operation` from a dict produced by :meth:`to_dict`."""
        return cls(**d)


class Plan:
    """An ordered, undoable list of :class:`Operation` objects.

    Operations are stored by reference: :meth:`get` and iteration return the
    very objects that were added, so a UI can keep per-operation state on
    them.  The ``status`` field of a stored operation is only changed
    through :meth:`set_status` / :meth:`set_status_many` (never by direct
    attribute assignment) so that every status change stays part of the
    undo/redo history.

    Every successful edit (``add``, ``add_many``, ``remove``,
    ``set_status``, ``set_status_many``), undo, and redo calls each
    subscribed callback once with no arguments.  Edits that fail validation
    leave the plan unchanged and do not notify.  The undo history is
    limited to :data:`UNDO_LIMIT` steps (oldest dropped); the redo stack
    is cleared by every new edit.
    """

    def __init__(self) -> None:
        self._order: list[str] = []
        self._by_id: dict[str, Operation] = {}
        self._undo: Deque[tuple] = deque(maxlen=UNDO_LIMIT)
        self._redo: Deque[tuple] = deque()
        self._subscribers: list[Callable[[], None]] = []

    # ------------------------------------------------------------------ #
    # access                                                             #
    # ------------------------------------------------------------------ #

    def get(self, op_id: str) -> Operation:
        """Return the stored operation for ``op_id`` (``KeyError`` if unknown)."""
        try:
            return self._by_id[op_id]
        except KeyError:
            raise KeyError(op_id) from None

    def __len__(self) -> int:
        return len(self._order)

    def __iter__(self) -> Iterator[Operation]:
        return (self._by_id[op_id] for op_id in self._order)

    def __contains__(self, op_id: str) -> bool:
        return op_id in self._by_id

    def ops(
        self,
        status: str | tuple[str, ...] | None = None,
        stage: str | None = None,
    ) -> list[Operation]:
        """Operations in plan order, optionally filtered by status and stage."""
        wanted = None
        if status is not None:
            wanted = (status,) if isinstance(status, str) else tuple(status)
        result: list[Operation] = []
        for op in self:
            if wanted is not None and op.status not in wanted:
                continue
            if stage is not None and op.stage != stage:
                continue
            result.append(op)
        return result

    # ------------------------------------------------------------------ #
    # notifications                                                      #
    # ------------------------------------------------------------------ #

    def subscribe(self, callback: Callable[[], None]) -> None:
        """Register ``callback`` to be called (with no arguments) on every edit."""
        self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[], None]) -> None:
        """Remove ``callback`` from the notification list (no-op if absent)."""
        if callback in self._subscribers:
            self._subscribers.remove(callback)

    def _notify(self) -> None:
        for callback in list(self._subscribers):
            callback()

    # ------------------------------------------------------------------ #
    # undo/redo mechanics                                                #
    # ------------------------------------------------------------------ #

    @property
    def can_undo(self) -> bool:
        """True if :meth:`undo` can roll back another edit."""
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        """True if :meth:`redo` can re-apply another edit."""
        return bool(self._redo)

    def _record(self, kind: str, payload: list, inverse_kind: str, inverse_payload: list) -> None:
        self._undo.append((kind, payload, inverse_kind, inverse_payload))
        self._redo.clear()

    def _apply(self, kind: str, payload: list) -> None:
        if kind == "insert":
            for op_id, op, index in payload:
                self._by_id[op_id] = op
                self._order.insert(index, op_id)
        elif kind == "remove":
            for op_id, _op, index in reversed(payload):
                del self._order[index]
                del self._by_id[op_id]
        elif kind == "status":
            for op_id, status in payload:
                self._by_id[op_id].status = status

    def _commit(self, kind: str, payload: list, inverse_kind: str, inverse_payload: list) -> None:
        self._apply(kind, payload)
        self._record(kind, payload, inverse_kind, inverse_payload)
        self._notify()

    def undo(self) -> bool:
        """Roll back the latest edit.  Returns ``False`` if nothing to undo."""
        if not self._undo:
            return False
        kind, payload, inverse_kind, inverse_payload = self._undo.pop()
        self._apply(inverse_kind, inverse_payload)
        self._redo.append((kind, payload, inverse_kind, inverse_payload))
        self._notify()
        return True

    def redo(self) -> bool:
        """Re-apply the latest undone edit.  Returns ``False`` if nothing to redo."""
        if not self._redo:
            return False
        kind, payload, inverse_kind, inverse_payload = self._redo.pop()
        self._apply(kind, payload)
        self._undo.append((kind, payload, inverse_kind, inverse_payload))
        self._notify()
        return True

    # ------------------------------------------------------------------ #
    # edits                                                              #
    # ------------------------------------------------------------------ #

    def _check_new_ids(self, ops: list[Operation]) -> None:
        seen: set[str] = set()
        for op in ops:
            if op.id in self._by_id:
                raise ValueError(f"operation id {op.id!r} already exists in the plan")
            if op.id in seen:
                raise ValueError(f"duplicate operation id {op.id!r} in one batch")
            seen.add(op.id)

    def add(self, op: Operation) -> Operation:
        """Append ``op`` to the plan (one undo step).  Returns the stored op.

        Raises :class:`ValueError` if the id already exists; the plan is
        left unchanged.
        """
        self._check_new_ids([op])
        index = len(self._order)
        self._commit(
            "insert", [(op.id, op, index)], "remove", [(op.id, op, index)]
        )
        return self._by_id[op.id]

    def add_many(self, ops: list[Operation]) -> list[Operation]:
        """Append several ops as one undo step.  Returns the stored ops in order.

        If any id is already in the plan (or duplicated within the batch) a
        :class:`ValueError` is raised and nothing is added.
        """
        self._check_new_ids(ops)
        base = len(self._order)
        payload = [(op.id, op, base + i) for i, op in enumerate(ops)]
        inverse = [(op.id, op, base + i) for i, op in enumerate(ops)]
        self._commit("insert", payload, "remove", inverse)
        return [self._by_id[op.id] for op in ops]

    def remove(self, op_id: str) -> None:
        """Remove an operation from the plan (one undo step).

        Undoing restores the operation at its original position.  Unknown
        ids raise :class:`KeyError` and leave the plan unchanged.
        """
        if op_id not in self._by_id:
            raise KeyError(op_id)
        index = self._order.index(op_id)
        op = self._by_id[op_id]
        self._commit("remove", [(op_id, op, index)], "insert", [(op_id, op, index)])

    @staticmethod
    def _check_status(status: str) -> None:
        if status not in STATUSES:
            raise ValueError(f"invalid status {status!r}; expected one of {STATUSES}")

    def set_status(self, op_id: str, status: str) -> None:
        """Change the status of one operation (one undo step).

        An invalid ``status`` raises :class:`ValueError`; an unknown ``op_id``
        raises :class:`KeyError`.  Both leave the plan unchanged.
        """
        self._check_status(status)
        if op_id not in self._by_id:
            raise KeyError(op_id)
        op = self._by_id[op_id]
        old = op.status
        self._commit("status", [(op_id, status)], "status", [(op_id, old)])

    def set_status_many(self, op_ids: list[str], status: str) -> None:
        """Change the status of several operations (one undo step).

        If ``status`` is invalid or any ``op_id`` is unknown the plan is left
        unchanged and a :class:`ValueError` or :class:`KeyError` is raised.
        """
        self._check_status(status)
        for op_id in op_ids:
            if op_id not in self._by_id:
                raise KeyError(op_id)
        old_payload = [(op_id, self._by_id[op_id].status) for op_id in op_ids]
        self._commit("status", [(op_id, status) for op_id in op_ids], "status", old_payload)

    # ------------------------------------------------------------------ #
    # persistence                                                        #
    # ------------------------------------------------------------------ #

    def save(self, path: str | os.PathLike) -> None:
        """Write the plan as JSON (UTF-8) atomically to ``path``.

        The document is ``{"version": 1, "ops": [...]}``; the write goes to
        ``path + ".tmp"`` first and is moved into place with
        :func:`os.replace`.  The undo history is not persisted.
        """
        document = {
            "version": PLAN_VERSION,
            "ops": [op.to_dict() for op in self],
        }
        target = os.fspath(path)
        tmp = target + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(document, fh, ensure_ascii=False, indent=1)
            fh.write("\n")
        try:
            os.replace(tmp, target)
        except OSError:
            os.remove(tmp)
            raise

    @classmethod
    def load(cls, path: str | os.PathLike) -> "Plan":
        """Load a plan written by :meth:`save` (undo history starts empty).

        An unknown ``version``, a document that is not a JSON object, or a
        malformed op entry raises :class:`ValueError`; a truncated document
        raises its :class:`json.JSONDecodeError` (a ``ValueError`` subclass).
        """
        # utf-8-sig accepts files saved with a BOM by Windows editors.
        with open(os.fspath(path), "r", encoding="utf-8-sig") as fh:
            document = json.load(fh)
        if not isinstance(document, dict):
            raise ValueError(
                f"plan document must be a JSON object, "
                f"got {type(document).__name__}"
            )
        if document.get("version") != PLAN_VERSION:
            raise ValueError(
                f"unknown plan version {document.get('version')!r}; "
                f"expected {PLAN_VERSION}"
            )
        ops = document.get("ops", [])
        if not isinstance(ops, (list, tuple)):
            raise ValueError(
                f"the plan's ops must be a JSON array, "
                f"got {type(ops).__name__}"
            )
        plan = cls()
        for raw in ops:
            if not isinstance(raw, dict):
                raise ValueError(
                    f"each op must be a JSON object, "
                    f"got {type(raw).__name__}"
                )
            try:
                op = Operation.from_dict(raw)
            except (TypeError, ValueError) as error:
                raise ValueError(f"invalid op {raw!r}: {error}") from error
            if op.id in plan._by_id:
                raise ValueError(f"duplicate operation id {op.id!r} in {path}")
            plan._by_id[op.id] = op
            plan._order.append(op.id)
        return plan
