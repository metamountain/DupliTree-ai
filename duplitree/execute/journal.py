"""Run journal of the plan executor.

Line-by-line journal records (``journal.jsonl``): the flushed line
writer used by a run, tolerant reading (a truncated tail is reported
and ignored) and the single-line appender used for ``undo.jsonl``.
The mirror-relative path a step record carries (``rel``) and the scan
root it was recorded under are derived here as well, as is the item
identity a step record carries and the run result wrapper.
"""

from __future__ import annotations

import json
import os
from stat import S_ISREG

from .paths import (
    _XLEN,
    _ensure_parent,
    rel_to_root,
    _within_abs,
)

#: Journal file name inside the run directory.
JOURNAL_NAME = "journal.jsonl"

#: Undo result journal name inside the run directory.
UNDO_NAME = "undo.jsonl"

#: Record types in the run journal (``"undo"`` for ``undo.jsonl``).
_RECORD_STEP = "step"
_RECORD_OP = "op"
_RECORD_UNDO = "undo"

#: Skip reason for an operation aborted because the journal could no
#: longer be written.
_JOURNAL_FAILED = "journal write failed"


# --------------------------------------------------------------------------- #
# journal reading (lenient: a truncated tail is reported, not fatal)          #
# --------------------------------------------------------------------------- #

def _journal_records(path: str, *, repair: bool = True) -> tuple[list[dict], list[str]]:
    """Read the JSON-lines file, tolerating a truncated tail.

    Returns ``(records, problems)``.  A final line that is not
    terminated by a newline (including a broken UTF-8 tail) is reported
    in ``problems`` and ignored; with ``repair`` (the default) the file
    is re-terminated with a newline so a later writer can continue it,
    and with ``repair=False`` the file is never touched (read-only
    listing and dry runs).  Complete lines that are not valid JSON
    objects are reported and skipped as well.  Only records that are
    JSON objects are returned.
    """
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except (OSError, ValueError, TypeError):
        return [], ["the journal could not be read"]
    records: list[dict] = []
    problems: list[str] = []
    chunks = data.split(b"\n")
    for index, chunk in enumerate(chunks):
        if not chunk.strip():
            continue
        if index == len(chunks) - 1 and not data.endswith(b"\n"):
            # the writer always terminates a complete line; an
            # unterminated final line was interrupted mid-write and may
            # not be valid UTF-8 or JSON at all
            problems.append(
                "the journal ends with a truncated line; it was ignored")
            if repair:
                try:
                    with open(path, "ab") as fh:
                        fh.write(b"\n")
                except (OSError, ValueError, TypeError):
                    problems.append(
                        "the truncated journal line could not be terminated")
            break
        try:
            text = chunk.decode("utf-8")
        except UnicodeDecodeError:
            problems.append(
                f"line {index + 1} is not valid UTF-8 and was skipped")
            continue
        try:
            parsed = json.loads(text)
        except ValueError:
            problems.append(
                f"line {index + 1} is not valid JSON and was skipped")
            continue
        if isinstance(parsed, dict):
            records.append(parsed)
        else:
            problems.append(
                f"line {index + 1} is not a JSON object and was skipped")
    return records, problems


# --------------------------------------------------------------------------- #
# journal                                                                      #
# --------------------------------------------------------------------------- #

class _Journal:
    """Line-by-line run journal.

    A failure to open or to write the journal sets :attr:`failed`; the
    executor then stops making any further filesystem changes and returns
    the result collected so far, so an unjournaled mutation can never be
    applied.
    """

    def __init__(self, path: str, dry: bool):
        self.path = path
        self.dry = dry
        self.failed = False
        self._fh = None

    def open(self) -> None:
        if self.dry:
            return
        try:
            _ensure_parent(self.path)
            self._fh = open(self.path, "a", encoding="utf-8", newline="\n")
        except (OSError, ValueError, TypeError):
            self.failed = True
            self._fh = None

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except OSError:
                pass
            self._fh = None

    def line(self, record: str, op_id: str, kind: str, src: str,
             dst: str | None, phase: str, status: str,
             extra: dict | None = None) -> None:
        """Write one JSON line (flushed immediately) unless in a dry run.

        ``record`` is ``"step"`` for a filesystem step record or ``"op"``
        for an operation summary record.  A write failure marks the
        journal failed (the executor then stops making further changes)
        instead of raising.
        """
        if self.dry or self.failed:
            return
        doc = {
            "record": record,
            "op_id": op_id,
            "kind": kind,
            "src": src,
            "dst": dst,
            "phase": phase,
            "status": status,
        }
        if extra:
            doc.update(extra)
        try:
            self._fh.write(json.dumps(doc, ensure_ascii=False) + "\n")
            self._fh.flush()
        except (OSError, ValueError, TypeError):
            self.failed = True
            self._fh = None


def _write_json_line(path: str, doc: dict) -> None:
    """Append one flushed JSON line to ``path`` (creating parents)."""
    _ensure_parent(path)
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(doc, ensure_ascii=False) + "\n")
        fh.flush()


def _step_rel(root: str, kind: str, src: str, dst: str | None) -> str | None:
    """The ``/``-separated path the mirror folder uses for a step.

    For steps inside the tree (move, rename, copy, makedirs) this is the
    destination relative to the scan root; for a bin step it is
    the source relative to the root (the path the bin location
    mirrors).  Returns ``None`` when the relevant path is not under the
    root.
    """
    if kind == "bin":
        path = src
    else:
        path = dst if dst is not None else src
    if not path or not _within_abs(path, root):
        return None
    return rel_to_root(path, root)


def _step_root(kind: str, src: str, dst: str | None,
               rel: str | None) -> str | None:
    """The scan root a step was recorded under, or ``None`` if it cannot
    be derived (the journal record carries no mirror-relative path).

    The in-tree path of a step (its destination for move, rename and
    copy, its source otherwise) is the scan root with the
    mirror-relative path appended; stripping that path recovers the
    root.  The tail of the in-tree path must equal the relative path
    exactly; anything else (a hand-edited journal) yields no root.
    """
    if not rel:
        return None
    # old journals spell the remove step "quarantine": both spellings
    # derive the same in-tree path (the step source)
    tree_path = (src if kind in ("bin", "quarantine")
                 else dst if dst is not None else src)
    bare = tree_path[len(_XLEN):] if tree_path.startswith(_XLEN) else tree_path
    parts = [part for part in rel.replace("\\", "/").split("/") if part]
    segments = bare.split(os.sep)
    if len(segments) <= len(parts):
        return None
    if segments[len(segments) - len(parts):] != parts:
        return None
    suffix = rel.replace("/", os.sep)
    root = bare[: len(bare) - len(suffix)].rstrip(os.sep)
    return root or None


# --------------------------------------------------------------------------- #
# step identity (the payload a step record carries)                            #
# --------------------------------------------------------------------------- #

def _identity(path: str) -> dict | None:
    """Identity of the item at ``path`` for later verification.

    Carries the size and ``mtime_ns`` of the item and, for regular files,
    the ``st_ino`` when it is non-zero.  Returns ``None`` when the path
    cannot be stat'ed.
    """
    try:
        st = os.stat(path)
    except OSError:
        return None
    if not S_ISREG(st.st_mode):
        # folders (and other special items) have no stable size or mtime:
        # the run may add or remove children in between, which changes the
        # folder's mtime; verify such items by their location only
        return None
    ident: dict = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
    if st.st_ino:
        ident["ino"] = st.st_ino
    return ident


def _identity_matches(ident: dict | None, path: str) -> bool:
    """True if the item at ``path`` matches the recorded identity.

    With no identity recorded, the path existing is enough.  A missing or
    unreadable path never matches.
    """
    if ident is None:
        return os.path.exists(path)
    try:
        st = os.stat(path)
    except OSError:
        return False
    if "size" in ident and st.st_size != ident["size"]:
        return False
    if "mtime_ns" in ident and st.st_mtime_ns != ident["mtime_ns"]:
        return False
    ino = ident.get("ino")
    return ino is None or ino == 0 or st.st_ino == ino
