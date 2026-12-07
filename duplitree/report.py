"""HTML report: a snapshot, plan, and duplicate result as one static page.

:func:`write_report` renders a single self-contained HTML file (inline CSS,
no JavaScript, no external URLs) in a minimal black style (``#000``
background, ``#d0d0d0`` text, monospace font) with English labels:

* a summary (scanned root and time, file/folder/byte counts, operation
  counts by kind and status, bytes freed by removals, conflict count),
* a table of every plan operation (kind, src, dst, stage, source,
  confidence, status, reason),
* the top :data:`TOP_GROUPS` duplicate groups by wasted bytes (only when a
  ``dupes`` result is passed),
* the conflicts reported by :func:`duplitree.vtree.build`.

Every value is HTML-escaped, and every tree path is rendered as a
``file:///`` link to the absolute path, percent-encoded (umlauts and
spaces included).  The write is atomic: the document goes to a unique
temporary file next to the target first and is moved into place with
:func:`os.replace`; on any failure the temporary file is removed.

Only the standard library is used: ``collections``, ``html``, ``os``,
``sqlite3``, ``tempfile`` and ``urllib.parse``.
"""

from __future__ import annotations

import html
import os
import sqlite3
import tempfile
from collections import Counter
from urllib.parse import quote

from duplitree.plan import KINDS, STATUSES
from duplitree.vtree import build

__all__ = [
    "TOP_GROUPS",
    "KIND_LABELS",
    "STATUS_LABELS",
    "write_report",
]

#: Maximum number of duplicate groups shown in the report.
TOP_GROUPS = 200

#: English display labels for operation kinds (unknown kinds show raw).
KIND_LABELS = {
    "mkdir": "Create folder",
    "move": "Move",
    "rename": "Rename",
    "merge_folder": "Merge folders",
    "remove": "Remove",
    "copy": "Copy",
}

#: English display labels for operation statuses (unknown values show raw).
STATUS_LABELS = {
    "proposed": "proposed",
    "accepted": "accepted",
    "rejected": "rejected",
    "done": "done",
}

_CSS = """
html, body { margin: 0; }
body {
  background: #000;
  color: #d0d0d0;
  font-family: Consolas, "Cascadia Mono", "DejaVu Sans Mono", monospace;
  font-size: 13px;
  line-height: 1.5;
  padding: 24px;
}
h1, h2 {
  font-weight: normal;
  text-transform: uppercase;
  letter-spacing: 0.1em;
  border-bottom: 1px solid #333;
  padding-bottom: 4px;
}
h1 { font-size: 16px; }
h2 { font-size: 13px; margin-top: 32px; }
table { border-collapse: collapse; width: 100%; }
th, td {
  text-align: left;
  vertical-align: top;
  padding: 3px 16px 3px 0;
  border-bottom: 1px solid #1a1a1a;
}
th {
  color: #777;
  font-weight: normal;
  font-size: 11px;
  text-transform: uppercase;
}
.num { text-align: right; }
th.num { text-align: right; }
code { color: #8a8a8a; }
a { color: #d0d0d0; text-decoration: none; border-bottom: 1px dotted #555; }
a:hover { color: #ffffff; }
.muted { color: #777; }
.reason { white-space: pre-wrap; }
"""

_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
{css}
</style>
</head>
<body>
<h1>{title}</h1>
{body}
</body>
</html>
"""


def _esc(value) -> str:
    """HTML-escape any value (quote-aware for attribute use)."""
    return html.escape(str(value), quote=True)


def _file_url(abs_path: str) -> str:
    """Percent-encoded ``file:///`` URL for an absolute path.

    Windows drive paths render as ``file:///D:/...`` (the drive letter is
    kept unencoded); every other character that is not a ``/`` separator
    is percent-encoded, so spaces and umlauts survive round-trips.
    """
    unix = abs_path.replace("\\", "/")
    drive, sep, rest = unix.partition(":")
    if sep and len(drive) == 1 and drive.isalpha():
        return f"file:///{drive}:{quote(rest, safe='/')}"
    return "file://" + quote(unix, safe="/")


def _link(root: str, rel: str) -> str:
    """A ``file:///`` link for a snapshot-relative path (``""`` is the root)."""
    if rel:
        full = os.path.join(root, *rel.split("/"))  # plain path: a long-path prefix breaks the URL
        text = rel
    else:
        full = root
        text = root
    return f'<a href="{_file_url(full)}">{_esc(text)}</a>'


def _pct(confidence: float) -> str:
    """Confidence as a percentage (e.g. ``1.0`` -> ``"100 %"``, ``0.85`` -> ``"85 %"``, ``0.825`` -> ``"82,5 %"``)."""
    text = f"{confidence * 100:.1f}".rstrip("0").rstrip(".")
    return text.replace(".", ",") + " %"


def _human_bytes(n: int) -> str:
    """Human-readable size in binary units (decimal comma)."""
    value = float(n)
    unit = "B"
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0:
            break
        value /= 1024.0
    if unit == "B":
        return f"{int(n)} {unit}"
    return f"{value:.1f}".replace(".", ",") + " " + unit


def _meta_value(snapshot, key: str) -> str:
    """One ``meta`` value of the snapshot database ("" when absent)."""
    conn = sqlite3.connect(snapshot.db_path)
    try:
        row = conn.execute(
            "SELECT value FROM meta WHERE key = ?", (key,)
        ).fetchone()
    finally:
        conn.close()
    return "" if row is None else str(row[0])


def _kind_cell(kind: str) -> str:
    # Unknown kinds are shown raw: the fallback label is escaped too, so
    # markup can never survive into the document.
    return f"{_esc(KIND_LABELS.get(kind, kind))} <code>{_esc(kind)}</code>"


def _status_cell(status: str) -> str:
    # Unknown statuses are shown raw: the fallback label is escaped too,
    # so markup can never survive into the document.
    return f"{_esc(STATUS_LABELS.get(status, status))} <code>{_esc(status)}</code>"


def _count_rows(names, labels, counts: Counter) -> list[str]:
    return [
        f"<tr><th>{labels.get(name, name)} <code>{_esc(name)}</code></th>"
        f"<td class='num'>{counts.get(name, 0)}</td></tr>"
        for name in names
    ]


def _summary_section(snapshot, plan, vt, removed_bytes: int) -> str:
    entries = snapshot.iter_entries()
    files = sum(1 for entry in entries if not entry.is_dir)
    folders = sum(1 for entry in entries if entry.is_dir) - 1  # root is excluded
    size = sum(entry.size for entry in entries)
    kind_counts = Counter(op.kind for op in plan)
    status_counts = Counter(op.status for op in plan)

    main = "".join(
        f"<tr><th>{label}</th><td>{value}</td></tr>"
        for label, value in [
            ("Root", _link(snapshot.root, "")),
            ("Scanned", _esc(_meta_value(snapshot, "scanned_at")) or "–"),
            ("Files", str(files)),
            ("Folders", str(folders)),
            ("Size", _human_bytes(size)),
            ("Operations", str(len(plan))),
            ("Bytes freed (Remove)", _human_bytes(removed_bytes)),
            ("Conflicts", str(len(vt.conflicts))),
        ]
    )
    kinds = "".join(_count_rows(KINDS, KIND_LABELS, kind_counts))
    statuses = "".join(_count_rows(STATUSES, STATUS_LABELS, status_counts))
    return (
        "<h2>Summary</h2>"
        f"<table>{main}</table>"
        f"<table><tr><th>Kind</th><th class='num'>Count</th></tr>{kinds}</table>"
        f"<table><tr><th>Status</th><th class='num'>Count</th></tr>{statuses}</table>"
    )


def _ops_section(snapshot, plan) -> str:
    root = snapshot.root
    if not len(plan):
        return "<h2>Operations</h2><p class='muted'>no operations in the plan</p>"
    rows = []
    for op in plan:
        if op.kind == "rename" and op.dst:
            # A rename destination is a bare name, not a path: link it
            # relative to the source's parent, never to the snapshot root.
            parent = op.src.rpartition("/")[0]
            dst = _link(root, f"{parent}/{op.dst}" if parent else op.dst)
        else:
            dst = _link(root, op.dst) if op.dst else "<span class='muted'>–</span>"
        rows.append(
            "<tr>"
            f"<td>{_kind_cell(op.kind)}</td>"
            f"<td>{_link(root, op.src)}</td>"
            f"<td>{dst}</td>"
            f"<td>{_esc(op.stage)}</td>"
            f"<td>{_esc(op.source)}</td>"
            f"<td class='num'>{_pct(op.confidence)}</td>"
            f"<td>{_status_cell(op.status)}</td>"
            f"<td class='reason'>{_esc(op.reason) or '–'}</td>"
            "</tr>"
        )
    return (
        "<h2>Operations</h2>"
        "<table><tr><th>Kind</th><th>Source</th><th>Target</th><th>Stage</th>"
        "<th>Origin</th><th class='num'>Confidence</th><th>Status</th>"
        f"<th>Reason</th></tr>{''.join(rows)}</table>"
    )


def _conflicts_section(snapshot, plan, vt) -> str:
    if not vt.conflicts:
        return "<h2>Conflicts</h2><p class='muted'>no conflicts</p>"
    ops_by_id = {op.id: op for op in plan}
    rows = []
    for conflict in vt.conflicts:
        op = ops_by_id.get(conflict.op_id)
        kind = op.kind if op is not None else "?"
        path = _link(snapshot.root, conflict.path) if conflict.path else "<code>&lt;Root&gt;</code>"
        rows.append(
            "<tr>"
            f"<td>{_kind_cell(kind)} <code>{_esc(conflict.op_id[:8])}</code></td>"
            f"<td>{path}</td>"
            f"<td class='muted'>{_esc(conflict.message)}</td>"
            "</tr>"
        )
    return (
        "<h2>Conflicts</h2>"
        "<table><tr><th>Operation</th><th>Path</th><th>Message</th></tr>"
        + "".join(rows)
        + "</table>"
    )


def _dupes_section(snapshot, dupes) -> str:
    if dupes is None:
        return ""
    groups = list(dupes.groups) if hasattr(dupes, "groups") else list(dupes)
    errors = list(dupes.errors) if hasattr(dupes, "errors") else []
    # Largest waste first; sorted() is stable, so a pre-sorted DupResult
    # keeps its digest-based tie order.
    top = sorted(groups, key=lambda g: -(g.size * (len(g.paths) - 1)))[:TOP_GROUPS]
    wasted = sum(group.size * (len(group.paths) - 1) for group in top)

    parts = [
        "<h2>Duplicates</h2>",
        f"<p class='muted'>{len(top)} Groups · {_human_bytes(wasted)} wasted"
        + (f" · {len(errors)} read errors</p>" if errors else "</p>"),
    ]
    if top:
        body = []
        for index, group in enumerate(top, 1):
            paths = "<br>".join(_link(snapshot.root, p) for p in group.paths)
            body.append(
                "<tr>"
                f"<td class='num'>{index}</td>"
                f"<td class='num'>{_human_bytes(group.size)}</td>"
                f"<td class='num'>{len(group.paths)}</td>"
                f"<td class='num'>{_human_bytes(group.size * (len(group.paths) - 1))}</td>"
                f"<td class='paths'>{paths}</td>"
                "</tr>"
            )
        parts.append(
            "<table><tr><th class='num'>#</th><th class='num'>Size</th>"
            "<th class='num'>Copies</th><th class='num'>Wasted</th>"
            f"<th>Files</th></tr>{''.join(body)}</table>"
        )
    if errors:
        error_rows = "".join(
            f"<tr><td><code>{_esc(path)}</code></td>"
            f"<td class='muted'>{_esc(message)}</td></tr>"
            for path, message in errors
        )
        parts.append(
            "<table><tr><th>Path</th><th>Message</th></tr>" + error_rows + "</table>"
        )
    return "".join(parts)


def _subtree_size(node) -> int:
    """Size a node still holds: its own ``size`` for files, the recursive
    total of its current children for folders.

    A file node's recursive ``bytes`` total is zero (it has no children),
    so the file's own ``size`` is what a removal actually frees.  Children
    already detached by an earlier operation are no longer part of the
    subtree, so their bytes are not counted twice.
    """
    size = 0
    stack = [node]
    while stack:
        current = stack.pop()
        if current is None:
            continue
        if current.is_dir:
            stack.extend(current.children.values())
        else:
            size += current.size
    return size


def _removed_bytes(vt, plan) -> int:
    """Bytes freed by each removal the virtual tree actually applied.

    A removal that the virtual tree skipped as a conflict frees nothing,
    and a removal frees exactly the size of the subtree its source still
    held at the moment it was applied: the detached node keeps its
    children, so the size is read from the virtual tree (a file counts its
    own ``size``, a folder the recursive total of what is still inside).
    Descendants removed by an earlier operation are already detached, so a
    child and its parent never count the same bytes twice.
    """
    conflicted = {conflict.op_id for conflict in vt.conflicts}
    total = 0
    for op in plan.ops(status=("accepted", "proposed")):
        if op.kind != "remove" or op.id in conflicted:
            continue
        old_node = vt.find_old(op.src)
        if old_node is None:
            continue  # a missing source is a conflict, so this cannot happen
        total += _subtree_size(vt._by_origin.get(old_node.path))
    return total


def write_report(
    path,
    snapshot,
    plan,
    *,
    dupes=None,
    title="Duplitree report",
) -> str:
    """Write one self-contained HTML report about ``snapshot`` and ``plan``.

    ``dupes`` may be a :class:`duplitree.dupes.DupResult` or a sequence of
    :class:`duplitree.dupes.DupGroup` (``None`` omits the section).  The
    conflicts section is computed with :func:`duplitree.vtree.build`.
    The file is written atomically: the document goes to a unique
    temporary file next to the target and is moved into place with
    :func:`os.replace`; on any failure the temporary file is removed and
    the error re-raised.  Returns the target path as a string.
    """
    vt = build(snapshot, plan)
    removed_bytes = _removed_bytes(vt, plan)

    body = "\n".join(
        section
        for section in (
            _summary_section(snapshot, plan, vt, removed_bytes),
            _ops_section(snapshot, plan),
            _conflicts_section(snapshot, plan, vt),
            _dupes_section(snapshot, dupes),
        )
        if section
    )
    document = _PAGE.format(title=_esc(title), css=_CSS, body=body)

    target = os.fspath(path)
    # A unique temporary file per write (never a shared "target.tmp" name,
    # so concurrent writers cannot clobber each other's temporary file).
    # On any failure - in the write or in the replace - the temporary
    # file is removed before the error is re-raised.
    tmp = None
    try:
        fd, tmp = tempfile.mkstemp(
            prefix=os.path.basename(target) + ".",
            suffix=".tmp",
            dir=os.path.dirname(os.path.abspath(target)),
        )
        try:
            fh = os.fdopen(fd, "w", encoding="utf-8", newline="\n")
        except BaseException:
            os.close(fd)
            raise
        with fh:
            fh.write(document)
        os.chmod(tmp, 0o644)  # mkstemp creates 0o600; keep the usual mode
        os.replace(tmp, target)
        tmp = None
    finally:
        if tmp is not None:
            try:
                os.remove(tmp)
            except OSError:
                pass
    return target
