"""Tests for the HTML report writer (duplitree.report)."""

from __future__ import annotations

import os
import re
import sqlite3
from html.parser import HTMLParser
from urllib.parse import unquote

import pytest

from duplitree.dupes import DupGroup
from duplitree.plan import Operation, Plan
from duplitree.report import TOP_GROUPS, write_report
from duplitree.snapshot import scan


@pytest.fixture()
def snap(tmp_path):
    root = tmp_path / "root"
    (root / "A" / "sub").mkdir(parents=True)
    (root / "A" / "a.txt").write_bytes(b"aaaa")
    (root / "A" / "sub" / "s.txt").write_bytes(b"ss")
    (root / "B").mkdir()
    (root / "B" / "b.txt").write_bytes(b"bbb")
    (root / "Doppel").mkdir()
    (root / "Doppel" / "x.txt").write_bytes(b"abcd")
    (root / "Kopie").mkdir()
    (root / "Kopie" / "x.txt").write_bytes(b"abcd")
    (root / "Prüfstatik  Wolber").mkdir()
    (root / "Prüfstatik  Wolber" / "x.pdf").write_bytes(b"x")
    (root / "top.txt").write_bytes(b"t")
    s = scan(str(root), str(tmp_path / "s.sqlite"))
    yield s
    s.close()


def make_plan(*ops) -> Plan:
    plan = Plan()
    for op in ops:
        plan.add(op)
    return plan


def inject_entry(snap, path: str, name: str, parent_path: str = "",
                 size: int = 1, is_dir: int = 0) -> None:
    """Add one entry row to the snapshot database (consistent parent id).

    ``scan()`` never records names that the OS forbids (e.g. ``<``), so the
    escaping test injects such an entry directly; ``parent_path`` resolves
    the parent row so the virtual tree stays consistent.
    """
    conn = sqlite3.connect(snap.db_path)
    try:
        row = conn.execute(
            "SELECT id FROM entries WHERE path = ?", (parent_path,)
        ).fetchone()
        parent_id = 1 if parent_path == "" else row[0]
        conn.execute(
            "INSERT INTO entries (path, parent_id, name, is_dir, size, mtime) "
            "VALUES (?, ?, ?, ?, ?, 0.0)",
            (path, parent_id, name, is_dir, size),
        )
        conn.commit()
    finally:
        conn.close()


def render(tmp_path, snap, plan, **kwargs) -> str:
    target = str(tmp_path / "report.html")
    write_report(target, snap, plan, **kwargs)
    with open(target, encoding="utf-8") as fh:
        return fh.read()


# ---------------------------------------------------------------------- #
# content present                                                        #
# ---------------------------------------------------------------------- #


def test_report_content_present(tmp_path, snap):
    plan = make_plan(
        Operation("mkdir", "Neu", stage="auto", source="rule",
                  reason="Ordner fehlt", confidence=0.5),
        Operation("move", "top.txt", "Neu/top.txt", status="accepted"),
        Operation("remove", "Doppel"),
        Operation("copy", "B", "B2", status="rejected"),
    )
    html = render(tmp_path, snap, plan, title="Mein <Bericht>")

    # document frame and style
    assert "<!DOCTYPE html>" in html
    assert '<html lang="en">' in html
    assert '<meta charset="utf-8">' in html
    assert "#000" in html and "#d0d0d0" in html
    assert "monospace" in html
    assert "<script" not in html.lower()
    assert 'src=' not in html and "http://" not in html and "https://" not in html

    # title is escaped, not injected
    assert "Mein <Bericht>" not in html
    assert "Mein &lt;Bericht&gt;" in html

    # summary values: 7 files, 6 subfolders, 19 bytes
    assert ">7<" in html
    assert ">6<" in html
    assert ">19 B<" in html
    assert ">4<" in html  # operation count
    # the root link shows the absolute path as visible text
    assert snap.root in html

    # operations table: values escaped and present
    assert "Create folder" in html and "<code>mkdir</code>" in html
    assert "Move" in html and "Rename" in html
    assert "Merge folders" in html and "Remove" in html
    assert "Copy" in html
    assert "Neu" in html and "auto" in html and "rule" in html
    assert "50 %" in html and "100 %" in html
    assert "proposed" in html and "accepted" in html
    assert "rejected" in html
    assert "Ordner fehlt" in html
    assert "top.txt" in html and "Doppel" in html

    # duplicate groups (as plain sequence of DupGroup)
    dupes = [DupGroup(4, "beispiel", ("Doppel/x.txt", "Kopie/x.txt"))]
    html2 = render(tmp_path, snap, plan, dupes=dupes)
    assert "Duplicates" in html2
    assert "4 B" in html2
    assert "Doppel/x.txt" in html2 and "Kopie/x.txt" in html2


def test_report_without_dupes_has_no_section(tmp_path, snap):
    html = render(tmp_path, snap, Plan())
    assert "Duplicates" not in html


# ---------------------------------------------------------------------- #
# escaping                                                               #
# ---------------------------------------------------------------------- #


def test_html_specials_in_file_names_are_escaped(tmp_path, snap):
    # The OS forbids '<' in names, so the entry is injected into the db;
    # the operation below makes the report actually render the path.
    inject_entry(snap, "Doppel/script <b> & copy.txt", "script <b> & copy.txt",
                 parent_path="Doppel", size=2)
    plan = make_plan(Operation("remove", "Doppel/script <b> & copy.txt"))
    html = render(tmp_path, snap, plan)

    # The raw markup must not appear anywhere in the document.
    assert "<script" not in html.lower()
    # The link text is HTML-escaped ...
    assert "script &lt;b&gt; &amp; copy.txt" in html
    # ... and the href is percent-encoded, so the raw name cannot survive.
    assert "script <b> & copy.txt" not in html
    assert "script%20%3Cb%3E%20%26%20copy.txt" in html


def test_unknown_status_fallback_label_is_escaped(tmp_path, snap):
    # Markup that lands in the public status field after construction
    # must not survive the unknown-status fallback label.
    op = Operation("remove", "top.txt")
    op.status = "status <b>x</b>"
    html = render(tmp_path, snap, make_plan(op))

    assert "status <b>x</b>" not in html
    assert "<b>" not in html
    assert "status &lt;b&gt;x&lt;/b&gt;" in html


# ---------------------------------------------------------------------- #
# file links                                                             #
# ---------------------------------------------------------------------- #


def test_umlaut_and_space_link_encoding(tmp_path, snap):
    plan = make_plan(Operation("move", "Prüfstatik  Wolber", "Archiv/Prüfstatik  Wolber"))
    html = render(tmp_path, snap, plan)

    # Space -> %20 (twice: "Prüfstatik  Wolber" has a double space),
    # ü -> %C3%BC in the file:/// href of the source path.
    assert "file:///" in html
    assert "Pr%C3%BCfstatik%20%20Wolber" in html
    # The visible link text stays human-readable.
    assert "Prüfstatik  Wolber" in html
    # The target path of the move is linked too; '/' stays a separator,
    # so the encoded form contains no %2F.
    assert "Archiv/Pr%C3%BCfstatik%20%20Wolber" in html
    assert "%2F" not in html


def test_root_link_uses_absolute_path(tmp_path, snap):
    html = render(tmp_path, snap, Plan())
    # The root link shows the absolute path as visible text ...
    assert snap.root in html
    # ... and its href is a file:/// URL of the encoded absolute path.
    start = html.index("file:///")
    href = html[start : html.index('"', start)]
    assert href.startswith("file:///")
    assert "%2F" not in href  # separators stay unencoded


def test_rename_destination_links_under_the_source_parent(tmp_path, snap):
    # A rename destination is a bare name: the link must point to
    # root/A/neuer.txt, not to root/neuer.txt.
    html = render(tmp_path, snap, make_plan(Operation("rename", "A/a.txt", "neuer.txt")))

    # The link text is the destination path relative to the snapshot root.
    match = re.search(r'<a href="([^"]*)">A/neuer\.txt</a>', html)
    assert match is not None
    href = match.group(1)
    assert href.startswith("file:///")
    expected = "file:///" + snap.root.replace("\\", "/") + "/A/neuer.txt"
    assert unquote(href) == expected


def test_rename_at_root_level_keeps_bare_destination(tmp_path, snap):
    # A source at the root has no parent: the destination stays the bare
    # name linked from the snapshot root.
    html = render(tmp_path, snap, make_plan(Operation("rename", "top.txt", "oben.txt")))
    match = re.search(r'<a href="([^"]*)">oben\.txt</a>', html)
    assert match is not None
    expected = "file:///" + snap.root.replace("\\", "/") + "/oben.txt"
    assert unquote(match.group(1)) == expected


# ---------------------------------------------------------------------- #
# edge cases                                                             #
# ---------------------------------------------------------------------- #


def test_empty_plan_report(tmp_path, snap):
    html = render(tmp_path, snap, Plan())
    assert "Summary" in html
    assert "no operations in the plan" in html
    assert "no conflicts" in html
    assert ">0<" in html
    # kind/status tables still list every known value with count zero
    for kind in ("mkdir", "move", "rename", "merge_folder", "remove", "copy"):
        assert f"<code>{kind}</code>" in html
    for status in ("proposed", "accepted", "rejected", "done"):
        assert f"<code>{status}</code>" in html


def test_conflicts_are_listed(tmp_path, snap):
    plan = make_plan(
        Operation("move", "top.txt", "B/b.txt"),  # target already exists
        Operation("remove", "does-not-exist"),    # source does not exist
    )
    html = render(tmp_path, snap, plan)
    assert "Conflicts" in html
    assert "no conflicts" not in html
    assert "target already exists" in html
    assert "source does not exist" in html
    assert "B/b.txt" in html
    assert "does-not-exist" in html
    # the conflict count in the summary matches the two conflicts
    assert html.count("Conflicts") >= 2  # summary row + section heading


def test_bytes_freed_by_removals(tmp_path, snap):
    # Doppel (1 file, 4 B) is removed; the rejected removal of A does not
    # free anything and must not be counted.
    plan = make_plan(
        Operation("remove", "Doppel", status="accepted"),
        Operation("remove", "A", status="rejected"),
    )
    html = render(tmp_path, snap, plan)
    # Only the accepted removal frees Doppel's 4 bytes.
    assert ">4 B<" in html
    # The rejected removal of A (6 bytes) must not be counted: if it were,
    # the summary row would read 10 B instead of 4 B.
    assert ">10 B<" not in html
    assert ">19 B<" in html  # snapshot size row stays untouched


def test_file_removal_counts_the_file_size(tmp_path, snap):
    # A file node's recursive byte total is zero; the freed amount must be
    # the file's own size (a.txt is 4 bytes).
    plan = make_plan(Operation("remove", "A/a.txt", status="accepted"))
    html = render(tmp_path, snap, plan)
    assert ">4 B<" in html
    assert ">0 B<" not in html


def test_child_then_parent_removal_counts_each_size_once(tmp_path, snap):
    # A/sub (2 B) is removed first, then A (a.txt 4 B + sub 2 B).  The
    # parent removal must not count sub's 2 bytes a second time: the
    # freed total is A's snapshot size (6 B), not 2 + 6 = 8 B.
    plan = make_plan(
        Operation("remove", "A/sub", status="accepted"),
        Operation("remove", "A", status="accepted"),
    )
    html = render(tmp_path, snap, plan)
    assert ">6 B<" in html
    assert ">8 B<" not in html


def test_removed_child_then_removed_source_twice_counts_once(tmp_path, snap):
    # Removing A/a.txt twice in a row: the second removal is a conflict
    # (the source is already gone) and must free nothing.
    plan = make_plan(
        Operation("remove", "A/a.txt", status="accepted"),
        Operation("remove", "A/a.txt", status="accepted"),
    )
    html = render(tmp_path, snap, plan)
    assert ">4 B<" in html
    assert ">8 B<" not in html


def test_top_200_limit(tmp_path, snap):
    groups = [DupGroup(2, f"digest{i:04d}", (f"f{i}/a.txt", f"f{i}/b.txt"))
              for i in range(TOP_GROUPS + 50)]
    html = render(tmp_path, snap, Plan(), dupes=groups)
    # all 201 groups waste 2 B; the pre-sort order is kept, so the last
    # 50 (the highest indices) are the ones cut off.
    assert "f0/a.txt" in html
    assert f"f{TOP_GROUPS - 1}/a.txt" in html
    assert f"f{TOP_GROUPS}/a.txt" not in html
    assert f"f{TOP_GROUPS + 49}/a.txt" not in html


# ---------------------------------------------------------------------- #
# parsed structure (html.parser)                                         #
# ---------------------------------------------------------------------- #


class _DocParser(HTMLParser):
    """Collects every ``<a>`` link and the rows/cells of every table."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.links: list[tuple[str, str]] = []  # (href, text)
        self.rows: list[list[str]] = []         # rows of every table
        self._row = None
        self._cell = None
        self._href = None
        self._text = None

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self._href = dict(attrs).get("href", "")
            self._text = ""
        elif tag == "tr":
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = ""

    def handle_data(self, data):
        if self._cell is not None:
            self._cell += data
        if self._text is not None:
            self._text += data

    def handle_endtag(self, tag):
        if tag == "a":
            self.links.append((self._href, self._text.strip()))
            self._href = self._text = None
        elif tag in ("td", "th"):
            if self._cell is not None:
                self._row.append(self._cell.strip())
            self._cell = None
        elif tag == "tr":
            if self._row is not None:
                self.rows.append(self._row)
            self._row = None


def _decoded_file_url(abs_path: str) -> str:
    """The percent-decoding reversed ``file:///`` URL of an absolute path."""
    unix = abs_path.replace("\\", "/")
    drive, sep, rest = unix.partition(":")
    if sep and len(drive) == 1 and drive.isalpha():
        return f"file:///{drive}:{rest}"
    return "file://" + unix


def test_report_structure_parsed_from_html(tmp_path, snap):
    plan = make_plan(
        Operation("move", "top.txt", "B/b.txt"),   # target already exists
        Operation("remove", "does-not-exist"),     # source does not exist
    )
    # 205 duplicate groups with distinct sizes: the TOP_GROUPS limit cuts
    # off the five smallest groups, so the row order is deterministic.
    groups = [
        DupGroup(i + 1, f"digest{i:04d}", (f"f{i}/a.txt", f"f{i}/b.txt"))
        for i in range(TOP_GROUPS + 5)
    ]
    html = render(tmp_path, snap, plan, dupes=groups)

    parser = _DocParser()
    parser.feed(html)
    parser.close()

    # -- every link is a file:/// URL that decodes to the exact path ----
    root = snap.root

    def link(rel: str) -> tuple[str, str]:
        abs_path = root if rel == "" else os.path.join(root, *rel.split("/"))
        return (rel, _decoded_file_url(abs_path))

    expected_links = [
        (root, _decoded_file_url(root)),  # summary "Root" row shows the root
        link("top.txt"), link("B/b.txt"),        # operation source/target
        link("does-not-exist"),
        link("B/b.txt"), link("does-not-exist"),  # conflict paths
    ]
    for row in range(TOP_GROUPS):
        index = TOP_GROUPS + 5 - (row + 1)  # size index, largest waste first
        for suffix in ("a.txt", "b.txt"):
            expected_links.append(link(f"f{index}/{suffix}"))

    decoded = [(text, unquote(href)) for href, text in parser.links]
    assert sorted(decoded) == sorted(expected_links)
    assert all(href.startswith("file:///") for href, _ in parser.links)
    assert len(parser.links) == TOP_GROUPS * 2 + 6

    # -- summary: the conflict count cell matches the two conflicts -----
    summary = parser.rows[parser.rows.index(["Root", root]) + 7]
    assert summary == ["Conflicts", "2"]

    # -- conflicts table: one row per conflict, in plan order ------------
    i = parser.rows.index(["Operation", "Path", "Message"])
    conflict_rows = parser.rows[i + 1 : i + 3]
    assert len(conflict_rows) == 2
    assert conflict_rows[0][2] == "target already exists"
    assert conflict_rows[1][2] == "source does not exist"

    # -- duplicate table: exactly TOP_GROUPS rows, largest waste first ---
    j = parser.rows.index(["#", "Size", "Copies", "Wasted", "Files"])
    dup_rows = parser.rows[j + 1 : j + 1 + TOP_GROUPS]
    assert len(dup_rows) == TOP_GROUPS
    for row_number, cells in enumerate(dup_rows, 1):
        index = TOP_GROUPS + 5 - row_number
        size = index + 1
        assert cells[0] == str(row_number)
        assert cells[1] == f"{size} B"
        assert cells[2] == "2"
        assert cells[3] == f"{size} B"
        # The two path links are joined by a separator without text.
        assert cells[4] == f"f{index}/a.txtf{index}/b.txt"


# ---------------------------------------------------------------------- #
# atomic write                                                           #
# ---------------------------------------------------------------------- #


def _tmp_leftovers(folder):
    return [p.name for p in folder.iterdir() if p.name.endswith(".tmp")]


def test_write_report_success_leaves_no_temp_file(tmp_path, snap):
    target = tmp_path / "report.html"
    write_report(str(target), snap, Plan())
    assert os.path.exists(str(target))
    assert _tmp_leftovers(tmp_path) == []


def test_write_report_uses_a_unique_temp_file(tmp_path, snap, monkeypatch):
    # Two concurrent writers to the same destination must not share one
    # fixed "<path>.tmp" file: the temporary name has to be unique.  The
    # replace is spied on so the written temporary name can be checked
    # even though the failure removes it again.
    target = tmp_path / "report.html"
    seen = []

    def fake_replace(src, dst):
        seen.append(os.path.basename(str(src)))
        raise OSError("blocked replace")

    monkeypatch.setattr(os, "replace", fake_replace)
    with pytest.raises(OSError):
        write_report(str(target), snap, Plan())

    assert len(seen) == 1
    assert seen[0] != "report.html.tmp"  # the old fixed temporary name
    assert seen[0].endswith(".tmp")
    # The temporary file was removed after the failed write.
    assert _tmp_leftovers(tmp_path) == []
    assert not target.exists()


def test_write_report_cleans_up_when_the_write_fails(tmp_path, snap, monkeypatch):
    # A failure between creating the temporary file and os.replace (here
    # in the write itself) must still remove the temporary file.
    target = tmp_path / "report.html"

    def fake_fdopen(fd, *args, **kwargs):
        raise OSError("blocked write")

    monkeypatch.setattr(os, "fdopen", fake_fdopen)
    with pytest.raises(OSError, match="blocked write"):
        write_report(str(target), snap, Plan())

    assert _tmp_leftovers(tmp_path) == []
    assert not target.exists()


def test_write_report_cleans_up_when_the_replace_fails(tmp_path, snap):
    blocker = tmp_path / "blocker"
    blocker.mkdir()
    with pytest.raises(OSError):
        write_report(str(blocker), snap, Plan())  # os.replace onto a folder
    assert _tmp_leftovers(tmp_path) == []
    assert not (tmp_path / "blocker").is_file()
