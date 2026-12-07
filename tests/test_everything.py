"""Tests for the Everything-based scanner (duplitree.everything).

The unit tests use a fake ``runner`` (the injectable subprocess stand-in)
so they run without the Everything service; the detection, import and
row-equality tests drive the same argv contract through ``FakeEs``, a
small fake es.exe that answers the probes and writes genuine UTF-8 BOM
CSV exports to disk for the streaming path.  The integration tests
(marked ``service``) create their trees under pytest's ``tmp_path`` and
poll for up to 5 s until the tree is in the index; they skip with a
clear reason when the es.exe client or the service is unavailable, or
when the index does not cover ``tmp_path`` in time.
"""

from __future__ import annotations

import csv
import io
import logging
import os
import queue
import random
import shutil
import subprocess
import threading
import time

import pytest

from duplitree import everything, snapshot
from duplitree.everything import (
    EverythingError,
    available,
    find_es,
    scan_with_everything,
)

# The service probe runs once per session and is cached: the integration
# tests skip with its reason instead of re-probing on every call.
_service_cache: tuple[str | None, str] | None = None


def _probe_service() -> tuple[str | None, str]:
    """Return ``(es_path, skip_reason)``; exactly one of the two is set."""
    global _service_cache
    if _service_cache is None:
        es = find_es()
        if es is None:
            _service_cache = (None, "es.exe client not found")
        elif not available(es=es):
            _service_cache = (es, "Everything service not available")
        else:
            _service_cache = (es, "")
    return _service_cache


def make_csv(*rows: tuple[str, str, str, str]) -> str:
    """Build es.exe-style CSV text from (path, size, date, attributes) rows."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    for row in rows:
        writer.writerow(list(row))
    return buf.getvalue()


class FakeRunner:
    """Stand-in for the es.exe query execution: returns canned CSV text."""

    def __init__(self, text: str = ""):
        self.text = text
        self.calls: list[tuple[str, str, int | None]] = []

    def __call__(self, exe: str, query: str, limit: int | None) -> str:
        self.calls.append((exe, query, limit))
        return self.text


class _FakeProc:
    def __init__(self, returncode: int, stderr: bytes = b"",
                 stdout: bytes = b""):
        self.returncode = returncode
        self.stderr = stderr
        self.stdout = stdout


class _FakePopen:
    """A ``subprocess.Popen`` stand-in behind :class:`FakeEs`.

    The child "runs" inside :meth:`communicate` (the export is written at
    that moment, like es.exe).  ``FakeEs.stuck`` models an export that
    never finishes: ``communicate`` keeps raising ``TimeoutExpired`` until
    :meth:`kill` is called (tests drive cancellation this way);
    ``FakeEs.exit_code`` models the client dying mid-way (a non-zero exit
    without a complete CSV).
    """

    def __init__(self, es: "FakeEs", argv: list[str]) -> None:
        self._es = es
        self._argv = argv
        self.returncode: int | None = None
        self.stderr = b""
        self.killed = False

    def communicate(self, timeout=None):
        if self.returncode is not None:
            return (b"", self.stderr)
        if self._es.state != "ready":
            self.returncode = 8
            self.stderr = b"Error 8: Everything IPC not found."
            return (b"", self.stderr)
        if self._es.stuck:
            time.sleep(min(timeout, 0.1) if timeout else 0.1)
            raise subprocess.TimeoutExpired(cmd=self._argv[0],
                                            timeout=timeout)
        args = self._argv[1:]
        if "-export-csv" not in args:
            self.returncode = 1
            self.stderr = b"fake es: unrecognised switches"
            return (b"", self.stderr)
        if self._es.exit_code not in (None, 0):
            self.returncode = self._es.exit_code
            self.stderr = (self._es.stderr or b"fake es: export died mid-way")
            return (b"", self.stderr)
        out = args[args.index("-export-csv") + 1]
        if self._es.csv_bytes is not None:
            with open(out, "wb") as fh:
                fh.write(self._es.csv_bytes)
        else:
            limit = None
            if "-n" in args:
                limit = int(args[args.index("-n") + 1])
            rows = self._es.rows[:limit] if limit is not None else self._es.rows
            buf = io.StringIO()
            csv.writer(buf, lineterminator="\r\n").writerows(rows)
            with open(out, "w", encoding="utf-8-sig", newline="") as fh:
                fh.write(buf.getvalue())
        self.returncode = 0
        return (b"", b"")

    def poll(self):
        if self.killed:
            return -9
        if self._es.stuck:
            return None  # the child never finishes on its own
        return self.returncode

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    def wait(self) -> int:
        return self.returncode


class FakeEs:
    """A fake ``es.exe`` client: a stand-in for ``subprocess.run`` *and*
    ``subprocess.Popen``.

    Emulates the command-line switches the package sends (task 45, part E):
    ``-get-everything-version`` (exit 8 = IPC window missing, i.e. the
    service is down; exit 0 with the version on stdout otherwise),
    ``-get-result-count <query>`` (answers from ``counts``, keyed by the
    exact query string), and ``-export-csv <path>`` with an optional
    ``-n <limit>``.  The export is honoured for real: the CSV is written
    to the requested file as UTF-8 with BOM and CRLF line breaks, exactly
    like ``es.exe -utf8-bom``, so the streaming read path runs on a
    genuine file on disk (via :meth:`popen` / :class:`_FakePopen`).

    Configuration:

    * ``state`` -- ``"ready"`` or ``"not_running"`` (the service answer);
    * ``counts`` -- ``{query: result-count}`` for ``-get-result-count``;
    * ``rows`` -- ``[(path, size, date, attributes), ...]`` written by the
      export; the fake is deliberately lenient about the query itself
      (it always exports ``rows``, capped by ``-n``): the package enforces
      the root restriction client-side, the same way the real scan path
      does;
    * ``exit_code`` -- the client dies mid-export (non-zero exit, no
      complete CSV) instead of writing one;
    * ``csv_bytes`` -- raw bytes written as the export instead of
      ``rows`` (tests feed garbage that is not valid UTF-8);
    * ``stuck`` -- the export never finishes until the child is killed
      (tests drive cancellation of a running export).
    """

    def __init__(self, state: str = "ready", counts: dict | None = None,
                 rows=(), version: str = "1.4.1.1030", exit_code: int | None = None,
                 csv_bytes: bytes | None = None, stuck: bool = False,
                 stderr: bytes = b"") -> None:
        self.state = state
        self.counts = dict(counts or {})
        self.rows = list(rows)
        self.version = version
        self.exit_code = exit_code
        self.csv_bytes = csv_bytes
        self.stuck = stuck
        self.stderr = stderr
        self.calls: list[list[str]] = []
        self.last_process: _FakePopen | None = None

    def _down(self) -> "_FakeProc":
        return _FakeProc(8, b"Error 8: Everything IPC not found.")

    def run(self, argv, **kwargs) -> _FakeProc:
        """Pretend to be ``es.exe`` invoked via ``subprocess.run``."""
        self.calls.append(list(argv))
        args = argv[1:]
        if self.state != "ready":
            return self._down()
        if "-get-everything-version" in args:
            return _FakeProc(0, stdout=self.version.encode("utf-8"))
        if "-get-result-count" in args:
            i = args.index("-get-result-count")
            query = args[i + 1] if i + 1 < len(args) else ""
            return _FakeProc(0, stdout=str(self.counts.get(query, 0))
                              .encode("utf-8"))
        return _FakeProc(1, b"fake es: unrecognised switches")

    def popen(self, argv, **kwargs) -> _FakePopen:
        """Pretend to be ``es.exe`` spawned via ``subprocess.Popen``."""
        self.calls.append(list(argv))
        process = _FakePopen(self, list(argv))
        self.last_process = process
        return process


def _install_fake_es(monkeypatch, fake: FakeEs) -> None:
    """Route both ``subprocess.run`` and ``subprocess.Popen`` to ``fake``."""
    monkeypatch.setattr(everything.subprocess, "run", fake.run)
    monkeypatch.setattr(everything.subprocess, "Popen", fake.popen)


# ---------------------------------------------------------------------------
# find_es / available
# ---------------------------------------------------------------------------


def test_find_es_prefers_tools_directory():
    path = everything.find_es()
    expected = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(everything.__file__))),
        "tools",
        "es.exe",
    )
    if os.path.isfile(expected):
        assert path == expected
    else:
        assert path is None or os.path.exists(path)


def test_available_missing_client_returns_false():
    assert everything.available(es=os.path.join("no", "such", "es.exe")) is False


def test_available_service_down_returns_false(monkeypatch):
    # es.exe exits non-zero when the Everything IPC endpoint is missing.
    monkeypatch.setattr(
        everything.subprocess, "run",
        lambda *a, **k: _FakeProc(8, b"Error 8: Everything IPC not found."),
    )
    assert everything.available(es="es.exe") is False


def test_available_answers_true_on_exit_code_zero(monkeypatch):
    monkeypatch.setattr(
        everything.subprocess, "run", lambda *a, **k: _FakeProc(0)
    )
    assert everything.available(es="es.exe") is True


# ---------------------------------------------------------------------------
# select_scanner
# ---------------------------------------------------------------------------


def test_select_scanner_without_client_picks_filesystem(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="duplitree.everything")
    monkeypatch.setattr(everything, "find_es", lambda: None)
    scanner, reason = everything.select_scanner()
    assert scanner == "filesystem"
    assert "not found" in reason
    assert "filesystem" in caplog.text


def test_select_scanner_service_down_picks_filesystem(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="duplitree.everything")
    monkeypatch.setattr(everything, "find_es", lambda: "es.exe")
    monkeypatch.setattr(
        everything.subprocess, "run",
        lambda *a, **k: _FakeProc(8, b"Error 8: Everything IPC not found."),
    )
    scanner, reason = everything.select_scanner()
    assert scanner == "filesystem"
    assert "service not running" in reason
    assert "filesystem" in caplog.text


def test_select_scanner_service_up_picks_everything(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="duplitree.everything")
    monkeypatch.setattr(everything, "find_es", lambda: "es.exe")
    monkeypatch.setattr(
        everything.subprocess, "run", lambda *a, **k: _FakeProc(0)
    )
    scanner, reason = everything.select_scanner()
    assert scanner == "everything"
    assert "service up" in reason
    assert "everything" in caplog.text


def test_rel_under_root_volume_and_subfolder():
    # The single drive-aware helper: containment and relative-path
    # computation must work for volume roots (no double separator) as well
    # as plain subfolders; the relative part keeps the on-disk case.
    assert everything._rel_under_root("D:", "D:\\") == ""  # CSV-stripped root row
    assert everything._rel_under_root("D:\\", "D:\\") == ""
    assert everything._rel_under_root("D:\\a.txt", "D:\\") == "a.txt"
    assert everything._rel_under_root("E:\\a.txt", "D:\\") is None
    assert everything._rel_under_root("D:\\a\\c.txt", "D:\\a") == "c.txt"
    assert everything._rel_under_root("D:/a/c.txt", "D:\\a") == "c.txt"
    assert everything._rel_under_root("d:\\A\\x.txt", "D:\\a") == "x.txt"
    # A sibling whose name extends the root's name is outside the root.
    assert everything._rel_under_root("D:\\ab\\c.txt", "D:\\a") is None


def test_rel_under_root_unc_root():
    root = "\\\\server\\share\\a"
    assert everything._rel_under_root(root, root) == ""
    assert everything._rel_under_root(root + "\\f.txt", root) == "f.txt"
    assert everything._rel_under_root("\\\\SERVER\\SHARE\\a\\f.txt", root) == "f.txt"
    assert everything._rel_under_root("\\\\server\\share\\ab\\f.txt", root) is None
    assert everything._rel_under_root("C:\\x\\f.txt", root) is None


# ---------------------------------------------------------------------------
# scan_with_everything with a fake runner
# ---------------------------------------------------------------------------

FAKE_DATE = "2026-01-02T03:04:05"


def _scan_rows(root: str):
    """Canned CSV rows for a tree with skips, links, and special names.

    Like a genuine export of the scoped ``path:`` phrase, the list
    contains the root folder itself (the import re-creates it from an
    ``lstat`` and drops the row).
    """
    return make_csv(
        (root, "0", FAKE_DATE, "16"),
        (root + "\\sub", "0", FAKE_DATE, "16"),
        (root + "\\sub\\a.txt", "5", FAKE_DATE, "32"),
        (root + "\\b.txt", "5", FAKE_DATE, "32"),
        (root + "\\c.txt", "0", FAKE_DATE, "32"),
        (root + "\\desktop.ini", "1", FAKE_DATE, "32"),
        (root + "\\@eaDir", "0", FAKE_DATE, "16"),
        (root + "\\@eaDir\\x.txt", "1", FAKE_DATE, "32"),
        (root + "\\.duplitree-bin", "0", FAKE_DATE, "16"),
        (root + "\\.duplitree-bin\\deadbeef\\top.txt", "1",
         FAKE_DATE, "32"),
        (root + "\\loop", "0", FAKE_DATE, "1040"),  # dir reparse point
        (root + "\\Rlink", "0", FAKE_DATE, "1056"),  # file reparse point
        (root + "\\Ümlaut dir", "0", FAKE_DATE, "16"),
        (root + r'\Ümlaut dir\grüße, "q".txt', "3", FAKE_DATE, "32"),
    )


def test_scan_with_fake_rows(tmp_path):
    root = tmp_path / "esroot"
    root.mkdir()
    db = str(tmp_path / "es.sqlite")
    runner = FakeRunner(_scan_rows(str(root)))
    snap = scan_with_everything(str(root), db, runner=runner, es="es.exe")
    try:
        (exe, query, limit) = runner.calls[0]
        assert query == f'path:"{everything._path_phrase(str(root))}"'
        assert limit is None

        assert snap.root == str(root)
        entries = snap.iter_entries()
        # ids are assigned parent-before-child (ascending path depth)
        assert [e.path for e in entries] == [
            "", "b.txt", "c.txt", "sub", "Ümlaut dir",
            "sub/a.txt", r'Ümlaut dir\grüße, "q".txt'.replace("\\", "/"),
        ]
        # Skipped names and the contents of skipped dirs are absent.
        assert snap.by_path("desktop.ini") is None
        assert snap.by_path("@eaDir") is None
        assert snap.by_path("@eaDir/x.txt") is None
        # The volume-root bin folder (and its binned items)
        # lives inside the scanned tree: the index rows must be dropped
        # so a rescan never shows them or the folder as an empty folder.
        assert snap.by_path(".duplitree-bin") is None
        assert snap.by_path(".duplitree-bin/deadbeef/top.txt") is None
        # Links are recorded as errors, never as entries.
        assert snap.by_path("loop") is None
        assert snap.errors() == [
            ("loop", "skipped link"),
            ("Rlink", "skipped link"),
        ]

        sub = snap.by_path("sub")
        leaf = snap.by_path("sub/a.txt")
        assert sub is not None and sub.is_dir and sub.size == 0
        assert leaf is not None and leaf.parent_id == sub.id
        assert leaf.size == 5
        assert leaf.mtime == pytest.approx(
            everything._parse_mtime(FAKE_DATE)
        )
        root_entry = snap.get(snap.root_id)
        assert root_entry.name == "esroot" and root_entry.parent_id is None

        assert snap.stats(snap.root_id) == snapshot.FolderStats(
            files=4, subfolders=2, bytes=13
        )
        assert snap.stats(sub.id) == snapshot.FolderStats(1, 0, 5)
        umlaut = snap.by_path("Ümlaut dir")
        assert snap.stats(umlaut.id) == snapshot.FolderStats(1, 0, 3)
    finally:
        snap.close()


def test_scan_progress_callback(tmp_path):
    root = tmp_path / "progressroot"
    root.mkdir()
    rows = [(str(root), "0", FAKE_DATE, "16")]
    rows += [
        (f"{root}\\f{i:03d}.txt", "0", FAKE_DATE, "32") for i in range(450)
    ]
    calls: list[tuple[int, str]] = []
    scan_with_everything(
        str(root),
        str(tmp_path / "p.sqlite"),
        progress=lambda n, p: calls.append((n, p)),
        runner=FakeRunner(make_csv(*rows)),
        es="es.exe",
    )
    # 451 entries in total: the callback fires at 200 and 400 only.
    assert [n for n, _ in calls] == [200, 400]


def test_scan_tree_progress_callbacks(tmp_path):
    """tree_progress states match the disk scan's contract on index rows."""
    root = str(tmp_path / "estree")
    os.mkdir(root)
    rows = [(root, "0", FAKE_DATE, "16")]
    for t in range(10):
        rows.append((f"{root}\\t{t:02d}", "0", FAKE_DATE, "16"))
        for f in range(19):
            rows.append((
                f"{root}\\t{t:02d}\\f{f:02d}.bin", "1", FAKE_DATE, "32"))
    rows.append((f"{root}\\top.txt", "5", FAKE_DATE, "32"))
    rows.append((f"{root}\\t00\\deep", "0", FAKE_DATE, "16"))
    rows.append((f"{root}\\t00\\deep\\x.bin", "7", FAKE_DATE, "32"))

    calls: list[dict] = []

    def tree_progress(state):
        calls.append({
            "entries": state["entries"],
            "bytes": state["bytes"],
            "level": state["level"],
            "top": dict(state["top"]),
            "sub": {k: dict(v) for k, v in state["sub"].items()},
        })

    db = str(tmp_path / "estree.sqlite")
    scan_with_everything(root, db, tree_progress=tree_progress,
                         runner=FakeRunner(make_csv(*rows)), es="es.exe")
    # root + 11 level-1 + 191 level-2 + 1 level-3 = 204 entries: the
    # interval callback fires once (at 200, inside the level-2 pass) and
    # the final state covers the whole tree.  Rows are sorted by path, so
    # the per-folder counters below are exact.
    assert [c["entries"] for c in calls] == [200, 204]

    first = calls[0]
    assert first["level"] == 2
    assert first["bytes"] == 5 + 187  # top.txt + 187 one-byte files
    assert first["top"]["t00"] == 19
    assert first["top"]["t05"] == 19
    assert first["top"]["t09"] == 16
    assert first["sub"] == {"t00": {"deep": 0}}

    last = calls[-1]
    assert last["level"] == 3
    assert last["bytes"] == 5 + 190 + 7
    assert last["top"]["t00"] == 19 + 7  # deep/x.bin charged to t00
    assert all(last["top"][f"t{t:02d}"] == 19 for t in range(1, 10))
    assert last["sub"] == {"t00": {"deep": 7}}


def test_everything_progress_charges_deeper_files_to_level_two(tmp_path):
    root = str(tmp_path)
    rows = [(root, "0", FAKE_DATE, "16")]
    rows += [(root + suffix, size, FAKE_DATE, attributes) for suffix, size, attributes in (
        ("\\top", "0", "16"), ("\\top\\sub", "0", "16"),
        ("\\top\\sub\\deep", "0", "16"), ("\\top\\sub\\deep\\file.bin", "9", "32"),
    )]
    states = []
    scan_with_everything(root, str(tmp_path / "snapshot.sqlite"), tree_progress=states.append,
                         runner=FakeRunner(make_csv(*rows)), es="es.exe").close()
    assert states[-1]["level"] == 4
    assert states[-1]["sub"] == {"top": {"sub": 9}}


def test_scan_rescan_replaces_previous_content(tmp_path):
    root = str(tmp_path / "rescanroot")
    os.mkdir(root)
    db = str(tmp_path / "r.sqlite")
    scan_with_everything(
        root, db,
        runner=FakeRunner(make_csv(
            (root, "0", FAKE_DATE, "16"),
            (root + "\\old.txt", "3", FAKE_DATE, "32"))),
        es="es.exe",
    ).close()
    with scan_with_everything(
        root, db,
        runner=FakeRunner(make_csv(
            (root, "0", FAKE_DATE, "16"),
            (root + "\\new.txt", "6", FAKE_DATE, "32"))),
        es="es.exe",
    ) as snap:
        assert snap.by_path("new.txt") is not None
        assert snap.by_path("old.txt") is None
        assert snap.stats(snap.root_id) == snapshot.FolderStats(1, 0, 6)


def test_scan_volume_root_keeps_descendants(tmp_path, monkeypatch):
    # Regression: scanning a populated drive root rejected every descendant
    # (the containment prefix "D:\\" + "\\" matches nothing), so the scan
    # replaced a valid snapshot with a root-only database.  The rows are
    # synthetic and "D:\\" is never touched on disk: the lstat of the scan
    # root is faked onto a real directory under tmp_path.
    standin = str(tmp_path / "volumeroot")
    os.mkdir(standin)
    monkeypatch.setattr(
        os, "lstat",
        lambda path, follow_symlinks=False: os.stat(
            standin, follow_symlinks=follow_symlinks
        ),
    )
    text = make_csv(
        ("D:\\", "0", FAKE_DATE, "16"),
        ("D:\\top.txt", "5", FAKE_DATE, "32"),
        ("D:\\sub", "0", FAKE_DATE, "16"),
        ("D:\\sub\\a.txt", "5", FAKE_DATE, "32"),
        ("E:\\outside.txt", "1", FAKE_DATE, "32"),
    )
    runner = FakeRunner(text)
    snap = scan_with_everything(
        "D:\\", str(tmp_path / "vol.sqlite"), runner=runner, es="es.exe"
    )
    try:
        # A lettered volume root is scoped with the unquoted drive token
        # ("D:\") so Everything exports only that volume instead of every
        # indexed drive on the machine.
        (exe, query, limit) = runner.calls[0]
        assert exe == "es.exe" and query == "D:\\" and limit is None

        assert snap.root == "D:\\"
        assert [e.path for e in snap.iter_entries()] == [
            "", "sub", "top.txt", "sub/a.txt",
        ]
        # Nothing from another volume leaks into the snapshot.
        assert snap.by_path("outside.txt") is None
        assert snap.stats(snap.root_id) == snapshot.FolderStats(2, 1, 10)
        assert snap.stats(snap.by_path("sub").id) == snapshot.FolderStats(1, 0, 5)
    finally:
        snap.close()


def test_scan_subfolder_export_without_root_row_succeeds(tmp_path):
    # Regression (review 60): the index may list a scanned subfolder's
    # children without the folder row itself; the missing bare root row
    # used to fail the whole import.  The root is re-created from the
    # lstat of the (real, tmp_path) directory.
    root = tmp_path / "scan"
    (root / "sub").mkdir(parents=True)
    text = make_csv(
        (str(root / "sub"), "0", FAKE_DATE, "16"),
        (str(root / "a.txt"), "5", FAKE_DATE, "32"),
        (str(root / "sub" / "b.txt"), "5", FAKE_DATE, "32"),
    )
    snap = scan_with_everything(
        str(root), str(tmp_path / "sub.sqlite"),
        runner=FakeRunner(text), es="es.exe",
    )
    try:
        assert [e.path for e in snap.iter_entries()] == [
            "", "a.txt", "sub", "sub/b.txt",
        ]
        assert snap.stats(snap.root_id) == snapshot.FolderStats(2, 1, 10)
    finally:
        snap.close()


def test_scan_volume_root_export_without_root_row_succeeds(tmp_path,
                                                           monkeypatch):
    # Like the subfolder case, a volume-root export may omit the bare
    # "D:\\" row: the descendants alone prove the index covers the
    # volume, so the import must not fall back to a filesystem walk.
    # "D:\\" is never touched on disk: the lstat of the scan root is
    # faked onto a real directory under tmp_path.
    standin = str(tmp_path / "volumeroot")
    os.mkdir(standin)
    monkeypatch.setattr(
        os, "lstat",
        lambda path, follow_symlinks=False: os.stat(
            standin, follow_symlinks=follow_symlinks
        ),
    )
    text = make_csv(
        ("D:\\top.txt", "5", FAKE_DATE, "32"),
        ("D:\\sub", "0", FAKE_DATE, "16"),
        ("D:\\sub\\a.txt", "5", FAKE_DATE, "32"),
    )
    snap = scan_with_everything(
        "D:\\", str(tmp_path / "volnoroot.sqlite"),
        runner=FakeRunner(text), es="es.exe",
    )
    try:
        assert snap.root == "D:\\"
        assert [e.path for e in snap.iter_entries()] == [
            "", "sub", "top.txt", "sub/a.txt",
        ]
        assert snap.stats(snap.root_id) == snapshot.FolderStats(2, 1, 10)
    finally:
        snap.close()


def test_scan_root_not_a_directory(tmp_path):
    file = tmp_path / "afile.txt"
    file.write_bytes(b"x")
    with pytest.raises(NotADirectoryError):
        scan_with_everything(
            str(file), str(tmp_path / "f.sqlite"),
            runner=FakeRunner(""), es="es.exe",
        )


# ---------------------------------------------------------------------------
# Integration tests: real Everything service + real NTFS folder
# ---------------------------------------------------------------------------


def _create_int_tree(base: str) -> str:
    """Create the comparison tree under ``base`` and return the root path."""
    root = os.path.join(base, "introot")
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(os.path.join(root, "sub", "deep"))
    os.makedirs(os.path.join(root, "Ümlaut"))
    os.makedirs(os.path.join(root, "with space, dir"))
    os.makedirs(os.path.join(root, "@eaDir"))
    os.makedirs(os.path.join(root, "real"))

    def put(rel: str, data: bytes) -> None:
        path = os.path.join(root, *rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(data)

    put(["one.txt"], b"12345")
    put(["sub", "two.txt"], b"0123456789")
    put(["sub", "deep", "three.txt"], b"t" * 32)
    put(["sub", "deep", "x.txt"], b"x" * 32)  # duplicate of three.txt
    put(["Ümlaut", "grüße  double.txt"], b"g" * 7)
    put(["with space, dir", "comma file.txt"], b"c" * 99)
    put(["desktop.ini"], b"id")  # skipped file, unique size
    put(["@eaDir", "hidden.txt"], b"hhh")  # skipped dir and content, unique size
    put(["real", "inner.txt"], b"i")
    import _winapi

    _winapi.CreateJunction(
        os.path.join(root, "real"), os.path.join(root, "loop")
    )
    return root


def _expected_indexed_count(root: str) -> int:
    """Number of items Everything indexes *below* root (root itself excluded).

    Mirrors the index: reparse points (junctions/symlinks) are indexed as
    entries but never followed, so the items beneath them are not counted.
    This matches both the Everything index and :func:`snapshot.scan` (which
    also refuses to descend into links).
    """
    count = 0
    stack = [os.path.abspath(root)]
    while stack:
        current = stack.pop()
        try:
            children = list(os.scandir(current))
        except OSError:
            continue
        for entry in children:
            count += 1
            try:
                st = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            if getattr(st, "st_file_attributes", 0) & 0x400:
                continue  # reparse point: indexed, not followed
            if entry.is_dir(follow_symlinks=False):
                stack.append(entry.path)
    return count


def _wait_until_indexed(root: str, expected: int, es: str,
                        timeout: float = 5.0) -> bool:
    """Poll the index until it shows exactly ``expected`` items under root."""
    query = f'path:"{everything._path_phrase(os.path.abspath(root))}"'
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            proc = subprocess.run(
                [es, "-get-result-count", query],
                capture_output=True,
                timeout=10,
            )
            if proc.returncode == 0:
                count = proc.stdout.decode("utf-8-sig", "replace").strip()
                if count == str(expected):
                    return True
        except (OSError, subprocess.SubprocessError):
            pass
        time.sleep(0.2)
    return False


def _require_service() -> str:
    """Return the es.exe path, or skip with the probe's clear reason."""
    es, reason = _probe_service()
    if reason:
        pytest.skip(f"live Everything test skipped: {reason}")
    return es


@pytest.fixture()
def int_tree(tmp_path):
    """Tree under tmp_path, compared against the live Everything index."""
    _require_service()
    base = str(tmp_path / "es-int")
    root = _create_int_tree(base)
    try:
        yield root
    finally:
        shutil.rmtree(base, ignore_errors=True)


@pytest.mark.service
def test_scan_matches_disk_scan(int_tree, tmp_path):
    es = _require_service()
    expected = _expected_indexed_count(int_tree)
    if not _wait_until_indexed(int_tree, expected, es):
        pytest.skip("Everything did not index the test tree within 5 s")

    disk_db = str(tmp_path / "disk.sqlite")
    es_db = str(tmp_path / "es.sqlite")
    with snapshot.scan(int_tree, disk_db) as disk, scan_with_everything(
        int_tree, es_db
    ) as es:
        disk_entries = disk.iter_entries()
        es_entries = es.iter_entries()
        # Same files/folders, sizes, and directory flags.  (The two DBs
        # assign their own numeric ids and their mtimes differ in
        # precision, so compare path tuples, never entry objects.)
        disk_keys = sorted((e.path, e.is_dir, e.size) for e in disk_entries)
        es_keys = sorted((e.path, e.is_dir, e.size) for e in es_entries)
        assert es_keys == disk_keys
        assert disk.root == es.root

        disk_by_path = {e.path: e for e in disk_entries}
        es_by_path = {e.path: e for e in es_entries}
        for entry in es_entries:
            disk_twin = disk_by_path[entry.path]
            assert entry.name == disk_twin.name
            if entry.path == "":
                # The root has no parent in either DB.
                assert entry.parent_id is None
                assert disk_twin.parent_id is None
                continue
            parent_rel = entry.path.rsplit("/", 1)[0] if "/" in entry.path else ""
            # Both DBs resolve each entry's parent to the prefix path entry.
            assert entry.parent_id == es_by_path[parent_rel].id
            assert disk_twin.parent_id == disk_by_path[parent_rel].id

        for entry in disk_entries:
            if entry.is_dir:
                es_twin = es_by_path[entry.path]
                assert es.stats(es_twin.id) == disk.stats(entry.id), entry.path
        assert sorted(es.errors()) == sorted(disk.errors())
        # The junction is a "skipped link" error in both snapshots.
        assert ("loop", "skipped link") in es.errors()


# ---------------------------------------------------------------------------
# Fake es.exe (task 45, part E): the four detection states and the
# streaming import, driven through the FakeEs subprocess stand-in
# ---------------------------------------------------------------------------


def test_detect_not_installed_without_client(monkeypatch):
    monkeypatch.setattr(everything, "find_es", lambda: None)
    det = everything.detect(es=None)
    assert det.state == everything.STATE_NOT_INSTALLED
    assert "not found" in det.reason


def test_detect_not_running(monkeypatch):
    """A client that cannot reach the service reports not_running."""
    fake = FakeEs(state="not_running")
    _install_fake_es(monkeypatch, fake)
    det = everything.detect(es="fake-es.exe")
    assert det.state == everything.STATE_NOT_RUNNING
    assert "service not running" in det.reason
    # The probe asked the client itself with a short timeout (in ms).
    args = fake.calls[0][1:]
    assert "-get-everything-version" in args
    assert int(args[args.index("-timeout") + 1]) \
        <= int(everything.PROBE_TIMEOUT * 1000)


def test_detect_ready_scoped_root(tmp_path, monkeypatch):
    """A subfolder root whose scoped count is confirmed by a sampled hit
    under the exact root is ready."""
    root = tmp_path / "eqready"
    root.mkdir()
    phrase = everything._path_phrase(str(root))
    assert phrase                                  # a subfolder root is scoppable
    fake = FakeEs(
        counts={f'path:"{phrase}"': 3},
        rows=[(str(root) + "\\a.txt", "1", FAKE_DATE, "32"),
              (str(root) + "\\b.txt", "2", FAKE_DATE, "32")],
    )
    _install_fake_es(monkeypatch, fake)
    det = everything.detect(str(root), es="fake-es.exe")
    assert det.state == everything.STATE_READY
    count_call = [a for a in fake.calls if "-get-result-count" in a][0][1:]
    assert count_call[-1] == f'path:"{phrase}"'


def test_detect_count_on_another_volume_does_not_approve(tmp_path, monkeypatch):
    """A drive-stripped ``path:`` phrase matches the same folder on every
    volume, so a positive scoped count with no sampled hit under the exact
    root must not approve it (safe direction: the file walk is used)."""
    root = tmp_path / "eqvol"
    root.mkdir()
    phrase = everything._path_phrase(str(root))
    fake = FakeEs(
        counts={f'path:"{phrase}"': 1},
        # The same folder name on a different volume: it matches the
        # drive-stripped phrase but lies outside the scanned root.
        rows=[("Z:\\mirror\\eqvol\\a.txt", "1", FAKE_DATE, "32")],
    )
    _install_fake_es(monkeypatch, fake)
    det = everything.detect(str(root), es="fake-es.exe")
    assert det.state == everything.STATE_NOT_INDEXED
    assert "another volume" in det.reason


def test_detect_not_indexed_scoped_root(tmp_path, monkeypatch):
    """A zero scoped count means the volume is not indexed."""
    root = tmp_path / "eqmissing"
    root.mkdir()
    phrase = everything._path_phrase(str(root))
    fake = FakeEs(counts={f'path:"{phrase}"': 0})
    _install_fake_es(monkeypatch, fake)
    det = everything.detect(str(root), es="fake-es.exe")
    assert det.state == everything.STATE_NOT_INDEXED
    assert "not in the index" in det.reason


@pytest.mark.skipif(os.name != "nt",
                    reason="volume roots are a Windows concept")
def test_detect_volume_root_ready_and_not_indexed(tmp_path, monkeypatch):
    """A volume root is probed best effort: one result must land on it."""
    root = os.path.splitdrive(str(tmp_path))[0] + os.sep
    own = FakeEs(rows=[(os.path.join(root, "probe.txt"), "1", FAKE_DATE, "32")])
    _install_fake_es(monkeypatch, own)
    assert everything.detect(root, es="fake-es.exe").state \
        == everything.STATE_READY
    other = FakeEs(rows=[("Z:\\elsewhere\\probe.txt", "1", FAKE_DATE, "32")])
    _install_fake_es(monkeypatch, other)
    det = everything.detect(root, es="fake-es.exe")
    assert det.state == everything.STATE_NOT_INDEXED
    # The probe checks the drive-scoped tokens ("D:\", "D:") first, then
    # falls back to an unscoped 1-result and 100-result export.
    limits = [a[a.index("-n") + 1] for a in other.calls
              if "-export-csv" in a and "-n" in a]
    assert limits == ["1", "1", "1", "100"]


@pytest.mark.skipif(os.name != "nt",
                    reason="volume roots are a Windows concept")
def test_detect_volume_root_finds_d_drive_even_when_c_has_first_100_hits(monkeypatch):
    """Regression: when C:\\ fills the first 100 unscoped results, probing
    D:\\ must still scope to 'D:\\' and report STATE_READY instead of falling
    back to a slow filesystem walk."""
    seen_queries: list[str] = []

    def fake_probe_version(exe, timeout=10.0):
        return "1.4.1.1030"

    def fake_probe_paths(exe, query, limit, timeout=10.0):
        seen_queries.append(query)
        if query == "D:\\":
            return ["D:\\Coding\\app.py"]
        return [f"C:\\Windows\\file_{i}.dll" for i in range(limit)]

    monkeypatch.setattr(everything, "_probe_version", fake_probe_version)
    monkeypatch.setattr(everything, "_probe_paths", fake_probe_paths)
    det = everything.detect("D:/", es="fake-es.exe")
    assert det.state == everything.STATE_READY
    assert seen_queries == ["D:\\"]


def test_streaming_import_of_a_large_export(tmp_path, monkeypatch):
    """A large -export-csv file is read line by line, live totals flow on.

    The fake client writes a genuine CSV on disk; the import streams it
    (the whole file is never buffered), feeds the direct progress callback
    while reading, lands the final milestone on the queue like the walk
    does, and removes the export file again.
    """
    root = tmp_path / "bigroot"
    root.mkdir()
    # A genuine scoped export contains the root folder itself.
    rows = [(str(root), "0", FAKE_DATE, "16")]
    for t in range(100):
        rows.append((f"{root}\\top{t:03d}", "0", FAKE_DATE, "16"))
        for f in range(1000):
            rows.append((f"{root}\\top{t:03d}\\f{f:04d}.bin", "1",
                         FAKE_DATE, "32"))
    fake = FakeEs(rows=rows)
    _install_fake_es(monkeypatch, fake)
    states: list[dict] = []
    out: "queue.Queue" = queue.Queue()
    snap = scan_with_everything(
        str(root), str(tmp_path / "big.sqlite"),
        tree_progress=states.append, progress_queue=out, es="fake-es.exe",
    )
    try:
        assert len(fake.calls) == 1
        assert snap.root == str(root)
        # The export's root row is replaced by the entry the import
        # synthesises from an lstat: one entry per exported row.
        assert len(snap.iter_entries()) == len(rows)
        assert snap.errors() == []
        # The read phase fed the direct callback live totals (throttled)
        # and a top_complete finish state; the collect phase ended with
        # the scan_done state.
        assert any(s["top_complete"] and not s["scan_done"] for s in states)
        assert states and states[-1]["scan_done"]
        # The final milestone landed on the ~10 Hz queue, the walk's
        # contract: the queue never holds a stale read-phase state.
        drained = []
        while True:
            try:
                drained.append(out.get_nowait())
            except queue.Empty:
                break
        assert drained and drained[-1]["scan_done"]
        assert all(s["scan_done"] for s in drained)
        # The export file is removed again.
        argv = fake.calls[0]
        export_path = argv[argv.index("-export-csv") + 1]
        assert not os.path.exists(export_path)
    finally:
        snap.close()


@pytest.mark.slow
def test_streaming_import_of_a_million_rows(tmp_path, monkeypatch):
    """The streaming path stays sound on index-scale output (1 M rows)."""
    root = tmp_path / "million"
    root.mkdir()
    n_top = 1000
    rows = [(str(root), "0", FAKE_DATE, "16")]
    for t in range(n_top):
        rows.append((f"{root}\\t{t:04d}", "0", FAKE_DATE, "16"))
        for f in range(1000):
            rows.append((f"{root}\\t{t:04d}\\f{f:04d}.bin", "1",
                         FAKE_DATE, "32"))
    fake = FakeEs(rows=rows)
    _install_fake_es(monkeypatch, fake)
    states: list[dict] = []
    snap = scan_with_everything(
        str(root), str(tmp_path / "million.sqlite"),
        tree_progress=states.append, es="fake-es.exe",
    )
    try:
        assert len(snap.iter_entries()) == len(rows)
        assert states[-1]["scan_done"]
        assert states[-1]["entries"] == len(rows)
    finally:
        snap.close()


def test_scan_rows_equal_the_walk_on_a_generated_tree(tmp_path, monkeypatch):
    """A fake Everything index and the filesystem walk produce the same
    snapshot rows on the same generated tree (task 45, part E).

    The fake index lists everything on disk -- including the names both
    scanners must skip (SKIP_DIRS / SKIP_FILES) -- so equality of the
    entry sets proves the client-side filter drops the same rows as the
    walk, and the stats follow.
    """
    root = tmp_path / "walkroot"
    root.mkdir()
    (root / "top dir").mkdir()
    (root / "top dir" / "nested dir").mkdir()
    (root / "empty").mkdir()
    (root / "@eaDir").mkdir()
    (root / ".synologyworkingdirectory").mkdir()
    (root / "Ümlaut").mkdir()
    (root / "@eaDir" / "hidden.txt").write_bytes(b"1")
    (root / "top dir" / "a.txt").write_bytes(b"12345")
    (root / "top dir" / "nested dir" / "b.txt").write_bytes(b"1")
    (root / "top dir" / "nested dir" / "empty.txt").write_bytes(b"")
    (root / "Ümlaut" / "c.txt").write_bytes(b"1" * 1000)
    (root / "desktop.ini").write_bytes(b"1")
    (root / "thumbs.db").write_bytes(b"1")

    def iso_mtime(path: str) -> str:
        # es.exe exports whole-second local ISO dates (its most precise
        # and unambiguous form; see PITFALLS.md).  The walk keeps full
        # precision, so the two mtimes differ by less than one second.
        return time.strftime("%Y-%m-%dT%H:%M:%S",
                             time.localtime(os.stat(path).st_mtime))

    def index_rows(base: str) -> list[tuple[str, str, str, str]]:
        """What an index of ``base`` contains: every item on disk, the
        root folder itself included, each with its on-disk mtime."""
        rows: list[tuple[str, str, str, str]] = [
            (base, "0", iso_mtime(base), "16"),
        ]

        def rec(d: str) -> None:
            for name in sorted(os.listdir(d)):
                p = os.path.join(d, name)
                if os.path.isdir(p):
                    rows.append((p, "0", iso_mtime(p), "16"))
                    rec(p)
                else:
                    rows.append((p, str(os.path.getsize(p)),
                                 iso_mtime(p), "32"))

        rec(base)
        rows.reverse()    # an index is unordered; the import re-sorts
        return rows

    fake = FakeEs(rows=index_rows(str(root)))
    _install_fake_es(monkeypatch, fake)
    snap_es = scan_with_everything(
        str(root), str(tmp_path / "es.sqlite"), es="fake-es.exe")
    snap_walk = snapshot.scan(str(root), str(tmp_path / "walk.sqlite"),
                              workers=1)
    try:
        def view(snap) -> dict:
            """path -> (is_dir, size, mtime, parent path) for every entry."""
            by_id = {e.id: e for e in snap.iter_entries()}
            return {
                e.path: (e.is_dir, e.size, e.mtime,
                         by_id[e.parent_id].path
                         if e.parent_id is not None else None)
                for e in snap.iter_entries()
            }

        es_view = view(snap_es)
        walk_view = view(snap_walk)
        assert es_view.keys() == walk_view.keys()
        for path, (is_dir, size, mtime, parent) in es_view.items():
            w_dir, w_size, w_mtime, w_parent = walk_view[path]
            # Parent link, flags, and size match exactly; the mtime
            # differs by at most the one second the export drops.
            assert (is_dir, size, parent) == (w_dir, w_size, w_parent)
            assert mtime == pytest.approx(w_mtime, abs=1.0)
        assert snap_es.errors() == snap_walk.errors() == []
        assert snap_es.stats(snap_es.root_id) == \
            snap_walk.stats(snap_walk.root_id)
    finally:
        snap_es.close()
        snap_walk.close()


# ---------------------------------------------------------------------------
# Robustness: any failure of the Everything export must leave no snapshot
# behind (the app falls back to the filesystem walk) and must honour a stop
# request within half a second (task 55)
# ---------------------------------------------------------------------------


def test_scan_export_dies_midway_falls_back(tmp_path, monkeypatch):
    """A client that exits non-zero without a complete export raises and
    writes no database: the caller falls back to the filesystem walk."""
    root = tmp_path / "midway"
    root.mkdir()
    db = str(tmp_path / "midway.sqlite")
    fake = FakeEs(exit_code=3, stderr=b"es.exe: query interrupted")
    _install_fake_es(monkeypatch, fake)
    with pytest.raises(EverythingError, match="exited with code 3"):
        scan_with_everything(str(root), db, es="fake-es.exe")
    assert not os.path.exists(db)


def test_scan_garbage_csv_falls_back(tmp_path, monkeypatch):
    """An export that is not even valid UTF-8 cannot be parsed: the scan
    fails as a whole and leaves no database behind."""
    root = tmp_path / "garbage"
    root.mkdir()
    db = str(tmp_path / "garbage.sqlite")
    fake = FakeEs(csv_bytes=b"\xff\xfe\x00not-utf8\r\n")
    _install_fake_es(monkeypatch, fake)
    with pytest.raises(EverythingError, match="cannot read"):
        scan_with_everything(str(root), db, es="fake-es.exe")
    assert not os.path.exists(db)


def test_scan_malformed_row_falls_back(tmp_path):
    """A row the CSV reader accepts but that does not convert (garbage
    size column) fails the import instead of committing a partial DB."""
    root = tmp_path / "malformed"
    root.mkdir()
    db = str(tmp_path / "malformed.sqlite")
    text = make_csv(
        (str(root), "0", FAKE_DATE, "16"),
        (str(root) + "\\a.txt", "not-a-size", FAKE_DATE, "32"),
    )
    with pytest.raises(EverythingError, match="malformed CSV row"):
        scan_with_everything(str(root), db,
                             runner=FakeRunner(text), es="es.exe")
    assert not os.path.exists(db)


def test_scan_export_timeout_falls_back(tmp_path, monkeypatch):
    """A client that never finishes is killed after the deadline and the
    scan fails instead of hanging: no database is written."""
    root = tmp_path / "timeout"
    root.mkdir()
    db = str(tmp_path / "timeout.sqlite")
    monkeypatch.setattr(everything, "TIMEOUT", 0.0)
    fake = FakeEs(stuck=True)
    _install_fake_es(monkeypatch, fake)
    with pytest.raises(EverythingError, match="timed out"):
        scan_with_everything(str(root), db, es="fake-es.exe")
    assert not os.path.exists(db)
    assert fake.last_process is not None and fake.last_process.killed


def test_scan_wrong_volume_export_is_rejected(tmp_path, monkeypatch):
    """A drive-stripped ``path:`` phrase matches the same folder on every
    volume: an export that never contains the scan root itself proves the
    index covers another volume and must not become this root's snapshot."""
    root = tmp_path / "wrongvol"
    root.mkdir()
    db = str(tmp_path / "wrongvol.sqlite")
    fake = FakeEs(
        rows=[("Z:\\mirror\\wrongvol\\a.txt", "1", FAKE_DATE, "32")],
    )
    _install_fake_es(monkeypatch, fake)
    with pytest.raises(EverythingError, match="no row for"):
        scan_with_everything(str(root), db, es="fake-es.exe")
    assert not os.path.exists(db)


def test_scan_cancel_before_probe_never_invokes_client(tmp_path, monkeypatch):
    """A stop event set before the scan starts is honoured before the
    client is even spawned (no version probe, no export)."""
    root = tmp_path / "earlycancel"
    root.mkdir()
    db = str(tmp_path / "earlycancel.sqlite")
    stop = threading.Event()
    stop.set()
    fake = FakeEs()
    _install_fake_es(monkeypatch, fake)
    with pytest.raises(snapshot.ScanCancelled):
        scan_with_everything(str(root), db, es="fake-es.exe", stop=stop)
    assert fake.calls == []
    assert fake.last_process is None
    assert not os.path.exists(db)


def test_scan_cancel_during_export_kills_child_and_drops_csv(
        tmp_path, monkeypatch):
    """A stop while the export runs kills and reaps the child and removes
    the partial CSV; the scan ends with ScanCancelled and no database."""
    root = tmp_path / "cancel"
    root.mkdir()
    db = str(tmp_path / "cancel.sqlite")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    csv_path = str(scratch / "export.csv")
    monkeypatch.setattr(everything, "_next_export_path", lambda: csv_path)
    fake = FakeEs(stuck=True)
    _install_fake_es(monkeypatch, fake)
    stop = threading.Event()

    results: dict[str, BaseException | None] = {}

    def run_scan() -> None:
        try:
            scan_with_everything(str(root), db, es="fake-es.exe",
                                 stop=stop)
        except BaseException as exc:  # noqa: BLE001 - reported via results
            results["error"] = exc

    thread = threading.Thread(target=run_scan, daemon=True)
    thread.start()
    # Let the export start and get stuck in its bounded wait slices.
    time.sleep(0.7)
    stop.set()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert isinstance(results.get("error"), snapshot.ScanCancelled)
    assert fake.last_process is not None and fake.last_process.killed
    assert not os.path.exists(csv_path)
    assert not os.path.exists(db)


def test_scan_bad_mtime_values_do_not_fail_the_import(tmp_path):
    """Unparseable or out-of-range exported dates degrade to a usable
    mtime instead of failing the whole import (years 0001/9999 cannot
    convert to a timestamp on Windows)."""
    root = tmp_path / "badtime"
    root.mkdir()
    text = make_csv(
        (str(root), "0", FAKE_DATE, "16"),
        (str(root) + "\\a.txt", "1", "not a date", "32"),
        (str(root) + "\\sub", "0", "9999-01-01T00:00:00", "16"),
        (str(root) + "\\sub\\b.txt", "2", "0001-01-01T00:00:00", "32"),
        (str(root) + "\\sub\\c.txt", "3", "2020-06-01T12:30:45", "32"),
    )
    snap = scan_with_everything(str(root), str(tmp_path / "badtime.sqlite"),
                                runner=FakeRunner(text), es="es.exe")
    try:
        by_path = {e.path: e for e in snap.iter_entries()}
        # Every mtime must equal what _parse_mtime returns for the row:
        # 0.0 where the value does not convert, a timestamp otherwise.
        dates = {
            "a.txt": "not a date",
            "sub": "9999-01-01T00:00:00",
            "sub/b.txt": "0001-01-01T00:00:00",
            "sub/c.txt": "2020-06-01T12:30:45",
        }
        for path, date in dates.items():
            assert by_path[path].mtime == everything._parse_mtime(date)
        assert by_path["a.txt"].mtime == 0.0       # unparseable -> unknown
        assert by_path["sub/c.txt"].mtime > 0      # converts everywhere
    finally:
        snap.close()


def test_scan_progress_accumulates_subfolder_bytes(tmp_path):
    """Files in the same level-2 folder add up for that folder and its
    top-level parent (the sub-folder accumulator must add, never reset)."""
    root = str(tmp_path / "abroot")
    os.makedirs(os.path.join(root, "A", "B"))
    rows = [
        (root, "0", FAKE_DATE, "16"),
        (root + "\\A", "0", FAKE_DATE, "16"),
        (root + "\\A\\B", "0", FAKE_DATE, "16"),
        (root + "\\A\\B\\one.bin", "7", FAKE_DATE, "32"),
        (root + "\\A\\B\\two.bin", "11", FAKE_DATE, "32"),
    ]
    states: list[dict] = []
    scan_with_everything(root, str(tmp_path / "ab.sqlite"),
                         tree_progress=states.append,
                         runner=FakeRunner(make_csv(*rows)), es="es.exe")
    last = states[-1]
    assert last["top"]["A"] == 18          # 7 + 11 charged to the level-1 parent
    assert last["sub"] == {"A": {"B": 18}}
    assert last["bytes"] == 18


def test_scan_queue_only_caller_receives_scan_done(tmp_path, monkeypatch):
    """A caller that provides only a progress queue (no direct callback)
    still receives the forced final state with the scan_done milestone,
    like the filesystem walk's end-of-scan publish."""
    root = tmp_path / "queueonly"
    root.mkdir()
    rows = [(str(root), "0", FAKE_DATE, "16")]
    for i in range(450):
        rows.append((f"{root}\\f{i:03d}.txt", "0", FAKE_DATE, "32"))
    fake = FakeEs(rows=rows)
    _install_fake_es(monkeypatch, fake)
    out: "queue.Queue" = queue.Queue()
    snap = scan_with_everything(
        str(root), str(tmp_path / "q.sqlite"),
        progress_queue=out, es="fake-es.exe",
    )
    try:
        drained = []
        while True:
            try:
                drained.append(out.get_nowait())
            except queue.Empty:
                break
        assert drained, "the queue-only caller saw no progress state at all"
        assert all(isinstance(s.get("scan_done"), bool) for s in drained)
        last = drained[-1]
        assert last["scan_done"]
        assert last["entries"] == len(rows)
    finally:
        snap.close()


def test_find_es_checks_frozen_executable_directory(tmp_path, monkeypatch):
    """In a PyInstaller onedir bundle, es.exe sits in <exe_dir>/tools/es.exe
    rather than inside _internal/duplitree/."""
    import sys

    exe_dir = tmp_path / "dist" / "Duplitree"
    (exe_dir / "tools").mkdir(parents=True)
    es_file = exe_dir / "tools" / "es.exe"
    es_file.write_bytes(b"MZ")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(exe_dir / "Duplitree.exe"))
    assert everything.find_es() == str(es_file)
