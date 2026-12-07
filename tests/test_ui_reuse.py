"""Offscreen tests for snapshot reuse (duplitree.ui).

The direct-launch path of ``run_gui`` is driven offscreen: the app opens
on the start screen (the IntroScreen tiles), a
timer opens the wanted folder through the view's ``_on_open_folder``
hook, ``scan`` is wrapped to count calls, and the default database path
(``tmp/<name>.sqlite`` relative to the current directory) is resolved
inside ``tmp_path`` via ``monkeypatch.chdir``.
"""

from __future__ import annotations

import os
import re
import threading

import pytest
from PySide6.QtCore import QTimer
from shiboken6 import isValid

from duplitree import snapshot as snapshot_mod
from duplitree.cli import default_db_path
from duplitree.snapshot import Snapshot, scan
from duplitree.ui import app as app_module
from duplitree.ui import reuse
from tests.ui_helpers import SteppedClock

# Virtual-clock seconds the run_intro poll timer advances per tick.  The
# startup/handover animations are dt-independent, so this runs them at ~4x
# real time (poll interval 25 ms) instead of waiting for the wall clock.
RUN_STEP_S = 0.1


def build_tree(base, files, name="source"):
    """Create ``base/name`` with ``files`` as ``(rel path, size)`` pairs."""
    root = base / name
    for rel, size in files:
        file = root / rel
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"x" * size)
    return root


def ensure_tmp_dir(base):
    """The default database lives in ``base/tmp``; create it for direct scans."""
    (base / "tmp").mkdir(exist_ok=True)


@pytest.fixture()
def counting_scan(monkeypatch):
    """Wrap ``app_module.scan`` so tests can count the scans it starts."""
    counts = {"scan": 0}
    real = snapshot_mod.scan

    def counting(root, db, *args, **kwargs):
        counts["scan"] += 1
        return real(root, db, *args, **kwargs)

    monkeypatch.setattr(app_module, "scan", counting)
    return counts


@pytest.fixture()
def run_intro(tmp_path, monkeypatch, qapp, counting_scan):
    """Drive the direct-launch path of ``run_gui(None, None)`` offscreen.

    The app opens on the start screen (the IntroScreen tiles).  The returned
    ``run(folder)`` opens ``folder``
    through the view's ``_on_open_folder`` hook and runs the app until the
    snapshot is attached and every cloud has loaded (or the app exits with
    an error code).  It returns a dict with the exit code, the view, the
    database path, and the scan counts.
    """
    monkeypatch.chdir(tmp_path)
    # The startup and handover animations read time.monotonic: a stepped clock
    # driven by the poll timer below advances them without real-time waits.
    clock = SteppedClock()
    monkeypatch.setattr(app_module.time, "monotonic", clock)
    result = {"window": None, "rc": None, "started": False, "closed": False}

    real_open = app_module.open_view

    def spy_open(path, *args, **kwargs):
        view = real_open(path, *args, **kwargs)
        if view is not None:
            result["window"] = view
        return view

    monkeypatch.setattr(app_module, "open_view", spy_open)

    def run(folder):
        folder = str(folder)
        result["folder"] = folder
        result["db"] = os.path.abspath(default_db_path(folder))

        def open_folder():
            # The hook is wired a moment after open_view returns: retry on a
            # repeating timer until it is live (the start screen is up).
            view = result["window"]
            if (view is not None and isValid(view) and not result["started"]
                    and view._on_open_folder is not None):
                result["started"] = True
                open_timer.stop()
                view._on_open_folder(folder)

        open_timer = QTimer()
        open_timer.timeout.connect(open_folder)
        open_timer.start(15)

        def settled(view):
            # The snapshot is bound and every cloud has loaded: the equivalent
            # of the old "intro closes at the handover" completion signal.
            return (view.startup_phase is None and not view.live_scan
                    and view.con is not None and view.clouds
                    and all(c.loaded for c in view.clouds))

        def poll():
            view = result["window"]
            if view is None or not isValid(view):
                return
            clock.step(RUN_STEP_S)
            if result.get("closed") or settled(view):
                poll_timer.stop()
                qapp.exit(17)

        poll_timer = QTimer()
        poll_timer.timeout.connect(poll)
        poll_timer.start(25)
        try:
            result["rc"] = app_module.run_gui(
                None, None, instance_name=f"duplitree-test-reuse-{os.getpid()}-{id(result)}")
        finally:
            poll_timer.stop()
            open_timer.stop()
        result["counts"] = dict(counting_scan)
        return result

    return run


# ---------------------------------------------------------------------- #
# reuse decision: open existing snapshot or scan                         #
# ---------------------------------------------------------------------- #


def test_snapshot_for_missing_db_needs_scan(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # default_db_path is relative to the cwd
    folder = build_tree(tmp_path, [("a.txt", 100)])
    db, needs_scan = reuse.snapshot_for(str(folder))
    assert db == os.path.join("tmp", "source.sqlite")
    assert needs_scan


def test_snapshot_for_matching_db_reuses(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = build_tree(tmp_path, [("a.txt", 100)])
    ensure_tmp_dir(tmp_path)
    scan(str(folder), os.path.join(str(tmp_path), "tmp", "source.sqlite")).close()
    db, needs_scan = reuse.snapshot_for(str(folder))
    assert not needs_scan
    assert reuse.stored_root(db) == os.path.abspath(str(folder))


def test_snapshot_for_another_root_rescans(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    old_root = build_tree(tmp_path / "a", [("old.txt", 50)])
    folder = build_tree(tmp_path / "b", [("a.txt", 100)])
    ensure_tmp_dir(tmp_path)
    db, _needs = reuse.snapshot_for(str(old_root))
    scan(str(old_root), db).close()
    _db, needs_scan = reuse.snapshot_for(str(folder))
    assert needs_scan


def test_snapshot_for_corrupt_db_rescans(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = build_tree(tmp_path, [("a.txt", 100)])
    db = os.path.join(str(tmp_path), "tmp", "source.sqlite")
    os.makedirs(os.path.dirname(db), exist_ok=True)
    with open(db, "w", encoding="utf-8") as fh:
        fh.write("not a sqlite database at all")
    _db, needs_scan = reuse.snapshot_for(str(folder))
    assert needs_scan
    assert reuse.stored_root(db) is None


def test_scan_date_formats_utc_timestamp(tmp_path):
    folder = build_tree(tmp_path, [("a.txt", 100)])
    db = os.path.join(str(tmp_path), "tmp", "source.sqlite")
    os.makedirs(os.path.dirname(db), exist_ok=True)
    scan(str(folder), db).close()
    date = reuse.scan_date(db)
    # Local rendering of the UTC timestamp: "YYYY-MM-DD HH:MM".
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", date)
    assert reuse.scan_date(os.path.join(str(tmp_path), "missing")) == ""


# ---------------------------------------------------------------------- #
# intro path of run_gui: reuse, scan, rescan                             #
# ---------------------------------------------------------------------- #


def test_run_gui_reuses_matching_db_without_scan(run_intro, tmp_path):
    folder = build_tree(tmp_path, [("a.txt", 100), ("b.bin", 50)])
    ensure_tmp_dir(tmp_path)
    scan(str(folder), os.path.abspath(default_db_path(str(folder)))).close()
    result = run_intro(folder)
    assert result["rc"] == 17
    assert result["counts"]["scan"] == 0  # the snapshot was reused
    window = result["window"]
    assert window is not None
    assert window.root_label == os.path.abspath(str(folder))
    # run_gui closes the window at the end; read the database directly.
    with Snapshot(result["db"]) as snapshot:
        assert snapshot.by_path("a.txt") is not None


def test_run_gui_missing_db_scans_once(run_intro, tmp_path):
    folder = build_tree(tmp_path, [("a.txt", 100)])
    result = run_intro(folder)
    assert result["rc"] == 17
    assert result["counts"]["scan"] == 1
    window = result["window"]
    assert window is not None
    assert os.path.isfile(result["db"])
    with Snapshot(result["db"]) as snapshot:
        assert snapshot.by_path("a.txt") is not None


def test_run_gui_keeps_processing_events_during_scan(run_intro, tmp_path, monkeypatch):
    folder = build_tree(tmp_path, [("a.txt", 100)])
    scan_started = threading.Event()
    gui_processed_event = threading.Event()
    real_scan = app_module.scan

    def wait_for_gui(*args, **kwargs):
        assert threading.current_thread() is not threading.main_thread()
        scan_started.set()
        assert gui_processed_event.wait(3)
        return real_scan(*args, **kwargs)

    def respond_to_scan():
        if scan_started.is_set():
            gui_processed_event.set()
            timer.stop()

    timer = QTimer()
    timer.timeout.connect(respond_to_scan)
    timer.start(10)
    monkeypatch.setattr(app_module, "scan", wait_for_gui)
    try:
        result = run_intro(folder)
    finally:
        timer.stop()
    assert gui_processed_event.is_set()
    assert result["rc"] == 17
    assert result["counts"]["scan"] == 1
    assert result["window"] is not None


def test_startup_transitions_on_the_same_single_view(run_intro, tmp_path):
    folder = build_tree(tmp_path, [("sub/a.txt", 100), ("b.txt", 50)])
    result = run_intro(folder)
    assert result["rc"] == 17
    view = result["window"]
    assert view is not None
    # The startup ran directly on the real CloudView with no separate ScanView.
    assert view.startup_phase is None
    assert view.root_label == os.path.abspath(str(folder))
    assert view.clouds and all(c.loaded for c in view.clouds)


def test_unexpected_scan_failure_ends_the_preloader(run_intro, tmp_path, monkeypatch):
    folder = build_tree(tmp_path, [("a.txt", 100)])

    def fail(*_args, **_kwargs):
        raise RuntimeError("failed to prepare snapshot")

    monkeypatch.setattr(app_module, "scan", fail)
    assert run_intro(folder)["rc"] == 2


def test_run_gui_db_of_another_root_rescans(run_intro, tmp_path):
    old_root = build_tree(tmp_path / "a", [("old.txt", 50)])
    folder = build_tree(tmp_path / "b", [("a.txt", 100)])
    ensure_tmp_dir(tmp_path)
    scan(str(old_root), os.path.abspath(default_db_path(str(folder)))).close()
    result = run_intro(folder)
    assert result["rc"] == 17
    assert result["counts"]["scan"] == 1
    assert result["window"].root_label == os.path.abspath(str(folder))
    with Snapshot(result["db"]) as snapshot:
        assert snapshot.by_path("a.txt") is not None
        assert snapshot.by_path("old.txt") is None


def test_run_gui_corrupt_db_rescans_and_reports_error(run_intro, tmp_path):
    folder = build_tree(tmp_path, [("a.txt", 100)])
    db = os.path.abspath(default_db_path(str(folder)))
    os.makedirs(os.path.dirname(db), exist_ok=True)
    with open(db, "w", encoding="utf-8") as fh:
        fh.write("not a sqlite database at all")
    result = run_intro(folder)
    assert result["counts"]["scan"] == 1  # a rescan into the same path
    assert result["rc"] == 2  # the rescan fails: the file is not a database
    assert result["window"] is None or result["window"].con is None
