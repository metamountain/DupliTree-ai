"""Headless tests for Task 50: organic startup inside the single CloudView."""
from __future__ import annotations

import logging
import math
import os
import posixpath
import threading
import time
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QEvent, QPointF, QRect, QRectF, Qt, QTimer
from PySide6.QtGui import QImage, QKeyEvent, QMouseEvent, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QFileDialog, QMenu, QMessageBox
from shiboken6 import isValid

import sys

from duplitree import cli
from duplitree.snapshot import default_worker_count, scan
from duplitree.ui import app as app_module
from duplitree.ui import cloud_input, cloud_loader, cloud_startup, shortcuts, theme
from duplitree.ui.cloud_layout import pack
from duplitree.ui.cloud_loader import FolderScene, prepare_root
from duplitree.ui.cloud_startup import prepare_shallow_scene
from duplitree.ui.clouds import RasterCloudView
from tests.ui_helpers import SteppedClock

# Virtual-clock seconds the run_gui driver timers advance per tick: the
# startup/handover animations are dt-independent, so they run at several
# times real time instead of waiting for the wall clock.
RUN_STEP_S = 0.1


def test_pack_accepts_zero_and_tiny_radii():
    def circles(*radii):
        return [SimpleNamespace(r=r, x=float("nan"), y=float("nan")) for r in radii]

    empty = circles(0, 0, 1e-14, 0)
    assert pack(empty) == 0
    assert all(c.x == c.y == 0 for c in empty)
    mixed = circles(0, 1e-300, 12, 3, 5, 0, 1)
    assert math.isfinite(pack(mixed))
    solid = [c for c in mixed if c.r >= 1]
    for i, a in enumerate(solid):
        for b in solid[i + 1:]:
            assert math.hypot(a.x - b.x, a.y - b.y) >= a.r + b.r - 1e-5


def test_scan_workers_setting(qapp, monkeypatch):
    monkeypatch.setattr(shortcuts, "load_settings", lambda: {shortcuts.SCAN_WORKERS_KEY: 6})
    assert app_module._scan_workers() == 6
    monkeypatch.setattr(shortcuts, "load_settings", lambda: {shortcuts.SCAN_WORKERS_KEY: 0})
    assert app_module._scan_workers() == default_worker_count()
    monkeypatch.setattr(shortcuts, "load_settings", lambda: {shortcuts.SCAN_WORKERS_KEY: "bad"})
    assert app_module._scan_workers() == default_worker_count()


def test_single_instance_guard_raises_running_instance_and_exits(qapp):
    assert app_module.single_instance_name("alice") == "duplitree-alice"
    assert app_module.single_instance_name("bob smith") == "duplitree-bob_smith"

    name = f"duplitree-test-guard-{os.getpid()}-{time.monotonic_ns()}"
    activated = []
    first = app_module.SingleInstanceGuard(name, on_activate=lambda: activated.append(True))
    assert first.acquire() is True
    try:
        second = app_module.SingleInstanceGuard(name)
        assert second.acquire() is False
        # Process socket notification on the running instance's event loop.
        deadline = time.monotonic() + 2.0
        while not activated and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        assert activated == [True]

        # A second run_gui call on the same instance name exits 0 immediately.
        activated.clear()
        rc = app_module.run_gui(None, None, instance_name=name)
        assert rc == 0
        deadline = time.monotonic() + 2.0
        while not activated and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        assert activated == [True]
    finally:
        first.release()


def _join_scan_threads(timeout: float = 10.0) -> None:
    """Wait for every ``run_gui`` scan thread to exit before the C++ widgets
    are destroyed.  The thread outlives its Qt parent: its stop event is set
    by ``run_gui``'s exit, but nothing joins it, so a late ``push_startup_*``
    call from the still-running thread lands on the C++ widget the fixture
    teardown destroys and raises "Internal C++ object already deleted"."""
    for t in threading.enumerate():
        if t.name == "Snapshot scan":
            t.join(timeout)
            assert not t.is_alive(), "the cancelled scan thread must exit"


def _direct_launch(qapp, monkeypatch, tmp_path, root, instance_tag, exit_when):
    """Launch ``run_gui``, open ``root`` through the captured view's
    ``_on_open_folder`` hook, and exit 19 once ``exit_when(view)`` holds.
    Returns (rc, window counts, view)."""
    monkeypatch.chdir(tmp_path)
    # The startup/handover animations read time.monotonic: a stepped clock
    # driven by the sampler below advances them without real-time waits.
    clock = SteppedClock()
    monkeypatch.setattr(app_module.time, "monotonic", clock)
    # The stepped clock is global, so a subprocess timeout never expires: keep
    # the es.exe probe out of the test (it hangs while the Everything service is stopped).
    monkeypatch.setattr(app_module.everything, "select_scanner",
                        lambda folder: ("filesystem", "test: filesystem scanner"))
    captured: dict = {}
    counts: list[int] = []
    picked = False
    real_open_view = app_module.open_view

    def spy_open_view(db_path=None, prepared=None, *, raster=False, parent=None):
        view = real_open_view(db_path, prepared, raster=raster, parent=parent)
        captured["view"] = view
        return view

    monkeypatch.setattr(app_module, "open_view", spy_open_view)

    def sample():
        nonlocal picked
        visible = [w for w in QApplication.topLevelWidgets() if w.isVisible()]
        counts.append(len(visible))
        view = captured.get("view")
        if view is None or not isValid(view):
            return
        clock.step(RUN_STEP_S)
        if not picked and view._on_open_folder is not None:
            view._on_open_folder(str(root))
            picked = True
        if picked and exit_when(view):
            sampler.stop()
            qapp.exit(19)

    sampler = QTimer(interval=15)
    sampler.timeout.connect(sample)
    sampler.start()
    try:
        rc = app_module.run_gui(
            None, None,
            instance_name=f"duplitree-test-{instance_tag}-{os.getpid()}-{time.monotonic_ns()}",
        )
    finally:
        sampler.stop()
        _join_scan_threads()
    return rc, counts, captured.get("view")


def _make_source_root(tmp_path, files_per_folder=25):
    root = tmp_path / "source"
    for name in ("Alpha", "Beta", "Gamma"):
        sub = root / name
        sub.mkdir(parents=True)
        for j in range(files_per_folder):
            (sub / f"file_{j}.bin").write_bytes(b"x" * (1024 * (j + 1)))
    return root


def test_one_visible_top_level_window_during_startup(qapp, tmp_path, monkeypatch):
    """The app opens on the start screen: opening a folder through the view's
    hook must never produce a second top-level window."""
    root = _make_source_root(tmp_path)

    rc, counts, view = _direct_launch(
        qapp, monkeypatch, tmp_path, root, "onewin",
        exit_when=lambda v: v.startup_phase is not None)
    assert rc == 19
    assert view is not None
    assert counts, "expected window count samples"
    assert max(counts) == 1, f"more than one visible top-level window observed: {counts}"
    assert any(c == 1 for c in counts)


@pytest.mark.parametrize("size", [(2560, 1440), (1280, 720)])
def test_embryonic_cluster_at_most_30_percent_window_height_during_scan(qapp, size):
    w, h = size
    view = RasterCloudView(None)
    view._frame_timer.stop()
    view.resize(w, h)
    view.begin_startup_scan("D:\\")

    # Stream 24 top-level folders plus overflow, growing across the whole scan.
    top = {f"Dir_{i:02d}": (i + 1) * 5_000_000 for i in range(28)}
    view.push_startup_state({
        "entries": 50_000,
        "bytes": sum(top.values()) + 20_000_000,
        "top": top,
        "top_complete": True,
        "scan_done": False,
    })

    max_frac = 0.0
    for step in range(400):
        # Include cursor movement across the cluster to verify mouse influence stays bounded.
        if step % 60 == 20:
            view.mouse = (w * 0.5 + 40.0, h * 0.5 - 20.0)
        elif step % 60 == 45:
            view.mouse = None
        view.step_startup(0.016)
        assert view.startup_phase == "scanning"
        bounds = view.startup_cluster_bounds()
        if bounds is not None:
            _x0, y0, _x1, y1 = bounds
            frac = (y1 - y0) / h
            max_frac = max(max_frac, frac)
            assert frac <= 0.30 + 1e-6, f"cluster height {frac:.3f} exceeded 30 % at step {step}"

    assert max_frac > 0.08, "cluster should be visibly populated, not collapsed to zero"
    view.close()


def test_transition_reuses_same_cloud_objects_without_second_geometry_build(qapp, tmp_path, monkeypatch):
    root = tmp_path / "tree"
    for name, sz in (("Alpha", 40_000), ("Beta", 25_000), ("Gamma", 15_000)):
        sub = root / name
        sub.mkdir(parents=True)
        (sub / "data.bin").write_bytes(b"a" * sz)
    (root / "loose.txt").write_bytes(b"l" * 5000)

    db = str(tmp_path / "tree.sqlite")
    scan(str(root), db).close()

    view = RasterCloudView(None)
    view._frame_timer.stop()
    view.resize(1600, 900)
    view.begin_startup_scan(str(root))
    view.push_startup_state({
        "entries": 8,
        "bytes": 85_000,
        "top": {"Alpha": 40_000, "Beta": 25_000, "Gamma": 15_000},
        "top_complete": True,
        "scan_done": True,
    })
    for _ in range(40):
        view.step_startup(0.016)

    # Record exact Python object identities before snapshot attachment.
    embryo_ids = {(c.kind, c.path if c.kind == "dir" else ""): id(c) for c in view.clouds}
    assert ("dir", "Alpha") in embryo_ids
    assert ("dir", "Beta") in embryo_ids
    assert ("dir", "Gamma") in embryo_ids

    layout_calls = 0
    real_layout = cloud_loader.layout_clouds

    def counting_layout(*args, **kwargs):
        nonlocal layout_calls
        layout_calls += 1
        return real_layout(*args, **kwargs)

    monkeypatch.setattr(cloud_loader, "layout_clouds", counting_layout)
    prepared = prepare_root(db, 1600, 900)
    assert layout_calls == 1

    view.attach_startup_snapshot(db, prepared)
    # Wait for Loader deliveries without invoking a second layout_clouds build.
    deadline = time.monotonic() + 10.0
    while view.startup_phase == "scanning" and time.monotonic() < deadline:
        view._tick()
        qapp.processEvents()
        time.sleep(0.005)

    assert view.startup_phase == "expanding"
    assert layout_calls == 1, "transition must never run a second geometry build"

    # Verify the exact same Cloud objects are expanding.
    expanding_ids = {(c.kind, c.path if c.kind == "dir" else ""): id(c) for c in view.clouds}
    for key, eid in embryo_ids.items():
        if key in expanding_ids:
            assert expanding_ids[key] == eid, f"Cloud object replaced for {key}"

    # Drive the expansion to completion.
    for _ in range(200):
        view.step_startup(0.016)
        if view.startup_phase is None:
            break

    assert view.startup_phase is None
    final_ids = {(c.kind, c.path if c.kind == "dir" else ""): id(c) for c in view.clouds}
    for key, eid in embryo_ids.items():
        if key in final_ids:
            assert final_ids[key] == eid, f"Cloud object replaced after transition for {key}"
    for c in view.clouds:
        assert math.isclose(c.x, c.hx, abs_tol=1e-6)
        assert math.isclose(c.y, c.hy, abs_tol=1e-6)
    view.close()


def test_late_file_cells_fill_the_attached_geometry_in_place(qapp, tmp_path, monkeypatch):
    root = tmp_path / "tree"
    # Two equal subfolder membranes side by side exceed their parent's
    # byte-derived radius before the packed contents are fitted.
    for folder in ("Alpha", "Beta", "Gamma", "Delta"):
        for child in ("one", "two"):
            path = root / folder / child
            path.mkdir(parents=True)
            (path / "file.bin").write_bytes(b"content")
    db = str(tmp_path / "tree.sqlite")
    scan(str(root), db).close()
    view = RasterCloudView(None)
    view._frame_timer.stop()
    view.resize(1280, 720)
    view.begin_startup_scan(str(root))
    view.attach_startup_snapshot(db, prepare_root(db, 1280, 720))

    def geometry():
        return [(c.x, c.y, c.r, c.hx, c.hy, c.pack) for c in view.clouds]

    attached = geometry()
    try:
        # Finish the expansion before letting the view consume any deliveries.
        for _ in range(100):
            view.step_startup(0.05)
        assert view.startup_phase is None and geometry() == attached
        assert view._startup_layers()[0] == 1
        assert view._startup_status() == ("Loading file cells … 0 %", 0)
        deadline = time.monotonic() + 10
        while view.results.qsize() < len(attached) and time.monotonic() < deadline:
            time.sleep(0.005)
        assert view.results.qsize() == len(attached)
        view._tick()
        fraction = sum(c.loaded for c in view.clouds) / len(attached)
        assert 0 < fraction < 1 and view._startup_status()[1] == fraction
        assert view._startup_layers()[0] == 1 and geometry() == attached
        view._tick()
        assert view._startup_status() == ("Loading file cells … 100 %", 1)
        assert geometry() == attached
        for cloud in view.clouds:
            assert len(cloud.groups) == len(cloud.dots) == 2
            for cell in (*cloud.groups, *cloud.dots):
                assert math.hypot(cell.x, cell.y) + cell.r <= cloud.r + 1e-8
        last_cloud = max(view.clouds, key=lambda cloud: cloud.loaded_t)
        now = last_cloud.loaded_t
        monkeypatch.setattr(cloud_startup.time, "monotonic", lambda: now)
        assert view._startup_layers()[0] == 1
        assert view._arrival(last_cloud) == 0
        now += 0.5 * view.FILES_IN_S
        assert view._startup_layers()[0] == pytest.approx(0.5)
        assert view._arrival(last_cloud) == pytest.approx(0.5)
        now += view.FILES_IN_S
        assert view._startup_layers()[0] == 0
        assert view._arrival(last_cloud) == 1
        assert view.startup_status_text() == ""
    finally:
        view.close()


def test_embryonic_motion_is_dt_independent(qapp):
    def run_sim(steps: int, dt: float) -> dict[str, tuple[float, float, float]]:
        v = RasterCloudView(None)
        v._frame_timer.stop()
        v.resize(1600, 900)
        v.begin_startup_scan("D:\\")
        v.push_startup_state({
            "entries": 1000,
            "bytes": 60_000,
            "top": {"Alpha": 30_000, "Beta": 20_000, "Gamma": 10_000},
            "top_complete": True,
        })
        # One zero-dt consume to install identical initial targets before stepping.
        v.step_startup(0.0)
        for _ in range(steps):
            v.step_startup(dt)
        out = {
            c.name: (v._embryos[id(c)].disp_x, v._embryos[id(c)].disp_y, v._embryos[id(c)].disp_r)
            for c in v.clouds
        }
        v.close()
        return out

    # Exact same elapsed time (0.96 s): 60 x 16 ms vs 30 x 32 ms -> exact to machine precision.
    a_exact = run_sim(60, 0.016)
    b_exact = run_sim(30, 0.032)
    for name in a_exact:
        for va, vb in zip(a_exact[name], b_exact[name]):
            assert abs(va - vb) < 1e-4, f"{name}: exact dt mismatch {va} vs {vb}"

    # Spec check: 60 x 16 ms (0.96 s) vs 30 x 33 ms (0.99 s) within tight tolerance.
    a_spec = run_sim(60, 0.016)
    b_spec = run_sim(30, 0.033)
    for name in a_spec:
        xa, ya, ra = a_spec[name]
        xb, yb, rb = b_spec[name]
        assert math.hypot(xa - xb, ya - yb) < 2.5, f"{name}: pos drift {(xa, ya)} vs {(xb, yb)}"
        assert abs(ra - rb) < 1.5, f"{name}: radius drift {ra} vs {rb}"


def test_status_line_moves_during_save_phase_and_logs_phase_durations(qapp, tmp_path, caplog):
    root = tmp_path / "many"
    for i in range(10):
        sub = root / f"d{i:02d}"
        sub.mkdir(parents=True)
        for j in range(150):
            (sub / f"f{j:03d}.txt").write_bytes(b"z")

    view = RasterCloudView(None)
    view._frame_timer.stop()
    view.resize(1280, 720)
    view.begin_startup_scan(str(root))

    statuses: list[str] = []
    seen_phases: list[str] = []
    fracs: list[float] = []

    def on_phase(phase: str, frac: float, detail=None):
        view.push_startup_phase(phase, frac, detail)
        seen_phases.append(phase)
        fracs.append(frac)
        text = view.startup_status_text()
        if not statuses or statuses[-1] != text:
            statuses.append(text)

    db = str(tmp_path / "many.sqlite")
    with caplog.at_level(logging.INFO, logger="duplitree.snapshot"):
        scan(str(root), db, workers=2,
             tree_progress=view.push_startup_state,
             phase_progress=on_phase).close()

    # Save phase progresses monotonically across insert, stats, index, commit, done.
    for required in ("insert", "stats", "index", "commit", "done"):
        assert required in seen_phases
    assert fracs == sorted(fracs)
    assert fracs[-1] == pytest.approx(1.0)
    assert any(s.startswith("Saving index") for s in statuses)
    assert len(set(statuses)) >= 3, f"status line did not move during save phase: {statuses}"
    assert "Saving index … 100 %" in statuses
    # All five phase durations are logged.
    assert "walk " in caplog.text
    assert "insert " in caplog.text
    assert "stats " in caplog.text
    assert "index " in caplog.text
    assert "commit " in caplog.text
    view.close()


def test_status_paints_a_three_pixel_bar_only_for_known_progress(qapp, tmp_path):
    view = RasterCloudView(None)
    view._frame_timer.stop()
    view.resize(640, 480)
    view.begin_startup_scan(str(tmp_path))
    img = QImage(view.size(), QImage.Format_RGB32)
    bg, fill, track = (theme.color(key) for key in ("bg", "text", "share_loading"))
    try:
        for fraction in (None, 0.0, 0.5, 1.0):
            if fraction is not None:
                view.push_startup_phase("insert", fraction)
            img.fill(bg)
            with QPainter(img) as qp:
                view._paint_startup_status(qp, 1.0)
            # Sample every column, including both margins and both edges of
            # the fill. Text starts below the strip and uses the primary ink.
            width = img.width() - 2 * view.MARGIN
            y = round(img.height() - view._text_height(view.font_small) - 6) - 5
            for x in range(img.width()):
                ink = bg
                if fraction is not None and 0 <= x - view.MARGIN < width:
                    ink = fill if x - view.MARGIN < round(width * fraction) else track
                assert all(img.pixelColor(x, row) == ink for row in range(y, y + 3))
                assert img.pixelColor(x, y - 1) == img.pixelColor(x, y + 3) == bg
            assert any(img.pixelColor(x, row) == fill
                       for row in range(y + 5, img.height()) for x in range(img.width()))
    finally:
        view.close()


def test_status_line_shows_the_scanner_name(qapp, tmp_path):
    view = RasterCloudView(None)
    view._frame_timer.stop()
    view.resize(1280, 720)
    view.begin_startup_scan(str(tmp_path))
    # Nothing chosen yet: the status line only names the scanner after
    # the scan thread reports it (or a fresh startup scan resets it).
    assert "Scanner:" not in view.startup_status_text()
    view.set_scanner("Everything")
    assert view.startup_status_text().endswith("Scanner: Everything")
    view.set_scanner("file walk")
    assert view.startup_status_text().endswith("Scanner: file walk")
    view.begin_startup_scan(str(tmp_path))
    assert "Scanner:" not in view.startup_status_text()
    view.close()


def test_embryonic_hides_inner_structures_and_chrome_until_expansion(qapp):
    view = RasterCloudView(None)
    view._frame_timer.stop()
    view.resize(1280, 720)
    view.begin_startup_scan("D:\\")

    # Frame 0 before any folder arrives: pure black, zero cells.
    assert view.clouds == []
    assert view._startup_layers() == (1.0, 0.0, 0.0, 0.0, 0.0)
    img0 = view.grab().toImage()
    assert not img0.isNull()
    # Centre pixel is pure black (#000000).
    assert img0.pixelColor(640, 360).name() == "#000000"

    # Once folders arrive, cells emerge and paint while inner/links/labels/chrome stay 0.
    view.push_startup_state({"entries": 50, "bytes": 10_000, "top": {"Photos": 6000, "Docs": 4000}})
    for _ in range(80):
        view.step_startup(0.016)
    assert view._startup_layers() == (1.0, 0.0, 0.0, 0.0, 0.0)
    img1 = view.grab().toImage()
    assert img1.constBits().tobytes() != img0.constBits().tobytes()
    view.close()


def test_embryonic_bubbles_keep_drifting_and_react_fluidly_to_mouse(qapp):
    """After initial emergence settles, bubbles must continue drifting and
    breathing visibly (never freezing), and pointer proximity must part and
    swell nearby bubbles before returning slowly."""
    view = RasterCloudView(None)
    view._frame_timer.stop()
    view.resize(1600, 900)
    view.begin_startup_scan("D:\\")
    view.push_startup_state({
        "entries": 5000,
        "bytes": 120_000,
        "top": {f"F{i}": (i + 1) * 10_000 for i in range(12)},
        "top_complete": True,
    })
    # Settle past initial emergence (~2.0 s).
    for _ in range(125):
        view.step_startup(0.016)
    # Sample steady-state bubbling over 4 seconds: bubbles must keep moving and breathing.
    xs, ys, rs = [], [], []
    probe = view.clouds[0]
    for _ in range(250):
        view.step_startup(0.016)
        emb = view._embryos[id(probe)]
        xs.append(emb.disp_x)
        ys.append(emb.disp_y)
        rs.append(emb.disp_r)
    assert math.hypot(max(xs) - min(xs), max(ys) - min(ys)) > 12.0
    assert (max(rs) - min(rs)) / max(min(rs), 1e-6) > 0.10

    # Move pointer near the probe bubble: clear displacement + gentle swell.
    cx, cy = 800.0 + view._embryos[id(probe)].disp_x, 450.0 + view._embryos[id(probe)].disp_y
    view.mouse = (cx - 45.0, cy - 15.0)
    for step in range(20):
        view.mouse = (cx - 45.0 + step * 1.5, cy - 15.0 + step * 0.6)
        view.step_startup(0.016)
    emb = view._embryos[id(probe)]
    peak_disp = math.hypot(emb.mdx, emb.mdy)
    assert peak_disp > 18.0
    assert emb.mswell > 0.35

    # Pointer leaves: displacement decays smoothly and meditatively (not instant snap).
    view.mouse = None
    view.step_startup(0.05)
    after_50ms = math.hypot(emb.mdx, emb.mdy)
    assert 0.5 * peak_disp < after_50ms < peak_disp
    for _ in range(120):
        view.step_startup(0.016)
    assert math.hypot(emb.mdx, emb.mdy) < 3.0
    view.close()


# ---------------------------------------------------------------------- #
# Task 75a: instant live-scan main window + persistent frozen db paths    #
# ---------------------------------------------------------------------- #


def test_prepare_shallow_scene_instant_labeled_bubbles(qapp, tmp_path):
    """10 subfolders + loose files: real dir clouds + one loose cloud, laid
    out across the viewport in well under the 0.2 s window-arrival budget."""
    root = tmp_path / "instant"
    for i in range(10):
        (root / f"Folder_{i:02d}").mkdir(parents=True)
    (root / "loose_a.bin").write_bytes(b"a" * 4000)
    (root / "loose_b.bin").write_bytes(b"b" * 6000)

    started = time.perf_counter()
    label, scene = prepare_shallow_scene(str(root), 1600, 900)
    elapsed_s = time.perf_counter() - started
    assert elapsed_s < 0.2, f"shallow scene took {elapsed_s * 1000:.1f} ms"

    assert label == os.path.abspath(str(root))
    dirs = [c for c in scene.clouds if c.kind == "dir"]
    assert [c.name for c in dirs] == sorted(
        (f"Folder_{i:02d}" for i in range(10)), key=str.casefold)
    assert all(c.id is None and c.bytes == 0 for c in dirs)
    loose = [c for c in scene.clouds if c.kind == "loose"]
    assert len(loose) == 1
    assert loose[0].bytes == 10_000
    assert loose[0].files == 2

    for c in scene.clouds:
        assert math.isfinite(c.x) and math.isfinite(c.y) and c.r > 0
        assert c.hx == c.x and c.hy == c.y
    for i, a in enumerate(scene.clouds):
        for b in scene.clouds[i + 1:]:
            assert math.hypot(a.x - b.x, a.y - b.y) >= a.r + b.r - 1.0


def test_enter_live_scan_view_is_the_full_main_window(qapp, tmp_path):
    """The shallow handover is the real window: no startup phase, live mode
    on, full chrome/labels/status layers, bubbles at their layout homes."""
    root = tmp_path / "live"
    for name in ("Alpha", "Beta", "Gamma"):
        (root / name).mkdir(parents=True)
    (root / "loose.bin").write_bytes(b"x" * 1234)

    view = RasterCloudView(None)
    view._frame_timer.stop()
    view.resize(1280, 720)
    view.begin_startup_scan(str(root))
    assert view.startup_phase == "scanning"

    prepared = prepare_shallow_scene(str(root), 1280, 720)
    view.enter_live_scan_view(str(root), prepared)

    assert view.startup_phase is None
    assert view.live_scan is True
    assert view._startup_layers() == (1.0, 1.0, 1.0, 1.0, 1.0)
    assert view.folder_id is None
    assert view.root_label == os.path.abspath(str(root))
    names = {c.name for c in view.clouds}
    assert {"Alpha", "Beta", "Gamma"} <= names
    assert any(c.kind == "loose" for c in view.clouds)
    for c in view.clouds:
        assert c.loaded
        assert math.isclose(c.x, c.hx, abs_tol=1e-9)
        assert math.isclose(c.y, c.hy, abs_tol=1e-9)
        key = (c.kind, c.path if c.kind == "dir" else "")
        assert view._startup_by_key[key] is c
    view.close()


def test_live_scan_grows_clouds_and_hands_over_to_final_snapshot(qapp, tmp_path):
    """Streamed top-level byte totals grow the right clouds; the final
    snapshot handover binds the DB, keeps the cloud objects, and fires the
    transition-done callback (the intro closes on the same window)."""
    root = tmp_path / "grow"
    (root / "Big").mkdir(parents=True)
    (root / "Small").mkdir()
    (root / "Big" / "big.bin").write_bytes(b"B" * 80_000)
    (root / "Small" / "small.bin").write_bytes(b"s" * 10_000)
    (root / "loose.txt").write_bytes(b"l" * 1_000)

    db = str(tmp_path / "grow.sqlite")
    scan(str(root), db).close()
    prepared_final = prepare_root(db, 1280, 720)

    view = RasterCloudView(None)
    view._frame_timer.stop()
    view.resize(1280, 720)
    view.begin_startup_scan(str(root))
    prepared_live = prepare_shallow_scene(str(root), 1280, 720)
    view.enter_live_scan_view(str(root), prepared_live)

    # First live state: Big is still small on disk as far as the view knows.
    view._tick_live_scan(0.0)
    by_name = {c.name: c for c in view.clouds}
    view.push_startup_state({
        "entries": 4,
        "bytes": 91_000,
        "top": {"Big": 20_000, "Small": 10_000},
        "top_complete": True,
    })
    assert view._tick_live_scan(0.016)
    assert by_name["Big"].bytes == 20_000
    assert by_name["Small"].bytes == 10_000
    _finish_live_repack(view)
    r_small = by_name["Small"].r
    assert by_name["Big"].r > r_small, "bigger folder must grow to a bigger radius"

    # The eased growth keeps settling toward the re-packed targets.
    view._tick_live_scan(0.016)
    view._tick_live_scan(0.016)
    r_big = by_name["Big"].r
    assert r_big > by_name["Small"].r
    assert math.isfinite(view.total) and view.total > 0

    done = []
    view._on_startup_transition_done = lambda: done.append(True)
    view.attach_live_snapshot(db, prepared_final)

    assert view.live_scan is False
    assert view._live_targets == {}
    assert view.con is not None and view.loader is not None
    assert view.root_label == os.path.abspath(str(root))
    # The same cloud objects survived the handover.
    by_key = {(c.kind, c.path if c.kind == "dir" else ""): c for c in view.clouds}
    assert by_key[("dir", "Big")] is by_name["Big"]
    assert by_key[("dir", "Small")] is by_name["Small"]
    assert by_name["Big"].bytes == 80_000
    # The loader streams the real cells into the already-visible bubbles; the
    # handover callback fires once every bubble is filled.
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline and not (
            done and all(c.loaded for c in view.clouds)):
        view._tick()
        qapp.processEvents()
        time.sleep(0.005)
    assert all(c.loaded for c in view.clouds)
    assert done, "transition-done callback must fire on the live handover"
    view.close()


def test_frozen_default_db_path_persists_in_appdata(qapp, monkeypatch, tmp_path):
    """Frozen builds store snapshots in %LOCALAPPDATA%/Duplitree/snapshots:
    drive roots get drive_<letter>.sqlite, other folders a sanitized basename
    plus a path hash, and C:\\ vs D:\\ never collide."""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    snap = tmp_path / "Duplitree" / "snapshots"

    if os.name == "nt":
        assert cli.default_db_path("C:\\") == str(snap / "drive_c.sqlite")
        assert cli.default_db_path("D:\\") == str(snap / "drive_d.sqlite")

    photo = str(tmp_path / "Photos")
    os.makedirs(photo, exist_ok=True)
    name = os.path.basename(cli.default_db_path(photo))
    assert name.endswith(".sqlite")
    stem = name[: -len(".sqlite")]
    base, _, digest = stem.rpartition("-")
    assert base == "Photos"
    assert len(digest) == 8 and all(ch in "0123456789abcdef" for ch in digest)

    # Same basename on another location: the hash keeps them distinct.
    other = cli.default_db_path(str(tmp_path / "Photos2"))
    assert os.path.basename(other) != name
    # Unfrozen behaviour is untouched (relative tmp/<name>.sqlite in the cwd).
    monkeypatch.delenv("LOCALAPPDATA")
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    assert cli.default_db_path(str(photo)) == os.path.join("tmp", "Photos.sqlite")


# ---------------------------------------------------------------------- #
# Task 75ab: codex review fixes - safety, collisions, frame 1, morph,     #
# handover, live repack, one scandir                                      #
# ---------------------------------------------------------------------- #


def test_frozen_db_path_unc_shares_and_roots_never_collide(qapp, monkeypatch, tmp_path):
    """UNC shares are keyed by server and share together (trailing
    separators normalize to one database), only genuine drive roots take
    drive_<letter>.sqlite, the POSIX root gets a clean name, and same-basename
    folders in different folders never collide."""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    snaps = os.path.join("Duplitree", "snapshots")
    long_name = os.path.basename(cli.default_db_path(str(tmp_path / ("a" * 250))))
    assert len((long_name + "-journal").encode("utf-8")) <= 255

    # Genuine drive roots keep the compact drive_<letter> name.
    if os.name == "nt":
        assert cli.default_db_path("C:\\").endswith(os.path.join(snaps, "drive_c.sqlite"))
        assert cli.default_db_path("D:\\").endswith(os.path.join(snaps, "drive_d.sqlite"))
        assert cli.default_db_path("\\\\?\\C:\\") == cli.default_db_path("C:\\")
    else:
        assert cli.default_db_path("/a/work\\") != cli.default_db_path("/a/work")

    # The same UNC share with or without a trailing separator is one key...
    a = cli.default_db_path("//server/share")
    b = cli.default_db_path("//server/share/")
    assert a == b
    stem = os.path.basename(a)
    assert stem.endswith(".sqlite")
    assert os.sep not in stem and "/" not in stem, "the share name must be a single file name"
    assert not stem.startswith("drive_"), "a UNC share must never take a drive root name"
    if os.name != "posix":
        assert stem.startswith("unc_")
        assert cli.default_db_path(r"\\?\UNC\server\share") == a
        nested = os.path.basename(cli.default_db_path("//server/share/" + "a/" * 150 + "work"))
        assert nested.startswith("work-")
    # ...while another server's share of the same name is a different file.
    c = cli.default_db_path("//other/share/")
    assert c != a
    assert os.path.basename(c) != stem

    # Same basename in two different folders: the path digest keeps them apart.
    (tmp_path / "a" / "work").mkdir(parents=True)
    (tmp_path / "b" / "work").mkdir(parents=True)
    wa = cli.default_db_path(str(tmp_path / "a" / "work"))
    wb = cli.default_db_path(str(tmp_path / "b" / "work"))
    assert os.path.basename(wa) != os.path.basename(wb)
    for w in (wa, wb):
        base, _, digest = os.path.basename(w)[:-len(".sqlite")].rpartition("-")
        assert base == "work"
        assert len(digest) == 8 and all(ch in "0123456789abcdef" for ch in digest)

    # The POSIX root: a clean non-colliding file name, never the broken
    # drive_/.sqlite of the old code.
    root_name = os.path.basename(cli.default_db_path("/"))
    assert os.sep not in root_name and "/" not in root_name
    if os.name == "posix":
        base, _, digest = root_name[:-len(".sqlite")].rpartition("-")
        assert base == "root" and len(digest) == 8
    else:
        # Windows resolves "/" onto the current drive root: a plain drive name.
        drive = os.path.splitdrive(os.path.abspath("/"))[0][0].lower()
        assert root_name == f"drive_{drive}.sqlite"


def test_search_keys_survive_the_live_scan_without_a_worker(qapp, tmp_path):
    """Typing a letter, then Ctrl+F, then Esc on the live-scan window (no
    snapshot bound yet, search_worker is still None) must not raise: the
    field stays usable and the query arrives once the database attaches."""
    root = tmp_path / "keys"
    (root / "Alpha").mkdir(parents=True)
    (root / "loose.bin").write_bytes(b"x" * 1234)

    view = RasterCloudView(None)
    view._frame_timer.stop()
    view.resize(1280, 720)
    view.begin_startup_scan(str(root))
    view.enter_live_scan_view(str(root), prepare_shallow_scene(str(root), 1280, 720))
    assert view.search_worker is None

    def key(k, text="", modifier=None):
        mods = Qt.KeyboardModifier.ControlModifier if modifier else Qt.KeyboardModifier.NoModifier
        view.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, k, mods, text))

    key(Qt.Key_F, modifier=Qt.KeyboardModifier.ControlModifier)
    key(Qt.Key_Return)
    assert not view.search_open
    key(Qt.Key_A, "a")                      # a plain typed letter opens the field
    assert view.search_open and view.search_text == "a"
    key(Qt.Key_F, modifier=Qt.KeyboardModifier.ControlModifier)   # Ctrl+F: the field closes
    assert not view.search_open
    key(Qt.Key_F, modifier=Qt.KeyboardModifier.ControlModifier)   # ...and opens again
    assert view.search_open and view.search_text == "a"
    key(Qt.Key_Escape)                      # Esc: clear and close (used to crash)
    assert not view.search_open and view.search_text == ""
    assert view.search_worker is None
    key(Qt.Key_A, "a")
    db = str(tmp_path / "keys.sqlite")
    scan(str(root), db).close()
    view.attach_live_snapshot(db, prepare_root(db, 1280, 720))
    assert view.search_open and view.search_text == "a"
    gen, term, rows, total = view.search_out.get(timeout=5)
    view._search_delivery(gen, term, rows, total)
    assert any(hit.name == "Alpha" for hit in view.search_rows)
    view.close()


def test_frozen_posix_snapshot_names_preserve_literal_backslashes(monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(cli, "os", SimpleNamespace(
        path=posixpath, sep="/", environ={"LOCALAPPDATA": "/cache"}, fsencode=os.fsencode))
    assert posixpath.basename(cli.default_db_path("/")).startswith("root-")
    assert cli.default_db_path("/photos\\") != cli.default_db_path("/photos")


def _open_context_menu(view, monkeypatch) -> QMenu:
    """Right click at the pointer with the popup swallowed; the built menu
    (actions intact) is returned, never shown."""
    created = []

    class MenuSpy(QMenu):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created.append(self)

        def exec(self, *args, **kwargs):      # noqa: A003 - swallow the popup on purpose
            return True

    monkeypatch.setattr(cloud_input, "QMenu", MenuSpy)
    x, y = view.mouse
    view.mousePressEvent(QMouseEvent(
        QEvent.Type.MouseButtonPress, QPointF(x, y), QPointF(x, y),
        Qt.RightButton, Qt.NoButton, Qt.KeyboardModifier.NoModifier))
    assert created, "no context menu was built"
    return created[0]


def test_delete_is_blocked_during_the_live_scan(qapp, tmp_path, monkeypatch):
    """During the live scan a right-click menu exposes no enabled Delete, and
    _start_delete itself is blocked before any dialog or disk touch: the
    sizes are still provisional while the scanner reads the tree."""
    root = tmp_path / "scanme"
    (root / "Victim").mkdir(parents=True)
    (root / "Victim" / "file.bin").write_bytes(b"v" * 4096)
    (root / "loose.bin").write_bytes(b"l" * 1024)

    view = RasterCloudView(None)
    view._frame_timer.stop()
    view.resize(1280, 720)
    view.begin_startup_scan(str(root))
    view.enter_live_scan_view(str(root), prepare_shallow_scene(str(root), 1280, 720))

    victim = next(c for c in view.clouds if c.name == "Victim")
    s, ox, oy = view._fit()
    view.mouse = (ox + victim.x * s, oy + victim.y * s)
    view._update_hover()
    assert view.hover_cloud == view.clouds.index(victim) and view.hover_dot is None

    menu = _open_context_menu(view, monkeypatch)
    labels = [a.text() for a in menu.actions()]
    assert "open folder" in labels, "opening in Explorer stays available"
    assert "copy path" in labels, "copying the path stays available"
    assert "Delete…" not in labels, "no enabled delete during the live scan"

    asked = []
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a, **k: asked.append(a) or QMessageBox.Yes)
    view._start_delete("folder", "Victim", 0, 0, QPointF(*view.mouse))
    assert asked == [], "no confirmation dialog while the scan runs"
    assert view.toast is not None
    assert view.toast[0] == "wait for scan to finish before deleting"
    assert (root / "Victim").is_dir(), "the real folder must survive the live scan"
    view.live_scan = False
    assert "Delete…" not in [a.text() for a in _open_context_menu(view, monkeypatch).actions()]
    db = str(tmp_path / "delete.sqlite")
    scan(str(root), db).close()
    view.attach_live_snapshot(db, prepare_root(db, 1280, 720))
    victim.id = -1
    view.hover_cloud = view.clouds.index(victim)
    assert "Delete…" not in [a.text() for a in _open_context_menu(view, monkeypatch).actions()]
    view.close()


def test_shallow_scene_folder_names_visible_on_the_first_frame(qapp, tmp_path):
    """10 folders + 10,000 loose bytes at 1200x800: every folder bubble starts
    large enough for its label (screen radius >= the 24 px cutoff) with the
    real c.bytes still 0, and a rendered offscreen frame paints the names."""
    root = tmp_path / "firstframe"
    for i in range(10):
        (root / f"Folder_{i:02d}").mkdir(parents=True)
    (root / "loose_a.bin").write_bytes(b"a" * 4000)
    (root / "loose_b.bin").write_bytes(b"b" * 6000)

    view = RasterCloudView(None)
    view._frame_timer.stop()
    view.resize(1200, 800)
    view.begin_startup_scan(str(root))
    view.enter_live_scan_view(str(root), prepare_shallow_scene(str(root), 1200, 800))
    view.motion = False

    s, ox, oy = view._fit()
    for c in view.clouds:
        if c.kind == "dir":
            assert c.bytes == 0, "display bytes stay 0 until the scan streams in"
            assert c.r * s >= 24.0, f"{c.name} below the 24 px label cutoff"

    frame = view.grab().toImage()
    labels = dict(next(iter(view.cloud_label_cache.values())))
    for i, c in enumerate(view.clouds):
        if c.kind != "dir":
            continue
        part = labels[i]
        assert part[4].startswith(c.name)
        ink = view._label_ink(part[8]).rgb()
        band = frame.copy(QRect(round(part[0]), round(part[1]),
                                round(view._text_width(view.font, c.name, view._sc_font)),
                                round(view._text_height(view.font, view._sc_font))))
        assert sum(band.pixel(x, y) == ink for y in range(band.height())
                   for x in range(band.width())) > 20, c.name
    view.close()


def test_zoom_out_morph_never_blacks_the_neighbouring_bubbles(qapp, tmp_path):
    """A zoom-out morph (r = 0.35, wait = 0) draws an opaque screenshot; the
    clip to the target parent circle must keep the black background from
    overwriting a neighbouring bubble outside that circle, while the picture
    content still lands inside it."""
    root = tmp_path / "morph"
    (root / "Parent").mkdir(parents=True)
    (root / "Neighbour").mkdir(parents=True)
    (root / "Parent" / "p.bin").write_bytes(b"p" * 5000)
    (root / "Neighbour" / "n.bin").write_bytes(b"n" * 5000)

    view = RasterCloudView(None)
    view._frame_timer.stop()
    view.resize(640, 480)
    view.begin_startup_scan(str(root))
    view.enter_live_scan_view(str(root), prepare_shallow_scene(str(root), 640, 480))
    view.motion = False
    view.fade_t0 = 0.0

    parent = next(c for c in view.clouds if c.name == "Parent")
    neighbour = next(c for c in view.clouds if c.name == "Neighbour")
    # A fixed geometry: the neighbour sits 1.5 parent radii away on a line -
    # outside the clip circle, close enough that the shrunk screenshot
    # rectangle covers both the neighbour and part of the parent circle.
    for c in view.clouds:
        c.hx = c.x = c.sx = 0.0
        c.hy = c.y = c.sy = 0.0
    parent.x = parent.hx = 0.0
    neighbour.x = neighbour.hx = parent.r * 1.5
    s, ox, oy = view._fit()
    r = 0.35
    c0x, c0y = ox + parent.x * s, oy + parent.y * s
    c1x, c1y = ox + neighbour.x * s, oy + neighbour.y * s
    assert c1x - c0x > parent.r * s, "the neighbour must sit outside the clip circle"

    # Baseline frame without the morph: the neighbour's centre holds its membrane.
    base = view.grab().toImage()
    base_pix = base.pixelColor(round(c1x), round(c1y))
    assert base_pix != theme.color("bg"), "the neighbour bubble must be visible before the morph"

    # The screenshot: solid black (the zoom-out case).  Its shrunk rectangle
    # (224 x 168 px) is centred on the neighbour, so the neighbour centre is
    # inside it while the parent's clip circle overlaps it as well.
    pic = QImage(640, 480, QImage.Format_ARGB32)
    pic.fill(0xFF000000)
    origin_x, origin_y = c1x - 112.0, c1y - 84.0
    mox, moy = (ox - origin_x) / r, (oy - origin_y) / r
    # One bright 40 px block centred on the point that lies inside BOTH the
    # clip circle (0.75 clip_r from the parent centre) and the shrunk
    # rectangle: the picture content must still draw there.
    mid = (c0x + parent.r * s * 0.75, c0y)
    bpx, bpy = (mid[0] - origin_x) / r, (mid[1] - origin_y) / r
    painter = QPainter(pic)
    painter.fillRect(QRectF(bpx - 20, bpy - 20, 40, 40), 0xFFFF0000)
    painter.fillRect(QRectF(300, 220, 40, 40), 0xFFFFFFFF)
    painter.end()
    # The morph pic is a QPixmap in production (the widget's grab); the paint
    # draws it with drawPixmap, so the test converts its image the same way.
    pic = QPixmap.fromImage(pic)
    # The morph tuple's wait index is the target cloud the clip circle is cut
    # around: the parent's real position in the list, not index 0.
    view.morph = (time.monotonic(), pic, (s / r, mox, moy),
                 view.clouds.index(parent), None)
    frame = view.grab().toImage()

    assert frame.pixelColor(round(c1x), round(c1y)) == base_pix, \
        "the black screenshot background must not overwrite the neighbouring bubble"
    # The bright block's red lands inside the clip circle, lightened onto the
    # scene there: the pixel is no longer the baseline membrane and its red
    # channel is saturated.
    mid_pix = frame.pixelColor(round(mid[0]), round(mid[1]))
    assert mid_pix != base.pixelColor(round(mid[0]), round(mid[1])), \
        "the screenshot content must still draw inside the clip circle"
    assert mid_pix.red() >= 200, "the red block must dominate the pixel"
    view.morph = None
    view.close()


def test_zoom_out_without_target_keeps_chrome_on_light_background(qapp, monkeypatch):
    view = RasterCloudView(None)
    view._frame_timer.stop()
    monkeypatch.setattr(theme.current(), "bg", "#ffffff")
    s, ox, oy = view._fit()
    pic = QPixmap(view.size())
    pic.fill(Qt.black)
    view.morph = (time.monotonic(), pic, (s * 2, ox, oy), -1, None)
    calls = []
    monkeypatch.setattr(view, "_paint_header", lambda qp: calls.append(qp.isActive()))
    frame = view.grab().toImage()
    assert calls == [True]
    assert frame.pixelColor(view.width() // 2, view.height() // 2) == theme.color("bg")
    view.close()


def test_live_scan_repaints_on_save_progress_and_hover(qapp, tmp_path, monkeypatch):
    (tmp_path / "A").mkdir()
    view = RasterCloudView(None)
    view._frame_timer.stop()
    view.enter_live_scan_view(str(tmp_path), prepare_shallow_scene(str(tmp_path), 640, 480))
    view.fade_t0 = 0.0
    view._tick()
    paints = []
    monkeypatch.setattr(view, "update", lambda: paints.append(True))
    view.push_startup_phase("insert", 0.5)
    view._tick()
    assert paints == [True]
    view.fade_t0 = time.monotonic()
    view._tick()
    assert len(paints) == 2
    view.fade_t0 = 0.0
    view.toast = ("scan", time.monotonic() - view._toast_lifetime() - 1, QPointF(20, 40))
    view._tick()
    assert len(paints) == 3
    view.grab()
    assert view.toast is None
    c = view.clouds[0]
    s, ox, oy = view._fit()
    view.mouse = (ox + s * c.x, oy + s * c.y)
    view._mouse_dirty = True
    view._tick()
    assert view.glow[("c", 0)] > 0 and view.tip_alpha > 0
    view.close()


def test_live_handover_glides_keeps_geometry_and_fires_once(qapp, tmp_path):
    """The live handover keeps the visible geometry of the matched clouds and
    eases them onto the final layout (no snap, no full-scene blackout fade),
    clears the streaming key map, and fires the intro-close callback once."""
    root = tmp_path / "glide"
    (root / "Big").mkdir(parents=True)
    (root / "Small").mkdir()
    (root / "Big" / "big.bin").write_bytes(b"B" * 80_000)
    (root / "Small" / "small.bin").write_bytes(b"s" * 10_000)
    (root / "loose.txt").write_bytes(b"l" * 1_000)

    db = str(tmp_path / "glide.sqlite")
    scan(str(root), db).close()
    prepared_final = prepare_root(db, 1280, 720)

    view = RasterCloudView(None)
    view._frame_timer.stop()
    view.resize(1280, 720)
    view.begin_startup_scan(str(root))
    view.enter_live_scan_view(str(root), prepare_shallow_scene(str(root), 1280, 720))

    big = next(c for c in view.clouds if c.name == "Big")
    view.push_startup_state({
        "entries": 5,
        "bytes": 91_000,
        "top": {"Big": 80_000, "Small": 10_000},
        "top_complete": True,
    })
    for _ in range(30):
        view._tick_live_scan(0.016)
    x_live, y_live, r_live = big.x, big.y, big.r

    # The final homes are read before the handover: attach replaces the
    # prepared scene's cloud objects with the matched live ones.
    final_big = next(c for c in prepared_final[1].clouds if c.path == "Big")
    final_hx, final_hy, final_r, final_pack = (
        final_big.hx, final_big.hy, final_big.r, final_big.pack)

    done = []
    view._on_startup_transition_done = lambda: done.append(True)
    fade_before = view.fade_t0
    view.attach_live_snapshot(db, prepared_final)

    # No snap: the matched cloud keeps the geometry the user was watching...
    assert (big.x, big.y, big.r) == (x_live, y_live, r_live)
    # ...and it glides onto the final home and radius from the prepared scene.
    assert (final_big.hx, final_big.hy, final_big.r, final_big.pack) == (
        final_hx, final_hy, final_r, final_pack)
    assert view._startup_by_key == {}, "the streaming key map must not outlive the handover"
    assert view.fade_t0 == fade_before, "the live handover must not restart the scene fade"

    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline and not (
            done and all(c.loaded for c in view.clouds) and not view._live_handover_ease):
        view._tick()
        qapp.processEvents()
        time.sleep(0.005)
    assert done == [True], "the intro close must fire exactly once"
    assert view._live_handover_ease == [], "the glide must finish"
    assert (big.x, big.y, big.r, big.pack) == (
        final_big.hx, final_big.hy, final_big.r, final_big.pack)
    assert big.r >= final_r
    if view.loader is not None:
        view.loader.stop()
    view.close()


@pytest.mark.parametrize("loader_error", [False, True])
def test_live_handover_handles_loader_deliveries(qapp, tmp_path, monkeypatch, loader_error):
    root = tmp_path / "root"
    folder = root / "Cloud"
    folder.mkdir(parents=True)
    (folder / "file").write_bytes(b"file")
    db = str(tmp_path / "growth.sqlite")
    scan(str(root), db).close()
    prepared = prepare_root(db, 640, 480)
    view = RasterCloudView(None)
    view._frame_timer.stop()
    view.enter_live_scan_view(str(root), prepare_shallow_scene(str(root), 640, 480))
    monkeypatch.setattr(cloud_loader.Loader, "start", lambda self: None)
    done = []
    view._on_startup_transition_done = lambda: done.append(True)
    view.attach_live_snapshot(db, prepared)
    cloud = view.clouds[0]
    if loader_error:
        view.results.put((view.loader.gen, -1, OSError("read failed"), 0.0, []))
        view._tick()
        view._tick()
        assert done == [True] and not view._live_handover_pending
        assert not cloud.loaded and "read failed" in view.toast[0]
        view.close()
        return
    hull = cloud.pack * 2
    home = (cloud.hx + 40, cloud.hy - 20)
    view.loader.settled[view.loader.gen, 0] = [home]
    dot = cloud_loader.Dot("file", "Cloud/file", 4, 0)
    view.results.put((view.loader.gen, 0, [dot], hull, []))
    view._tick()
    view._live_handover_t0 -= view.LIVE_HANDOVER_S
    view._tick()
    assert (cloud.r, cloud.pack) == (hull, hull)
    assert (cloud.hx, cloud.hy) == home
    assert done == [True]
    view.close()


def test_live_handover_completes_an_empty_final_scene(qapp, tmp_path):
    """An empty root (only empty folders without entries) yields a zero-cloud
    final scene: the handover still completes and the intro closes exactly
    once instead of staying pending forever."""
    root = tmp_path / "empty"
    (root / "Empty").mkdir(parents=True)
    db = str(tmp_path / "empty.sqlite")
    scan(str(root), db).close()
    prepared_final = prepare_root(db, 1280, 720)
    assert prepared_final[1].clouds == []

    view = RasterCloudView(None)
    view._frame_timer.stop()
    view.resize(1280, 720)
    view.begin_startup_scan(str(root))
    view.enter_live_scan_view(str(root), prepare_shallow_scene(str(root), 1280, 720))

    done = []
    view._on_startup_transition_done = lambda: done.append(True)
    view.attach_live_snapshot(db, prepared_final)
    view._tick()
    view._tick()
    assert done == [True], "the intro close must fire exactly once for an empty scene"
    assert view._live_handover_pending is False
    if view.loader is not None:
        view.loader.stop()
    view.close()


@pytest.mark.parametrize("heartbeat", [False, True])
def test_live_repack_runs_after_the_cooldown(qapp, tmp_path, monkeypatch, heartbeat):
    """A size update inside the 0.5 s repack cooldown is remembered: once the
    cooldown elapses the last state is still packed (even with no further
    message), and c.pack eases alongside c.r so the camera tracks the growth."""
    root = tmp_path / "repack"
    for i in range(5):
        (root / f"D{i}").mkdir(parents=True)

    view = RasterCloudView(None)
    view._frame_timer.stop()
    view.resize(1280, 720)
    view.begin_startup_scan(str(root))
    view.enter_live_scan_view(str(root), prepare_shallow_scene(str(root), 1280, 720))

    layout_threads = []
    original_layout = cloud_startup.layout_clouds

    def layout(*args, **kwargs):
        layout_threads.append(threading.get_ident())
        original_layout(*args, **kwargs)

    monkeypatch.setattr(cloud_startup, "layout_clouds", layout)
    view.push_startup_state({
        "entries": 5, "bytes": 10_000,
        "top": {"D0": 10_000, "D1": 2_000, "D2": 1_000, "D3": 1_000, "D4": 1_000},
        "top_complete": True,
    })
    assert view._tick_live_scan(0.016)
    _finish_live_repack(view)
    assert layout_threads and threading.get_ident() not in layout_threads
    d0 = view._startup_by_key[("dir", "D0")]
    first_target_r = view._live_targets[id(d0)][2]

    # A second state arrives inside the cooldown: D0 grows most of the extra
    # bytes, so its share of the total (and its target radius) rises.
    view.push_startup_state({
        "entries": 6, "bytes": 82_000,
        "top": {"D0": 80_000, "D1": 500, "D2": 500, "D3": 500, "D4": 500},
        "top_complete": True,
    })
    assert view._tick_live_scan(0.016)
    assert view._live_repack_dirty, "an in-cooldown update must arm a trailing repack"
    pack_before = d0.pack

    # The cooldown elapses with no further message: the pending state is packed.
    view._live_scan_layout_t = time.monotonic() - 0.6
    if heartbeat:
        view.push_startup_state({"entries": 7, "bytes": 82_000})
    assert view._tick_live_scan(0.016)
    _finish_live_repack(view)
    assert not view._live_repack_dirty
    second_target_r = view._live_targets[id(d0)][2]
    second_target_pack = view._live_targets[id(d0)][3]
    assert second_target_r > first_target_r, "the trailing repack must grow D0's target radius"
    for _ in range(400):
        view._tick_live_scan(0.016)
        if abs(d0.pack - second_target_pack) < 0.1:
            break
    assert d0.pack > pack_before, "c.pack must ease with the growth for the camera framing"
    assert abs(d0.pack - second_target_pack) < 0.1
    view.close()


def _finish_live_repack(view):
    deadline = time.monotonic() + 5.0
    while getattr(view, "_live_repack_job", None) is not None:
        assert time.monotonic() < deadline
        view._tick_live_scan(0.016)
        time.sleep(0.001)


def test_live_repack_attributes_hidden_folders_at_equal_total(qapp, tmp_path, monkeypatch):
    from duplitree.ui import clouds

    monkeypatch.setattr(clouds, "MAX_CLOUDS", 1)
    for name in ("A", "B", "C"):
        (tmp_path / name).mkdir()
    (tmp_path / "loose").write_bytes(b"x" * 10)
    view = RasterCloudView(None)
    view._frame_timer.stop()
    view.enter_live_scan_view(str(tmp_path), prepare_shallow_scene(str(tmp_path), 640, 480))
    more = view._startup_by_key[("more", "")]
    for shown, hidden in ((80, 10), (40, 50)):
        view._live_scan_layout_t = time.monotonic() - 0.6
        view.push_startup_state({"entries": 3, "bytes": 100,
                                 "top": {"A": shown, "B": hidden - 1, "C": 1}})
        view._tick_live_scan(0.016)
        _finish_live_repack(view)
        assert more.bytes == hidden
        assert view._startup_by_key[("loose", "")].bytes == 10
        radius = view._live_targets[id(more)][2]
        if shown == 80:
            initial_radius = radius
        else:
            assert radius > initial_radius
    view.close()


def test_fresh_scan_lists_the_root_only_once(qapp, tmp_path, monkeypatch):
    """A fresh scan does exactly ONE level-1 scandir: snapshot_for runs before
    the seed listing, and the seed is skipped because prepare_shallow_scene
    lists the root itself for the instant live-scan window."""
    root = _make_source_root(tmp_path)

    seeded = []
    monkeypatch.setattr(app_module, "_seed_top_folders",
                        lambda folder, limit=500: seeded.append(folder) or [])
    # Exit once the live-scan view is up: the scan thread has then run
    # snapshot_for (needs_scan) and prepare_shallow_scene, so the seed decision
    # is final.
    rc, _counts, view = _direct_launch(
        qapp, monkeypatch, tmp_path, root, "once-scan",
        exit_when=lambda v: v.live_scan is True)
    assert rc == 19
    assert seeded == [], "a fresh scan must not run a second level-1 scandir"


def test_cached_snapshot_still_seeds_top_folders(qapp, tmp_path, monkeypatch):
    """A cached snapshot takes the black-screen embryonic startup, which needs
    the top-level names up front: the seed listing still runs exactly once."""
    monkeypatch.chdir(tmp_path)   # the default db path is cwd-relative: chdir first
    root = tmp_path / "source"
    for name in ("Alpha", "Beta", "Gamma"):
        sub = root / name
        sub.mkdir(parents=True)
        (sub / "one.bin").write_bytes(b"x" * 1024)

    # Pre-scan the snapshot into the (unfrozen, cwd-relative) default path, so
    # reuse.snapshot_for reports a cache hit and no scan runs.  The default
    # path sits in a cwd-relative tmp/ folder: create it before the scan.
    (tmp_path / "tmp").mkdir()
    db = os.path.abspath(cli.default_db_path(str(root)))
    scan(str(root), db).close()

    seeded = []
    monkeypatch.setattr(app_module, "_seed_top_folders",
                        lambda folder, limit=500: seeded.append(folder) or [])
    # Exit as soon as the seed listing ran: that is the assertion's precondition.
    rc, _counts, _view = _direct_launch(
        qapp, monkeypatch, tmp_path, root, "cache-seed",
        exit_when=lambda v: seeded == [str(root)])
    assert rc == 19
    assert seeded == [str(root)], "the cached-snapshot startup must seed the top-level names"


# ---------------------------------------------------------------------- #
# Folder release on Home and root navigation                              #
# ---------------------------------------------------------------------- #


@pytest.mark.parametrize("key", [Qt.Key.Key_Backspace, Qt.Key.Key_Up, Qt.Key.Key_Escape])
def test_up_backspace_esc_at_a_folder_root_is_a_no_op(qapp, tmp_path, key):
    """At the root of a scanned tree (parent_id is None, live scan included)
    zoom-out stops: the opened root is the top, and nothing above it is
    reached by zooming.  Only the menu's Home entry or the Home key leaves to
    the start screen."""
    root = tmp_path / "scanme"
    (root / "Alpha").mkdir(parents=True)
    (root / "Alpha" / "a.bin").write_bytes(b"a" * 4096)

    view = RasterCloudView(None)
    view._frame_timer.stop()
    view.resize(1280, 720)
    view.enter_live_scan_view(str(root), prepare_shallow_scene(str(root), 1280, 720))
    assert view.parent_id is None and view.live_scan

    stop_scan = threading.Event()      # the running scan's stop event (must stay unset)
    returned = []

    def back_to_start():
        stop_scan.set()               # the app cancels the running scan this way
        returned.append(True)
        view.leave_folder()

    view._on_return_to_drives = back_to_start
    view.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, key,
                                 Qt.KeyboardModifier.NoModifier, ""))
    assert returned == [], "zoom-out at the root must not leave to the start screen"
    assert not stop_scan.is_set(), "the running scan keeps running"
    assert view.live_scan and view.parent_id is None
    # the Home key is the explicit way back: the hook fires and releases the folder
    view.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Home,
                                 Qt.KeyboardModifier.NoModifier, ""))
    assert returned == [True]
    assert stop_scan.is_set(), "the running scan's stop event must be signalled"
    assert view.live_scan is False
    view.close()


def test_right_click_on_empty_space_at_the_root_is_a_no_op(qapp, tmp_path):
    """Right-click on empty space zooms out; at the root of the scanned tree
    there is nothing above, so the hook is not called and the view keeps its
    live scene (the corner menu's Home entry is the explicit way back)."""
    root = tmp_path / "scanme"
    (root / "Alpha").mkdir(parents=True)
    (root / "Alpha" / "a.bin").write_bytes(b"a" * 4096)

    view = RasterCloudView(None)
    view._frame_timer.stop()
    view.resize(1280, 720)
    view.enter_live_scan_view(str(root), prepare_shallow_scene(str(root), 1280, 720))
    returned = []
    view._on_return_to_drives = lambda: returned.append(True) or view.leave_folder()

    view.mouse = (2.0, 2.0)           # the corner: no cloud is packed there
    view._mouse_dirty = True
    view._update_hover()
    assert view.hover_cloud == -1, "the probe point must be empty space"
    view.mousePressEvent(QMouseEvent(
        QEvent.Type.MouseButtonPress, QPointF(2.0, 2.0), QPointF(2.0, 2.0),
        Qt.RightButton, Qt.NoButton, Qt.KeyboardModifier.NoModifier))
    assert returned == [], "right-click at the root must not leave to the start screen"
    assert view.live_scan and view.parent_id is None
    view.close()


def test_leave_folder_releases_loader_connection_and_search(qapp, tmp_path):
    """Home from a scanned snapshot must stop the search worker (closing its
    SQLite handle), close and release the database connection and its loader
    thread, and clear the search/link cameras, the panel and the pending nav."""
    root = _make_source_root(tmp_path, files_per_folder=3)
    db = str(tmp_path / "snap.sqlite")
    scan(str(root), db).close()

    view = RasterCloudView(db)
    view._frame_timer.stop()
    view.resize(1280, 720)
    worker = view.search_worker
    assert worker is not None and worker.is_alive()
    con, loader = view.con, view.loader
    assert con is not None and loader is not None

    # Simulate active search camera, open search/panel, link camera, and pending nav.
    view.search_open = True
    view.search_text = "file"
    view.search_cam = (500.0, 500.0, 4.0)
    view.search_fly = (time.monotonic(), 0.35, (0.0, 0.0), (1.0, 0.0, 0.0), 2.0)
    view.search_pending = ("dummy", time.monotonic())
    view.__dict__["link_cam"] = (3.0, 100.0, 100.0)
    view.panel = {"cancel": False}
    view._scene_seq = 7
    view._pending_nav = ("zoomout",)

    view.leave_folder()
    worker.join(timeout=2.0)
    loader.join(timeout=2.0)

    assert view.search_worker is None
    assert not worker.is_alive(), "search worker thread and DB handle must be stopped"
    assert view.search_open is False and view.search_text == ""
    assert view.search_cam is None and view.search_fly is None and view.search_pending is None
    assert view.__dict__.get("link_cam") is None
    assert view.panel is None
    assert view._scene_seq == 0 and view._pending_nav is None
    assert view.con is None, "the database connection must be closed and released"
    assert view.loader is None and not loader.is_alive(), "the loader thread must be stopped"
    view._tick()      # the frame timer keeps running on the start screen: no loader access
    view.close()


def test_superseded_scan_cannot_poison_next_drive_progress(qapp, tmp_path, monkeypatch):
    """Switching from one folder back to the start screen and into a smaller
    folder must isolate the old scan thread so its late progress/phase/scanner
    pushes never stick onto the new scan."""
    large_root = _make_source_root(tmp_path / "large", files_per_folder=2)
    small_root = _make_source_root(tmp_path / "small", files_per_folder=1)
    monkeypatch.chdir(tmp_path)

    captured: dict = {}
    real_open_view = app_module.open_view

    def spy_open_view(db_path=None, prepared=None, *, raster=False, parent=None):
        v = real_open_view(db_path, prepared, raster=raster, parent=parent)
        captured["view"] = v
        return v

    monkeypatch.setattr(app_module, "open_view", spy_open_view)
    monkeypatch.setattr(app_module.everything, "select_scanner",
                        lambda _f: ("walk", "test"))

    first_started = threading.Event()
    release_first = threading.Event()
    clean_observed = threading.Event()
    second_saw_clean = []
    real_scan = app_module.scan
    call_num = 0

    def staged_scan(folder, path, **kwargs):
        nonlocal call_num
        call_num += 1
        if call_num == 1:
            first_started.set()
            # Wait until the user has switched to the second folder, then emit
            # huge late progress, phase, and queue updates from the dying scan.
            release_first.wait(timeout=5.0)
            kwargs["tree_progress"]({
                "entries": 999_999, "bytes": 999_000_000, "files": 999_999,
                "top": {"Ghost": 999_000_000}, "top_complete": False, "scan_done": False,
            })
            kwargs["progress_queue"].put({
                "entries": 999_999, "bytes": 999_000_000, "files": 999_999,
                "top": {"Ghost": 999_000_000}, "top_complete": False, "scan_done": False,
            })
            kwargs["phase_progress"]("insert", 0.95, None)
            raise app_module.ScanCancelled()
        # Second scan: push the small real counts, then hold the real scan
        # until the driver has observed the view's clean state.  Holding it
        # keeps the phase at "walk" for the capture, so the test waits on the
        # actual state (the small entries absorbed into the view) instead of
        # racing a 15 ms sample against the scan's sub-millisecond phases.
        release_first.set()
        kwargs["tree_progress"]({
            "entries": 5, "bytes": 1024, "files": 3,
            "top": {"Alpha": 1024}, "top_complete": True, "scan_done": False,
        })
        clean_observed.wait(timeout=10.0)
        return real_scan(folder, path, **kwargs)

    monkeypatch.setattr(app_module, "scan", staged_scan)

    stage = 0

    def driver():
        nonlocal stage
        v = captured.get("view")
        if v is None or not isValid(v):
            return
        if stage == 0 and v._on_open_folder is not None:
            stage = 1
            v._on_open_folder(str(large_root))
        elif stage == 1 and first_started.is_set():
            stage = 2
            v._on_return_to_drives()
            v._on_open_folder(str(small_root))
        elif stage == 2 and v.live_scan and v._startup_entries > 0:
            second_saw_clean.append((v._startup_entries, v._startup_phase_name, v._startup_phase_frac))
            clean_observed.set()
            timer.stop()
            qapp.exit(23)

    timer = QTimer(interval=15)
    timer.timeout.connect(driver)
    timer.start()
    try:
        rc = app_module.run_gui(
            None, None,
            instance_name=f"duplitree-test-switch-{os.getpid()}-{time.monotonic_ns()}",
        )
    finally:
        timer.stop()
        release_first.set()
        clean_observed.set()
        _join_scan_threads()

    assert rc == 23
    assert second_saw_clean, "expected the second scan to report live progress"
    entries, phase_name, phase_frac = second_saw_clean[0]
    assert entries < 1000, f"stale scan entries leaked into second scan: {entries}"
    assert phase_name == "walk" and phase_frac < 0.5


def test_ctrl_o_opens_folder_picker_and_ignores_extra_modifiers(qapp, monkeypatch):
    """Plain Ctrl+O opens the folder picker and forwards a chosen path to
    _on_open_folder; Ctrl+Shift+O and a cancelled picker do nothing."""
    view = RasterCloudView(None)
    view._frame_timer.stop()
    opened: list[str] = []
    view._on_open_folder = opened.append
    picks = iter(["D:/Projects", ""])
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda parent, title: next(picks))

    # Ctrl+Shift+O must not trigger the picker.
    view.keyPressEvent(QKeyEvent(
        QEvent.Type.KeyPress, Qt.Key.Key_O,
        Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier, ""))
    assert opened == []

    # Plain Ctrl+O triggers the picker and forwards the chosen path.
    view.keyPressEvent(QKeyEvent(
        QEvent.Type.KeyPress, Qt.Key.Key_O,
        Qt.KeyboardModifier.ControlModifier, ""))
    assert opened == ["D:/Projects"]

    # Cancelled picker ("") does not invoke _on_open_folder.
    view.keyPressEvent(QKeyEvent(
        QEvent.Type.KeyPress, Qt.Key.Key_O,
        Qt.KeyboardModifier.ControlModifier, ""))
    assert opened == ["D:/Projects"]
    view.close()


def test_home_releases_the_folder_on_the_start_screen(qapp, tmp_path, monkeypatch):
    """The app's Home hook (show_drives) releases the open folder: once the
    snapshot is attached the view holds a database connection and a loader
    thread, and after Home both must be None - nothing stays alive while the
    start screen is up."""
    root = _make_source_root(tmp_path, files_per_folder=1)
    monkeypatch.chdir(tmp_path)
    # The startup/handover animations read time.monotonic: a stepped clock
    # driven by the driver timer below advances them without real-time waits.
    clock = SteppedClock()
    monkeypatch.setattr(app_module.time, "monotonic", clock)

    captured: dict = {}
    real_open_view = app_module.open_view

    def spy_open_view(db_path=None, prepared=None, *, raster=False, parent=None):
        v = real_open_view(db_path, prepared, raster=raster, parent=parent)
        captured["view"] = v
        return v

    monkeypatch.setattr(app_module, "open_view", spy_open_view)

    released: list[bool] = []
    stage = 0

    def driver():
        nonlocal stage
        v = captured.get("view")
        if v is None or not isValid(v):
            return
        clock.step(RUN_STEP_S)
        if stage == 0 and v._on_open_folder is not None:
            stage = 1
            v._on_open_folder(str(root))
        elif stage == 1 and not v.live_scan and v.con is not None and v.loader is not None:
            stage = 2
            v._on_return_to_drives()      # the app's show_drives
            released.append(v.con is None and v.loader is None)
            timer.stop()
            qapp.exit(31)

    timer = QTimer(interval=15)
    timer.timeout.connect(driver)
    timer.start()
    try:
        rc = app_module.run_gui(
            None, None,
            instance_name=f"duplitree-test-home-{os.getpid()}-{time.monotonic_ns()}",
        )
    finally:
        timer.stop()
        _join_scan_threads()

    assert rc == 31
    assert released == [True], "show_drives must release con and loader"


def test_open_flag_skips_redundant_drive_enumeration(qapp, tmp_path, monkeypatch):
    """Launching with --open FOLDER starts straight into that folder without
    enumerating all mounted drives on the UI thread first."""
    from duplitree.ui import intro as intro_mod

    root = _make_source_root(tmp_path, files_per_folder=1)
    monkeypatch.chdir(tmp_path)
    drive_calls = []
    monkeypatch.setattr(intro_mod, "list_drives", lambda: drive_calls.append(True) or [])

    captured: dict = {}
    real_open_view = app_module.open_view

    def spy_open_view(db_path=None, prepared=None, *, raster=False, parent=None):
        v = real_open_view(db_path, prepared, raster=raster, parent=parent)
        captured["view"] = v
        return v

    monkeypatch.setattr(app_module, "open_view", spy_open_view)

    def poll():
        v = captured.get("view")
        if v is not None and isValid(v) and (v.live_scan or v.startup_phase is not None):
            timer.stop()
            qapp.exit(29)

    timer = QTimer(interval=15)
    timer.timeout.connect(poll)
    timer.start()
    try:
        rc = app_module.run_gui(
            None, None, folder_path=str(root),
            instance_name=f"duplitree-test-open-{os.getpid()}-{time.monotonic_ns()}",
        )
    finally:
        timer.stop()

    assert rc == 29
    assert drive_calls == []
    assert captured["view"]._on_return_to_drives is not None
