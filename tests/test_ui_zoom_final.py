"""Regression tests for the single-flight zoom-in (task 118a).

Covers:
* Scene landing during the flight (early, mid, late): one smooth retarget -
  the camera velocity stays continuous (no frame jump above 1.5x the
  no-retarget flight's own maximum, in log-scale and world-centre screen
  movement), and the flight ends exactly on the child scene's resting fit.
* Landing: every child cloud sits at its home from the first frame (no glide)
  and stays there.
* Late scene arrival (after ``ZOOM_S``): the flight rests on the provisional
  goal, the scene installs when it lands, and the remaining camera correction
  glides smoothly via the critically damped rest ease (zero snap, zero
  overshoot).
* Way back (generic zoom-out): the picture rests while the parent scene
  loads, then one reverse flight from the camera that maps the child fit into
  the parent onto the parent fit, the picture morph riding it - its per-frame
  jumps stay within the zoom-in flight's maximum and nothing moves after.
* Task 107b: the zoomed cloud's outer membrane dissolves during the zoom
  (mirrored on the way back) while its subfolder bubbles stay fully opaque and
  every other cloud's rows are untouched.
"""
from __future__ import annotations

import math
import os
import sqlite3
from contextlib import closing

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from duplitree.snapshot import ro_uri, scan
from duplitree.ui import clouds, gpu
from duplitree.ui.cloud_loader import Cloud, FolderScene, Group, layout_clouds, read_folder
from duplitree.ui.cloud_motion import CloudMotion
from duplitree.ui.clouds import CloudView, MAX_CLOUDS


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _synthetic_two_level_view(qapp, tmp_path, monkeypatch, t0: float = 1000.0):
    """Build a real two-level RasterCloudView with manual clock and stopped loader.

    Root contains folder ``parent_a`` (dominant, 85 % of bytes) and sibling ``other``.
    ``parent_a`` contains dominant subfolder ``big_sub`` (~83 % of ``parent_a``) and
    smaller ``small_sub`` (~17 %), matching the real-world geometry where ``_align``
    scales differently from fitting the parent membrane alone.
    """
    root = tmp_path / "tree"
    (root / "parent_a" / "big_sub").mkdir(parents=True)
    (root / "parent_a" / "small_sub").mkdir(parents=True)
    (root / "other").mkdir(parents=True)
    (root / "parent_a" / "big_sub" / "huge.bin").write_bytes(b"a" * 83_000)
    (root / "parent_a" / "small_sub" / "mid.bin").write_bytes(b"b" * 17_000)
    (root / "other" / "side.bin").write_bytes(b"c" * 25_000)
    db = str(tmp_path / "tree.sqlite")
    scan(str(root), db).close()

    clock = {"now": t0}
    monkeypatch.setattr(clouds.time, "monotonic", lambda: clock["now"])

    v = clouds.RasterCloudView(db)
    for timer in v.findChildren(QTimer):
        timer.stop()
    v.resize(1600, 900)
    v.loader.stop()
    v.loader.join(timeout=10)
    while not v.results.empty():
        v.results.get_nowait()

    with closing(sqlite3.connect(ro_uri(db), uri=True)) as con:
        root_id = con.execute("SELECT id FROM entries WHERE path = ''").fetchone()[0]
        pa_id = con.execute("SELECT id FROM entries WHERE path = 'parent_a'").fetchone()[0]
        big_id = con.execute("SELECT id FROM entries WHERE path = 'parent_a/big_sub'").fetchone()[0]
        small_id = con.execute("SELECT id FROM entries WHERE path = 'parent_a/small_sub'").fetchone()[0]

        root_scene = read_folder(con, root_id, "tree", MAX_CLOUDS)
        layout_clouds(root_scene.clouds, root_scene.row[4],
                      1600 - 2 * CloudView.MARGIN,
                      900 - CloudView.HEAD - CloudView.FOOT - CloudView.LABEL)

        # Populate subfolder bubbles inside parent_a with true area-to-bytes radii.
        pa_cloud = next(c for c in root_scene.clouds if c.id == pa_id)
        g_big = Group(big_id, "big_sub", "parent_a/big_sub", 83_000, 1)
        g_small = Group(small_id, "small_sub", "parent_a/small_sub", 17_000, 1)
        g_big.r = pa_cloud.r * math.sqrt(0.83 * 0.92)
        g_small.r = pa_cloud.r * math.sqrt(0.17 * 0.92)
        g_big.x, g_big.y = -g_small.r * 0.6, 0.0
        g_small.x, g_small.y = g_big.x + g_big.r + g_small.r, 0.0
        pa_cloud.groups = [g_big, g_small]
        pa_cloud.loaded = True

        child_scene = read_folder(con, pa_id, "tree", MAX_CLOUDS)
        layout_clouds(child_scene.clouds, child_scene.row[4],
                      1600 - 2 * CloudView.MARGIN,
                      900 - CloudView.HEAD - CloudView.FOOT - CloudView.LABEL,
                      lambda c: CloudMotion._bubble_of(pa_cloud, c))

    v._install_folder(root_scene)
    v.glow_t = t0
    v.sim_t = t0
    v._tick()
    return v, clock, root_scene, child_scene, root_id, pa_id, big_id


def _deliver_scene(v, scene: FolderScene) -> None:
    v.loader.scene_out.put((v._scene_seq, scene))


def _membrane_row(rows, path: str):
    """The one membrane row (cloud membrane or subfolder bubble) of a folder path."""
    seed = gpu.membrane_seed(path)
    hits = [r for r in rows if r[3] == gpu.MEMBRANE and abs(r[9] - seed) < 1e-4]
    assert len(hits) == 1, f"expected exactly one membrane row for {path}"
    return hits[0]


def _has_membrane_row(rows, path: str) -> bool:
    seed = gpu.membrane_seed(path)
    return any(r[3] == gpu.MEMBRANE and abs(r[9] - seed) < 1e-4 for r in rows)


def _flight_jump(v, clock, dt, land_u: float | None, child_scene=None):
    """Step one zoom-in flight frame by frame at 1/60 s.  When ``land_u`` is
    given, the child scene is delivered once the eased zoom progress reaches
    it (the one smooth retarget arms there).  Returns (max_dlog, max_dcenter,
    max_accel_log, max_accel_center, retarget_accel_log, retarget_accel_center,
    retargeted)."""
    t0 = clock["now"]
    prev = v._fit()
    wx, wy = v._world_center()
    max_dlog = max_dcenter = 0.0
    max_alog = max_ac = 0.0
    ret_alog = ret_ac = 0.0
    prev_dl = None
    prev_dxy = None
    retargeted = False
    retarget_step = None
    delivered = land_u is None
    step = 0
    while v.zoom is not None and clock["now"] - t0 < CloudView.ZOOM_S + 2 * dt:
        step += 1
        clock["now"] += dt
        if not delivered and v._zoom_u() >= land_u:
            _deliver_scene(v, child_scene)
            delivered = True
        was_retargeted = v._zoom_target is not None
        v._tick()
        if not was_retargeted and v._zoom_target is not None:
            retargeted = True
            retarget_step = step
        if v.zoom is None:
            break
        s, ox, oy = v._fit()
        ps, pox, poy = prev
        dl = math.log(s) - math.log(ps)
        dx = (ox + wx * s) - (pox + wx * ps)
        dy = (oy + wy * s) - (poy + wy * ps)
        dc = math.hypot(dx, dy)
        max_dlog = max(max_dlog, abs(dl))
        max_dcenter = max(max_dcenter, dc)
        if prev_dl is not None:
            alog = abs(dl - prev_dl)
            ac = math.hypot(dx - prev_dxy[0], dy - prev_dxy[1])
            max_alog = max(max_alog, alog)
            max_ac = max(max_ac, ac)
            if retarget_step is not None and step in (retarget_step, retarget_step + 1):
                ret_alog = max(ret_alog, alog)
                ret_ac = max(ret_ac, ac)
        prev_dl = dl
        prev_dxy = (dx, dy)
        prev = (s, ox, oy)
    return max_dlog, max_dcenter, max_alog, max_ac, ret_alog, ret_ac, retargeted


def _multi_sibling_retarget_view(qapp, tmp_path, monkeypatch, t0: float = 1000.0):
    """Build a 5-folder root where zooming into ``parent_a`` sweeps scale by ~3x
    (``goal0 != fit0``) AND retargeting onto ``parent_a``'s child scene shifts
    the goal non-trivially (``goal1 != goal0`` by > 10 % scale and > 50 px)."""
    root = tmp_path / "multi"
    (root / "parent_a" / "big_sub").mkdir(parents=True)
    (root / "parent_a" / "small_sub").mkdir(parents=True)
    for i in range(4):
        (root / f"sib{i}").mkdir(parents=True)
        (root / f"sib{i}" / "f.bin").write_bytes(b"x" * 250_000)
    (root / "parent_a" / "big_sub" / "huge.bin").write_bytes(b"a" * 83_000)
    (root / "parent_a" / "small_sub" / "mid.bin").write_bytes(b"b" * 17_000)
    db = str(tmp_path / "multi.sqlite")
    scan(str(root), db).close()

    clock = {"now": t0}
    monkeypatch.setattr(clouds.time, "monotonic", lambda: clock["now"])

    v = clouds.RasterCloudView(db)
    for timer in v.findChildren(QTimer):
        timer.stop()
    v.resize(1600, 900)
    v.loader.stop()
    v.loader.join(timeout=10)
    while not v.results.empty():
        v.results.get_nowait()

    with closing(sqlite3.connect(ro_uri(db), uri=True)) as con:
        root_id = con.execute("SELECT id FROM entries WHERE path = ''").fetchone()[0]
        pa_id = con.execute("SELECT id FROM entries WHERE path = 'parent_a'").fetchone()[0]
        big_id = con.execute("SELECT id FROM entries WHERE path = 'parent_a/big_sub'").fetchone()[0]
        small_id = con.execute("SELECT id FROM entries WHERE path = 'parent_a/small_sub'").fetchone()[0]

        root_scene = read_folder(con, root_id, "multi", MAX_CLOUDS)
        layout_clouds(root_scene.clouds, root_scene.row[4],
                      1600 - 2 * CloudView.MARGIN,
                      900 - CloudView.HEAD - CloudView.FOOT - CloudView.LABEL)
        pa_cloud = next(c for c in root_scene.clouds if c.id == pa_id)
        g_big = Group(big_id, "big_sub", "parent_a/big_sub", 83_000, 1)
        g_small = Group(small_id, "small_sub", "parent_a/small_sub", 17_000, 1)
        g_big.r = pa_cloud.r * math.sqrt(0.83 * 0.92)
        g_small.r = pa_cloud.r * math.sqrt(0.17 * 0.92)
        g_big.x, g_big.y = -g_small.r * 0.6, 0.0
        g_small.x, g_small.y = g_big.x + g_big.r + g_small.r, 0.0
        pa_cloud.groups = [g_big, g_small]
        pa_cloud.loaded = True

        child_scene = read_folder(con, pa_id, "multi", MAX_CLOUDS)
        layout_clouds(child_scene.clouds, child_scene.row[4],
                      1600 - 2 * CloudView.MARGIN,
                      900 - CloudView.HEAD - CloudView.FOOT - CloudView.LABEL,
                      lambda c: CloudMotion._bubble_of(pa_cloud, c))

    v._install_folder(root_scene)
    v.glow_t = t0
    v.sim_t = t0
    v._tick()
    return v, clock, root_scene, child_scene, pa_id


@pytest.mark.parametrize("land_u", [0.2, 0.5, 0.8])
def test_retarget_flight_has_no_worse_camera_jump_than_plain(qapp, tmp_path, monkeypatch, land_u):
    """(a) Camera continuity through the one smooth retarget: sampling _fit()
    every 1/60 s on a non-degenerate retarget (goal1 != goal0), the retargeted
    flight must stay within 1.5x the no-retarget flight's maximum frame jump
    AND have no velocity kink at the retarget frame (the old kinked retarget
    jumps 3.4x-9.2x base acceleration here)."""
    v, clock, _root_scene, child_scene, pa_id = _multi_sibling_retarget_view(
        qapp, tmp_path, monkeypatch
    )
    try:
        pa_cloud = next(c for c in v.clouds if c.id == pa_id)
        focus = (pa_cloud.hx, pa_cloud.hy, pa_cloud.r)
        goal0 = v._focus_goal(focus)
        goal1 = v._zoom_goal(pa_cloud, pa_id, focus, child_scene.clouds)
        # Guard against a vacuous retarget: goal0 and goal1 must genuinely differ.
        assert abs(math.log(goal1[0] / goal0[0])) > 0.05

        v.navigate(pa_id)
        base_dlog, base_dcenter, base_alog, base_ac, _, _, base_retarget = _flight_jump(
            v, clock, 1.0 / 60.0, None
        )
        assert not base_retarget
        assert base_dlog > 0.0 and base_dcenter > 0.0
        # The baseline flight ended with its scene never arriving: drop the
        # waiting navigation so a fresh flight can start on the same view.
        v.zoom = None
        v._pending_nav = None
        v._zoom_target = None
        clock["now"] += 10.0
        v.navigate(pa_id)
        dlog, dcenter, _alog, _ac, ret_alog, ret_ac, retargeted = _flight_jump(
            v, clock, 1.0 / 60.0, land_u, child_scene
        )
        assert retargeted              # every landing u below 0.85 retargets
        assert dlog <= 1.5 * base_dlog, f"log-scale jump {dlog:.5f} > 1.5x {base_dlog:.5f}"
        assert dcenter <= 1.5 * base_dcenter, f"centre jump {dcenter:.3f} > 1.5x {base_dcenter:.3f}"
        assert ret_alog <= 1.5 * base_alog, f"retarget log-scale kink {ret_alog:.5f} > 1.5x {base_alog:.5f}"
        assert ret_ac <= 1.5 * base_ac, f"retarget centre kink {ret_ac:.3f} > 1.5x {base_ac:.3f}"
    finally:
        v.close()


def test_children_sit_at_home_from_the_first_frame(qapp, tmp_path, monkeypatch):
    """(b) After the landing the whole child scene is installed at rest: every
    child cloud is exactly at its home with zero velocity on the first frame
    and stays there (no glide, no per-cloud motion)."""
    v, clock, _root_scene, child_scene, _root_id, pa_id, _big_id = _synthetic_two_level_view(
        qapp, tmp_path, monkeypatch
    )
    try:
        dt = 1.0 / 60.0
        t0 = clock["now"]
        v.navigate(pa_id)
        # Deliver early so the flight lands on the child's resting fit.
        while v._zoom_u() < 0.2:
            clock["now"] += dt
        _deliver_scene(v, child_scene)
        landed_at = None
        frames_after_landing = 0
        while landed_at is None or frames_after_landing < 90:
            clock["now"] += dt
            v._tick()
            if v.zoom is None and v.folder_id == pa_id and landed_at is None:
                landed_at = clock["now"]
            if landed_at is not None:
                for k in v.clouds:
                    assert (k.x, k.y) == (k.hx, k.hy), \
                        f"child {k.name} glides after landing: {(k.x, k.y)} != {(k.hx, k.hy)}"
                    assert k.vx == 0.0 and k.vy == 0.0
                frames_after_landing += 1
        assert landed_at is not None
        assert landed_at - t0 < CloudView.ZOOM_S + 0.1
    finally:
        v.close()


@pytest.mark.parametrize("land_u", [0.2, 0.5, 0.8])
def test_flight_end_camera_equals_child_fit(qapp, tmp_path, monkeypatch, land_u):
    """(c) When the scene lands before u = 0.85, the flight ends exactly on the
    child scene's resting fit: the seeded resting camera is the child's
    ``_fit_all()`` and never corrects afterwards."""
    v, clock, _root_scene, child_scene, _root_id, pa_id, _big_id = _synthetic_two_level_view(
        qapp, tmp_path, monkeypatch
    )
    try:
        dt = 1.0 / 60.0
        v.navigate(pa_id)
        while v._zoom_u() < land_u:
            clock["now"] += dt
        _deliver_scene(v, child_scene)
        while v.zoom is not None:
            clock["now"] += dt
            v._tick()
        assert v.folder_id == pa_id
        fit_child = v._fit_all()
        cam = v._fit()
        assert abs(cam[0] - fit_child[0]) <= 1e-4 * fit_child[0]
        assert abs(cam[1] - fit_child[1]) <= 0.5
        assert abs(cam[2] - fit_child[2]) <= 0.5
        # No second camera motion afterwards: the camera holds the child fit.
        for _ in range(30):
            clock["now"] += dt
            v._tick()
        assert v._fit() == fit_child
    finally:
        v.close()


def test_late_scene_arrival_eases_smoothly_without_snap(qapp, tmp_path, monkeypatch):
    """If the child scene arrives only after ZOOM_S, the zoom ends at rest on
    the provisional target and the remaining correction eases smoothly via the
    critically damped rest ease (zero snap, zero overshoot)."""
    v, clock, _root_scene, child_scene, _root_id, pa_id, _big_id = _synthetic_two_level_view(
        qapp, tmp_path, monkeypatch
    )
    try:
        t0 = clock["now"]
        v.navigate(pa_id)
        # Zoom runs to completion while the loader has not delivered yet.
        clock["now"] = t0 + CloudView.ZOOM_S + 0.01
        v._tick()
        assert v.zoom is not None and v._pending_nav is not None
        cam_wait = v._fit()
        # Camera rests still while waiting for the late scene.
        clock["now"] += 0.2
        v._tick()
        assert v._fit() == cam_wait

        # Scene finally arrives late.
        _deliver_scene(v, child_scene)
        v._tick()
        assert v.folder_id == pa_id and v.zoom is None
        fit_target = v._fit_all()
        cam_switch = v._fit()
        # The landing seeded the resting camera at the switch transform (the
        # provisional goal the flight rested on), which differs from the child
        # fit: the rest ease corrects it.
        start_s = v._rest_cam[0]
        assert abs(start_s - fit_target[0]) / fit_target[0] > 0.03
        assert abs(cam_switch[0] - start_s) < 1e-6

        # Smooth, monotonic critically damped glide to exact fit_target (zero overshoot).
        prev_s = cam_switch[0]
        direction = 1 if fit_target[0] > prev_s else -1
        dt = 1.0 / 60.0
        for _ in range(90):
            clock["now"] += dt
            v._tick()
            cur_s = v._fit()[0]
            assert (cur_s - prev_s) * direction >= -1e-9
            assert (fit_target[0] - cur_s) * direction >= -1e-9
            prev_s = cur_s
        assert v._fit() == fit_target
    finally:
        v.close()


def test_way_back_reverse_flight_from_the_mapped_child_camera(qapp, tmp_path, monkeypatch):
    """The way back is the generic zoom-out: navigate grabs the picture while
    the camera rests and waits for the parent scene - nothing moves while it
    loads.  When the scene lands one reverse flight starts from the camera
    that maps the child fit into the parent (``inside``) and ends on the
    parent's ``_fit_all()``; its per-frame log-scale / centre jumps stay within
    the zoom-in flight's own maximum (same 1/60 s sampling), and no camera
    correction follows the flight."""
    v, clock, root_scene, child_scene, root_id, pa_id, _big_id = _synthetic_two_level_view(
        qapp, tmp_path, monkeypatch
    )
    try:
        dt = 1.0 / 60.0
        wx, wy = v._world_center()

        # Zoom in, the child scene landing mid-flight (the one smooth retarget);
        # the flight's own per-frame jumps are the budget for the way back.
        v.navigate(pa_id)
        dlog_in, dcenter_in, *_rest, retargeted = _flight_jump(v, clock, dt, 0.5, child_scene)
        assert retargeted
        assert dlog_in > 0.0 and dcenter_in > 0.0
        assert v.folder_id == pa_id and v.zoom is None

        # The landing picture waits for the child's first delivery; with the
        # loader stopped the safety cap starts the fade, MORPH_S later it is
        # over: the child scene rests at its fit.
        clock["now"] += CloudView.MORPH_WAIT_MAX_S + 0.01
        v._tick()
        clock["now"] += CloudView.MORPH_S + 0.01
        v._tick()
        assert v.morph is None
        fit_child = v._fit()
        kids = list(v.clouds)

        # Way back: the navigation waits for the parent scene; while it loads
        # nothing moves - the child scene rests as is.
        v.go_back()
        assert v.zoom is None and v.morph is None
        assert v._pending_nav is not None and v._pending_nav[0] == "zoomout"
        cam_wait = v._fit()
        for _ in range(30):
            clock["now"] += dt
            v._tick()
            assert v._fit() == cam_wait
            for k in v.clouds:
                assert (k.x, k.y) == (k.hx, k.hy)

        # The parent scene lands under the static camera: the reverse flight
        # starts from the camera that maps the child fit into the parent.
        _deliver_scene(v, root_scene)
        v._tick()
        assert v.folder_id == root_id and v.zoom is not None and v.zoom[2] == -1
        inside = v.zoom[3]
        rev_start = v._fit()
        assert abs(rev_start[0] - inside[0]) <= 1e-9 * inside[0]
        assert abs(rev_start[1] - inside[1]) < 1e-3
        assert abs(rev_start[2] - inside[2]) < 1e-3
        a, bx, by = CloudMotion._align(next(c for c in v.clouds if c.id == pa_id), kids)
        mapped = (fit_child[0] / a, fit_child[1] - fit_child[0] * bx / a,
                  fit_child[2] - fit_child[0] * by / a)
        assert abs(inside[0] - mapped[0]) <= 1e-6 * mapped[0]
        assert abs(inside[1] - mapped[1]) < 0.5
        assert abs(inside[2] - mapped[2]) < 0.5
        assert v.morph is not None               # the picture morph rides the flight

        # The reverse flight frame by frame at the 118a sampling.
        t_rev = clock["now"]
        prev = rev_start
        max_dlog = max_dcenter = 0.0
        while v.zoom is not None and clock["now"] - t_rev < CloudView.ZOOM_S + 2 * dt:
            clock["now"] += dt
            v._tick()
            if v.zoom is None:
                break
            s, ox, oy = v._fit()
            ps, pox, poy = prev
            max_dlog = max(max_dlog, abs(math.log(s) - math.log(ps)))
            max_dcenter = max(max_dcenter, math.hypot(ox + wx * s - (pox + wx * ps),
                                                      oy + wy * s - (poy + wy * ps)))
            prev = (s, ox, oy)
        assert max_dlog <= dlog_in, f"reverse log-scale jump {max_dlog:.5f} > zoom-in {dlog_in:.5f}"
        assert max_dcenter <= dcenter_in, f"reverse centre jump {max_dcenter:.3f} > zoom-in {dcenter_in:.3f}"

        # Ends on the parent's fit and nothing moves afterwards.
        assert v.zoom is None
        fit_root = v._fit_all()
        assert v._fit() == fit_root
        for _ in range(30):
            clock["now"] += dt
            v._tick()
        assert v._fit() == fit_root
    finally:
        v.close()


# --------------------------------------------------------------------------- #
# Task 107b: the zoomed cloud's outer membrane dissolves during the zoom       #
# --------------------------------------------------------------------------- #


def test_zoom_membrane_row_dissolves_while_bubbles_stay(qapp, tmp_path, monkeypatch):
    """The zoomed cloud's membrane row follows k = 1 - smoothstep((u - 0.45) / 0.5):
    unchanged at u = 0.3, strictly between at u = 0.7, absent at u = 0.97 - while
    its subfolder bubble rows are present with unchanged alpha at all three."""
    v, clock, _root_scene, _child_scene, _root_id, pa_id, _big_id = _synthetic_two_level_view(
        qapp, tmp_path, monkeypatch
    )
    try:
        pa_cloud = next(c for c in v.clouds if c.id == pa_id)
        ci = v.clouds.index(pa_cloud)
        cam = v._fit()
        base = v._backdrop_rows(*cam)
        base_mem = _membrane_row(base, pa_cloud.path)
        group_alphas = {g.path: _membrane_row(base, g.path)[7] for g in pa_cloud.groups}

        t0 = clock["now"]
        v.zoom = (t0, ci, 1, None, pa_id, None)

        # u = 0.30: before the fade onset - the membrane row is unchanged, the
        # bubble rows keep their alpha.
        clock["now"] = t0 + 0.39 * CloudView.ZOOM_S
        rows = v._backdrop_rows(*cam)
        assert 0.25 < v._zoom_u() < 0.35
        assert _membrane_row(rows, pa_cloud.path)[7] == base_mem[7]
        for g in pa_cloud.groups:
            assert _membrane_row(rows, g.path)[7] == group_alphas[g.path]

        # u = 0.70: mid-fade - the row alpha is strictly between 0 and the base
        # and matches the formula at the actual u.
        clock["now"] = t0 + 0.61 * CloudView.ZOOM_S
        rows = v._backdrop_rows(*cam)
        u = v._zoom_u()
        assert 0.65 < u < 0.75
        alpha = _membrane_row(rows, pa_cloud.path)[7]
        assert 0.01 < alpha < base_mem[7]
        k = 1.0 - CloudMotion._smooth(min(1.0, max(0.0, (u - 0.45) / 0.5)))
        assert abs(alpha - base_mem[7] * k) < 1e-6
        for g in pa_cloud.groups:
            assert _membrane_row(rows, g.path)[7] == group_alphas[g.path]

        # u = 0.97: past the fade end - the membrane row is gone entirely, the
        # bubble rows are still there with their unchanged alpha.
        clock["now"] = t0 + 0.845 * CloudView.ZOOM_S
        rows = v._backdrop_rows(*cam)
        assert v._zoom_u() > 0.95
        assert not _has_membrane_row(rows, pa_cloud.path)
        for g in pa_cloud.groups:
            assert _membrane_row(rows, g.path)[7] == group_alphas[g.path]
    finally:
        v.close()


def test_zoom_membrane_fade_leaves_other_clouds_untouched(qapp, tmp_path, monkeypatch):
    """Every row that is not the zoomed cloud's membrane is identical with and
    without the zoom factor (same geometry, same alpha, same order)."""
    v, clock, _root_scene, _child_scene, _root_id, pa_id, _big_id = _synthetic_two_level_view(
        qapp, tmp_path, monkeypatch
    )
    try:
        pa_cloud = next(c for c in v.clouds if c.id == pa_id)
        ci = v.clouds.index(pa_cloud)
        cam = v._fit()
        base = v._backdrop_rows(*cam)
        seed = gpu.membrane_seed(pa_cloud.path)

        def others(rows):
            return [tuple(r) for r in rows
                    if not (r[3] == gpu.MEMBRANE and abs(r[9] - seed) < 1e-4)]

        t0 = clock["now"]
        v.zoom = (t0, ci, 1, None, pa_id, None)
        clock["now"] = t0 + 0.61 * CloudView.ZOOM_S      # mid-fade: k between 0 and 1
        assert 0.01 < v._zoom_membrane_k() < 0.99
        assert others(v._backdrop_rows(*cam)) == others(base)
    finally:
        v.close()


def test_zoom_out_membrane_mirror(qapp, tmp_path, monkeypatch):
    """The way-back zoom retraces the fade: the membrane row is absent at the
    start of the zoom-out (u = 1), between mid-way (u = 0.7) and back at full
    alpha at the end (u = 0)."""
    v, clock, _root_scene, _child_scene, root_id, pa_id, _big_id = _synthetic_two_level_view(
        qapp, tmp_path, monkeypatch
    )
    try:
        pa_cloud = next(c for c in v.clouds if c.id == pa_id)
        ci = v.clouds.index(pa_cloud)
        cam = v._fit()
        base_mem = _membrane_row(v._backdrop_rows(*cam), pa_cloud.path)

        t0 = clock["now"]
        v.zoom = (t0, ci, -1, (1.0, 0.0, 0.0), root_id, None)
        # Start of the zoom-out: u = 1 - the membrane row is absent.
        assert v._zoom_u() == 1.0
        assert not _has_membrane_row(v._backdrop_rows(*cam), pa_cloud.path)
        # Mirrors the zoom-in mid-fade: u = 0.7 -> the row is strictly between.
        clock["now"] = t0 + 0.39 * CloudView.ZOOM_S
        rows = v._backdrop_rows(*cam)
        assert 0.65 < v._zoom_u() < 0.75
        alpha = _membrane_row(rows, pa_cloud.path)[7]
        assert 0.01 < alpha < base_mem[7]
        # End of the zoom-out: u = 0 - the membrane row is back, unchanged.
        clock["now"] = t0 + CloudView.ZOOM_S
        rows = v._backdrop_rows(*cam)
        assert v._zoom_u() == 0.0
        assert _membrane_row(rows, pa_cloud.path)[7] == base_mem[7]
    finally:
        v.close()


def test_no_retarget_at_or_after_085_uses_rest_ease(qapp, tmp_path, monkeypatch):
    """A scene landing at u >= 0.85 must not retarget the flight; it finishes on
    the provisional goal and the resting ease performs the one correction."""
    v, clock, _root_scene, child_scene, _root_id, pa_id, _big_id = _synthetic_two_level_view(
        qapp, tmp_path, monkeypatch
    )
    try:
        dt = 1.0 / 60.0
        v.navigate(pa_id)
        while v._zoom_u() < 0.88:
            clock["now"] += dt
        _deliver_scene(v, child_scene)
        v._tick()
        assert v._zoom_target is None, "u >= 0.85 must not arm a retarget"
        while v.zoom is not None:
            clock["now"] += dt
            v._tick()
        assert v.folder_id == pa_id
        fit_child = v._fit_all()
        assert abs(v._fit()[0] - fit_child[0]) / fit_child[0] > 0.03
        for _ in range(90):
            clock["now"] += dt
            v._tick()
        assert v._fit() == fit_child
    finally:
        v.close()


def test_resize_mid_retarget_flight_drops_target_and_lands(qapp, tmp_path, monkeypatch):
    """Resizing during a retargeted flight drops the stale-size retarget cleanly
    and lands on the new viewport's child fit."""
    v, clock, _root_scene, child_scene, _root_id, pa_id, _big_id = _synthetic_two_level_view(
        qapp, tmp_path, monkeypatch
    )
    try:
        dt = 1.0 / 60.0
        v.navigate(pa_id)
        while v._zoom_u() < 0.3:
            clock["now"] += dt
        _deliver_scene(v, child_scene)
        v._tick()
        assert v._zoom_target is not None
        v.resize(1200, 700)
        v._fit()
        assert v._zoom_target is None
        while v.zoom is not None:
            clock["now"] += dt
            v._tick()
        assert v.folder_id == pa_id
        for _ in range(90):
            clock["now"] += dt
            v._tick()
        assert v._fit() == v._fit_all()
    finally:
        v.close()


def test_pending_zoomout_blocks_concurrent_nav_and_failure_restores_history(qapp, tmp_path, monkeypatch):
    """While a zoom-out waits for its parent scene (_pending_nav active), concurrent
    navigate/go_back/go_forward calls are blocked; a scene failure unwinds it and
    restores the saved history stacks."""
    v, clock, _root_scene, child_scene, root_id, pa_id, big_id = _synthetic_two_level_view(
        qapp, tmp_path, monkeypatch
    )
    try:
        dt = 1.0 / 60.0
        v.navigate(pa_id)
        _deliver_scene(v, child_scene)
        while v.zoom is not None:
            clock["now"] += dt
            v._tick()
        clock["now"] += CloudView.MORPH_WAIT_MAX_S + CloudView.MORPH_S + 0.1
        v._tick()
        assert v.folder_id == pa_id and v.back_stack == [root_id] and v.fwd_stack == []

        v.go_back()
        assert v._pending_nav is not None and v._pending_nav[0] == "zoomout"
        assert v.zoom is None
        seq0 = v._scene_seq

        # Concurrent navigation attempts must be ignored while the zoom-out waits.
        v.go_back()
        v.go_forward()
        v.navigate(big_id)
        assert v.zoom is None
        assert v._scene_seq == seq0
        assert v.back_stack == [] and v.fwd_stack == [pa_id]

        # A scene failure unwinds the pending zoom-out and restores history.
        v.loader.scene_out.put((seq0, RuntimeError("db error")))
        v._tick()
        assert v._pending_nav is None and v.zoom is None
        assert v.back_stack == [root_id] and v.fwd_stack == []
    finally:
        v.close()


def test_group_labels_still_fade_with_arrival(qapp, tmp_path, monkeypatch):
    """Deleting self.bubbled must not disable group-label arrival fade-in."""
    from PySide6.QtGui import QImage, QPainter

    v, clock, _root_scene, _child_scene, _root_id, pa_id, _big_id = _synthetic_two_level_view(
        qapp, tmp_path, monkeypatch
    )
    try:
        assert not hasattr(v, "bubbled")
        pa = next(c for c in v.clouds if c.id == pa_id)
        pa.groups[0].name = "BigSub"
        pa.loaded_t = clock["now"]
        v.show_subfolders = True
        s, ox, oy = v._fit()
        img = QImage(1600, 900, QImage.Format_ARGB32_Premultiplied)
        img.fill(0)
        drawn = []
        orig_blit = v._blit_glyph
        monkeypatch.setattr(v, "_blit_glyph", lambda qp, pt, g: (drawn.append(qp.opacity()), orig_blit(qp, pt, g)))
        qp = QPainter(img)
        try:
            v._paint_group_labels(qp, s, ox, oy)
            assert drawn == [], "at loaded_t == now (_arrival == 0) group labels must stay hidden"
            clock["now"] += CloudView.FILES_IN_S
            v._paint_group_labels(qp, s, ox, oy)
            assert drawn, "after FILES_IN_S group labels must fade in"
        finally:
            qp.end()
    finally:
        v.close()
