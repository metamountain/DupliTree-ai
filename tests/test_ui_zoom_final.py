"""Tests for the push-aside + loose organic ring zoom mechanic (task 129).

Covers:
* Go-in starts sibling push-aside & membrane dissolve immediately on click (no
  UI-thread SQL/blocking); only the opened bubble's membrane dissolves while
  siblings remain fully opaque (`alpha == 1.0`).
* When the child scene lands from the loader, contents pour out of the clicked
  bubble, softly pushing siblings aside into a loose, organic ring band
  preserving cyclic angular order with non-uniform angular spacing and radial
  jitter, zero overlaps, nothing off-screen or behind chrome, settling in ~1.5 s.
* Ring siblings are hoverable (tooltip/info/glow) and clickable: clicking a ring
  sibling switches in place, coalescing the previously opened folder into its
  ring slot while the newly clicked sibling's contents pour out.
* Go-out reverses the motion: active children gather into the restoring parent
  bubble while ring siblings return smoothly to their exact parent layout spots.
* Deeper descent (depth 0 -> 1 -> 2 -> 1 -> 0) retires ancestor rings in place
  on-screen and restores them on going back.
* Mid-flight interrupts reclaim live physics bodies by identity with 0.0 px
  position jump and 0.0 px/s velocity jump (never a snap).
* Scene load failure unwinds cleanly, restoring history stacks and scene.
* Resize while in the loose ring recomputes stage and ring targets with zero
  overlaps and nothing off-screen.
* Area-based mass increases with radius, and fixed-timestep accumulator drives
  continuous integration.
"""
from __future__ import annotations

import math
import os
import sqlite3
from contextlib import closing

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, QPointF, Qt, QTimer
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from duplitree.snapshot import ro_uri, scan
from duplitree.ui import cloud_motion, clouds, gpu
from duplitree.ui.cloud_layout import (
    RING_EDGE_PAD,
    RING_MOAT_GAP,
    compute_ring_targets,
    compute_stage_box,
)
from duplitree.ui.cloud_loader import FolderScene, Group, layout_clouds, read_folder
from duplitree.ui.cloud_motion import CloudMotion, compute_mass
from duplitree.ui.clouds import CloudView, MAX_CLOUDS


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _build_multi_level_view(qapp, tmp_path, monkeypatch, t0: float = 1000.0):
    """Build a 3-level RasterCloudView (root -> 7 folders -> subfolders -> leaf)
    with manual clock and stopped loader so scene handoffs are deterministic."""
    root = tmp_path / "tree"
    # Root has 7 siblings of varied sizes so the loose ring is rich & non-trivial.
    for name, sz in (
        ("alpha", 120_000),
        ("beta", 95_000),
        ("gamma", 70_000),
        ("delta", 55_000),
        ("epsilon", 40_000),
        ("zeta", 30_000),
        ("eta", 20_000),
    ):
        (root / name).mkdir(parents=True)
        (root / name / "base.bin").write_bytes(b"x" * (sz // 4))

    # Give alpha 4 subfolders (one with 2 grandchildren for depth-2 tests).
    for sub, sz in (("a1", 50_000), ("a2", 35_000), ("a3", 20_000), ("a4", 15_000)):
        (root / "alpha" / sub).mkdir(parents=True)
        (root / "alpha" / sub / "f.bin").write_bytes(b"a" * sz)
    (root / "alpha" / "a1" / "deep1").mkdir(parents=True)
    (root / "alpha" / "a1" / "deep2").mkdir(parents=True)
    (root / "alpha" / "a1" / "deep1" / "d1.bin").write_bytes(b"d" * 30_000)
    (root / "alpha" / "a1" / "deep2" / "d2.bin").write_bytes(b"d" * 20_000)

    # Give beta 3 subfolders for ring-sibling click tests.
    for sub, sz in (("b1", 45_000), ("b2", 30_000), ("b3", 20_000)):
        (root / "beta" / sub).mkdir(parents=True)
        (root / "beta" / sub / "f.bin").write_bytes(b"b" * sz)

    db = str(tmp_path / "tree.sqlite")
    scan(str(root), db).close()

    clock = {"now": t0}
    monkeypatch.setattr(clouds.time, "monotonic", lambda: clock["now"])

    v = clouds.RasterCloudView(db)
    for timer in v.findChildren(QTimer):
        timer.stop()
    v.resize(1440, 900)
    v.loader.stop()
    v.loader.join(timeout=10)
    while not v.results.empty():
        v.results.get_nowait()

    ids: dict[str, int] = {}
    scenes: dict[int, FolderScene] = {}
    with closing(sqlite3.connect(ro_uri(db), uri=True)) as con:
        for path in ("", "alpha", "beta", "gamma", "alpha/a1"):
            fid = con.execute("SELECT id FROM entries WHERE path = ?", (path,)).fetchone()[0]
            ids[path] = fid
            sc = read_folder(con, fid, "tree", MAX_CLOUDS)
            layout_clouds(
                sc.clouds, sc.row[4],
                1440 - 2 * CloudView.MARGIN,
                900 - CloudView.HEAD - CloudView.FOOT - CloudView.LABEL,
            )
            scenes[fid] = sc

    # Populate preview groups inside alpha so pour-out can seed from real interior bubbles
    root_sc = scenes[ids[""]]
    alpha_cloud = next(c for c in root_sc.clouds if c.id == ids["alpha"])
    alpha_cloud.groups = [
        Group(ids["alpha/a1"], "a1", "alpha/a1", 50_000, 3,
              x=-alpha_cloud.r * 0.25, y=0.0, r=alpha_cloud.r * 0.45)
    ]
    alpha_cloud.loaded = True

    v._install_folder(root_sc)
    v.glow_t = t0
    v.sim_t = t0
    v._tick()
    return v, clock, ids, scenes


def _deliver_scene(v, scene: FolderScene) -> None:
    v.loader.scene_out.put((v._scene_seq, scene))


def _step_to_rest(v, clock, dt: float = 1.0 / 60.0, max_s: float = 3.5) -> float:
    """Pump ticks at 60 Hz until the push-aside simulation settles; return elapsed seconds."""
    t0 = clock["now"]
    while clock["now"] - t0 < max_s:
        clock["now"] += dt
        v._tick()
        if not v._nav_busy():
            return clock["now"] - t0
    return clock["now"] - t0


def _check_no_overlaps_and_on_screen(v, *, tol: float = 0.5) -> None:
    """Assert every active and ring bubble is strictly inside viewport chrome and non-overlapping."""
    s, ox, oy = v._fit()
    w, h = v.width(), v.height()
    top_min = v.HEAD
    bot_max = h - v.FOOT

    active_pts = [(ox + c.x * s, oy + c.y * s, c.r * s, c.name) for c in v.clouds]
    ring_pts = [(ox + rc.x * s, oy + rc.y * s, rc.r * s, rc.name) for rc in v._ring_clouds]

    for x, y, r, name in active_pts + ring_pts:
        assert x - r >= -tol and x + r <= w + tol, f"{name} off-screen horizontally: x={x:.1f} r={r:.1f} w={w}"
        assert y - r >= top_min - tol and y + r <= bot_max + tol, (
            f"{name} outside chrome vertical bounds: y={y:.1f} r={r:.1f} [{top_min}, {bot_max}]"
        )

    # Ring vs ring non-overlap
    for i in range(len(ring_pts)):
        ax, ay, ar, an = ring_pts[i]
        for j in range(i + 1, len(ring_pts)):
            bx, by, br, bn = ring_pts[j]
            d = math.hypot(bx - ax, by - ay)
            assert d >= ar + br - tol, f"ring overlap {an}/{bn}: d={d:.2f} < {ar + br:.2f}"

    # Active vs ring non-overlap (must keep moat clearance)
    for ax, ay, ar, an in active_pts:
        for rx, ry, rr, rn in ring_pts:
            d = math.hypot(rx - ax, ry - ay)
            assert d >= ar + rr - tol, f"active/ring overlap {an}/{rn}: d={d:.2f} < {ar + rr:.2f}"


def _cyclic_order(points: list[tuple[str, float, float]], cx: float, cy: float) -> list[str]:
    ordered = sorted(points, key=lambda p: math.atan2(p[2] - cy, p[1] - cx))
    return [p[0] for p in ordered]


def _is_cyclic_rotation(a: list[str], b: list[str]) -> bool:
    if len(a) != len(b):
        return False
    if not a:
        return True
    doubled = a + a
    for i in range(len(a)):
        if doubled[i:i + len(a)] == b:
            return True
    return False


def test_old_zoom_code_is_deleted(qapp, tmp_path, monkeypatch):
    """Hard constraint 2: old zoom/morph/retarget/arrive/fly code and attributes are gone."""
    v, _clock, _ids, _scenes = _build_multi_level_view(qapp, tmp_path, monkeypatch)
    try:
        for removed in (
            "zoom", "morph", "_zoom_target", "_pending_nav", "scene_only",
            "_fly_target", "_zoomout_after", "_focus_goal", "_zoom_goal",
            "_retarget_zoom", "_zoom_u", "_scene_picture", "_arrive_in",
            "_arrive_settle", "_zoom_membrane_k", "_blend", "_align", "_into_circle",
            "ZOOM_S", "MORPH_S", "MORPH_WAIT_FIRST", "MORPH_WAIT_MAX_S",
        ):
            assert not hasattr(v, removed), f"legacy zoom symbol {removed!r} must be deleted"
    finally:
        v.close()


def test_go_in_starts_push_immediately_and_settles_in_organic_loose_ring(qapp, tmp_path, monkeypatch):
    """Going into a folder starts sibling push + opened-membrane dissolve at once
    before child data arrives; once child data arrives, contents pour out,
    siblings shrink and settle in a loose organic ring (cyclic order kept,
    non-uniform spacing, fully opaque, 0 overlaps, on-screen, settles ~1.5 s)."""
    v, clock, ids, scenes = _build_multi_level_view(qapp, tmp_path, monkeypatch)
    try:
        s0, ox0, oy0 = v._fit()
        alpha0 = next(c for c in v.clouds if c.id == ids["alpha"])
        click_x, click_y = ox0 + alpha0.hx * s0, oy0 + alpha0.hy * s0
        parent_sib_pts = [
            (c.name, ox0 + c.hx * s0, oy0 + c.hy * s0, c.r * s0)
            for c in v.clouds if c.id != ids["alpha"]
        ]
        expected_cycle = _cyclic_order([(n, x, y) for n, x, y, _ in parent_sib_pts], click_x, click_y)
        parent_radii = {n: r for n, _, _, r in parent_sib_pts}

        # Click into alpha: push-aside and dissolving shell start IMMEDIATELY (loader hasn't replied yet!)
        v.navigate(ids["alpha"])
        assert v._nav_pending is not None
        assert v._nav_animating is True
        assert len(v._ring_clouds) == 6
        assert len(v._shells) == 1 and v._shells[0].mode == "dissolving"
        assert v._shells[0].folder_id == ids["alpha"]

        # Step 3 frames while child scene is still loading: siblings already move, stay fully opaque!
        pos_start = {b.key: (b.x, b.y) for b in v._bodies if b.role == "ring"}
        for _ in range(3):
            clock["now"] += 1.0 / 60.0
            v._tick()
            for b in v._bodies:
                if b.role == "ring":
                    assert b.alpha == pytest.approx(1.0), "ring siblings must never fade out"
        moved_before_delivery = any(
            math.hypot(b.x - pos_start[b.key][0], b.y - pos_start[b.key][1]) > 0.1
            for b in v._bodies if b.role == "ring"
        )
        assert moved_before_delivery, "push/ring motion must start before child data lands"

        # Now loader delivers alpha's child scene: contents pour out of alpha!
        _deliver_scene(v, scenes[ids["alpha"]])
        clock["now"] += 1.0 / 60.0
        v._tick()
        assert v.folder_id == ids["alpha"]
        assert v._nav_pending is None
        assert len(v.clouds) >= 4
        assert len(v._ring_clouds) == 6

        # Track min sibling alpha and on-screen containment throughout motion
        min_ring_alpha = 1.0
        w, h = v.width(), v.height()
        t_start = clock["now"]
        while v._nav_busy() and clock["now"] - t_start < 3.0:
            clock["now"] += 1.0 / 60.0
            v._tick()
            for b in v._bodies:
                if b.role == "ring":
                    min_ring_alpha = min(min_ring_alpha, b.alpha)
                    assert b.x - b.r >= 0.0 and b.x + b.r <= w
                    assert b.y - b.r >= v.HEAD and b.y + b.r <= h - v.FOOT

        settle_s = clock["now"] - t_start + 4.0 / 60.0
        assert not v._nav_busy(), "simulation must settle cleanly"
        assert 0.5 <= settle_s <= 2.2, f"expected ~1.5 s settle, got {settle_s:.2f} s"
        assert min_ring_alpha == pytest.approx(1.0), "siblings must stay fully opaque"
        assert len(v._shells) == 0
        assert len(v._gathering_clouds) == 0

        # Check settled geometry: 0 overlaps, strictly inside viewport chrome, shrunk below parent size
        _check_no_overlaps_and_on_screen(v)
        s1, ox1, oy1 = v._fit()
        stage = v._active_stage
        ring_pts = [(rc.name, ox1 + rc.x * s1, oy1 + rc.y * s1, rc.r * s1) for rc in v._ring_clouds]
        for name, _x, _y, r_ring in ring_pts:
            assert r_ring <= parent_radii[name] * 0.85 + 0.5, f"{name} did not shrink into band"

        # Cyclic angular order around inner stage matches original angular order relative to clicked bubble
        settled_cycle = _cyclic_order([(n, x, y) for n, x, y, _ in ring_pts], stage["cx"], stage["cy"])
        assert _is_cyclic_rotation(expected_cycle, settled_cycle), (
            f"cyclic angular order broken: {expected_cycle} vs {settled_cycle}"
        )

        # Organic loose band ("not a perfect circle"): angular gaps and radial offsets vary
        angles = sorted(math.atan2(y - stage["cy"], x - stage["cx"]) for _, x, y, _ in ring_pts)
        gaps = [angles[i + 1] - angles[i] for i in range(len(angles) - 1)]
        gaps.append(angles[0] + math.tau - angles[-1])
        assert max(gaps) - min(gaps) > 0.08, "ring angular spacing should be organic, not uniform"
    finally:
        v.close()


def test_only_opened_membrane_dissolves_in_backdrop_rows(qapp, tmp_path, monkeypatch):
    """Only the opened bubble's membrane dissolves via _shells; ring siblings keep full opacity."""
    v, clock, ids, scenes = _build_multi_level_view(qapp, tmp_path, monkeypatch)
    try:
        v.navigate(ids["alpha"])
        s, ox, oy = v._fit()
        rows_start = v._backdrop_rows(s, ox, oy)
        alpha_seed = gpu.membrane_seed("alpha")
        beta_seed = gpu.membrane_seed("beta")

        alpha_rows_0 = [r for r in rows_start if r[3] == gpu.MEMBRANE and abs(r[9] - alpha_seed) < 1e-4]
        beta_rows_0 = [r for r in rows_start if r[3] == gpu.MEMBRANE and abs(r[9] - beta_seed) < 1e-4]
        assert len(alpha_rows_0) == 1, "dissolving shell carries the opened folder's membrane"
        assert len(beta_rows_0) == 1
        alpha_a0 = alpha_rows_0[0][7]
        beta_a0 = beta_rows_0[0][7]

        # Advance 0.35 s: dissolving shell fades down while beta's membrane alpha stays constant!
        _deliver_scene(v, scenes[ids["alpha"]])
        for _ in range(21):
            clock["now"] += 1.0 / 60.0
            v._tick()
        s2, ox2, oy2 = v._fit()
        rows_mid = v._backdrop_rows(s2, ox2, oy2)
        alpha_rows_1 = [r for r in rows_mid if r[3] == gpu.MEMBRANE and abs(r[9] - alpha_seed) < 1e-4]
        beta_rows_1 = [r for r in rows_mid if r[3] == gpu.MEMBRANE and abs(r[9] - beta_seed) < 1e-4]
        assert len(beta_rows_1) == 1
        assert beta_rows_1[0][7] == pytest.approx(beta_a0, abs=1e-4), "sibling membrane must not dissolve"
        if alpha_rows_1:
            assert alpha_rows_1[0][7] < alpha_a0 * 0.5, "opened membrane must dissolve"
    finally:
        v.close()


def test_ring_sibling_hover_and_click_switches_in_place(qapp, tmp_path, monkeypatch):
    """Ring siblings stay hoverable (hover_ring + tooltip/info) and clickable via mousePressEvent;
    clicking beta in the ring pours beta's contents out and moves alpha into the ring."""
    v, clock, ids, scenes = _build_multi_level_view(qapp, tmp_path, monkeypatch)
    try:
        v.navigate(ids["alpha"])
        _deliver_scene(v, scenes[ids["alpha"]])
        _step_to_rest(v, clock)
        assert v.folder_id == ids["alpha"]

        # Hover beta in the loose ring
        s, ox, oy = v._fit()
        beta_ri = next(i for i, rc in enumerate(v._ring_clouds) if rc.id == ids["beta"])
        beta_rc = v._ring_clouds[beta_ri]
        bx, by = ox + beta_rc.x * s, oy + beta_rc.y * s
        v.mouse = (bx, by)
        v._update_hover()
        assert v.hover_cloud == -1
        assert v.hover_ring == beta_ri
        tip = v._tip_layout()
        assert tip is not None and tip[1] == "beta"
        info = v._info_layout()
        assert info is not None and info[1][0] == "beta"

        # Left-click beta directly via mousePressEvent!
        ev = QMouseEvent(
            QEvent.Type.MouseButtonPress, QPointF(bx, by), QPointF(bx, by),
            Qt.LeftButton, Qt.LeftButton, Qt.KeyboardModifier.NoModifier,
        )
        v.mousePressEvent(ev)
        assert v._nav_pending is not None and v._nav_pending["kind"] == "ring_switch"
        assert v._nav_pending["target"] == ids["beta"]
        # Alpha is now coalescing back into a ring bubble while its children gather
        assert any(rc.id == ids["alpha"] for rc in v._ring_clouds)
        assert len(v._gathering_clouds) > 0

        _deliver_scene(v, scenes[ids["beta"]])
        settle_s = _step_to_rest(v, clock)
        assert not v._nav_busy()
        assert settle_s <= 2.2
        assert v.folder_id == ids["beta"]
        assert any(rc.id == ids["alpha"] for rc in v._ring_clouds)
        assert not any(rc.id == ids["beta"] for rc in v._ring_clouds)
        _check_no_overlaps_and_on_screen(v)
    finally:
        v.close()


def test_go_out_reverses_to_exact_parent_layout_and_depth2_restores_ring(qapp, tmp_path, monkeypatch):
    """Depth 0 -> 1 -> 2 -> 1 -> 0: descending retires ancestor ring cleanly; going out
    restores the parent's ring at depth 1 and returns every root bubble to its exact
    parent layout position at depth 0 with 0 overlaps."""
    v, clock, ids, scenes = _build_multi_level_view(qapp, tmp_path, monkeypatch)
    try:
        s0, ox0, oy0 = v._fit()
        root_positions = {c.id: (ox0 + c.hx * s0, oy0 + c.hy * s0, c.r * s0) for c in v.clouds}

        # Depth 0 -> 1 (alpha)
        v.navigate(ids["alpha"])
        _deliver_scene(v, scenes[ids["alpha"]])
        _step_to_rest(v, clock)
        assert not v._nav_busy()
        assert v.folder_id == ids["alpha"] and len(v._ring_clouds) == 6

        # Depth 1 -> 2 (alpha/a1)
        v.navigate(ids["alpha/a1"])
        _deliver_scene(v, scenes[ids["alpha/a1"]])
        _step_to_rest(v, clock)
        assert not v._nav_busy()
        assert v.folder_id == ids["alpha/a1"]
        assert len(v._ring_clouds) >= 3  # a2, a3, a4 (+ loose if any)
        _check_no_overlaps_and_on_screen(v)

        # Depth 2 -> 1 (go out to alpha): alpha's 6 root siblings bloom back into the outer ring!
        v.go_up()
        _deliver_scene(v, scenes[ids["alpha"]])
        _step_to_rest(v, clock)
        assert not v._nav_busy()
        assert v.folder_id == ids["alpha"]
        assert len(v._ring_clouds) == 6
        _check_no_overlaps_and_on_screen(v)

        # Depth 1 -> 0 (go out to root): exact reverse return, no ring clouds at root!
        v.go_up()
        _deliver_scene(v, scenes[ids[""]])
        _step_to_rest(v, clock)
        assert not v._nav_busy()
        assert v.folder_id == ids[""]
        assert v._ring_clouds == []
        assert v._gathering_clouds == []
        assert v._shells == []
        _check_no_overlaps_and_on_screen(v)
        s_end, ox_end, oy_end = v._fit()
        for c in v.clouds:
            ex, ey, er = root_positions[c.id]
            assert math.hypot((ox_end + c.x * s_end) - ex, (oy_end + c.y * s_end) - ey) < 0.5
            assert abs(c.r * s_end - er) < 0.5
    finally:
        v.close()


def test_mid_flight_interrupts_keep_position_and_velocity_zero_snap(qapp, tmp_path, monkeypatch):
    """Interrupting go-in with go-out AND interrupting go-out with re-entering reclaims
    live bodies with 0.0 px position jump and 0.0 px/s velocity jump."""
    v, clock, ids, scenes = _build_multi_level_view(qapp, tmp_path, monkeypatch)
    try:
        # 1. Start go-in to alpha, deliver scene, advance 180 ms mid-flight
        v.navigate(ids["alpha"])
        _deliver_scene(v, scenes[ids["alpha"]])
        for _ in range(11):
            clock["now"] += 1.0 / 60.0
            v._tick()
        assert v._nav_animating
        beta_before = next(b for b in v._bodies if b.key == ("id", ids["beta"]))
        bx0, by0, bvx0, bvy0 = beta_before.x, beta_before.y, beta_before.vx, beta_before.vy
        assert math.hypot(bvx0, bvy0) > 5.0, "beta must have non-trivial velocity mid-flight"

        # Interrupt go-in with go_up(): beta is reclaimed with exact position & velocity!
        v.go_up()
        beta_after = next(b for b in v._bodies if b.key == ("id", ids["beta"]))
        assert math.hypot(beta_after.x - bx0, beta_after.y - by0) == pytest.approx(0.0, abs=1e-9)
        assert math.hypot(beta_after.vx - bvx0, beta_after.vy - bvy0) == pytest.approx(0.0, abs=1e-9)

        # Deliver root scene and advance 150 ms while alpha's children are still gathering
        _deliver_scene(v, scenes[ids[""]])
        for _ in range(9):
            clock["now"] += 1.0 / 60.0
            v._tick()
        a1_gather = next((b for b in v._bodies if b.key == ("id", ids["alpha/a1"])), None)
        assert a1_gather is not None and a1_gather.role == "gathering"
        gx0, gy0, gvx0, gvy0 = a1_gather.x, a1_gather.y, a1_gather.vx, a1_gather.vy

        # Interrupt go-out by re-clicking alpha: a1 is reclaimed with exact pos & velocity!
        v.navigate(ids["alpha"])
        _deliver_scene(v, scenes[ids["alpha"]])
        v._tick()
        a1_reclaimed = next(b for b in v._bodies if b.key == ("id", ids["alpha/a1"]))
        assert a1_reclaimed.role == "active"
        assert math.hypot(a1_reclaimed.x - gx0, a1_reclaimed.y - gy0) == pytest.approx(0.0, abs=1e-9)
        assert math.hypot(a1_reclaimed.vx - gvx0, a1_reclaimed.vy - gvy0) == pytest.approx(0.0, abs=1e-9)

        _step_to_rest(v, clock)
        assert v.folder_id == ids["alpha"]
        _check_no_overlaps_and_on_screen(v)
    finally:
        v.close()


def test_scene_load_failure_unwinds_and_restores_history_and_clouds(qapp, tmp_path, monkeypatch):
    """If the loader reports a scene build failure mid-navigation, history stacks and
    the previous folder's clouds are restored cleanly and settle back to rest."""
    v, clock, ids, scenes = _build_multi_level_view(qapp, tmp_path, monkeypatch)
    try:
        root_ids = {c.id for c in v.clouds}
        v.navigate(ids["alpha"])
        seq = v._scene_seq
        assert seq > 0 and v.back_stack == [ids[""]]

        v.loader.scene_out.put((seq, RuntimeError("db error")))
        v._tick()
        assert v._nav_pending is None
        assert v.folder_id == ids[""]
        assert v.back_stack == [] and v.fwd_stack == []
        assert {c.id for c in v.clouds} == root_ids
        assert v.toast is not None

        _step_to_rest(v, clock)
        assert v._ring_clouds == []
        _check_no_overlaps_and_on_screen(v)
    finally:
        v.close()


def test_resize_in_ring_recomputes_stage_with_zero_overlaps(qapp, tmp_path, monkeypatch):
    """Resizing the viewport while inside a folder smoothly updates active and ring
    targets so nothing overlaps or leaves the new viewport bounds."""
    v, clock, ids, scenes = _build_multi_level_view(qapp, tmp_path, monkeypatch)
    try:
        v.navigate(ids["alpha"])
        _deliver_scene(v, scenes[ids["alpha"]])
        _step_to_rest(v, clock)
        _check_no_overlaps_and_on_screen(v)

        v.resize(1100, 720)
        clock["now"] += 1.0 / 60.0
        v._tick()
        assert v._nav_animating
        _step_to_rest(v, clock)
        _check_no_overlaps_and_on_screen(v)
    finally:
        v.close()


def test_area_proportional_mass_and_dense_ring_layout():
    """Mass grows monotonically with radius (bounded for giants), and compute_ring_targets
    handles dense 120-sibling rings with 0 overlaps and strict viewport containment."""
    assert compute_mass(10.0) < compute_mass(40.0) < compute_mass(110.0) < compute_mass(260.0)
    assert compute_mass(500.0) < 2.3  # bounded so giants still settle within ~1.5 s

    stage = compute_stage_box(1440, 900, has_ring=True)
    specs = [
        (("id", i), f"d:{i}", True, float(120 - (i % 80)),
         720.0 + 300.0 * math.cos(i * 0.13), 450.0 + 200.0 * math.sin(i * 0.13), 36.0)
        for i in range(120)
    ]
    targets = compute_ring_targets(specs, 720.0, 450.0, stage)
    assert len(targets) == 120
    pts = list(targets.values())
    for x, y, r, _phi in pts:
        assert x - r >= stage["bound_left"] + RING_EDGE_PAD - 0.5
        assert x + r <= stage["bound_right"] - RING_EDGE_PAD + 0.5
        assert y - r >= stage["bound_top"] + RING_EDGE_PAD - 0.5
        assert y + r <= stage["bound_bottom"] - RING_EDGE_PAD + 0.5
        e_rx = stage["inner_rx"] + RING_MOAT_GAP + r
        e_ry = stage["inner_ry"] + RING_MOAT_GAP + r
        assert math.hypot((x - stage["cx"]) / e_rx, (y - stage["cy"]) / e_ry) >= 0.99
    for i in range(len(pts)):
        ax, ay, ar, _ = pts[i]
        for j in range(i + 1, len(pts)):
            bx, by, br, _ = pts[j]
            assert math.hypot(bx - ax, by - ay) >= ar + br - 0.1


def test_pending_nav_clears_stale_duplicate_links_before_paint(qapp, tmp_path, monkeypatch):
    """Starting go-in or ring-click clears stale duplicate links immediately so painting
    while waiting for the loader scene never indexes out of range."""
    v, clock, ids, scenes = _build_multi_level_view(qapp, tmp_path, monkeypatch)
    try:
        # Fabricate a duplicate link pointing at high cloud indices (0, len-1)
        v.links = [(0, 0, len(v.clouds) - 1, 0, 10_000_000)]
        v.navigate(ids["alpha"])
        assert v.links == [] and v.hover_link == -1
        v.grab()  # must paint cleanly while self.clouds holds only [clicked]

        _deliver_scene(v, scenes[ids["alpha"]])
        _step_to_rest(v, clock)
        assert not v._nav_busy()

        # Fabricate a duplicate link inside alpha, then click beta in the ring
        v.links = [(0, 0, len(v.clouds) - 1, 0, 10_000_000)]
        v.navigate(ids["beta"])
        assert v.links == [] and v.hover_link == -1
        v.grab()  # must paint cleanly while self.clouds is []
    finally:
        v.close()


def test_grown_active_clouds_separate_and_settle_cleanly(qapp, tmp_path, monkeypatch):
    """When a loader delivery grows a cloud's hull past its initial pack radius mid-flight,
    active homes re-separate so pairwise repulsion stays zero at rest and the sim settles."""
    v, clock, ids, scenes = _build_multi_level_view(qapp, tmp_path, monkeypatch)
    try:
        v.navigate(ids["alpha"])
        _deliver_scene(v, scenes[ids["alpha"]])
        clock["now"] += 1.0 / 60.0
        v._tick()
        assert v._nav_animating

        # Simulate a delivery doubling cloud 0's hull (as happens on real D:\ -> Coding)
        from duplitree.ui.cloud_loader import Dot
        big = v.clouds[0]
        big_hull = big.pack * 2.2
        v.results.put((v.loader.gen, 0, [Dot("huge.bin", "alpha/a1/huge.bin", 50_000, 0, r=big_hull * 0.5)],
                       big_hull, []))
        clock["now"] += 1.0 / 60.0
        v._tick()

        _step_to_rest(v, clock, max_s=3.5)
        assert not v._nav_busy(), "grown active cloud must separate and settle cleanly"
        _check_no_overlaps_and_on_screen(v)
        s, ox, oy = v._fit()
        for i in range(len(v.clouds)):
            a = v.clouds[i]
            for j in range(i + 1, len(v.clouds)):
                b = v.clouds[j]
                d = math.hypot((a.x - b.x) * s, (a.y - b.y) * s)
                assert d >= (a.r + b.r) * s - 0.5, f"active overlap {a.name}/{b.name}"
    finally:
        v.close()
