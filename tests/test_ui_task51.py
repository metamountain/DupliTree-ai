"""Headless tests for Task 51 and Addenda 1-4:
- zoom folder labels (name + size above bubble rim, sticky below header, smooth zoom fade, no overlap);
- hover text overlap elimination (no two text rects intersect in a hovered zoomed frame);
- recursive per-extension membrane tinting (jpg-only, jpg subfolder dominance, mixed grey, theme reload);
- O(1) mouseMoveEvent and organic dt-independent hover motion (settle time 0.6-1.2 s, no frame-1 jump);
- soft pairwise sibling membrane rest separation (clouds and subfolder bubbles, < 1 px overlap, zero jitter).
"""
from __future__ import annotations

import math
import queue
from dataclasses import replace

import pytest
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt
from PySide6.QtGui import QImage, QMouseEvent, QPainter

from duplitree.snapshot import scan
from duplitree.ui import clouds, theme
from duplitree.ui.cloud_loader import Cloud, Dot, Group, Loader, folder_label, folder_tint, human, prepare_root
from duplitree.ui.cloud_motion import damp_spring
from duplitree.ui.cloud_startup import _Embryo
from duplitree.ui.clouds import CloudView
from duplitree.ui.style import font as spleen

MB = 1 << 20


@pytest.fixture
def restore_theme(tmp_path):
    snap = tmp_path / "active_theme.json"
    theme.save(snap, theme.current())
    yield
    theme.load(snap)


def _bare_view(width: int = 1600, height: int = 1000, dpr: float = 1.0) -> CloudView:
    v = CloudView.__new__(CloudView)
    v.width = lambda: width
    v.height = lambda: height
    v.rect = lambda: QRectF(0, 0, width, height).toRect()
    v._dpr = dpr
    v.gpu = None
    v.font = spleen(16)
    v.font_small = spleen(16)
    v.font_bold = spleen(24)
    v.font_head = spleen(16)
    v._sc_font = CloudView.TEXT_SCALE.get(v.font.pixelSize(), 1)
    v._sc_small = CloudView.TEXT_SCALE.get(v.font_small.pixelSize(), 1)
    v.metrics_cache = {}
    v.elide_cache = {}
    v.glyph_cache = {}
    v.label_inks = {}
    v.cloud_label_cache = {}
    v.group_label_cache = {}
    v.label_order = {}
    v.text_deadline = 0.0
    blank = QImage(1, 1, QImage.Format_ARGB32_Premultiplied)
    blank.fill(0)
    v._glyph_blank = blank
    v.clouds = []
    v.links = []
    v.dupe_groups = 0
    v.dupe_waste = 0
    v.total = 0
    v.total_files = 0
    v.total_folders = 0
    v.crumbs = [(1, "root")]
    v.crumb_rects = []
    v.hover_crumb = -1
    v.hover_menu = False
    v.hover_cloud = -1
    v.hover_dot = None
    v.hover_group = None
    v.hover_bar = None
    v.hover_link = -1
    v.focus = None
    v.focus_anchor = (0.0, 0.0)
    v.sim = set()
    v.gpu_hot = set()
    v.glow = {}
    v.glow_t = 0.0
    v.tip_alpha = 1.0
    v.mouse = None
    v._mouse_dirty = False
    v.panel = None
    v.search_open = False
    v.help_open = False
    v.scene_only = False
    v.motion = False
    v.zoom = None
    v.startup_phase = None
    v.t0 = 0.0
    return v


class _SpyPainter:
    """Wraps a real QPainter and records every drawn glyph image rectangle."""

    def __init__(self, real: QPainter) -> None:
        self._real = real
        self.tag = ""
        self.rects: list[tuple[str, QRectF]] = []

    def __getattr__(self, name: str):
        return getattr(self._real, name)

    def drawImage(self, *args):
        if len(args) == 2 and isinstance(args[0], QPointF) and isinstance(args[1], QImage):
            pt, img = args
            sz = img.deviceIndependentSize()
            if sz.width() > 1 and sz.height() > 1:
                self.rects.append((self.tag, QRectF(pt.x(), pt.y(), sz.width(), sz.height())))
        return self._real.drawImage(*args)


# --------------------------------------------------------------------------- #
# Task 51 + Addendum 1: zoom folder labels, sticky header, no overlap         #
# --------------------------------------------------------------------------- #


def test_zoomed_cloud_and_subfolders_keep_name_and_size_above_rim(qapp, restore_theme):
    """After zooming into a cloud, both the focused cloud and its visible subfolders
    draw name and size above their bubbles' top rims (never inside), with no overlap."""
    theme.set(theme.DEFAULT)
    v = _bare_view(1600, 1000)
    g1 = Group(10, "models", "big/models", 600 * MB, 20, x=-180.0, y=40.0, r=120.0)
    g2 = Group(11, "cache", "big/cache", 250 * MB, 15, x=190.0, y=60.0, r=90.0)
    big = Cloud(2, "workspace", "workspace", 1000 * MB, 50, 2, "dir",
                x=0.0, y=0.0, r=420.0, pack=420.0, loaded=True, groups=[g1, g2])
    v.clouds = [big]
    v.total = big.bytes
    # Zoom so big fills the viewport vertically and its top rim rises above HEAD.
    s = 1.6
    ox, oy = 800.0, 520.0

    img = QImage(1600, 1000, QImage.Format_ARGB32_Premultiplied)
    qp = QPainter(img)
    spy = _SpyPainter(qp)
    try:
        v._frame_label_rects = []
        v._frame_exclude_rects = []
        spy.tag = "cloud"
        v._paint_cloud_labels(spy, s, ox, oy)
        spy.tag = "group"
        v._paint_group_labels(spy, s, ox, oy)
    finally:
        v._frame_label_rects = None
        v._frame_exclude_rects = None
        qp.end()

    # Focused cloud sticky label is present with name and size, strictly below header.
    (cloud_hits,) = v.cloud_label_cache.values()
    assert len(cloud_hits) == 1
    _ci, part = cloud_hits[0]
    xn, yn, xs, ys, name, sub = part[:6]
    assert name == "workspace"
    assert human(big.bytes) in (sub or name)
    assert yn >= v.HEAD + 4.0 - 1e-6, f"sticky label covered header: yn={yn}, HEAD={v.HEAD}"

    # Visible subfolders are present with name and size, placed strictly ABOVE their top rims.
    (group_hits,) = v.group_label_cache.values()
    assert len(group_hits) == 2
    by_y = {}
    for _ci, pt_n, pt_s, _nimg, _simg, _alpha, box in group_hits:
        assert box.top() >= v.HEAD + 4.0 - 1e-6
        assert box.bottom() <= 1000 - v.FOOT - 4.0 + 1e-6
        by_y[box.center().x()] = box
    # Check each group label sits above its own bubble's top rim (gy - gr).
    for g in (g1, g2):
        gx = ox + (big.x + g.x) * s
        gy_top = oy + (big.y + g.y - g.r) * s
        matched = min(by_y.values(), key=lambda r: abs(r.center().x() - gx))
        assert matched.bottom() <= gy_top + 2.0, f"group label inside bubble: {matched.bottom()} > {gy_top}"

    # Verify zero pairwise intersections across all drawn label rects.
    for i, (ti, ri) in enumerate(spy.rects):
        for tj, rj in spy.rects[i + 1:]:
            assert not ri.intersects(rj), f"overlap between {ti} {ri} and {tj} {rj}"


def test_group_labels_fade_smoothly_with_zoom(qapp, restore_theme):
    """Subfolder label alpha ramps smoothly from 0 to 1 as radius grows (never pops)."""
    theme.set(theme.DEFAULT)
    v = _bare_view(1600, 1000)
    g = Group(10, "sub", "p/sub", 50 * MB, 5, x=0.0, y=0.0, r=100.0)
    alphas = []
    for s in (0.30, 0.35, 0.42, 0.50, 0.60):
        part = v._group_label_part(800.0, 500.0, g, s, 1600, 1000, 1)
        alphas.append(0.0 if part is None else part[7])
    assert alphas[0] == 0.0
    assert 0.0 < alphas[1] < alphas[2] < alphas[3] < alphas[4] <= 1.0
    assert alphas[-1] == pytest.approx(1.0)


def test_hovered_zoomed_frame_has_zero_overlapping_text_rects(qapp, restore_theme):
    """Addendum 1: hovering a cell near the centre of a zoomed cloud draws zero
    intersecting text rectangles across file, group, cloud, header, footer, info, and tip."""
    theme.set(theme.DEFAULT)
    v = _bare_view(1600, 1000)
    g = Group(10, "inner", "big/inner", 300 * MB, 3, x=0.0, y=0.0, r=160.0)
    d1 = Dot("checkpoint_large.safetensors", "big/inner/checkpoint_large.safetensors",
             200 * MB, 5, x=0.0, y=0.0, r=70.0, g=0)
    d2 = Dot("neighbour.safetensors", "big/inner/neighbour.safetensors",
             80 * MB, 5, x=90.0, y=10.0, r=45.0, g=0)
    big = Cloud(2, "big_models", "big", 500 * MB, 10, 1, "dir",
                x=0.0, y=0.0, r=360.0, pack=360.0, loaded=True, dots=[d1, d2], groups=[g])
    other = Cloud(3, "other", "other", 100 * MB, 2, 0, "dir",
                  x=480.0, y=40.0, r=160.0, pack=160.0, loaded=True)
    v.clouds = [big, other]
    v.total = big.bytes + other.bytes
    s, ox, oy = 1.5, 800.0, 500.0
    # Hover directly on d1 at the centre of the zoomed cloud.
    v.mouse = (ox, oy)
    v.hover_cloud = 0
    v.hover_dot = (0, 0)
    v.hover_group = (0, 0)
    v.glow = {("c", 0): 1.0, ("g", 0, 0): 1.0, ("d", 0, 0): 1.0}

    img = QImage(1600, 1000, QImage.Format_ARGB32_Premultiplied)
    qp = QPainter(img)
    spy = _SpyPainter(qp)
    try:
        v._frame_label_rects = []
        v._frame_exclude_rects = v._overlay_exclude_rects()
        for tag, fn in (
            ("cloud", lambda: v._paint_cloud_labels(spy, s, ox, oy)),
            ("group", lambda: v._paint_group_labels(spy, s, ox, oy)),
            ("file", lambda: v._paint_file_labels(spy, s, ox, oy, 0.0, 1.0)),
            ("header", lambda: v._paint_header(spy)),
            ("footer", lambda: v._paint_footer(spy, s)),
            ("info", lambda: v._paint_info(spy)),
            ("tip", lambda: v._paint_tip(spy)),
        ):
            spy.tag = tag
            fn()
    finally:
        v._frame_label_rects = None
        v._frame_exclude_rects = None
        qp.end()

    assert len(spy.rects) >= 6
    for i, (ti, ri) in enumerate(spy.rects):
        for tj, rj in spy.rects[i + 1:]:
            assert not ri.intersects(rj), f"overlap between {ti} {ri} and {tj} {rj}"


# --------------------------------------------------------------------------- #
# Addendum 2: membrane takes colour of dominant extension recursively         #
# --------------------------------------------------------------------------- #


def _load_scene_clouds(tmp_path, files: dict[str, int]) -> list[Cloud]:
    root = tmp_path / "tree"
    for rel, size in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"a" * size)
    db = str(tmp_path / "tree.sqlite")
    scan(str(root), db).close()
    _, scene = prepare_root(db, 1600, 900)
    out: queue.Queue = queue.Queue()
    loader = Loader(db, out)
    loader.start()
    try:
        for i, c in enumerate(scene.clouds):
            loader.jobs.put((0, i, c, 200, scene.row[4], scene.row[0]))
        for _ in range(len(scene.clouds)):
            _, idx, dots, _hull, groups = out.get(timeout=15)
            scene.clouds[idx].dots = dots
            scene.clouds[idx].groups = groups
    finally:
        loader.stop()
        loader.join(timeout=5)
    return scene.clouds


def test_membrane_colour_jpg_only_recursive_subfolder_and_mixed(tmp_path, restore_theme):
    """Addendum 2:
    - a folder of only jpg has membrane == extension_color('jpg');
    - a parent whose bytes are mostly in a jpg subfolder takes extension_color('jpg');
    - a mixed folder gets neutral grey (label_mixed)."""
    theme.set(theme.DEFAULT)
    loaded = _load_scene_clouds(tmp_path, {
        "OnlyJpg/a.jpg": 50_000,
        "OnlyJpg/b.jpg": 30_000,
        "ParentWithSub/note.txt": 1_000,
        "ParentWithSub/photos/sub1.jpg": 40_000,
        "ParentWithSub/photos/nested/sub2.jpg": 50_000,
        "Mixed/a.jpg": 20_000,
        "Mixed/b.mp4": 20_000,
        "Mixed/c.pdf": 20_000,
        "Mixed/d.zip": 20_000,
    })
    by_name = {c.name: c for c in loaded}

    jpg_col = folder_tint("jpg", 1.0)    # the hull wears the complement of the jpg colour
    assert by_name["OnlyJpg"].tint == jpg_col
    assert by_name["ParentWithSub"].tint == jpg_col
    assert len(by_name["ParentWithSub"].groups) == 1
    assert by_name["ParentWithSub"].groups[0].tint == jpg_col
    assert by_name["Mixed"].tint == theme.color("label_mixed")

    # Theme reload uses the exact same rule.
    v = _bare_view()
    v.clouds = loaded
    v.total = sum(c.bytes for c in loaded)
    v.rgb_cache = {}
    v.sprites = {}
    v.sprite_family = {}
    v.sprite_bytes = 0
    v.gpu_static = {}
    v.gpu_hot = set()
    v.update = lambda: None
    new_theme = replace(theme.DEFAULT, label_mixed="#888888")
    v.apply_theme(new_theme)
    assert by_name["OnlyJpg"].tint == folder_tint("jpg", 1.0)
    assert by_name["ParentWithSub"].tint == folder_tint("jpg", 1.0)
    assert by_name["Mixed"].tint == theme.color("label_mixed")
    assert by_name["Mixed"].tint.name().lower() == "#888888"


# --------------------------------------------------------------------------- #
# Addendum 3: O(1) mouseMoveEvent and organic dt-independent hover motion     #
# --------------------------------------------------------------------------- #


def test_mouse_move_event_is_o1_and_only_stores_position(qapp):
    """mouseMoveEvent only records the cursor position and dirty flag; no hit-testing runs."""
    v = _bare_view()
    c = Cloud(1, "big", "big", 1000, 500, 0, "dir", x=0.0, y=0.0, r=200.0, pack=200.0)
    c.dots = [Dot(f"f{i}.bin", f"big/f{i}.bin", 10, 0, x=float(i % 20), y=float(i // 20), r=4.0)
              for i in range(500)]
    v.clouds = [c]

    def fail(*_a, **_kw):
        raise AssertionError("mouseMoveEvent must be O(1) and never run scene hit-tests")

    v._fit = fail
    v._dot_pos = fail
    v._update_hover = fail

    ev = QMouseEvent(QEvent.Type.MouseMove, QPointF(123.5, 456.25), QPointF(123.5, 456.25),
                     Qt.NoButton, Qt.NoButton, Qt.KeyboardModifier.NoModifier)
    v.mouseMoveEvent(ev)
    assert v.mouse == (123.5, 456.25)
    assert v._mouse_dirty is True
    assert v.hover_cloud == -1
    assert v.hover_dot is None


def test_hover_motion_is_dt_independent_smooth_and_settles_in_range(qapp):
    """Critically damped hover physics:
    - exact dt-independence (1x 0.1 s == 10x 0.01 s);
    - no single-frame jump > 2 px on a sudden hover;
    - settle time to 95 % lies within 0.6-1.2 s;
    - zero overshoot bounce;
    - relaxes back home after mouse leave."""
    # 1. Exact dt-independence of damp_spring.
    x_big, v_big = damp_spring(0.0, 0.0, 40.0, CloudView.HOVER_OMEGA, 0.1)
    x_sm, v_sm = 0.0, 0.0
    for _ in range(10):
        x_sm, v_sm = damp_spring(x_sm, v_sm, 40.0, CloudView.HOVER_OMEGA, 0.01)
    assert x_big == pytest.approx(x_sm, abs=1e-9)
    assert v_big == pytest.approx(v_sm, abs=1e-9)

    # 2. Cell hover push & scale-up: dt-independent, no jump, no overshoot, settle in 0.6-1.2 s.
    def make_cell_view():
        v = _bare_view()
        fd = Dot("focus.jpg", "c/focus.jpg", 100, 0, x=0.0, y=0.0, r=20.0, phase=0.2)
        n1 = Dot("n1.jpg", "c/n1.jpg", 100, 0, x=42.0, y=0.0, r=15.0, phase=0.0)
        n2 = Dot("n2.jpg", "c/n2.jpg", 100, 0, x=-42.0, y=0.0, r=15.0, phase=1.57)
        c = Cloud(1, "c", "c", 300, 3, 0, "dir", x=0.0, y=0.0, r=300.0, pack=300.0, dots=[fd, n1, n2])
        v.clouds = [c]
        v.focus = (0, 0)
        return v, fd, n1, n2

    v1, fd1, n1a, n2a = make_cell_view()
    v2, fd2, n1b, n2b = make_cell_view()
    for _ in range(5):
        v1._step_cloud(0, 0.04)
    for _ in range(20):
        v2._step_cloud(0, 0.01)
    assert n1a.px == pytest.approx(n1b.px, abs=1e-6)
    assert fd1.hscale == pytest.approx(fd2.hscale, abs=1e-6)
    # Individual phase variation: n1 and n2 do not move in lockstep.
    assert abs(n1a.px) != pytest.approx(abs(n2a.px), abs=1e-4)

    # First-frame displacement on sudden hover is small (< 2 px) and never overshoots.
    v3, fd3, n1c, _ = make_cell_view()
    v3._step_cloud(0, 1.0 / 60.0)
    assert 0.0 < n1c.px < 2.0
    # Find settled displacement and check 95% settle time in [0.6, 1.2] s.
    v4, fd4, n1d, _ = make_cell_view()
    for _ in range(300):
        v4._step_cloud(0, 1.0 / 60.0)
    target_px = n1d.px
    assert target_px > 2.0
    v5, fd5, n1e, _ = make_cell_view()
    settle_t = None
    max_px = 0.0
    for step in range(1, 200):
        v5._step_cloud(0, 1.0 / 60.0)
        max_px = max(max_px, n1e.px)
        if settle_t is None and n1e.px >= 0.95 * target_px:
            settle_t = step / 60.0
    assert settle_t is not None and 0.6 <= settle_t <= 1.2, f"settle_t={settle_t}"
    assert max_px <= target_px * 1.001, "critically damped spring must not overshoot"

    # Mouse leave relaxes smoothly back to home (px == 0, hscale == 1.0).
    v5.focus = None
    for _ in range(180):
        v5._step_cloud(0, 1.0 / 60.0)
    assert abs(n1e.px) < 0.05
    assert abs(fd5.hscale - 1.0) < 1e-3


# --------------------------------------------------------------------------- #
# Addendum 4: sibling membranes spring apart at rest with zero jitter         #
# --------------------------------------------------------------------------- #


def test_overlapping_sibling_clouds_spring_apart_and_converge_without_jitter(qapp):
    """After pushing sibling clouds into overlap and running N simulated frames,
    every sibling pair has < 1 px overlap and positions converge with no jitter."""
    v = _bare_view(1600, 1000)
    c1 = Cloud(1, "a", "a", 100, 1, 0, "dir", x=0.0, y=0.0, hx=0.0, hy=0.0, r=80.0, pack=80.0)
    c2 = Cloud(2, "b", "b", 100, 1, 0, "dir", x=50.0, y=0.0, hx=50.0, hy=0.0, r=80.0, pack=80.0)
    c3 = Cloud(3, "c", "c", 100, 1, 0, "dir", x=25.0, y=40.0, hx=25.0, hy=40.0, r=70.0, pack=70.0)
    v.clouds = [c1, c2, c3]

    # Run 240 frames (4 s at 60 Hz).
    for _ in range(240):
        v._cloud_physics(1.0 / 60.0)
    s = v._fit_all()[0]

    # Verify every sibling pair has overlap < 1 px.
    for i in range(len(v.clouds)):
        for j in range(i + 1, len(v.clouds)):
            a, b = v.clouds[i], v.clouds[j]
            dist_px = math.hypot(a.x - b.x, a.y - b.y) * s
            overlap_px = (a.r + b.r) * s - dist_px
            assert overlap_px < 1.0, f"clouds {a.name}/{b.name} still overlap by {overlap_px:.2f} px"

    # Run 10 more frames and verify convergence (no jitter).
    snap = [(c.x, c.y) for c in v.clouds]
    for _ in range(10):
        v._cloud_physics(1.0 / 60.0)
    for (x0, y0), c in zip(snap, v.clouds):
        assert math.hypot(c.x - x0, c.y - y0) * s < 0.05


def test_overlapping_sibling_subfolder_bubbles_spring_apart_without_jitter(qapp):
    """Overlapping sibling subfolder bubbles inside a cloud ease apart to < 1 px overlap."""
    v = _bare_view(1600, 1000)
    g1 = Group(10, "s1", "p/s1", 50, 1, x=0.0, y=0.0, r=60.0)
    g2 = Group(11, "s2", "p/s2", 50, 1, x=40.0, y=0.0, r=60.0)
    c = Cloud(1, "p", "p", 100, 2, 2, "dir", x=0.0, y=0.0, hx=0.0, hy=0.0, r=250.0, pack=250.0,
              groups=[g1, g2])
    v.clouds = [c]

    for _ in range(240):
        v._group_physics(1.0 / 60.0)
    s = v._fit()[0]
    dist_px = math.hypot((g1.x + g1.px) - (g2.x + g2.px), (g1.y + g1.py) - (g2.y + g2.py)) * s
    overlap_px = (g1.r + g2.r) * s - dist_px
    assert overlap_px < 1.0, f"subfolder bubbles still overlap by {overlap_px:.2f} px"

    snap = [(g1.px, g1.py), (g2.px, g2.py)]
    for _ in range(10):
        v._group_physics(1.0 / 60.0)
    for (px0, py0), g in zip(snap, (g1, g2)):
        assert math.hypot(g.px - px0, g.py - py0) * s < 0.05


# --------------------------------------------------------------------------- #
# Task 63: skipped-parent prefix on unwrapped bubble labels, group hover      #
# text, and the startup 6-tuple unpack                                        #
# --------------------------------------------------------------------------- #


def test_group_label_keeps_the_unwrapped_parent_prefix(qapp, restore_theme):
    """A dominant subfolder that Loader._groups opened up keeps its skipped parent
    as a name prefix ("models/checkpoints"); the bubble label shows the full
    prefixed name, never the stripped leaf ("checkpoints"). A direct child
    ("models") is unchanged."""
    theme.set(theme.DEFAULT)
    v = _bare_view(1600, 1000)
    unwrapped = Group(10, "models/checkpoints", "ComfyUI/models/checkpoints", 600 * MB, 20,
                      x=-150.0, y=0.0, r=150.0)
    direct = Group(11, "models", "ComfyUI/models", 100 * MB, 5, x=170.0, y=0.0, r=90.0)
    c = Cloud(2, "ComfyUI", "ComfyUI", 700 * MB, 25, 2, "dir",
              x=0.0, y=0.0, r=420.0, pack=420.0, loaded=True, groups=[unwrapped, direct])
    v.clouds = [c]
    v.total = c.bytes
    for g, expected in ((unwrapped, "models/checkpoints"), (direct, "models")):
        part = v._group_label_part(800.0, 500.0, g, 1.0, 1600, 1000, 1)
        assert part is not None
        assert part[4] == expected, "the bubble label must keep the full (prefixed) name"
        assert part[12] == expected


def test_hovering_a_subfolder_bubble_names_it_with_its_parent(qapp, restore_theme):
    """Hovering a subfolder bubble (hover_dot None, hover_group valid) shows the
    bubble's path name "<cloud>/<group>" and the bubble's bytes/files in both the
    info box and the mouse tooltip; hovering the cloud outside any bubble keeps
    the cloud-level text."""
    theme.set(theme.DEFAULT)
    v = _bare_view(1600, 1000)
    g = Group(10, "models/checkpoints", "ComfyUI/models/checkpoints", 600 * MB, 20,
              x=-150.0, y=0.0, r=150.0)
    c = Cloud(2, "ComfyUI", "ComfyUI", 700 * MB, 25, 2, "dir",
              x=0.0, y=0.0, r=420.0, pack=420.0, loaded=True, groups=[g])
    v.clouds = [c]
    v.total = c.bytes
    v.mouse = (650.0, 420.0)                       # on the bubble (left of the cloud centre)

    # On the bubble: both boxes name it cloud/prefix/leaf with its own size.
    v.hover_cloud, v.hover_dot, v.hover_group = 0, None, (0, 0)
    info = v._info_layout()
    assert info is not None and info[1][0] == "ComfyUI/models/checkpoints"
    assert f"{human(g.bytes)} · {g.files:,} files" in info[1]
    tip = v._tip_layout()
    assert tip is not None and tip[1] == "ComfyUI/models/checkpoints"
    assert tip[2] == f"{human(g.bytes)} · {g.files:,} files"

    # Outside any bubble (hover_group -1): the cloud-level text is unchanged.
    v.hover_cloud, v.hover_group = 0, (0, -1)
    info = v._info_layout()
    assert info is not None and info[1][0] == "ComfyUI"
    assert f"{human(c.bytes)} · {c.files:,} files · {c.folders:,} folders" in info[1]
    tip = v._tip_layout()
    assert tip is not None and tip[1] == "ComfyUI"


class _FakeGpu:
    """Records the dot-buffer uploads and draws issued by _gpu_dots (no GL)."""

    def __init__(self) -> None:
        self.slots: dict = {}
        self.uploads: list = []
        self.draws: list = []

    def upload(self, key, data) -> None:
        self.slots[key] = data
        self.uploads.append((key, len(data)))

    def draw(self, key, ox: float, oy: float, scale: float, alpha: float) -> None:
        self.draws.append((key, ox, oy, scale, alpha))

    def keep_only(self, keys) -> None:
        for key in [k for k in self.slots if k not in keys]:
            del self.slots[key]


def test_startup_expanding_unpacks_the_six_tuple_cell_visual(qapp, restore_theme):
    """Task 63 regression: during the 'expanding' startup transition _gpu_dots and
    _paint_dots unpack the exact 6-tuple (screen_r, deform_amp, phase_d, freq_d,
    tint_blend, rad_scale) from _startup_cell_visual - a 7-value unpack used to
    raise ValueError on every startup frame; the draw scale follows the embryo's
    current radius ratio."""
    theme.set(theme.DEFAULT)
    v = _bare_view(1600, 1000)
    big = Cloud(1, "big", "big", 1000 * MB, 10, 2, "dir",
                x=0.0, y=0.0, r=300.0, pack=300.0, loaded=True,
                dots=[Dot("a.bin", "big/a.bin", 10 * MB, 0, x=0.0, y=0.0, r=0.5)])
    empty = Cloud(3, "empty", "empty", 100, 1, 0, "dir",
                  x=480.0, y=40.0, r=120.0, pack=120.0, loaded=True)
    v.clouds = [big, empty]
    v.total = big.bytes + empty.bytes
    v.gpu = _FakeGpu()
    v.gpu_static = {}
    v.gpu_hot = set()
    v.sim = set()
    v.glow = {}
    v.startup_phase = "expanding"
    v._embryos = {
        id(big): _Embryo(("dir", "big"), 1.0, 1.0, 0.0, 0.5, 0.1, 0.5,
                         0.8, 0.3, 0.2, 0.6, cur_wr=big.r * 0.5, tint_blend=0.7, deform=0.04),
    }
    s, ox, oy = 1.0, 800.0, 500.0

    # _gpu_dots: the 6-tuple unpack must run; the dot buffer draws at the embryo's
    # mid-expansion radius ratio (rad_scale = cur_wr / r = 0.5).
    v._gpu_dots(s, ox, oy, 1.0)
    (draw,) = v.gpu.draws
    key, dx, dy, scale, alpha = draw
    assert key == ("c", 0) and (dx, dy) == (ox, oy)
    assert scale == pytest.approx(0.5)
    assert alpha == pytest.approx(1.0)
    assert v.gpu.uploads and v.gpu.uploads[0][0] == key and key in v.gpu.slots

    # _paint_dots (the line-772 helper): same 6-tuple unpack; a dot of the
    # mid-expansion size paints on the scaled position.
    img = QImage(1600, 1000, QImage.Format_ARGB32_Premultiplied)
    qp = QPainter(img)
    try:
        v._paint_dots(qp, s, ox, oy, 0.0)
    finally:
        qp.end()
