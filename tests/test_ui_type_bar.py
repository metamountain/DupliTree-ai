"""Tests for the bottom type bar (package 39) and the reworked folder-hover
physics.

* The type bar spans the full window width minus the margin at every size; its
  segments are proportional to the bytes per type; the legend elides below the
  bar and the duplicate/scale keys sit right-aligned in their own row beneath
  the legend, so nothing ever overlaps at any window size or scale.
* Hovering a segment shows its name, bytes and share; a click flies to the
  folder with the most bytes of that type (current view, else the whole
  snapshot asked on a worker thread) and pulses its files of that type;
  Ctrl+click opens that folder in Explorer.
* A hovered folder eases its neighbours away until a small screen-space gap
  opens around it and releases on hover end: display-only offsets, homes
  untouched, hit tests follow the displayed positions.

No OpenGL context and no shown window: the view runs on the offscreen platform
(see conftest.py).  The loader keeps running on real time; the camera clock is
simulated, like in test_ui_nav_polish.py.
"""
from __future__ import annotations

import concurrent.futures
import os
import time
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QImage, QMouseEvent, QPainter

from duplitree.snapshot import scan
from duplitree.ui import clouds, shortcuts
from duplitree.ui.cloud_loader import Cloud, most_type_folder
from duplitree.ui.style import font as spleen
from tests.ui_helpers import SteppedClock

# The flight loops below advance the virtual clock by this many seconds per
# iteration and yield this much real time per iteration: the loader thread
# runs on real time and needs the yield to deliver, and the pace keeps the
# simulated time well inside the production TYPE_PICK_TIMEOUT_S window.
FLIGHT_STEP_S = 0.05
FLIGHT_YIELD_S = 0.015


# PySide deletes a view's C++ window as soon as the last Python reference to the
# wrapper drops (at test end), which leaves a stale entry in Qt's top-level list
# that the conftest window teardown trips over.  Keeping the wrappers alive until
# the module is done sidesteps that; conftest still deleteLater()s every window
# after each test, and dropping the wrappers afterwards is a no-op on the
# already-deleted C++ objects.
_KEPT_VIEWS = []


@pytest.fixture(scope="module", autouse=True)
def _keep_view_wrappers():
    yield
    _KEPT_VIEWS.clear()


MB = 1 << 20


def _build_tree(root) -> None:
    """A scan root: two jpg files in a/, a png in b/, one log file two levels
    down, and two loose files directly in the root."""
    (root / "a").mkdir(parents=True)
    (root / "b").mkdir()
    (root / "deep" / "sub").mkdir(parents=True)
    (root / "a" / "big1.jpg").write_bytes(b"x" * (18 * MB))
    (root / "a" / "big2.jpg").write_bytes(b"x" * (12 * MB))
    (root / "b" / "pic.png").write_bytes(b"x" * (2 * MB))
    (root / "deep" / "sub" / "note.log").write_bytes(b"x" * (4 * MB))
    (root / "readme.txt").write_bytes(b"x" * (1 * MB))
    (root / "data.bin").write_bytes(b"x" * (2 * MB))


def make_view(qapp, tmp_path, monkeypatch, width: int = 1280, height: int = 800):
    """A real CloudView over the scanned tree, never shown: the tick timer is
    stopped and the camera clock is simulated; the loader runs on real time.
    The test that created the view closes it."""
    root = tmp_path / "arch"
    root.mkdir()
    _build_tree(root)
    db = str(tmp_path / "arch.sqlite")
    scan(str(root), db).close()
    monkeypatch.setattr(shortcuts, "settings_path", lambda: tmp_path / "settings.json")
    clock = SteppedClock(time.monotonic() + 100.0)
    monkeypatch.setattr(clouds.time, "monotonic", clock)
    v = clouds.CloudView(db)
    _KEPT_VIEWS.append(v)
    for timer in v.findChildren(QTimer):
        timer.stop()
    v.resize(width, height)
    return v, clock


def settle(v, clock, qapp, timeout: float = 30.0) -> None:
    """Tick on the simulated clock until every cloud of the root scene is loaded."""
    wall = time.perf_counter()
    while not v.clouds or not all(c.loaded for c in v.clouds):
        clock.step()
        v._tick()
        qapp.processEvents()
        time.sleep(0.02)
        if time.perf_counter() - wall > timeout:
            break
    assert v.clouds and all(c.loaded for c in v.clouds), "the scene never loaded"


def move(v, pos: QPointF) -> None:
    v.mouseMoveEvent(QMouseEvent(
        QEvent.Type.MouseMove, pos, pos, Qt.NoButton, Qt.NoButton,
        Qt.KeyboardModifier.NoModifier))
    v._update_hover()


def press(v, pos: QPointF, ctrl: bool = False) -> None:
    mods = Qt.KeyboardModifier.ControlModifier if ctrl else Qt.KeyboardModifier.NoModifier
    v.mousePressEvent(QMouseEvent(
        QEvent.Type.MouseButtonPress, pos, pos, Qt.LeftButton, Qt.LeftButton, mods))


def bar_center(v, name: str) -> QPointF:
    """The screen centre of the type-bar segment called ``name``."""
    x, y, _w, h = v._type_bar_rect()
    seg = next(s for s in v._type_bar_segments() if s[0] == name)
    return QPointF((seg[3] + seg[4]) / 2.0, y + h / 2.0)


def fake_executor(result) -> SimpleNamespace:
    """A stand-in for the type-lookup executor: submit hands back a
    pre-completed future answering ``result``; shutdown is a no-op."""
    answer = concurrent.futures.Future()
    answer.set_result(result)
    return SimpleNamespace(submit=lambda fn, *args: answer,
                           shutdown=lambda wait=False: None)


def paint_footer_text_boxes(v, width: int, height: int) -> list[tuple[QRectF, str]]:
    """Paint the footer once and collect every rectangular text box it drew."""
    drawn: list[tuple[QRectF, str]] = []
    orig = v._text

    def spy(qp, where, a, b=None):
        txt = a if b is None else b
        if isinstance(where, QRectF):
            drawn.append((QRectF(where), str(txt)))
        return orig(qp, where, a, b)

    v._text = spy
    img = QImage(width, height, QImage.Format_ARGB32)
    qp = QPainter(img)
    try:
        v._paint_footer(qp, 0.5)
    finally:
        qp.end()
    v._text = orig
    return drawn


def painted_info_lines(v) -> list[str]:
    """Paint the info overlay once and collect every line of text it drew
    (the lines use the point overload of _text, not a box)."""
    lines = []
    orig = v._text

    def spy(qp, where, a, b=None):
        lines.append(str(a if b is None else b))
        return orig(qp, where, a, b)

    v._text = spy
    img = QImage(v.width(), v.height(), QImage.Format_ARGB32)
    qp = QPainter(img)
    try:
        v._paint_info(qp)
    finally:
        qp.end()
    v._text = orig
    return lines


def _bare_view(width: int, height: int, dpr: float = 1.0):
    """A bare (never constructed) label view with one mixed-type folder cloud,
    like the footer tests in test_ui_colors_preloader.py."""
    v = clouds.CloudView.__new__(clouds.CloudView)
    v.width = lambda: width
    v.height = lambda: height
    v._dpr = dpr
    v.font = spleen(16)
    v.font_small = spleen(16)
    v.font_head = spleen(16)
    v.font_bold = spleen(24)
    v._sc_font = 1
    v._sc_small = 1
    v.metrics_cache = {}
    v.elide_cache = {}
    v.glyph_cache = {}
    v.label_inks = {}
    v.cloud_label_cache = {}
    v.group_label_cache = {}
    v.text_deadline = 0.0
    v._text_hit_budget = False
    blank = QImage(1, 1, QImage.Format_ARGB32_Premultiplied)
    blank.fill(0)
    v._glyph_blank = blank
    c = Cloud(1, "Mix", "Mix", 10_000_000, 100, 0, "dir")
    c.extension_bytes = {f"ext{i:02d}": (21 - i) * 100_000 for i in range(20)}
    v.clouds = [c]
    v.total = sum(c.extension_bytes.values())
    v.total_files = 100
    v.total_folders = 0
    v.dupe_groups = 0
    v.dupe_waste = 0
    v.panel = None
    v.mouse = None
    v.hover_bar = None
    v.crumbs = [(1, "tree")]
    v.crumb_rects = []
    v.hover_crumb = -1
    v.hover_cloud = -1
    v.glow = {}
    return v


# --------------------------------------------------------------------------- #
# 1. Full-width bar, proportional segments, keys below the legend              #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("width,height", [(640, 480), (900, 600), (1280, 800), (1707, 960)])
def test_type_bar_spans_full_width_and_keys_sit_below_the_legend(qapp, width, height):
    """At every size the bar runs the full window width minus the margin, the
    legend elides below it, and the duplicate/scale keys sit right-aligned in
    their own row beneath the legend - with no two footer texts overlapping."""
    v = _bare_view(width, height)
    boxes = paint_footer_text_boxes(v, width, height)
    assert boxes

    x, y, w, h = v._type_bar_rect()
    assert x == v.MARGIN, "the bar must start at the window margin"
    assert w == width - 2 * v.MARGIN, "the bar must span the full width minus the margins"

    segs = v._type_bar_segments()
    assert segs, "a loaded scene always has at least one bar segment"
    assert abs(segs[0][3] - x) < 0.01, "the first segment starts at the bar's left edge"
    assert abs(segs[-1][4] - (x + w)) < 0.01, "the last segment ends at the bar's right edge"
    for _name, _color, nbytes, x0, x1 in segs:
        assert abs((x1 - x0) - w * nbytes / v.total) < 0.5, \
            "each segment's width must be proportional to its bytes"

    legend = [r for r, t in boxes if t != "duplicate" and not t.startswith("= ")]
    keys = [r for r, t in boxes if t == "duplicate" or t.startswith("= ")]
    assert legend and keys, "the footer must draw the legend and the key row"
    assert all(r.top() >= y + h for r in legend), "the legend sits below the bar"
    assert all(r.top() >= max(r2.top() for r2 in legend) for r in keys), \
        "the duplicate/scale keys sit in a row below the legend"
    # The right-aligned key texts are right-aligned against the bar's right edge;
    # the drawing boxes carry a 2 px advance slack, so allow for it.
    assert all(r.right() <= x + w + 2.5 for r in keys), "the keys stay inside the bar's width"
    assert all(r.top() + r.height() <= height for r in keys), "the key row fits in the footer"

    for i, (ra, ta) in enumerate(boxes):
        for rb, tb in boxes[i + 1:]:
            assert not ra.intersects(rb), f"overlap between {ta!r} {ra} and {tb!r} {rb}"


def test_type_bar_shows_other_and_loading_segments(qapp):
    """More than TOP_N extensions fold into an 'Other' segment, and bytes that
    have not loaded yet form a 'Loading' segment at the end of the bar."""
    v = _bare_view(1280, 800)
    parts = v._type_bar_parts()
    names = [name for name, _c, _n in parts]
    assert "Other" in names, "20 extensions: everything past the top 14 folds into Other"
    assert names.count("Other") == 1
    other = next(n for name, _c, n in parts if name == "Other")
    expect = sum(n for ext, n in sorted(v.clouds[0].extension_bytes.items(),
                                        key=lambda kv: (-kv[1], kv[0]))[14:])
    assert other == expect

    v.total += 5_000_000      # bytes that have not arrived yet
    parts = v._type_bar_parts()
    assert parts[-1][0] == "Loading", "the not-yet-loaded bytes end the bar"
    assert parts[-1][2] == 5_000_000
    segs = v._type_bar_segments()
    assert segs[-1][0] == "Loading"
    x, _y, w, _h = v._type_bar_rect()
    assert abs(segs[-1][4] - (x + w)) < 0.01, "the bar still ends at the right edge"


# --------------------------------------------------------------------------- #
# 2. Hover, click, Ctrl+click, snapshot-wide lookup                            #
# --------------------------------------------------------------------------- #


def test_bar_hover_shows_type_bytes_and_share(qapp, tmp_path, monkeypatch):
    v, clock = make_view(qapp, tmp_path, monkeypatch)
    try:
        settle(v, clock, qapp)
        assert ".jpg" in [s[0] for s in v._type_bar_segments()]

        move(v, bar_center(v, ".jpg"))
        assert v.hover_bar == ".jpg"

        info = painted_info_lines(v)
        assert ".jpg" in info, "the info box names the hovered type"
        assert any("of the current folder" in t for t in info), "the share line names the folder"

        move(v, QPointF(v.width() / 2, v.HEAD + 4))
        assert v.hover_bar is None, "leaving the bar drops the bar hover"
    finally:
        v.search_stop()
        v.loader.stop()
        v.close()


def test_bar_click_flies_to_the_biggest_folder_and_pulses_its_files(qapp, tmp_path, monkeypatch):
    """Clicking a segment flies to the folder with the most bytes of that type;
    once the new scene is at rest its files of the type pulse twice."""
    v, clock = make_view(qapp, tmp_path, monkeypatch)
    try:
        settle(v, clock, qapp)
        a_id = v.con.execute("SELECT id FROM entries WHERE path = 'a'").fetchone()[0]
        b_id = v.con.execute("SELECT id FROM entries WHERE path = 'b'").fetchone()[0]
        assert v._type_folder_in_view(("ext", "jpg")) == a_id, "a/ holds all the jpg bytes"
        assert v._type_folder_in_view(("ext", "png")) == b_id, "b/ holds all the png bytes"
        assert v._type_folder_in_view(("ext", "txt")) is None, \
            "the loose root files have no folder cloud: the snapshot must be asked"

        press(v, bar_center(v, ".jpg"))
        assert v.bar_pending is not None and v.bar_pending[1] == a_id, \
            "the click arms the pulse and flies to the biggest folder of the type"

        # Let the flight land and the scene settle on the simulated clock
        # (the loader runs on real time and delivers the target scene).
        wall = time.perf_counter()
        while v.bar_pulse is None and time.perf_counter() - wall < 45.0:
            clock.step(FLIGHT_STEP_S)
            v._tick()
            qapp.processEvents()
            time.sleep(FLIGHT_YIELD_S)
        assert v.bar_pulse is not None, "the pulse did not start after the flight landed"
        assert v.folder_id == a_id, "the view is now inside the target folder"

        # The target scene's dots are delivered right after the flight; dots that
        # arrive while the pulse runs join it on the next tick, so wait until the
        # files of the clicked type are on screen and glowing.
        def jpg_keys():
            return [("d", ci, di)
                    for ci, c in enumerate(v.clouds)
                    for di, d in enumerate(c.dots)
                    if not d.dust and not d.gone and d.size > 0
                    and clouds.theme.file_extension(d.name) == "jpg"]

        wall = time.perf_counter()
        keys = []
        while time.perf_counter() - wall < 20.0:
            clock.step(FLIGHT_STEP_S)
            v._tick()
            qapp.processEvents()
            time.sleep(FLIGHT_YIELD_S)
            keys = jpg_keys()
            if any(k in v.glow and v.glow[k] > 0.0 for k in keys):
                break
        assert any(k in v.glow and v.glow[k] > 0.0 for k in keys), \
            "the files of the clicked type glow while the pulse runs"

        wall = time.perf_counter()
        while v.bar_pulse is not None and time.perf_counter() - wall < 10.0:
            clock.step(FLIGHT_STEP_S)
            v._tick()
            qapp.processEvents()
            time.sleep(FLIGHT_YIELD_S)
        assert v.bar_pulse is None, "the pulse window ended"
        assert not (set(v.glow) & set(jpg_keys())), "the pulse cleared its glow"
    finally:
        v.search_stop()
        v.loader.stop()
        v.close()


def test_bar_click_asks_the_snapshot_on_a_worker_when_the_view_has_no_folder_of_the_type(
        qapp, tmp_path, monkeypatch):
    """The loose root files have no folder cloud: a click asks the whole
    snapshot on a worker thread (here a pre-completed stand-in), and the
    answered folder is pulsed in place when it is already the open one."""
    v, clock = make_view(qapp, tmp_path, monkeypatch)
    try:
        settle(v, clock, qapp)
        assert v._type_folder_in_view(("ext", "txt")) is None

        v.type_executor = fake_executor((v.folder_id, ""))
        opened = []
        monkeypatch.setattr(v, "navigate", lambda target: opened.append(target))

        press(v, bar_center(v, ".txt"))
        assert v.type_lookup is not None, "the click handed the lookup to the worker"

        clock.step()
        v._tick()
        qapp.processEvents()
        assert v.type_lookup is None, "the answered lookup was consumed"
        assert opened == [], "the answer is the open folder itself: nothing to fly to"
        assert v.bar_pending is not None and v.bar_pending[1] == v.folder_id

        wall = time.perf_counter()
        while v.bar_pulse is None and time.perf_counter() - wall < 15.0:
            clock.step()
            v._tick()
            qapp.processEvents()
            time.sleep(0.02)
        assert v.bar_pulse is not None, "the in-place pulse started"
    finally:
        v.search_stop()
        v.loader.stop()
        v.close()


def test_bar_ctrl_click_opens_the_folder_in_explorer(qapp, tmp_path, monkeypatch):
    """Ctrl+click opens the target folder in Explorer (os.startfile seam):
    the folder found in the current view, and the one answered by the
    snapshot lookup."""
    v, clock = make_view(qapp, tmp_path, monkeypatch)
    try:
        settle(v, clock, qapp)
        opened = []
        monkeypatch.setattr(v, "_open_path", lambda path, at: opened.append(path))

        press(v, bar_center(v, ".jpg"), ctrl=True)
        assert opened == [os.path.join(v.root_dir, "a")], \
            "Ctrl+click opens the folder with the most bytes of the type"

        v.type_executor = fake_executor(
            (v.con.execute("SELECT id FROM entries WHERE path = 'b'").fetchone()[0], "b"))
        press(v, bar_center(v, ".bin"), ctrl=True)
        clock.step()
        v._tick()
        qapp.processEvents()
        assert opened == [os.path.join(v.root_dir, "a"), os.path.join(v.root_dir, "b")], \
            "the snapshot-answered folder is opened in Explorer too"
    finally:
        v.search_stop()
        v.loader.stop()
        v.close()


def test_bar_lookup_without_a_folder_shows_a_toast(qapp, tmp_path, monkeypatch):
    v, clock = make_view(qapp, tmp_path, monkeypatch)
    try:
        settle(v, clock, qapp)
        v.type_executor = fake_executor(None)
        press(v, bar_center(v, ".txt"), ctrl=True)
        clock.step()
        v._tick()
        qapp.processEvents()
        assert v.toast is not None
        assert "no folder found with .txt" in v.toast[0]
        assert v.type_lookup is None
    finally:
        v.search_stop()
        v.loader.stop()
        v.close()


def test_bar_loading_segment_click_toasts(qapp, tmp_path, monkeypatch):
    v, clock = make_view(qapp, tmp_path, monkeypatch)
    try:
        settle(v, clock, qapp)
        v.total += 10_000_000      # pretend the scan still has bytes in flight
        try:
            assert any(s[0] == "Loading" for s in v._type_bar_segments())
            press(v, bar_center(v, "Loading"))
            assert v.toast is not None
            assert v.toast[0] == "files still loading"
            assert v.bar_pending is None
        finally:
            v.total -= 10_000_000
    finally:
        v.search_stop()
        v.loader.stop()
        v.close()


def test_most_type_folder_finds_the_folder_with_the_most_bytes(qapp, tmp_path, monkeypatch):
    """The snapshot-wide worker query: per type it answers the folder holding
    the most matching bytes, with the folder's snapshot-relative path."""
    v, clock = make_view(qapp, tmp_path, monkeypatch)
    try:
        db = v.loader.db
        sub_id = v.con.execute("SELECT id FROM entries WHERE path = 'deep/sub'").fetchone()[0]
        a_id = v.con.execute("SELECT id FROM entries WHERE path = 'a'").fetchone()[0]
        row = most_type_folder(db, "file_extension(name) = ?", ("log",))
        assert row == (sub_id, "deep/sub"), "the log file lives two levels down"
        row = most_type_folder(db, "file_extension(name) = ?", ("jpg",))
        assert row == (a_id, "a"), "both jpg files live in a/"
        assert most_type_folder(db, "file_extension(name) = ''", ()) is None, \
            "no extensionless files: the lookup answers None"
    finally:
        v.search_stop()
        v.loader.stop()
        v.close()


# --------------------------------------------------------------------------- #
# 3. Hover physics: neighbours ease away into a screen gap, then release       #
# --------------------------------------------------------------------------- #


def _close_pair(v):
    """The a/ and b/ clouds (a big, b small) with overlapping homes: the homes
    are display layout data the physics never touches, so the test may arrange
    them.  a must be much bigger than b: then b's home spot lies outside the
    pushed b circle but inside a's, which is exactly what the hit test checks."""
    a = next(c for c in v.clouds if c.name == "a")
    b = next(c for c in v.clouds if c.name == "b")
    assert a.r > 2 * b.r, "a/ must be clearly bigger than b/ for the geometry"
    ia, ib = v.clouds.index(a), v.clouds.index(b)
    b.hx = a.hx + (a.r + b.r) * 0.7      # the homes overlap: no gap yet
    b.hy = a.hy
    b.x, b.y = b.hx, b.hy
    return ia, ib, a, b


def _screen_gap(v, a, b) -> float:
    """The screen-space rim-to-rim gap between two clouds (negative: overlap)."""
    s, _ox, _oy = v._fit_all()
    dist = ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5 * s
    return dist - (a.r + b.r) * s


def _settle_hover(v, frames: int = 180) -> None:
    for _ in range(frames):
        v._cloud_physics(1.0 / 60.0)


def test_hover_opens_a_screen_gap_and_releases(qapp, tmp_path, monkeypatch):
    """Hovering a folder eases its neighbour away until a 6-10 px screen gap
    opens; the hovered one stays put; the homes are never touched.  When the
    hover ends the neighbour drifts back home without overlapping."""
    v, clock = make_view(qapp, tmp_path, monkeypatch)
    try:
        settle(v, clock, qapp)
        ia, ib, a, b = _close_pair(v)
        s, _ox, _oy = v._fit_all()
        # Arrange close non-overlapping homes (1 px gap < 6 px), clear of other clouds.
        for c in v.clouds:
            if c is not a and c is not b:
                c.hx += 5000.0
                c.x = c.hx
        b.hx = a.hx + a.r + b.r + 1.0 / s
        b.x = b.hx
        homes_a = (a.hx, a.hy)
        homes_b = (b.hx, b.hy)
        assert _screen_gap(v, a, b) < 6.0, "the pair starts without a 6 px gap"

        v.hover_cloud = ia
        _settle_hover(v)
        gap = _screen_gap(v, a, b)
        assert 6.0 <= gap <= 10.0, f"the hover must open a 6-10 px screen gap (got {gap:.1f})"
        assert abs(a.x - a.hx) * s < 1.0, "the hovered folder glides home and stays"
        assert (a.hx, a.hy) == homes_a and (b.hx, b.hy) == homes_b, \
            "the physics only moves the display positions, never the homes"

        v.hover_cloud = -1
        _settle_hover(v)
        assert abs(b.x - b.hx) * s < 1.0, "the neighbour drifts back home when the hover ends"
        assert _screen_gap(v, a, b) < 6.0, "the gap closed again"
    finally:
        v.search_stop()
        v.loader.stop()
        v.close()


def test_hover_handoff_flips_once_and_settles(qapp, tmp_path, monkeypatch):
    """When the pointer moves from one cloud to its neighbour, the old one
    retreats while the new one takes the hover - no flap back and forth."""
    v, clock = make_view(qapp, tmp_path, monkeypatch)
    try:
        settle(v, clock, qapp)
        ia, ib, a, b = _close_pair(v)
        v.hover_cloud = ia
        _settle_hover(v)
        pushed = (b.x, b.y)

        v.hover_cloud = ib
        _settle_hover(v)
        s, _ox, _oy = v._fit_all()
        assert (b.x, b.y) == pytest.approx((b.hx, b.hy), abs=1.0 / s), \
            "the newly hovered folder holds its ground"
        assert abs((a.x - a.hx) * s) > 2.0, "the old hover target is pushed away in turn"
        assert (b.x, b.y) != pushed

        v.hover_cloud = ia
        _settle_hover(v)
        v.hover_cloud = ib
        _settle_hover(v)
        assert (b.x, b.y) == pytest.approx((b.hx, b.hy), abs=1.0 / s), \
            "alternating the hover converges instead of flapping"
    finally:
        v.search_stop()
        v.loader.stop()
        v.close()


def test_hit_tests_follow_the_displayed_positions(qapp, tmp_path, monkeypatch):
    """A pushed neighbour is hit at its displayed position, not at its home;
    its home spot no longer belongs to it."""
    v, clock = make_view(qapp, tmp_path, monkeypatch)
    try:
        settle(v, clock, qapp)
        ia, ib, a, b = _close_pair(v)
        v.hover_cloud = ia
        _settle_hover(v)
        s, ox, oy = v._fit_all()

        move(v, QPointF(ox + b.x * s, oy + b.y * s))
        assert v.hover_cloud == ib, "the pushed neighbour is picked up at its displayed position"

        move(v, QPointF(ox + b.hx * s, oy + b.hy * s))
        assert v.hover_cloud != ib, "the home spot no longer belongs to the pushed neighbour"
        assert v.hover_cloud in (-1, ia), "the old spot is empty space or the hovered cloud"
    finally:
        v.search_stop()
        v.loader.stop()
        v.close()
