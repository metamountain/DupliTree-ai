"""Offscreen tests for the task-30 nav polish of the cloud view.

No OpenGL context is created and no window is shown (the suite runs on the
offscreen platform, see ``conftest.py``).  Coverage:

* the action panel's column heads sit directly above their side's action
  buttons (centred on the node's x, a few px above its top edge), clamped
  inside the window and never overlapping; they show the folder name (lit on
  the chosen side) and the file name once, bright, centred above the hub
  between both heads - only renamed copies carry the file name as a second
  line under each head, and then the centred name is dropped;
* the loose-files cloud is labelled with the opened folder's own name
  (``<folder> (files)``; the scan root uses the root folder's name);
* the context menu offers ``open file`` (file cells) / ``open folder``
  (folders) first, keeps ``copy path``, offers ``Delete…`` (bin
  through the plan executor), and ``open file`` hands the path to
  ``os.startfile`` - a failure becomes a toast.
"""
from __future__ import annotations

import os
import time

from PySide6.QtCore import QEvent, QPointF, QRect, QRectF, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QFontMetrics, QImage, QPainter, QMouseEvent
from PySide6.QtWidgets import QMenu

from duplitree.snapshot import scan
from duplitree.ui import cloud_input, clouds, shortcuts, theme
from duplitree.ui.cloud_loader import Cloud, Dot, Group
from duplitree.ui.style import font as spleen

MB = 1 << 20
DIST, BR = 112.0, 46.0     # the panel's action-button geometry (see _paint_panel)


def close(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol


def _pump_until(view, qapp, done, deadline_s: float = 15.0) -> None:
    """Run view ticks and Qt events until ``done()`` holds.

    The scene's SQL + pack run on the loader thread (F6); the handoff is
    installed by the view's tick, so a headless test pumps the tick on real
    time until the loader's delivery lands.
    """
    deadline = time.time() + deadline_s
    while time.time() < deadline:
        view._tick()
        qapp.processEvents()
        if done():
            return
        time.sleep(0.02)
    raise TimeoutError("the scene never landed")


# --------------------------------------------------------------------------- #
# 1. the move panel: heads above their side, the file name once above the hub #
# --------------------------------------------------------------------------- #


def _paint_view(qapp, width: int = 1280, height: int = 800):
    """A CloudView without ``__init__`` with just enough state for
    ``_paint_panel`` / ``_context_menu`` to run on a QImage (no GL context,
    no threads, no DB)."""
    view = clouds.CloudView.__new__(clouds.CloudView)
    view.width = lambda: width
    view.height = lambda: height
    # The view was built without Qt's __init__: the C++ QWidget.rect() would be
    # refused, so shadow it with the same rect the painter paints into.
    view.rect = lambda: QRect(0, 0, width, height)
    view._dpr = 1
    view.font = spleen(16)
    view.font_small = spleen(16)
    view.font_bold = spleen(24)
    view.font_head = spleen(16)
    view._sc_font = clouds.CloudView.TEXT_SCALE.get(view.font.pixelSize(), 1)
    view._sc_small = clouds.CloudView.TEXT_SCALE.get(view.font_small.pixelSize(), 1)
    view.metrics_cache = {}
    view.elide_cache = {}
    view.glyph_cache = {}
    view.label_inks = {}
    view.text_deadline = 0.0
    blank = QImage(1, 1, QImage.Format_ARGB32_Premultiplied)
    blank.fill(0)
    view._glyph_blank = blank
    view.t0 = 0.0
    view.clouds = []
    view.motion = False
    view.glow = {}
    view.zoom = view.morph = None
    view.search_fly = view.search_cam = view.search_pulse = None
    view.sprites = {}
    view.sprite_family = {}
    view.sprite_bytes = 0
    view.sprite_deadline = 0.0
    view.prints = {}
    view.print_seen = set()
    view.ident = {}
    view.links = []
    view.panel = None
    view.root_dir = ""
    view.folder_path = ""
    return view


def _panel_scene(view, differing: bool = False) -> None:
    """One deterministic duplicate pair: cloud a at x=-30, cloud b at x=+30,
    one 5 MB dot each (the same 5 MB file, renamed when ``differing``)."""
    ca = Cloud(1, "a", "a", 10 * MB, 2, 0, "dir")
    ca.x = ca.hx = -30.0
    ca.y = ca.hy = 0.0
    ca.r = ca.pack = 40.0
    cb = Cloud(2, "b", "b", 10 * MB, 2, 0, "dir")
    cb.x = cb.hx = 30.0
    cb.y = cb.hy = 0.0
    cb.r = cb.pack = 40.0
    da = Dot("shared.bin", "a/shared.bin", 5 * MB, 0)
    da.r = 20.0
    name_b = "renamed.bin" if differing else "shared.bin"
    db_ = Dot(name_b, "b/" + name_b, 5 * MB, 0)
    db_.r = 20.0
    ca.dots, cb.dots = [da], [db_]
    view.clouds = [ca, cb]
    link = (0, 0, 1, 0, 5 * MB)
    view.links = [link]
    view.panel = {
        "link": link, "size": 5 * MB,
        "files": [
            {"end": (0, 0), "dot": da, "path": os.path.join("R:", "a", "shared.bin"),
             "mtime": "2026-01-01 00:00"},
            {"end": (1, 0), "dot": db_, "path": os.path.join("R:", "b", name_b),
             "mtime": "2026-01-02 00:00"},
        ],
        "status": "same", "progress": 1.0, "confirm": None, "hover": "keep_left",
        "msg": "", "cancel": False, "buttons": [], "t": 0.0,
    }


class RecordingPainter:
    """A proxy over a real QPainter that records the (rect, brush) pairs of
    every ``drawRect``; every other call forwards to the wrapped painter."""

    def __init__(self, qp: QPainter):
        self._qp = qp
        self._brush = None
        self.rects: list[tuple[QRectF, int]] = []

    def setBrush(self, brush) -> None:
        # setBrush takes a QBrush, a QColor, or a bare Qt.BrushStyle (e.g. NoBrush)
        if isinstance(brush, QBrush):
            rgba = brush.color().rgba() if brush.style() else None
        elif isinstance(brush, QColor):
            rgba = brush.rgba()
        else:
            rgba = None
        self._brush = rgba
        self._qp.setBrush(brush)

    def drawRect(self, rect) -> None:
        self._qp.drawRect(rect)
        if self._brush is not None:
            self.rects.append((QRectF(rect), self._brush))

    def __getattr__(self, name):
        return getattr(self._qp, name)


def _paint_panel_recorded(view, monkeypatch, width=1280, height=800):
    """Run ``_paint_panel`` into a QImage with ``_text`` spied (rect, flags,
    text, pen colour of each line) and the drawRect brush/rect pairs
    recorded.  The sprite and icon painters are stubbed: they are unrelated
    to the column heads this test measures."""
    blank = view._glyph_blank
    view._paint_cell = lambda *args: None
    view._paint_flow = lambda *args: None
    view._synapse_sprite = lambda r, lit: (blank, 1.0)
    view._blit = lambda *args: None

    entries = []

    def spy(qp, where, a, b=None):
        col = qp.pen().color()
        entries.append((where, a, b, col))

    monkeypatch.setattr(view, "_text", spy)
    img = QImage(width, height, QImage.Format_ARGB32_Premultiplied)
    base = QPainter(img)
    rec = RecordingPainter(base)
    try:
        view._paint_panel(rec)
    finally:
        base.end()
    return entries, rec


def test_panel_heads_above_their_side_nodes(qapp, monkeypatch):
    """Same-named copies: each head shows the folder name directly above that
    side's action buttons (centred on the node's x, a few px above its top
    edge), inside the window, not overlapping, lit on the chosen side; the
    file name is drawn once, bright, centred above the hub."""
    view = _paint_view(qapp)
    _panel_scene(view)
    entries, rec = _paint_panel_recorded(view, monkeypatch)
    hub = view.panel["body"][0]
    head_h = 22
    expected_top = min(hub.y() - BR - head_h - 12, 800 - view.FOOT - head_h - 2)

    # Action buttons: keep_left and keep_right sit symmetrically on the hub row,
    # and close sits below the hub, clear of both move buttons and the heads.
    by_key = {key: (bc, br) for bc, br, key in view.panel["buttons"]}
    assert list(by_key) == ["keep_left", "keep_right", "close"]
    assert close(by_key["keep_left"][0].x(), hub.x() - DIST, 1.0)
    assert close(by_key["keep_left"][0].y(), hub.y(), 1.0)
    assert close(by_key["keep_right"][0].x(), hub.x() + DIST, 1.0)
    assert close(by_key["keep_right"][0].y(), hub.y(), 1.0)
    assert close(by_key["close"][0].x(), hub.x(), 1.0)
    assert by_key["close"][0].y() > hub.y() + view.panel["body"][1] + by_key["close"][1]

    def head_entries(folder: str):
        return [(where, text, col) for where, flags, text, col in entries
                if isinstance(where, QRectF) and text == folder
                and abs(where.top() - expected_top) <= 2]

    left = head_entries("a")
    right = head_entries("b")
    assert len(left) == 1 and len(right) == 1, "each head shows its folder name"
    lrect, _, lcol = left[0]
    rrect, _, rcol = right[0]
    # Centred on the side's action-button node (hub -/+ DIST), a few px above it.
    assert close(lrect.center().x(), hub.x() - DIST, 2.0), "left head x"
    assert close(rrect.center().x(), hub.x() + DIST, 2.0), "right head x"
    assert close(lrect.top(), expected_top, 2.0), "left head top"
    assert close(rrect.top(), expected_top, 2.0), "right head top"
    assert lrect.bottom() < by_key["keep_left"][0].y() - BR, "left head sits clear above its button"
    assert rrect.bottom() < by_key["keep_right"][0].y() - BR, "right head sits clear above its button"
    # Inside the window (the clamp margin of the painter).
    assert lrect.left() >= 4 and lrect.right() <= 1280 - 4
    assert rrect.left() >= 4 and rrect.right() <= 1280 - 4
    # Never overlapping.
    assert lrect.right() <= rrect.left() + 1
    # Lit on the chosen side (hover keep_left -> left), dim on the other.
    assert lcol == theme.color("head_lit"), "the chosen side's head is lit"
    assert rcol == theme.color("text_faint"), "the other side's head is dim"
    # The file name once, bright, centred above the hub between both heads.
    names = [(where, text, col) for where, _, text, col in entries if text and "shared.bin" in text]
    assert len(names) == 1, "the shared file name is drawn exactly once"
    nrect, _, ncol = names[0]
    assert close(nrect.center().x(), hub.x(), 2.0)
    assert ncol == theme.color("text_bright"), "the centred file name is bright"
    assert close(nrect.top(), expected_top - 28, 2.0), "the name line sits above the heads"
    # The scrim box stays behind the heads' text.
    scrim = theme.tint("scrim", 235).rgba()
    assert (lrect, scrim) in rec.rects
    assert (rrect, scrim) in rec.rects


def test_panel_heads_renamed_copies_carry_the_file_name(qapp, monkeypatch):
    """Renamed copies: each head gets the [L]/[R] folder line and the file
    name as a second line under it (still above its side's buttons), and the
    centred name is dropped."""
    view = _paint_view(qapp)
    _panel_scene(view, differing=True)
    entries, _rec = _paint_panel_recorded(view, monkeypatch)
    hub = view.panel["body"][0]
    fm_h = QFontMetrics(spleen(16)).height()
    head_h = 2 * fm_h + 8
    expected_top = min(hub.y() - BR - head_h - 12, 800 - view.FOOT - head_h - 2)

    heads = [(where, text, col) for where, flags, text, col in entries
             if isinstance(where, QRectF) and abs(where.top() - (expected_top + 4)) <= 2]
    assert [t for _, t, _ in heads] == ["[L] a", "[R] b"], "each head line: [L]/[R] + folder"
    lrect, rrect = heads[0][0], heads[1][0]
    assert close(lrect.center().x(), hub.x() - DIST, 2.0), "left head x"
    assert close(rrect.center().x(), hub.x() + DIST, 2.0), "right head x"
    assert [c for _, _, c in heads] == [theme.color("head_lit"), theme.color("text_faint")]

    # The second line under each head is that side's file name.
    second = [(where, text) for where, flags, text, col in entries
              if isinstance(where, QRectF) and text in ("shared.bin", "renamed.bin")
              and abs(where.top() - (expected_top + 4 + fm_h)) <= 2]
    assert sorted(t for _, t in second) == ["renamed.bin", "shared.bin"]
    assert sum(bool(text and ("shared.bin" in text or "renamed.bin" in text))
               for _, _, text, _ in entries) == 2
    for where, text in second:
        if text == "shared.bin":
            assert close(where.center().x(), hub.x() - DIST, 2.0)
        else:
            assert close(where.center().x(), hub.x() + DIST, 2.0)

    # The centred name line is dropped: nothing in its place above the heads.
    centred = [where for where, flags, text, col in entries
               if isinstance(where, QRectF) and abs(where.top() - (expected_top - 28)) <= 2]
    assert centred == [], "no centred name line for renamed copies"


# --------------------------------------------------------------------------- #
# 2. the loose-files cloud carries the opened folder's name                   #
# --------------------------------------------------------------------------- #


def test_loose_cloud_is_labelled_with_the_folder_name(qapp, tmp_path, monkeypatch):
    root = tmp_path / "loose"
    (root / "data").mkdir(parents=True)
    (root / "data" / "d1.bin").write_bytes(b"x" * (3 << 20))
    (root / "data" / "d2.bin").write_bytes(b"x" * (2 << 20))
    (root / "top.bin").write_bytes(b"y" * (5 << 20))
    (root / "top2.bin").write_bytes(b"y" * (1 << 20))
    db = str(tmp_path / "loose.sqlite")
    scan(str(root), db).close()
    monkeypatch.setattr(shortcuts, "settings_path", lambda: tmp_path / "settings.json")
    v = clouds.CloudView(db)
    for timer in v.findChildren(QTimer):
        timer.stop()
    try:
        # The root scene is built on the loader thread and installed by the
        # tick: pump until it lands.
        _pump_until(v, qapp, lambda: bool(v.clouds))
        # At the scan root: the loose cloud carries the root folder's name.
        root_name = v.con.execute("SELECT name FROM entries WHERE path = ''").fetchone()[0]
        loose = next(c for c in v.clouds if c.kind == "loose")
        assert loose.name == f"{root_name} (files)"
        # One level down: the loose cloud carries the opened folder's own name.
        data_id = v.con.execute("SELECT id FROM entries WHERE path = 'data'").fetchone()[0]
        v.open_folder(data_id)
        _pump_until(v, qapp, lambda: v.folder_id == data_id)
        loose = next(c for c in v.clouds if c.kind == "loose")
        assert loose.name == "data (files)"
    finally:
        v.search_stop()
        v.loader.stop()
        v.close()


# --------------------------------------------------------------------------- #
# 3. the context menu: open file / open folder first, copy path kept          #
# --------------------------------------------------------------------------- #


def _menu_view(qapp, mode: str, cloud: Cloud):
    """A bare view whose right-click target is ``cloud``: ``dot`` (its first
    file), ``group`` (its first subfolder bubble) or ``cloud`` (itself)."""
    view = _paint_view(qapp)
    view.live_scan = False
    view.loader = object()  # this menu represents a bound snapshot
    view.hover_link = -1
    view.hover_dot = None
    view.hover_cloud = -1
    view.hover_group = None
    view.toast = None
    view.clouds = [cloud]
    if mode == "dot":
        view.hover_dot = (0, 0)
    elif mode == "group":
        view.hover_cloud, view.hover_group = 0, (0, 0)
    else:
        view.hover_cloud = 0
    return view


def _open_menu(view, monkeypatch) -> QMenu:
    """Run ``_context_menu`` for a right click with the QMenu's exec swallowed;
    the created menu (actions intact) is returned."""
    created = []

    class MenuSpy(QMenu):
        def __init__(self, *args, **kwargs):
            # No parent: a __new__-built view has no Qt base __init__, so the
            # parent link would be rejected; the menu is never shown anyway.
            super().__init__()
            created.append(self)

        def exec(self, *args, **kwargs):      # noqa: A003 - swallow the popup on purpose
            return True

    monkeypatch.setattr(cloud_input, "QMenu", MenuSpy)
    event = QMouseEvent(QEvent.Type.MouseButtonPress, QPointF(50, 50), QPointF(50, 50),
                        Qt.RightButton, Qt.RightButton, Qt.KeyboardModifier.NoModifier)
    assert view._context_menu(event) is True
    assert len(created) == 1
    return created[0]


def test_context_menu_file_cell_opens_file_first(qapp, monkeypatch):
    """A right click on a file cell: ``open file`` leads the menu (copy path
    kept, ``Delete…`` offered), and the action hands the path to
    ``os.startfile``."""
    c = Cloud(None, "files", "", 0, 0, 0, "loose")
    d = Dot("shared.bin", "a/shared.bin", 5 * MB, 0)
    c.dots = [d]
    view = _menu_view(qapp, "dot", c)
    menu = _open_menu(view, monkeypatch)
    labels = [a.text() for a in menu.actions()]
    assert labels[0] == "open file"
    assert "copy path" in labels and labels.index("copy path") > labels.index("open file")
    assert "copy name" in labels
    assert "Delete…" in labels

    calls = []
    monkeypatch.setattr(os, "startfile", lambda p: calls.append(p))
    menu.actions()[0].trigger()
    assert calls == [view._abs(d)], "open file hands the path to os.startfile"
    assert view.toast is None


def test_context_menu_folder_uses_open_folder(qapp, monkeypatch):
    """A right click on a folder (cloud or subfolder group) offers
    ``open folder`` first, with ``copy path`` kept and ``Delete…`` offered."""
    c = Cloud(7, "a", "a", 10 * MB, 2, 0, "dir")
    menu = _open_menu(_menu_view(qapp, "cloud", c), monkeypatch)
    labels = [a.text() for a in menu.actions()]
    assert labels[0] == "open folder"
    assert "copy path" in labels
    assert "Delete…" in labels

    g = Group(8, "sub", "a/sub", 1 * MB, 1)
    c2 = Cloud(9, "a", "a", 10 * MB, 2, 1, "dir")
    c2.groups = [g]
    labels = [a.text() for a in _open_menu(_menu_view(qapp, "group", c2), monkeypatch).actions()]
    assert labels[0] == "open folder"


def test_context_menu_open_failure_becomes_a_toast(qapp, monkeypatch):
    c = Cloud(None, "files", "", 0, 0, 0, "loose")
    d = Dot("locked.bin", "locked.bin", 5 * MB, 0)
    c.dots = [d]
    view = _menu_view(qapp, "dot", c)
    menu = _open_menu(view, monkeypatch)

    def boom(path):
        raise OSError(5, "access denied", path)

    monkeypatch.setattr(os, "startfile", boom)
    menu.actions()[0].trigger()
    assert view.toast is not None
    assert view.toast[0].startswith("could not open"), view.toast[0]
