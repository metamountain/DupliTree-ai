"""Offscreen tests for the instant search overlay (duplitree.ui.cloud_search).

No OpenGL context is created and no window is shown (the suite runs on the
offscreen platform, see ``conftest.py``).  Coverage:

* the query worker: capped (30 rows) and size-sorted results on its own
  read-only connection, case-insensitive LIKE on the name, escaped LIKE
  wildcards, keystrokes coalesced by the 80 ms debounce window into one
  query for the newest term;
* the UI thread never runs search SQL - typing is watched through a spy on
  the view's scene connection, and the rows still arrive (from the worker);
* opening with Ctrl+F, "/" or the first typed letter, Esc clearing and
  closing (search first, then the panel, then zoom out), Up/Down walking
  the selection, Enter with no hits;
* the overlay paint: the field line top centre, the semi-transparent rows
  over the scene (full and hot only for the selected row), the folder's
  trailing "/", and the "+N more · refine" line above 30 hits;
* Enter on a hit in another folder: that folder is open and the camera
  rests with the hit at the viewport centre (+/- 2 px), after the ~350 ms
  smootherstep flight driven on a simulated clock (the loader and the
  search worker keep their real-time sleeps);
* a frame of the overlay is grabbed offscreen into ``tmp/night/29-search.png``
  by ``tmp/night/29-grab-search.py`` (same recipe as ``27-grab-help.py``).
"""
from __future__ import annotations

import queue
import sqlite3
import threading
import time

import pytest
from PySide6.QtCore import QEvent, QPointF, Qt, QTimer
from PySide6.QtGui import QKeyEvent, QMouseEvent, QColor, QImage, QPainter

from duplitree.snapshot import scan
from duplitree.ui import clouds, shortcuts, theme
from duplitree.ui import cloud_search
from duplitree.ui.cloud_search import SearchHit, _SearchWorker
from duplitree.ui.style import font as spleen
from tests.ui_helpers import _make_empty_db

MB = 1 << 20


def close(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol


def key_event(key: int, *modifiers, text: str = "") -> QKeyEvent:
    mods = Qt.KeyboardModifier.NoModifier
    for m in modifiers:
        mods = mods | m
    return QKeyEvent(QEvent.Type.KeyPress, key, mods, text)


def _make_hit_db(path, name: str, sizes) -> None:
    """A root with one loose file per entry of ``sizes`` (all named ``name``)."""
    con = sqlite3.connect(str(path))
    con.executescript(
        "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT); "
        "CREATE TABLE entries (id INTEGER PRIMARY KEY, name TEXT, path TEXT, "
        "parent_id INTEGER, is_dir INTEGER, size INTEGER, mtime REAL); "
        "CREATE TABLE stats (entry_id INTEGER PRIMARY KEY, bytes INTEGER, "
        "files INTEGER, subfolders INTEGER); "
        "INSERT INTO meta VALUES ('root', 'hits'); "
        "INSERT INTO entries VALUES (1, 'hits', '', NULL, 1, 0, 0); ")
    con.execute("INSERT INTO stats VALUES (1, ?, ?, 0)", (sum(sizes), len(sizes)))
    for i, size in enumerate(sizes, start=2):
        con.execute(
            "INSERT INTO entries VALUES (?, ?, ?, ?, 0, ?, 0)",
            (i, name, f"{name}{i - 2}", 1, size))
    con.commit()
    con.close()


@pytest.fixture
def view(qapp, tmp_path, monkeypatch):
    """A real CloudView over an empty scan, never shown: the loader and the
    tick timer are stopped right away; the settings store is redirected; the
    search worker is stopped on teardown."""
    monkeypatch.setattr(shortcuts, "settings_path", lambda: tmp_path / "settings.json")
    db = tmp_path / "empty.sqlite"
    _make_empty_db(db)
    v = clouds.CloudView(str(db))
    v.loader.stop()
    for timer in v.findChildren(QTimer):
        timer.stop()
    v.resize(1280, 800)
    yield v
    v.search_stop()
    v.loader.stop()
    v.close()


class SimClock:
    """Stands in for ``time.monotonic`` for the view's camera, the search
    flight and the physics; the loader and the search worker keep their
    real-time sleeps (``time.sleep`` is left untouched)."""

    def __init__(self, start: float) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def step(self, dt: float = 1.0 / 60.0) -> None:
        self.now += dt


def make_search_view(qapp) -> "clouds.CloudView":
    """A CloudView without ``__init__`` (no GL context, no threads, no DB)
    with just enough state for the overlay painters to run on a QImage."""
    view = clouds.CloudView.__new__(clouds.CloudView)
    view.width = lambda: 1280
    view.height = lambda: 800
    view._dpr = 1
    view.font = spleen(16)
    view.font_small = spleen(16)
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
    view.panel = None
    view.root_dir = ""
    view.folder_path = ""
    view.glow = {}
    view.search_open = True
    view.search_text = "shared"
    view.search_rows = []
    view.search_total = 0
    view.search_sel = 0
    view.search_gen = 0
    view.search_rects = []
    view.search_field_rect = None
    view.search_pending = None
    view.search_fly = None
    view.search_cam = None
    view.search_pulse = None
    return view


class RecordingPainter:
    """A thin proxy over a real QPainter that records opacity and pen calls,
    so a paint can be checked for its alpha and colour choices."""

    def __init__(self, qp: QPainter):
        self._qp = qp
        self.opacities: list[float] = []
        self.pens: list[QColor] = []

    def opacity(self) -> float:
        return self._qp.opacity()

    def setOpacity(self, v) -> None:
        self.opacities.append(v)
        self._qp.setOpacity(v)

    def setPen(self, pen) -> None:
        self.pens.append(pen if isinstance(pen, QColor) else None)
        self._qp.setPen(pen)

    def setBrush(self, brush) -> None:
        self._qp.setBrush(brush)

    def setFont(self, font) -> None:
        self._qp.setFont(font)

    def drawRect(self, rect) -> None:
        self._qp.drawRect(rect)


# --------------------------------------------------------------------------- #
# the query worker                                                            #
# --------------------------------------------------------------------------- #


def test_worker_returns_capped_size_sorted_rows(tmp_path):
    db = tmp_path / "hits.sqlite"
    sizes = [100 * (i + 1) for i in range(40)]
    _make_hit_db(db, "shared", sizes)
    out = queue.Queue()
    worker = _SearchWorker(str(db), out)
    worker.start()
    try:
        worker.request("shared")
        gen, term, rows, total = out.get(timeout=30)
        assert gen == 1 and term == "shared"
        assert total == 40
        assert len(rows) == 30 == _SearchWorker.LIMIT, "capped at 30 rows"
        # size descending: the 30 biggest of the 40
        assert [r.size for r in rows] == sorted(sizes, reverse=True)[:30]
        assert all(isinstance(r, SearchHit) and not r.is_dir for r in rows)
        assert {r.name for r in rows} == {"shared"}
    finally:
        worker.stop()
        worker.join(timeout=15.0)
        assert not worker.is_alive()


def test_worker_search_is_case_insensitive_and_ignores_other_names(tmp_path):
    db = tmp_path / "ci.sqlite"
    _make_hit_db(db, "SHARED", [10, 20])
    # a file that only contains the term's letters split up must not match
    con = sqlite3.connect(str(db))
    con.execute("INSERT INTO entries VALUES (4, 's_h_a_r', 's_h_a_r', 1, 0, 5, 0)")
    con.commit()
    con.close()
    out = queue.Queue()
    worker = _SearchWorker(str(db), out)
    worker.start()
    try:
        worker.request("shared")          # lowercase term against "SHARED"
        _gen, _term, rows, total = out.get(timeout=30)
        assert total == 2
        assert [r.name for r in rows] == ["SHARED", "SHARED"]
    finally:
        worker.stop()
        worker.join(timeout=15.0)


def test_search_worker_recovers_after_open_failure_and_casefolds_unicode(tmp_path):
    db = tmp_path / "missing.sqlite"
    out = queue.Queue()
    worker = _SearchWorker(str(db), out)
    worker.start()
    try:
        worker.request("ärger im")
        assert out.get(timeout=5)[2:] == ([], 0)
        _make_hit_db(db, "ÄRGER IM Büro", [10])
        worker.request("ärger im")
        _, _, rows, total = out.get(timeout=5)
        assert total == 1 and rows[0].name == "ÄRGER IM Büro"
    finally:
        worker.stop()
        worker.join(timeout=5)


def test_worker_escapes_like_wildcards(tmp_path):
    """'%' and '_' in the term are literals: '50%' matches only a name that
    really contains '50%', not every name with '50' in it."""
    db = tmp_path / "wild.sqlite"
    con = sqlite3.connect(str(db))
    con.executescript(
        "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT); "
        "CREATE TABLE entries (id INTEGER PRIMARY KEY, name TEXT, path TEXT, "
        "parent_id INTEGER, is_dir INTEGER, size INTEGER, mtime REAL); "
        "CREATE TABLE stats (entry_id INTEGER PRIMARY KEY, bytes INTEGER, "
        "files INTEGER, subfolders INTEGER); "
        "INSERT INTO meta VALUES ('root', 'wild'); "
        "INSERT INTO entries VALUES (1, 'wild', '', NULL, 1, 0, 0); "
        "INSERT INTO stats VALUES (1, 0, 0, 0); "
        "INSERT INTO entries VALUES (2, 'a50%.bin', 'a50%.bin', 1, 0, 11, 0); "
        "INSERT INTO entries VALUES (3, 'a50z.bin', 'a50z.bin', 1, 0, 22, 0); "
        "INSERT INTO entries VALUES (4, 'x_1.bin', 'x_1.bin', 1, 0, 33, 0)")
    con.commit()
    con.close()
    out = queue.Queue()
    worker = _SearchWorker(str(db), out)
    worker.start()
    try:
        worker.request("50%")
        _gen, _term, rows, total = out.get(timeout=30)
        assert total == 1 and [r.name for r in rows] == ["a50%.bin"]
        worker.request("_1")
        _gen, _term, rows, total = out.get(timeout=30)
        assert total == 1 and [r.name for r in rows] == ["x_1.bin"]
    finally:
        worker.stop()
        worker.join(timeout=15.0)


def test_worker_coalesces_keystrokes_to_the_newest_term(tmp_path):
    """Keystrokes inside the debounce window collapse into one query for the
    final word; the view only ever receives that delivery."""
    db = tmp_path / "coalesce.sqlite"
    _make_hit_db(db, "shared", [10, 20, 30])
    out = queue.Queue()
    worker = _SearchWorker(str(db), out)
    worker.start()
    try:
        t0 = time.monotonic()
        for term in ("s", "sh", "sha", "shared"):
            worker.request(term)
            assert time.monotonic() - t0 < 0.2, "all keystrokes land inside the window"
        gen, term, rows, total = out.get(timeout=30)
        assert term == "shared" and total == 3 and len(rows) == 3
        wall = time.perf_counter()
        while time.perf_counter() - wall < 2.0:
            try:
                out.get_nowait()
                pytest.fail("no further delivery may follow the coalesced query")
            except queue.Empty:
                time.sleep(0.02)
    finally:
        worker.stop()
        worker.join(timeout=15.0)


def test_stale_delivery_is_dropped_by_the_view(view):
    """A result of a term the user already typed over must not replace the
    rows of the newest query (newest query wins)."""
    view.search_open = True
    view.search_text = "s"
    gen1 = view.search_worker.request("s")
    view.search_text = "shared"
    gen2 = view.search_worker.request("shared")
    assert gen2 > gen1
    view.search_gen = gen2                      # the view remembers only the newest
    view._search_delivery(gen1, "s", [SearchHit(3, 1, "s-file", "s-file", 1, False)], 1)
    assert view.search_rows == [], "a stale delivery must be dropped"
    rows = [SearchHit(2, 1, "shared0", "shared0", 10, False)]
    view._search_delivery(gen2, "shared", rows, 1)
    assert view.search_rows == rows


# --------------------------------------------------------------------------- #
# opening, keys, Esc order                                                    #
# --------------------------------------------------------------------------- #


def test_ctrl_f_and_slash_open_the_field(view):
    assert view.search_open is False
    view.keyPressEvent(key_event(int(Qt.Key_F), Qt.ControlModifier))
    assert view.search_open is True and view.search_text == ""
    view._search_close()
    view.keyPressEvent(key_event(int(Qt.Key_Slash)))
    assert view.search_open is True and view.search_text == ""
    view._search_close()
    # '?' (Shift+/) is the help binding, not the search opener
    view.keyPressEvent(key_event(int(Qt.Key_Slash), Qt.ShiftModifier))
    assert view.search_open is False and view.help_open is True
    view._close_help()


def test_first_typed_letter_opens_the_field(view):
    view.keyPressEvent(key_event(ord("a"), text="a"))
    assert view.search_open is True and view.search_text == "a"
    view.keyPressEvent(key_event(ord("b"), text="b"))
    assert view.search_text == "ab"
    # control keys are not typed into the field
    view.keyPressEvent(key_event(int(Qt.Key_F3)))
    assert view.search_text == "ab"


def test_first_letter_is_swallowed_by_the_help_overlay_and_the_panel(view):
    view.help_open = True
    view.keyPressEvent(key_event(ord("a"), text="a"))
    assert view.search_open is False and view.help_open is True
    view.help_open = False
    view.panel = {"cancel": False}
    view.keyPressEvent(key_event(ord("a"), text="a"))
    assert view.search_open is False
    view.panel = None
    view.keyPressEvent(key_event(ord("a"), text="a"))
    assert view.search_open is True and view.search_text == "a"


def test_esc_closes_the_search_before_the_panel_and_zoom_out(view, monkeypatch):
    calls = []
    monkeypatch.setattr(view, "go_up", lambda: calls.append("go_up"))
    view.search_open = True
    view.panel = {"cancel": False}
    view.keyPressEvent(key_event(int(Qt.Key_Escape)))
    assert view.search_open is False and view.panel is not None and calls == []
    view.keyPressEvent(key_event(int(Qt.Key_Escape)))
    assert view.panel is None and calls == []
    view.keyPressEvent(key_event(int(Qt.Key_Escape)))
    assert calls == ["go_up"]


def test_esc_clears_the_field(view):
    view.search_open = True
    view.search_text = "shared"
    view.keyPressEvent(key_event(int(Qt.Key_Escape)))
    assert view.search_open is False and view.search_text == ""
    # Ctrl+F closes but keeps the term, so the next Ctrl+F shows it again
    view.search_open = True
    view.search_text = "shared"
    view.keyPressEvent(key_event(int(Qt.Key_F), Qt.ControlModifier))
    assert view.search_open is False and view.search_text == "shared"
    view.keyPressEvent(key_event(int(Qt.Key_F), Qt.ControlModifier))
    assert view.search_open is True and view.search_text == "shared"


def test_backspace_and_arrow_selection(view):
    view.search_open = True
    view.search_text = "abc"
    view.search_rows = [SearchHit(i, 1, f"r{i}", f"r{i}", i, False) for i in range(3)]
    view.keyPressEvent(key_event(int(Qt.Key_Backspace)))
    assert view.search_text == "ab"
    assert not view.search_rows
    rows = [SearchHit(i, 1, f"ab{i}", f"ab{i}", i, False) for i in range(3)]
    view._search_delivery(view.search_gen, "ab", rows, 3)
    view.keyPressEvent(key_event(int(Qt.Key_Down)))
    assert view.search_sel == 1
    view.keyPressEvent(key_event(int(Qt.Key_Down)))
    assert view.search_sel == 2, "the selection clamps at the last row"
    view.keyPressEvent(key_event(int(Qt.Key_Up)))
    assert view.search_sel == 1
    view.keyPressEvent(key_event(int(Qt.Key_Up)))
    view.keyPressEvent(key_event(int(Qt.Key_Up)))
    assert view.search_sel == 0, "the selection clamps at the first row"


def test_enter_with_no_hits_closes_the_field(view):
    view.search_open = True
    view.search_rows = []
    view.keyPressEvent(key_event(int(Qt.Key_Return)))
    assert view.search_open is False


def test_typing_space_invalidates_a_stale_row_before_enter(view, monkeypatch):
    view.search_open = True
    view.search_text = "shared"
    view.search_rows = [SearchHit(2, 1, "shared.bin", "shared.bin", 1, False)]
    monkeypatch.setattr(view, "_search_pick", lambda _: pytest.fail("a stale row was selected"))
    view.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Space, Qt.NoModifier, " "))
    view.keyPressEvent(key_event(int(Qt.Key_Return)))
    assert view.search_text == "shared "
    assert view.search_open and not view.search_rows


def test_wheel_is_swallowed_while_the_search_is_open(view, monkeypatch):
    calls = []
    monkeypatch.setattr(view, "go_up", lambda: calls.append("go_up"))

    class AngleDelta:
        def y(self):
            return -120

    class Wheel:
        def angleDelta(self):
            return AngleDelta()

    view.search_open = True
    view.hover_cloud = -1
    view.wheelEvent(Wheel())
    assert calls == []
    view._search_close()
    view.wheelEvent(Wheel())
    assert calls == ["go_up"]


def test_typing_runs_no_sql_on_the_main_thread(view, tmp_path, qapp):
    """Keystrokes only enqueue terms for the worker; the view's own scene
    connection is not touched by the search, yet the rows still arrive."""
    db = tmp_path / "sql.sqlite"
    _make_hit_db(db, "shared", [1 * MB, 2 * MB, 3 * MB])
    view.search_rebind(str(db))

    # A read-only sqlite3.Connection does not take attributes, so the view's
    # scene connection is wrapped in a spy that records every execute call
    # with the thread that made it.
    calls: list[tuple[int, str]] = []
    real = view.con

    class ConSpy:
        def execute(self, sql, *args):
            calls.append((threading.get_ident(), sql))
            return real.execute(sql, *args)

        def __getattr__(self, name):
            return getattr(real, name)

    view.con = ConSpy()
    main = threading.get_ident()
    view.search_open = True
    for ch in "shared":
        view.keyPressEvent(key_event(ord(ch), text=ch))
        qapp.processEvents()
    wall = time.perf_counter()
    while view.search_rows == [] and time.perf_counter() - wall < 15.0:
        time.sleep(0.02)
        qapp.processEvents()
        view._tick()
    assert view.search_rows, "the worker's rows must arrive"
    assert [ident for ident, _sql in calls if ident == main] == [], \
        "typing must not run SQL on the UI thread"


# --------------------------------------------------------------------------- #
# the overlay paint: field, rows, "+N more"                                   #
# --------------------------------------------------------------------------- #


def test_overlay_paints_field_top_centre_and_rows(qapp, monkeypatch):
    view = make_search_view(qapp)
    view.search_rows = [
        SearchHit(2, 1, "shared-a.png", "a/shared-a.png", 5 * MB, False),
        SearchHit(3, 1, "shared-b", "b/shared-b", 10 * MB, True),
    ]
    view.search_total = 2
    lines = []

    def spy(qp, where, a, b=None):
        lines.append(a)

    monkeypatch.setattr(view, "_text", spy)
    img = QImage(1280, 800, QImage.Format_ARGB32_Premultiplied)
    qp = QPainter(img)
    try:
        view._paint_search(qp)
    finally:
        qp.end()
    assert "search:  " in lines and "shared" in "".join(lines)
    # the folder hit is marked with a trailing "/", the file hit is not
    assert "shared-b/" in lines
    assert "  a  5.0 MB" in lines                      # the dim folder path segment + size
    assert any(l.endswith("MB") for l in lines)        # human-readable sizes (may be elided)
    # the field is a one-line, top-centre control, no box around it
    rect = view.search_field_rect
    assert rect is not None and abs(rect.center().x() - 640) < 60
    assert rect.top() < 40 and rect.height() < 40
    # every hit row got a hit rect (for the click) and nothing else did
    assert [i for _r, i in view.search_rects] == [0, 1]


def test_overlay_rows_are_semitransparent_except_the_selected_one(qapp, monkeypatch):
    view = make_search_view(qapp)
    view.search_rows = [
        SearchHit(2, 1, "shared-a.png", "a/shared-a.png", 5 * MB, False),
        SearchHit(3, 1, "shared-b.png", "b/shared-b.png", 10 * MB, False),
    ]
    view.search_total = 2
    view.search_sel = 0
    monkeypatch.setattr(view, "_text", lambda qp, where, a, b=None: None)
    img = QImage(1280, 800, QImage.Format_ARGB32_Premultiplied)
    qp = QPainter(img)
    rec = RecordingPainter(qp)
    try:
        view._paint_search(rec)
    finally:
        qp.end()
    # the resting rows draw at the semi-transparent level, the selection at full
    assert cloud_search.CloudSearch.REST_ALPHA / 255.0 in rec.opacities
    assert 1.0 in rec.opacities
    # the selected row's ink is the theme's hot colour, the others the bright text
    pens = [p.rgba() for p in rec.pens if p is not None]
    assert theme.color("hot").rgba() in pens
    assert theme.color("text_bright").rgba() in pens


def test_overlay_more_line_appears_above_30_hits(qapp, monkeypatch):
    view = make_search_view(qapp)
    # short names: they fit the name column unelided, so the count is exact
    view.search_rows = [SearchHit(i, 1, f"hit{i:02d}", f"s/hit{i:02d}",
                                  1000, False) for i in range(30)]
    view.search_total = 45
    lines = []

    def spy(qp, where, a, b=None):
        lines.append(a)

    monkeypatch.setattr(view, "_text", spy)
    img = QImage(1280, 800, QImage.Format_ARGB32_Premultiplied)
    qp = QPainter(img)
    try:
        view._paint_search(qp)
    finally:
        qp.end()
    assert "+15 more · refine" in lines, "45 hits - 30 shown = the +15 line"
    assert sum(1 for l in lines if l.startswith("hit")) == 30


def test_overlay_paints_nothing_when_closed(qapp, monkeypatch):
    view = make_search_view(qapp)
    view.search_open = False
    lines = []
    monkeypatch.setattr(view, "_text", lambda qp, where, a, b=None: lines.append(a))
    img = QImage(1280, 800, QImage.Format_ARGB32_Premultiplied)
    qp = QPainter(img)
    try:
        view._paint_search(qp)
    finally:
        qp.end()
    assert lines == [] and view.search_rects == [] and view.search_field_rect is None


def test_row_click_picks_and_outside_click_closes(qapp, monkeypatch):
    view = make_search_view(qapp)
    view.folder_id = 999                       # somewhere else: the pick navigates
    view.search_rows = [
        SearchHit(2, 1, "shared-a.png", "a/shared-a.png", 5 * MB, False),
        SearchHit(3, 1, "shared-b.png", "b/shared-b.png", 10 * MB, False),
    ]
    picked = []
    view.navigate = lambda target, push=True: picked.append(target)
    # paint once so the hit rects exist, then drive the clicks on them
    monkeypatch.setattr(view, "_text", lambda qp, where, a, b=None: None)
    img = QImage(1280, 800, QImage.Format_ARGB32_Premultiplied)
    qp = QPainter(img)
    try:
        view._paint_search(qp)
    finally:
        qp.end()
    row0, row1 = view.search_rects
    # a click on a row closes the search and navigates to the hit's parent
    assert view._search_click(row1[0].center()) is True
    assert view.search_open is False
    assert picked == [1] and row1[1] == 1
    # a click on the field keeps it open, a click elsewhere closes it; one
    # more paint of the reopened overlay rebuilds the field rect
    view.search_open = True
    qp = QPainter(img)
    try:
        view._paint_search(qp)
    finally:
        qp.end()
    assert view.search_field_rect is not None
    assert view._search_click(view.search_field_rect.center()) is True
    assert view.search_open is True
    assert view._search_click(QPointF(10.0, 10.0)) is True
    assert view.search_open is False


def test_mouse_move_over_a_row_selects_it(view, monkeypatch):
    view.search_open = True
    view.search_rows = [SearchHit(2, 1, "r0", "r0", 1, False),
                        SearchHit(3, 1, "r1", "r1", 1, False)]
    from PySide6.QtCore import QRectF
    view.search_rects = [(QRectF(0, 0, 100, 20), 0), (QRectF(0, 24, 100, 20), 1)]
    view.mouseMoveEvent(QMouseEvent(
        QEvent.Type.MouseMove, QPointF(50, 30), QPointF(50, 30),
        Qt.NoButton, Qt.NoButton, Qt.KeyboardModifier.NoModifier))
    view._update_hover()
    assert view.search_sel == 1
    view.mouseMoveEvent(QMouseEvent(
        QEvent.Type.MouseMove, QPointF(50, 10), QPointF(50, 10),
        Qt.NoButton, Qt.NoButton, Qt.KeyboardModifier.NoModifier))
    view._update_hover()
    assert view.search_sel == 0


# --------------------------------------------------------------------------- #
# Enter on a hit in another folder: navigate, fly to, centre (+/- 2 px)       #
# --------------------------------------------------------------------------- #


def test_search_enter_navigates_and_centers_the_hit(qapp, tmp_path, monkeypatch):
    root = tmp_path / "arch"
    (root / "a").mkdir(parents=True)
    (root / "b").mkdir()
    (root / "a" / "shared.png").write_bytes(b"x" * (3 << 20))
    (root / "b" / "shared.png").write_bytes(b"x" * (5 << 20))
    db = str(tmp_path / "arch.sqlite")
    scan(str(root), db).close()

    monkeypatch.setattr(shortcuts, "settings_path", lambda: tmp_path / "settings.json")
    clock = SimClock(time.monotonic() + 100.0)
    monkeypatch.setattr(clouds.time, "monotonic", clock)
    v = clouds.CloudView(db)
    for timer in v.findChildren(QTimer):
        timer.stop()
    v.resize(1280, 800)
    try:
        # The root scene must be on screen before the search can aim anywhere
        # (the loader thread runs on real time and fills it while we tick).
        wall = time.perf_counter()
        # folder_id is None until the loader-built root scene installs (F6).
        while (v.folder_id is None or not all(c.loaded for c in v.clouds)) \
                and time.perf_counter() - wall < 30.0:
            clock.step()
            v._tick()
            time.sleep(0.02)
            qapp.processEvents()
        assert v.clouds and all(c.loaded for c in v.clouds)
        a_id = v.con.execute(
            "SELECT id FROM entries WHERE path = 'a'").fetchone()[0]

        # Type the query: every keystroke only enqueues a term for the worker.
        v.keyPressEvent(key_event(int(Qt.Key_F), Qt.ControlModifier))
        assert v.search_open is True
        for ch in "shared":
            v.keyPressEvent(key_event(ord(ch), text=ch))
        clock.now += 0.2                          # past the 80 ms debounce window
        wall = time.perf_counter()
        while v.search_rows == [] and time.perf_counter() - wall < 15.0:
            clock.step()
            v._tick()
            time.sleep(0.02)
            qapp.processEvents()
        assert [r.path for r in v.search_rows] == ["b/shared.png", "a/shared.png"], \
            "size descending: b (5 MB) before a (3 MB)"
        assert v.search_total == 2
        # The hit in the OTHER folder is the second row.
        v.keyPressEvent(key_event(int(Qt.Key_Down)))
        v.keyPressEvent(key_event(int(Qt.Key_Return)))
        assert v.search_open is False
        assert v.search_pending is not None

        # Drive the navigation and the flight to rest on the simulated clock;
        # the loader keeps its real-time clock for the scene deliveries.
        def settled() -> bool:
            return (v.search_fly is None and v.search_pulse is None
                    and v.search_pending is None and v.search_cam is not None
                    and v.zoom is None and v.morph is None and v._pending_nav is None
                    and all(c.loaded for c in v.clouds))
        wall = time.perf_counter()
        while not settled() and time.perf_counter() - wall < 30.0:
            clock.step()
            v._tick()
            time.sleep(0.005)
            qapp.processEvents()
        assert settled(), "the flight must finish, not time out"
        assert v.folder_id == a_id, "the hit's parent folder is open"

        # The camera rests with the hit at the viewport centre (+/- 2 px).  The
        # file sits in the loose-file cloud of folder a (its id is None; the
        # folder is the scene itself, not a cloud inside it).
        s, ox, oy = v._fit()
        c = next(cc for cc in v.clouds
                 for d in cc.dots if d.path == "a/shared.png" and not d.dust)
        dot = next(d for d in c.dots if d.path == "a/shared.png" and not d.dust)
        cx, cy = ox + (c.x + dot.x) * s, oy + (c.y + dot.y) * s
        assert close(cx, v.width() / 2.0, 2.0), f"camera x off by {abs(cx - 640):.2f} px"
        assert close(cy, v.height() / 2.0, 2.0), f"camera y off by {abs(cy - 400):.2f} px"
        # The landing camera is sticky: a plain fit of the scene would not sit there.
        assert v.search_cam is not None
        assert v.search_cam[2] != v._fit_all()[0]
    finally:
        v.search_stop()
        v.loader.stop()
        v.close()


def test_search_pick_in_the_current_folder_needs_no_navigation(view, monkeypatch):
    """A hit whose parent is the folder we are in: the pick closes the search
    and arms the fly-to without touching the navigation stacks."""
    view.folder_id = 1
    view.parent_id = None
    view.back_stack = [9]
    view.search_open = True
    view.search_rows = [SearchHit(7, 1, "loose.bin", "loose.bin", 1 << 20, False)]
    view.navigate_called = []
    monkeypatch.setattr(view, "navigate",
                        lambda target, push=True: view.navigate_called.append(target))
    view._search_pick(0)
    assert view.search_open is False
    assert view.navigate_called == []
    assert view.back_stack == [9]
    hit, _armed = view.search_pending
    assert hit.id == 7


def test_search_pick_navigates_to_the_parent_folder(view, monkeypatch):
    view.folder_id = 1
    view.search_open = True
    view.search_rows = [SearchHit(9, 42, "elsewhere.png", "deep/elsewhere.png",
                                  1 << 20, False)]
    calls = []
    monkeypatch.setattr(view, "navigate", lambda target, push=True: calls.append(target))
    view._search_pick(0)
    # the hit is elsewhere: the pick goes to its parent folder (the stub records
    # the call; the history stacks are only touched by the real navigate)
    assert calls == [42]


def test_pick_gives_up_when_the_hit_never_lands(view):
    """A hit the scene never shows (e.g. the root) must not hold the pending
    state past the timeout: the fly-to simply never starts."""
    view.search_pending = (SearchHit(1, None, "root", "", 0, True), 990.0)
    view._search_anim(1000.0)              # now - armed = 10 s > 3 s: give up
    assert view.search_pending is None
    assert view.search_fly is None


# --------------------------------------------------------------------------- #
# the binding table carries the search keys                                   #
# --------------------------------------------------------------------------- #


def test_the_binding_table_lists_the_search_keys():
    search = next(b for b in shortcuts.BINDINGS if b.id == "search")
    assert (int(Qt.Key_F), frozenset({Qt.ControlModifier.value})) in search.codes
    assert (int(Qt.Key_Slash), frozenset()) in search.codes
    assert shortcuts.action_for(key_event(int(Qt.Key_F), Qt.ControlModifier)) == "search"
    assert shortcuts.action_for(key_event(int(Qt.Key_Slash))) == "search"
    # '?' stays the help binding
    assert shortcuts.action_for(key_event(int(Qt.Key_Slash), Qt.ShiftModifier)) == "help"
