"""Offscreen tests for the start screen (duplitree.ui.intro)."""

import threading
import time

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor, QFontMetrics
from PySide6.QtTest import QTest

from duplitree.ui import intro as intro_module
from duplitree.ui import shortcuts, theme
from duplitree.ui.intro import (Drive, FADE, LOGO, IntroScreen,
                                list_drives, text_pixels)

# Fixed drives for every test: no test may call the real list_drives().
FIXED_DRIVES = [
    Drive("C:/", "System", 1000 * 2**30, 250 * 2**30),
    Drive("D:/", "Data", 2000 * 2**30, 1500 * 2**30),
]


def _canned(root=None, **kwargs):
    """The canned Everything probe answer every intro test uses (the real
    one would hit the machine's client or settings instead)."""
    return intro_module.everything.Detection(
        intro_module.everything.STATE_NOT_INSTALLED, "stubbed in tests")


@pytest.fixture
def screen(qapp, monkeypatch):
    """A visible IntroScreen with fixed drives whose timer stops on teardown.

    The Everything probe is stubbed and the settings file starts empty, so
    the onboarding hint cannot depend on (or leak into) other tests.
    """
    shortcuts.settings_path().unlink(missing_ok=True)
    monkeypatch.setattr(intro_module.everything, "detect", _canned)
    widget = IntroScreen(drives=FIXED_DRIVES)
    widget.resize(800, 500)
    widget.show()
    qapp.processEvents()
    yield widget
    widget._timer.stop()
    widget.close()
    widget.deleteLater()
    QTest.qWait(20)


def _wait_until(predicate, limit=3.0) -> bool:
    """Spin the event loop until ``predicate()`` is true or the deadline
    passes; returns the predicate's final state."""
    deadline = time.monotonic() + limit
    while not predicate() and time.monotonic() < deadline:
        QTest.qWait(10)
    return predicate()


def _tile_rect(screen, root):
    """The rectangle of the tile whose drive has `root` (None: folder tile)."""
    for rect, drive in screen.tile_rects():
        if drive is None or drive.root == root:
            return rect
    raise AssertionError(f"no tile for {root!r}")


def _center(rect):
    return rect.center()


class StubFileDialog:
    """Stands in for QFileDialog.getExistingDirectory in the intro module."""

    chosen = ""
    calls = []

    @classmethod
    def getExistingDirectory(cls, parent, caption):
        cls.calls.append(caption)
        return cls.chosen


def test_list_drives_smoke(qapp):
    # The only test allowed to touch the real drive list: it must return
    # a list of Drive objects.
    drives = list_drives()
    assert isinstance(drives, list)
    assert all(isinstance(d, Drive) for d in drives)


def test_logo_pixels(qapp):
    pixels, w, h = text_pixels(LOGO)
    # Uncropped glyphs: C64 capitals use 7 of 8 rows and the full width.
    assert h == 7 and 8 * len(LOGO) - 2 <= w <= 8 * len(LOGO)
    assert 100 < len(pixels) < w * h          # a real glyph shape, not empty or solid
    assert any(y == 0 for _, y in pixels)     # the top row is present


def test_select_fades_to_black_and_emits_once(screen):
    first = screen.grab().toImage()            # the screen paints at once
    assert not first.isNull()
    emitted = []
    screen.folder_chosen.connect(emitted.append)
    screen.select("D:/x")
    # Nothing is emitted before the fade has run its course...
    QTest.qWait(int(FADE * 1000 * 0.5))
    assert emitted == []
    # ...and exactly one folder_chosen fires when it ends.
    assert _wait_until(lambda: bool(emitted))
    assert emitted == ["D:/x"]


def test_mid_fade_paint_is_dimmed(screen, qapp):
    """A white logo pixel mid-fade sits strictly between the black
    background and white: the content fades linearly to black."""
    screen._timer.stop()
    screen.update()
    qapp.processEvents()
    before = screen.grab().toImage()
    screen._fade_t0 = time.monotonic() - FADE / 2   # halfway through the fade
    screen.update()
    qapp.processEvents()
    mid = screen.grab().toImage()
    y0, big, _, _ = screen._layout()
    x0 = (screen.width() - screen._lw * big) // 2
    px, py = screen._logo[0]
    x = x0 + px * big + big // 2
    y = y0 + py * big + big // 2
    black = theme.color("bg").red()
    assert QColor(before.pixel(x, y)).red() == 255      # white at rest
    value = QColor(mid.pixel(x, y)).red()
    assert black < value < 255


def test_reset_rereads_drives_and_allows_a_new_selection(screen, monkeypatch):
    emitted = []
    screen.folder_chosen.connect(emitted.append)
    screen.select("D:/")
    assert _wait_until(lambda: bool(emitted))
    assert emitted == ["D:/"]
    new_drives = [Drive("E:/", "Backup", 500 * 2**30, 100 * 2**30)]
    monkeypatch.setattr(intro_module, "list_drives", lambda: new_drives)
    screen.reset()
    assert screen._drives == new_drives
    assert screen._fade_t0 is None
    assert [drive for _, drive in screen.tile_rects()] == new_drives + [None]
    emitted.clear()
    screen.select("E:/")
    assert _wait_until(lambda: bool(emitted))
    assert emitted == ["E:/"]


def test_tile_rects_layout(screen):
    rects = screen.tile_rects()
    # One tile per drive, the folder tile last.
    assert [drive for _, drive in rects] == FIXED_DRIVES + [None]
    rect0 = screen.rect()
    for rect, _ in rects:
        assert rect0.contains(rect)
        assert not rect.isEmpty()
    for i, (a, _) in enumerate(rects):
        for b, _ in rects[i + 1:]:
            assert not a.intersects(b)


def test_drive_tile_click_emits_once(screen):
    emitted = []
    screen.folder_chosen.connect(emitted.append)
    QTest.mouseClick(screen, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     _center(_tile_rect(screen, "D:/")))
    # The tile is clickable immediately (no fly-in guard): the click starts
    # the fade, and nothing is emitted before it has run its course.
    QTest.qWait(int(FADE * 1000 * 0.4))
    assert emitted == []
    assert _wait_until(lambda: bool(emitted))
    assert emitted == ["D:/"]


def test_drive_letter_key_emits(screen):
    emitted = []
    screen.folder_chosen.connect(emitted.append)
    QTest.keyClick(screen, Qt.Key.Key_D)
    _wait_until(lambda: bool(emitted))
    assert emitted == ["D:/"]


def test_unknown_letter_key_emits_nothing(screen):
    emitted = []
    screen.folder_chosen.connect(emitted.append)
    QTest.keyClick(screen, Qt.Key.Key_X)
    # No such drive: the key is unhandled and the signal stays quiet.
    _wait_until(lambda: bool(emitted), limit=0.3)
    assert emitted == []


def test_folder_tile_click_opens_dialog(screen, monkeypatch):
    StubFileDialog.calls.clear()
    StubFileDialog.chosen = ""
    monkeypatch.setattr(intro_module, "QFileDialog", StubFileDialog)
    QTest.mouseClick(screen, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     _center(_tile_rect(screen, None)))
    assert StubFileDialog.calls == ["Choose folder"]


def test_empty_area_click_does_nothing(screen, monkeypatch):
    StubFileDialog.calls.clear()
    StubFileDialog.chosen = ""
    monkeypatch.setattr(intro_module, "QFileDialog", StubFileDialog)
    emitted = []
    screen.folder_chosen.connect(emitted.append)
    # A point below every tile and clear of the close button.
    QTest.mouseClick(screen, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     QPoint(10, screen.height() - 10))
    assert StubFileDialog.calls == []
    _wait_until(lambda: bool(emitted), limit=0.3)
    assert emitted == []


def test_close_button_click_closes(screen):
    assert screen.isVisible()
    QTest.mouseClick(screen, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     _center(screen.close_rect()))
    assert not screen.isVisible()


def test_escape_closes(screen):
    assert screen.isVisible()
    QTest.keyClick(screen, Qt.Key.Key_Escape)
    assert _wait_until(lambda: not screen.isVisible())


def test_folder_dialog_cancel_emits_nothing(screen, monkeypatch):
    StubFileDialog.calls.clear()
    StubFileDialog.chosen = ""
    monkeypatch.setattr(intro_module, "QFileDialog", StubFileDialog)
    emitted = []
    screen.folder_chosen.connect(emitted.append)
    screen.choose()
    assert StubFileDialog.calls == ["Choose folder"]
    # A cancelled dialog starts no fade, so the signal stays quiet.
    _wait_until(lambda: bool(emitted), limit=0.3)
    assert emitted == []


def test_folder_dialog_selection_emits_once(screen, monkeypatch):
    StubFileDialog.calls.clear()
    StubFileDialog.chosen = "D:/data"
    monkeypatch.setattr(intro_module, "QFileDialog", StubFileDialog)
    emitted = []
    screen.folder_chosen.connect(emitted.append)
    screen.choose()
    assert StubFileDialog.calls == ["Choose folder"]
    _wait_until(lambda: bool(emitted))
    assert emitted == ["D:/data"]


# -- Everything onboarding hint (task 45, part B) ----------------------------
# The probes run on a worker thread; the gated stub below makes their
# answers deterministic.  The settings file is reset per test so a hint
# dismissal never leaks between tests.


def _det(state, reason="stub"):
    return intro_module.everything.Detection(state, reason)


def _hint_screen(qapp, monkeypatch):
    """An IntroScreen whose Everything probe waits for ``arm`` to release it."""
    shortcuts.settings_path().unlink(missing_ok=True)
    gate = threading.Event()
    answers: dict[str | None, object] = {}

    def fake_detect(root=None, *, es=None, timeout=10.0):
        gate.wait(5.0)
        return answers.get(root, _canned())

    monkeypatch.setattr(intro_module.everything, "detect", fake_detect)
    screen = IntroScreen(drives=FIXED_DRIVES)
    screen.resize(800, 500)
    screen.show()

    def arm(states: dict) -> None:
        answers.update(states)
        gate.set()

    return screen, arm


@pytest.fixture
def hint(qapp, monkeypatch):
    screen, arm = _hint_screen(qapp, monkeypatch)
    yield screen, arm
    arm({})    # release the probe thread even if the test never armed it
    screen._timer.stop()
    screen.close()
    screen.deleteLater()
    QTest.qWait(30)


def test_hint_line_when_everything_missing(hint):
    screen, arm = hint
    arm({None: _det(intro_module.everything.STATE_NOT_INSTALLED)})
    assert _wait_until(lambda: screen.ev_line() is not None)
    text, actions = screen.ev_line()
    assert text == "Scans are much faster with Everything (free)."
    assert actions == ("get", "dismiss")
    fm = QFontMetrics(screen.font())
    assert [a for _, a in screen.ev_line_rects(fm)] == ["", "get", "dismiss"]


def test_hint_line_when_service_not_running(hint):
    screen, arm = hint
    arm({None: _det(intro_module.everything.STATE_NOT_RUNNING)})
    assert _wait_until(lambda: screen.ev_line() is not None)
    assert screen.ev_line()[1] == ("get", "dismiss")


def test_hint_line_names_the_unindexed_volumes(hint):
    ev = intro_module.everything
    screen, arm = hint
    arm({None: _det(ev.STATE_READY),
         "C:/": _det(ev.STATE_NOT_INDEXED),
         "D:/": _det(ev.STATE_READY)})
    assert _wait_until(lambda: screen.ev_line() is not None)
    text, actions = screen.ev_line()
    assert actions == ("dismiss",)
    assert "C:" in text and "D:" not in text
    assert "not indexed" in text and "normal scan" in text


def test_hint_silent_when_everything_is_ready(hint):
    ev = intro_module.everything
    screen, arm = hint
    arm({r: _det(ev.STATE_READY) for r in (None, "C:/", "D:/")})
    assert _wait_until(lambda: screen._ev_state is not None)
    assert screen.ev_line() is None


def test_get_everything_click_opens_the_download_page(hint, monkeypatch):
    opened: list[str] = []
    monkeypatch.setattr(intro_module, "_open_in_browser", opened.append)
    screen, arm = hint
    arm({None: _det(intro_module.everything.STATE_NOT_INSTALLED)})
    assert _wait_until(lambda: screen.ev_line() is not None)
    fm = QFontMetrics(screen.font())
    rects = {action: rect for rect, action in screen.ev_line_rects(fm) if action}
    QTest.mouseClick(screen, Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.NoModifier, _center(rects["get"]))
    assert opened == [intro_module.everything.EVERYTHING_DOWNLOADS_URL]


def test_dismiss_click_hides_the_hint_and_persists(hint):
    screen, arm = hint
    arm({None: _det(intro_module.everything.STATE_NOT_INSTALLED)})
    assert _wait_until(lambda: screen.ev_line() is not None)
    fm = QFontMetrics(screen.font())
    dismiss = [r for r, a in screen.ev_line_rects(fm) if a == "dismiss"][0]
    QTest.mouseClick(screen, Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.NoModifier, _center(dismiss))
    assert screen._ev_hidden
    assert screen.ev_line() is None
    assert shortcuts.load_settings()[shortcuts.EVERYTHING_HINT_KEY] is True


def test_dismissal_is_remembered_for_the_next_start_screen(qapp, monkeypatch):
    """A "Don't show again" click stores the choice; the next start screen
    builds with the hint already hidden."""
    shortcuts.settings_path().unlink(missing_ok=True)
    monkeypatch.setattr(intro_module.everything, "detect", _canned)
    first = IntroScreen(drives=FIXED_DRIVES)
    try:
        assert _wait_until(lambda: first._ev_state is not None, limit=5.0)
        first._dismiss_ev_hint()
        assert shortcuts.load_settings()[shortcuts.EVERYTHING_HINT_KEY] is True
        second = IntroScreen(drives=FIXED_DRIVES)
        try:
            assert second._ev_hidden
        finally:
            second._timer.stop()
            second.close()
    finally:
        first._timer.stop()
        first.close()
