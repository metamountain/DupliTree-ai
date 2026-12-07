"""Offscreen tests for the shortcut table, the corner menu, the help overlay and
the first-start hint (duplitree.ui.shortcuts and its hooks in the cloud view).

No OpenGL context is created and no window is shown (the suite runs on the
offscreen platform, see ``conftest.py``).  Most tests drive a real CloudView
over an empty scan that is never shown; the settings store is redirected to a
throw-away file, so no test touches the user profile.  Coverage:

* the one binding table (``shortcuts.BINDINGS``): unique rows, and
  ``action_for`` resolving every table code (sticky modifiers ignored);
* ``keyPressEvent`` dispatching purely through the table: every keyboard
  binding of the table triggers its handler, unbound keys do nothing, and the
  method itself carries no key codes the table does not know;
* the help overlay: F1 and Shift+/ toggle it, Esc closes it before zooming
  out (and before the pinned panel), clicking the scene closes it;
* the three-dot corner menu: its hit rect is the old exit spot, it hovers and
  paints dim at rest / bright on hover, a click opens it (also with the help
  overlay open), it lists Open folder… / Home / Settings… / Exit where the hooks
  are set and only Settings… / Exit without them,
  and every entry calls the right hook;
* the first-start hint: armed on the first real show and remembered in the
  settings store, never armed again, fading out after six seconds.
"""
from __future__ import annotations

import ast
import inspect
import json
import textwrap
import time

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, Qt, QTimer
from PySide6.QtGui import QKeyEvent, QImage, QPainter, QShowEvent
from PySide6.QtWidgets import QDialog, QFileDialog, QMenu

from duplitree.ui import clouds, shortcuts, theme
from duplitree.ui import cloud_input
from duplitree.ui.cloud_loader import prepare_root
from tests.ui_helpers import _make_empty_db, move, press


@pytest.fixture
def view(qapp, tmp_path, monkeypatch):
    """A real CloudView over an empty scan, never shown.

    The settings store is redirected to a file in ``tmp_path`` (so the
    first-start hint state is per-test, not the user profile's); the loader
    and the tick timer are stopped right away, so no background work runs.
    """
    settings = tmp_path / "settings.json"
    monkeypatch.setattr(shortcuts, "settings_path", lambda: settings)
    db = tmp_path / "empty.sqlite"
    _make_empty_db(db)
    v = clouds.CloudView(str(db))
    v.loader.stop()
    for timer in v.findChildren(QTimer):
        timer.stop()
    v.resize(1280, 800)
    v._test_settings = settings
    yield v
    v.loader.stop()
    v.close()


# --------------------------------------------------------------------------- #
# event helpers                                                              #
# --------------------------------------------------------------------------- #

_FLAGS = {Qt.ShiftModifier.value: Qt.ShiftModifier,
          Qt.ControlModifier.value: Qt.ControlModifier,
          Qt.AltModifier.value: Qt.AltModifier}


def key_event(key: int, *modifiers) -> QKeyEvent:
    mods = Qt.KeyboardModifier.NoModifier
    for m in modifiers:
        mods = mods | m
    return QKeyEvent(QEvent.Type.KeyPress, key, mods)


def _wheel(delta: int):
    """A stand-in wheel event: the handler only reads ``angleDelta().y()``."""
    class AngleDelta:
        def y(self):
            return delta

    class WheelEvent:
        def angleDelta(self):
            return AngleDelta()

    return WheelEvent()


def render(view, paint) -> QImage:
    """One overlay paint of ``view`` onto a background-filled image."""
    img = QImage(view.width(), view.height(), QImage.Format_ARGB32_Premultiplied)
    qp = QPainter(img)
    qp.fillRect(img.rect(), theme.color("bg"))
    try:
        paint(qp)
    finally:
        qp.end()
    return img


class FakeWindow:
    """Stands in for the view's window: records which method was called."""

    def __init__(self):
        self.calls = []

    def isFullScreen(self):
        return False

    def showNormal(self):
        self.calls.append("showNormal")

    def showFullScreen(self):
        self.calls.append("showFullScreen")

    def close(self):
        self.calls.append("close")


# --------------------------------------------------------------------------- #
# the one binding table                                                      #
# --------------------------------------------------------------------------- #


def test_table_rows_are_unique_and_complete():
    ids = [b.id for b in shortcuts.BINDINGS]
    assert len(ids) == len(set(ids)), "one action per row, none duplicated"
    keys = [b.key for b in shortcuts.BINDINGS]
    assert len(keys) == len(set(keys)), "the overlay must not show two identical keys"
    for b in shortcuts.BINDINGS:
        assert b.key and b.action, "every row needs a key and an action for the overlay"
    keyboard = {b.id for b in shortcuts.BINDINGS if b.codes}
    assert keyboard == {"escape", "up", "home", "down", "back", "forward", "search",
                        "motion", "look", "dupes", "type_bar", "open_bin",
                        "analyse", "undo", "settings", "fullscreen", "quit",
                        "help"}


def test_action_for_resolves_table_codes_and_ignores_sticky_modifiers(view):
    for b in shortcuts.BINDINGS:
        for key, mods in b.codes:
            ev = key_event(key, *(_FLAGS[m] for m in mods))
            assert shortcuts.action_for(ev) == b.id
    # unbound keys stay unbound
    assert shortcuts.action_for(key_event(int(Qt.Key_A))) is None
    assert shortcuts.action_for(key_event(int(Qt.Key_Slash))) == "search"      # "/" opens the search
    assert shortcuts.action_for(key_event(int(Qt.Key_Slash), Qt.ShiftModifier)) == "help"  # "?" is help
    assert shortcuts.action_for(key_event(int(Qt.Key_Question), Qt.ShiftModifier)) == "help"
    assert shortcuts.action_for(key_event(int(Qt.Key_Q))) is None
    assert shortcuts.action_for(key_event(int(Qt.Key_Q), Qt.ControlModifier)) == "quit"
    # unrelated modifiers (Meta) must not break a binding (nor change it)
    assert shortcuts.action_for(key_event(int(Qt.Key_W), Qt.MetaModifier)) == "motion"
    assert shortcuts.action_for(key_event(int(Qt.Key_Q), Qt.ControlModifier, Qt.MetaModifier)) == "quit"
    assert shortcuts.action_for(key_event(int(Qt.Key_F1), Qt.AltModifier)) is None


def test_key_press_event_handles_every_table_binding(view, monkeypatch):
    """Every keyboard binding of the table, driven through keyPressEvent, triggers
    its handler - the reverse of the table driving the overlay, so the two can
    never drift apart."""
    calls = []
    win = FakeWindow()
    monkeypatch.setattr(view, "window", lambda: win)
    monkeypatch.setattr(view, "go_up", lambda: calls.append("go_up"))
    monkeypatch.setattr(view, "go_down", lambda: calls.append("go_down"))
    monkeypatch.setattr(view, "go_back", lambda: calls.append("go_back"))
    monkeypatch.setattr(view, "go_forward", lambda: calls.append("go_forward"))
    monkeypatch.setattr(view, "_return_home", lambda: calls.append("home"))
    monkeypatch.setattr(view, "_open_settings", lambda: calls.append("settings"))
    monkeypatch.setattr(view, "_undo_last_removal", lambda: calls.append("undo"))
    monkeypatch.setattr(view, "_open_bin_view", lambda: calls.append("open_bin"))
    monkeypatch.setattr(view, "_start_analysis", lambda: calls.append("analyse"))
    expected = {"escape": "go_up", "up": "go_up", "home": "home", "down": "go_down",
                "back": "go_back", "forward": "go_forward", "settings": "settings",
                "undo": "undo", "analyse": "analyse"}
    for b in shortcuts.BINDINGS:
        for key, mods in b.codes:
            calls.clear()
            win.calls.clear()
            view.help_open = False
            view.panel = None
            view.motion = False
            view.show_dupes = True
            view.show_type_bar = True
            view.search_open = False
            view.search_text = ""
            view.keyPressEvent(key_event(key, *(_FLAGS[m] for m in mods)))
            if b.id == "motion":
                assert view.motion is True
            elif b.id == "look":
                assert view.look == "mono"
            elif b.id == "dupes":
                assert view.show_dupes is False
            elif b.id == "type_bar":
                assert view.show_type_bar is False
            elif b.id == "open_bin":
                assert calls == ["open_bin"]
            elif b.id == "help":
                assert view.help_open is True
            elif b.id == "search":
                assert view.search_open is True
            elif b.id == "fullscreen":
                assert win.calls == ["showFullScreen"]
            elif b.id == "quit":
                assert win.calls == ["close"]
            else:
                assert calls == [expected[b.id]], f"binding {b.id!r} of key {b.key!r}"


def test_key_press_event_ignores_unbound_keys(view, monkeypatch):
    calls = []
    monkeypatch.setattr(view, "go_up", lambda: calls.append("go_up"))
    monkeypatch.setattr(view, "go_down", lambda: calls.append("go_down"))
    view.help_open = True
    for ev in (key_event(int(Qt.Key_A)),
               key_event(int(Qt.Key_F3)),
               key_event(int(Qt.Key_Q)),                       # Ctrl is part of the binding
               key_event(int(Qt.Key_Q), Qt.ShiftModifier),
               key_event(int(Qt.Key_W), Qt.ControlModifier)):  # W is bound without Ctrl
        view.keyPressEvent(ev)
    assert calls == []
    assert view.help_open is True                              # an unbound key never touches the overlay
    assert view.motion is True                                 # ...or the motion toggle


def test_key_press_has_no_key_codes_of_its_own():
    """keyPressEvent dispatches purely through shortcuts.action_for: a Qt.Key_* in
    its body would be a binding the table (and the overlay) does not know about."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(cloud_input.CloudInput.keyPressEvent)))
    keys = {n.attr for n in ast.walk(tree)
            if isinstance(n, ast.Attribute) and n.attr.startswith("Key_")}
    assert keys == set()


def test_mouse_rows_match_the_handlers():
    """The mouse rows of the table name what mousePressEvent / wheelEvent do."""
    rows = {b.id: b for b in shortcuts.BINDINGS if not b.codes}
    assert {"click", "right-click", "wheel", "history"} <= set(rows)
    press_src = inspect.getsource(cloud_input.CloudInput.mousePressEvent)
    wheel_src = inspect.getsource(cloud_input.CloudInput.wheelEvent)
    assert "Qt.LeftButton" in press_src
    assert "Qt.RightButton" in press_src
    assert "Qt.BackButton" in press_src and "Qt.ForwardButton" in press_src
    assert "angleDelta" in wheel_src


# --------------------------------------------------------------------------- #
# help overlay: toggling, Esc precedence                                     #
# --------------------------------------------------------------------------- #


def test_f1_and_shift_slash_toggle_the_overlay(view):
    assert view.help_open is False
    view.keyPressEvent(key_event(int(Qt.Key_F1)))
    assert view.help_open is True
    view.keyPressEvent(key_event(int(Qt.Key_F1)))
    assert view.help_open is False
    view.keyPressEvent(key_event(int(Qt.Key_Slash), Qt.ShiftModifier))      # "?"
    assert view.help_open is True
    view.keyPressEvent(key_event(int(Qt.Key_Slash), Qt.ShiftModifier))
    assert view.help_open is False


def test_esc_closes_the_overlay_before_going_up(view, monkeypatch):
    calls = []
    monkeypatch.setattr(view, "go_up", lambda: calls.append("go_up"))
    # the open overlay takes the first Esc; the next one zooms out
    view.help_open = True
    view.keyPressEvent(key_event(int(Qt.Key_Escape)))
    assert view.help_open is False and calls == []
    view.keyPressEvent(key_event(int(Qt.Key_Escape)))
    assert calls == ["go_up"]
    # the overlay also takes Esc over the pinned duplicate panel
    view.panel = {"cancel": False}
    view.help_open = True
    view.keyPressEvent(key_event(int(Qt.Key_Escape)))
    assert view.help_open is False and view.panel is not None
    view.keyPressEvent(key_event(int(Qt.Key_Escape)))
    assert view.panel is None


def test_click_elsewhere_closes_the_overlay(view, monkeypatch):
    win = FakeWindow()
    monkeypatch.setattr(view, "window", lambda: win)
    view.help_open = True
    press(view, view.width() / 2, view.height() / 2)
    assert view.help_open is False and win.calls == []
    # a right click with the overlay open must not zoom out either
    press(view, view.width() / 2, view.height() / 2, Qt.RightButton)
    assert view.help_open is False and win.calls == []


def test_wheel_is_ignored_while_the_overlay_is_open(view, monkeypatch):
    calls = []
    monkeypatch.setattr(view, "go_up", lambda: calls.append("go_up"))
    view.help_open = True
    view.hover_cloud = -1
    view.wheelEvent(_wheel(120))
    assert calls == []
    view.help_open = False
    view.wheelEvent(_wheel(-120))      # without the overlay the wheel zooms out again
    assert calls == ["go_up"]


# --------------------------------------------------------------------------- #
# the three-dot corner menu (Open folder… / Home / Settings… / Exit)          #
# --------------------------------------------------------------------------- #


def test_menu_mark_hit_rect_is_the_old_exit_spot(view, monkeypatch):
    rect = view._menu_rect()
    # the exact spot of the old exit mark: QRectF(width - MARGIN - 6, 8, 28, 28)
    assert rect.left() == view.width() - view.MARGIN - 6
    assert rect.top() == 8 and rect.width() == 28 and rect.height() == 28
    assert rect.top() >= 0 and rect.right() <= view.width()
    assert rect.center().x() > view.width() * 0.9
    assert rect.center().y() < view.HEAD
    header = {}
    monkeypatch.setattr(view, "_text", lambda qp, bounds, flags, text: header.update({text: bounds}))
    view.show_dupes = True
    render(view, view._paint_header)
    count_rect, = (bounds for text, bounds in header.items() if "duplicate groups" in text)
    assert count_rect.right() == rect.left() - 10


def test_menu_mark_hover(view):
    rect = view._menu_rect().adjusted(-4, -4, 4, 4)
    move(view, rect.center().x(), rect.center().y())
    assert view.hover_menu is True
    move(view, view.width() / 2, view.height() / 2)
    assert view.hover_menu is False
    move(view, rect.center().x(), rect.center().y())
    view.leaveEvent(QEvent(QEvent.Type.Leave))
    assert view.hover_menu is False


@pytest.mark.parametrize(("hover", "ink"), [(False, "text_dim"), (True, "text_bright")])
def test_menu_mark_paints_three_dots(view, hover, ink):
    view.hover_menu = hover
    mark = render(view, view._paint_menu).copy(view._menu_rect().toRect())
    for y in range(mark.height()):
        for x in range(mark.width()):
            dot = x in (13, 14) and y in (8, 9, 13, 14, 18, 19)
            assert mark.pixelColor(x, y) == theme.color(ink if dot else "bg")


def test_menu_click_opens_the_menu_even_with_the_overlay(view, monkeypatch):
    calls = []
    monkeypatch.setattr(view, "_open_corner_menu", lambda: calls.append("menu"))
    rect = view._menu_rect()
    cx, cy = rect.center().x(), rect.center().y()
    press(view, view.width() / 2, view.height() / 2)
    assert calls == []                                          # a scene click leaves the menu closed
    press(view, cx, cy)
    assert calls == ["menu"]
    # the mark keeps working while the help overlay is open (it is on top of it)
    view.help_open = True
    press(view, cx, cy)
    assert calls == ["menu", "menu"] and view.help_open is True  # it opened the menu, not closed the overlay


def test_live_scan_cloud_under_the_menu_cannot_take_its_click(view, monkeypatch):
    center = view._menu_rect().center()
    view.live_scan = True
    view.clouds = [clouds.Cloud(None, "pending", "pending", 0, 0, 0, "dir",
                                x=center.x(), y=center.y(), r=12)]
    monkeypatch.setattr(view, "_fit", lambda: (1, 0, 0))
    opened = []
    monkeypatch.setattr(view, "_open_corner_menu", lambda: opened.append(True))
    press(view, center.x(), center.y())
    assert opened == [True]


def test_corner_menu_popup_position_and_lifetime(view, monkeypatch):
    calls = []
    monkeypatch.setattr(QMenu, "exec", lambda *args: pytest.fail("corner menu started a nested event loop"))
    monkeypatch.setattr(QMenu, "popup", lambda menu, pos: calls.append((menu, pos)))
    view._open_corner_menu()
    (menu, pos), = calls
    mark = view._menu_rect().bottomRight().toPoint()
    assert view.mapFromGlobal(pos) + QPoint(menu.sizeHint().width(), 0) == mark
    assert menu.property("spleen") == "16" and menu.styleSheet() == cloud_input.menu_css()
    menu.aboutToHide.emit()
    QCoreApplication.sendPostedEvents(menu, QEvent.DeferredDelete)
    assert view.findChildren(QMenu) == []


def test_corner_settings_returns_to_the_event_loop(view, monkeypatch):
    monkeypatch.setattr(cloud_input, "SettingsDialog", QDialog)
    monkeypatch.setattr(QDialog, "exec", lambda self: pytest.fail("settings started a nested event loop"))
    view._open_settings()
    dialog = view.findChild(QDialog)
    assert dialog.isVisible() and dialog.isModal()
    dialog.reject()
    QCoreApplication.sendPostedEvents(dialog, QEvent.DeferredDelete)
    assert view.findChild(QDialog) is None


def test_corner_menu_lists_the_right_entries(view, monkeypatch):
    # scanned-tree view with the hooks set: all four entries, in this order
    monkeypatch.setattr(view, "_on_open_folder", lambda path: None)
    monkeypatch.setattr(view, "_on_return_to_drives", lambda: None)
    labels = [a.text() for a in view._corner_menu().actions()]
    assert labels == ["Open folder…", "Home", "Settings…", "Exit"]
    # a view without hooks (straight --db launch): only Settings… and Exit
    monkeypatch.setattr(view, "_on_open_folder", None)
    monkeypatch.setattr(view, "_on_return_to_drives", None)
    labels = [a.text() for a in view._corner_menu().actions()]
    assert labels == ["Settings…", "Exit"]


def test_corner_menu_actions_call_the_right_hooks(view, monkeypatch):
    calls = []
    monkeypatch.setattr(view, "_return_home", lambda: calls.append("home"))
    monkeypatch.setattr(view, "_on_return_to_drives", lambda: None)   # the Home entry needs the hook
    monkeypatch.setattr(view, "_open_settings", lambda: calls.append("settings"))
    monkeypatch.setattr(view, "_on_open_folder", lambda p: calls.append(("open", p)))
    win = FakeWindow()
    monkeypatch.setattr(view, "window", lambda: win)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: "C:\\picked")
    for action in view._corner_menu().actions():
        action.trigger()          # no exec() in tests: trigger the built actions
    assert calls == [("open", "C:\\picked"), "home", "settings"]
    assert win.calls == ["close"]
    # a cancelled picker opens nothing
    calls.clear()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: "")
    view._corner_menu().actions()[0].trigger()
    assert calls == []


def test_home_key_calls_the_return_hook(view, monkeypatch):
    calls = []
    monkeypatch.setattr(view, "_on_return_to_drives", lambda: calls.append("home"))
    view.keyPressEvent(key_event(int(Qt.Key_Home)))
    assert calls == ["home"]
    # a stray modifier does not fire the binding
    calls.clear()
    view.keyPressEvent(key_event(int(Qt.Key_Home), Qt.ControlModifier))
    assert calls == []


# --------------------------------------------------------------------------- #
# the help overlay: generated from the table                                 #
# --------------------------------------------------------------------------- #


def test_help_box_is_centred_and_sized_from_the_table(view):
    box = view._help_box()
    assert box.center().x() == pytest.approx(view.width() / 2)
    assert box.center().y() == pytest.approx(view.height() / 2)
    n = len(shortcuts.BINDINGS)
    assert box.height() == pytest.approx(66 + 22 * n + 12)   # title + one row per binding
    assert box.width() <= view.width() - 2 * view.MARGIN


def test_help_overlay_paints_the_table(view):
    view.help_open = False
    img_off = render(view, view._paint_help)
    view.help_open = True
    img_on = render(view, view._paint_help)
    assert img_on != img_off, "opening the overlay must change the frame"
    # the panel itself lands in the centre of the view
    box = view._help_box().toRect()
    sub = img_on.copy(box).convertToFormat(QImage.Format_Grayscale8)
    assert sum(1 for b in sub.constBits() if b) > 100, "the panel must be visible in the centre"


# --------------------------------------------------------------------------- #
# the first-start hint                                                       #
# --------------------------------------------------------------------------- #


def test_first_start_hint_shown_once(view, qapp, tmp_path):
    assert view._hint_pending is True and view._hint_t0 is None
    assert not view._test_settings.exists()
    qapp.sendEvent(view, QShowEvent())
    assert view._hint_pending is False and view._hint_t0 is not None
    data = json.loads(view._test_settings.read_text(encoding="utf-8"))
    assert data[shortcuts.HINT_KEY] is True
    # a second view (second start) over the same store never arms the hint again
    db2 = tmp_path / "second.sqlite"
    _make_empty_db(db2)
    view2 = clouds.CloudView(str(db2))
    try:
        assert view2._hint_pending is False
        qapp.sendEvent(view2, QShowEvent())
        assert view2._hint_t0 is None
    finally:
        view2.loader.stop()
        for timer in view2.findChildren(QTimer):
            timer.stop()
        view2.close()


def test_rebinding_a_warm_view_keeps_the_hint_armed(view, tmp_path):
    """The start-up hand-off reuses a view that was constructed but never shown,
    then rebinds it onto the real snapshot (attach_startup_snapshot): the
    rebind must not arm or spend the hint - only the first real show does."""
    db2 = tmp_path / "second.sqlite"
    _make_empty_db(db2)
    assert view._hint_pending is True and view._hint_t0 is None
    view.attach_startup_snapshot(str(db2), prepare_root(str(db2), 1280, 800))
    assert view._hint_pending is True and view._hint_t0 is None
    view.loader.stop()


def test_hint_fades_out_after_six_seconds(view):
    view._hint_t0 = None
    img_off = render(view, view._paint_hint)
    view._hint_t0 = time.monotonic()
    img_on = render(view, view._paint_hint)
    assert img_on != img_off, "the armed hint must paint"
    assert view._hint_t0 is not None                            # mid-fade: still armed
    view._hint_t0 = time.monotonic() - (shortcuts.HINT_FADE_S + 1.0)
    render(view, view._paint_hint)
    assert view._hint_t0 is None                                # faded out: gone for good


def test_hint_text_lists_only_real_bindings(view):
    """The hint names keys that are in the table, so it cannot advertise a
    shortcut the overlay (generated from the same table) does not list."""
    table_keys = [b.key for b in shortcuts.BINDINGS]
    for part in shortcuts.HINT_TEXT.split("\u00b7"):
        key = part.strip().split()[0]
        assert any(key in tk for tk in table_keys), f"{key!r} of the hint is not a table binding"
