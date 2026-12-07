"""Shared helpers for the offscreen UI tests (tasks 117b and 117j).

Every function and fixture here was a verbatim duplicate in two or more
``test_ui_*`` modules; the copies are deleted there and the modules import
from here instead.  Bodies are unchanged, so behaviour is identical.  The
fixture keeps its ``autouse`` flag: importing it into a test module
registers it there exactly like the old local definition.  ``SteppedClock``
(task 117j) is new: it replaces the real-time waits of the slow UI tests.
"""
from __future__ import annotations

import math
import sqlite3

import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QMenu, QMessageBox

from duplitree.ui import cloud_input, shortcuts


class SteppedClock:
    """A stand-in for ``time.monotonic`` that only advances when stepped.

    Patch it over the ``time`` module the production code reads (for example
    ``monkeypatch.setattr(clouds.time, "monotonic", clock)``) and step it
    between ``view._tick()`` calls: every view animation is a function of
    absolute monotonic timestamps, so the animations run at the driver's
    pace instead of in real time.  ``step()`` defaults to one 60 Hz frame.
    """

    def __init__(self, start: float = 1000.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def step(self, dt: float = 1.0 / 60.0) -> None:
        self.now += dt


def press(view, x: float, y: float, button=Qt.LeftButton) -> None:
    view.mousePressEvent(QMouseEvent(
        QEvent.Type.MouseButtonPress, QPointF(x, y), QPointF(x, y),
        button, Qt.NoButton, Qt.KeyboardModifier.NoModifier))


def move(view, x: float, y: float) -> None:
    view.mouseMoveEvent(QMouseEvent(
        QEvent.Type.MouseMove, QPointF(x, y), QPointF(x, y),
        Qt.NoButton, Qt.NoButton, Qt.KeyboardModifier.NoModifier))
    view._update_hover()


def dot_pos(view, ci: int, di: int) -> tuple[float, float, float]:
    """Screen position and radius of one dot (the scene is static: motion off)."""
    s, ox, oy = view._fit()
    c = view.clouds[ci]
    return view._dot_pos(c, c.dots[di], s, ox, oy, view._now())


def aim_dot(view, ci: int, di: int) -> None:
    """Point the pointer at a dot so hover resolves to exactly it (never a
    link or a neighbouring cell); the centre is tried first, then offsets."""
    x, y, rr = dot_pos(view, ci, di)
    move(view, x, y)
    if view.hover_dot == (ci, di) and view.hover_link < 0:
        return
    for ang in range(0, 360, 45):
        move(view, x + math.cos(math.radians(ang)) * rr * 0.5,
                 y + math.sin(math.radians(ang)) * rr * 0.5)
        if view.hover_dot == (ci, di) and view.hover_link < 0:
            return
    raise AssertionError(f"no point hovers dot {(ci, di)}")


def aim_cloud(view, ci: int) -> None:
    """Point the pointer at a spot of the cloud that is no dot and no group:
    the right-click target is the folder itself (several radii are tried)."""
    s, ox, oy = view._fit()
    c = view.clouds[ci]
    cx, cy = ox + c.x * s, oy + c.y * s
    t = view._now()
    dots = [view._dot_pos(c, d, s, ox, oy, t) for d in c.dots]
    for radius in (c.r * s - 6, c.r * s * 0.7, c.r * s * 0.4):
        if radius < 12:
            continue
        for k in range(72):
            ang = 2 * math.pi * k / 72
            px, py = cx + math.cos(ang) * radius, cy + math.sin(ang) * radius
            if all(math.hypot(px - x, py - y) > drr + 5 for x, y, drr in dots):
                move(view, px, py)
                assert view.hover_cloud == ci and view.hover_dot is None
                return
    raise AssertionError(f"no free point inside cloud {ci}")


def open_context_menu(view, monkeypatch) -> QMenu:
    """Right click at the pointer with the popup swallowed; the built menu,
    actions intact, is returned (it is never shown)."""
    created = []

    class MenuSpy(QMenu):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created.append(self)

        def exec(self, *args, **kwargs):      # noqa: A003 - swallow the popup on purpose
            return True

    monkeypatch.setattr(cloud_input, "QMenu", MenuSpy)
    x, y = view.mouse
    press(view, x, y, Qt.RightButton)
    assert created, "no context menu was built"
    return created[0]


def always_yes(monkeypatch) -> list:
    """Answer every confirmation with Yes; the (title, text) pairs asked are
    recorded and returned."""
    asked = []

    def question(parent, title, text, buttons=QMessageBox.Yes | QMessageBox.No):
        asked.append((title, text))
        return QMessageBox.Yes

    monkeypatch.setattr(QMessageBox, "question", question)
    return asked


def finish_file_job(view) -> None:
    future, *_ = view._file_job
    future.result(timeout=10)
    view._poll_file_job()


def _make_empty_db(path) -> None:
    """A snapshot database whose root has no subfolders and no loose files."""
    con = sqlite3.connect(str(path))
    con.executescript(
        "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT); "
        "CREATE TABLE entries (id INTEGER PRIMARY KEY, name TEXT, path TEXT, "
        "parent_id INTEGER, is_dir INTEGER); "
        "CREATE TABLE stats (entry_id INTEGER PRIMARY KEY, bytes INTEGER, "
        "files INTEGER, subfolders INTEGER); "
        "INSERT INTO meta VALUES ('root', 'empty'); "
        "INSERT INTO entries VALUES (1, 'empty', '', NULL, 1); "
        "INSERT INTO stats VALUES (1, 0, 0, 0)")
    con.commit()
    con.close()


@pytest.fixture(autouse=True)
def isolate_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(shortcuts, "settings_path", lambda: tmp_path / "settings.json")
