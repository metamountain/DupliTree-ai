"""Offscreen tests for the "Look" slider group of the settings window
(duplitree.ui.settings_dialog, task 105d).

The Look group edits the nine float look values of the Theme ``# -- look``
section (membrane tint and opacity, dirt strength/light/shadow, cell
brightness/saturation/opacity/gloss): one row per value with label, a
horizontal slider (0.01 steps) and a two-decimal value label.  A move
updates the working copy at once and previews it on the view at most every
~100 ms (one single-shot QTimer debounce); "Reset look" and the dialog Reset
restore the Theme field defaults; Save round-trips the values through
theme.json.  The colour rows never list these float fields.
"""
from __future__ import annotations

import json
import time

import pytest
from PySide6.QtWidgets import QGroupBox, QLabel

from duplitree.ui import theme
from duplitree.ui.settings_dialog import SettingsDialog, _LOOK_FIELDS
from tests.ui_helpers import isolate_settings


@pytest.fixture
def restore_state(tmp_path):
    """Snapshot the active theme and restore it after the test."""
    snap = tmp_path / "active_theme.json"
    theme.save(snap, theme.current())
    yield
    theme.load(snap)


class StubView:
    """Stands in for CloudView: records what apply_theme receives."""

    def __init__(self):
        self.applied = []

    def apply_theme(self, t):
        self.applied.append(t)


def pump(qapp, ok, timeout=3.0):
    """Process events until ``ok()`` is true or the timeout elapses."""
    deadline = time.monotonic() + timeout
    while not ok():
        qapp.processEvents()
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.01)
    qapp.processEvents()
    return True


# ---------------------------------------------------------------------- #
# construction: nine sliders, the task ranges, from the active theme    #
# ---------------------------------------------------------------------- #


def test_look_group_has_ten_sliders_with_the_ranges(qapp):
    dlg = SettingsDialog(None)
    assert [name for name, _label, _max in _LOOK_FIELDS] == [
        "memb_tint", "memb_opacity", "dirt_strength", "dirt_light",
        "dirt_shadow", "cell_brightness", "cell_saturation", "cell_opacity",
        "cell_gloss", "mono_dirt"]
    assert set(dlg._look_sliders) == {name for name, _l, _m in _LOOK_FIELDS}
    assert len(dlg._look_sliders) == 10
    for name, _label, maximum in _LOOK_FIELDS:
        slider = dlg._look_sliders[name]
        assert slider.minimum() == 0
        assert slider.maximum() == int(maximum * 100)   # integer steps = 0.01
    dlg.close()


def test_look_sliders_initialise_from_the_active_theme(qapp, restore_state, tmp_path):
    path = tmp_path / "active.json"
    path.write_text(json.dumps({"memb_tint": 0.5, "cell_gloss": 2.5}),
                    encoding="utf-8")
    theme.load(path)
    dlg = SettingsDialog(None)
    assert dlg._look_sliders["memb_tint"].value() == 50
    assert dlg._look_values["memb_tint"].text() == "0.50"
    assert dlg._look_sliders["cell_gloss"].value() == 250
    assert dlg._look_values["cell_gloss"].text() == "2.50"
    # untouched fields keep the default values
    assert dlg._look_sliders["dirt_strength"].value() == round(theme.DEFAULT.dirt_strength * 100)
    assert dlg._look_values["dirt_strength"].text() == "1.81"
    dlg.close()


# ---------------------------------------------------------------------- #
# live preview: working copy at once, the view debounced by ~100 ms     #
# ---------------------------------------------------------------------- #


def test_slider_move_changes_the_copy_and_previews_after_the_debounce(qapp, restore_state):
    view = StubView()
    dlg = SettingsDialog(view)
    assert view.applied == []                      # building does not touch the view
    dlg._look_sliders["memb_tint"].setValue(50)
    assert dlg.theme.memb_tint == 0.5              # the working copy follows at once
    assert dlg._look_values["memb_tint"].text() == "0.50"
    assert view.applied == []                      # not yet: the debounce is pending
    assert dlg._look_timer.isActive()
    assert pump(qapp, lambda: len(view.applied) == 1)
    assert view.applied[0] == dlg.theme            # a snapshot of the working copy
    assert view.applied[0] is not dlg.theme        # later edits never mutate the active theme
    assert view.applied[0].memb_tint == 0.5
    dlg.close()
    assert len(view.applied) == 2                  # Close discards the preview
    assert view.applied[-1].memb_tint == theme.DEFAULT.memb_tint


def test_fast_moves_collapse_into_one_debounced_apply(qapp, restore_state):
    view = StubView()
    dlg = SettingsDialog(view)
    for value in (10, 80, 30):                     # a drag burst: three moves ...
        dlg._look_sliders["cell_opacity"].setValue(value)
    assert dlg.theme.cell_opacity == 0.3           # ... the last one wins in the copy
    assert pump(qapp, lambda: len(view.applied) == 1)
    time.sleep(0.15)                              # well past one debounce window ...
    qapp.processEvents()
    assert len(view.applied) == 1                  # ... and still exactly one apply
    assert view.applied[0].cell_opacity == 0.3
    dlg.close()


# ---------------------------------------------------------------------- #
# reset and save                                                        #
# ---------------------------------------------------------------------- #


def test_reset_look_button_restores_the_theme_defaults(qapp, restore_state):
    dlg = SettingsDialog(None)
    dlg._look_sliders["memb_tint"].setValue(90)
    dlg._look_sliders["cell_gloss"].setValue(300)
    dlg._look_reset_btn.click()
    assert dlg.theme.memb_tint == theme.DEFAULT.memb_tint == 0.17
    assert dlg.theme.cell_gloss == theme.DEFAULT.cell_gloss == 1.11
    assert dlg._look_sliders["memb_tint"].value() == 17
    assert dlg._look_values["memb_tint"].text() == "0.17"
    assert dlg._look_sliders["cell_gloss"].value() == 111
    assert not dlg._look_timer.isActive()          # a pending preview is dropped
    dlg.close()


def test_dialog_reset_restores_the_look_sliders(qapp, restore_state):
    dlg = SettingsDialog(None)
    dlg._look_sliders["dirt_strength"].setValue(200)
    dlg.reset()
    assert dlg.theme.dirt_strength == theme.DEFAULT.dirt_strength == 1.81
    assert dlg._look_sliders["dirt_strength"].value() == 181
    assert dlg._look_values["dirt_strength"].text() == "1.81"
    dlg.close()


def test_save_round_trips_the_look_values(qapp, restore_state, tmp_path, monkeypatch):
    monkeypatch.setattr(theme, "default_path", lambda: tmp_path / "theme.json")
    dlg = SettingsDialog(None)
    dlg._look_sliders["memb_tint"].setValue(55)
    dlg._look_sliders["cell_saturation"].setValue(180)
    dlg.save()
    data = json.loads((tmp_path / "theme.json").read_text(encoding="utf-8"))
    assert data["memb_tint"] == 0.55
    assert data["cell_saturation"] == 1.8
    loaded = theme.load(tmp_path / "theme.json")   # the file reads back through load
    assert loaded.memb_tint == 0.55
    assert loaded.cell_saturation == 1.8
    assert dlg.theme.memb_tint == 0.55             # the working copy keeps the value
    dlg.close()


# ---------------------------------------------------------------------- #
# the colour rows stay free of the look fields                          #
# ---------------------------------------------------------------------- #


def test_colour_rows_carry_no_look_field(qapp, restore_state):
    dlg = SettingsDialog(None)
    look_names = {name for name, _label, _maximum in _LOOK_FIELDS}
    assert not (set(dlg._swatches) & look_names)
    assert not (set(dlg._hexes) & look_names)
    assert set(dlg._look_sliders) == look_names    # the Look group owns all nine
    colors_box = dlg._sections["colours"][1]
    labels = [lbl.text() for lbl in colors_box.findChildren(QLabel)]
    assert "look" not in labels                    # no empty "look" section heading
    dlg.close()


# ---------------------------------------------------------------------- #
# review regressions: Close revert, timer cancel, drag cadence, overflow #
# ---------------------------------------------------------------------- #


class ActiveThemeStubView(StubView):
    """Mirrors CloudView.apply_theme by installing the theme as theme.current()."""

    def apply_theme(self, t):
        super().apply_theme(t)
        theme.set(t)


def test_close_discards_preview_and_restores_committed_theme(qapp, restore_state):
    view = ActiveThemeStubView()
    dlg = SettingsDialog(view)
    dlg.show()
    # Preview a change without Apply, then Close -> restores original default.
    dlg._look_sliders["memb_tint"].setValue(80)
    assert pump(qapp, lambda: len(view.applied) == 1)
    assert theme.current().memb_tint == 0.8
    dlg.close()
    assert theme.current().memb_tint == theme.DEFAULT.memb_tint
    assert not dlg._look_timer.isActive()

    # Apply one value, then preview another, then Close -> restores the applied value.
    view2 = ActiveThemeStubView()
    dlg2 = SettingsDialog(view2)
    dlg2._look_sliders["memb_tint"].setValue(50)
    dlg2.apply()
    assert theme.current().memb_tint == 0.5
    # Subsequent move must not mutate theme.current() in place before preview/apply.
    dlg2._look_sliders["memb_tint"].setValue(90)
    assert theme.current().memb_tint == 0.5
    assert pump(qapp, lambda: len(view2.applied) == 2)
    assert theme.current().memb_tint == 0.9
    dlg2.close()
    assert theme.current().memb_tint == 0.5
    assert view2.applied[-1].memb_tint == 0.5


def test_close_without_apply_stops_pending_timer_on_unshown_dialog(qapp, restore_state):
    view = ActiveThemeStubView()
    dlg = SettingsDialog(view)
    dlg._look_sliders["memb_tint"].setValue(75)
    assert dlg._look_timer.isActive()
    dlg.close()
    assert not dlg._look_timer.isActive()
    time.sleep(0.15)
    qapp.processEvents()
    assert view.applied == []
    assert theme.current().memb_tint == theme.DEFAULT.memb_tint


def test_apply_and_save_cancel_pending_preview_timer(qapp, restore_state, tmp_path, monkeypatch):
    monkeypatch.setattr(theme, "default_path", lambda: tmp_path / "theme.json")
    view = ActiveThemeStubView()
    dlg = SettingsDialog(view)
    dlg._look_sliders["memb_tint"].setValue(60)
    assert dlg._look_timer.isActive()
    dlg.apply()
    assert not dlg._look_timer.isActive()
    time.sleep(0.15)
    qapp.processEvents()
    assert len(view.applied) == 1

    dlg._look_sliders["cell_gloss"].setValue(220)
    assert dlg._look_timer.isActive()
    dlg.save()
    assert not dlg._look_timer.isActive()
    time.sleep(0.15)
    qapp.processEvents()
    assert len(view.applied) == 2
    dlg.close()
    assert theme.current().cell_gloss == 2.2       # Close keeps the saved theme


def test_continuous_drag_previews_while_dragging(qapp, restore_state):
    view = StubView()
    dlg = SettingsDialog(view)
    start = time.monotonic()
    step = 10
    while time.monotonic() - start < 0.22:
        step = min(100, step + 5)
        dlg._look_sliders["memb_tint"].setValue(step)
        qapp.processEvents()
        time.sleep(0.02)
    # At least one preview fired while dragging instead of starving until mouse-up.
    assert len(view.applied) >= 1
    assert pump(qapp, lambda: view.applied[-1].memb_tint == step / 100.0)
    dlg.close()


def test_reset_look_updates_active_preview_and_close_still_reverts(qapp, restore_state, tmp_path):
    path = tmp_path / "custom.json"
    path.write_text(json.dumps({"memb_tint": 0.6}), encoding="utf-8")
    theme.load(path)
    view = ActiveThemeStubView()
    dlg = SettingsDialog(view)
    dlg._look_sliders["memb_tint"].setValue(90)
    assert pump(qapp, lambda: len(view.applied) == 1)
    assert theme.current().memb_tint == 0.9
    dlg._look_reset_btn.click()
    assert theme.current().memb_tint == theme.DEFAULT.memb_tint
    assert not dlg._look_timer.isActive()
    dlg.close()
    assert theme.current().memb_tint == 0.6        # reverted to pre-dialog theme


def test_extreme_theme_values_clamp_without_overflow(qapp, restore_state, tmp_path):
    path = tmp_path / "huge.json"
    path.write_text(json.dumps({"memb_tint": 1e30, "cell_gloss": 99.0}), encoding="utf-8")
    theme.load(path)
    dlg = SettingsDialog(None)
    assert dlg._look_sliders["memb_tint"].value() == 100
    assert dlg._look_sliders["cell_gloss"].value() == 300
    dlg._look_sliders["memb_tint"].setValue(45)
    assert dlg.theme.memb_tint == 0.45
    assert dlg._look_values["memb_tint"].text() == "0.45"
    dlg.close()