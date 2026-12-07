"""Offscreen tests for the settings window (duplitree.ui.settings_dialog).

The dialog edits a working copy of the active theme (one row per Theme
field, grouped by the section comments of theme.py) plus the view options
the cloud view already reads at runtime (motion, DENSITY,
FILE_BUDGET, MAX_CLOUDS, MIN_DUPE, the display quality) and the feature
toggles (duplicate links, file-type bar, subfolder membranes, hover
tooltips, the strictly-linear subfolder hierarchy); Apply hands the theme
to ``view.apply_theme``, the feature rows to ``view._apply_features``,
Reset restores ``theme.DEFAULT`` and the code defaults, and Save writes
theme.json via ``theme.save``.  A ``StubView`` records what the view
receives, so most tests need no CloudView (the live-apply tests drive a
real one over an empty scan, with the settings store redirected to a
throw-away file).
"""
from __future__ import annotations

import dataclasses
import json
import math

import pytest
from PySide6.QtCore import QEvent, QPointF, Qt, QTimer
from PySide6.QtGui import QKeyEvent

from duplitree.ui import clouds, gpu, shortcuts, theme
from duplitree.ui.cloud_loader import Cloud, Dot, Group, dot_rows
from duplitree.ui.settings_dialog import SettingsDialog, field_groups
from tests.ui_helpers import _make_empty_db, isolate_settings


@pytest.fixture
def restore_state(tmp_path):
    """Snapshot the active theme and the clouds module constants, restore both."""
    from duplitree.ui import clouds
    snap = tmp_path / "active_theme.json"
    theme.save(snap, theme.current())
    consts = {n: getattr(clouds, n)
              for n in ("DENSITY", "FILE_BUDGET", "MAX_CLOUDS", "MIN_DUPE")}
    yield
    for name, value in consts.items():
        setattr(clouds, name, value)
    theme.load(snap)


class StubView:
    """Stands in for CloudView: records what apply_theme and _apply_features
    receive."""

    def __init__(self, motion=True):
        self.motion = motion
        self.applied = []
        self.features = []

    def apply_theme(self, t):
        self.applied.append(t)

    def _apply_features(self, **kw):
        self.features.append(kw)


@pytest.fixture
def live_view(qapp, tmp_path, monkeypatch):
    """A real, never shown CloudView over an empty scan; the settings store
    is redirected to a file in ``tmp_path`` (yielded as the second value)."""
    settings = tmp_path / "settings.json"
    monkeypatch.setattr(shortcuts, "settings_path", lambda: settings)
    db = tmp_path / "empty.sqlite"
    _make_empty_db(db)
    v = clouds.CloudView(str(db))
    v.loader.stop()
    for timer in v.findChildren(QTimer):
        timer.stop()
    v.resize(1280, 800)
    yield v, settings
    v.loader.stop()
    v.close()


def _seed_scene(view) -> None:
    """One hand-made cloud with a type mix: enough for a type-bar segment
    and a hover tooltip, without a scanned tree behind it."""
    c = Cloud(1, "Mix", "Mix", 10_000_000, 100, 0, "dir")
    c.extension_bytes = {"bin": 9_000_000, "txt": 1_000_000}
    view.clouds = [c]
    view.total = 10_000_000
    view.panel = None
    view.hover_cloud = 0
    view.hover_dot = None
    view.hover_group = None
    view.hover_bar = None
    view.mouse = (640, 400)


# ---------------------------------------------------------------------- #
# construction: one row per Theme field, grouped as in theme.py          #
# ---------------------------------------------------------------------- #


def test_dialog_builds_with_one_row_per_theme_field(qapp):
    dlg = SettingsDialog(None)
    # One colour row per str field; the look floats are not colours and get
    # no row here (the Look sliders own them).
    names = [f.name for f in dataclasses.fields(theme.Theme)
             if isinstance(getattr(theme.DEFAULT, f.name), str)]
    assert set(dlg._swatches) == set(names)
    assert set(dlg._hexes) == set(names)
    assert len(dlg._swatches) == len(names)      # exactly one row each, none missing
    assert len(dlg._hexes) == len(names)
    dlg.close()


def test_rows_are_grouped_as_in_theme_py(qapp):
    groups = field_groups()
    flat = [name for _group, names in groups for name in names]
    # every colour field exactly once, in the source order of the Theme class
    assert flat == [f.name for f in dataclasses.fields(theme.Theme)
                    if isinstance(getattr(theme.DEFAULT, f.name), str)]
    # the section names are the `# -- ...` comments of theme.py, in order
    # ("look" carries the float fields, which get no colour rows)
    assert [name for name, _fields in groups] == [
        "background", "text", "folder cloud", "subfolder bubble",
        "file categories", "dust (many tiny files, too small for a cell)",
        "duplicates / links", "UI chrome", "mono", "look",
    ]


def test_rows_initialise_from_the_active_theme(qapp, restore_state, tmp_path):
    path = tmp_path / "active.json"
    path.write_text(json.dumps({"bg": "#102030", "hot": "#123456"}), encoding="utf-8")
    theme.load(path)
    dlg = SettingsDialog(None)
    assert dlg.theme.bg == "#102030"             # the working copy starts from the active theme
    assert dlg.theme.hot == "#123456"
    assert dlg._hexes["bg"].text() == "#102030"
    assert dlg._hexes["hot"].text() == "#123456"
    # untouched fields keep the default values
    assert dlg.theme.panel == theme.DEFAULT.panel
    dlg.close()


# ---------------------------------------------------------------------- #
# editing: swatch and hex field stay in sync with the working theme      #
# ---------------------------------------------------------------------- #


def test_hex_field_takes_over_the_row(qapp, restore_state):
    dlg = SettingsDialog(None)
    edit = dlg._hexes["bg"]
    edit.setText("#102030")
    dlg._commit_hex("bg")
    assert dlg.theme.bg == "#102030"
    assert dlg._hexes["bg"].text() == "#102030"

    edit2 = dlg._hexes["link"]
    edit2.setText("ff0000")                      # the leading # is optional
    dlg._commit_hex("link")
    assert dlg.theme.link == "#ff0000"
    assert dlg._hexes["link"].text() == "#ff0000"
    dlg.close()


def test_invalid_hex_is_reverted(qapp, restore_state):
    dlg = SettingsDialog(None)
    edit = dlg._hexes["hot"]
    edit.setText("not-a-colour")
    dlg._commit_hex("hot")
    assert dlg.theme.hot == theme.DEFAULT.hot    # the working theme is untouched
    assert edit.text() == theme.DEFAULT.hot      # and the row reverts
    dlg.close()


# ---------------------------------------------------------------------- #
# buttons                                                                #
# ---------------------------------------------------------------------- #


def test_apply_calls_apply_theme_on_the_view(qapp, restore_state):
    view = StubView()
    dlg = SettingsDialog(view)
    dlg._set_field("bg", "#112233")
    dlg._motion.setChecked(False)
    dlg._budget.setValue(800)
    dlg._min_dupe.setValue(4)
    dlg.apply()
    assert len(view.applied) == 1
    assert view.applied[0] is dlg.theme          # the working copy, unchanged otherwise
    assert view.applied[0].bg == "#112233"
    assert view.motion is False
    # the module constants the view reads at runtime follow the sliders
    from duplitree.ui import clouds
    assert clouds.FILE_BUDGET == 800
    assert clouds.MIN_DUPE == 4 * (1 << 20)
    assert clouds.MAX_CLOUDS == 250              # an untouched option keeps its value
    assert view.applied[0].panel == theme.DEFAULT.panel


def test_apply_without_a_view_activates_the_theme(qapp, restore_state):
    dlg = SettingsDialog(None)
    dlg._set_field("hot", "#654321")
    dlg.apply()
    assert theme.current().hot == "#654321"
    assert theme.color("hot").name().lower() == "#654321"
    dlg.close()


def test_reset_restores_defaults(qapp, restore_state):
    dlg = SettingsDialog(None)
    dlg._set_field("hot", "#123456")
    dlg._set_field("bg", "#010203")
    dlg._motion.setChecked(False)
    dlg._budget.setValue(4200)
    dlg.reset()
    assert dataclasses.asdict(dlg.theme) == dataclasses.asdict(theme.DEFAULT)
    assert dlg._hexes["hot"].text() == theme.DEFAULT.hot
    assert dlg._hexes["bg"].text() == theme.DEFAULT.bg
    assert dlg._motion.isChecked() is True
    assert dlg._density.value() == pytest.approx(clouds.DENSITY)
    assert dlg._budget.value() == 1600           # the code values, keep in sync with clouds.py
    dlg.close()


def test_save_writes_theme_json(qapp, restore_state, tmp_path, monkeypatch):
    monkeypatch.setattr(theme, "default_path", lambda: tmp_path / "theme.json")
    dlg = SettingsDialog(None)
    dlg._set_field("bg", "#203040")
    dlg.save()
    data = json.loads((tmp_path / "theme.json").read_text(encoding="utf-8"))
    assert data["bg"] == "#203040"
    assert data["hot"] == theme.DEFAULT.hot      # untouched fields are written too
    assert theme.current().bg == "#203040"       # Save also makes the theme active
    dlg.close()


def test_view_options_initialise_from_the_view(qapp, restore_state):
    view = StubView(motion=False)
    dlg = SettingsDialog(view)
    assert dlg._motion.isChecked() is False
    assert view.motion is False                  # constructing must not touch the view
    dlg.close()


def test_dialog_shows_and_closes(qapp, restore_state):
    dlg = SettingsDialog(None)
    dlg.show()
    assert dlg.isVisible()
    dlg.close()
    assert not dlg.isVisible()


# ---------------------------------------------------------------------- #
# collapsible sections: header buttons, default state, remembered set    #
# ---------------------------------------------------------------------- #


@pytest.fixture
def fresh_sections(monkeypatch):
    """The class-level open-state set back to the default (only Colours), so
    a fresh dialog starts from it regardless of earlier tests in the run."""
    monkeypatch.setattr(SettingsDialog, "_open_sections", {"colours"})


def test_fresh_dialog_only_colours_open(fresh_sections, qapp):
    dlg = SettingsDialog(None)
    dlg.show()
    assert list(dlg._sections) == ["colours", "look", "view", "features",
                                   "bin", "startup", "shortcuts"]
    for header, box in dlg._sections.values():
        assert header.text() and not box.title()  # the title shows once, on the header
        assert header.isCheckable()
    assert dlg.height() <= 660                   # compact opening height
    assert dlg._sections["colours"][1].isVisible()
    for key, (header, box) in dlg._sections.items():
        if key != "colours":
            assert not box.isVisible()           # every other body hidden
            assert not header.isChecked()
    dlg.close()


def test_dialog_opens_compact_when_no_section_is_open(monkeypatch, qapp):
    monkeypatch.setattr(SettingsDialog, "_open_sections", set())
    dlg = SettingsDialog(None)
    assert all(box.isHidden() for _header, box in dlg._sections.values())
    assert dlg.height() < 400                    # headers and chrome only
    dlg.close()


def test_header_clicks_toggle_only_their_section(fresh_sections, qapp):
    dlg = SettingsDialog(None)
    dlg.show()
    look_header, look_box = dlg._sections["look"]
    view_box = dlg._sections["view"][1]
    look_header.click()
    assert look_box.isVisible()                  # the body follows the header
    assert not view_box.isVisible()              # ...and only that section
    look_header.click()
    assert not look_box.isVisible()
    assert dlg._sections["colours"][1].isVisible()   # Colours untouched
    dlg.close()


def test_open_sections_survive_closing_and_reopening(fresh_sections, qapp):
    dlg = SettingsDialog(None)
    dlg.show()
    dlg._sections["bin"][0].click()              # open Bin on top of Colours
    assert dlg._sections["bin"][1].isVisible()
    dlg.close()
    dlg2 = SettingsDialog(None)
    dlg2.show()
    assert dlg2._sections["bin"][1].isVisible()      # Bin still open ...
    assert dlg2._sections["colours"][1].isVisible()  # ... and Colours (default)
    assert not dlg2._sections["look"][1].isVisible()
    dlg2._sections["startup"][0].click()         # open one more, then close
    dlg2.close()
    dlg3 = SettingsDialog(None)
    # not shown: isHidden() reflects the remembered state directly
    assert not dlg3._sections["bin"][1].isHidden()
    assert not dlg3._sections["startup"][1].isHidden()
    assert not dlg3._sections["colours"][1].isHidden()
    assert dlg3._sections["look"][1].isHidden()  # never opened
    dlg3.close()


# ---------------------------------------------------------------------- #
# features and display quality: defaults, store, reset, live apply       #
# ---------------------------------------------------------------------- #


def test_feature_rows_default_on_a_fresh_store(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(shortcuts, "settings_path", lambda: tmp_path / "settings.json")
    dlg = SettingsDialog(None)
    assert dlg._show_dupes.isChecked() is True
    assert dlg._show_type_bar.isChecked() is True
    assert dlg._show_subfolders.isChecked() is True
    assert dlg._show_tooltips.isChecked() is True
    assert dlg._unwrap.isChecked() is False          # the default hierarchy is strictly linear
    assert dlg._quality.currentIndex() == 0          # "high"
    assert dlg._scene_look.currentIndex() == 0       # "colour"
    dlg.close()


def test_feature_rows_read_the_stored_values(qapp, tmp_path, monkeypatch):
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"show_dupes": False,
                                    "display_quality": "low",
                                    "look": "mono"}),
                        encoding="utf-8")
    monkeypatch.setattr(shortcuts, "settings_path", lambda: settings)
    dlg = SettingsDialog(None)
    assert dlg._show_dupes.isChecked() is False
    assert dlg._show_type_bar.isChecked() is True    # an untouched key keeps its default
    assert dlg._quality.currentIndex() == 2          # "low"
    assert dlg._scene_look.currentIndex() == 1       # "mono"
    dlg.close()


def test_apply_hands_the_feature_rows_to_the_view_and_stores_them(qapp, restore_state,
                                                                  tmp_path, monkeypatch):
    settings = tmp_path / "settings.json"
    monkeypatch.setattr(shortcuts, "settings_path", lambda: settings)
    view = StubView()
    dlg = SettingsDialog(view)
    dlg._show_dupes.setChecked(False)
    dlg._unwrap.setChecked(True)
    dlg._quality.setCurrentIndex(1)                  # "medium"
    dlg.apply()
    assert view.features == [{
        "show_dupes": False, "show_type_bar": True, "show_subfolders": True,
        "show_tooltips": True, "unwrap_subfolders": True,
        "display_quality": "medium", "look": "colour"}]
    data = json.loads(settings.read_text(encoding="utf-8"))
    assert data[shortcuts.SHOW_DUPES_KEY] is False
    assert data[shortcuts.SHOW_TYPE_BAR_KEY] is True
    assert data[shortcuts.SHOW_SUBFOLDERS_KEY] is True
    assert data[shortcuts.SHOW_TOOLTIPS_KEY] is True
    assert data[shortcuts.UNWRAP_SUBFOLDERS_KEY] is True
    assert data[shortcuts.DISPLAY_QUALITY_KEY] == "medium"
    assert data[shortcuts.LOOK_KEY] == "colour"
    dlg.close()


def test_reset_restores_the_feature_defaults(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(shortcuts, "settings_path", lambda: tmp_path / "settings.json")
    dlg = SettingsDialog(None)
    dlg._show_dupes.setChecked(False)
    dlg._show_subfolders.setChecked(False)
    dlg._unwrap.setChecked(True)
    dlg._quality.setCurrentIndex(2)                  # "low"
    dlg._scene_look.setCurrentIndex(1)              # "mono"
    dlg.reset()
    assert dlg._show_dupes.isChecked() is True
    assert dlg._show_type_bar.isChecked() is True
    assert dlg._show_subfolders.isChecked() is True
    assert dlg._show_tooltips.isChecked() is True
    assert dlg._unwrap.isChecked() is False
    assert dlg._quality.currentIndex() == 0          # "high"
    assert dlg._scene_look.currentIndex() == 0       # "colour"
    dlg.close()


def test_apply_features_live_on_the_view(live_view):
    """The view applies the feature rows live: duplicates off drops the queued
    fingerprint work, the type bar stops taking hits, the hover card stops
    laying out, and toggling back on restores all of it."""
    view, _settings = live_view
    _seed_scene(view)
    bar_x, bar_y, bar_w, bar_h = view._type_bar_rect()
    at = QPointF(bar_x + bar_w / 2, bar_y + bar_h / 2)
    # Queued fingerprint work stands in the maps (the queue stays empty so the
    # still-running worker thread cannot race the assertions).
    view.prints["a.bin"] = b"x"
    view.print_seen.add("a.bin")
    view._apply_features(show_dupes=False, show_type_bar=True, show_subfolders=True,
                         show_tooltips=True, unwrap_subfolders=False, display_quality="high")
    assert view.show_dupes is False
    assert view.print_q.empty() and view.prints == {} and view.print_seen == set()
    assert view._bar_segment_at(at) is not None      # the type bar still takes hits
    assert view._tip_layout() is not None            # and the tooltips still lay out
    view._apply_features(show_dupes=False, show_type_bar=False, show_subfolders=True,
                         show_tooltips=True, unwrap_subfolders=False, display_quality="high")
    assert view._bar_segment_at(at) is None
    view._apply_features(show_dupes=False, show_type_bar=False, show_subfolders=True,
                         show_tooltips=False, unwrap_subfolders=False, display_quality="low")
    assert view._tip_layout() is None
    assert view.display_quality == "low"
    view._apply_features(show_dupes=True, show_type_bar=True, show_subfolders=True,
                         show_tooltips=True, unwrap_subfolders=False, display_quality="high")
    assert view.show_dupes is True
    assert view._bar_segment_at(at) is not None
    assert view._tip_layout() is not None
    assert view.display_quality == "high"


# ---------------------------------------------------------------------- #
# Task 66b review regressions: stale hovers after toggles, quality on    #
# loader-delivered rows, hidden subfolders stay non-interactive          #
# ---------------------------------------------------------------------- #


def test_disabling_dupes_resets_stale_link_hover(live_view):
    """Pressing D while a link is hovered drops the hover with the links: the
    emptied link list must not crash the info card or the tooltip layout."""
    view, _settings = live_view
    view.startup_phase = None      # D is a scene-phase key; the startup view takes only esc/quit
    _seed_scene(view)
    c = view.clouds[0]
    c.dots = [Dot("a.bin", "a.bin", 5_000_000, 0, x=-10.0, y=0.0, r=8.0),
              Dot("b.bin", "b.bin", 5_000_000, 0, x=10.0, y=0.0, r=8.0)]
    for d in c.dots:               # matching fingerprints: one duplicate link
        view.prints[view._abs(d)] = b"same"
        view.print_seen.add(view._abs(d))
    view._rebuild_dupes()
    assert len(view.links) == 1
    view.hover_link = 0            # the link under the pointer
    view.hover_dot = None
    view.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, int(Qt.Key_D), Qt.KeyboardModifier.NoModifier))
    assert view.show_dupes is False
    assert view.links == []
    assert view.hover_link == -1   # the stale hover went with the links
    # and both hover layouts index it safely now
    assert view._info_layout() is not None
    assert view._tip_layout() is not None
    for d in c.dots:               # the fingerprints were discarded with the links
        view.prints[view._abs(d)] = b"same"
        view.print_seen.add(view._abs(d))
    view.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, int(Qt.Key_D), Qt.KeyboardModifier.NoModifier))
    assert view.show_dupes is True
    assert len(view.links) == 1    # toggling back on rebuilds the link


def test_rebuild_dupes_aims_beans_and_drops_only_changed_rows(live_view):
    """120c: every dupe-link end gets twin_dir - the world angle (cloud
    position + dot position) toward its linked partner, the group's first
    member toward its nearest linked member; every other dot stays None and
    switching duplicates off clears them all; only the clouds a twin_dir
    changed lose their cached GPU rows."""
    view, _settings = live_view
    view.startup_phase = None
    c0 = Cloud(1, "A", "A", 15_000_000, 2, 0, "dir")
    c1 = Cloud(2, "B", "B", 7_000_000, 2, 0, "dir")
    c0.x, c0.y = -100.0, 0.0
    c1.x, c1.y = 200.0, 50.0
    a = Dot("a.bin", "a.bin", 5_000_000, 0, x=-10.0, y=0.0, r=8.0)
    b = Dot("b.bin", "b.bin", 5_000_000, 0, x=10.0, y=0.0, r=8.0)
    c = Dot("c.bin", "c.bin", 5_000_000, 0, x=30.0, y=40.0, r=8.0)
    d = Dot("d.bin", "d.bin", 7_000_000, 0, x=0.0, y=0.0, r=6.0)
    c0.dots = [a, b]
    c1.dots = [c, d]
    view.clouds = [c0, c1]
    view.total = 22_000_000
    view.panel = None
    for dot in (a, b, c):             # matching fingerprints: one duplicate group
        view.prints[view._abs(dot)] = b"same"
        view.print_seen.add(view._abs(dot))
    # A cached row buffer per cloud, as a painted frame would leave it.
    view.gpu_static[0] = (c0.dots, None, None, None, None)
    view.gpu_static[1] = (c1.dots, None, None, None, None)
    view.gpu_slot_dots[("c", 0)] = c0.dots
    view.gpu_slot_dots[("c", 1)] = c1.dots
    view._rebuild_dupes()
    # The group {a, b, c}: a is the first member with two partners and aims
    # at the nearer one (b); b and c aim at a; d has no link and stays None.
    assert a.twin_dir == pytest.approx(0.0)                    # b sits at +x of a
    assert b.twin_dir == pytest.approx(math.pi)                # a sits at -x of b
    c_want = math.atan2(c0.y + a.y - (c1.y + c.y), c0.x + a.x - (c1.x + c.x))
    assert c.twin_dir == pytest.approx(c_want)
    assert d.twin_dir is None
    # Both clouds changed (c joins the group with a), so both lose their rows.
    assert view.gpu_static == {} and view.gpu_slot_dots == {}
    # A second rebuild with the same links changes no twin_dir: the cached
    # rows of both clouds stay.
    view.gpu_static[0] = (c0.dots, None, None, None, None)
    view.gpu_static[1] = (c1.dots, None, None, None, None)
    view.gpu_slot_dots[("c", 0)] = c0.dots
    view.gpu_slot_dots[("c", 1)] = c1.dots
    view._rebuild_dupes()
    assert set(view.gpu_static) == {0, 1}
    assert set(view.gpu_slot_dots) == {("c", 0), ("c", 1)}
    # Switching duplicates off clears every bean direction and drops the rows.
    view.show_dupes = False
    view._rebuild_dupes()
    assert a.twin_dir is None and b.twin_dir is None
    assert c.twin_dir is None and d.twin_dir is None
    assert view.links == []
    assert view.gpu_static == {} and view.gpu_slot_dots == {}


def test_hidden_subfolders_are_not_interactive(live_view):
    """With the subfolder membranes off, group bubbles take no hover: the toggle
    drops the group hover, hover resolution stays off, and a stale group hover
    never leaks into the info card or the tooltip again."""
    view, _settings = live_view
    _seed_scene(view)
    c = view.clouds[0]
    g = Group(2, "photos", "photos", 2_000_000, 20)
    g.r = 20.0
    c.groups = [g]
    # The pointer sits on the cloud's centre: on its only group bubble.
    view.mouse = (640.0, 400.0)
    view._update_hover()
    assert view.hover_group == (0, 0)          # visible: the bubble is interactive
    view._apply_features(show_dupes=True, show_type_bar=True, show_subfolders=False,
                         show_tooltips=True, unwrap_subfolders=False, display_quality="high")
    assert view.show_subfolders is False
    assert view.hover_group is None            # the toggle drops the group hover
    view._update_hover()
    assert view.hover_group is None            # ...and hover resolution stays off
    view.hover_group = (0, 0)                  # a stale hover from before the toggle
    info = view._info_layout()
    assert info is not None and info[1][0] == c.name      # cloud info, not the group's
    tip = view._tip_layout()
    assert tip is not None and tip[1] == c.name
    view._apply_features(show_dupes=True, show_type_bar=True, show_subfolders=True,
                         show_tooltips=True, unwrap_subfolders=False, display_quality="high")
    info = view._info_layout()
    assert info is not None and info[1][0] == f"{c.name}/{g.name}"


def test_loader_delivered_rows_respect_the_display_quality(live_view):
    """The loader builds the GPU rows on its thread with every speck; the view
    thins them to the display quality on the way into gpu_static (no dot_rows
    rebuild on the UI thread): "low" drops all specks, "high" keeps them, and
    the dust circle itself is untouched."""
    view, _settings = live_view
    view.startup_phase = None
    view._scene_seq = 0                     # discard any scene handoff from construction
    view._scene_in = None
    view._pending_nav = None
    _seed_scene(view)
    c = view.clouds[0]
    d = Dot("2 smaller files", "misc", 64, 0, dust=2, x=0.0, y=0.0, r=20.0)
    d.specks = [(0.2, 0.5), (0.5, 2.0), (0.8, 4.0), (0.4, 5.0)]
    d.speck_extensions = ("bin", "bin", "txt", "bin")
    c.dots = [d]
    gen = view.loader.gen
    view.loader._publish_rows(gen, 0, dot_rows(c.dots))
    view.results.put((gen, 0, c.dots, 20.0, []))
    view._apply_features(show_dupes=True, show_type_bar=True, show_subfolders=True,
                         show_tooltips=True, unwrap_subfolders=False, display_quality="low")
    view._tick()
    st = view.gpu_static[0]
    assert st[0] is c.dots
    assert not (st[1][:, 3] == gpu.SPECK).any()      # low: no speck rows at all
    assert (st[1][:, 3] == gpu.DUST).any()           # the dust circle stays
    view.loader._publish_rows(gen, 0, dot_rows(c.dots))
    view.results.put((gen, 0, c.dots, 20.0, []))
    view._apply_features(show_dupes=True, show_type_bar=True, show_subfolders=True,
                         show_tooltips=True, unwrap_subfolders=False, display_quality="high")
    view._tick()
    st = view.gpu_static[0]
    assert (st[1][:, 3] == gpu.SPECK).sum() == len(d.specks)
