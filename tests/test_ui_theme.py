"""Tests for the central theme module (duplitree.ui.theme).

The module must keep the pre-theme look exactly: ``Theme.DEFAULT`` is pinned
field by field below, and save/load must round-trip it without change.
"""
import dataclasses
import json

import pytest
from PySide6.QtGui import QColor

from duplitree.ui import theme

# The pre-theme colours of the cloud view and the list views, per field.
EXPECTED_DEFAULTS = {
    "bg": "#000000", "panel": "#0b0b0b", "line": "#1e1e1e", "scrim": "#000000",
    "text": "#d0d0d0", "text_dim": "#6a6a6a", "text_bright": "#ebebeb",
    "text_faint": "#969696", "text_ghost": "#5f5f5f",
    "label_name": "#ebf0f5", "gone": "#c8c8c8", "white": "#ffffff",
    "folder_tint": "#5a6f96",
    "subfolder": "#9a9aa4", "label_mixed": "#afafb4",
    "cat_images": "#5b8ab9", "cat_video": "#b96e5b", "cat_audio": "#a65bb9",
    "cat_documents": "#b9b55b", "cat_archives": "#b9925b", "cat_models": "#825bb9",
    "cat_programs": "#5b5eb9", "cat_build": "#b95b67", "cat_data": "#b95b8a",
    "cat_3d": "#92b95b", "cat_fonts": "#b95ba9", "cat_text_logs": "#63b95b",
    "cat_code": "#5bb98a", "cat_other": "#9e9e9e",
    "dust_rim": "#6a6a6a", "dust_rim_hot": "#a3a3a3", "dust_fill": "#787878",
    "dust_spark": "#dcdcdc", "share_loading": "#3c3c3c",
    "link": "#cd7aa1", "link_rest": "#c8c8d2",
    "flow_delete": "#cd7a7a", "status_same": "#7acd7a", "status_differ": "#ccaa7a",
    "status_error": "#cd7a7a", "syn_halo": "#96969e", "syn_core_0": "#afafb6",
    "syn_core_1": "#7d7d84", "syn_core_2": "#a0a0a8", "action_move": "#966969",
    "action_close": "#787878", "action_disabled": "#505050",
    "hot": "#4fc3f7", "select": "#203040", "conflict": "#cd7a7a",
    "menu_bg": "#08080c", "menu_text": "#ebebeb", "menu_border": "#5f5f64",
    "menu_sep": "#3a3a40",
    "toast_bg": "#08080c", "hint_bg": "#0c0c12", "panel_bg": "#08080a",
    "panel_link": "#e6e6f0", "box_bg": "#141414", "button_bg": "#060608",
    "head_lit": "#ebebeb", "head_dim": "#5a5a5a",
    "head_line": "#5a5a5a", "tag_bg": "#000000", "label_lit": "#0a0a0e",
    "label_off": "#6e6e6e",
    "status_ok": "#7acd7a", "status_bad": "#cd7a7a", "status_wait": "#5f5f5f",
    "mono_fill": "#0e0e0e", "mono_rim": "#ffffff", "mono_dot": "#ffffff",
    "mono_memb": "#8a8a8a", "mono_text": "#d0d0d0",
}

# The membrane/dirt/cell look floats of the default theme (not colours, so they
# are not in EXPECTED_DEFAULTS and get no settings colour row).
LOOK_DEFAULTS = {"memb_tint": 0.2, "memb_opacity": 3.6, "dirt_strength": 1.81,
                 "dirt_light": 0.14, "dirt_shadow": 0.5,
                 "cell_brightness": 0.64, "cell_saturation": 1.04,
                 "cell_opacity": 1.46, "cell_gloss": 1.11,
                 "mono_dirt": 0.35}


@pytest.fixture
def restore_theme(tmp_path):
    """Snapshot the active theme and restore it after the test."""
    snap = tmp_path / "snapshot.json"
    theme.save(snap, theme.current())
    yield
    theme.load(snap)


def test_default_theme_is_pinned(restore_theme):
    """DEFAULT reproduces the pre-theme look exactly, field by field."""
    assert {f.name: getattr(theme.DEFAULT, f.name) for f in dataclasses.fields(theme.Theme)} \
        == {**EXPECTED_DEFAULTS, **LOOK_DEFAULTS}
    assert set(EXPECTED_DEFAULTS) | set(LOOK_DEFAULTS) == {f.name for f in dataclasses.fields(theme.Theme)}
    for name, hexval in EXPECTED_DEFAULTS.items():
        assert QColor(theme.color(name)) == QColor(hexval)
    t42 = theme.tint("white", 42)
    assert (t42.alpha(), t42.red(), t42.green(), t42.blue()) == (42, 255, 255, 255)
    assert theme.tint("link_rest", 120).name() == "#c8c8d2"


def test_default_round_trip(tmp_path, restore_theme):
    path = tmp_path / "theme.json"
    theme.save(path)
    loaded = theme.load(path)
    assert loaded == theme.DEFAULT
    assert theme.current() == theme.DEFAULT
    assert theme.color("bg") == QColor("#000000")


def test_broken_json_falls_back_to_default(tmp_path, restore_theme):
    path = tmp_path / "theme.json"
    path.write_text("{ this is not json", encoding="utf-8")
    assert theme.load(path) == theme.DEFAULT
    assert theme.color("bg") == QColor("#000000")


def test_missing_file_falls_back_to_default(tmp_path, restore_theme):
    assert theme.load(tmp_path / "nope.json") == theme.DEFAULT


def test_non_dict_json_falls_back_to_default(tmp_path, restore_theme):
    path = tmp_path / "theme.json"
    path.write_text("[\"bg\", \"#000000\"]", encoding="utf-8")
    assert theme.load(path) == theme.DEFAULT


def test_bom_prefix_is_accepted(tmp_path, restore_theme):
    path = tmp_path / "theme.json"
    path.write_text(json.dumps({"bg": "#102030"}), encoding="utf-8")
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
    t = theme.load(path)
    assert t.bg == "#102030"
    assert t.text == EXPECTED_DEFAULTS["text"]     # missing keys take the default


def test_unknown_keys_ignored_and_bad_values_defaulted(tmp_path, restore_theme):
    path = tmp_path / "theme.json"
    path.write_text(json.dumps({
        "bg": "#102030",          # valid: applied
        "text": "not-a-colour",   # invalid hex: default kept
        "hot": 42,                # not a string: default kept
        "no_such_field": "#ffffff",  # unknown: ignored
    }), encoding="utf-8")
    t = theme.load(path)
    assert t.bg == "#102030"
    assert t.text == EXPECTED_DEFAULTS["text"]
    assert t.hot == EXPECTED_DEFAULTS["hot"]


def test_changed_field_is_applied_by_color(tmp_path, restore_theme):
    path = tmp_path / "theme.json"
    data = json.loads(json.dumps({f: EXPECTED_DEFAULTS[f] for f in EXPECTED_DEFAULTS}))
    data["link"] = "#00ff00"
    path.write_text(json.dumps(data), encoding="utf-8")
    t = theme.load(path)
    assert t.link == "#00ff00"
    assert theme.color("link") == QColor("#00ff00")
    assert theme.current().link == "#00ff00"
    # every other colour is untouched
    assert theme.color("bg") == QColor("#000000")
    assert theme.color("cat_images") == QColor(EXPECTED_DEFAULTS["cat_images"])


def test_saving_a_custom_theme_round_trips(tmp_path, restore_theme):
    custom = dataclasses.replace(theme.DEFAULT, folder_tint="#123456", hot="#654321")
    path = tmp_path / "custom.json"
    theme.save(path, custom)
    assert theme.load(path) == custom
    assert theme.color("folder_tint") == QColor("#123456")


def test_current_matches_color():
    """color() and current() must never disagree for the active theme."""
    for f in dataclasses.fields(theme.Theme):
        value = getattr(theme.current(), f.name)
        if not isinstance(value, str):
            continue                      # look floats are not colours
        assert theme.color(f.name) == QColor(value)


def test_look_floats_round_trip_and_bad_values_default(tmp_path, restore_theme):
    """The look floats persist as JSON numbers; a string, a bool, a negative or
    a non-finite value falls back to the field default."""
    path = tmp_path / "theme.json"
    path.write_text(
        '{"memb_tint": 0.5, "dirt_strength": 2, "dirt_light": "0.3", '
        '"dirt_shadow": true, "memb_opacity": -1.5, "cell_brightness": NaN, '
        '"cell_saturation": Infinity, "cell_opacity": 2.25, "cell_gloss": 0.0, '
        '"mono_dirt": 0.7}',
        encoding="utf-8",
    )
    t = theme.load(path)
    assert t.memb_tint == 0.5
    assert t.dirt_strength == 2.0 and isinstance(t.dirt_strength, float)
    assert t.dirt_light == theme.DEFAULT.dirt_light
    assert t.dirt_shadow == theme.DEFAULT.dirt_shadow
    assert t.memb_opacity == theme.DEFAULT.memb_opacity
    assert t.cell_brightness == theme.DEFAULT.cell_brightness
    assert t.cell_saturation == theme.DEFAULT.cell_saturation
    assert t.cell_opacity == 2.25
    assert t.cell_gloss == 0.0
    assert t.mono_dirt == 0.7
    out = tmp_path / "out.json"
    theme.save(out, t)
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["memb_tint"] == 0.5 and data["dirt_strength"] == 2.0
    assert data["cell_opacity"] == 2.25 and data["cell_gloss"] == 0.0
    assert data["mono_dirt"] == 0.7
