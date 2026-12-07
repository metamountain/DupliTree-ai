"""The cloud view's binding table and the app's per-user settings store.

``BINDINGS`` is the one table of (key, action) rows behind the help overlay
(F1 / ?): one row per binding, in display order.  The keyboard rows also
carry their machine codes (Qt key + Shift/Ctrl/Alt), which
``CloudInput.keyPressEvent`` dispatches on via :func:`action_for` - so the
overlay can never list a key the view does not handle, or miss one it does.
The mouse rows name the behaviour of ``mousePressEvent`` and ``wheelEvent``;
tests keep them in sync with those handlers.

The settings store is a small key-value JSON file that sits next to
``theme.json`` in the Qt per-app config location (the same place the
Settings window writes its theme).  Reading never raises: a missing or
broken file simply yields an empty store.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from PySide6.QtCore import Qt

from duplitree.ui import theme

# -- the one binding table -----------------------------------------------------

# The one-line first-start hint at the bottom of the view, how long it stays
# up, and the settings key that remembers it was shown.
HINT_TEXT = "F1 help · F11 fullscreen · Ctrl+Q quit"
HINT_KEY = "hint_seen"
HINT_FADE_S = 6.0

# Settings key that remembers the Everything onboarding hint on the start
# screen was dismissed ("Don't show again"); the hint then never reappears.
EVERYTHING_HINT_KEY = "everything_hint_dismissed"

# Progressive intro: filesystem walk threads for the startup scan (read by
# duplitree.ui.app at start-up).  The default is the measured optimum of
# the parallel-walk bench (audit 53): the walk is GIL-bound per entry, so
# one worker beats four or sixteen threads.  0 = auto
# (snapshot.default_worker_count).
SCAN_WORKERS_KEY = "scan_workers"
SCAN_WORKERS_DEFAULT = 1

# Bin settings (persisted with the other settings): whether "Delete…"
# moves items to the Duplitree bin (on, the default: journal + undo) or
# straight to the OS trash (Recycle Bin / Trash), and the bin size that
# triggers the non-blocking size warning (in GB; the warning also fires
# at 10 % of the volume, whichever is higher).
BIN_USE_KEY = "bin_use"
BIN_USE_DEFAULT = True

BIN_WARN_GB_KEY = "bin_warn_gb"
BIN_WARN_GB_DEFAULT = 20.0

# Display feature toggles (persisted with the other settings): read at CloudView
# start-up and applied live from the settings window or the view's own keys.
SHOW_DUPES_KEY = "show_dupes"
SHOW_DUPES_DEFAULT = True

SHOW_TYPE_BAR_KEY = "show_type_bar"
SHOW_TYPE_BAR_DEFAULT = True

SHOW_SUBFOLDERS_KEY = "show_subfolders"
SHOW_SUBFOLDERS_DEFAULT = True

SHOW_TOOLTIPS_KEY = "show_tooltips"
SHOW_TOOLTIPS_DEFAULT = True

# Strictly linear folder hierarchy by default: a cloud shows its direct child
# subfolders.  Only when this is on does a subfolder holding most (>= 80 %)
# of the cloud get opened up into its own subfolders.
UNWRAP_SUBFOLDERS_KEY = "unwrap_subfolders"
UNWRAP_SUBFOLDERS_DEFAULT = False

# Display quality of the soft particles: "high" keeps every link streak and
# dust speck, "medium" keeps half of each, "low" drops them entirely (software
# GL / slow GPUs).
DISPLAY_QUALITY_KEY = "display_quality"
DISPLAY_QUALITY_DEFAULT = "high"
DISPLAY_QUALITIES = ("high", "medium", "low")

# The scene look (persisted with the other settings): "colour" (the default,
# byte-identical to every frame before mono existed) or "mono" (black and
# white, category dot densities).  Key M toggles it live.
LOOK_KEY = "look"
LOOK_DEFAULT = "colour"
LOOKS = ("colour", "mono")


def bin_use() -> bool:
    """Whether "Delete…" moves items to the Duplitree bin (the code default
    when the store has no entry or a broken one)."""
    return bool(load_settings().get(BIN_USE_KEY, BIN_USE_DEFAULT))


def bin_warn_gb() -> float:
    """The bin size in GB that triggers the size warning (the code default
    on a missing or broken entry)."""
    try:
        return float(load_settings().get(BIN_WARN_GB_KEY,
                                         BIN_WARN_GB_DEFAULT))
    except (TypeError, ValueError):
        return BIN_WARN_GB_DEFAULT


def show_dupes() -> bool:
    """Whether duplicate links are shown (and background fingerprinting runs);
    the code default on a missing or broken entry."""
    return bool(load_settings().get(SHOW_DUPES_KEY, SHOW_DUPES_DEFAULT))


def show_type_bar() -> bool:
    """Whether the bottom file-type bar is shown; the code default on a
    missing or broken entry."""
    return bool(load_settings().get(SHOW_TYPE_BAR_KEY, SHOW_TYPE_BAR_DEFAULT))


def show_subfolders() -> bool:
    """Whether nested level-2 subfolder membranes are drawn; the code default
    on a missing or broken entry."""
    return bool(load_settings().get(SHOW_SUBFOLDERS_KEY, SHOW_SUBFOLDERS_DEFAULT))


def show_tooltips() -> bool:
    """Whether hover tooltips are shown; the code default on a missing or
    broken entry."""
    return bool(load_settings().get(SHOW_TOOLTIPS_KEY, SHOW_TOOLTIPS_DEFAULT))


def unwrap_subfolders() -> bool:
    """Whether a subfolder holding most (>= 80 %) of a cloud is opened up
    into its own subfolders (off: the cloud shows its direct children only);
    the code default on a missing or broken entry."""
    return bool(load_settings().get(UNWRAP_SUBFOLDERS_KEY,
                                    UNWRAP_SUBFOLDERS_DEFAULT))


def display_quality() -> str:
    """The display quality of the soft particles ("high", "medium" or "low";
    the code default on a missing or broken entry)."""
    value = load_settings().get(DISPLAY_QUALITY_KEY, DISPLAY_QUALITY_DEFAULT)
    if isinstance(value, str) and value in DISPLAY_QUALITIES:
        return value
    return DISPLAY_QUALITY_DEFAULT


def look() -> str:
    """The scene look ("colour" or "mono"; the code default on a missing or
    broken entry)."""
    value = load_settings().get(LOOK_KEY, LOOK_DEFAULT)
    if isinstance(value, str) and value in LOOKS:
        return value
    return LOOK_DEFAULT

_SHIFT, _CTRL, _ALT = Qt.ShiftModifier, Qt.ControlModifier, Qt.AltModifier


@dataclasses.dataclass(frozen=True)
class Binding:
    """One row of the help overlay: what the key is, and what it does.

    ``codes`` are the machine codes of the keyboard rows - (Qt key,
    Shift/Ctrl/Alt flags) pairs; the mouse rows carry none.  ``id`` is the
    short name keyPressEvent dispatches on.
    """

    id: str
    key: str
    action: str
    codes: tuple[tuple[int, frozenset[int]], ...] = ()


BINDINGS: tuple[Binding, ...] = (
    Binding("click", "click", "open a folder or open a link's action menu"),
    Binding("right-click", "right-click", "file, link or folder menu; empty space: zoom out (stops at the opened root)"),
    Binding("wheel", "mouse wheel", "in: dive into the folder under the cursor; out: zoom out (stops at the opened root)"),
    Binding("history", "mouse back / forward", "history: back / forward"),
    Binding("escape", "Esc", "close the overlay or the action panel - then zoom out (stops at the opened root)",
            codes=((int(Qt.Key_Escape), frozenset()),)),
    Binding("up", "Up / Backspace", "zoom out (stops at the opened root)",
            codes=((int(Qt.Key_Up), frozenset()), (int(Qt.Key_Backspace), frozenset()))),
    Binding("home", "Home", "back to the start screen (the corner menu in the top-right)",
            codes=((int(Qt.Key_Home), frozenset()),)),
    Binding("down", "Down", "zoom in: the folder we came from, else the biggest one",
            codes=((int(Qt.Key_Down), frozenset()),)),
    Binding("back", "Left / Alt+Left", "history: back",
            codes=((int(Qt.Key_Left), frozenset()), (int(Qt.Key_Left), frozenset({Qt.AltModifier.value})))),
    Binding("forward", "Right / Alt+Right", "history: forward",
            codes=((int(Qt.Key_Right), frozenset()), (int(Qt.Key_Right), frozenset({Qt.AltModifier.value})))),
    Binding("search", "Ctrl+F / /", "instant search over the archive; Up/Down walk the hits, Enter opens one",
            codes=((int(Qt.Key_F), frozenset({Qt.ControlModifier.value})),
                   (int(Qt.Key_Slash), frozenset()))),
    Binding("motion", "W", "pause or resume the cloud motion",
            codes=((int(Qt.Key_W), frozenset()),)),
    Binding("look", "M", "Mono look on / off",
            codes=((int(Qt.Key_M), frozenset()),)),
    Binding("dupes", "D", "duplicate links and waste view on / off",
            codes=((int(Qt.Key_D), frozenset()),)),
    Binding("type_bar", "T", "the file-type bar on / off",
            codes=((int(Qt.Key_T), frozenset()),)),
    Binding("open_bin", "B", "open the bin view",
            codes=((int(Qt.Key_B), frozenset()),)),
    Binding("analyse", "Ctrl+Shift+A", "analyse the snapshot for cleanup proposals",
            codes=((int(Qt.Key_A), frozenset({Qt.ControlModifier.value, Qt.ShiftModifier.value})),)),
    Binding("undo", "Ctrl+Z", "undo the last removal",
            codes=((int(Qt.Key_Z), frozenset({Qt.ControlModifier.value})),)),
    Binding("settings", "F2", "settings window",
            codes=((int(Qt.Key_F2), frozenset()),)),
    Binding("fullscreen", "F11", "fullscreen on / off",
            codes=((int(Qt.Key_F11), frozenset()),)),
    Binding("quit", "Ctrl+Q", "quit DupliTree",
            codes=((int(Qt.Key_Q), frozenset({Qt.ControlModifier.value})),)),
    Binding("help", "F1 or ?", "toggle this help overlay",
            codes=((int(Qt.Key_F1), frozenset()),
                   (int(Qt.Key_Slash), frozenset({Qt.ShiftModifier.value})),
                   (int(Qt.Key_Question), frozenset()),
                   (int(Qt.Key_Question), frozenset({Qt.ShiftModifier.value})))),
)

# (Qt key, control modifiers) -> binding id, flattened from the table above.
_BY_CODE: dict[tuple[int, frozenset[int]], str] = {
    code: binding.id for binding in BINDINGS for code in binding.codes
}

_CONTROL = _SHIFT | _CTRL | _ALT


def action_for(event) -> str | None:
    """The binding id of a key event, or None for a key the view does not handle.

    Only Shift/Ctrl/Alt count as modifiers: any other modifier (Meta, sticky
    ones) must not break a binding.
    """
    mods = event.modifiers() & _CONTROL
    flags = frozenset(flag.value for flag in (_SHIFT, _CTRL, _ALT) if mods & flag)
    return _BY_CODE.get((int(event.key()), flags))


# -- the settings store ----------------------------------------------------------
# A key-value JSON file next to theme.json in the Qt per-app config location.


def settings_path() -> Path:
    """The settings file, next to ``theme.json`` in the Qt per-app config location."""
    return theme.default_path().with_name("settings.json")


def load_settings(path: Path | str | None = None) -> dict:
    """The stored settings as a dict; a missing or broken file yields an empty store."""
    path = Path(path) if path is not None else settings_path()
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {k: v for k, v in raw.items() if isinstance(k, str)}


def save_settings(path: Path | str | None = None, data: dict | None = None) -> Path:
    """Write ``data`` (default: the store at ``path``) to the settings file."""
    path = Path(path) if path is not None else settings_path()
    if data is None:
        data = load_settings(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def mark_hint_seen() -> None:
    """Remember in the settings store that the first-start hint has been shown."""
    data = load_settings()
    if not data.get(HINT_KEY, False):
        data[HINT_KEY] = True
        save_settings(None, data)
