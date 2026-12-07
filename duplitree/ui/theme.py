"""Central theme: every colour of the cloud view.

Each colour is one field of :class:`Theme`, grouped by role; values are
hex strings ``"#rrggbb"`` or ``"#aarrggbb"`` (``QColor(str)`` format).
The ``# -- look`` section holds float look values (membrane/dirt/cell), not
colours.  ``DEFAULT`` reproduces the pre-theme look exactly, so nothing
changes until the user edits the file.  ``load``/``save`` persist a theme
to ``theme.json`` in the Qt per-app config location; unknown keys are
ignored, missing keys fall back to the default, and a missing or broken
file never raises.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import math
import sys
from dataclasses import dataclass
from functools import lru_cache
from hashlib import blake2s
from pathlib import Path

from PySide6.QtCore import QStandardPaths
from PySide6.QtGui import QColor

from duplitree import platform

log = logging.getLogger("duplitree.theme")


# Category, theme anchor, file extensions. Each family has a fixed hue range.
FILE_CATEGORIES = [
    ("Images", "cat_images", "jpg jpeg png gif bmp tif tiff webp heic raw cr2 nef arw dng psd kra exr hdr svg ico avif cube 8bi"),
    ("Video", "cat_video", "mp4 mkv mov avi wmv webm m4v mts mpg mpeg"),
    ("Audio", "cat_audio", "mp3 wav flac ogg m4a aac wma"),
    ("Documents", "cat_documents", "pdf doc docx xls xlsx ppt pptx txt md odt ods rtf csv epub"),
    ("Archives", "cat_archives", "zip 7z rar tar gz bz2 xz zst iso img vhd vhdx wim cab pack idx whl jar pak pkg mzp"),
    ("Models", "cat_models", "gguf safetensors ckpt pt pth bin onnx ninfer h5 npz npy tflite sft pat engine trt"),
    ("Programs", "cat_programs", "exe dll msi sys pyd so lib node wasm"),
    ("Build output", "cat_build", "pdb obj pch ilk o a exp iobj ipdb idb tlog pyc pyo map lastbuildstate"),
    ("Data", "cat_data", "jsonl sqlite db db-wal db-shm mdb parquet sst sql arrow feather pkl pickle lmdb mdx tfrecord"),
    ("3D", "cat_3d", "glb gltf blend fbx usd usda usdc usdz stl ply abc vdb 3ds max ma mb"),
    ("Fonts", "cat_fonts", "ttf otf woff woff2 fon"),
    ("Text & logs", "cat_text_logs", "log patch diff rst pod tex mo po ini cfg conf xml nfo"),
    ("Code", "cat_code", "py js ts tsx c cpp h hpp cs java rs go json yaml yml toml html css ipynb ps1 bat mjs cjs pyi pl pm swift cmake sh lua kt"),
    ("Other", "cat_other", ""),
]
_FAMILY_HUES = (210, 12, 288, 58, 35, 265, 238, 352, 330, 85, 310, 115, 150)
# Early entries are the common formats. Farthest-point tones in (dh, sat, light)
# keep both intra-family formats (e.g. jpg/png/psd) and neighbouring hue families distinct.
_FILE_TONES = (
    (0, 96, 54), (7, 96, 38), (-7, 96, 62), (7, 74, 62),
    (7, 52, 50), (-7, 96, 74), (-7, 74, 38), (7, 96, 50),
    (7, 74, 50), (7, 52, 38), (-7, 52, 62), (7, 74, 74),
    (-7, 52, 50), (-7, 74, 62), (-7, 96, 38), (-7, 74, 50),
    (7, 74, 38), (7, 96, 62), (-7, 96, 50), (-7, 52, 38),
    (7, 52, 62), (0, 74, 50), (0, 96, 50), (-7, 74, 74),
    (0, 96, 38), (0, 96, 62), (7, 96, 74), (0, 74, 38),
    (0, 74, 62), (0, 52, 50), (0, 96, 74), (0, 52, 38),
)
_KNOWN_EXTENSIONS = {
    ext: ((hue + dh) % 360, saturation, lightness)
    for hue, (_, _, extensions) in zip(_FAMILY_HUES, FILE_CATEGORIES)
    for ext, (dh, saturation, lightness) in zip(extensions.split(), _FILE_TONES)
}


def file_extension(name: str) -> str:
    """Return the case-insensitive final suffix, excluding extensionless dotfiles."""
    stem, dot, ext = name.rpartition(".")
    return ext.lower() if dot and stem.strip(".") else ""


def extension_color(extension: str) -> QColor:
    """Colour shared by cells, dust and the legend for a file extension."""
    return _extension_color(extension.lower()) if extension else color("cat_other")


@lru_cache(maxsize=8192)
def _extension_color(extension: str) -> QColor:
    hsl = _KNOWN_EXTENSIONS.get(extension)
    if hsl is None:
        digest = blake2s(extension.encode("utf-8", "surrogatepass"),
                         key=b"Duplitree file types", digest_size=4).digest()
        hsl = (int.from_bytes(digest[:2], "big") % 360, 55 + digest[2] % 30, 50 + digest[3] % 21)
    hue, saturation, lightness = hsl
    # Matte look on black: compress the tone table into a muted band.
    saturation = 16 + saturation * 0.36
    lightness = 40 + (lightness - 38)
    return QColor.fromHslF(hue / 360, saturation / 100, lightness / 100)


@dataclass
class Theme:
    """One field per colour role; values are ``"#rrggbb"`` or ``"#aarrggbb"``."""

    # -- background ----------------------------------------------------------
    bg: str = "#000000"        # window background of the cloud view
    panel: str = "#0b0b0b"     # panels, headers, toolbars
    line: str = "#1e1e1e"      # borders, grid lines, splitter handles
    scrim: str = "#000000"     # dim layer under the duplicate menu and its tags

    # -- text ------------------------------------------------------------------
    text: str = "#d0d0d0"      # primary text: counts, legend, path details
    text_dim: str = "#6a6a6a"  # secondary text: crumbs, subline, panel context
    text_bright: str = "#ebebeb"  # emphasised text: duplicate count, names
    text_faint: str = "#969696"   # faint text: share bar, tag border
    text_ghost: str = "#5f5f5f"   # faintest text: panel details
    label_name: str = "#ebf0f5"  # file name drawn above a cell
    gone: str = "#c8c8c8"      # outline and label of a file removed by an action
    white: str = "#ffffff"     # cloud names, cell rims and gloss, light streaks

    # -- folder cloud ------------------------------------------------------------
    folder_tint: str = "#5a6f96"  # cloud membrane when no file category dominates

    # -- subfolder bubble ---------------------------------------------------------
    subfolder: str = "#9a9aa4"      # bubble membrane: neutral, the cloud keeps the colour
    label_mixed: str = "#afafb4"    # folder name without a dominant file type (mixed or tiny)

    # -- file categories -----------------------------------------------------------
    # Anchors of the 14 file-type colours; the per-file tones are derived from them.
    cat_images: str = "#5b8ab9"
    cat_video: str = "#b96e5b"
    cat_audio: str = "#a65bb9"
    cat_documents: str = "#b9b55b"
    cat_archives: str = "#b9925b"
    cat_models: str = "#825bb9"
    cat_programs: str = "#5b5eb9"
    cat_build: str = "#b95b67"
    cat_data: str = "#b95b8a"
    cat_3d: str = "#92b95b"
    cat_fonts: str = "#b95ba9"
    cat_text_logs: str = "#63b95b"
    cat_code: str = "#5bb98a"
    cat_other: str = "#9e9e9e"

    # -- dust (many tiny files, too small for a cell) -------------------------------
    dust_rim: str = "#6a6a6a"    # dotted rim of the dust circle, at rest
    dust_rim_hot: str = "#a3a3a3"  # dotted rim of the dust circle, hovered
    dust_fill: str = "#787878"   # faint fill of the dust circle
    dust_spark: str = "#dcdcdc"  # one pixel per tiny file inside the dust circle
    share_loading: str = "#3c3c3c"  # "Loading" segment of the footer share bar

    # -- duplicates / links ----------------------------------------------------------
    link: str = "#cd7aa1"       # duplicate identity; status-ring fallback colour
    link_rest: str = "#c8c8d2"  # link line at rest, hint box border, menu connectors
    flow_delete: str = "#cd7a7a"  # flow particles: "goes to the Recycle Bin"
    status_same: str = "#7acd7a"
    status_differ: str = "#ccaa7a"
    status_error: str = "#cd7a7a"
    syn_halo: str = "#96969e"   # synapse bubble at rest: halo
    syn_core_0: str = "#afafb6"  # synapse bubble at rest: core centre
    syn_core_1: str = "#7d7d84"  # synapse bubble at rest: core mid
    syn_core_2: str = "#a0a0a8"  # synapse bubble at rest: core edge
    action_move: str = "#966969"  # action button tint: content goes to the Recycle Bin
    action_close: str = "#787878"  # action button tint: close
    action_disabled: str = "#505050"  # action button tint, while disabled

    # -- UI chrome -------------------------------------------------------------------
    hot: str = "#4fc3f7"        # hover/active highlight
    select: str = "#203040"     # selection background
    conflict: str = "#cd7a7a"   # plan mark: conflict
    menu_bg: str = "#08080c"    # right-click menu background
    menu_text: str = "#ebebeb"  # right-click menu text (selected item background)
    menu_border: str = "#5f5f64"  # right-click menu border
    menu_sep: str = "#3a3a40"   # right-click menu separator
    toast_bg: str = "#08080c"   # toast box background
    hint_bg: str = "#0c0c12"    # hover hint box background
    panel_bg: str = "#08080a"   # duplicate menu details box background
    panel_link: str = "#e6e6f0"  # the pinned pair's link, lifted over the dimmed scene
    box_bg: str = "#141414"     # info box background
    button_bg: str = "#060608"  # opaque base under an action button label
    head_lit: str = "#ebebeb"   # column head, on the side being hovered
    head_dim: str = "#5a5a5a"   # column head, not hovered
    head_line: str = "#5a5a5a"  # border of the details box
    tag_bg: str = "#000000"     # [L]/[R] tag background
    label_lit: str = "#0a0a0e"  # button label on a lit (white) button
    label_off: str = "#6e6e6e"  # button label on a disabled button
    status_ok: str = "#7acd7a"   # connection light (settings): connected
    status_bad: str = "#cd7a7a"  # connection light (settings): not connected
    status_wait: str = "#5f5f5f"  # connection light (settings): checking

    # -- mono ----------------------------------------------------------------------
    # The mono look (look == "mono"): black and white, no glow, crisp screen-
    # space 8x8 Bayer dot masks.  Cells are thin white outlines (dotted/dashed/
    # full by level) on a near-black body; folder bubble rims are pure white.
    mono_fill: str = "#0e0e0e"    # opaque cell body, inside the shape
    mono_rim: str = "#ffffff"     # pure white folder bubble rims and crisp cell contours
    mono_dot: str = "#ffffff"     # category dot of the screen-space 8x8 Bayer mask, alpha 0.9
    mono_memb: str = "#8a8a8a"    # mono secondary lines (tiny discs, type-bar frame, resting links)
    mono_text: str = "#d0d0d0"    # mono-look text (labels, counts)

    # -- look -----------------------------------------------------------------------
    # Membrane, dirt and cell look values (floats, not colours: the settings colour
    # rows list only ``: str =`` fields; the Look sliders edit these directly).
    memb_tint: float = 0.2       # membrane fill colour scale (base.rgb * memb_tint)
    memb_opacity: float = 3.6    # membrane alpha scale before the dirt terms
    dirt_strength: float = 1.81  # dirt atlas light/shadow gain
    dirt_light: float = 0.14     # dirt light: added alpha and white mix
    dirt_shadow: float = 0.5     # dirt shadow: alpha reduction
    cell_brightness: float = 0.64  # file cell base colour scale (after the saturation mix)
    cell_saturation: float = 1.04  # file cell base colour saturation (grey <-> colour mix)
    cell_opacity: float = 1.46     # file cell body and rim pen alpha scale
    cell_gloss: float = 1.11       # file cell gloss alpha scale
    mono_dirt: float = 0.35        # mono membrane greyscale dirt scale (0 = clean)


DEFAULT = Theme()

_active = DEFAULT
_cache: dict[str, tuple[str, QColor]] = {}


def current() -> Theme:
    """The active theme (``DEFAULT`` until ``load`` or ``set`` replaces it)."""
    return _active


def set(theme: Theme) -> None:
    """Make ``theme`` the active theme without reading or writing a file."""
    global _active
    _active = theme
    _cache.clear()


def color(name: str) -> QColor:
    """The colour ``name`` of the active theme, cached per (name, value)."""
    value = getattr(_active, name)
    hit = _cache.get(name)
    if hit is not None and hit[0] == value:
        return hit[1]
    col = QColor(value)
    _cache[name] = (value, col)
    return col


def tint(name: str, alpha: int) -> QColor:
    """The colour ``name`` of the active theme with its alpha set to ``alpha``.

    The PySide6 bindings lack the ``QColor(QColor, int)`` constructor, so a
    colour whose alpha is set in code is built through this helper instead.
    """
    base = color(name)
    return QColor(base.red(), base.green(), base.blue(), alpha)


def default_path() -> Path:
    """``theme.json`` in the per-app settings location: the Qt AppConfig
    location on Windows and Linux, ``~/Library/Application Support/Duplitree``
    on macOS."""
    if sys.platform == "darwin":
        return platform.app_data_dir() / "theme.json"
    return Path(QStandardPaths.writableLocation(
        QStandardPaths.StandardLocation.AppConfigLocation)) / "theme.json"


def load(path: Path | str | None = None) -> Theme:
    """Read a theme file and make it the active theme.

    Unknown keys are ignored, missing keys take the default value, and a
    missing or broken file returns ``DEFAULT`` without raising.
    """
    path = Path(path) if path is not None else default_path()
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        raw = None
    if isinstance(raw, dict):
        known = {f.name for f in dataclasses.fields(Theme)}
        unknown = [k for k in raw if k not in known]
        if unknown:
            log.warning("theme: unknown keys ignored: %s", ", ".join(sorted(unknown)))
        values = {}
        for f in dataclasses.fields(Theme):
            default = getattr(DEFAULT, f.name)
            v = raw.get(f.name, default)
            if isinstance(default, float):
                # Look values: finite non-negative numbers only; anything else falls back to the default.
                if (isinstance(v, bool) or not isinstance(v, (int, float))
                        or not math.isfinite(v) or v < 0.0):
                    v = default
                else:
                    v = float(v)
            elif not isinstance(v, str) or not QColor(v).isValid():
                v = default
            values[f.name] = v
        theme = Theme(**values)
    else:
        theme = DEFAULT
    global _active
    _active = theme
    _cache.clear()
    return theme


def save(path: Path | str | None = None, theme: Theme | None = None) -> Path:
    """Write a theme (default: the active one) as JSON to ``path``."""
    path = Path(path) if path is not None else default_path()
    if theme is None:
        theme = _active
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {f.name: getattr(theme, f.name) for f in dataclasses.fields(Theme)}
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
