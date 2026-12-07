"""Tests for the mono look: 8 screen-space Bayer ordered-dither brightness
levels, contour line styles (dotted / dashed / full), greyscale dust soup,
optional mono membrane dirt (mono_dirt) with pure white bubble rims, live
toggle (key M, settings combo), raster parity, and scene chrome.

Rows stay 12 floats and one shader program stays: mono FILE rows carry the
category's Bayer level (``cloud_loader.MONO_LEVEL``, 1..8, 0 = none) in the
red colour slot (g = b = 0, alpha unchanged); DUST and SPECK rows stay
identical to colour and are desaturated to greyscale luma in mono.  The
colour look stays byte-identical.
"""
from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QKeyEvent, QPainter

from duplitree.ui import gpu, shortcuts, theme
from duplitree.ui.cloud_loader import (CATEGORIES, MONO_LEVEL,
                                       Cloud, Dot, Group, Loader, dot_rows, file_color)
from duplitree.ui.clouds import CloudView
from duplitree.ui.style import font as spleen
from tests.ui_helpers import _make_empty_db


def _cat(key: str) -> int:
    return next(i for i, (_, anchor, _) in enumerate(CATEGORIES) if anchor == key)


def _dots() -> list[Dot]:
    """A mixed file list covering every mono level, Other (none), a dust
    aggregate with specks, a gone dot and a bean (twin_dir)."""
    out = []
    for key in ("cat_models", "cat_video", "cat_images", "cat_3d", "cat_audio",
                "cat_archives", "cat_programs", "cat_documents", "cat_text_logs",
                "cat_code", "cat_data", "cat_build", "cat_fonts", "cat_other"):
        out.append(Dot(f"f_{key}.bin", f"p/f_{key}.bin", 100, _cat(key),
                       x=1.0, y=2.0, r=8.0, phase=0.3, shape=gpu.CIRCLE))
    dust = Dot("9 smaller files", "", 4500, _cat("cat_other"), dust=9,
               x=0.0, y=0.0, r=20.0, phase=0.7, shape=gpu.AMOEBA)
    Loader._dust_specks(dust, Counter({"png": 4, "mp4": 3, "py": 2}), "p/dust")
    out.append(dust)
    out.append(Dot("old.bin", "p/old.bin", 10, 0, x=1.0, y=1.0, r=5.0,
                   phase=0.1, shape=gpu.CIRCLE, gone="bin"))
    out.append(Dot("a.png", "p/a.png", 100, _cat("cat_images"), x=4.0, y=4.0,
                   r=8.0, phase=0.2, shape=gpu.CHROMO, orient=0.7, twin_dir=-1.1))
    return out


# -- Bayer 8x8 coverage table & tiles ---------------------------------------- #

def test_bayer8_tiles_exact_coverage_monotonic_and_distinct(qapp):
    """Each of the 8 Bayer tiles has exact dot coverage (2, 4, 7, 11, 16, 22,
    30, 40 out of 64), strictly monotonic, and every step differs by >= 1.3x
    both in dot count and in 64x64 patch mean grey."""
    theme.set(theme.DEFAULT)
    assert gpu.MONO_COVERAGE == (0, 2, 4, 7, 11, 16, 22, 30, 40)
    vals = [gpu.bayer8(x, y) for y in range(8) for x in range(8)]
    assert sorted(vals) == list(range(64))

    tile0 = gpu.mono_tile(0)
    assert (_buf(tile0)[..., 3] > 0).sum() == 0

    prev_cov = None
    prev_grey = None
    for lv in range(1, 9):
        tile = gpu.mono_tile(lv)
        buf = _buf(tile)
        lit = int((buf[..., 3] > 0).sum())
        assert lit == gpu.MONO_COVERAGE[lv], f"L{lv}: {lit} != {gpu.MONO_COVERAGE[lv]}"
        # 64x64 tiled patch mean grey
        patch = QImage(64, 64, QImage.Format_ARGB32_Premultiplied)
        patch.fill(0)
        qp = QPainter(patch)
        try:
            qp.setBrushOrigin(0, 0)
            qp.fillRect(0, 0, 64, 64, QBrush(tile))
        finally:
            qp.end()
        pbuf = _buf(patch)
        mean_grey = float(pbuf[..., 2].mean())
        if prev_cov is not None:
            assert lit > prev_cov
            assert lit / prev_cov >= 1.3, f"L{lv}/L{lv-1} cov ratio {lit/prev_cov:.3f} < 1.3"
            assert mean_grey / prev_grey >= 1.3, f"L{lv}/L{lv-1} grey ratio {mean_grey/prev_grey:.3f} < 1.3"
        prev_cov = lit
        prev_grey = mean_grey


def test_mono_level_table_covers_all_categories():
    """MONO_LEVEL maps all 13 non-Other categories to L1..L8 and omits Other."""
    expected = {
        "cat_models": 8,
        "cat_video": 7,
        "cat_images": 6,
        "cat_3d": 5,
        "cat_audio": 4,
        "cat_archives": 3,
        "cat_programs": 3,
        "cat_documents": 2,
        "cat_text_logs": 2,
        "cat_code": 1,
        "cat_data": 1,
        "cat_build": 1,
        "cat_fonts": 1,
    }
    assert MONO_LEVEL == expected
    assert "cat_other" not in MONO_LEVEL


# -- the mono rows ----------------------------------------------------------- #

def test_mono_rows_carry_the_category_level_and_keep_dust_unchanged():
    """Every categorised FILE row carries its MONO_LEVEL in the red slot
    (g = b = 0, alpha and every other column unchanged); Other carries 0;
    DUST and SPECK rows stay identical to colour (mono desaturates them in
    the shader); NUCLEUS keeps the file colour."""
    for key, level in MONO_LEVEL.items():
        cat = _cat(key)
        d = Dot("f.bin", "p/f.bin", 100, cat, x=1.0, y=2.0, r=8.0, phase=0.3,
                shape=gpu.CIRCLE)
        rows, _bx, _by, _owner = dot_rows([d], mono=True)
        file_row = rows[rows[:, 3] == gpu.FILE][0]
        assert file_row[4] == pytest.approx(float(level)), key
        assert file_row[5] == 0.0 and file_row[6] == 0.0
        assert file_row[7] == 1.0                    # alpha unchanged
        assert file_row[10] == float(gpu.CIRCLE)     # shape columns unchanged
        nuc_row = rows[rows[:, 3] == gpu.NUCLEUS][0]
        rgb = file_color(d.cat, d.name)
        assert (nuc_row[4], nuc_row[5], nuc_row[6]) == pytest.approx(
            (rgb.redF(), rgb.greenF(), rgb.blueF()))

    # Other: level 0 (no dots)
    rows, _bx, _by, _owner = dot_rows([Dot("a.qqq", "p/a.qqq", 100,
                                           _cat("cat_other"), r=8.0)],
                                      mono=True)
    assert rows[rows[:, 3] == gpu.FILE][0, 4] == 0.0
    # Dust & specks: identical to colour
    dust = Dot("9 smaller files", "", 4500, 0, dust=9, r=20.0, shape=gpu.AMOEBA)
    Loader._dust_specks(dust, Counter({"png": 5, "mp4": 4}), "p/dust")
    c_rows, _, _, _ = dot_rows([dust], mono=False)
    m_rows, _, _, _ = dot_rows([dust], mono=True)
    assert np.array_equal(c_rows, m_rows)


def test_mono_rows_change_only_the_file_colour_slots():
    """With ``mono`` on, every row is identical to its colour row except the
    FILE rows' red/green/blue slots (the Bayer level); the column count stays
    12 and the row order stays."""
    dots = _dots()
    c_rows, c_bx, c_by, c_owner = dot_rows(dots)
    m_rows, m_bx, m_by, m_owner = dot_rows(dots, mono=True)
    assert m_rows.shape == c_rows.shape
    assert m_rows.shape[1] == gpu.FLOATS          # the rows stay 12 floats
    assert c_owner.tolist() == m_owner.tolist()
    assert np.array_equal(c_bx, m_bx) and np.array_equal(c_by, m_by)
    level_of = {id(d): float(MONO_LEVEL.get(CATEGORIES[d.cat][1], 0)) for d in dots}
    for i in range(len(c_rows)):
        kind = c_rows[i, 3]
        if kind == gpu.FILE:
            level = level_of[id(dots[c_owner[i]])]
            assert m_rows[i, 4] == pytest.approx(level)
            assert m_rows[i, 5] == 0.0 and m_rows[i, 6] == 0.0
            for col in (0, 1, 2, 3, 7, 8, 9, 10, 11):
                assert m_rows[i, col] == c_rows[i, col]
        else:
            assert np.array_equal(m_rows[i], c_rows[i])


def test_colour_rows_are_identical_with_the_mono_code_present():
    """The colour look stays byte-identical: ``mono=False`` builds exactly the
    same rows as the default."""
    dots = _dots()
    a = dot_rows(dots)
    b = dot_rows(dots, mono=False)
    assert a[0].tolist() == b[0].tolist()
    assert a[3].tolist() == b[3].tolist()


# -- the shader --------------------------------------------------------------- #

def test_shader_declares_the_mono_uniforms_and_bayer_helpers(qapp):
    """One program, ``mono``, ``monoDirt``, ``fbHeight`` and the four mono
    colour uniforms; Bayer helper and coverage table injected with no
    placeholder left unsubstituted; old hex ``monoDotHit`` removed."""
    assert "uniform float mono;" in gpu._VERT
    assert "uniform float mono;" in gpu._FRAG
    assert "uniform float monoDirt;" in gpu._FRAG
    assert "uniform float fbHeight;" in gpu._FRAG
    for name in ("monoFill", "monoRim", "monoDot", "monoMemb"):
        assert f"uniform vec3 {name};" in gpu._FRAG, f"missing uniform {name}"
    assert "@" not in gpu._VERT and "@" not in gpu._FRAG
    assert "monoDotHit" not in gpu._FRAG
    assert "bayer8(" in gpu._FRAG
    assert "monoContourMask(" in gpu._FRAG
    assert "if (mono < 0.5) {" in gpu._VERT


# -- the GL offscreen render (Mesa llvmpipe) ---------------------------------- #

_RENDER_PROBE = r"""
import dataclasses
import sys
import numpy as np
from PySide6.QtGui import QGuiApplication, QOffscreenSurface, QOpenGLContext, QImage
from PySide6.QtOpenGL import QOpenGLFramebufferObject
app = QGuiApplication([])
surf = QOffscreenSurface()
surf.create()
ctx = QOpenGLContext()
ctx.setFormat(surf.format())
if not ctx.create() or not ctx.makeCurrent(surf):
    sys.exit("no GL context")
from duplitree.ui import gpu, theme

renderer = gpu.CircleRenderer()
W, H = 96, 93  # non-multiple-of-8 height to verify screen-origin alignment
fbo = QOpenGLFramebufferObject(W, H)
if not fbo.bind():
    sys.exit("no framebuffer")
renderer.gl.glViewport(0, 0, W, H)

def grab(rows_list, out, mono_dirt=0.35):
    theme.set(dataclasses.replace(theme.DEFAULT, mono_dirt=mono_dirt))
    renderer.begin(W, H, 0.0, False, mono=True, fb_height=H)
    renderer.gl.glClearColor(0.0, 0.0, 0.0, 1.0)
    renderer.gl.glClear(0x4000)                          # GL_COLOR_BUFFER_BIT
    renderer.upload("t", gpu.rows(rows_list))
    renderer.draw("t", 0.0, 0.0, 1.0, 1.0)
    renderer.end(finish=False)
    img = fbo.toImage().convertToFormat(QImage.Format_RGB32)
    w, h = img.width(), img.height()
    buf = np.frombuffer(img.constBits(), dtype=np.uint8,
                        count=img.sizeInBytes()).reshape(h, img.bytesPerLine())
    np.save(out, buf[:, : w * 4].reshape(h, w, 4)[:, :, :3].copy())

# 0..8: levels 0..8 at r=36 centred at (48, 46)
for lv in range(9):
    grab([
        (48.0, 46.0, 36.0, gpu.FILE, float(lv), 0.0, 0.0, 1.0, 0.0, 0.0,
         float(gpu.CIRCLE), 0.0),
        (48.0, 46.0, 36.0, gpu.NUCLEUS, 0.9, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0, 0.0),
    ], sys.argv[1 + lv])

# 9..10: small cell (< 6 px): outline only, no dots (L8 vs L0 both full rim)
grab([(48.0, 46.0, 5.0, gpu.FILE, 8.0, 0.0, 0.0, 1.0, 0.0, 0.0,
       float(gpu.CIRCLE), 0.0)], sys.argv[10])
grab([(48.0, 46.0, 5.0, gpu.FILE, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
       float(gpu.CIRCLE), 0.0)], sys.argv[11])

# 11..12: mono membrane with mono_dirt=0.0 vs mono_dirt=0.7
memb_row = [(48.0, 46.0, 34.0, gpu.MEMBRANE, 0.6, 0.4, 0.8, 1.0, 160.0, 0.25, 0.0, 0.0)]
grab(memb_row, sys.argv[12], mono_dirt=0.0)
grab(memb_row, sys.argv[13], mono_dirt=0.7)

# 13: mono dust + coloured specks -> desaturated greyscale soup
dust_rows = [
    (48.0, 46.0, 26.0, gpu.DUST, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, float(gpu.AMOEBA), 0.0),
    (48.0, 46.0, 26.0, gpu.SPECK, 0.95, 0.2, 0.15, 0.9, 1.5, 0.0, 0.3, 0.5),
    (48.0, 46.0, 26.0, gpu.SPECK, 0.15, 0.85, 0.3, 0.9, 1.6, 0.0, 0.4, 2.2),
    (48.0, 46.0, 26.0, gpu.SPECK, 0.2, 0.3, 0.95, 0.9, 1.4, 0.0, 0.2, 4.1),
]
grab(dust_rows, sys.argv[14], mono_dirt=0.0)
sys.exit(0)
"""


def test_gpu_mono_8_levels_contours_dirt_dust_and_raster_parity(qapp, tmp_path):
    """GPU offscreen render on Mesa llvmpipe:
    - 8 Bayer levels are grey-only, strictly monotonic, with >= 1.3x brightness
      steps above mono_fill (and exact Bayer dot counts).
    - Raster dot positions match GPU pixel-for-pixel at non-multiple-of-8 H.
    - Contour styles: dotted (L1-3) < dashed (L4-6) < full (L7-8, L0).
    - Cells < 6 px radius: outline only, zero interior dots.
    - Mono membrane: pure white full rim; mono_dirt=0 transparent interior vs
      mono_dirt=0.7 subtle greyscale dirt interior.
    - Mono dust + specks: greyscale soup with visible specks."""
    theme.set(theme.DEFAULT)
    paths = [tmp_path / f"out{i}.npy" for i in range(14)]
    env = {k: v for k, v in os.environ.items() if k != "QT_QPA_PLATFORM"}
    env["QT_OPENGL"] = "software"
    repo = Path(gpu.__file__).resolve().parents[2]
    proc = subprocess.run([sys.executable, "-c", _RENDER_PROBE, *(str(p) for p in paths)],
                          env=env, cwd=str(repo), capture_output=True,
                          text=True, timeout=300)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    imgs = [np.load(p) for p in paths]
    levels = imgs[:9]
    small_8, small_0, memb_0, memb_7, dust = imgs[9:]

    # Every mono render must be pure greyscale
    for img in imgs:
        assert (np.abs(img[..., 0].astype(int) - img[..., 1].astype(int)) <= 2).all()
        assert (np.abs(img[..., 1].astype(int) - img[..., 2].astype(int)) <= 2).all()

    W, H = 96, 93
    yy, xx = np.mgrid[0:H, 0:W]
    dist = np.hypot(xx + 0.5 - 48.0, yy + 0.5 - 46.0)
    interior = dist <= 32.0
    rim_band = (dist >= 34.8) & (dist <= 37.2)

    fill_rgb = theme.color("mono_fill").red()
    assert levels[0][interior, 0].mean() == pytest.approx(fill_rgb, abs=1.0)

    # 8 levels: monotonic, >= 1.3x steps (dot brightness above mono_fill), and
    # pixel-for-pixel parity with raster _paint_mono_cell
    view = _bare_mono_view()
    view.look = "mono"
    prev_net = None
    prev_raw = None
    for lv in range(1, 9):
        gbuf = levels[lv]
        raw_mean = float(gbuf[interior, 0].mean())
        net_mean = raw_mean - fill_rgb
        if prev_net is not None:
            assert raw_mean > prev_raw
            assert net_mean / prev_net >= 1.3, f"L{lv}/L{lv-1} net ratio {net_mean/prev_net:.3f} < 1.3"
        prev_raw = raw_mean
        prev_net = net_mean

        # Raster parity: exact pixel-for-pixel Bayer dot positions
        rimg = QImage(W, H, QImage.Format_ARGB32_Premultiplied)
        rimg.fill(0)
        qp = QPainter(rimg)
        try:
            view._paint_mono_cell(qp, 48.0, 46.0, 36.0, lv, gpu.CIRCLE)
        finally:
            qp.end()
        rbuf = _buf(rimg)
        gdots = (gbuf[..., 0] > 100) & interior
        rdots = (rbuf[..., 2] > 100) & interior
        assert gdots.sum() > 20
        assert np.array_equal(gdots, rdots), f"L{lv}: GPU vs raster dot mismatch"

    # Contour styles on pure rim pixels (subtract interior dots via L0/L1/L4/L7):
    # Compare rim lit fraction on pixels strictly outside the interior (d >= 35.8)
    outer_rim = (dist >= 35.8) & (dist <= 37.2)
    dotted_rim = int((levels[1][outer_rim, 0] > 80).sum())
    dashed_rim = int((levels[4][outer_rim, 0] > 80).sum())
    full_rim = int((levels[0][outer_rim, 0] > 80).sum())
    full_rim_8 = int((levels[8][outer_rim, 0] > 80).sum())
    assert 0 < dotted_rim < dashed_rim < full_rim
    assert abs(full_rim_8 - full_rim) <= 10

    # Cells under 6 px radius: outline only, zero interior dots
    assert np.array_equal(small_8, small_0)

    # Mono membrane: pure white full rim (255), mono_dirt=0 clean transparent centre,
    # mono_dirt=0.7 visible greyscale dirt inside
    assert memb_0[46, 48, 0] == 0
    assert int(memb_0[..., 0].max()) >= 250
    assert int(memb_7[..., 0].max()) >= 250
    memb_inside = dist <= 28.0
    assert memb_0[memb_inside, 0].mean() == 0.0
    assert memb_7[memb_inside, 0].mean() > 2.0

    # Mono dust + specks: greyscale soup with bright specks inside the amoeba
    dust_inside = dist <= 18.0
    assert (dust[dust_inside, 0] > 40).sum() >= 6


# -- 121b: the setting, the live toggle, the raster path ---------------------- #

def test_look_setting_round_trip(tmp_path, monkeypatch):
    """``shortcuts.look()`` reads the settings store: the code default on a
    missing or broken entry, the stored value otherwise."""
    settings = tmp_path / "settings.json"
    monkeypatch.setattr(shortcuts, "settings_path", lambda: settings)
    assert shortcuts.look() == shortcuts.LOOK_DEFAULT           # missing file
    shortcuts.save_settings(None, {shortcuts.LOOK_KEY: "mono"})
    assert shortcuts.look() == "mono"
    shortcuts.save_settings(None, {shortcuts.LOOK_KEY: "rainbow"})
    assert shortcuts.look() == shortcuts.LOOK_DEFAULT           # unknown value
    shortcuts.save_settings(None, {shortcuts.LOOK_KEY: 7})
    assert shortcuts.look() == shortcuts.LOOK_DEFAULT           # not a string


@pytest.fixture
def live_view(qapp, tmp_path, monkeypatch):
    """A real, never shown CloudView over an empty scan; the settings store is
    redirected to a file in ``tmp_path``."""
    settings = tmp_path / "settings.json"
    monkeypatch.setattr(shortcuts, "settings_path", lambda: settings)
    db = tmp_path / "empty.sqlite"
    _make_empty_db(db)
    v = CloudView(str(db))
    v.loader.stop()
    for timer in v.findChildren(QTimer):
        timer.stop()
    v.resize(1280, 800)
    yield v, settings
    v.loader.stop()
    v.close()


def test_apply_features_look_clears_the_baked_caches_only_on_change(live_view):
    """``_apply_features(..., look=...)`` drops baked caches only when look changes."""
    view, _settings = live_view
    view.startup_phase = None
    view.gpu_static[0] = (None, None, None, None, None)
    view.gpu_slot_dots[("c", 0)] = object()
    view.gpu_hot.add(0)
    view.speck_cache[(0, 0)] = (0, [], None, None)
    view.sprites[("cell", 1, False, 0)] = object()
    view.sprite_family[("cell", 1, False, 0)] = {0}
    view.sprite_bytes = 4096
    same = dict(show_dupes=True, show_type_bar=True, show_subfolders=True,
                show_tooltips=True, unwrap_subfolders=False, display_quality="high")
    view._apply_features(**same, look="colour")
    assert view.look == "colour" and view.loader.look == "colour"
    assert view.gpu_static and view.gpu_slot_dots and view.gpu_hot and view.speck_cache
    assert view.sprites and view.sprite_bytes == 4096
    view._apply_features(**same, look="mono")
    assert view.look == "mono" and view.loader.look == "mono"
    assert not view.gpu_static and not view.gpu_slot_dots and not view.gpu_hot and not view.speck_cache
    assert not view.sprites and not view.sprite_family and view.sprite_bytes == 0
    view._apply_features(**same, look="rainbow")
    assert view.look == "colour" and view.loader.look == "colour"


def test_loader_discards_prebuilt_rows_from_previous_look(live_view):
    """Rows prebuilt on the loader thread for one look are discarded after a live toggle."""
    view, _settings = live_view
    dots = _dots()[:2]
    view.loader._publish_rows(1, 0, dot_rows(dots, mono=False), look="colour")
    assert view.loader.take_rows(1, 0, look="mono") is None
    view.loader._publish_rows(1, 0, dot_rows(dots, mono=True), look="mono")
    rows = view.loader.take_rows(1, 0, look="mono")
    assert rows is not None and rows[0][0, 4] == pytest.approx(float(MONO_LEVEL["cat_models"]))


def test_key_m_toggles_the_look_and_persists_it(live_view):
    """Key M flips the look live and persists it in the settings store."""
    view, settings = live_view
    view.startup_phase = None
    assert view.look == "colour"
    for expected in ("mono", "colour"):
        view.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, int(Qt.Key_M),
                                     Qt.KeyboardModifier.NoModifier))
        assert view.look == expected
        assert view.loader.look == expected
        data = json.loads(settings.read_text(encoding="utf-8"))
        assert data[shortcuts.LOOK_KEY] == expected


def _bare_mono_view() -> CloudView:
    """A CloudView reduced to what the sprite caches need."""
    view = CloudView.__new__(CloudView)
    view.sprites = {}
    view.sprite_family = {}
    view.sprite_bytes = 0
    view.sprite_deadline = float("inf")
    return view


def _buf(img) -> np.ndarray:
    """The image bytes as a (h, w, 4) premultiplied BGRA copy."""
    return np.frombuffer(img.constBits(), np.uint8,
                         count=img.sizeInBytes()).reshape(img.height(), img.width(), 4).copy()


def test_raster_mono_cell_is_grey_screen_space_bayer_with_contours(qapp):
    """The raster mono cell: grey-only, exact screen-space 8x8 Bayer dots,
    screen-space invariant under cell translation & capsule rotation, no dots
    below 6 px, and dotted/dashed/full contour progression."""
    theme.set(theme.DEFAULT)
    view = _bare_mono_view()
    view.look = "mono"

    def render(cx: float, cy: float, rr: float, level: int,
               shape: int = gpu.CIRCLE, orient: float = 0.0) -> np.ndarray:
        img = QImage(64, 64, QImage.Format_ARGB32_Premultiplied)
        img.fill(0)
        qp = QPainter(img)
        try:
            view._paint_mono_cell(qp, cx, cy, rr, level, shape, orient)
        finally:
            qp.end()
        return _buf(img)

    plain = render(32.0, 32.0, 20.0, 0)
    assert (plain[..., 3] > 0).sum() > 100
    for lv in (1, 4, 8):
        dotted = render(32.0, 32.0, 20.0, lv)
        assert (np.abs(dotted[..., 0].astype(int) - dotted[..., 1].astype(int)) <= 2).all()
        assert (np.abs(dotted[..., 1].astype(int) - dotted[..., 2].astype(int)) <= 2).all()
    # Cells under 6 px screen radius: outline only, zero interior dots
    assert np.array_equal(render(32.0, 32.0, 5.0, 8), render(32.0, 32.0, 5.0, 0))
    # Screen-space invariance: moving a cell or rotating a capsule leaves interior
    # Bayer dots on the exact same screen coordinates.
    a_dot = render(32.0, 32.0, 20.0, 5)
    b_dot = render(33.7, 34.3, 20.0, 5)
    c_dot = render(32.0, 32.0, 20.0, 5, shape=gpu.CAPSULE, orient=0.7)
    box = (slice(24, 42), slice(24, 42))
    mask_a = a_dot[box][..., 2] > 100
    mask_b = b_dot[box][..., 2] > 100
    mask_c = c_dot[box][..., 2] > 100
    assert mask_a.sum() > 20
    assert np.array_equal(mask_a, mask_b)
    assert np.array_equal(mask_a, mask_c)


def test_colour_sprites_are_identical_with_the_mono_code_present(qapp, monkeypatch):
    """The colour look stays byte-identical: colour sprites bake the same bytes
    and never call a mono method."""
    def render(view):
        mem, nuc, _ = view._cell_sprites(QColor(205, 90, 70), 32.0, False, gpu.CIRCLE)
        disc, _ = view._disc_sprite(QColor(120, 200, 90, 170), 2.5)
        dust, _ = view._dust_sprite(18.0, False, gpu.AMOEBA)
        return _buf(mem), _buf(nuc), _buf(disc), _buf(dust)

    view = _bare_mono_view()
    before = render(view)
    assert view.sprite_family and not any("mono" in fam[0] for fam in view.sprite_family)

    def boom(*args, **kwargs):
        raise AssertionError("the colour path called a mono method")
    for name in ("_paint_mono_cell", "_mono_disc_sprite", "_mono_membrane_paint"):
        monkeypatch.setattr(CloudView, name, boom)
    after = render(_bare_mono_view())
    for b, a in zip(before, after):
        assert np.array_equal(b, a)


def test_raster_mono_membrane_white_rim_and_optional_dirt(qapp):
    """The raster mono membrane: pure white full rim; mono_dirt=0 keeps a
    transparent centre, mono_dirt=0.7 adds subtle greyscale dirt."""
    snap = theme.current()
    try:
        view = _bare_mono_view()
        view.look = "mono"
        b, _ = view._bucket(40.0)

        theme.set(dataclasses.replace(theme.DEFAULT, mono_dirt=0.0))
        img0, _ = view._sprite(("mono_cloud", 0), b, 1.0,
                               view._mono_membrane_paint(QColor(130, 90, 185), 1, 0))
        buf0 = _buf(img0)
        half = img0.width() // 2
        assert buf0[half, half, 3] == 0               # clean transparent centre
        assert int(buf0[..., 2].max()) >= 250         # pure white rim

        theme.set(dataclasses.replace(theme.DEFAULT, mono_dirt=0.7))
        img7, _ = view._sprite(("mono_cloud", 7), b, 1.0,
                               view._mono_membrane_paint(QColor(130, 90, 185), 1, 0))
        buf7 = _buf(img7)
        assert buf7[half, half, 3] > 0                # subtle dirt inside
        painted = buf7[..., 3] > 0
        px = buf7[painted].astype(int)
        assert (np.abs(px[:, 0] - px[:, 1]) <= 2).all()
        assert (np.abs(px[:, 1] - px[:, 2]) <= 2).all()
    finally:
        theme.set(snap)


def _mono_scene_view() -> CloudView:
    """A bare view with one hand-made mono scene: levelled cells, unlevelled
    cell, capsule, small disc, pixel file and greyscale dust soup."""
    view = _bare_mono_view()
    view.look = "mono"
    view.startup_phase = None
    view.zoom = None
    view.morph = None
    view.motion = False
    view.glow = {}
    view.speck_cache = {}
    view.display_quality = "high"
    view.font_small = QFont()
    cat_img = _cat("cat_images")
    cat_other = _cat("cat_other")
    c = Cloud(1, "C", "C", 1000, 2, 0, "dir")
    c.loaded_t = 0.0
    dust = Dot("f smaller files", "", 1000, cat_other, dust=9, x=60.0, y=60.0,
               r=24.0, shape=gpu.AMOEBA)
    Loader._dust_specks(dust, Counter({"png": 5, "mp4": 4}), "C/dust")
    c.dots = [
        Dot("a.png", "C/a.png", 500, cat_img, x=-60.0, y=0.0, r=20.0, shape=gpu.CIRCLE),
        Dot("b.qqq", "C/b.qqq", 500, cat_other, x=0.0, y=0.0, r=20.0, shape=gpu.CIRCLE),
        Dot("c.png", "C/c.png", 500, cat_img, x=60.0, y=0.0, r=20.0,
            shape=gpu.CAPSULE, orient=0.5),
        Dot("d.png", "C/d.png", 50, cat_img, x=-60.0, y=60.0, r=2.5),
        Dot("e.png", "C/e.png", 5, cat_img, x=0.0, y=60.0, r=0.5),
        dust,
    ]
    view.clouds = [c]
    return view


def test_raster_mono_scene_renders_grey_only(qapp):
    """The raster fallback paints the whole mono scene - cells, capsule, small
    disc, pixel file, greyscale dust soup - with grey tones only."""
    view = _mono_scene_view()
    img = QImage(220, 160, QImage.Format_ARGB32_Premultiplied)
    img.fill(0)
    qp = QPainter(img)
    try:
        view._paint_dots(qp, 1.0, 110.0, 60.0, 0.0)
    finally:
        qp.end()
    buf = _buf(img)
    painted = buf[..., 3] > 0
    assert painted.sum() > 200, "the scene must paint visible pixels"
    px = buf[painted].astype(int)
    assert (np.abs(px[:, 0] - px[:, 1]) <= 2).all()
    assert (np.abs(px[:, 1] - px[:, 2]) <= 2).all()
    assert (buf[60:100, 60:160, 3] > 0).any()
    assert (buf[95:125, 40:80, 3] > 0).any()
    # Dust soup specks painted in grey inside the dust amoeba at (170, 120)
    assert (buf[105:135, 155:185, 2] > 60).sum() > 0


# -- chrome, type bar & legend swatches -------------------------------------- #

def _chrome_view(look: str) -> CloudView:
    """A CloudView without ``__init__`` with enough state for label, footer and
    link painters."""
    theme.set(theme.DEFAULT)
    view = CloudView.__new__(CloudView)
    view.look = look
    view.width = lambda: 1200
    view.height = lambda: 800
    view._dpr = 1.0
    view.font = spleen(16)
    view.font_small = spleen(16)
    view.font_head = spleen(16)
    view.font_bold = spleen(24)
    view._sc_font = 1
    view._sc_small = 1
    view.metrics_cache = {}
    view.elide_cache = {}
    view.glyph_cache = {}
    view.label_inks = {}
    view.cloud_label_cache = {}
    view.group_label_cache = {}
    view._cloud_label_boxes_cache = {}
    view.text_deadline = 0.0
    view._text_hit_budget = False
    view._glyph_blank = QImage(1, 1, QImage.Format_ARGB32_Premultiplied)
    view._glyph_blank.fill(0)
    view.sprites = {}
    view.sprite_family = {}
    view.sprite_bytes = 0
    view.sprite_deadline = float("inf")
    view.clouds = []
    view.total = 0
    view.total_files = 10
    view.total_folders = 1
    view.glow = {}
    view.label_order = {}
    view.hover_cloud = -1
    view.hover_dot = None
    view.hover_link = -1
    view.hover_bar = None
    view.hover_crumb = -1
    view.links = []
    view.panel = None
    view.mouse = None
    view.motion = False
    view.display_quality = "high"
    view.show_subfolders = True
    view.show_type_bar = True
    view.show_dupes = True
    return view


def _chrome_scene(view: CloudView) -> None:
    cat_vid = _cat("cat_video")
    cat_img = _cat("cat_images")
    c = Cloud(1, "Videos", "C/Videos", 1000, 3, 0, "dir", x=0.0, y=0.0, r=80.0)
    c.loaded_t = 0.0
    c.label_color = theme.color("cat_video")
    c.extension_bytes = {"mp4": 500, "zip": 300, "png": 200}
    g = Group(2, "clips", "C/Videos/clips", 400, 2)
    g.x, g.y, g.r = 0.0, -120.0, 60.0
    g.label_color = theme.color("cat_images")
    c.groups = [g]
    c.dots = [
        Dot("a.mp4", "C/Videos/a.mp4", 600, cat_vid, x=-40.0, y=0.0, r=30.0,
            phase=0.1, g=0),
        Dot("b.mp4", "C/Videos/b.mp4", 600, cat_vid, x=40.0, y=0.0, r=26.0,
            phase=0.3, g=0),
        Dot("c.png", "C/Videos/c.png", 200, cat_img, x=0.0, y=40.0, r=10.0,
            phase=0.5, g=-1),
    ]
    view.clouds = [c]
    view.total = 1000
    view.glow[("g", 0, 0)] = 1.0
    view.links = [(0, 0, 0, 1, 600), (0, 1, 0, 2, 200)]


def _paint_chrome(view: CloudView) -> QImage:
    img = QImage(1200, 800, QImage.Format_ARGB32_Premultiplied)
    img.fill(0)
    qp = QPainter(img)
    qp.setRenderHint(QPainter.Antialiasing, True)
    try:
        view._paint_cloud_labels(qp, 1.0, 600.0, 300.0)
        view._paint_group_labels(qp, 1.0, 600.0, 300.0)
        view._paint_file_labels(qp, 1.0, 600.0, 300.0, 0.0, 1.0)
        view._paint_footer(qp, 1.0)
        view.hover_link = 0
        view._paint_links(qp, 1.0, 600.0, 300.0, 0.0)
        view.hover_link = -1
        poly = view._link_poly(0, view._link_ctrl(0, 1.0, 600.0, 300.0, 0.0), 0.0)
        for hover in ("keep_left", "keep_right"):
            view.panel = {"link": view.links[0],
                          "files": [{"end": (0, 0)}, {"end": (0, 1)}], "hover": hover}
            view._paint_flow(qp, 0, poly, True, 1.0, 600.0, 300.0, 0.0)
        view.panel = None
    finally:
        qp.end()
    return img


def test_mono_chrome_renders_grey_only(qapp):
    """The mono look paints all chrome in pure greyscale."""
    view = _chrome_view("mono")
    _chrome_scene(view)
    buf = _buf(_paint_chrome(view))
    painted = buf[..., 3] > 0
    assert painted.sum() > 1000
    px = buf[painted].astype(int)
    assert (np.abs(px[:, 0] - px[:, 1]) <= 2).all()
    assert (np.abs(px[:, 1] - px[:, 2]) <= 2).all()


def test_colour_chrome_is_identical_with_the_mono_code_present(qapp, monkeypatch):
    """The colour chrome stays byte-identical and never reads mono_* theme colours."""
    def render():
        view = _chrome_view("colour")
        _chrome_scene(view)
        return _buf(_paint_chrome(view))

    before = render()
    assert not ((np.abs(before[..., 0].astype(int) - before[..., 1].astype(int)) <= 2)
                .all(axis=1)).all(), "the colour chrome must paint colour"

    orig_color = theme.color
    sentinel = QColor(255, 0, 255)

    def patched(name: str) -> QColor:
        return sentinel if name.startswith("mono_") else orig_color(name)

    monkeypatch.setattr(theme, "color", patched)
    after = render()
    assert np.array_equal(before, after)


def test_mono_bar_level_follows_the_category_table():
    """``_mono_bar_level`` maps extensions via MONO_LEVEL and returns 0 for
    unknown extensions, Other, Loading, and No ext."""
    view = _chrome_view("mono")
    assert view._mono_bar_level(".gguf") == 8
    assert view._mono_bar_level(".mp4") == 7
    assert view._mono_bar_level(".MP4") == 7
    assert view._mono_bar_level(".png") == 6
    assert view._mono_bar_level(".blend") == 5
    assert view._mono_bar_level(".mp3") == 4
    assert view._mono_bar_level(".zip") == 3
    assert view._mono_bar_level(".exe") == 3
    assert view._mono_bar_level(".pdf") == 2
    assert view._mono_bar_level(".log") == 2
    assert view._mono_bar_level(".py") == 1
    assert view._mono_bar_level(".sqlite") == 1
    assert view._mono_bar_level(".pdb") == 1
    assert view._mono_bar_level(".ttf") == 1
    assert view._mono_bar_level(".qqq") == 0
    assert view._mono_bar_level("Other") == 0
    assert view._mono_bar_level("Loading") == 0
    assert view._mono_bar_level("No ext") == 0


def test_mono_bar_segment_and_swatch_use_bayer_masks(qapp):
    """A mono type-bar segment and a legend swatch both paint the screen-space
    Bayer mask for levelled categories and stay empty for level 0."""
    view = _chrome_view("mono")
    img = QImage(80, 12, QImage.Format_ARGB32_Premultiplied)
    img.fill(0)
    qp = QPainter(img)
    try:
        view._mono_bar_segment(qp, 0.0, 0.0, 40.0, 12.0, 7)
        view._mono_bar_segment(qp, 40.0, 0.0, 40.0, 12.0, 0)
    finally:
        qp.end()
    buf = _buf(img)
    fill = np.array(theme.color("mono_fill").getRgb()[:3][::-1])
    memb = np.array(theme.color("mono_memb").getRgb()[:3][::-1])
    memb_bgra = memb.tolist()
    assert buf[6, 0, :3].tolist() == memb_bgra
    assert buf[6, 39, :3].tolist() == memb_bgra
    assert buf[0, 20, :3].tolist() == memb_bgra
    assert buf[11, 20, :3].tolist() == memb_bgra

    # Interior dots match Bayer L7 exactly on segment 0, zero dots on segment 1
    dot_pixels_l7 = (buf[1:11, 1:39, 2] > 100).sum()
    dot_pixels_l0 = (buf[1:11, 41:79, 2] > 100).sum()
    assert dot_pixels_l7 > 100
    assert dot_pixels_l0 == 0

    # Legend swatches: L8 shows Bayer dots inside the 5.5 px swatch, L0 does not
    sw = QImage(40, 20, QImage.Format_ARGB32_Premultiplied)
    sw.fill(0)
    qp = QPainter(sw)
    try:
        view._mono_swatch(qp, 10.0, 10.0, 5.5, 8)
        view._mono_swatch(qp, 30.0, 10.0, 5.5, 0)
    finally:
        qp.end()
    sbuf = _buf(sw)
    sy, sx = np.mgrid[0:20, 0:40]
    in_l8 = np.hypot(sx + 0.5 - 10.0, sy + 0.5 - 10.0) <= 4.0
    in_l0 = np.hypot(sx + 0.5 - 30.0, sy + 0.5 - 10.0) <= 4.0
    assert (sbuf[in_l8, 2] > 100).sum() > 20        # L8 Bayer dots visible
    assert (sbuf[in_l0, 2] > 100).sum() == 0        # L0 empty mono_fill interior


def test_mono_deformed_membrane_and_badges_render_grey_only(qapp):
    """Deformed startup membranes and analysis badges stay pure greyscale in mono."""
    theme.set(theme.DEFAULT)
    view = _chrome_view("mono")
    _chrome_scene(view)
    view.analysis_badges = {"C/Videos/a.mp4": {"dup", "similar"}}
    view._analysis_folder_badges = {"C/Videos": {"dup", "hygiene"}, "C/Videos/clips": {"folderdup"}}
    img = QImage(300, 300, QImage.Format_ARGB32_Premultiplied)
    img.fill(0)
    qp = QPainter(img)
    try:
        view._paint_deformed_membrane(qp, 150.0, 150.0, 60.0, QColor(200, 80, 60),
                                      0.08, 0.5, 1.0, 1.2, mono=True)
        view._paint_badges(qp, 1.0, 150.0, 150.0, 0.0)
    finally:
        qp.end()
    buf = _buf(img)
    painted = buf[..., 3] > 0
    assert painted.sum() > 100
    px = buf[painted].astype(int)
    assert (np.abs(px[:, 0] - px[:, 1]) <= 2).all()
    assert (np.abs(px[:, 1] - px[:, 2]) <= 2).all()
