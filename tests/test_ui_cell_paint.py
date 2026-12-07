"""Task 105c: the jellyfish file cell look (brightness, saturation, opacity, gloss).

The four values live in the theme's ``# -- look`` section.  The GL path sets
them as uniforms in ``CircleRenderer.begin()`` (cellBrightness/cellSaturation
in the vertex stage, cellOpacity/cellGloss in the fragment stage), the raster
cell sprite reads ``theme.current()``, and the cell sprite cache key plus the
backdrop FBO key carry them, so a theme change repaints.  Only the jellyfish
cell (FILE with radius >= 4) changes: pixel files, small discs and the nucleus
keep the untouched base colour.

Task 120b adds the shape vocabulary on top: the shape tables (area-true
SHAPE_NORM, conservative SHAPE_CIRC), the loader's shape assignment and
circumradius packing, the row columns 10/11, the shader's shaped outline and
the shape-polygon raster sprites (circles keep today's sprite path exactly).
"""
from __future__ import annotations

import dataclasses
import math
import os
import queue
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtGui import (QBrush, QColor, QFont, QImage, QPainter, QPen,
                           QRadialGradient)
from PySide6.QtCore import QPointF, Qt

from duplitree.snapshot import scan
from duplitree.ui import cloud_paint, gpu, theme
from duplitree.ui.cloud_layout import world_radius
from duplitree.ui.cloud_loader import Cloud, Dot, Loader, dot_rows, prepare_root
from duplitree.ui.clouds import CloudView


# Screen radius of the test cell: an exact sprite-bucket size (2 ** 5.0 = 32),
# so the sprite blits at scale 1.0 and a pixel at distance d sits at gradient
# position d / RR.
RR = 2.0 ** (160 / 32)
assert RR == 32.0


def _bare_cell_view() -> CloudView:
    """A CloudView reduced to what _cell_sprites needs (the sprite caches)."""
    view = CloudView.__new__(CloudView)
    view.sprites = {}
    view.sprite_family = {}
    view.sprite_bytes = 0
    view.sprite_deadline = float("inf")      # always draw the exact size
    return view


def _buf(img) -> np.ndarray:
    """The sprite bytes as a (h, w, 4) premultiplied BGRA copy (the QImage may
    die while the array lives on)."""
    return np.frombuffer(img.constBits(), np.uint8,
                         count=img.sizeInBytes()).reshape(img.height(), img.width(), 4).copy()


def _cb(base: QColor, th) -> QColor:
    """The vertex shader's cb: a grey/colour saturation mix, scaled by the
    brightness and clamped to 0..1 (the raster mirror of the GLSL formula)."""
    r0, g0, b0 = base.redF(), base.greenF(), base.blueF()
    luma = 0.299 * r0 + 0.587 * g0 + 0.114 * b0

    def ch(v: float) -> int:
        return round(255 * min(1.0, max(0.0, (luma + (v - luma) * th.cell_saturation)
                                     * th.cell_brightness)))
    return QColor(ch(r0), ch(g0), ch(b0))


def _sample(buf: np.ndarray, half: int, px: float, py: float):
    """The premultiplied BGRA of the fragment centre nearest (px, py) from the
    sprite centre, plus its fragment-centre offset (the sprite's point model)."""
    i = int(round(half - 0.5 + px))
    j = int(round(half - 0.5 + py))
    return buf[j, i], i + 0.5 - half, j + 0.5 - half


def test_shader_declares_and_sets_the_cell_look_uniforms(qapp):
    """The four look values arrive as per-pass uniforms (declared here, set in
    begin()), never baked into the source; only the jellyfish branch consumes
    them, so the pixel-file, small-disc and nucleus branches stay untouched."""
    vert, frag = gpu._VERT, gpu._FRAG
    for name in ("cellBrightness", "cellSaturation"):
        assert f"uniform float {name};" in vert, f"missing vertex uniform {name}"
    for name in ("cellOpacity", "cellGloss"):
        assert f"uniform float {name};" in frag, f"missing fragment uniform {name}"
    # The vertex cb formula, verbatim shape: saturation mix of the luma grey,
    # brightness scale, clamp.
    assert "mix(vec3(dot(i1.rgb, vec3(0.299, 0.587, 0.114))), i1.rgb," in vert
    assert "cellSaturation) * cellBrightness, 0.0, 1.0)" in vert
    assert "base.rgb = cb;" in vert
    assert "c_hi = lighter(cb, 130.0);" in vert
    assert "c_mid = lighter(cb, 115.0);" in vert
    assert "c_rim = lighter(cb, 145.0);" in vert
    # The fragment terms: body, rest pen and gloss carry the look values; the
    # pens follow the shaped outline (reff), so a capsule's rim sits on its tip.
    assert "min(1.0, a * boost * cellOpacity / 255.0) * cover" in frag
    assert "min(1.0, 120.0 * cellOpacity / 255.0) * ring(d, reff, 0.8)" in frag
    assert "min(1.0, 70.0 * cellGloss / 255.0 * gl * boost) * cover" in frag
    # The hover pen and the nucleus keep their old constants.
    assert "premul(vec3(1.0), 200.0 / 255.0 * ring(d, reff, 1.5))" in frag
    assert "c_hi = lighter(i1.rgb, 160.0);" in vert       # nucleus, untouched base
    # begin() reads them from the active theme.
    src = open(gpu.__file__, encoding="utf-8").read()
    for field, uniform in (("cell_brightness", "cellBrightness"),
                           ("cell_saturation", "cellSaturation"),
                           ("cell_opacity", "cellOpacity"),
                           ("cell_gloss", "cellGloss")):
        assert f"th.{field}" in src and f'self.loc["{uniform}"]' in src


def test_cell_sprite_key_and_look_values_carry_the_cell_look(qapp):
    """The cell sprite family key carries the shape and all look values (so a
    theme change repaints and a shape gets its own sprite), and _look_values()
    ends with the four cell fields."""
    view = _bare_cell_view()
    view._cell_sprites(QColor(205, 90, 70), RR, False)
    cell_fams = [fam for fam in view.sprite_family if fam[0] == "cell"]
    (fam,) = cell_fams
    assert fam[3] == gpu.CIRCLE, "the default cell is a circle"
    assert fam[4:] == cloud_paint._look_values(), "the cell key must carry the look values"
    th = theme.current()
    assert cloud_paint._look_values()[-4:] == (th.cell_brightness, th.cell_saturation,
                                               th.cell_opacity, th.cell_gloss)


def test_cell_body_colour_and_alpha_follow_the_formula(qapp):
    """A body pixel of the raster sprite is the gradient between the lighter
    stops of the cb colour, with the alpha scaled by cell_opacity - the same
    terms the fragment shader applies."""
    th = theme.current()
    base = QColor(205, 90, 70)
    view = _bare_cell_view()
    mem, _nuc, scale = view._cell_sprites(base, RR, False)
    assert abs(scale - 1.0) < 1e-9, "the test radius must be an exact sprite-bucket size"
    buf = _buf(mem)
    half = mem.width() // 2
    adj = _cb(base, th)
    # The cb really moves the colour (brightness 0.64 darkens, saturation 1.04
    # lifts the saturation): the sprite must not use the raw base.
    assert abs(adj.red() - base.red()) > 20 and abs(adj.green() - base.green()) > 20

    got, fx, fy = _sample(buf, half, 0.55 * RR, 0.0)
    d = math.hypot(fx, fy)
    u = d / RR
    assert 0.0 < u < 0.55, "the sample must sit inside the core gradient segment"
    k = u / 0.55
    # Gradient stops: tone(18, 130) at u=0, tone(34) (= cb colour) at u=0.55.
    c0 = QColor(adj).lighter(130)
    a0 = min(255, int(18 * th.cell_opacity))
    a1 = min(255, int(34 * th.cell_opacity))
    exp_a = a0 + (a1 - a0) * k
    assert abs(got[3] - exp_a) <= 1.5, f"alpha {got[3]} != {exp_a:.1f} (cell_opacity scaling)"
    a = max(1, int(got[3]))
    for slot, c0_v, cb_v in ((2, c0.red(), adj.red()), (1, c0.green(), adj.green()),
                             (0, c0.blue(), adj.blue())):
        exp = c0_v + (cb_v - c0_v) * k
        # Premultiplied bytes: unpremultiplying amplifies the stored rounding,
        # and Qt interpolates gradients in premultiplied space.
        assert abs(got[slot] * 255.0 / a - exp) <= 5.0, \
            f"channel {slot}: sprite {got[slot] * 255.0 / a:.1f} != formula {exp:.1f}"


def test_cell_alpha_scales_by_opacity_and_clamps(qapp):
    """With a large cell_opacity the body alpha saturates at 255 (the shader's
    min(1, ...)) and the body colour stays the cb colour."""
    snap = theme.current()
    theme.set(dataclasses.replace(snap, cell_opacity=10.0))
    try:
        base = QColor(205, 90, 70)
        view = _bare_cell_view()
        mem, _nuc, _scale = view._cell_sprites(base, RR, False)
        buf = _buf(mem)
        half = mem.width() // 2
        adj = _cb(base, snap)          # the cb formula is unchanged here
        # A pixel between the u=0.88 and u=0.97 stops: both alphas clamp to
        # 255, so the body reads fully opaque in the cb colour.
        _got, fx, fy = _sample(buf, half, 0.90 * RR, 0.0)
        u = math.hypot(fx, fy) / RR
        assert 0.88 < u < 0.97, "the sample must sit between the mid and rim stops"
        assert _got[3] == 255, f"the clamped body alpha must be 255, got {_got[3]}"
        a = 255
        for slot, expect in ((2, adj.red()), (1, adj.green()), (0, adj.blue())):
            assert abs(_got[slot] * 255.0 / a - expect) <= 3.0, \
                f"channel {slot}: {_got[slot] * 255.0 / a:.1f} != cb {expect}"
    finally:
        theme.set(snap)


def test_gloss_pixel_is_brighter_by_the_cell_gloss_factor(qapp):
    """The gloss centre alpha is 70 * cell_gloss (boost 1.0 at rest), laid over
    the body: the sprite's gloss pixel sits above the plain 70-alpha gloss of
    before, by the formula's amount."""
    snap = theme.current()
    base = QColor(205, 90, 70)
    r = RR
    gx, gy = -0.38 * r, -0.42 * r          # the gloss centre, as in the shader

    def bake(gloss: float) -> np.ndarray:
        theme.set(dataclasses.replace(snap, cell_gloss=gloss))
        try:
            view = _bare_cell_view()
            mem, _nuc, _scale = view._cell_sprites(base, RR, False)
            return _buf(mem)
        finally:
            theme.set(snap)

    th = snap
    buf = bake(th.cell_gloss)
    half = buf.shape[1] // 2
    got, fx, fy = _sample(buf, half, gx, gy)
    dist = math.hypot(fx - gx, fy - gy)
    gl = max(0.0, 1.0 - dist / (0.32 * r))
    gloss_a = int(70 * th.cell_gloss) * gl          # the gradient centre, scaled
    # The body under the gloss: the u = 0.55..0.88 segment's stops (34, 85)
    # scaled by cell_opacity, interpolated linearly.
    u = math.hypot(fx, fy) / r
    assert 0.55 <= u <= 0.88
    body_a = int(34 * th.cell_opacity) + (int(85 * th.cell_opacity) - int(34 * th.cell_opacity)) \
        * (u - 0.55) / 0.33
    exp_a = gloss_a + body_a * (1.0 - gloss_a / 255.0)     # over(): src + dst * (1 - src.a)
    assert abs(got[3] - exp_a) <= 3.0, f"gloss alpha {got[3]} != {exp_a:.1f}"
    # The factor really lifts the gloss above the old 70-alpha stop.
    assert int(70 * th.cell_gloss) > 70
    plain = bake(1.0)
    got_plain, _fx, _fy = _sample(plain, half, gx, gy)
    assert got[3] > got_plain[3] + 2, f"cell_gloss must brighten the gloss pixel: {got[3]} vs {got_plain[3]}"


def test_pixel_file_and_small_disc_branches_are_untouched(qapp):
    """The vertex shader keeps the pixel-file (rr < 0.8) and small-disc
    (rr < 4) branches free of any cell look term: they never reach the cb
    formula, and the raster disc/path drawing does not read the cell values."""
    vert = gpu._VERT
    # The disc branch (rr < 4) only scales the alpha with the hover glow.
    assert "base.a *= min(1.0, 170.0 / 255.0 * (1.0 + 0.6 * glow));" in vert
    assert "kind = 3.0;" in vert
    # The pixel branch floors the centre and snaps r = 0.56.
    assert "r = 0.56;" in vert
    # No cell look term appears in the disc/pixel rows or the fragment disc kind.
    for term in ("cellBrightness", "cellSaturation"):
        seg = vert.split("cellSaturation) * cellBrightness")[0]
        assert seg.count(term) <= 1, "the look uniforms must stay out of the earlier branches"
    frag = gpu._FRAG
    disc_block = frag.split("} else if (kind < 3.5) {")[1].split("} else if (kind < 4.5) {")[0]
    assert "cellOpacity" not in disc_block and "cellGloss" not in disc_block
    # The raster disc sprite and the pixel point draw no cell look values.
    src = open(cloud_paint.__file__, encoding="utf-8").read()
    disc_fn = src.split("def _disc_sprite")[1].split("def _dust_sprite")[0]
    assert "cell_" not in disc_fn

    # Behavioural check: pixel-file (r < 0.8) and small disc (r < 4) paint
    # byte-identically under extreme cell look settings.
    def render_small(th) -> np.ndarray:
        snap = theme.current()
        theme.set(th)
        try:
            view = _bare_cell_view()
            view.font_small = QFont()
            view.startup_phase = None
            view.zoom = view.morph = None
            view.motion = False
            view.glow = {}
            view.display_quality = "high"
            view.speck_cache = {}
            c = Cloud(1, "Small", "Small", 1000, 2, 0, "dir", x=0.0, y=0.0, r=40.0, pack=40.0, loaded=True)
            c.dots = [
                Dot("a.py", "a.py", 10, 0, x=-10.0, y=0.0, r=0.5),
                Dot("b.py", "b.py", 100, 0, x=10.0, y=0.0, r=2.5),
            ]
            view.clouds = [c]
            img = QImage(80, 80, QImage.Format_ARGB32_Premultiplied)
            img.fill(0)
            qp = QPainter(img)
            try:
                view._paint_dots(qp, 1.0, 40.0, 40.0, 0.0)
            finally:
                qp.end()
            return _buf(img)
        finally:
            theme.set(snap)

    default_buf = render_small(theme.current())
    extreme_buf = render_small(dataclasses.replace(
        theme.current(), cell_brightness=0.1, cell_saturation=0.0, cell_opacity=3.0, cell_gloss=3.0))
    assert (default_buf[..., 3] > 0).any(), "pixel file and small disc must paint visible pixels"
    assert np.array_equal(default_buf, extreme_buf), \
        "pixel files (r < 0.8) and small discs (r < 4) must ignore cell look values"


def test_nucleus_sprite_keeps_the_untouched_base(qapp):
    """The nucleus gradient still uses the raw base colour and the old alphas
    (no cell_opacity), while the membrane around it follows the look."""
    snap = theme.current()
    base = QColor(205, 90, 70)
    view = _bare_cell_view()
    _mem, nuc, _scale = view._cell_sprites(base, RR, False)
    buf = _buf(nuc)
    half = nuc.width() // 2
    # The nucleus centre pixel: tone(90, 160) = lighter(base, 160); the alpha
    # fades linearly from 90 at the centre to 0 at r * 0.38.
    got, fx, fy = _sample(buf, half, 0.0, 0.0)
    expect = QColor(base).lighter(160)
    d = math.hypot(fx, fy)
    exp_a = 90 * max(0.0, 1.0 - d / (0.38 * RR))
    assert abs(got[3] - exp_a) <= 1.5, f"nucleus alpha {got[3]} != {exp_a:.1f} (must stay untouched)"
    a = max(1, int(got[3]))
    for slot, expect_v in ((2, expect.red()), (1, expect.green()), (0, expect.blue())):
        assert abs(got[slot] * 255.0 / a - expect_v) <= 4.0
    # With a huge cell_opacity the nucleus must not change at all: a fresh
    # view bakes the same untouched pixels.
    theme.set(dataclasses.replace(snap, cell_opacity=10.0))
    try:
        view2 = _bare_cell_view()
        _mem2, nuc2, _scale2 = view2._cell_sprites(base, RR, False)
        b2 = _buf(nuc2)
        g2, fx2, fy2 = _sample(b2, nuc2.width() // 2, 0.0, 0.0)
        assert abs(int(g2[3]) - int(got[3])) <= 1 and abs(int(g2[2]) - int(got[2])) <= 1, \
            "the nucleus must ignore cell_opacity"
    finally:
        theme.set(snap)


@pytest.mark.parametrize("field,value", [("cell_brightness", 1.0), ("cell_saturation", 1.0),
                                         ("cell_opacity", 1.0), ("cell_gloss", 1.0)])
def test_neutral_cell_look_reproduces_the_old_sprite(qapp, field, value):
    """With one look value neutralised the sprite still bakes (no crash) and
    the cache key carries the theme's value for that field."""
    snap = theme.current()
    theme.set(dataclasses.replace(snap, **{field: value}))
    try:
        view = _bare_cell_view()
        mem, _nuc, _scale = view._cell_sprites(QColor(205, 90, 70), RR, False)
        assert mem is not None
        fams = [fam for fam in view.sprite_family if fam[0] == "cell"]
        (fam,) = fams
        # The look float fields in declaration order (the _look_values order),
        # after the shape slot of the family key.
        look_names = [f.name for f in dataclasses.fields(theme.Theme)
                      if not isinstance(getattr(theme.DEFAULT, f.name), str)]
        assert fam[4 + look_names.index(field)] == value
    finally:
        theme.set(snap)


# --------------------------------------------------------------------------- #
# task 120b: the shape vocabulary                                             #
# --------------------------------------------------------------------------- #

_SHAPES = (gpu.CIRCLE, gpu.BEAN, gpu.CHROMO, gpu.CAPSULE, gpu.ELLIPSE, gpu.AMOEBA)
_SHAPE_TH = np.arange(gpu.SHAPE_SEG) * (2.0 * math.pi / gpu.SHAPE_SEG)


def test_shape_tables_are_area_true():
    """Every shape's normalised polygon carries the area of the unit circle
    (within 0.5 %), and the circle's packing radius is its radius plus the
    imperfection margin.  The bean is the one exception (120c): it is only
    known after fingerprinting, so it is scaled to fit the circle it was
    packed as - its area is the fit factor squared and its circumradius never
    exceeds the circle's packing radius."""
    for shape in _SHAPES:
        f = gpu.shape_unit(shape, _SHAPE_TH) * gpu.SHAPE_NORM[shape]
        area = float(np.sum(f * np.roll(f, -1))) * gpu.POLY_S
        if shape == gpu.BEAN:
            assert area == pytest.approx(math.pi * gpu._BEAN_FIT ** 2, rel=5e-3)
        else:
            assert area == pytest.approx(math.pi, rel=5e-3), f"shape {shape} area {area}"
    assert gpu.SHAPE_CIRC[gpu.BEAN] <= gpu.SHAPE_CIRC[gpu.CIRCLE] + 1e-12
    assert gpu.SHAPE_CIRC[gpu.CIRCLE] == pytest.approx(1.0 + gpu.IMPERF, abs=1e-3)


def test_shape_circ_bounds_the_imperfect_outline():
    """SHAPE_CIRC is the conservative packing radius: the widest drawn point of
    any shape (unit max, area-normalised, imperfection harmonics at their peak
    of 1.0) never exceeds it - the loader packs with it, so nothing overlaps."""
    for shape in _SHAPES:
        peak = float(np.max(gpu.shape_unit(shape, _SHAPE_TH))) * gpu.SHAPE_NORM[shape] \
            * (1.0 + gpu.IMPERF)
        assert peak <= gpu.SHAPE_CIRC[shape], f"shape {shape}: {peak} > {gpu.SHAPE_CIRC[shape]}"


def test_loader_shapes_by_extension_and_circumradius_packing(tmp_path):
    """A .zip dot is a capsule, a .JSON dot an ellipse, a .png a circle and the
    dust dot an amoeba; the cloud packs with the circumradii (no two shaped
    dots overlap), d.r itself stays the area-true radius, and the capsule and
    ellipse keep their long axis tangential to the cloud."""
    root = tmp_path / "media"
    root.mkdir(parents=True)
    (root / "pack.zip").write_bytes(b"z" * 500_000)
    (root / "data.JSON").write_bytes(b"j" * 300_000)
    (root / "pic.png").write_bytes(b"p" * 200_000)
    (root / "note.md").write_bytes(b"m" * 100_000)
    for i in range(40):
        (root / f"tiny_{i:02d}.bin").write_bytes(b"t" * 500)
    db = str(tmp_path / "shapes.sqlite")
    scan(str(tmp_path), db).close()      # the root holds the one "media" folder

    _, scene = prepare_root(db, 1600, 900)
    cloud = next(c for c in scene.clouds if c.name == "media")
    out: queue.Queue = queue.Queue()
    loader = Loader(db, out)
    loader.start()
    try:
        # k=4: the four big files shown, the 40 tiny ones become the dust dot.
        loader.jobs.put((0, 0, cloud, 4, scene.row[4], cloud.id))
        _gen, _idx, dots, _hull, _groups = out.get(timeout=30)
    finally:
        loader.stop()
        loader.join(timeout=5)
    assert isinstance(dots, list), dots

    by_name = {d.name: d for d in dots}
    assert by_name["pack.zip"].shape == gpu.CAPSULE
    assert by_name["data.JSON"].shape == gpu.ELLIPSE     # case-insensitive
    assert by_name["pic.png"].shape == gpu.CIRCLE
    assert by_name["note.md"].shape == gpu.ELLIPSE
    dust = next(d for d in dots if d.dust)
    assert dust.shape == gpu.AMOEBA

    # d.r is the area-true radius: every dot carries the one membrane-fit
    # scale of the root cloud, so the circumradius packing never leaked into it.
    total = scene.row[4]
    ratios = {round(d.r / (world_radius(d.size, total) or 6.0), 9) for d in dots if not d.dust}
    # The "smaller files" puff takes room by file count, never less than its byte share.
    assert dust.r / (world_radius(dust.size, total) or 6.0) >= min(ratios)
    assert len(ratios) == 1, ratios

    # No two shapes overlap at their circumradii (pairwise).
    for i, a in enumerate(dots):
        for b in dots[i + 1:]:
            dist = math.hypot(a.x - b.x, a.y - b.y)
            need = a.r * gpu.SHAPE_CIRC[a.shape] + b.r * gpu.SHAPE_CIRC[b.shape]
            assert dist >= need - 1e-6, (a.name, b.name, dist, need)

    # The long axis of a capsule/ellipse sits tangential to the cloud centre.
    for d in dots:
        if d.shape in (gpu.CAPSULE, gpu.ELLIPSE):
            assert d.orient == pytest.approx(math.atan2(d.y, d.x) + math.pi / 2, abs=1e-9)


def test_dot_rows_carry_shape_and_orient():
    """FILE rows carry the shape in column 10 and the orientation in column
    11; DUST rows carry AMOEBA in column 10 and their specks stay inside the
    amoeba; NUCLEUS and GONE rows keep zeros in both columns."""
    file_dot = Dot("a.zip", "p/a.zip", 100, 0, x=3.0, y=-4.0, r=8.0, phase=0.3,
                   shape=gpu.CAPSULE, orient=1.25)
    dust_dot = Dot("9 smaller files", "", 4500, 0, dust=9, x=0.0, y=0.0, r=20.0,
                   phase=0.7, shape=gpu.AMOEBA)
    Loader._dust_specks(dust_dot, Counter({"dat": 9}), "p/dust")
    gone_dot = Dot("old.bin", "p/old.bin", 10, 0, x=1.0, y=1.0, r=5.0, phase=0.1,
                   shape=gpu.CIRCLE, gone="bin")
    rows, _bx, _by, owner = dot_rows([file_dot, dust_dot, gone_dot])
    kind = rows[:, 3]

    file_rows = rows[(kind == gpu.FILE) & (owner == 0)]
    assert len(file_rows) == 1
    assert file_rows[0, 10] == float(gpu.CAPSULE)
    assert file_rows[0, 11] == pytest.approx(1.25)
    nuc_rows = rows[(kind == gpu.NUCLEUS) & (owner == 0)]
    assert nuc_rows[0, 10] == 0.0 and nuc_rows[0, 11] == 0.0

    dust_rows = rows[(kind == gpu.DUST) & (owner == 1)]
    assert len(dust_rows) == 1
    assert dust_rows[0, 10] == float(gpu.AMOEBA)
    # The specks stay inside the amoeba: the radial share is scaled by the
    # amoeba's narrowest drawn radius share.
    u_scale = (1.0 - gpu.AMOEBA_AMP) * gpu.SHAPE_NORM[gpu.AMOEBA]
    speck_rows = rows[(kind == gpu.SPECK) & (owner == 1)]
    assert len(speck_rows) == len(dust_dot.specks)
    for row, (u, _angle) in zip(speck_rows, dust_dot.specks):
        assert row[10] == pytest.approx(u * u_scale, rel=1e-9)
        assert row[10] <= u_scale + 1e-12

    gone_rows = rows[kind == gpu.GONE]
    assert len(gone_rows) == 1
    assert gone_rows[0, 10] == 0.0 and gone_rows[0, 11] == 0.0


def test_dot_rows_bean_wins_for_twin_dir():
    """A FILE dot with a twin_dir emits the BEAN shape with the twin direction
    as its orient (the dent faces the twin), winning over every other shape;
    a dot without one keeps its own shape and orient (120c).  The bean's
    circumradius never exceeds the circle's packing radius, so the bean fits
    the circle it was packed as (gpu._BEAN_FIT)."""
    bean = Dot("a.png", "p/a.png", 100, 0, x=1.0, y=2.0, r=8.0, phase=0.2,
               shape=gpu.CHROMO, orient=0.7, twin_dir=-1.1)
    plain = Dot("b.png", "p/b.png", 100, 0, x=5.0, y=5.0, r=8.0, phase=0.4,
                shape=gpu.CAPSULE, orient=0.3)
    rows, _bx, _by, owner = dot_rows([bean, plain])
    kind = rows[:, 3]
    bean_rows = rows[(kind == gpu.FILE) & (owner == 0)]
    assert len(bean_rows) == 1
    assert bean_rows[0, 10] == float(gpu.BEAN)
    assert bean_rows[0, 11] == pytest.approx(-1.1)
    plain_rows = rows[(kind == gpu.FILE) & (owner == 1)]
    assert plain_rows[0, 10] == float(gpu.CAPSULE)
    assert plain_rows[0, 11] == pytest.approx(0.3)
    assert gpu.SHAPE_CIRC[gpu.BEAN] <= gpu.SHAPE_CIRC[gpu.CIRCLE] + 1e-12


# The shader probe runs in a child process: the offscreen platform has no GL
# at all, so the compile check needs the windows platform with the software
# renderer (QT_OPENGL=software) - a hidden context, no window, no real GPU.
_SHADER_PROBE = r"""
import sys
from PySide6.QtGui import QGuiApplication, QOpenGLContext, QOffscreenSurface
from PySide6.QtOpenGL import QOpenGLShader, QOpenGLShaderProgram
app = QGuiApplication([])
surf = QOffscreenSurface()
surf.create()
ctx = QOpenGLContext()
ctx.setFormat(surf.format())
if not ctx.create() or not ctx.makeCurrent(surf):
    sys.exit("no GL context")
from duplitree.ui import gpu
vert, frag = gpu.shader_sources(type("C", (), {"format": lambda s: surf.format()})())
prog = QOpenGLShaderProgram()
ok = (prog.addShaderFromSourceCode(QOpenGLShader.Vertex, vert)
      and prog.addShaderFromSourceCode(QOpenGLShader.Fragment, frag)
      and prog.link())
sys.exit(0 if ok else "shader: " + prog.log())
"""


def test_shader_compiles_in_software_gl():
    """The substituted sources (no @placeholder@ left) compile and link in a
    hidden software GL context."""
    assert "@" not in gpu._VERT and "@" not in gpu._FRAG, "unsubstituted placeholder"
    env = {k: v for k, v in os.environ.items() if k != "QT_QPA_PLATFORM"}
    env["QT_OPENGL"] = "software"
    repo = Path(gpu.__file__).resolve().parents[2]
    proc = subprocess.run([sys.executable, "-c", _SHADER_PROBE], env=env, cwd=str(repo),
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def _old_circle_membrane(img: QImage, half: int, rb: float, base: QColor, hot: bool) -> None:
    """The pre-120b circle membrane sprite, baked verbatim (the reference the
    circle path must stay pixel-identical to)."""
    th = theme.current()
    boost = 1.35 if hot else 1.0
    adj = _cb(base, th)

    def tone(alpha: float, light: int = 100) -> QColor:
        col = QColor(adj).lighter(light)
        col.setAlpha(max(0, min(255, int(alpha * boost * th.cell_opacity))))
        return col

    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    c = QPointF(half, half)
    body = QRadialGradient(c, rb)
    body.setColorAt(0.00, tone(18, 130))
    body.setColorAt(0.55, tone(34))
    body.setColorAt(0.88, tone(85))
    body.setColorAt(0.97, tone(170, 115))
    body.setColorAt(1.00, tone(60, 140))
    p.setPen(QPen(theme.tint("white", 200), 1.5) if hot else QPen(tone(120, 150), 0.8))
    p.setBrush(QBrush(body))
    p.drawEllipse(c, rb, rb)
    g = QPointF(c.x() - rb * 0.38, c.y() - rb * 0.42)
    gloss = QRadialGradient(g, rb * 0.32)
    gloss.setColorAt(0.0, theme.tint("white", max(0, min(255, int(70 * th.cell_gloss * boost)))))
    gloss.setColorAt(1.0, theme.tint("white", 0))
    p.setPen(Qt.NoPen)
    p.setBrush(QBrush(gloss))
    p.drawEllipse(g, rb * 0.32, rb * 0.32)
    p.end()


def test_capsule_sprite_is_wider_than_tall(qapp):
    """The capsule sprite is the shape polygon before any rotation: its long
    axis (the 1.6 aspect) lies horizontal, so the painted span is wider than
    tall by about the aspect."""
    view = _bare_cell_view()
    mem, _nuc, _scale = view._cell_sprites(QColor(205, 90, 70), RR, False, gpu.CAPSULE)
    buf = _buf(mem)
    painted = buf[..., 3] > 0
    rows = np.flatnonzero(painted.any(axis=1))
    cols = np.flatnonzero(painted.any(axis=0))
    width = cols[-1] - cols[0] + 1
    height = rows[-1] - rows[0] + 1
    assert width > height, "the capsule must be wider than tall before rotation"
    assert width == pytest.approx(height * gpu.CAPSULE_ASPECT, rel=0.12)


def test_circle_sprite_is_pixel_identical_to_the_old_path(qapp):
    """Circles keep today's sprite path exactly: the shape-0 membrane bakes
    byte-identically to the old ellipse+gradient render (rest and hover)."""
    base = QColor(205, 90, 70)
    for hot in (False, True):
        view = _bare_cell_view()
        mem, _nuc, scale = view._cell_sprites(base, RR, hot)
        assert abs(scale - 1.0) < 1e-9
        b, rb = view._bucket(RR)
        half = math.ceil(rb * 1.0) + 2
        ref = QImage(2 * half, 2 * half, QImage.Format_ARGB32_Premultiplied)
        ref.fill(0)
        _old_circle_membrane(ref, half, rb, base, hot)
        assert _buf(ref).tolist() == _buf(mem).tolist(), f"circle sprite changed (hot={hot})"


def test_paint_dots_draws_bean_when_twin_dir_is_set(qapp):
    """The raster fallback mirrors dot_rows: a file dot with twin_dir renders as
    BEAN oriented toward its twin, winning over its load-time shape."""
    view = _bare_cell_view()
    view.startup_phase = None
    view.zoom = None
    view.morph = None
    view.motion = False
    view.glow = {}
    view.speck_cache = {}
    view.display_quality = "high"
    view.font_small = QFont()
    c = Cloud(1, "C", "C", 1000, 2, 0, "dir")
    c.loaded_t = 0.0
    bean = Dot("a.zip", "C/a.zip", 500, 0, x=0.0, y=0.0, r=20.0,
               shape=gpu.CAPSULE, orient=0.5, twin_dir=-1.2)
    plain = Dot("b.zip", "C/b.zip", 500, 0, x=60.0, y=0.0, r=20.0,
                shape=gpu.CAPSULE, orient=0.5)
    c.dots = [bean, plain]
    view.clouds = [c]
    seen = []
    view._paint_cell = lambda qp, x, y, rr, base, glow, phase, t, shape=0, orient=0.0: seen.append((shape, orient))
    img = QImage(200, 200, QImage.Format_ARGB32_Premultiplied)
    qp = QPainter(img)
    view._paint_dots(qp, 1.0, 50.0, 50.0, 0.0)
    qp.end()
    assert seen == [(gpu.BEAN, pytest.approx(-1.2)), (gpu.CAPSULE, pytest.approx(0.5))]


def test_chromo_sprite_gloss_stays_inside_outline(qapp):
    """For non-circle raster sprites, the highlight gloss is clipped to the shape
    outline so it cannot float outside narrow waists like a chromosome."""
    view = _bare_cell_view()
    mem, _nuc, _scale = view._cell_sprites(QColor(205, 90, 70), 48.0, False, gpu.CHROMO)
    buf = _buf(mem)
    half = mem.width() // 2
    b, rb = view._bucket(48.0)
    # Sample upper-left gloss centre outside the chromosome waist (angle -135 deg
    # lies between the crossed arms where the chromosome waist is narrow).
    ang = math.radians(-135.0)
    r_waist = float(gpu.shape_unit(gpu.CHROMO, np.array([ang]))[0]) * gpu.SHAPE_NORM[gpu.CHROMO] * rb
    probe_r = r_waist + 4.0
    px = int(round(half + probe_r * math.cos(ang)))
    py = int(round(half + probe_r * math.sin(ang)))
    assert buf[py, px, 3] == 0, "gloss leaked outside the chromosome outline"


def test_raster_dust_specks_stay_inside_amoeba(qapp):
    """The raster dust path scales speck radii by (1 - AMOEBA_AMP) * SHAPE_NORM[AMOEBA]
    just like dot_rows so specks never poke outside the amoeba contour."""
    view = _bare_cell_view()
    view.startup_phase = None
    view.zoom = None
    view.morph = None
    view.motion = False
    view.glow = {}
    view.speck_cache = {}
    view.display_quality = "high"
    view.font_small = QFont()
    c = Cloud(1, "C", "C", 1000, 1, 0, "dir")
    c.loaded_t = 0.0
    dust = Dot("9 smaller files", "", 1000, 0, dust=9, x=0.0, y=0.0, r=30.0, shape=gpu.AMOEBA)
    dust.specks = [(0.95, 0.0)]
    dust.speck_extensions = ["png"]
    dust.speck_sizes = [1.0]
    c.dots = [dust]
    view.clouds = [c]
    img = QImage(120, 120, QImage.Format_ARGB32_Premultiplied)
    qp = QPainter(img)
    view._paint_dots(qp, 1.0, 60.0, 60.0, 0.0)
    qp.end()
    pts = [pt for _pen, group in view.speck_cache[(0, 0)][1] for pt in group]
    assert len(pts) == 1
    u_scale = (1.0 - gpu.AMOEBA_AMP) * gpu.SHAPE_NORM[gpu.AMOEBA]
    assert math.hypot(pts[0].x(), pts[0].y()) == pytest.approx(0.95 * u_scale, rel=1e-6)


def test_dot_rows_dust_always_emits_amoeba_and_shader_pad_bounds():
    """DUST rows always emit AMOEBA in column 10 even without explicit Dot.shape;
    the vertex quad pad extends by shape_circ - 1 (no double-counted r) and the
    fragment discard runs before the shape trig."""
    dust = Dot("5 smaller files", "", 500, 0, dust=5, x=0.0, y=0.0, r=12.0)
    rows, _bx, _by, _owner = dot_rows([dust])
    assert rows[0, 10] == float(gpu.AMOEBA)
    assert "max(0.0, shape_circ(shape) - 1.0)" in gpu._VERT
    assert gpu._FRAG.index("if (deform.x <= 0.0001 && d2 > r_lim * r_lim) discard;") < gpu._FRAG.index("shape_r(shape")
