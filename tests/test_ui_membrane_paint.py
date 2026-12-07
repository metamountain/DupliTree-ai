"""Task 105b: the folder membrane is lit by the baked dirt atlas.

The GPU fragment shader and the software renderer share one formula (the
theme look values) and the same atlas tiles: the bucket column comes from
the bubble's unscaled WORLD radius (zoom never swaps tiles), the variant row
from the bubble's path seed, and image row 0 is the top of the ball, so the
key light lands upper-left.  The look values live in ``theme.Theme``: the GL
path reads them as uniforms in ``CircleRenderer.begin()``, the raster path
reads ``theme.current()``, and both cache keys carry them.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF
from PySide6.QtGui import QColor, QImage, QPainter

from duplitree.ui import cloud_paint, gpu, theme
from duplitree.ui.cloud_loader import Cloud
from duplitree.ui.clouds import CloudView


# Screen radius of the test bubble: an exact sprite-bucket size (2 ** 6.5), so
# the sprite blits at scale 1.0 and a sample at u * rr sits at gradient
# position u.
RR = 2.0 ** (208 / 32)


def _membrane_alpha_at(u: float) -> float:
    """The shared membrane curve in 0..255 alpha units: the interior ramp,
    then the smoothstep rise over the outer band to the rim."""
    inner0, inner1 = gpu.MEMBRANE_INNER
    fall = gpu.MEMBRANE_FALL_START
    a = inner0 + (inner1 - inner0) * min(1.0, u / fall)
    s = min(max((u - fall) / (1.0 - fall), 0.0), 1.0)
    return a + (gpu.MEMBRANE_RIM - a) * s * s * (3.0 - 2.0 * s)


def _bare_membrane_view(tint: QColor, rr: float) -> CloudView:
    """A CloudView reduced to what _paint_backdrop needs: one folder cloud,
    no labels, links, chrome or subfolders. rr is the screen radius the cloud
    must render at, with s = 2.0."""
    view = CloudView.__new__(CloudView)
    c = Cloud(1, "Membrane", "Membrane", 10_000, 1, 0, "dir", x=0.0, y=0.0, r=rr / 2.0, pack=rr / 2.0, loaded=True)
    c.tint = tint
    view.clouds = [c]
    view.startup_phase = None
    view.glow = {}
    # The tint crossfade state (CloudView.__init__ owns it in production).
    view._tint_grey = set()
    view._tint_onset = {}
    view.show_subfolders = False
    view.sprites = {}
    view.sprite_family = {}
    view.sprite_bytes = 0
    view.sprite_deadline = float("inf")      # always draw the exact size, no nearest-size stand-in
    return view


def _render(view: CloudView, s: float, ox: float = 200.0, oy: float = 200.0) -> QImage:
    """One offscreen software render of the bare view's membrane at scale s."""
    bg = theme.color("bg")
    img = QImage(400, 400, QImage.Format_ARGB32_Premultiplied)
    img.fill(bg)
    qp = QPainter(img)
    try:
        view._paint_backdrop(qp, s, ox, oy, 0.0, inner_alpha=1.0)
    finally:
        qp.end()
    return img


def _sprite_of(view: CloudView, tint: QColor) -> tuple[QImage, int, int]:
    """The membrane sprite the view baked for its one cloud, plus the atlas
    tile it sampled: (image, bucket, variant)."""
    c = view.clouds[0]
    seed = gpu.membrane_seed(c.path)
    variant = 0 if seed < 0.5 else 1
    bucket = gpu.dirt_bucket(c.r)
    for (fam, _b), img in view.sprites.items():
        if fam[0] == "cloud" and fam[1] == tint.rgb() and fam[2] == variant and fam[3] == bucket:
            assert fam[4] == cloud_paint._look_values(), "the sprite key must carry the look values"
            return img, bucket, variant
    raise AssertionError("the membrane sprite was not baked")


def test_gpu_shader_and_software_share_the_membrane_curve(qapp):
    """The substituted shader carries the shared constants verbatim, and the
    software gradient reproduces the same curve (interior ramp + smoothstep)."""
    inner0, inner1 = gpu.MEMBRANE_INNER
    # The airy interior is about 40 % less opaque than the old 22 / 42.
    assert 0.5 * 22.0 <= inner0 <= 0.65 * 22.0
    assert 0.5 * 42.0 <= inner1 <= 0.65 * 42.0
    assert 0.80 <= gpu.MEMBRANE_FALL_START <= 0.90   # the outer 10-20 % band

    frag = gpu._FRAG
    assert "@MEMB_" not in frag, "the membrane constants must be substituted into the shader"
    s0, s1 = gpu._glsl_num(inner0), gpu._glsl_num(inner1)
    sfall, srim, spen = (gpu._glsl_num(gpu.MEMBRANE_FALL_START),
                         gpu._glsl_num(gpu.MEMBRANE_RIM),
                         gpu._glsl_num(gpu.MEMBRANE_PEN))
    assert f"smoothstep({sfall}, 1.0, mu)" in frag
    assert f"mix({s0}, {s1}, clamp(mu / {sfall}, 0.0, 1.0))" in frag
    assert f"mix(a, {srim}, smoothstep({sfall}, 1.0, mu))" in frag
    assert f"{spen} / 255.0 * rk" in frag
    # Scientific-notation floats must remain valid GLSL literals (no "1e-05.0").
    assert gpu._glsl_num(1e-5) == "1e-05"
    assert gpu._glsl_num(1e6) == "1e+06"

    grad = cloud_paint._membrane_gradient(QPointF(0, 0), 100.0, QColor(200, 80, 60))
    assert grad.radius() == 100.0, "the stops build a valid membrane gradient"
    stops = grad.stops()
    assert stops[0][0] == 0.0 and stops[-1][0] == 1.0
    assert len(stops) >= 10, "outer smoothstep band needs fine stops to stay in sync with GLSL"
    for pos, col in stops:
        assert abs(col.alphaF() * 255.0 - cloud_paint.membrane_alpha_at(pos)) < 0.5
    for u in (0.0, 0.3, 0.6, 0.8, 0.85, 0.9, 0.95, 0.975, 1.0):
        # The software curve must be the shared constant pair's curve.
        assert abs(cloud_paint.membrane_alpha_at(u) - _membrane_alpha_at(u)) < 0.01, \
            f"u={u}: software curve diverges from the shared constants"
    # Out-of-range u clamps cleanly to [0, 1] just like the GLSL shader.
    assert cloud_paint.membrane_alpha_at(-0.5) == inner0
    assert cloud_paint.membrane_alpha_at(1.5) == gpu.MEMBRANE_RIM


def test_shader_has_no_old_organic_pattern_and_reads_the_look_uniforms(qapp):
    """Both shader stages carry no trace of the deleted organic pattern (the
    word is assembled at runtime so the repo-wide grep for it stays empty),
    and the membrane look values arrive as per-pass uniforms (declared here,
    set in begin()), never baked into the source; the dirt bucket reads the
    world radius."""
    src = (gpu._VERT + gpu._FRAG).lower()
    deleted_pattern = "v" "e" "i" "l"
    assert deleted_pattern not in src
    for name in ("dirtTex", "membTint", "membOpacity", "dirtStrength",
                 "dirtLight", "dirtShadow"):
        assert f"uniform" in gpu._FRAG and name in gpu._FRAG, f"missing uniform {name}"
    # The substituted dirt geometry: bucket base, atlas columns and rows.
    assert f"log2(world_r / {gpu._glsl_num(gpu.DIRT_BUCKET_BASE)})" in gpu._FRAG
    assert f"vec2({gpu._glsl_num(float(gpu.DIRT_COLS))}, {gpu._glsl_num(float(gpu.DIRT_ROWS))})" in gpu._FRAG
    # The world radius reaches the fragment stage as its own output.
    assert "flat out float world_r;" in gpu._VERT
    assert "flat in float world_r;" in gpu._FRAG


def test_dirt_atlas_loads_at_the_baked_size(qapp):
    """The runtime loads the shipped atlas once: 2304 x 768 RGBA (6 bucket
    columns, 2 variant rows), opaque, blue unused, and cached per process."""
    img = gpu.dirt_atlas_image()
    assert (img.width(), img.height()) == (2304, 768)
    assert img.format() == QImage.Format_RGBA8888
    atlas = gpu.dirt_atlas()
    assert atlas.shape == (768, 2304, 4)
    assert (atlas[..., 3] == 255).all()        # fully opaque
    assert (atlas[..., 2] == 0).all()          # B unused: R = light, G = shadow
    assert gpu.dirt_atlas() is atlas, "the atlas must load once per process"


def test_bucket_comes_from_the_world_radius(qapp):
    """The atlas bucket is the shader's clamp(round(log2(world_r / 40)), 0, 5)
    of the UNSCALED world radius: the same cloud lands in the same sprite
    family at s = 0.5 and s = 2.0 (zoom never swaps tiles)."""
    assert gpu.dirt_bucket(40.0) == 0
    assert gpu.dirt_bucket(40.0 * 2.0 ** 0.5) == 1     # round(0.5) away from zero
    assert gpu.dirt_bucket(20.0) == 0                  # clamped below bucket 0
    assert gpu.dirt_bucket(0.0) == 0                   # zero/negative radius guarded
    assert gpu.dirt_bucket(-5.0) == 0
    assert gpu.dirt_bucket(1e9) == gpu.DIRT_COLS - 1   # clamped above bucket 5

    tint = QColor(205, 90, 70)
    views = []
    for s in (0.5, 2.0):
        view = _bare_membrane_view(tint, RR)
        _render(view, s)
        views.append(view)
    # The family tuples (colour, variant, dirt bucket, look values) must be
    # identical; only the sprite size buckets differ with the view scale.
    fams = [set(v.sprite_family) for v in views]
    assert fams[0] == fams[1], \
        "the dirt bucket must not move with the view scale"
    (fam,) = fams[0]
    assert fam[3] == gpu.dirt_bucket(views[0].clouds[0].r)


def test_raster_membrane_sprite_follows_the_dirt_formula(qapp):
    """The baked sprite's alpha is the shared membrane curve scaled by
    memb_opacity, then lightened by the atlas light and darkened by the atlas
    shadow at the very pixel sampled - the same terms the GLSL block applies."""
    tint = QColor(205, 90, 70)
    view = _bare_membrane_view(tint, RR)
    _render(view, 2.0)
    sprite, bucket, variant = _sprite_of(view, tint)
    buf = np.frombuffer(sprite.constBits(), np.uint8,
                        count=sprite.sizeInBytes()).reshape(sprite.height(), sprite.width(), 4)
    half = sprite.width() // 2
    th = theme.current()
    samples = ((0.5, 0.5), (-0.40 * RR, -0.30 * RR), (0.55 * RR, -0.20 * RR),
               (-0.15 * RR, 0.70 * RR), (0.0, -0.80 * RR), (0.30 * RR, 0.45 * RR))
    for px, py in samples:
        i = int(round(half - 0.5 + px))
        j = int(round(half - 0.5 + py))
        fx, fy = i + 0.5 - half, j + 0.5 - half     # fragment centre offset
        d = float(np.hypot(fx, fy))
        assert d < RR - 2.0, "the sample must stay out of the rim ring zone"
        mcov = min(max(RR - d + 0.5, 0.0), 1.0)
        ls = cloud_paint._dirt_sample(gpu.dirt_atlas(), np.array([fx / RR]),
                                      np.array([fy / RR]), bucket, variant)[0]
        a = float(cloud_paint.membrane_alpha_at(d / RR)) * th.memb_opacity
        a = a * (1.0 - th.dirt_shadow * ls[1] * th.dirt_strength) \
            + 300.0 * th.dirt_light * ls[0] * th.dirt_strength
        expected = min(1.0, a / 255.0) * mcov * 255.0
        assert abs(buf[j, i, 3] - expected) <= 1.5, \
            f"pixel ({px:.0f}, {py:.0f}): sprite alpha {buf[j, i, 3]} != formula {expected:.1f}"


def test_software_render_membrane_is_airy_with_a_soft_rim(qapp):
    """An offscreen software render of one membrane: every sample along the +x
    axis matches the dirt formula - the shared curve scaled by memb_opacity,
    lightened by the atlas light, darkened by the atlas shadow, mixed towards
    white by the light term and ringed by the pen at the rim.  The outer band
    rises smoothly to the rim and the rim reads clearly above the airy
    interior.  The sprite pipeline quantizes premultiplied bytes twice (sprite
    store, opacity blit), so a sample may deviate a couple of units."""
    tint = QColor(205, 90, 70)
    view = _bare_membrane_view(tint, RR)
    img = _render(view, 2.0)
    s, ox, oy = 2.0, 200.0, 200.0
    rr = view.clouds[0].r * s
    assert abs(rr - RR) < 1e-9, "the test radius must be an exact sprite-bucket size"
    a_tot = 0.46
    TOL = 2.0
    seed = gpu.membrane_seed(view.clouds[0].path)
    variant = 0 if seed < 0.5 else 1
    bucket = gpu.dirt_bucket(view.clouds[0].r)
    th = theme.current()
    atlas = gpu.dirt_atlas()
    mb_r = tint.red() / 255.0 * th.memb_tint

    def at(u: float) -> tuple[float, float]:
        """The rendered red byte (checked against the full dirt formula) and
        the sprite alpha at radius share u on the +x axis."""
        x = round(ox + u * rr)
        fx, fy = x + 0.5 - ox, 0.5              # fragment centre, as the bake
        d = float(np.hypot(fx, fy))
        mu = d / RR
        mcov = min(max(RR - d + 0.5, 0.0), 1.0)
        rk = min(max(1.2 * 0.5 + 0.5 - abs(d - RR), 0.0), 1.0)
        ls = cloud_paint._dirt_sample(atlas, np.array([fx / RR]),
                                      np.array([fy / RR]), bucket, variant)[0] * th.dirt_strength
        a = float(cloud_paint.membrane_alpha_at(mu)) * th.memb_opacity
        a = a * (1.0 - th.dirt_shadow * ls[1]) + 300.0 * th.dirt_light * ls[0]
        w = th.dirt_light * ls[0]
        c_r = mb_r + (0.8 - mb_r) * w           # the white mix of the light term
        fill_a = min(1.0, a / 255.0) * mcov
        pa = gpu.MEMBRANE_PEN / 255.0 * rk
        col_r = mb_r * pa + c_r * fill_a * (1.0 - pa)
        alpha = pa + fill_a * (1.0 - pa)
        got = img.pixelColor(x, round(oy)).red()
        assert abs(got - col_r * a_tot * 255.0) <= TOL, \
            f"u={u}: rendered red {got} != dirt formula {col_r * a_tot * 255.0:.1f}"
        return got, alpha * 255.0

    _centre_red, centre_a = at(0.0)
    band = [at(u)[1] for u in (0.85, 0.875, 0.90, 0.925, 0.95, 0.975)]
    deltas = [band[i + 1] - band[i] for i in range(len(band) - 1)]
    assert all(dl >= -TOL for dl in deltas), \
        f"the outer band must rise smoothly toward the rim, not drop: {[round(v, 1) for v in band]}"
    _rim_red, rim_a = at(0.99)
    assert rim_a > centre_a + 60.0, "the rim must read clearly above the airy interior"


def test_dirt_light_lands_upper_left(qapp):
    """Screen p.y grows downward and image row 0 is the ball's top, so the
    atlas key light shows up in the sprite's upper-left: averaged over the
    inner ball, the upper-left quadrant is brighter than the lower-right."""
    tint = QColor(205, 90, 70)
    view = _bare_membrane_view(tint, RR)
    _render(view, 2.0)
    sprite, _bucket, _variant = _sprite_of(view, tint)
    buf = np.frombuffer(sprite.constBits(), np.uint8,
                        count=sprite.sizeInBytes()).reshape(sprite.height(), sprite.width(), 4)
    lum = buf[..., :3].sum(axis=2).astype(float)     # premultiplied BGRA bytes
    half = sprite.width() // 2
    yy, xx = np.mgrid[0:sprite.height(), 0:sprite.width()]
    dx = xx + 0.5 - half
    dy = yy + 0.5 - half
    inside = dx * dx + dy * dy < (0.75 * RR) ** 2
    ul = inside & (dx < 0.0) & (dy < 0.0)
    lr = inside & (dx > 0.0) & (dy > 0.0)
    assert lum[ul].mean() > lum[lr].mean(), \
        f"the key light must land upper-left (UL {lum[ul].mean():.2f} vs LR {lum[lr].mean():.2f})"


def test_membrane_rim_stays_readable_on_light_themes(qapp, monkeypatch):
    """The rim alpha is a theme-independent constant: on a light background the
    membrane edge must still stand out from the background, like on the dark
    one.  The membrane is a dark tint (memb_tint) by design, so the absolute
    contrast on black is modest - the rim must still read above the interior
    and stay distinguishable from the background."""
    tint = QColor(205, 90, 70)
    for bg_hex in ("#000000", "#f2f2f2"):
        monkeypatch.setattr(theme.current(), "bg", bg_hex)
        view = _bare_membrane_view(tint, RR)
        bg = theme.color("bg")
        img = _render(view, 2.0)
        s, ox, oy = 2.0, 200.0, 200.0
        rr = view.clouds[0].r * s
        assert abs(rr - RR) < 1e-9, "the test radius must be an exact sprite-bucket size"
        # The rim pixel (fill + rim ring) must differ visibly from the background.
        rim = img.pixelColor(round(ox + 0.99 * rr), round(oy))
        dist = sum((getattr(rim, c)() - getattr(bg, c)()) ** 2 for c in ("red", "green", "blue")) ** 0.5
        assert dist >= 12.0, f"the membrane rim vanishes into the {bg_hex} background (distance {dist:.1f})"
        centre = img.pixelColor(round(ox), round(oy))
        centre_dist = sum((getattr(centre, c)() - getattr(bg, c)()) ** 2 for c in ("red", "green", "blue")) ** 0.5
        assert centre_dist < dist, "the interior must stay fainter than the rim"


def test_dirt_sample_indexes_every_tile_and_uses_horizontal_bottom_weight(qapp):
    """_dirt_sample must offset each (bucket, variant) tile once (never double-adding
    bucket*tw / variant*th) and interpolate the bottom row horizontally by fu, not fv."""
    tw, th = 4, 4
    atlas = np.zeros((gpu.DIRT_ROWS * th, gpu.DIRT_COLS * tw, 4), dtype=np.uint8)
    for row in range(gpu.DIRT_ROWS):
        for col in range(gpu.DIRT_COLS):
            tile_id = row * gpu.DIRT_COLS + col
            for ty in range(th):
                for tx in range(tw):
                    # Distinct R (horizontal ramp) and G (vertical ramp + tile id) per texel.
                    atlas[row * th + ty, col * tw + tx, 0] = 10 * tile_id + 20 * tx
                    atlas[row * th + ty, col * tw + tx, 1] = 10 * tile_id + 15 * ty + 3 * tx
    # Asymmetric point inside the tile: nx -> uf = bucket*tw + 1.25 (fu=0.25),
    # ny -> vf = variant*th + 1.75 (fv=0.75) so fu != fv catches swapped weights.
    nx = np.array([(1.25 + 0.5) / tw * 2.0 - 1.0], dtype=np.float32)
    ny = np.array([(1.75 + 0.5) / th * 2.0 - 1.0], dtype=np.float32)
    fu, fv = 0.25, 0.75
    for variant in range(gpu.DIRT_ROWS):
        for bucket in range(gpu.DIRT_COLS):
            got = cloud_paint._dirt_sample(atlas, nx, ny, bucket, variant)[0]
            x0, y0 = bucket * tw + 1, variant * th + 1
            for ch in (0, 1):
                top = atlas[y0, x0, ch] * (1.0 - fu) + atlas[y0, x0 + 1, ch] * fu
                bot = atlas[y0 + 1, x0, ch] * (1.0 - fu) + atlas[y0 + 1, x0 + 1, ch] * fu
                expected = (top * (1.0 - fv) + bot * fv) / 255.0
                assert abs(float(got[ch]) - expected) < 1e-4, \
                    f"tile ({bucket}, {variant}) ch={ch}: got {got[ch]} != {expected}"


def test_dirt_light_upper_left_across_buckets_and_variants(qapp):
    """Non-zero buckets and variant 1 must sample their real atlas tiles (upper-left
    brighter than lower-right), not clip to the atlas border."""
    tint = QColor(205, 90, 70)
    for bucket, variant in ((1, 0), (2, 1), (5, 1)):
        img = QImage(220, 220, QImage.Format_ARGB32_Premultiplied)
        img.fill(0)
        cloud_paint._membrane_bake(img, QPointF(110.0, 110.0), RR, bucket, variant, tint)
        buf = np.frombuffer(img.constBits(), np.uint8,
                            count=img.sizeInBytes()).reshape(220, 220, 4)
        lum = buf[..., :3].sum(axis=2).astype(float)
        yy, xx = np.mgrid[0:220, 0:220]
        dx, dy = xx + 0.5 - 110.0, yy + 0.5 - 110.0
        inside = dx * dx + dy * dy < (0.75 * RR) ** 2
        ul = inside & (dx < 0.0) & (dy < 0.0)
        lr = inside & (dx > 0.0) & (dy > 0.0)
        assert lum[ul].mean() > lum[lr].mean(), \
            f"tile ({bucket}, {variant}) lost upper-left light (UL {lum[ul].mean():.2f} vs LR {lum[lr].mean():.2f})"


def test_extreme_dirt_sliders_keep_clamped_valid_premul(qapp):
    """Max shadow or max light slider settings never produce negative alpha in GLSL
    or RGB > A in the premultiplied raster sprite."""
    import dataclasses

    assert "clamp(a / 255.0, 0.0, 1.0) * mcov" in gpu._FRAG
    assert "clamp(dirtLight * ls.x, 0.0, 1.0)" in gpu._FRAG
    snap = theme.current()
    tint = QColor(205, 90, 70)
    try:
        for overrides in (
            {"dirt_strength": 2.0, "dirt_shadow": 1.0, "dirt_light": 0.0},
            {"dirt_strength": 2.0, "dirt_light": 1.0, "dirt_shadow": 0.0},
        ):
            theme.set(dataclasses.replace(snap, **overrides))
            img = QImage(220, 220, QImage.Format_ARGB32_Premultiplied)
            img.fill(0)
            cloud_paint._membrane_bake(img, QPointF(110.0, 110.0), RR, 2, 1, tint)
            buf = np.frombuffer(img.constBits(), np.uint8,
                                count=img.sizeInBytes()).reshape(220, 220, 4)
            assert (buf[..., :3] <= buf[..., 3:4]).all(), \
                f"invalid premultiplied pixel (RGB > A) under {overrides}"
    finally:
        theme.set(snap)
