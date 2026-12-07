"""Instanced GPU drawing of every circle in the folder clouds.

Each folder cloud is uploaded once as a buffer of circles in its own local
world units (the pre-rendered scene); a frame only sets the camera (screen
offset and scale), the time and the opacity per cloud and issues one draw
call. Wobble, nucleus drift and the dust swirl run in the vertex shader; the
fragment shader draws the membrane, cell, nucleus, disc and dust looks per
pixel, so every zoom level is sharp.

Instance layout (12 float32 per circle):
    x, y, r, kind        centre and radius (world units of the batch), kind below
    red, green, blue, a  base colour 0..1 and opacity
    glow, phase, u, ang  hover highlight 0..1, motion phase, speck polar position
"""
from __future__ import annotations

import math
import sys

import numpy as np
from PySide6.QtGui import QOpenGLContext
from PySide6.QtOpenGL import (QOpenGLBuffer, QOpenGLFramebufferObject, QOpenGLShader,
                              QOpenGLShaderProgram, QOpenGLTexture, QOpenGLVertexArrayObject)

from duplitree.ui import theme

# Kinds. FILE picks pixel, disc or cell by its screen radius; NUCLEUS belongs to the FILE
# row before it and shows only on cells; SPECK is one pixel of the dust swirl around (x, y, r);
# RING is a thin circle outline (the subfolder rim, tinted by the group's name colour).
MEMBRANE, FILE, NUCLEUS, DISC, DUST, GONE, SPECK, RING = 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0
FLOATS = 12

# Folder-membrane alpha curve, one source of truth for the fragment shader and
# the software renderer (cloud_paint): the airy interior ramps INNER[0] ->
# INNER[1] out to the outer band, which then rises (smoothstep) over the last
# 10 % of the radius to a slim rim; the rim ring keeps the edge legible
# on dark and light themes.
MEMBRANE_INNER = (13.0, 25.0)
MEMBRANE_RIM = 80.0
MEMBRANE_FALL_START = 0.90
MEMBRANE_PEN = 110.0

# Baked membrane dirt atlas (assets/dirt_atlas.png): 6 columns = size buckets
# (world radius 40/80/160/320/640/1280, bucket = clamp(round(log2(world_r /
# 40)), 0, 5)), 2 rows = variant; R = light li, G = shadow sh; image row 0 is
# the TOP of the ball.  The membrane shader samples exactly one tile per
# bubble (the tile is picked by the bubble's unscaled world radius, so zoom
# never swaps tiles); the raster path loads the same file once per process.
DIRT_COLS = 6                # atlas columns = bucket count
DIRT_ROWS = 2                # atlas rows = variant count
DIRT_BUCKET_BASE = 40.0      # world radius of bucket 0


def dirt_bucket(world_r: float) -> int:
    """The atlas column of a bubble's unscaled world radius: the shader's
    clamp(round(log2(world_r / 40)), 0, 5) with rounding half away from zero."""
    if world_r <= 0.0:
        return 0
    return max(0, min(DIRT_COLS - 1, math.floor(math.log2(world_r / DIRT_BUCKET_BASE) + 0.5)))


_atlas: np.ndarray | None = None


def dirt_atlas_image() -> "QImage":
    """The dirt atlas as an RGBA8 image for the GPU upload; a missing or
    broken file is a hard error."""
    from importlib import resources

    from PySide6.QtGui import QImage
    data = (resources.files("duplitree") / "assets" / "dirt_atlas.png").read_bytes()
    img = QImage()
    if not img.loadFromData(data, "PNG"):
        raise RuntimeError("cannot decode duplitree/assets/dirt_atlas.png")
    return img.convertToFormat(QImage.Format_RGBA8888)


def dirt_atlas() -> np.ndarray:
    """The dirt atlas as a (768, 2304, 4) uint8 array [R = light, G = shadow,
    0, 255], loaded once per process for the raster membrane sprites."""
    global _atlas
    if _atlas is None:
        img = dirt_atlas_image()
        _atlas = np.frombuffer(img.constBits(), dtype=np.uint8,
                               count=img.sizeInBytes()).reshape(img.height(), img.width(), 4).copy()
    return _atlas


# Mono 8x8 Bayer ordered-dither brightness levels (1..8; 0 = none).
# One source of truth injected into GLSL (@MONO_COV1@..@MONO_COV8@) and used by
# the raster 8x8 tile brushes (mono_tile).  Geometric dot counts out of 64.
MONO_COVERAGE = (0, 2, 4, 7, 11, 16, 22, 30, 40)
MONO_DOT_ALPHA = 0.9
# Mono file-cell contour dash patterns in screen pixels (on, off): dotted for
# levels 1..3, dashed for levels 4..6; levels 7..8 and 0 draw a full solid rim.
MONO_CONTOUR_DOT = (1.5, 2.5)
MONO_CONTOUR_DASH = (6.0, 4.0)


def bayer8(x: int, y: int) -> int:
    """Canonical 8x8 Bayer ordered-dither threshold in 0..63 for integer screen
    coordinates (x, y) with top-left origin (periodic mod 8)."""
    bx = x & 7
    by = y & 7
    v = bx ^ by
    return (((v & 1) << 5) | ((by & 1) << 4)
            | ((v & 2) << 2) | ((by & 2) << 1)
            | ((v & 4) >> 1) | ((by & 4) >> 2))


_mono_tile_cache: dict[tuple[int, int], "QImage"] = {}


def mono_tile(level: int) -> "QImage":
    """Precomputed 8x8 screen-space Bayer tile for mono level 1..8
    (Format_ARGB32_Premultiplied): lit pixels hold ``mono_dot`` at
    ``MONO_DOT_ALPHA``, unlit pixels stay transparent."""
    from PySide6.QtGui import QColor, QImage

    lv = max(0, min(len(MONO_COVERAGE) - 1, int(level)))
    dot = theme.color("mono_dot")
    key = (lv, dot.rgba())
    img = _mono_tile_cache.get(key)
    if img is not None:
        return img
    img = QImage(8, 8, QImage.Format_ARGB32_Premultiplied)
    img.fill(0)
    cov = MONO_COVERAGE[lv]
    if cov > 0:
        col = QColor(dot.red(), dot.green(), dot.blue(), round(255 * MONO_DOT_ALPHA))
        for y in range(8):
            for x in range(8):
                if bayer8(x, y) < cov:
                    img.setPixelColor(x, y, col)
    _mono_tile_cache[key] = img
    return img


def mono_contour_pen(level: int, alpha: float = 0.85) -> "QPen":
    """1 px mono file-cell contour pen: dotted (L1-3), dashed (L4-6), full
    (L7-8 and none), sharing MONO_CONTOUR_DOT / MONO_CONTOUR_DASH with GLSL."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QPen

    rim = QColor(theme.color("mono_rim"))
    rim.setAlphaF(alpha)
    pen = QPen(rim, 1.0)
    pen.setCapStyle(Qt.FlatCap)
    lv = int(level)
    if 1 <= lv <= 3:
        pen.setDashPattern(list(MONO_CONTOUR_DOT))
    elif 4 <= lv <= 6:
        pen.setDashPattern(list(MONO_CONTOUR_DASH))
    return pen


def membrane_seed(path: str) -> float:
    """Stable per-bubble seed in [0, 1): the bubble's path hashed, so the same
    folder keeps the same dirt variant across frames, reloads and zooms
    (crc32, not the process-randomized built-in hash).  The seed's half picks
    the atlas variant row."""
    import zlib

    return zlib.crc32(path.encode("utf-8")) / 4294967296.0


_SHAPE_GLSL = """
// ---- cell shapes (the look tables below are injected into both GL stages) --
// Radial distance from a stadium's centre (segment half-length a, half-width
// w) along a ray at angle alpha to the stadium axis.
float stadiumR(float alpha, float a, float w) {
    float c = abs(cos(alpha)), s = abs(sin(alpha));
    if (s < 1e-12) return a + w;
    if (w * c <= a * s) return w / s;
    return a * c + sqrt(max(0.0, w * w - a * a * s * s));
}

// Quadratic smooth maximum: crossed chromosome arms meet with a soft waist.
float smax(float a, float b, float k) {
    float h = max(k - abs(a - b), 0.0) / k;
    return max(a, b) + h * h * k * 0.25;
}

// The unit contour of a shape at polar angle `ang` (the orient is subtracted
// by the caller, the phases are 0); the amoeba drifts with the scene time.
float shape_r(float shape, float ang) {
    float flow = 6.28318530718 * 0.1 * t * motion;   // pseudopod phase drift, 0.1 Hz
    if (shape > 4.5) {                      // amoeba: 3-lobe pseudopods
        float amp = @AMOEBA_AMP@;
        return 1.0 + amp * (0.62 * cos(3.0 * ang - flow)
                          + 0.22 * cos(2.0 * ang + flow)
                          + 0.16 * cos(4.0 * ang + 0.6 * flow));
    }
    if (shape > 3.5) {                      // ellipse
        float ea = @ELLIPSE_EA@, eb = @ELLIPSE_EB@;
        return 1.0 / sqrt(eb * eb * cos(ang) * cos(ang) + ea * ea * sin(ang) * sin(ang));
    }
    if (shape > 2.5) {                      // capsule
        return stadiumR(ang, @CAPSULE_A@, 1.0);
    }
    if (shape > 1.5) {                      // chromosome: two crossed rods
        float ch = @CHROMO_HALF@;
        return smax(stadiumR(ang - ch, 0.75, 0.25), stadiumR(ang + ch, 0.75, 0.25), 0.08);
    }
    if (shape > 0.5) {                      // bean: the dent faces the twin
        float d = atan(sin(ang), cos(ang));
        float kidney = 1.0 - 0.35 * @BEAN_DEPTH@ * cos(2.0 * d);
        float dent = 1.0 - min(0.68, @BEAN_DEPTH@ * 1.45) * exp(-(d * d) / (2.0 * 0.40 * 0.40));
        return max(0.15, kidney * dent);
    }
    return 1.0;                             // circle
}

// The area normaliser and the conservative circumradius of a shape (the
// gpu.SHAPE_NORM / gpu.SHAPE_CIRC tables, injected at import).
float shape_norm(float shape) {
    if (shape > 4.5) return @SHAPE_NORM5@;
    if (shape > 3.5) return @SHAPE_NORM4@;
    if (shape > 2.5) return @SHAPE_NORM3@;
    if (shape > 1.5) return @SHAPE_NORM2@;
    if (shape > 0.5) return @SHAPE_NORM1@;
    return @SHAPE_NORM0@;
}

float shape_circ(float shape) {
    if (shape > 4.5) return @SHAPE_CIRC5@;
    if (shape > 3.5) return @SHAPE_CIRC4@;
    if (shape > 2.5) return @SHAPE_CIRC3@;
    if (shape > 1.5) return @SHAPE_CIRC2@;
    if (shape > 0.5) return @SHAPE_CIRC1@;
    return @SHAPE_CIRC0@;
}
"""


# --------------------------------------------------------------------------- #
# Cell shapes by file type (the shape vocabulary of tmp/look/cells.html).    #
# Every shape carries the area of the circle of radius Dot.r (area-true      #
# sizes stay): SHAPE_NORM is the area normaliser over the SHAPE_SEG-gon,     #
# SHAPE_CIRC the circumradius / r the loader packs with (imperfection         #
# margin included, so nothing overlaps at any orientation or phase).  The    #
# tables are plain dicts: the status shapes (bean, chromosome) rescale the   #
# bean entry in place later.                                                  #
# --------------------------------------------------------------------------- #
CIRCLE, BEAN, CHROMO, CAPSULE, ELLIPSE, AMOEBA = 0, 1, 2, 3, 4, 5
SHAPE_SEG = 128            # polygon samples of every unit contour
BEAN_DEPTH = 0.20          # bean: dent depth
ELLIPSE_ASPECT = 1.35      # ellipse: long / short axis
CHROMO_ANGLE = 44.0        # chromosome: arm crossing angle in degrees
CAPSULE_ASPECT = 1.6       # capsule: long / short axis
AMOEBA_AMP = 0.22          # amoeba: pseudopod amplitude (k = 3 dominant, 2 and 4 soft)
IMPERF = 0.02              # soft imperfection: radial harmonics k = 2 (0.6), k = 3 (0.4)

#: The polygon's area factor: sum(f_i * f_i+1) * POLY_S over SHAPE_SEG samples.
POLY_S = 0.5 * math.sin(2.0 * math.pi / SHAPE_SEG)
#: Conservative circumradius factor (the preview's POLY_CIRC_NORM): the
#: 128-gon's area underestimates the true area, so the area normaliser lifts
#: the vertices a hair; this keeps the packing radius above every orientation.
POLY_CIRC_NORM = math.sqrt(math.pi / (SHAPE_SEG * POLY_S))


def _stadium_r(alpha, a, w):
    """Radial distance from a stadium's centre (segment half-length ``a``,
    half-width ``w``) along a ray at angle ``alpha`` to the stadium axis
    (port of the preview's ``stadiumR``)."""
    c = np.abs(np.cos(alpha))
    s = np.abs(np.sin(alpha))
    side = w / np.maximum(s, 1e-12)
    cap = a * c + np.sqrt(np.maximum(0.0, w * w - a * a * s * s))
    return np.where(s < 1e-12, a + w, np.where(w * c <= a * s, side, cap))


def _smax(a, b, k):
    """Quadratic smooth maximum: crossed chromosome arms meet with a soft
    waist instead of sharp cusps (port of the preview's ``smax``)."""
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.maximum(a, b) + h * h * k * 0.25


def shape_unit(shape, th):
    """The dimensionless unit contour of ``shape`` at polar angle(s) ``th``
    (orient 0, phases 0, flow 0): the port of the preview's ``evalShapeUnit``.
    After the SHAPE_NORM scaling every contour carries the area of the unit
    circle."""
    if shape == BEAN:
        d = np.arctan2(np.sin(th), np.cos(th))          # wrap to [-pi, pi)
        kidney = 1.0 - 0.35 * BEAN_DEPTH * np.cos(2.0 * d)
        dent = 1.0 - min(0.68, BEAN_DEPTH * 1.45) * np.exp(-(d * d) / (2.0 * 0.40 * 0.40))
        return np.maximum(0.15, kidney * dent)
    if shape == CHROMO:
        c_half = math.radians(CHROMO_ANGLE) / 2.0
        return _smax(_stadium_r(th - c_half, 0.75, 0.25),
                     _stadium_r(th + c_half, 0.75, 0.25), 0.08)
    if shape == CAPSULE:
        return _stadium_r(th, max(1.001, CAPSULE_ASPECT) - 1.0, 1.0)
    if shape == ELLIPSE:
        ea = math.sqrt(ELLIPSE_ASPECT)
        eb = 1.0 / ea
        return 1.0 / np.hypot(eb * np.cos(th), ea * np.sin(th))
    if shape == AMOEBA:
        amp = min(0.45, AMOEBA_AMP)
        return 1.0 + amp * (0.62 * np.cos(3.0 * th) + 0.22 * np.cos(2.0 * th)
                            + 0.16 * np.cos(4.0 * th))
    return np.ones_like(np.asarray(th, dtype=np.float64))


def _shape_tables() -> tuple[dict[int, float], dict[int, float]]:
    """SHAPE_NORM (area normaliser: ``sqrt(pi / polygon area)`` over SHAPE_SEG
    samples, as ``computeCellRadii``) and SHAPE_CIRC (circumradius / r, as the
    preview's ``circumradius`` with the ``(1 + imperf)`` margin; the amoeba
    uses its ``(1 + amp) / (1 - amp)`` bound)."""
    th = np.arange(SHAPE_SEG) * (2.0 * math.pi / SHAPE_SEG)
    norms: dict[int, float] = {}
    circs: dict[int, float] = {}
    for shape in (CIRCLE, BEAN, CHROMO, CAPSULE, ELLIPSE, AMOEBA):
        f = np.maximum(0.15, shape_unit(shape, th))
        area = float(np.sum(f * np.roll(f, -1))) * POLY_S
        norm = math.sqrt(math.pi / area)
        norms[shape] = norm
        if shape == AMOEBA:
            amp = min(0.45, AMOEBA_AMP)
            ratio = (1.0 + amp) / (1.0 - amp)
        else:
            ratio = float(f.max()) * norm
        circs[shape] = ratio * (1.0 + IMPERF) * POLY_CIRC_NORM
    return norms, circs


SHAPE_NORM, SHAPE_CIRC = _shape_tables()

# Bean fit (120c): the bean is the one shape that is only known after
# fingerprinting, so it was packed as the circle it grew from and can never
# re-pack.  Scale the bean so its circumradius never exceeds a circle's
# packing radius - the drawn bean then stays inside the space its circle was
# packed with.  The bean keeps its shape and loses only a little area (the
# fit factor squared of the area-true contour): the price of never re-packing.
_BEAN_FIT = min(1.0, SHAPE_CIRC[CIRCLE] / SHAPE_CIRC[BEAN])
SHAPE_NORM[BEAN] *= _BEAN_FIT
SHAPE_CIRC[BEAN] *= _BEAN_FIT

_VERT = """
#version 330
layout(location = 0) in vec2 corner;
layout(location = 1) in vec4 i0;
layout(location = 2) in vec4 i1;
layout(location = 3) in vec4 i2;
uniform vec2 viewport;
uniform vec2 offset;
uniform float scale;
uniform float alpha;
uniform float t;
uniform float motion;
uniform float cellBrightness;
uniform float cellSaturation;
uniform float mono;
out vec2 p;
flat out float r;
flat out float world_r;
flat out float kind;
flat out vec4 base;
flat out vec3 c_hi;
flat out vec3 c_mid;
flat out vec3 c_rim;
flat out float glow;
flat out vec2 centre;
flat out vec3 deform;
flat out float shape;
flat out float orient;
flat out float row_phase;

// QColor::lighter(f): value * f / 100 in HSV; past full value the saturation drops instead.
vec3 lighter(vec3 c, float f) {
    float v = max(c.r, max(c.g, c.b));
    float mn = min(c.r, min(c.g, c.b));
    float s = v > 0.0 ? (v - mn) / v : 0.0;
    vec3 hue = v > mn ? (c - mn) / (v - mn) : vec3(0.0);
    float nv = v * f / 100.0;
    if (nv > 1.0) { s = max(0.0, s - (nv - 1.0)); nv = 1.0; }
    return nv * (1.0 - s + s * hue);
}

vec2 wobble(float rr, float ph) {
    float amp = min(1.8, 0.05 * rr) * motion;
    return amp * vec2(sin(t * 0.9 + ph), cos(t * 0.7 + ph * 1.3));
}
""" + _SHAPE_GLSL + """

void main() {
    vec2 c = offset + i0.xy * scale;
    float rr = i0.z * scale;
    float ph = i2.y;
    kind = i0.w;
    shape = -1.0;
    orient = 0.0;
    row_phase = 0.0;
    base = vec4(i1.rgb, i1.a * alpha);
    c_hi = i1.rgb;
    c_mid = i1.rgb;
    c_rim = i1.rgb;
    glow = i2.x;
    // Membrane rows carry the bubble's unscaled WORLD radius in the glow slot
    // (the membrane shader never reads glow), so the dirt tile never swaps
    // with zoom; every other kind draws with its instance radius.
    world_r = max((kind < 0.5 && glow > 0.0) ? glow : i0.z, 1e-3);
    deform = (kind < 0.5) ? vec3(i2.z, i2.y, i2.w) : vec3(0.0);
    r = rr;
    if (kind > 0.5 && kind < 6.5) {
        c += wobble(rr, ph);
    }
    if (kind > 5.5 && kind < 6.5) {         // speck: polar position inside the dust circle
        if (rr < 2.0) { base.a = 0.0; }
        float spin = 0.25 * t * motion;
        float an = i2.w + spin * (1.4 - i2.z);
        c = floor(c) + 0.5 + rr * i2.z * vec2(cos(an), sin(an));
        c = floor(c) + 0.5;
        // column 8 carries the speck's size scale (1.0 for legacy rows), so larger
        // soft grains stay softly bounded instead of growing without a cap
        float sz = (i2.x > 0.01) ? i2.x : 1.0;
        float base_r = min(2.4, 1.35 * rr * (1.0 - i2.z));
        float cap = min(4.6, max(2.2, 0.42 * rr));
        r = clamp(base_r * sz, 0.75, cap);
        base.a *= min(1.0, rr / 5.0) * (1.0 - 0.18 * motion * (1.0 + sin(1.7 * t + an)));
    } else if (kind > 0.5 && kind < 1.5) {  // file: pixel, small disc or cell
        if (rr < 0.8) {
            c = floor(c) + 0.5;
            r = 0.56;
            kind = 3.0;
        } else if (rr < 4.0) {
            if (mono < 0.5) {
                base.a *= min(1.0, 170.0 / 255.0 * (1.0 + 0.6 * glow));
            }
            kind = 3.0;
        } else {
            // Jellyfish cell: the theme look scales the base colour (grey/colour
            // saturation mix, then brightness, clamped) before the lighter ramp.
            // Columns 10/11 carry the shape id and its orientation; the row
            // phase feeds the soft imperfection of the outline.
            shape = i2.z;
            orient = i2.w;
            row_phase = ph;
            if (mono < 0.5) {
                vec3 cb = clamp(mix(vec3(dot(i1.rgb, vec3(0.299, 0.587, 0.114))), i1.rgb,
                                    cellSaturation) * cellBrightness, 0.0, 1.0);
                base.rgb = cb;
                c_hi = lighter(cb, 130.0);
                c_mid = lighter(cb, 115.0);
                c_rim = lighter(cb, 145.0);
            }
            // mono: base.rgb keeps the row's red column (the Bayer level 0..8);
            // the fragment stage paints the mono look from its own uniforms.
        }
    } else if (kind > 1.5 && kind < 2.5) {  // nucleus of the cell of radius rr
        if (mono > 0.5 || rr < 4.0) { base.a = 0.0; }
        c += 0.18 * rr * motion * vec2(cos(t * 0.5 + ph), sin(t * 0.4 + ph * 1.7));
        r = 0.38 * rr;
        c_hi = lighter(i1.rgb, 160.0);
    } else if (kind > 3.5 && kind < 4.5) {
        r = max(rr, 1.0);
        shape = i2.z;                       // the dust row carries AMOEBA
        row_phase = ph;
    }
    if (base.a <= 0.0 || r < 0.05) {
        gl_Position = vec4(2.0, 2.0, 0.0, 1.0);     // off screen: nothing to draw
        p = vec2(0.0);
        return;
    }
    // The quad pad covers the outline: a shaped cell or dust puff reaches
    // r * shape_circ(shape) at its widest, the deformed membrane r * (1 + amp).
    float pad = (kind > 5.5 && kind < 6.5) ? 0.75
              : ((kind > 0.5 && kind < 1.5) || (kind > 3.5 && kind < 4.5))
                  ? (2.0 + r * max(0.0, shape_circ(shape) - 1.0))
              : (kind < 0.5) ? (2.0 + r * i2.z * 1.25)
              : 2.0;
    float ext = r + pad;
    if (c.x + ext < 0.0 || c.y + ext < 0.0 || c.x - ext > viewport.x || c.y - ext > viewport.y) {
        gl_Position = vec4(2.0, 2.0, 0.0, 1.0);     // off screen: skip fragment work
        p = vec2(0.0);
        return;
    }
    p = corner * ext;
    centre = c;
    vec2 pos = c + p;
    gl_Position = vec4(pos.x / viewport.x * 2.0 - 1.0, 1.0 - pos.y / viewport.y * 2.0, 0.0, 1.0);
}
"""

_FRAG = """
#version 330
in vec2 p;
flat in float r;
flat in float world_r;
flat in float kind;
flat in vec4 base;
flat in vec3 c_hi;
flat in vec3 c_mid;
flat in vec3 c_rim;
flat in float glow;
flat in vec2 centre;
flat in vec3 deform;
flat in float shape;
flat in float orient;
flat in float row_phase;
uniform float t;
uniform float motion;
uniform sampler2D dirtTex;
uniform float membTint;
uniform float membOpacity;
uniform float dirtStrength;
uniform float dirtLight;
uniform float dirtShadow;
uniform float cellOpacity;
uniform float cellGloss;
uniform float mono;
uniform float monoDirt;
uniform float fbHeight;
uniform vec3 monoFill;
uniform vec3 monoRim;
uniform vec3 monoDot;
uniform vec3 monoMemb;
out vec4 frag;

// src over dst, both premultiplied
vec4 over(vec4 dst, vec4 src) { return src + dst * (1.0 - src.a); }

vec4 premul(vec3 c, float a) { return vec4(c * a, a); }

float ring(float d, float radius, float width) {
    return clamp(width * 0.5 + 0.5 - abs(d - radius), 0.0, 1.0);
}

// ---- the mono look (uniform float mono; the mono* uniforms) ---------------
// Canonical 8x8 Bayer ordered-dither threshold in 0..63 for integer screen
// coordinates (top-left origin, matching the raster 8x8 tile brush).
int bayer8(int x, int y) {
    int bx = x & 7;
    int by = y & 7;
    int v = bx ^ by;
    return (((v & 1) << 5) | ((by & 1) << 4)
          | ((v & 2) << 2) | ((by & 2) << 1)
          | ((v & 4) >> 1) | ((by & 4) >> 2));
}

// Dots lit out of 64 per level (injected from gpu.MONO_COVERAGE).
int monoCoverage(int lv) {
    if (lv <= 0) return 0;
    if (lv == 1) return @MONO_COV1@;
    if (lv == 2) return @MONO_COV2@;
    if (lv == 3) return @MONO_COV3@;
    if (lv == 4) return @MONO_COV4@;
    if (lv == 5) return @MONO_COV5@;
    if (lv == 6) return @MONO_COV6@;
    if (lv == 7) return @MONO_COV7@;
    return @MONO_COV8@;
}

// Contour line style per level: dotted (1..3), dashed (4..6), full (7..8, 0).
float monoContourMask(int lv, float arc) {
    if (lv <= 0 || lv >= 7) return 1.0;
    if (lv <= 3) {
        float period = @MONO_DOT_ON@ + @MONO_DOT_OFF@;
        return mod(arc, period) < @MONO_DOT_ON@ ? 1.0 : 0.0;
    }
    float period = @MONO_DASH_ON@ + @MONO_DASH_OFF@;
    return mod(arc, period) < @MONO_DASH_ON@ ? 1.0 : 0.0;
}

// The mono file cell: opaque near-black fill inside the shape, crisp screen-
// space 8x8 Bayer dot mask when screen radius >= 6 px, and a 1 px contour
// (dotted/dashed/full by level) at the shape edge on top; no gloss, no glow.
vec4 monoCell(float reff, float d, float cover, float r, float level, float arc) {
    int lv = int(floor(level + 0.5));
    vec4 col = premul(monoFill, cover);
    if (r >= 6.0 && lv > 0 && cover > 0.0) {
        int bx = int(floor(gl_FragCoord.x));
        int by = int(floor(fbHeight - gl_FragCoord.y));
        if (bayer8(bx, by) < monoCoverage(lv)) {
            col = over(col, premul(monoDot, @MONO_DOT_ALPHA@ * cover));
        }
    }
    float rk = ring(d, reff, 1.0) * monoContourMask(lv, arc);
    if (rk > 0.0) {
        col = over(col, premul(monoRim, 0.85 * rk));
    }
    return col;
}
""" + _SHAPE_GLSL + """

void main() {
    float d2 = dot(p, p);
    // Shaped outlines: the vertex stage sets `shape` only for file cells
    // (rr >= 4, where kind stays FILE) and for the dust puff (AMOEBA); every
    // other kind keeps -1 and draws with its plain radius.  Check the
    // conservative discard bound first so corner fragments skip trig.
    float r_lim = (shape >= 0.0 ? r * shape_circ(shape) : r) + 1.5;
    if (deform.x <= 0.0001 && d2 > r_lim * r_lim) discard;
    float reff = r;
    float ang = 0.0;
    if (shape >= 0.0) {
        ang = atan(p.y, p.x);
        reff = r * shape_norm(shape) * shape_r(shape, ang - orient)
             * (1.0 + @IMPERF@ * (0.6 * cos(2.0 * ang + row_phase)
                                + 0.4 * cos(3.0 * ang + 1.7 * row_phase)));
    }
    float d = sqrt(d2);
    float cover = clamp(reff - d + 0.5, 0.0, 1.0);
    float u = d / max(reff, 1e-3);
    vec4 col = vec4(0.0);
    if (kind < 0.5) {
        if (deform.x > 0.0001) {
            float mang = atan(p.y, p.x);
            float tm = t * motion;
            float wave = 0.55 * sin(2.0 * mang + tm * 0.75 + deform.y)
                       + 0.30 * cos(3.0 * mang - tm * 0.55 + deform.y * 1.7)
                       + 0.15 * sin(4.0 * mang + tm * 0.42 + deform.z);
            reff = r * (1.0 + deform.x * wave);
        }
        float mcov = clamp(reff - d + 0.5, 0.0, 1.0);
        if (mono > 0.5) {
            // mono membrane: optional greyscale dirt map (monoDirt = 0: clean
            // transparent body) and a pure white 1 px full rim.
            if (monoDirt > 0.0) {
                float mu = d / max(reff, 1e-3);
                vec3 mb = vec3(dot(clamp(base.rgb * membTint, 0.0, 1.0),
                                   vec3(0.299, 0.587, 0.114)));
                float a = mix(@MEMB_INNER0@, @MEMB_INNER1@, clamp(mu / @MEMB_FALL@, 0.0, 1.0));
                a = mix(a, @MEMB_RIM@, smoothstep(@MEMB_FALL@, 1.0, mu)) * membOpacity;
                int bucket = int(clamp(round(log2(world_r / @DIRT_BASE@)), 0.0, 5.0));
                int variant = fract(deform.y) < 0.5 ? 0 : 1;
                vec2 uv = (clamp(p / max(reff, 1e-3), -1.0, 1.0) * 0.5 + 0.5 + vec2(float(bucket), float(variant)))
                          / vec2(@DIRT_COLS@, @DIRT_ROWS@);
                vec2 ls = texture(dirtTex, uv).rg * dirtStrength;
                a = a * (1.0 - dirtShadow * ls.y) + 300.0 * dirtLight * ls.x;
                vec3 c = mix(mb, vec3(0.8), clamp(dirtLight * ls.x, 0.0, 1.0));
                col = premul(c, clamp(a / 255.0, 0.0, 1.0) * mcov * 0.46 * monoDirt);
            }
            float rk = ring(d, reff, 1.0);
            if (rk > 0.0) {
                col = over(col, premul(monoRim, rk));
            }
        } else {
            float mu = d / max(reff, 1e-3);
            // folder membrane: the baked dirt atlas lights and shades the airy
            // interior.  The tile is picked by the bubble's unscaled world radius
            // (zoom never swaps tiles) and by the per-bubble seed's variant row;
            // image row 0 is the ball's top, so the light lands upper-left.
            vec3 mb = clamp(base.rgb * membTint, 0.0, 1.0);
            float a = mix(@MEMB_INNER0@, @MEMB_INNER1@, clamp(mu / @MEMB_FALL@, 0.0, 1.0));
            a = mix(a, @MEMB_RIM@, smoothstep(@MEMB_FALL@, 1.0, mu)) * membOpacity;
            int bucket = int(clamp(round(log2(world_r / @DIRT_BASE@)), 0.0, 5.0));
            int variant = fract(deform.y) < 0.5 ? 0 : 1;
            vec2 uv = (clamp(p / max(reff, 1e-3), -1.0, 1.0) * 0.5 + 0.5 + vec2(float(bucket), float(variant)))
                      / vec2(@DIRT_COLS@, @DIRT_ROWS@);
            vec2 ls = texture(dirtTex, uv).rg * dirtStrength;
            a = a * (1.0 - dirtShadow * ls.y) + 300.0 * dirtLight * ls.x;
            vec3 c = mix(mb, vec3(0.8), clamp(dirtLight * ls.x, 0.0, 1.0));
            col = premul(c, clamp(a / 255.0, 0.0, 1.0) * mcov);
            float rk = ring(d, reff, 1.2);
            if (rk > 0.0) {
                col = over(col, premul(mb, @MEMB_PEN@ / 255.0 * rk));
            }
        }
    } else if (kind < 1.5) {
        if (mono > 0.5) {
            // mono cell: opaque near-black body inside the shape, 8x8 Bayer
            // screen-space dot mask (level in base.r), and dotted/dashed/full
            // 1 px contour; no gloss, no glow.
            float arc = mod(ang - orient, 6.28318530718) * r * (shape >= 0.0 ? shape_norm(shape) : 1.0);
            col = monoCell(reff, d, cover, r, base.r, arc);
        } else {
            // jellyfish cell: tinted gradient body, rim pen, gloss; hover brightens it
            float boost = 1.0 + 0.35 * glow;
            vec3 c; float a;
            if (u < 0.55) {
                float k = u / 0.55;
                c = mix(c_hi, base.rgb, k);
                a = mix(18.0, 34.0, k);
            } else if (u < 0.88) {
                c = base.rgb;
                a = mix(34.0, 85.0, (u - 0.55) / 0.33);
            } else if (u < 0.97) {
                float k = (u - 0.88) / 0.09;
                c = mix(base.rgb, c_mid, k);
                a = mix(85.0, 170.0, k);
            } else {
                float k = clamp((u - 0.97) / 0.03, 0.0, 1.0);
                c = mix(c_mid, c_rim, k);
                a = mix(170.0, 60.0, k);
            }
            col = premul(c, min(1.0, a * boost * cellOpacity / 255.0) * cover);
            if (abs(d - reff) < 1.5) {
                vec4 pen_rest = premul(c_rim, min(1.0, 120.0 * cellOpacity / 255.0) * ring(d, reff, 0.8));
                vec4 pen_hot = premul(vec3(1.0), 200.0 / 255.0 * ring(d, reff, 1.5));
                col = over(col, mix(pen_rest, pen_hot, glow));
            }
            if (r >= 12.0 && p.x < 0.0 && p.y < 0.0) {
                vec2 g = p - vec2(-0.38, -0.42) * r;
                float gl = max(0.0, 1.0 - length(g) / (0.32 * r));
                if (gl > 0.0) {
                    col = over(col, premul(vec3(1.0), min(1.0, 70.0 * cellGloss / 255.0 * gl * boost) * cover));
                }
            }
        }
    } else if (kind < 2.5) {
        if (mono > 0.5) {
            col = vec4(0.0);        // no nucleus glow in the mono look
        } else {
            float a = max(0.0, 1.0 - u) * 90.0 / 255.0 * (1.0 + 0.35 * glow);
            col = premul(c_hi, min(1.0, a));
        }
    } else if (kind < 3.5) {
        // disc kind: in mono a plain membrane-grey disc (the tiny cells that
        // cannot carry an outline), otherwise the untouched base colour
        col = premul(mono > 0.5 ? monoMemb : base.rgb, cover);
    } else if (kind < 4.5) {
        // dust: faint grey fill and a dotted rim (1 on, 2 off, like Qt::DotLine);
        // the dust puff is an amoeba, so the rim follows its contour.  Shared by
        // colour and mono alike (already greyscale; specks draw on top).
        col = premul(vec3(120.0 / 255.0), 40.0 / 255.0 * cover);
        if (abs(d - reff) < 1.2) {
            float arc = (atan(p.y, p.x) + 3.14159265) * reff;
            float dot_on = step(fract(arc / 3.0), 1.0 / 3.0 + 0.05);
            vec3 pen = mix(vec3(106.0 / 255.0), vec3(200.0 / 255.0), glow);
            col = over(col, premul(pen, dot_on * ring(d, reff, 1.0)));
        }
    } else if (kind < 5.5) {
        // removed file: dashed outline only
        if (abs(d - r) < 1.2) {
            float arc = (atan(p.y, p.x) + 3.14159265) * r;
            float dash_on = step(fract(arc / 6.0), 4.0 / 6.0);
            col = premul(vec3(200.0 / 255.0), 150.0 / 255.0 * dash_on * ring(d, r, 1.0));
        }
    } else if (kind < 6.5) {
        // soft gaussian core fading to a hard edge: no hard disc rim (1.0);
        // in mono, desaturated to greyscale luma with no colour tint.
        float soft = exp(-3.4 * u * u) * (1.0 - smoothstep(0.65, 1.0, u));
        vec3 sp = mono > 0.5 ? vec3(dot(base.rgb, vec3(0.299, 0.587, 0.114))) : base.rgb;
        col = premul(sp, soft * min(r, 1.0));
    } else if (kind < 7.5) {
        // subfolder rim: the group's name hue as a thin ring over the neutral membrane
        // (same band as the membrane rim, the row carries the low alpha);
        // mono keeps the ring (it marks the group) in the rim colour
        col = premul(mono > 0.5 ? monoRim : base.rgb, ring(d, r, 1.2));
    } else {
        // kind beyond RING is undefined: draw nothing
        col = vec4(0.0);
    }
    frag = col * base.a;
}
"""


def _glsl_num(v: float) -> str:
    """A GLSL float literal (13.0 -> "13.0", 0.85 -> "0.85")."""
    s = f"{v:g}"
    return s + ".0" if "." not in s and "e" not in s and "E" not in s else s


# Every @placeholder@ of both GL stages, replaced at import: the membrane and
# dirt constants, the shape look values and the SHAPE_NORM / SHAPE_CIRC tables.
_SUBS = (
    ("@MEMB_INNER0@", _glsl_num(MEMBRANE_INNER[0])),
    ("@MEMB_INNER1@", _glsl_num(MEMBRANE_INNER[1])),
    ("@MEMB_FALL@", _glsl_num(MEMBRANE_FALL_START)),
    ("@MEMB_RIM@", _glsl_num(MEMBRANE_RIM)),
    ("@MEMB_PEN@", _glsl_num(MEMBRANE_PEN)),
    ("@DIRT_BASE@", _glsl_num(DIRT_BUCKET_BASE)),
    ("@DIRT_COLS@", _glsl_num(float(DIRT_COLS))),
    ("@DIRT_ROWS@", _glsl_num(float(DIRT_ROWS))),
    ("@BEAN_DEPTH@", _glsl_num(BEAN_DEPTH)),
    ("@CHROMO_HALF@", _glsl_num(math.radians(CHROMO_ANGLE) / 2.0)),
    ("@CAPSULE_A@", _glsl_num(max(1.001, CAPSULE_ASPECT) - 1.0)),
    ("@ELLIPSE_EA@", _glsl_num(math.sqrt(ELLIPSE_ASPECT))),
    ("@ELLIPSE_EB@", _glsl_num(1.0 / math.sqrt(ELLIPSE_ASPECT))),
    ("@AMOEBA_AMP@", _glsl_num(min(0.45, AMOEBA_AMP))),
    ("@IMPERF@", _glsl_num(IMPERF)),
    *((f"@SHAPE_NORM{i}@", _glsl_num(SHAPE_NORM[i])) for i in range(6)),
    *((f"@SHAPE_CIRC{i}@", _glsl_num(SHAPE_CIRC[i])) for i in range(6)),
    *((f"@MONO_COV{i}@", str(MONO_COVERAGE[i])) for i in range(1, 9)),
    ("@MONO_DOT_ALPHA@", _glsl_num(MONO_DOT_ALPHA)),
    ("@MONO_DOT_ON@", _glsl_num(MONO_CONTOUR_DOT[0])),
    ("@MONO_DOT_OFF@", _glsl_num(MONO_CONTOUR_DOT[1])),
    ("@MONO_DASH_ON@", _glsl_num(MONO_CONTOUR_DASH[0])),
    ("@MONO_DASH_OFF@", _glsl_num(MONO_CONTOUR_DASH[1])),
)


def _substituted(src: str) -> str:
    for placeholder, value in _SUBS:
        src = src.replace(placeholder, value)
    return src


_VERT = _substituted(_VERT)
_FRAG = _substituted(_FRAG)

_GL_FLOAT, _GL_BLEND, _GL_DEPTH, _GL_SCISSOR, _GL_STRIP = 0x1406, 0x0BE2, 0x0B71, 0x0C11, 0x0005


class _Slot:
    """One instance buffer with its vertex array."""

    def __init__(self, renderer: "CircleRenderer") -> None:
        self.vao = QOpenGLVertexArrayObject()
        self.vao.create()
        self.vao.bind()
        renderer.quad.bind()
        prog = renderer.prog
        prog.enableAttributeArray(0)
        prog.setAttributeBuffer(0, _GL_FLOAT, 0, 2, 8)
        self.buf = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
        self.buf.setUsagePattern(QOpenGLBuffer.DynamicDraw)
        self.buf.create()
        self.buf.bind()
        self.capacity = 0
        self.n = 0
        for loc in (1, 2, 3):
            prog.enableAttributeArray(loc)
            prog.setAttributeBuffer(loc, _GL_FLOAT, (loc - 1) * 16, 4, FLOATS * 4)
            renderer.gl.glVertexAttribDivisor(loc, 1)
        self.vao.release()
        self.buf.release()

    def upload(self, data: np.ndarray) -> None:
        raw = np.ascontiguousarray(data, dtype=np.float32).tobytes()
        self.buf.bind()
        if len(raw) > self.capacity:
            self.capacity = max(len(raw), 2 * self.capacity, 4096)
            self.buf.allocate(self.capacity)
        if raw:
            self.buf.write(0, raw, len(raw))
        self.buf.release()
        self.n = len(data)

    def destroy(self) -> None:
        self.buf.destroy()
        self.vao.destroy()


def shader_sources(ctx: QOpenGLContext) -> tuple[str, str]:
    """The vertex and fragment source to compile for the platform's GL.

    macOS offers at most OpenGL 4.1 core: the context asks for 4.1 (see
    ``CloudView``) and the source is compiled as 410 there.  The 330 text
    is valid 410 GLSL (no feature newer than 4.1 is used: no SSBOs, no
    compute, no ``layout(binding=)``), so only the version line differs.
    A sub-3.3 context (software OpenGL 3.0, e.g. Mesa llvmpipe) gets the
    GLSL 1.30 variant with the explicit attribute location extension.
    """
    vert, frag = _VERT, _FRAG
    if sys.platform == "darwin":
        vert, frag = (src.replace("#version 330\n", "#version 410\n")
                      for src in (vert, frag))
    if ctx.format().version() < (3, 3):
        head = "#version 130\n#extension GL_ARB_explicit_attrib_location : require\n"
        vert, frag = (src.replace("#version 330\n", head) for src in (vert, frag))
    return vert, frag


class CircleRenderer:
    """Draws instanced circles in the current OpenGL context."""

    def __init__(self) -> None:
        ctx = QOpenGLContext.currentContext()
        self.gl = ctx.extraFunctions()
        # A 3.0 driver compiles the shaders but may still be missing the instanced
        # drawing entry points (glVertexAttribDivisor, glDrawArraysInstanced are
        # separate capabilities).  Reject such contexts here, so the view falls back
        # to QPainter before the first frame instead of failing mid-paint.
        if ctx.format().version() < (3, 3):
            ext = self.gl.glGetString(0x1F03)          # GL_EXTENSIONS
            exts = (ext if isinstance(ext, str) else (ext or b"").decode()).split()
            if ("GL_ARB_instanced_arrays" not in exts
                    or "GL_ARB_draw_instanced" not in exts):
                raise RuntimeError(
                    "no instanced drawing (need GL 3.3, or GL_ARB_instanced_arrays + "
                    "GL_ARB_draw_instanced)")
        vert, frag = shader_sources(ctx)
        self.prog = QOpenGLShaderProgram()
        ok = (self.prog.addShaderFromSourceCode(QOpenGLShader.Vertex, vert)
              and self.prog.addShaderFromSourceCode(QOpenGLShader.Fragment, frag)
              and self.prog.link())
        if not ok:
            raise RuntimeError("circle shader: " + self.prog.log())
        self.prog.bind()
        self.prog.setUniformValue1i(self.prog.uniformLocation("dirtTex"), 0)   # texture unit 0
        # The dirt atlas: uploaded once at init.  Linear filtering keeps the
        # tiles soft at any zoom; clamp-to-edge matters only at the atlas
        # border - each bubble samples exactly one tile.
        self.dirt = QOpenGLTexture(dirt_atlas_image(), QOpenGLTexture.DontGenerateMipMaps)
        self.dirt.setMinMagFilters(QOpenGLTexture.Linear, QOpenGLTexture.Linear)
        self.dirt.setWrapMode(QOpenGLTexture.ClampToEdge)
        self.quad = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
        self.quad.create()
        self.quad.bind()
        corners = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype=np.float32)
        self.quad.allocate(corners.tobytes(), corners.nbytes)
        self.quad.release()
        self.slots: dict = {}
        self.loc = {n: self.prog.uniformLocation(n) for n in
                    ("viewport", "offset", "scale", "alpha", "t", "motion",
                     "cellBrightness", "cellSaturation",
                     "membTint", "membOpacity", "dirtStrength", "dirtLight", "dirtShadow",
                     "cellOpacity", "cellGloss",
                     "mono", "monoDirt", "fbHeight",
                     "monoFill", "monoRim", "monoDot", "monoMemb")}
        renderer = self.gl.glGetString(0x1F01)  # GL_RENDERER
        renderer_name = (renderer if isinstance(renderer, str) else (renderer or b"").decode(errors="ignore")).lower()
        self._software = any(tok in renderer_name for tok in ("llvmpipe", "softpipe", "swrast", "software", "gdi"))
        self._warmed = False
        self._bg_fbo: QOpenGLFramebufferObject | None = None
        self._bg_key = None
        self.prog.release()

    def blit_backdrop(self, dst_fbo: int, pw: int, ph: int, key, bg_rgb: tuple[float, float, float],
                      draw_fn) -> bool:
        """Cache and blit the backdrop pass via an FBO; returns True if rebuilt."""
        if pw <= 0 or ph <= 0:
            draw_fn()
            return True
        gl = self.gl
        if self._bg_fbo is None or self._bg_fbo.width() != pw or self._bg_fbo.height() != ph:
            self._bg_fbo = QOpenGLFramebufferObject(pw, ph)
            self._bg_key = None
        rebuilt = False
        if self._bg_key != key:
            self._bg_fbo.bind()
            gl.glViewport(0, 0, pw, ph)
            gl.glClearColor(bg_rgb[0], bg_rgb[1], bg_rgb[2], 1.0)
            gl.glClear(0x4000)                           # GL_COLOR_BUFFER_BIT
            draw_fn()
            gl.glBindFramebuffer(0x8D40, dst_fbo)        # GL_FRAMEBUFFER
            gl.glViewport(0, 0, pw, ph)
            self._bg_key = key
            rebuilt = True
        gl.glBindFramebuffer(0x8CA8, self._bg_fbo.handle())  # GL_READ_FRAMEBUFFER
        gl.glBindFramebuffer(0x8CA9, dst_fbo)                # GL_DRAW_FRAMEBUFFER
        gl.glBlitFramebuffer(0, 0, pw, ph, 0, 0, pw, ph, 0x4000, 0x2600)  # COLOR, NEAREST
        gl.glBindFramebuffer(0x8D40, dst_fbo)
        return rebuilt

    def upload(self, key, data: np.ndarray) -> None:
        """Store `data` (n x 12) under `key`; it stays on the GPU until replaced or dropped."""
        slot = self.slots.get(key)
        if slot is None:
            slot = self.slots[key] = _Slot(self)
        slot.upload(data)

    def keep_only(self, keys) -> None:
        for key in [k for k in self.slots if k not in keys]:
            self.slots.pop(key).destroy()

    def begin(self, width: float, height: float, t: float, motion: bool,
              mono: bool = False, fb_height: float | None = None) -> None:
        gl = self.gl
        self.prog.bind()
        self.prog.setUniformValue(self.loc["viewport"], float(width), float(height))
        self.prog.setUniformValue1f(self.loc["t"], float(t))
        self.prog.setUniformValue1f(self.loc["motion"], 1.0 if motion else 0.0)
        # The mono flag and the mono colours come from the view's look and the
        # active theme (vec3 uniforms; only the mono branches read them).
        th = theme.current()
        self.prog.setUniformValue1f(self.loc["mono"], 1.0 if mono else 0.0)
        self.prog.setUniformValue1f(self.loc["monoDirt"], float(th.mono_dirt))
        self.prog.setUniformValue1f(self.loc["fbHeight"],
                                    float(height if fb_height is None else fb_height))
        for loc_name, theme_name in (("monoFill", "mono_fill"), ("monoRim", "mono_rim"),
                                     ("monoDot", "mono_dot"), ("monoMemb", "mono_memb")):
            col = theme.color(theme_name)
            self.prog.setUniformValue(self.loc[loc_name], col.redF(), col.greenF(), col.blueF())
        # The membrane and cell look values come from the active theme (the
        # Settings Look sliders edit them), never baked into the shader source.
        self.prog.setUniformValue1f(self.loc["cellBrightness"], float(th.cell_brightness))
        self.prog.setUniformValue1f(self.loc["cellSaturation"], float(th.cell_saturation))
        self.prog.setUniformValue1f(self.loc["membTint"], float(th.memb_tint))
        self.prog.setUniformValue1f(self.loc["membOpacity"], float(th.memb_opacity))
        self.prog.setUniformValue1f(self.loc["dirtStrength"], float(th.dirt_strength))
        self.prog.setUniformValue1f(self.loc["dirtLight"], float(th.dirt_light))
        self.prog.setUniformValue1f(self.loc["dirtShadow"], float(th.dirt_shadow))
        self.prog.setUniformValue1f(self.loc["cellOpacity"], float(th.cell_opacity))
        self.prog.setUniformValue1f(self.loc["cellGloss"], float(th.cell_gloss))
        # QPainter reuses texture unit 0 between our passes: rebind the atlas every pass.
        self.dirt.bind(0)
        gl.glEnable(_GL_BLEND)
        gl.glBlendFunc(1, 0x0303)                                  # ONE, ONE_MINUS_SRC_ALPHA
        gl.glDisable(_GL_DEPTH)
        gl.glDisable(_GL_SCISSOR)
        if not self._warmed:
            self._warmed = True
            # Issue one tiny transparent instanced draw during warm-up so drivers
            # (and Mesa llvmpipe's LLVM JIT) compile the pipeline before the first cloud frame.
            self.upload("_warm", rows([(0.0, 0.0, 1.0, k, 0.0, 0.0, 0.0, 0.001, 0.0, 0.0, 0.5, 0.0)
                                       for k in (MEMBRANE, FILE, NUCLEUS, DISC, DUST, GONE, SPECK, RING)]))
            self.draw("_warm", 2.0, 2.0, 1.0, 0.001)
            self.slots.pop("_warm").destroy()

    def draw(self, key, ox: float, oy: float, scale: float, alpha: float) -> None:
        """Draw the buffer `key` with screen = (ox, oy) + world * scale, at `alpha` (between begin/end)."""
        slot = self.slots.get(key)
        if slot is None or slot.n == 0 or alpha <= 0.0:
            return
        self.prog.setUniformValue(self.loc["offset"], float(ox), float(oy))
        self.prog.setUniformValue1f(self.loc["scale"], float(scale))
        self.prog.setUniformValue1f(self.loc["alpha"], float(alpha))
        slot.vao.bind()
        self.gl.glDrawArraysInstanced(_GL_STRIP, 0, 4, slot.n)
        slot.vao.release()

    def end(self, finish: bool = True) -> None:
        if self._software and finish:
            # Avoid deferred software-GL tile stalls when QOpenGL2PaintEngineEx resumes.
            self.gl.glFinish()
        self.dirt.release(0)
        self.prog.release()


def rows(items: list[tuple]) -> np.ndarray:
    return np.asarray(items, dtype=np.float32).reshape(-1, FLOATS)
