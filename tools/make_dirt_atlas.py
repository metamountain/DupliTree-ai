"""Bake the membrane dirt sprite atlas (task 105a).

Vectorised numpy float32 port of the BAKE_FS shader from
tmp/night/104/sprite7.html: 6 size buckets (world radius 40..1280) x
2 variants as 384 px tiles -> 2304 x 768 RGBA PNG at
duplitree/assets/dirt_atlas.png.  R = lit dirt (li), G = sediment
shadow (sh), B = 0, A = 255.  Image row 0 is the TOP of the ball
(q.y = +1 there); texels outside the unit disc are 0.  Pure numpy +
zlib/struct (no GL, no window, no new dependency); deterministic.
"""

from __future__ import annotations

import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np

TILE = 384
BUCKETS = (40.0, 80.0, 160.0, 320.0, 640.0, 1280.0)   # world radii, one per column
VARIANTS = 2                                          # one per row
ASSET = Path(__file__).resolve().parent.parent / "duplitree" / "assets" / "dirt_atlas.png"

# GLSL float literals, cast to float32 so every constant matches the shader.
_C3183099 = np.float32(0.3183099)
_C17 = np.float32(17.0)
_C203 = np.float32(2.03)
_C14 = np.float32(1.4)
_C7 = np.float32(0.7)
_C52 = np.float32(0.52)


def _fract(x: np.ndarray) -> np.ndarray:
    """GLSL fract: x - floor(x)."""
    return x - np.floor(x)


def _mod(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    """GLSL mod: x - m * floor(x / m) (floor-based, sign of m)."""
    return x - m * np.floor(x / m)


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    """GLSL smoothstep; works with reversed edges (e0 > e1) as the spec does."""
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (np.float32(3.0) - np.float32(2.0) * t)


def _mix(a, b, t):
    """GLSL mix(a, b, t) = a * (1 - t) + b * t."""
    return a * (np.float32(1.0) - t) + b * t


def _hash(p: np.ndarray) -> np.ndarray:
    """hash(vec3): p = fract(p * .3183099 + .1); p *= 17;
    fract(p.x * p.y * p.z * (p.x + p.y + p.z)).  p is (..., 3)."""
    p = _fract(p * _C3183099 + np.float32(0.1)) * _C17
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    return _fract(x * y * z * (x + y + z))


def _vnoise(x: np.ndarray) -> np.ndarray:
    """Value noise: trilinear interpolation of hash at the 8 lattice
    corners with smoothstep weights.  x is (..., 3)."""
    i = np.floor(x)
    f = x - i
    f = f * f * (np.float32(3.0) - np.float32(2.0) * f)
    fx, fy, fz = f[..., 0], f[..., 1], f[..., 2]

    def h(dx, dy, dz):
        return _hash(i + np.array([dx, dy, dz], dtype=np.float32))

    mx0 = _mix(h(0, 0, 0), h(1, 0, 0), fx)
    mx1 = _mix(h(0, 1, 0), h(1, 1, 0), fx)
    mx2 = _mix(h(0, 0, 1), h(1, 0, 1), fx)
    mx3 = _mix(h(0, 1, 1), h(1, 1, 1), fx)
    my0 = _mix(mx0, mx1, fy)
    my1 = _mix(mx2, mx3, fy)
    return _mix(my0, my1, fz)


def _fbm(p: np.ndarray) -> np.ndarray:
    """fbm: 6 octaves, amplitude .5 halved each step, p *= 2.03."""
    a = np.float32(0.5)
    s = np.zeros(p.shape[:-1], dtype=np.float32)
    for _ in range(6):
        s += a * _vnoise(p)
        p = p * _C203
        a = a * np.float32(0.5)
    return s


def _kali(p: np.ndarray) -> np.ndarray:
    """kali: fold into the 1.4 tile, then 12 iterations of
    p = abs(p) / dot(p, p) - .52 accumulating |length(p) - prev|."""
    p = np.abs(_C7 - _mod(p, _C14))
    a = np.zeros(p.shape[:-1], dtype=np.float32)
    pa = np.zeros(p.shape[:-1], dtype=np.float32)
    for _ in range(12):
        d2 = np.einsum("...i,...i->...", p, p)[..., None]
        p = np.abs(p) / d2 - _C52
        lp = np.sqrt(np.einsum("...i,...i->...", p, p))
        a += np.abs(lp - pa)
        pa = lp
    return a


def bake_tile(bucket_r: float, variant: int, size: int) -> np.ndarray:
    """Bake one tile: (size, size, 2) float32 [li, sh] in [0, 1].

    bucket_r is the bubble's world radius (tile.w in the shader), variant
    1 or 2.  Image row 0 is the TOP of the ball (q.y = +1); texels outside
    the unit disc are 0."""
    c = (np.arange(size, dtype=np.float32) + np.float32(0.5)) / np.float32(size)
    qx = c * np.float32(2.0) - np.float32(1.0)          # left -> -1, right -> +1
    qy = np.float32(1.0) - c * np.float32(2.0)         # row 0 (top) -> +1
    qxx, qyy = np.meshgrid(qx, qy)
    r2 = qxx * qxx + qyy * qyy
    inside = r2 <= np.float32(1.0)

    out = np.zeros((size, size, 2), dtype=np.float32)
    if not inside.any():
        return out

    nz = np.sqrt(np.clip(np.float32(1.0) - r2, 0.0, None))
    n = np.stack([qxx, qyy, nz], axis=-1)
    w = (np.array([variant * 913.7, variant * 371.3, 0.0], dtype=np.float32)
         + n * np.float32(bucket_r)) * np.float32(0.010)

    # domain warp: 1.2 * (fbm(fq), fbm(fq+17.3), fbm(fq+31.7)) - .5) * 2
    fq = w * np.float32(0.45)
    warp = np.stack([_fbm(fq),
                     _fbm(fq + np.float32(17.3)),
                     _fbm(fq + np.float32(31.7))], axis=-1)
    w = w + np.float32(1.2) * (warp - np.float32(0.5)) * np.float32(2.0)

    # 3 volume steps of the kali fog
    glow = np.zeros(w.shape[:-1], dtype=np.float32)
    fade = np.float32(1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        for s in range(3):
            k = _kali(w - n * np.float32(s * 0.18))
            glow += fade * np.minimum(k * k * k, np.float32(1.2e5))
            fade = fade * np.float32(0.6)

    dirt = np.float32(1.0) - np.exp(
        -np.maximum(np.float32(0.0),
                    np.log(np.float32(1.0) + glow * np.float32(0.0009)) - np.float32(0.15))
        * np.float32(0.5))
    st = _fbm(w * np.float32(1.7) + np.float32(5.1))

    # 20 % stain mix, then 20 % sediment (dirt settles towards the bottom)
    dirt = _mix(dirt, dirt * (np.float32(0.35) + np.float32(1.3) * st), np.float32(0.2))
    sediment = _mix(np.float32(1.0),
                    np.float32(0.25) + np.float32(1.5) * _smoothstep(0.5, -0.95, qyy),
                    np.float32(0.2))
    dirt = np.clip(dirt * sediment, 0.0, 1.0)

    # key light from the upper left, spec power 40
    lx, ly, lz = np.float32(-0.55), np.float32(0.6), np.float32(0.6)
    inv = np.float32(1.0) / np.sqrt(lx * lx + ly * ly + lz * lz)
    lx, ly, lz = lx * inv, ly * inv, lz * inv
    diff = np.maximum(n[..., 0] * lx + n[..., 1] * ly + n[..., 2] * lz, np.float32(0.0))
    # reflect(-L, n) . (0, 0, 1) = -lz + 2 (L.n) nz
    spec = np.maximum(-lz + np.float32(2.0) * diff * nz, np.float32(0.0)) ** np.float32(40.0)
    li = np.clip(_smoothstep(0.0, 1.0, dirt) * (np.float32(0.35) + np.float32(0.65) * diff)
                 + np.float32(0.5) * spec, 0.0, 1.0)
    sh = _smoothstep(0.35, 0.85, st) * (np.float32(1.0) - dirt)

    out[..., 0] = np.where(inside, li, np.float32(0.0))
    out[..., 1] = np.where(inside, sh, np.float32(0.0))
    return out


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return (struct.pack(">I", len(data)) + tag + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))


def _write_png(path: Path, rgba: np.ndarray) -> None:
    """Minimal deterministic RGBA8 PNG writer (zlib + struct)."""
    h, w = rgba.shape[:2]
    raw = np.zeros((h, w * 4 + 1), dtype=np.uint8)   # filter byte 0 per scanline
    raw[:, 1:] = rgba.reshape(h, w * 4)
    idat = zlib.compress(raw.tobytes(), 9)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    blob = (b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr)
            + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b""))
    path.write_bytes(blob)


def main() -> None:
    t0 = time.perf_counter()
    atlas = np.zeros((TILE * VARIANTS, TILE * len(BUCKETS), 4), dtype=np.uint8)
    atlas[..., 3] = 255
    for row in range(VARIANTS):
        for col, bucket in enumerate(BUCKETS):
            tile = bake_tile(bucket, row + 1, TILE)
            y0, x0 = row * TILE, col * TILE
            atlas[y0:y0 + TILE, x0:x0 + TILE, 0] = np.round(tile[..., 0] * 255.0)
            atlas[y0:y0 + TILE, x0:x0 + TILE, 1] = np.round(tile[..., 1] * 255.0)
    ASSET.parent.mkdir(parents=True, exist_ok=True)
    _write_png(ASSET, atlas)
    print(f"wrote {ASSET} ({atlas.shape[1]}x{atlas.shape[0]}) in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    sys.exit(main())