"""Tests for the baked membrane dirt atlas (task 105a)."""

from __future__ import annotations

import struct
import zlib

import numpy as np

from tools.make_dirt_atlas import ASSET, BUCKETS, TILE, VARIANTS, bake_tile


def _read_rgba(path) -> np.ndarray:
    """Decode the tool's RGBA8 PNG (zlib + struct, mirrors the writer)."""
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, ihdr = 8, b"", None
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        tag = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + length]
        if tag == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", body)
        elif tag == b"IDAT":
            idat += body
        pos += 12 + length
    width, height, depth, color, _, _, interlace = ihdr
    assert (depth, color, interlace) == (8, 6, 0)
    raw = np.frombuffer(zlib.decompress(idat), dtype=np.uint8)
    stride = width * 4 + 1
    assert raw.size == height * stride
    rows = raw.reshape(height, stride)
    assert (rows[:, 0] == 0).all()          # filter type 0 on every scanline
    return rows[:, 1:].reshape(height, width, 4)


def test_shipped_png_layout():
    assert ASSET.exists()
    rgba = _read_rgba(ASSET)
    assert rgba.shape == (TILE * VARIANTS, TILE * len(BUCKETS), 4)   # 768 x 2304
    assert (rgba[..., 2] == 0).all()        # B channel is 0 everywhere
    assert (rgba[..., 3] == 255).all()      # fully opaque
    # the four corners lie outside the unit disc -> RGB all 0
    for corner in (rgba[0, 0], rgba[0, -1], rgba[-1, 0], rgba[-1, -1]):
        assert (corner[:3] == 0).all()


def test_bake_tile_deterministic_and_range():
    a = bake_tile(160, 1, 32)
    b = bake_tile(160, 1, 32)
    assert a.dtype == np.float32
    assert np.array_equal(a, b)
    assert a.min() >= 0.0 and a.max() <= 1.0


def test_bake_tile_light_from_upper_left():
    tile = bake_tile(160, 1, 64)
    li = tile[..., 0]
    half = tile.shape[0] // 2
    # row 0 is the top of the ball, the key light comes from the upper left
    assert li[:half, :half].mean() > li[half:, half:].mean()


def test_variants_differ():
    a = bake_tile(160, 1, 64)
    b = bake_tile(160, 2, 64)
    assert not np.array_equal(a, b)
    assert np.abs(a - b).mean() > 0.01