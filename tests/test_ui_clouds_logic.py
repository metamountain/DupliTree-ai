"""Tests for the non-visual logic of the folder-cloud view (duplitree.ui.clouds).

No OpenGL context is created and no window is shown (the suite runs on the
offscreen platform, see ``conftest.py``).  Most tests are pure (a few
stateless helpers run on a bare ``object.__new__`` instance); the
empty-scan and device-pixel-ratio sections use a real CloudView that is
never shown, so it stays without a GL context.  Coverage:

* module functions from the view's parts (cloud_loader, cloud_layout,
  cloud_input, cloud_dupes): ``human``, ``world_radius``, ``categorize``,
  ``hash_note``, ``seed``, ``relax``, ``pack``, ``pack_colonies``,
  ``file_color``, ``cat_color``, ``menu_css``;
* ``Loader`` (the DB-query worker): ``_groups`` subfolder grouping, the
  open-up rule, the MAX_GROUPS cap, and the full job pipeline on a scanned
  tree (file rows, zero-byte files at the minimum drawable radius, dust
  aggregation, per-group dust, radii, packing, stale-generation skipping);
* the view's stateless camera/geometry helpers: ``_zoom_u``, ``_fly_target``,
  ``_blend``, ``_bubble_of``, ``_align``, ``_into_circle``, ``_bez``,
  ``_smooth``, ``_dot_pos``, ``_abs``, ``_folder_abs``, ``_panel_hit``,
  ``_link_offscreen``, ``_link_poly``/``_catmull_rom``/``_taper_groups``/
  ``_poly_point`` and the bucketed stroked taper of ``_paint_links`` (120S);
* the text helpers ``_metrics`` and ``_elide`` on the Spleen font;
* ``open_folder`` on an empty scan (no proxies must not crash the aspect
  reshape) and the ``DevicePixelRatioChange`` event invalidating the glyph
  cache;
* label stability (F9-F12): ``_sn`` device-pixel snapping, the whole-size
  1:1 text (``TEXT_SCALE`` empty, 16/24 px), the navigation-frozen elision
  scale (``_label_s``), the file-label hysteresis band and opacity ramp,
  the cloud-label cull band with hysteresis, and the bounded-LRU elide and
  glyph caches (oldest entries evicted on overflow, never a wholesale clear);
* duplicate grouping on a scanned temp tree: two hard links of one file form
  no group (0 waste, no link), a hard-link pair plus one real copy is one
  group (waste = size, identities not paths), renamed copies are found by
  size alone, and same-size different content forms no group;
 * interruptible navigation (task 71a): a scene request that arrives while a
   cell job is parked in the loader's quiet wait is serviced promptly (well
   under the old 2.0 s wait) with the cell work still paused, a stop wakes a
   parked job at once, a failed scene request reports on the scene channel
   tagged with its request number and keeps the worker alive (a stale failure
   is dropped by the handoff drain, a current one unwinds only that
   navigation), and navigate() is rejected after a terminal loader exit;
 * the zoom-in landing (task 93 + 118a): the landing's picture morph waits
   (fade=None) until the child's first delivery is installed - the safety cap
   starts the fade at MORPH_WAIT_MAX_S at the latest - and a
   cloud's membrane tint crossfades grey -> tint over TINT_FADE_S when a
   delivery brings it;
 * the resting camera glide: a fit change reached at rest eases smoothly
   (``REST_CAM_OMEGA``) instead of rescaling the whole scene in one frame - a
   resize, a new scene and a fit change no tick advanced toward snap, every
   navigation path stays bit-identical, the first rest frame after a navigation
   re-seeds exactly at _fit_all(), the tick's repaint keep-alive runs while
   the ease still moves, and a growing first delivery after the landing glides
   camera, cloud radii and relaxed homes continuously without jumping;
  * the folder-analysis host (``Analyse folder …``): the analysis runs off the
    UI thread with clickable progress toast and Esc/toast cancel, badges paint
    and clear on folder change, and the review dialog checks only
    ``confidence >= 0.9``, exports a report, applies only checked ops through
    the Duplitree bin, and undoes them with Ctrl+Z.
"""
from __future__ import annotations

import math
import os
import random
import queue
import sqlite3
import threading
import time
import statistics
from collections import Counter
from contextlib import closing
from pathlib import Path

import pytest
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QKeyEvent, QMouseEvent, QPainter, QPainterPath
from PySide6.QtWidgets import QDialog, QLabel, QMenu

from duplitree import analysis, proposals
from duplitree.plan import Operation
from duplitree.ui import cloud_dupes, clouds, cloud_input, gpu, proposal_dialog, settings_dialog, shortcuts, theme
from duplitree.ui.cloud_dupes import TAPER, TAPER_SPANS, TAPER_WIDTH_STEP, WAVE, WAVE_SPEED, hash_note
from duplitree.ui.cloud_input import menu_css
from duplitree.ui.cloud_layout import (
    WORLD,
    _pack_enclose,
    pack,
    pack_colonies,
    relax,
    seed,
    world_radius,
)
from duplitree.ui.cloud_loader import (
    CATEGORIES,
    EXT_CAT,
    MODELS,
    OTHER,
    Cloud,
    Dot,
    Group,
    Loader,
    MIN_DRAWABLE_RADIUS,
    _file_color,
    _version_key,
    cat_color,
    categorize,
    file_color,
    human,
    layout_clouds,
    prepare_root,
    read_folder,
)
from duplitree.ui.clouds import DENSITY, MAX_CLOUDS, CloudView
from duplitree.snapshot import ro_uri, scan

MB = 1 << 20


def close(a: float, b: float, tol: float = 1e-9) -> bool:
    """Absolute agreement within ``tol`` (scaled up for large magnitudes)."""
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def dot(r: float, x: float = 0.0, y: float = 0.0, pack_r: float | None = None) -> Dot:
    """A circle of radius ``r`` at ``(x, y)`` (the packing helpers only read
    the ``r``/``x``/``y`` attributes)."""
    d = Dot(name="circle", path="", size=1, cat=0)
    d.r, d.x, d.y = r, x, y
    if pack_r is not None:
        d.pack = pack_r
    return d


# --------------------------------------------------------------------------- #
# fixtures                                                                     #
# --------------------------------------------------------------------------- #


@pytest.fixture
def restore_state(tmp_path):
    """Snapshot the active theme and the clouds module state, restore after.

    Other test modules (settings dialog) replace module constants such as
    ``DENSITY``/``FILE_BUDGET`` and the theme; keep both directions clean.
    """
    snap = tmp_path / "active_theme.json"
    theme.save(snap, theme.current())
    consts = {n: getattr(clouds, n)
              for n in ("DENSITY", "FILE_BUDGET", "MAX_CLOUDS", "MIN_DUPE")}
    yield
    for name, value in consts.items():
        setattr(clouds, name, value)
    theme._extension_color.cache_clear()
    theme.load(snap)


@pytest.fixture
def bare_view(qapp):
    """A CloudView without ``__init__``: no GL context, no threads, no DB.

    Only the pure helpers (metrics, elide, zoom progress, panel hit testing,
    ...) may be called on it; anything touching widget state or OpenGL is
    out of reach by design.
    """
    view = CloudView.__new__(CloudView)
    view.metrics_cache = {}
    view.elide_cache = {}
    view.motion = False
    view.panel = None
    view.root_dir = ""
    view.folder_path = ""
    return view


# --------------------------------------------------------------------------- #
# human: byte counts to text                                                   #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("value, expected", [
    (0, "0 B"),
    (1, "1 B"),
    (512, "512 B"),
    (1023, "1023 B"),
    (1023.9, "1024 B"),                  # still in the byte range; :.0f rounds up
    (1024, "1.0 KB"),
    (1536, "1.5 KB"),
    (1024 ** 2, "1.0 MB"),
    (5 * 1024 ** 2, "5.0 MB"),
    (1024 ** 3, "1.0 GB"),
    (1024 ** 4, "1.0 TB"),
    (1024 ** 5, "1024.0 TB"),            # TB is the last unit, no PB
    (-1024, "-1024 B"),                  # negatives stay in bytes
])
def test_human(value, expected):
    assert human(value) == expected


# --------------------------------------------------------------------------- #
# world_radius: area-true radii                                                #
# --------------------------------------------------------------------------- #


def test_world_radius_area_true():
    total = 1 << 20
    for n in (0, 1, 7, total // 2, total):
        r = world_radius(n, total)
        assert math.isclose(math.pi * r * r, n / total * WORLD, rel_tol=1e-12)


def test_world_radius_edges():
    assert world_radius(0, 100) == 0.0
    assert world_radius(-8, 100) == 0.0      # negative bytes clamp to zero
    assert world_radius(50, 0) == 0.0        # empty folder: no world to place in


# --------------------------------------------------------------------------- #
# categorize: name (+ path) to category index                                  #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name, ext", [
    ("photo.JPG", "jpg"),
    ("clip.WEBM", "webm"),
    ("song.MP3", "mp3"),
    ("letter.PDF", "pdf"),
    ("sheet.CSV", "csv"),
    ("stuff.ZIP", "zip"),
    ("weights.GGUF", "gguf"),
    ("tool.EXE", "exe"),
    ("debug.PDB", "pdb"),
    ("table.SQLITE", "sqlite"),
    ("scene.GLB", "glb"),
    ("face.TTF", "ttf"),
    ("app.LOG", "log"),
    ("script.PY", "py"),
    ("page.HTML", "html"),
    ("model3D.3DS", "3ds"),
    ("blob.NPZ", "npz"),
    ("glyph.WOFF2", "woff2"),
])
def test_categorize_known_extensions(name, ext):
    assert categorize(name) == EXT_CAT[ext]


def test_categorize_unknown_and_edges():
    assert categorize("mystery.xyz") == OTHER
    assert categorize("noextension") == OTHER
    assert categorize("trailing.") == OTHER              # empty extension
    assert categorize("backup.PDF~") == EXT_CAT["pdf"]   # temp-file tilde
    assert categorize("backup.PDF~~") == EXT_CAT["pdf"]
    assert categorize("weird.TAR~1") == OTHER            # tilde not at the end
    assert categorize("bild-größe.PNG") == EXT_CAT["png"]   # unicode name, ascii ext


def test_categorize_model_blobs():
    """Extensionless content blobs in model caches count as models."""
    assert categorize("deadbeef", "huggingface/models/x/blobs/sha256/ab") == MODELS
    assert categorize("blob", "/blobs/sha256/ab12") == MODELS
    assert categorize("blob", "cache/xet/abc") == MODELS
    assert categorize("blob", "plain/path") == OTHER
    # A real extension always wins over the blob heuristic.
    assert categorize("model.gguf", "huggingface/models/x/blobs") == EXT_CAT["gguf"]


# --------------------------------------------------------------------------- #
# hash_note: content-hash file names                                           #
# --------------------------------------------------------------------------- #

SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def test_hash_note_detects_hash_stems():
    assert hash_note(f"{SHA256}.bin")
    assert "content hash" in hash_note(f"{SHA256}.bin")
    assert hash_note(f"{SHA256[:32]}.jpg")          # exactly 32 hex chars
    assert hash_note(SHA256.upper() + ".webp")      # case-insensitive
    assert hash_note(SHA256)                        # no extension at all


def test_hash_note_ignores_other_names():
    assert hash_note("photo.jpg") == ""
    assert hash_note("short.bin") == ""
    assert hash_note("ab") == ""
    assert hash_note(SHA256[:31] + ".bin") == ""    # 31 hex chars: too short
    assert hash_note(SHA256[:16] + "g" + SHA256[16:32] + ".bin") == ""   # non-hex char


# --------------------------------------------------------------------------- #
# menu_css / cat_color: theme wiring                                           #
# --------------------------------------------------------------------------- #


def test_menu_css_uses_active_theme(restore_state, qapp):
    theme.set(theme.DEFAULT)
    css = menu_css()
    assert "QMenu" in css
    assert theme.color("menu_bg").name() in css
    t = theme.Theme(menu_bg="#102030")
    theme.set(t)
    assert "#102030" in menu_css()


def test_cat_color_follows_active_theme(restore_state, qapp):
    theme.set(theme.DEFAULT)
    for i, (_name, field, _exts) in enumerate(CATEGORIES):
        assert cat_color(i) == theme.color(field)
    t = theme.Theme(cat_images="#ff0000")
    theme.set(t)
    img = next(i for i, c in enumerate(CATEGORIES) if c[0] == "Images")
    assert cat_color(img).name().lower() == "#ff0000"


# --------------------------------------------------------------------------- #
# file_color: per-file colour and its caches                                   #
# --------------------------------------------------------------------------- #

TEST_NAMES = [
    "a.png", "b.PNG", "model.gguf", "noextension",
    "üñïçödé-файл.png", "very-long-name-" + "x" * 200 + ".log",
    "..", ".", "a..b",
]


def test_file_color_is_valid_and_deterministic(restore_state, qapp):
    theme.set(theme.DEFAULT)
    for cat in range(len(CATEGORIES)):
        for name in TEST_NAMES:
            col = file_color(cat, name)
            assert col.isValid()
            assert col.alpha() == 255
            assert file_color(cat, name) == col      # cached, stable


def test_file_color_differs_per_extension(restore_state, qapp):
    """Files with the same extension share a colour; distinct extensions differ."""
    theme.set(theme.DEFAULT)
    same = [file_color(0, f"img_{i:03d}.png").name() for i in range(5)]
    assert len(set(same)) == 1
    diff = [file_color(0, f"item.{ext}").name() for ext in ("jpg", "png", "psd", "gif", "webp")]
    assert len(set(diff)) == 5


def test_file_color_unknown_extensions_get_their_own_hue(restore_state, qapp):
    theme.set(theme.DEFAULT)
    cols = [_file_color(OTHER, f"file.xyz{i}") for i in range(5)]
    assert len({c.name() for c in cols}) >= 4


def test_file_color_is_cached_per_extension(restore_state, qapp):
    theme.set(theme.DEFAULT)
    theme._extension_color.cache_clear()
    c1 = file_color(OTHER, "first.png")
    c2 = file_color(OTHER, "second.PNG")
    assert c1 == c2
    info = theme._extension_color.cache_info()
    assert info.hits >= 1 and info.maxsize == 8192


# --------------------------------------------------------------------------- #
# seed: sunflower start positions                                              #
# --------------------------------------------------------------------------- #


def test_seed_first_item_is_centre_and_all_finite():
    items = [dot(5.0), dot(3.0), dot(1.0)]
    seed(items)
    assert items[0].x == 0.0 and items[0].y == 0.0
    for it in items:
        assert math.isfinite(it.x) and math.isfinite(it.y)


def test_seed_empty_and_single_are_safe():
    seed([])                                # nothing to place, no error
    one = [dot(2.0)]
    seed(one)
    assert one[0].x == 0.0 and one[0].y == 0.0


def test_seed_aspect_stretches_along_the_wide_axis():
    """stretch = sqrt(aspect): x is multiplied, y divided by it (same dist)."""
    radii = [5.0, 4.0, 3.0, 2.0, 1.5]
    wide = [dot(r) for r in radii]
    seed(wide, aspect=4.0)                  # stretch = 2
    square = [dot(r) for r in radii]
    seed(square, aspect=1.0)                # stretch = 1
    for w, s in zip(wide, square):
        assert close(w.x, s.x * 2.0, 1e-9)
        assert close(w.y, s.y / 2.0, 1e-9)


# --------------------------------------------------------------------------- #
# relax: push overlaps apart, pull home, keep inside the bound                 #
# --------------------------------------------------------------------------- #


def test_relax_separates_two_overlapping_circles_exactly():
    a, b = dot(5.0, 0.0), dot(3.0, 1.0)
    relax([a, b], gap=1.0, iters=2, pull=0.0)
    assert close(math.hypot(b.x - a.x, b.y - a.y), 5.0 + 3.0 + 1.0, 1e-6)


def test_relax_zero_distance_starts_from_an_arbitrary_direction():
    a, b = dot(2.0, 0.0, 0.0), dot(2.0, 0.0, 0.0)   # exactly on top of each other
    relax([a, b], gap=0.0, iters=2, pull=0.0)
    assert close(math.hypot(b.x - a.x, b.y - a.y), 4.0, 1e-6)
    assert (a.x, a.y) != (0.0, 0.0) or (b.x, b.y) != (0.0, 0.0)   # they moved


def test_relax_moves_the_light_circle_more():
    small, big = dot(2.0, 0.0), dot(10.0, 1.0)
    relax([small, big], gap=0.0, iters=2, pull=0.0)
    disp_small = math.hypot(small.x, small.y)
    disp_big = math.hypot(big.x - 1.0, big.y)
    # The displacement shares the push in inverse proportion to the areas:
    # a circle moves by push * r_other^2 / (r_a^2 + r_b^2).
    assert close(disp_small / disp_big, 10.0 ** 2 / 2.0 ** 2, 1e-6)


def test_relax_pull_converges_exponentially():
    """Pull is applied on all but the final 8 iterations (the pack's final
    arrangement must not be re-centred), and harder in y on wide screens."""
    pull, iters, y0 = 0.1, 40, 10.0
    a = dot(1.0, 3.0, y0)
    aspect = 4.0
    pull_x, pull_y = pull / math.sqrt(aspect), pull * math.sqrt(aspect)
    relax([a], gap=0.0, iters=iters, pull=pull, aspect=aspect)
    applied = iters - 8
    assert close(a.x, 3.0 * (1 - pull_x) ** applied, 1e-9)
    assert close(a.y, y0 * (1 - pull_y) ** applied, 1e-9)
    # wider screen (aspect > 1) pulls harder in y: the pack spreads flat
    assert (1 - pull_y) < (1 - pull_x)


def test_relax_keeps_circles_inside_the_bound():
    items = [dot(r, x, y) for r, x, y in
             [(5.0, 0.0, 0.0), (4.0, 3.0, 2.0), (3.0, -4.0, 1.0),
              (2.5, 2.0, -3.0), (1.5, -2.0, 4.0)]]
    bound = 20.0
    relax(items, gap=1.0, iters=400, pull=0.05, bound=bound)
    for it in items:
        assert math.hypot(it.x, it.y) + it.r <= bound + 1e-6


def test_relax_uses_the_pack_radius_when_asked():
    a, b = dot(1.0, 0.0, pack_r=6.0), dot(1.0, 1.0, pack_r=4.0)
    relax([a, b], gap=1.0, iters=2, pull=0.0, radius="pack")
    assert close(math.hypot(b.x - a.x, b.y - a.y), 6.0 + 4.0 + 1.0, 1e-6)


def test_relax_geometry_pinned_after_dx_early_skip():
    """Hoisted outer-circle locals and the dx-only early skip must keep
    coordinates bit-identical on a mixed scene with overlaps along x and y,
    a pair disjoint along x (skipped before dy is read), and pull."""
    items = [dot(20.0, 0.0, 0.0), dot(14.0, 30.0, 10.0), dot(9.0, -25.0, 8.0),
             dot(6.0, 5.0, -30.0), dot(11.0, 40.0, -20.0), dot(3.0, -10.0, -12.0)]
    relax(items, gap=1.0, iters=40, pull=0.05, bound=100.0, aspect=1.6)
    ref = [(-6.614132805171896, -0.26902897882915),
           (26.614302357446157, 10.98895406833258),
           (-35.55897980778858, 7.617404435275848),
           (6.822516950175177, -23.895420775477184),
           (22.263329231997286, -14.644403746115954),
           (-23.679871499429574, -17.18076215389414)]
    for it, (x, y) in zip(items, ref):
        assert close(it.x, x, 1e-9)
        assert close(it.y, y, 1e-9)


def test_relax_zero_radius_boundary_and_bound_clamp():
    """Zero-radius circles, exact |dx| == need boundary, and active bound
    clamping behave identically with the dx early-skip."""
    # Exact boundary |dx| == need (= 5 + 3 + 1 = 9) with dy == 0 must not move.
    a, b = dot(5.0, 0.0, 0.0), dot(3.0, 9.0, 0.0)
    relax([a, b], gap=1.0, iters=5, pull=0.0)
    assert (a.x, a.y, b.x, b.y) == (0.0, 0.0, 9.0, 0.0)
    # Zero-radius pair within gap separates cleanly; outer bound clamps both.
    z1, z2 = dot(0.0, 0.0, 0.0), dot(0.0, 0.2, 0.0)
    relax([z1, z2], gap=2.0, iters=10, pull=0.0, bound=0.8)
    assert math.hypot(z1.x, z1.y) <= 0.8 + 1e-9
    assert math.hypot(z2.x, z2.y) <= 0.8 + 1e-9


def test_relax_pack_radius_geometry_pinned():
    """radius="pack" settles on the pack radii (the loader's grown-scene
    call); circles far apart in x are skipped via dx alone and stay put."""
    items = [dot(1.0, 0.0, 0.0, pack_r=6.0), dot(1.0, 8.0, 0.0, pack_r=4.0),
             dot(2.0, 16.0, 2.0, pack_r=5.0), dot(2.0, 30.0, 1.0, pack_r=5.0)]
    relax(items, gap=1.0, iters=40, pull=0.0, radius="pack")
    ref = [(-1.8953183025512395, 0.09349733426953333),
           (9.001642157809219, -1.4085854614980031),
           (18.088207374675886, 2.766858534010594),
           (30.0, 1.0)]
    for it, (x, y) in zip(items, ref):
        assert close(it.x, x, 1e-9)
        assert close(it.y, y, 1e-9)


# --------------------------------------------------------------------------- #
# pack: front-chain packing (Wang et al., as in d3.packSiblings)               #
# --------------------------------------------------------------------------- #

PACK_TOL = 1e-6


def assert_packed(circles, hull: float):
    """The packing contract: no pair overlaps beyond the code's own tolerance
    (``_intersects``), and every circle sits inside the enclosing circle."""
    assert math.isfinite(hull) and hull >= 0.0
    for i, a in enumerate(circles):
        assert math.isfinite(a.x) and math.isfinite(a.y)
        assert math.hypot(a.x, a.y) + a.r <= hull + 1e-9
        for b in circles[i + 1:]:
            need = a.r + b.r
            dist = math.hypot(b.x - a.x, b.y - a.y)
            assert dist >= need - PACK_TOL * max(need, 1.0), \
                "overlap of %g between r=%g and r=%g" % (need - dist, a.r, b.r)


def test_pack_empty():
    assert pack([]) == 0.0


def test_pack_single_circle():
    c = dot(3.0, 7.0, -2.0)
    assert close(pack([c]), 3.0)
    assert c.x == 0.0 and c.y == 0.0              # centred at the origin


def test_pack_two_tangent_circles():
    a, b = dot(2.0), dot(3.0)
    assert close(pack([a, b]), 5.0)
    # a and b sit on the x-axis, tangent at the origin
    assert close(a.x, -3.0) and close(b.x, 2.0) and a.y == 0.0 and b.y == 0.0


def test_pack_random_circles_never_overlap():
    rng = random.Random(1234)
    for _trial in range(5):
        circles = [dot(0.25 * 2.0 ** (10.0 * rng.random())) for _ in range(40)]
        circles[0].r = 30.0
        assert_packed(circles, pack(circles))


def test_pack_equal_circles():
    circles = [dot(1.0) for _ in range(12)]
    assert_packed(circles, pack(circles))


def test_pack_extreme_size_ratio():
    circles = [dot(r) for r in (1000.0, 1.0, 0.1, 0.01)]
    assert_packed(circles, pack(circles))


def test_pack_is_deterministic():
    radii = [30.0, 8.0, 5.0, 3.0, 1.0, 0.5, 0.2, 0.1]
    first = [dot(r) for r in radii]
    hull1 = pack(first)
    second = [dot(r) for r in radii]
    hull2 = pack(second)
    assert close(hull1, hull2, 1e-12)
    for a, b in zip(first, second):
        assert close(a.x, b.x, 1e-12) and close(a.y, b.y, 1e-12)


# --------------------------------------------------------------------------- #
# pack: smallest enclosing circle; pack_colonies: the colony layout (120a)      #
# --------------------------------------------------------------------------- #


def test_pack_radius_is_the_hand_computed_enclosing_circle():
    """Three mutually tangent unit circles: their centres form an equilateral
    triangle of side 2, whose circumradius is 2 / sqrt(3), so the smallest
    enclosing circle (hand-computed) has radius 2 / sqrt(3) + 1."""
    circles = [dot(1.0) for _ in range(3)]
    hull = pack(circles)
    assert close(hull, 2.0 / math.sqrt(3.0) + 1.0, 1e-6)
    assert_packed(circles, hull)


def test_pack_seeded_fifty_circles_are_enclosed_and_tight():
    """50 seeded circles: no overlaps, every circle inside the returned hull
    (1e-6) and the hull is tight (the farthest circle touches it)."""
    rng = random.Random(20261206)
    circles = [dot(rng.uniform(0.5, 8.0)) for _ in range(50)]
    hull = pack(circles)
    assert_packed(circles, hull)
    extent = max(math.hypot(c.x, c.y) + c.r for c in circles)
    assert close(hull, extent, 1e-6)


def _class_groups(items):
    """The four equal-count size classes of ``items`` (radius descending,
    class ``min(3, i * 4 // n)``), as the colony layout builds them."""
    ordered = sorted(items, key=lambda it: -it.r)
    n = len(ordered)
    classes = [[], [], [], []]
    for i, it in enumerate(ordered):
        classes[min(3, i * 4 // n)].append(it)
    return classes


def test_pack_colonies_seeded_sixty_items():
    """60 seeded radii: no pair overlaps (1e-9), cross-class pairs respect the
    inter-colony seam ``gap``, the largest-items class enclosing centre lies
    within 0.5 x the hull of the origin, the hull encloses everything, and
    repeated runs are deterministic."""
    from duplitree.ui.cloud_loader import COLONY_GAP_RATIO

    rng = random.Random(7)
    radii = [rng.uniform(1.0, 10.0) for _ in range(60)]
    gap = COLONY_GAP_RATIO * sorted(radii, reverse=True)[(len(radii) - 1) // 2]
    items = [dot(r) for r in radii]
    hull = pack_colonies(items, gap)
    assert math.isfinite(hull) and hull > 0.0
    classes = _class_groups(items)
    assert len(classes) == 4                    # 60 items fill all four classes
    cls_of = {id(it): ci for ci, cls in enumerate(classes) for it in cls}
    for i, a in enumerate(items):
        assert math.isfinite(a.x) and math.isfinite(a.y)
        assert math.hypot(a.x, a.y) + a.r <= hull + 1e-9
        for b in items[i + 1:]:
            seam = gap if cls_of[id(a)] != cls_of[id(b)] else 0.0
            need = a.r + b.r + seam
            dist = math.hypot(b.x - a.x, b.y - a.y)
            assert dist >= need - 1e-6, \
                "overlap of %g between r=%g and r=%g" % (need - dist, a.r, b.r)
    # the largest-items class sits near the centre of the layout
    cx0, cy0, _r0 = _pack_enclose(classes[0])
    assert math.hypot(cx0, cy0) <= 0.5 * hull
    # deterministic: identical input yields identical positions and hull
    again = [dot(r) for r in radii]
    hull2 = pack_colonies(again, gap)
    assert close(hull, hull2, 1e-12)
    for a, b in zip(items, again):
        assert close(a.x, b.x, 1e-12) and close(a.y, b.y, 1e-12)


def test_pack_colonies_dense_uniform_no_overlaps_and_deterministic():
    """Stress test: 221 nearly-uniform radii (the scale of the largest real
    folder) settle with zero overlaps, full containment, largest-class centre
    within 0.5 x hull, and identical positions on repeat."""
    from duplitree.ui.cloud_loader import COLONY_GAP_RATIO

    rng = random.Random(20261207)
    radii = [rng.uniform(5.0, 40.0) for _ in range(221)]
    gap = COLONY_GAP_RATIO * sorted(radii, reverse=True)[(len(radii) - 1) // 2]
    first = [dot(r) for r in radii]
    second = [dot(r) for r in radii]
    hull1 = pack_colonies(first, gap)
    hull2 = pack_colonies(second, gap)
    assert close(hull1, hull2, 1e-12)
    for i, a in enumerate(first):
        assert math.hypot(a.x, a.y) + a.r <= hull1 + 1e-9
        assert close(a.x, second[i].x, 1e-12) and close(a.y, second[i].y, 1e-12)
        for b in first[i + 1:]:
            dist = math.hypot(b.x - a.x, b.y - a.y)
            assert dist >= a.r + b.r - 1e-9
    classes = _class_groups(first)
    cx0, cy0, _ = _pack_enclose(classes[0])
    assert math.hypot(cx0, cy0) <= 0.5 * hull1


def test_pack_colonies_seven_items_match_plain_pack():
    """Fewer than 8 items: no colonies, the positions are exactly the plain
    pack's."""
    from duplitree.ui.cloud_loader import COLONY_GAP_RATIO

    rng = random.Random(11)
    radii = [rng.uniform(0.5, 5.0) for _ in range(7)]
    colonies = [dot(r) for r in radii]
    plain = [dot(r) for r in radii]
    hull_c = pack_colonies(colonies, COLONY_GAP_RATIO * sorted(radii)[len(radii) // 2])
    hull_p = pack(plain)
    assert close(hull_c, hull_p, 1e-12)
    for a, b in zip(colonies, plain):
        assert close(a.x, b.x, 1e-12) and close(a.y, b.y, 1e-12)


def test_pack_colonies_eight_items_leave_the_plain_pack():
    """8 items: the colony layout (class seams spread by ``gap``) encloses a
    strictly larger circle than the plain pack of the same radii, so the
    branch is observable and not a copy of ``pack()``."""
    from duplitree.ui.cloud_loader import COLONY_GAP_RATIO

    rng = random.Random(3)
    radii = [rng.uniform(1.0, 6.0) for _ in range(8)]
    gap = COLONY_GAP_RATIO * sorted(radii)[len(radii) // 2]
    colonies = [dot(r) for r in radii]
    plain = [dot(r) for r in radii]
    hull_c = pack_colonies(colonies, gap)
    hull_p = pack(plain)
    assert hull_c > hull_p


def test_bench_bubbles_denser_no_overlaps_and_centered(qapp):
    """Across every cloud and subfolder bubble of tmp/bench_scan_D.sqlite:
    zero circumradius overlaps, every cell inside its membrane, median fill
    strictly above the pre-122 baseline (0.1875 all / 0.1406 clouds), largest
    class enclosing centre within 0.5 R of every >= 8-item bubble centre, and
    deterministic positions."""
    from types import SimpleNamespace
    import numpy as np
    from PySide6.QtCore import QSize

    bench_db = Path(__file__).resolve().parents[1] / "tmp" / "bench_scan_D.sqlite"
    if not bench_db.exists():
        pytest.skip("tmp/bench_scan_D.sqlite not present")

    class _SizedView(CloudView):
        def __init__(self, db_path: str):
            self._sz = QSize(1280, 800)
            super().__init__(db_path)

        def isVisible(self) -> bool:
            return True

        def size(self) -> QSize:
            return self._sz

    th = np.arange(gpu.SHAPE_SEG) * (2.0 * math.pi / gpu.SHAPE_SEG)
    unit_area = {}
    for shape in (gpu.CIRCLE, gpu.BEAN, gpu.CHROMO, gpu.CAPSULE, gpu.ELLIPSE, gpu.AMOEBA):
        f = np.maximum(0.15, gpu.shape_unit(shape, th)) * gpu.SHAPE_NORM[shape]
        unit_area[shape] = float(np.sum(f * np.roll(f, -1))) * gpu.POLY_S

    v = _SizedView(str(bench_db))
    try:
        v.show_dupes = False
        v.resize(1280, 800)
        for timer in v.findChildren(QTimer):
            timer.stop()
        deadline = time.monotonic() + 30.0
        while (v.folder_id is None or not all(c.loaded for c in v.clouds)) and time.monotonic() < deadline:
            v._tick()
            time.sleep(0.002)
        assert v.folder_id is not None and all(c.loaded for c in v.clouds)

        all_fills = []
        cloud_fills = []
        for c in v.clouds:
            if not c.dots:
                continue
            loose = [d for d in c.dots if d.g < 0]
            cloud_items = [SimpleNamespace(x=g.x, y=g.y, r=g.r) for g in c.groups] + [
                SimpleNamespace(x=d.x, y=d.y, r=d.r * gpu.SHAPE_CIRC[d.shape]) for d in loose
            ]
            for i, a in enumerate(cloud_items):
                assert math.hypot(a.x, a.y) + a.r <= c.r + 1e-4, f"{c.name} item outside rim"
                for b in cloud_items[i + 1:]:
                    assert math.hypot(b.x - a.x, b.y - a.y) >= a.r + b.r - 1e-4, f"{c.name} overlap"
            for d in c.dots:
                assert math.hypot(d.x, d.y) + d.r * gpu.SHAPE_CIRC[d.shape] <= c.r + 1e-4
            if len(cloud_items) >= 8:
                c0 = _class_groups(cloud_items)[0]
                cx0, cy0, _ = _pack_enclose(c0)
                assert math.hypot(cx0, cy0) <= 0.5 * c.r, f"cloud {c.name} c0 off-centre"
            c_fill = sum(unit_area[d.shape] * d.r * d.r for d in c.dots) / (math.pi * c.r * c.r)
            all_fills.append(c_fill)
            cloud_fills.append(c_fill)

            for gi, g in enumerate(c.groups):
                gd = [d for d in c.dots if d.g == gi]
                if not gd:
                    continue
                g_items = [SimpleNamespace(x=d.x - g.x, y=d.y - g.y, r=d.r * gpu.SHAPE_CIRC[d.shape])
                           for d in gd]
                for i, a in enumerate(g_items):
                    assert math.hypot(a.x, a.y) + a.r <= g.r + 1e-4, f"{c.name}/{g.name} outside rim"
                    for b in g_items[i + 1:]:
                        assert math.hypot(b.x - a.x, b.y - a.y) >= a.r + b.r - 1e-4, f"{c.name}/{g.name} overlap"
                if len(g_items) >= 8:
                    c0 = _class_groups(g_items)[0]
                    cx0, cy0, _ = _pack_enclose(c0)
                    assert math.hypot(cx0, cy0) <= 0.5 * g.r, f"group {c.name}/{g.name} c0 off-centre"
                g_fill = sum(unit_area[d.shape] * d.r * d.r for d in gd) / (math.pi * g.r * g.r)
                all_fills.append(g_fill)

        assert float(np.median(all_fills)) > 0.1875
        assert float(np.median(cloud_fills)) > 0.1406
    finally:
        v.loader.stop()
        v.loader.join(timeout=5)
        v.close()


# --------------------------------------------------------------------------- #
# Loader._groups: subfolder bubbles of a cloud                                 #
# --------------------------------------------------------------------------- #

GROUP_SCHEMA = (
    "CREATE TABLE entries (id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL, "
    "parent_id INTEGER, name TEXT NOT NULL, is_dir INTEGER NOT NULL, "
    "size INTEGER NOT NULL, mtime REAL NOT NULL)",
    "CREATE TABLE stats (entry_id INTEGER PRIMARY KEY, files INTEGER, "
    "subfolders INTEGER, bytes INTEGER)",
)


def open_ro(db_path: str) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)


def make_group_db(tmp_path) -> str:
    """A small hand-built DB: cloud C with subfolders a (100 B), b (200 B)
    and f (files present but no positive-byte stats row)."""
    db = str(tmp_path / "groups.sqlite")
    con = sqlite3.connect(db)
    try:
        for stmt in GROUP_SCHEMA:
            con.execute(stmt)
        rows = [
            # id, path, parent_id, name, is_dir, size, mtime
            (1, "C", None, "C", 1, 0, 0),
            (2, "C/a", 1, "a", 1, 0, 0),
            (3, "C/b", 1, "b", 1, 0, 0),
            (4, "C/f", 1, "f", 1, 0, 0),
            (5, "C/a/f1.txt", 2, "f1.txt", 0, 60, 0),
            (6, "C/a/f2.txt", 2, "f2.txt", 0, 40, 0),
            (7, "C/b/f3.bin", 3, "f3.bin", 0, 200, 0),
            (8, "C/f/f4.txt", 4, "f4.txt", 0, 100, 0),
        ]
        con.executemany(
            "INSERT INTO entries VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
        # stats: a -> 100 B / 2 files, b -> 200 B / 1 file; f has no stats row
        con.executemany("INSERT INTO stats VALUES (?, ?, ?, ?)",
                        [(2, 2, 0, 100), (3, 1, 0, 200)])
        con.commit()
    finally:
        con.close()
    return db


def cloud_for_groups() -> Cloud:
    return Cloud(1, "C", "C", 400, 4, 3, "dir")


def test_loader_groups_sorts_and_filters(tmp_path):
    db = make_group_db(tmp_path)
    con = open_ro(db)
    try:
        groups = Loader._groups(con, cloud_for_groups(), dots=[])
    finally:
        con.close()
    # f has no positive-byte stats row: it is not a bubble
    assert [g.name for g in groups] == ["b", "a"]          # largest first
    assert (groups[0].bytes, groups[0].files) == (200, 1)
    assert (groups[1].bytes, groups[1].files) == (100, 2)
    assert all(g.id is not None for g in groups)


def test_loader_groups_assigns_dots_to_bubbles(tmp_path):
    db = make_group_db(tmp_path)
    con = open_ro(db)
    dots = [
        Dot("f1.txt", "C/a/f1.txt", 60, 0),
        Dot("f3.bin", "C/b/f3.bin", 200, 0),
        Dot("loose.txt", "C/loose.txt", 10, 0),
    ]
    try:
        groups = Loader._groups(con, cloud_for_groups(), dots)
    finally:
        con.close()
    by_path = {g.path: g for g in groups}
    assert dots[0].g == groups.index(by_path["C/a"])
    assert dots[1].g == groups.index(by_path["C/b"])
    assert dots[2].g == -1                                  # stays in the cloud


def test_loader_groups_no_children(tmp_path):
    db = str(tmp_path / "leaf.sqlite")
    con = sqlite3.connect(db)
    for stmt in GROUP_SCHEMA:
        con.execute(stmt)
    con.execute("INSERT INTO entries VALUES (1, 'L', NULL, 'L', 1, 0, 0)")
    con.commit()
    con.close()
    con = open_ro(db)
    try:
        assert Loader._groups(con, Cloud(1, "L", "L", 0, 0, 0, "dir"), dots=[]) == []
    finally:
        con.close()


def test_loader_groups_opens_up_dominant_child(tmp_path):
    """With unwrap on, a child holding >= 80 % of the cloud is replaced by its own children."""
    db = str(tmp_path / "open.sqlite")
    con = sqlite3.connect(db)
    for stmt in GROUP_SCHEMA:
        con.execute(stmt)
    rows = [
        (1, "C", None, "C", 1, 0, 0),
        (2, "C/huge", 1, "huge", 1, 0, 0),
        (3, "C/huge/deep", 2, "deep", 1, 0, 0),
        (4, "C/huge/deep/x.bin", 3, "x.bin", 0, 300, 0),
        (5, "C/side.bin", 1, "side.bin", 0, 50, 0),
    ]
    con.executemany("INSERT INTO entries VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    con.executemany("INSERT INTO stats VALUES (?, ?, ?, ?)",
                    [(2, 1, 1, 300), (3, 1, 0, 300)])
    con.commit()
    con.close()
    con = open_ro(db)
    cloud = Cloud(1, "C", "C", 350, 2, 1, "dir")
    dots = [Dot("x.bin", "C/huge/deep/x.bin", 300, 0)]
    try:
        groups = Loader._groups(con, cloud, dots, unwrap=True)
    finally:
        con.close()
    # huge (300/350 >= 80 %) is opened up into its child, name prefixed
    assert [g.name for g in groups] == ["huge/deep"]
    assert groups[0].path == "C/huge/deep"
    assert dots[0].g == 0                                   # x.bin lives in it


def test_loader_groups_dominant_child_without_subfolders_stays_closed(tmp_path):
    """Opening up a child that has no subfolder children of its own is
    impossible: it stays a plain bubble."""
    db = str(tmp_path / "closed.sqlite")
    con = sqlite3.connect(db)
    for stmt in GROUP_SCHEMA:
        con.execute(stmt)
    rows = [
        (1, "C", None, "C", 1, 0, 0),
        (2, "C/big", 1, "big", 1, 0, 0),
        (3, "C/big/x.bin", 2, "x.bin", 0, 290, 0),
        (4, "C/side.bin", 1, "side.bin", 0, 60, 0),
    ]
    con.executemany("INSERT INTO entries VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    con.execute("INSERT INTO stats VALUES (2, 1, 0, 290)")
    con.commit()
    con.close()
    con = open_ro(db)
    cloud = Cloud(1, "C", "C", 350, 2, 1, "dir")
    try:
        groups = Loader._groups(con, cloud, dots=[], unwrap=True)
    finally:
        con.close()
    # 290/350 >= 80 % triggers the open-up attempt, but big has no
    # subfolder children, so it remains a bubble.
    assert [g.name for g in groups] == ["big"]
    assert groups[0].path == "C/big"
    assert (groups[0].bytes, groups[0].files) == (290, 1)


def test_loader_groups_keeps_linear_hierarchy_by_default(tmp_path):
    """The default (unwrap off) shows the direct child subfolders as-is: a
    dominant child that itself wraps one long chain (ComfyUI/models/
    checkpoints) stays a single bubble; the user navigates one level per
    click.  With unwrap on the same child is opened up instead."""
    db = str(tmp_path / "linear.sqlite")
    con = sqlite3.connect(db)
    for stmt in GROUP_SCHEMA:
        con.execute(stmt)
    rows = [
        (1, "C", None, "C", 1, 0, 0),
        (2, "C/ComfyUI", 1, "ComfyUI", 1, 0, 0),
        (3, "C/ComfyUI/models", 2, "models", 1, 0, 0),
        (4, "C/ComfyUI/models/checkpoints", 3, "checkpoints", 1, 0, 0),
        (5, "C/ComfyUI/models/checkpoints/big.bin", 4, "big.bin", 0, 950, 0),
        (6, "C/ComfyUI/other", 2, "other", 1, 0, 0),
        (7, "C/ComfyUI/other/a.bin", 6, "a.bin", 0, 50, 0),
    ]
    con.executemany("INSERT INTO entries VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    con.executemany("INSERT INTO stats VALUES (?, ?, ?, ?)",
                    [(3, 1, 1, 950), (4, 1, 0, 950), (6, 1, 0, 50)])
    con.commit()
    con.close()
    con = open_ro(db)
    cloud = Cloud(2, "ComfyUI", "C/ComfyUI", 1000, 2, 2, "dir")
    dots = [Dot("big.bin", "C/ComfyUI/models/checkpoints/big.bin", 950, 0),
            Dot("a.bin", "C/ComfyUI/other/a.bin", 50, 0)]
    try:
        closed = Loader._groups(con, cloud, dots)                    # the default
        opened = Loader._groups(con, cloud, dots, unwrap=True)
    finally:
        con.close()
    # The default keeps the strictly linear hierarchy: the direct children
    # are the bubbles (models is NOT opened up into its checkpoints child).
    assert [g.name for g in closed] == ["models", "other"]
    assert closed[0].path == "C/ComfyUI/models"
    assert dots[0].g == 0                                            # big.bin inside the models bubble
    # With unwrap on, models (95 % >= 80 %) is replaced by its child.
    assert [g.name for g in opened] == ["models/checkpoints", "other"]
    assert opened[0].path == "C/ComfyUI/models/checkpoints"


def test_loader_groups_caps_at_max_groups(tmp_path):
    """More than MAX_GROUPS subfolders: only the first MAX_GROUPS survive,
    unless a shown file sits in a later one."""
    n = Loader.MAX_GROUPS + 7
    db = str(tmp_path / "many.sqlite")
    con = sqlite3.connect(db)
    for stmt in GROUP_SCHEMA:
        con.execute(stmt)
    rows = [(1, "C", None, "C", 1, 0, 0)]
    for i in range(n):
        rows.append((100 + i, f"C/d{i:02d}", 1, f"d{i:02d}", 1, 0, 0))
        rows.append((200 + i, f"C/d{i:02d}/f.bin", 100 + i, "f.bin", 0, 10, 0))
    con.executemany("INSERT INTO entries VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    for i in range(n):
        con.execute("INSERT INTO stats VALUES (?, 1, 0, 10)", (100 + i,))
    con.commit()
    con.close()
    con = open_ro(db)
    cloud = Cloud(1, "C", "C", n * 10, n, n, "dir")
    # One shown file in the LAST folder: that folder must survive the cap.
    last = n - 1
    dots = [Dot("f.bin", f"C/d{last:02d}/f.bin", 10, 0)]
    try:
        groups = Loader._groups(con, cloud, dots)
    finally:
        con.close()
    assert len(groups) == Loader.MAX_GROUPS + 1
    held = [g for g in groups if g.path == f"C/d{last:02d}"]
    assert len(held) == 1, "a folder holding a shown file must not be dropped"
    assert dots[0].g == groups.index(held[0])


# --------------------------------------------------------------------------- #
# Loader.run: the full job pipeline on a scanned tree                          #
# --------------------------------------------------------------------------- #


def build_tree(base) -> None:
    """Build the scanned tree: loose files (incl. a zero-size one), a nested
    subfolder cloud, an open-up chain, and a sub-80 % folder."""
    root = base / "loaderroot"
    (root / "photos" / "nested").mkdir(parents=True)
    (root / "docs").mkdir()
    (root / "big" / "huge" / "huger").mkdir(parents=True)
    (root / "hold" / "part").mkdir(parents=True)
    sizes = {
        "big.bin": 4 * MB,
        "medium.png": 2 * MB,
        "empty.dat": 0,
        "photos/p1.jpg": 3 * MB,
        "photos/p2.jpg": 1 * MB,
        "photos/nested/n1.bin": 512 * 1024,
        "docs/note.txt": 100,
        "big/huge/huger/h1.bin": 70 * MB,
        "big/small.bin": 10 * MB,
        "hold/part/part.bin": 31 * MB,
        "hold/rest.bin": 9 * MB,
    }
    for rel, size in sizes.items():
        (root / rel).write_bytes(b"x" * size)


class LoaderHarness:
    """One scanned tree + one Loader thread, shared by all loader tests."""

    def __init__(self, base):
        build_tree(base)
        self.db = str(base / "loader.sqlite")
        self.snap = scan(str(base / "loaderroot"), self.db)
        self.con = sqlite3.connect(self.db)
        self.root_id = self.con.execute(
            "SELECT id FROM entries WHERE path = ''").fetchone()[0]
        self.total = self.con.execute(
            "SELECT bytes FROM stats WHERE entry_id = ?", (self.root_id,)
        ).fetchone()[0]
        self.out = queue.Queue()
        self.loader = Loader(self.db, self.out)
        self.loader.start()

    def close(self):
        self.con.close()
        self.snap.close()
        # The loader thread is a daemon that waits forever on its job queue;
        # nothing to join, it dies with the interpreter.

    def entry(self, path: str) -> tuple[int, str, str, int, int, int]:
        row = self.con.execute(
            "SELECT e.id, e.path, e.name, COALESCE(s.bytes, 0), COALESCE(s.files, 0), "
            "COALESCE(s.subfolders, 0) FROM entries e LEFT JOIN stats s ON s.entry_id = e.id "
            "WHERE e.path = ?", (path,)).fetchone()
        return row

    def cloud(self, path: str, kind: str = "dir") -> Cloud:
        _id, p, name, nbytes, nfiles, nfolders = self.entry(path)
        if kind == "dir":
            return Cloud(_id, name, p, nbytes, nfiles, nfolders, "dir")
        # "loose": the files directly inside the folder (as open_folder builds them)
        kids = self.con.execute(
            "SELECT COALESCE(s.bytes, 0), COALESCE(s.files, 0) FROM entries e "
            "LEFT JOIN stats s ON s.entry_id = e.id "
            "WHERE e.parent_id = ? AND e.is_dir = 1", (_id,)).fetchall()
        loose_bytes = nbytes - sum(k[0] for k in kids)
        loose_files = nfiles - sum(k[1] for k in kids)
        return Cloud(None, "files here", "", loose_bytes, loose_files, 0, "loose")

    def run_job(self, cloud: Cloud, k: int, total: int | None = None,
                gen: int | None = None):
        """Queue one job for this loader and read its result off the queue."""
        if total is None:
            total = self.total
        if gen is None:
            gen = self.loader.gen
        self.loader.jobs.put((gen, 0, cloud, k, total, self.root_id))
        gen_out, _idx, dots, hull, groups = self.out.get(timeout=30)
        assert gen_out == gen
        return dots, hull, groups


@pytest.fixture(scope="module")
def harness(tmp_path_factory):
    h = LoaderHarness(tmp_path_factory.mktemp("loader"))
    yield h
    h.close()


def test_loader_loose_cloud_of_root(harness):
    cloud = harness.cloud("", kind="loose")
    dots, hull, groups = harness.run_job(cloud, k=10)
    assert groups == []
    names = {d.name for d in dots}
    # Zero-byte files are real content (counted, not filtered): they stay in
    # the picture at the minimum drawable radius.
    assert names == {"big.bin", "medium.png", "empty.dat"}
    by_name = {d.name: d for d in dots}
    # sorted by descending radius: true to size, the zero-byte file at the floor
    assert dots[0] is by_name["big.bin"]
    assert dots[1] is by_name["medium.png"]
    assert dots[2] is by_name["empty.dat"]
    for d in dots:
        expect = world_radius(d.size, harness.total) or MIN_DRAWABLE_RADIUS
        assert close(d.r, expect, 1e-9)
    # nothing overlaps and everything fits the returned hull
    assert_packed(dots, hull)


def test_loader_limited_budget_aggregates_dust(harness):
    cloud = harness.cloud("", kind="loose")
    dots, hull, _groups = harness.run_job(cloud, k=1)
    assert {d.name for d in dots} == {"big.bin", "2 smaller files"}
    dust = [d for d in dots if d.dust]
    assert len(dust) == 1
    d = dust[0]
    # the 2 hidden loose files (medium.png + empty.dat) form the dust circle
    assert d.name == "2 smaller files"
    assert d.dust == 2
    assert d.size == 6 * MB - 4 * MB
    assert d.cat == OTHER
    # dust gets specks; each lies inside the unit circle
    assert len(d.specks) > 0
    for u, angle in d.specks:
        assert 0.0 <= u <= 1.0 and 0.0 <= angle <= 2 * math.pi
    assert_packed(dots, hull)


def test_loader_dir_cloud_with_nested_group(harness):
    cloud = harness.cloud("photos")
    dots, hull, groups = harness.run_job(cloud, k=10)
    assert [g.name for g in groups] == ["nested"]
    g = groups[0]
    assert (g.bytes, g.files) == (512 * 1024, 1)
    by_name = {d.name: d for d in dots}
    assert set(by_name) == {"p1.jpg", "p2.jpg", "n1.bin"}
    # the nested file is grouped; the loose ones are not
    assert by_name["n1.bin"].g == 0
    assert by_name["p1.jpg"].g == -1 and by_name["p2.jpg"].g == -1
    # the group membrane covers its inner pack (and its density)
    inner = math.hypot(by_name["n1.bin"].x - g.x, by_name["n1.bin"].y - g.y) \
        + by_name["n1.bin"].r
    assert inner <= g.r * 1.03 + 1e-6
    assert g.r >= world_radius(g.bytes, harness.total) / math.sqrt(DENSITY) - 1e-6
    # group files ride on the group's position: inside the cloud hull
    assert_packed([g] + [d for d in dots if d.g < 0], hull)
    for d in dots:
        if d.g >= 0:
            assert math.hypot(d.x, d.y) + d.r <= hull + 1e-6


def test_loader_dir_cloud_limited_budget_gets_two_dusts(harness):
    """k=1 hides both the nested file and p2.jpg: the cloud and the group
    each grow a dust circle."""
    cloud = harness.cloud("photos")
    dots, hull, groups = harness.run_job(cloud, k=1)
    assert "p1.jpg" in {d.name for d in dots}
    dusts = [d for d in dots if d.dust]
    assert len(dusts) == 2
    cloud_dust = [d for d in dusts if d.g < 0]
    group_dust = [d for d in dusts if d.g == 0]
    assert len(cloud_dust) == 1 and len(group_dust) == 1
    assert cloud_dust[0].size == 4 * MB - 3 * MB          # hidden p2.jpg
    assert cloud_dust[0].dust == 1
    assert group_dust[0].size == 512 * 1024               # hidden n1.bin
    assert group_dust[0].dust == 1
    # the group still gets a membrane for its (hidden) content
    assert groups[0].r > 0
    assert_packed(dots, hull)


def test_loader_opens_up_dominant_child(harness):
    harness.loader.unwrap_subfolders = True      # the flag the loader thread reads per job
    cloud = harness.cloud("big")
    dots, hull, groups = harness.run_job(cloud, k=10)
    harness.loader.unwrap_subfolders = False
    # huge (70/80 >= 80 %) is opened up into its child "huge/huger"
    assert [g.name for g in groups] == ["huge/huger"]
    assert groups[0].path == "big/huge/huger"
    by_name = {d.name: d for d in dots}
    assert by_name["h1.bin"].g == 0
    assert by_name["small.bin"].g == -1
    assert_packed(dots, hull)


def test_loader_stays_closed_below_threshold(harness):
    harness.loader.unwrap_subfolders = True      # even with the flag on, below 80 % nothing opens
    cloud = harness.cloud("hold")
    dots, _hull, groups = harness.run_job(cloud, k=10)
    harness.loader.unwrap_subfolders = False
    # part (31/40 = 77.5 % < 80 %) is not opened up: it stays a plain bubble
    assert [g.name for g in groups] == ["part"]
    by_name = {d.name: d for d in dots}
    assert by_name["part.bin"].g == 0      # inside the bubble
    assert by_name["rest.bin"].g == -1     # loose in the cloud


def test_loader_more_cloud_is_inert(harness):
    cloud = Cloud(None, "+2 more folders", "", 0, 0, 0, "more")
    dots, hull, groups = harness.run_job(cloud, k=10)
    assert dots == [] and groups == [] and hull == 0.0


def test_loader_skips_jobs_of_an_old_generation(harness):
    """Results of a stale generation must never reach the queue (the view
    already replaced the folder) - watch the queue for a while to be sure."""
    before = harness.out.qsize()
    harness.loader.jobs.put((harness.loader.gen + 5, 0, harness.cloud("docs"),
                             10, harness.total, harness.root_id))
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        assert harness.out.qsize() == before
        time.sleep(0.05)


# --------------------------------------------------------------------------- #
# 120c: version series (chromosomes) at load                                   #
# --------------------------------------------------------------------------- #


def _chromo_db(tmp_path) -> str:
    """Hand-built snapshot: root C with seven loose files (a lone render, a
    json version pair, two short-key pngs, two same-key different-ext images)
    and the subfolder vers holding its own three-file render series."""
    db = str(tmp_path / "chromo.sqlite")
    con = sqlite3.connect(db)
    for stmt in GROUP_SCHEMA:
        con.execute(stmt)
    rows = [
        (1, "C", None, "C", 1, 0, 0),
        # loose files directly in C:
        (2, "C/render_001.png", 1, "render_001.png", 0, 700, 0),
        (3, "C/data_001.json", 1, "data_001.json", 0, 600, 0),
        (4, "C/data_002.json", 1, "data_002.json", 0, 500, 0),
        (5, "C/a1.png", 1, "a1.png", 0, 90, 0),
        (6, "C/a2.png", 1, "a2.png", 0, 80, 0),
        (7, "C/img_v2.jpg", 1, "img_v2.jpg", 0, 70, 0),
        (8, "C/img_v3.png", 1, "img_v3.png", 0, 60, 0),
        # the subfolder's own render series (a different packing level):
        (9, "C/vers", 1, "vers", 1, 0, 0),
        (10, "C/vers/render_001.png", 9, "render_001.png", 0, 400, 0),
        (11, "C/vers/render_002.png", 9, "render_002.png", 0, 300, 0),
        (12, "C/vers/render (3).png", 9, "render (3).png", 0, 200, 0),
    ]
    con.executemany("INSERT INTO entries VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    con.executemany("INSERT INTO stats VALUES (?, ?, ?, ?)",
                    [(1, 10, 1, 3000), (9, 3, 0, 900)])
    con.commit()
    con.close()
    return db


def _run_chromo_job(tmp_path):
    """Run one loader job for the root folder of ``_chromo_db`` and return
    the delivered dots and groups."""
    db = _chromo_db(tmp_path)
    out = queue.Queue()
    loader = Loader(db, out)
    loader.start()
    try:
        cloud = Cloud(1, "C", "C", 3000, 10, 1, "dir")
        loader.jobs.put((loader.gen, 0, cloud, 10, 3000, 1))
        _gen, _idx, dots, _hull, groups = out.get(timeout=30)
    finally:
        loader.stop()
        loader.join(timeout=5)
    return dots, groups


def test_version_series_shape_assignment(tmp_path):
    """120c: a version series is 2+ non-dust dots of one packing level with
    the same extension and the same name key (the lower-cased stem with one
    trailing version token removed, key length >= 3).  Its members become
    CHROMO - the status wins over the type shapes - and the levels never
    merge: the loose render_001.png stays a circle although the vers
    subfolder holds its own render series."""
    dots, groups = _run_chromo_job(tmp_path)
    assert [g.name for g in groups] == ["vers"]
    by_key = {(d.name, d.g): d for d in dots}
    # one loose series of the text/data extension: CHROMO wins over ELLIPSE
    assert by_key[("data_001.json", -1)].shape == gpu.CHROMO
    assert by_key[("data_002.json", -1)].shape == gpu.CHROMO
    # the group level forms its own series: _001, _002 and (3) share the key
    for name in ("render_001.png", "render_002.png", "render (3).png"):
        assert by_key[(name, 0)].shape == gpu.CHROMO, name
    # no series: the key is shorter than three characters ...
    assert by_key[("a1.png", -1)].shape == gpu.CIRCLE
    assert by_key[("a2.png", -1)].shape == gpu.CIRCLE
    # ... or the extensions differ (img_v2.jpg vs img_v3.png)
    assert by_key[("img_v2.jpg", -1)].shape == gpu.CIRCLE
    assert by_key[("img_v3.png", -1)].shape == gpu.CIRCLE
    # the lone loose render_001.png: no partner at its own level, so the
    # group's series must not leak into it
    assert by_key[("render_001.png", -1)].shape == gpu.CIRCLE


def test_chromosome_members_pack_and_point_at_their_series(tmp_path):
    """The chromosome members of a delivered cloud pack with their
    circumradius (no two dots overlap) and each member's orient points at
    its nearest other series member, in the level's coordinates."""
    dots, _groups = _run_chromo_job(tmp_path)
    chromos = [d for d in dots if d.shape == gpu.CHROMO]
    assert len(chromos) == 5          # the json pair loose + the three vers renders
    # No two dots overlap at their circumradii (pairwise).
    for i, a in enumerate(dots):
        for b in dots[i + 1:]:
            dist = math.hypot(a.x - b.x, a.y - b.y)
            need = a.r * gpu.SHAPE_CIRC[a.shape] + b.r * gpu.SHAPE_CIRC[b.shape]
            assert dist >= need - 1e-6, (a.name, b.name, dist, need)
    # Every chromosome points at its nearest series member (same level,
    # extension and key), the angle within 1e-9.
    for d in chromos:
        mates = [o for o in chromos
                 if o is not d and o.g == d.g
                 and theme.file_extension(o.name) == theme.file_extension(d.name)
                 and _version_key(o.name) == _version_key(d.name)]
        assert mates, d.name
        near = min(mates, key=lambda o: (o.x - d.x) ** 2 + (o.y - d.y) ** 2)
        want = math.atan2(near.y - d.y, near.x - d.x)
        got = math.atan2(math.sin(d.orient - want), math.cos(d.orient - want))
        assert abs(got) <= 1e-9, (d.name, d.orient, want)


# --------------------------------------------------------------------------- #
# Read-only paths and loader lifetime: '#' paths, failure delivery, close      #
# --------------------------------------------------------------------------- #


def test_db_with_a_hash_in_its_name_scans_opens_and_loads(tmp_path):
    """A folder - and a snapshot database - whose name contains '#' must
    stay readable: every read-only open uses the URI helper, so the '#' is
    percent-encoded instead of being read as a URI fragment."""
    root = tmp_path / "arch"
    (root / "receipts #1").mkdir(parents=True)
    (root / "receipts #1" / "a.txt").write_bytes(b"x" * 100)
    (root / "b.txt").write_bytes(b"x" * 50)
    db = str(tmp_path / "arch #1.sqlite")
    scan(str(root), db).close()

    # open: a read-only URI connection sees the hash-named folder
    with closing(sqlite3.connect(ro_uri(db), uri=True)) as con:
        assert con.execute("SELECT COUNT(*) FROM entries "
                           "WHERE name = ?", ("receipts #1",)).fetchone()[0] == 1

    # load: prepare_root (the same SQL + pack the loader thread runs) builds
    # the scene of the hash-named database
    _label, scene = prepare_root(db, 1280, 800)
    assert "receipts #1" in {c.name for c in scene.clouds}

    # and the loader thread itself builds the scene over that database
    out = queue.Queue()
    loader = Loader(db, out)
    loader.start()
    with closing(sqlite3.connect(ro_uri(db), uri=True)) as con:
        root_id = con.execute("SELECT id FROM entries WHERE path = ''").fetchone()[0]
    loader.request_scene(1, 0, root_id, "arch", None, 1280, 800, None)
    seq, built = loader.scene_out.get(timeout=30)
    loader.stop()
    loader.join(timeout=10)
    assert seq == 1
    assert "receipts #1" in {c.name for c in built.clouds}


def test_loader_failure_reaches_the_result_queue(tmp_path):
    """If the snapshot is unreadable, the loader thread must deliver the
    failure on the result channel ((gen, -1, exc, 0.0, [])) instead of
    dying silently - the view then never waits for deliveries that never
    come."""
    root = tmp_path / "gone"
    root.mkdir()
    (root / "a.txt").write_bytes(b"x")
    db = str(tmp_path / "gone.sqlite")
    scan(str(root), db).close()
    os.remove(db)      # deleted before the loader thread connects
    out = queue.Queue()
    loader = Loader(db, out)
    loader.start()
    gen, idx, dots, _hull, _groups = out.get(timeout=30)      # must arrive
    loader.stop()
    loader.join(timeout=10)
    assert idx == -1
    assert isinstance(dots, sqlite3.OperationalError)


def test_folder_of_zero_byte_files_gets_a_cloud_and_a_cell(tmp_path):
    """A folder whose content is only zero-byte files still shows: its
    cloud is kept by file count (not bytes) at the minimum drawable size,
    and its file gets a drawable cell at the same minimum radius."""
    root = tmp_path / "zero"
    (root / "z").mkdir(parents=True)
    (root / "z" / "empty.bin").write_bytes(b"")
    (root / "empty2.bin").write_bytes(b"")
    db = str(tmp_path / "zero.sqlite")
    scan(str(root), db).close()

    _label, scene = prepare_root(db, 1280, 800)
    by_kind = {}
    for c in scene.clouds:
        by_kind.setdefault(c.kind, []).append(c)
    assert len(by_kind.get("dir", [])) == 1
    z = by_kind["dir"][0]
    assert z.name == "z" and (z.bytes, z.files) == (0, 1)
    assert z.r >= MIN_DRAWABLE_RADIUS      # the cloud is drawable
    loose = by_kind.get("loose", [])
    assert len(loose) == 1 and (loose[0].bytes, loose[0].files) == (0, 1)

    # the loose cloud's cell: one dot at the minimum drawable radius
    out = queue.Queue()
    loader = Loader(db, out)
    loader.start()
    loose_cloud = Cloud(None, "files here", "", 0, 1, 0, "loose")
    with closing(sqlite3.connect(ro_uri(db), uri=True)) as con:
        root_id = con.execute("SELECT id FROM entries WHERE path = ''").fetchone()[0]
    loader.jobs.put((loader.gen, 0, loose_cloud, 10, 1, root_id))
    _gen, _idx, dots, _hull, _groups = out.get(timeout=30)
    loader.stop()
    loader.join(timeout=10)
    assert [d.name for d in dots] == ["empty2.bin"]
    assert close(dots[0].r, MIN_DRAWABLE_RADIUS, 1e-9)


def test_view_loader_failure_stops_the_loader_without_hanging(qapp, tmp_path):
    """The error item on the result channel takes the view out of wait:
    the loader is stopped, the navigation state is cleared, and the view
    keeps running on its scene (a message, not a crash, once interactive)."""
    root = tmp_path / "arch"
    (root / "a").mkdir(parents=True)
    (root / "a" / "f.bin").write_bytes(b"x")
    db = str(tmp_path / "arch.sqlite")
    scan(str(root), db).close()
    v = clouds.CloudView(db)
    for timer in v.findChildren(QTimer):
        timer.stop()
    v.resize(1280, 800)
    try:
        wall = time.time() + 15.0
        while v.folder_id is None and time.time() < wall:
            v._tick()
            qapp.processEvents()
            time.sleep(0.02)
        assert v.folder_id is not None      # the root scene installed
        v.results.put((v.loader.gen, -1, RuntimeError("unreadable snapshot"), 0.0, []))
        v._tick()                           # the error branch of the results loop
        v.loader.join(timeout=10)
        assert not v.loader.is_alive()
        assert v.zoom is None and v._scene_in is None
    finally:
        v.loader.stop()
        v.close()


def test_closing_the_view_while_loading_stops_everything(qapp, tmp_path):
    """Closing the window mid-load stops the frame timer, the loader and
    print threads, and closes the view's read-only connection (nothing may
    outlive the window)."""
    root = tmp_path / "arch"
    (root / "a").mkdir(parents=True)
    (root / "b").mkdir()
    (root / "a" / "f.bin").write_bytes(b"x" * (1 << 20))
    db = str(tmp_path / "arch.sqlite")
    scan(str(root), db).close()
    v = clouds.CloudView(db)
    v.resize(1280, 800)
    assert v._frame_timer.isActive()        # still ticking: mid-load
    # Let the root scene install (its cell jobs are then queued on the loader),
    # then close before the cells arrive.
    wall = time.time() + 15.0
    while v.folder_id is None and time.time() < wall:
        v._tick()
        qapp.processEvents()
        time.sleep(0.02)
    assert v.folder_id is not None
    v.close()
    v.loader.join(timeout=10)
    assert not v.loader.is_alive()
    assert not v._frame_timer.isActive()
    # the view's read-only connection is closed: a query on it fails
    with pytest.raises(sqlite3.ProgrammingError):
        v.con.execute("SELECT 1")
    # the view's own worker threads (print worker) got their sentinel and exited
    def workers_of(view):
        return [t for t in threading.enumerate()
                if getattr(getattr(t, "_target", None), "__self__", None) is view]
    wall = time.time() + 5.0
    while time.time() < wall and workers_of(v):
        time.sleep(0.01)
    assert not workers_of(v)


def test_navigate_runs_no_sql_on_the_ui_thread(qapp, tmp_path):
    """navigate() resolves the destination in the in-memory scene and asks
    the loader thread for its scene: the view's own connection must see
    zero executions for the whole navigation (SQL and pack off the UI
    thread)."""
    root = tmp_path / "arch"
    (root / "a").mkdir(parents=True)
    (root / "a" / "f.bin").write_bytes(b"x" * (1 << 20))
    db = str(tmp_path / "arch.sqlite")
    scan(str(root), db).close()
    v = clouds.CloudView(db)
    for timer in v.findChildren(QTimer):
        timer.stop()
    v.resize(1280, 800)
    wall = time.time() + 15.0
    while v.folder_id is None and time.time() < wall:
        v._tick()
        qapp.processEvents()
        time.sleep(0.02)
    assert v.folder_id is not None
    a_id = v.con.execute("SELECT id FROM entries WHERE path = 'a'").fetchone()[0]

    class ConSpy:
        """Records which thread runs a query on the view's own connection."""

        def __init__(self, con):
            self._con = con
            self.main_calls = 0

        def execute(self, *args, **kwargs):
            if threading.get_ident() == threading.main_thread().ident:
                self.main_calls += 1
            return self._con.execute(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._con, name)

    spy = ConSpy(v.con)
    v.con = spy
    try:
        v.navigate(a_id)                   # zoom in; the scene goes to the loader
        assert v.zoom is not None
        wall = time.time() + 30.0
        while v.folder_id != a_id and time.time() < wall:
            v._tick()
            qapp.processEvents()
            time.sleep(0.02)
        assert v.folder_id == a_id         # the handoff installed the target scene
        assert spy.main_calls == 0         # no SQL on the UI thread at all
    finally:
        v.con = v.con._con
        v.loader.stop()
        v.close()


# --------------------------------------------------------------------------- #
# CloudView camera helpers (stateless, run on the bare instance)               #
# --------------------------------------------------------------------------- #


def test_zoom_u_zoom_in_uses_smootherstep(bare_view, monkeypatch):
    # ZOOM_S = 1.1 s; zoom-in plays smootherstep (soft start, soft stop).
    monkeypatch.setattr(clouds.time, "monotonic", lambda: 100.0)
    view = bare_view
    for t0, expected in ((100.0, 0.0), (99.45, 0.5), (98.9, 1.0), (90.0, 1.0)):
        view.zoom = (t0, 0, 1, None, None, None)
        assert close(view._zoom_u(), expected, 1e-9)
    # Soft start and soft stop: first and last slivers have near-zero slope.
    eps = 1e-3
    view.zoom = (100.0 - eps, 0, 1, None, None, None)
    assert view._zoom_u() / eps < 1e-3
    view.zoom = (100.0 - (CloudView.ZOOM_S - eps), 0, 1, None, None, None)
    assert (1.0 - view._zoom_u()) / eps < 1e-3


def test_zoom_u_zoom_out_runs_in_reverse(bare_view, monkeypatch):
    monkeypatch.setattr(clouds.time, "monotonic", lambda: 100.0)
    view = bare_view
    for t0, expected in ((100.0, 1.0), (99.45, 0.5), (98.9, 0.0), (90.0, 0.0)):
        view.zoom = (t0, 0, -1, (1.0, 0.0, 0.0), None, None)
        assert close(view._zoom_u(), expected, 1e-9)


def test_zoom_u_mirror_zoom_out_retraces_zoom_in(bare_view, monkeypatch):
    # Without an inside transform the zoom-out is the zoom-in curve played backwards.
    monkeypatch.setattr(clouds.time, "monotonic", lambda: 100.0)
    view = bare_view
    for elapsed in (0.0, 0.2, 0.55, 0.9, 1.1):
        view.zoom = (100.0 - elapsed, 0, 1, None, None, None)
        forward = view._zoom_u()
        view.zoom = (100.0 - (1.1 - elapsed), 0, -1, None, None, None)
        assert close(view._zoom_u(), forward, 1e-9)


def test_fly_target_pushes_radially_away_from_zoom(bare_view):
    z = Cloud(2, "z", "z", 1, 0, 0, "dir")
    z.hx, z.hy = 10.0, 5.0
    c = Cloud(3, "c", "c", 1, 0, 0, "dir")
    c.hx, c.hy = 20.0, 5.0
    span = 30.0
    # the zoomed folder itself never moves
    assert CloudView._fly_target(z, z, 0.7, span) == (z.hx, z.hy)
    # at rest (u=0) everything sits at home
    x, y = CloudView._fly_target(c, z, 0.0, span)
    assert (x, y) == (c.hx, c.hy)
    # at full zoom the offset is 1.5 * span, directed away from z
    x, y = CloudView._fly_target(c, z, 1.0, span)
    dx, dy = x - c.hx, y - c.hy
    assert close(math.hypot(dx, dy), 1.5 * span, 1e-9)
    ux, uy = (c.hx - z.hx), (c.hy - z.hy)
    d = math.hypot(ux, uy)
    assert close(dx / (1.5 * span), ux / d, 1e-9)
    assert close(dy / (1.5 * span), uy / d, 1e-9)
    # mid flight: the quadratic ease scales the offset
    x, y = CloudView._fly_target(c, z, 0.5, span)
    assert close(math.hypot(x - c.hx, y - c.hy), 1.5 * span * 0.25, 1e-9)


def test_blend_matches_both_transforms_at_the_ends(bare_view):
    # Both transforms pin the world point (wx, wy) to the same screen point,
    # as _fit always keeps the world centre on the viewport centre.
    a = (2.0, 100.0, -50.0)
    wx, wy = 7.0, -3.0
    b = (8.0, wx * a[0] + a[1] - wx * 8.0, wy * a[0] + a[2] - wy * 8.0)
    assert close(a[0] * wx + a[1], b[0] * wx + b[1], 1e-9)   # same screen point
    for u in (0.0, 0.5, 1.0):
        s, ox, oy = CloudView._blend(a, b, u, wx, wy)
        # the anchored point stays fixed on screen across the whole blend
        assert close(wx * s + ox, wx * a[0] + a[1], 1e-6)
        assert close(wy * s + oy, wy * a[0] + a[2], 1e-6)
    s0, ox0, oy0 = CloudView._blend(a, b, 0.0, wx, wy)
    assert close(s0, a[0]) and close(ox0, a[1]) and close(oy0, a[2])
    s1, ox1, oy1 = CloudView._blend(a, b, 1.0, wx, wy)
    assert close(s1, b[0]) and close(ox1, b[1]) and close(oy1, b[2])
    # scale interpolates geometrically
    s_mid, _ox, _oy = CloudView._blend(a, b, 0.5, wx, wy)
    assert close(s_mid, math.sqrt(a[0] * b[0]), 1e-9)


def test_bubble_of_parent_and_kid(bare_view):
    parent = Cloud(1, "P", "P", 1, 0, 0, "dir")
    g1 = Group(2, "a", "P/a", 100, 1)
    g1.x, g1.y, g1.r = 10.0, 0.0, 5.0
    g2 = Group(3, "a/sub", "P/a/sub", 50, 1)
    g2.x, g2.y, g2.r = 0.0, 10.0, 10.0
    parent.groups = [g1, g2]
    kid = Cloud(2, "a", "P/a", 100, 1, 0, "dir")
    # own bubble plus the opened-up sub-bubble: area-weighted centre
    x, y, r = CloudView._bubble_of(parent, kid)
    area = 25.0 + 100.0
    assert close(x, 10.0 * 25.0 / area, 1e-9)
    assert close(y, 10.0 * 100.0 / area, 1e-9)
    assert close(r, math.sqrt(area), 1e-9)
    # a cloud the parent never showed: no bubble
    missing = Cloud(9, "x", "P/x", 1, 0, 0, "dir")
    assert CloudView._bubble_of(parent, missing) is None
    # pseudo clouds (loose / more) have no id, hence no bubble
    loose = Cloud(None, "files here", "", 0, 0, 0, "loose")
    assert CloudView._bubble_of(parent, loose) is None


def test_align_fits_child_world_into_parent_bubble(bare_view):
    parent = Cloud(1, "P", "P", 1, 0, 0, "dir")
    parent.hx, parent.hy = 50.0, -20.0
    parent.r = 20.0
    g = Group(2, "a", "P/a", 100, 1)
    g.x, g.y, g.r = 10.0, 0.0, 5.0
    parent.groups = [g]
    # the child's world: one cloud sitting at (3, 4)
    kid = Cloud(2, "a", "P/a", 100, 1, 0, "dir")
    kid.hx, kid.hy, kid.r, kid.pack = 3.0, 4.0, 5.0, 5.0
    a, bx, by = CloudView._align(parent, [kid])
    # the child's centre lands on the bubble centre (in the parent's world)
    assert close(a * kid.hx + bx, parent.hx + g.x, 1e-6)
    assert close(a * kid.hy + by, parent.hy + g.y, 1e-6)
    # scale: bubble area over child area
    assert close(a, math.sqrt(g.r ** 2 / kid.r ** 2), 1e-9)


def test_align_falls_back_to_into_circle(bare_view):
    parent = Cloud(1, "P", "P", 1, 0, 0, "dir")
    parent.hx, parent.hy, parent.r = 0.0, 0.0, 20.0
    parent.groups = []                       # no bubbles: fit the pack instead
    kids = [Cloud(None, "", "", 0, 0, 0, "") for _ in range(3)]
    for k, (hx, hy, pk) in zip(kids, [(-5.0, 0.0, 3.0), (5.0, 0.0, 3.0),
                                      (0.0, 6.0, 2.0)]):
        k.hx, k.hy, k.pack = hx, hy, pk
    a, bx, by = CloudView._align(parent, kids)
    # every kid stays inside the parent circle after the mapping
    for k in kids:
        px, py = a * k.hx + bx, a * k.hy + by
        assert math.hypot(px, py) + a * k.pack <= parent.r + 1e-6


def test_into_circle_scales_pack_to_the_circle(bare_view):
    circle = (4.0, 6.0, 10.0)
    kids = [Cloud(None, "", "", 0, 0, 0, "") for _ in range(2)]
    kids[0].hx, kids[0].hy, kids[0].pack = 2.0, 0.0, 2.0
    kids[1].hx, kids[1].hy, kids[1].pack = -2.0, 0.0, 2.0
    a, bx, by = CloudView._into_circle(circle, kids)
    # pack centre (0, 0) maps to the circle centre
    assert close(bx, circle[0], 1e-9) and close(by, circle[1], 1e-9)
    # reach = 4, circle r = 10 -> a = 2.5
    assert close(a, 10.0 / 4.0, 1e-9)
    # and the empty pack leaves the world unmoved but centred
    a0, bx0, by0 = CloudView._into_circle(circle, [])
    assert (a0, bx0, by0) == (1.0, circle[0], circle[1])


def test_bez_endpoints_and_midpoint(bare_view):
    cp = (0.0, 0.0, 10.0, 20.0, 30.0, -10.0, 40.0, 0.0)
    x, y = CloudView._bez(cp, 0.0)
    assert (x, y) == (0.0, 0.0)
    x, y = CloudView._bez(cp, 1.0)
    assert (x, y) == (40.0, 0.0)
    x, y = CloudView._bez(cp, 0.5)
    assert close(x, 0.125 * 0 + 0.375 * 10 + 0.375 * 30 + 0.125 * 40, 1e-9)
    assert close(y, 0.375 * 20 + 0.375 * (-10), 1e-9)
    # a straight-line curve stays on the line for any t (the cubic does not
    # advance uniformly in t, so only the geometry is asserted here)
    line = (0.0, 0.0, 5.0, 0.0, 10.0, 0.0, 20.0, 0.0)
    for t in (0.2, 0.5, 0.8):
        x, y = CloudView._bez(line, t)
        assert close(y, 0.0, 1e-9)
        assert 0.0 < x < 20.0


# --------------------------------------------------------------------------- #
# camera progress: _smooth, the smooth retarget                               #
# ---------------------------------------------------------------------------


def _fit_view(view):
    """The bare view extended with the few attributes the ``_fit`` branches read
    (widget size shadowed, two packed clouds, all animation state cleared)."""
    view.width = lambda: 800
    view.height = lambda: 600
    c1 = Cloud(1, "a", "a", 100, 0, 0, "dir")
    c1.hx, c1.hy, c1.r, c1.pack = -10.0, 0.0, 5.0, 6.0
    c2 = Cloud(2, "b", "b", 50, 0, 0, "dir")
    c2.hx, c2.hy, c2.r, c2.pack = 10.0, 0.0, 4.0, 5.0
    view.clouds = [c1, c2]
    view.zoom = None
    view._zoom_target = None
    view.morph = None
    return view


def test_smooth_endpoints_symmetry_and_zero_end_slopes(bare_view):
    p = CloudView._smooth
    assert p(-0.5) == 0.0 and p(0.0) == 0.0
    assert p(0.5) == 0.5
    assert p(1.0) == 1.0 and p(1.5) == 1.0
    h = 1e-4
    assert p(h) / h < 1e-4
    assert (1.0 - p(1.0 - h)) / h < 1e-4
    prev = -1.0
    for i in range(1, 21):
        x = i / 20.0
        v = p(x)
        assert v > prev
        assert close(p(1.0 - x), 1.0 - v, 1e-9)
        prev = v


def test_dot_pos_screen_mapping(bare_view):
    c = Cloud(1, "c", "c", 1, 0, 0, "dir")
    c.x, c.y = 3.0, 4.0
    d = Dot("f", "c/f", 100, 0)
    d.x, d.y, d.px, d.py, d.r = 1.0, 2.0, 0.5, -0.5, 7.0
    s, ox, oy = 10.0, 50.0, 60.0
    x, y, rr = bare_view._dot_pos(c, d, s, ox, oy, t=1.0)
    assert close(x, ox + (c.x + d.x + d.px) * s, 1e-9)
    assert close(y, oy + (c.y + d.y + d.py) * s, 1e-9)
    assert close(rr, d.r * s, 1e-9)


# --------------------------------------------------------------------------- #
# the resting camera glides onto a new fit (no one-frame jump)                 #
# --------------------------------------------------------------------------- #


def _rest_tick(v, clock, dt=1.0 / 60.0):
    """One rest tick frame: advance the ease exactly the way the tick does."""
    clock["now"] += dt
    return v._rest_ease(v._fit_all(), clock["now"])


def test_rest_cam_growth_glides_not_jumps(bare_view, monkeypatch):
    """A delivery that grows the fit target must not rescale the resting scene
    in one frame: right after the change ``_fit()`` is still near the old value,
    and after ~1 s of eased frames it equals the new target."""
    v = _fit_view(bare_view)
    clock = {"now": 100.0}
    monkeypatch.setattr(clouds.time, "monotonic", lambda: clock["now"])
    v._rest_cam = None
    fit0 = v._fit_all()
    assert v._fit() == fit0                     # the first rest frame seeds exactly
    v.clouds[1].hy, v.clouds[1].pack = 4.0, 8.0   # the scene grows: the fit moves
    fit1 = v._fit_all()
    assert fit1 != fit0
    cam = _rest_tick(v, clock)                  # one eased frame later
    s, ox, oy = cam
    # right after the change: a fraction of the way, still near the old value
    assert abs(s - fit0[0]) < 0.5 * abs(fit1[0] - fit0[0])
    assert abs(ox - fit0[1]) < 0.5 * abs(fit1[1] - fit0[1])
    assert abs(oy - fit0[2]) < 0.5 * abs(fit1[2] - fit0[2])
    assert v._fit() == cam                      # _fit reads, never advances
    for _ in range(60):                         # ~1 s of eased frames
        _rest_tick(v, clock)
    s, ox, oy = v._fit()
    assert (s, ox, oy) == fit1                  # the glide has landed exactly


def test_rest_cam_resize_and_new_scene_snap(bare_view, monkeypatch):
    """A resize or a new scene must snap, never glide: the ease state carries
    the widget size and the clouds id and re-seeds when either changes."""
    v = _fit_view(bare_view)
    clock = {"now": 100.0}
    monkeypatch.setattr(clouds.time, "monotonic", lambda: clock["now"])
    v._rest_cam = None
    fit0 = v._fit_all()
    assert v._fit() == fit0
    v.clouds[0].pack = 30.0
    fit1 = v._fit_all()
    # resize: the state's size no longer matches -> the new size seeds at the fit
    v.width = lambda: 1000
    assert v._fit() == v._fit_all()
    assert v._rest_cam[:3] == v._fit_all()
    # back to the old size: still a (re-)seed, not a glide from the 1000 px state
    v.width = lambda: 800
    assert v._fit() == fit1
    assert v._rest_cam[:3] == fit1
    # a new scene (new clouds list -> new id): seeds at the new scene's fit
    v.clouds = [Cloud(3, "c", "c", 10, 0, 0, "dir")]
    v.clouds[0].hx, v.clouds[0].hy = 0.0, 0.0
    v.clouds[0].r = v.clouds[0].pack = 4.0
    assert v._fit() == v._fit_all()
    assert v._rest_cam[:3] == v._fit_all()


def test_rest_cam_navigation_paths_untouched(bare_view, monkeypatch):
    """During a zoom `_fit()` blends toward the focus target and drops `_rest_cam`;
    at rest it holds `_fit_all()` seamlessly."""
    v = _fit_view(bare_view)
    clock = {"now": 100.0}
    monkeypatch.setattr(clouds.time, "monotonic", lambda: clock["now"])
    v._rest_cam = None
    fit = v._fit_all()
    t0 = clock["now"]
    # a zoom in flight: blends cleanly toward _focus_goal without touching _rest_cam
    focus = (0.0, 0.0, 1.0)
    v.zoom = (t0, 0, 1, None, 1, focus)
    v._rest_cam = None
    clock["now"] = t0 + CloudView.ZOOM_S / 2
    u = v._zoom_u()
    assert v._fit() == CloudView._blend(fit, v._focus_goal(focus), u, 0.0, 0.0)
    assert v._rest_cam is None
    # the flight is over: the rest frame holds the scene's fit seamlessly
    v.zoom = None
    v._rest_cam = None
    clock["now"] = t0 + CloudView.ZOOM_S / 2
    assert v._fit() == fit
    clock["now"] = t0 + CloudView.ZOOM_S
    assert v._fit() == fit


def test_rest_cam_keep_alive_while_easing(bare_view, monkeypatch):
    """The tick's repaint keep-alive is true while the resting camera still
    moves toward its target and false once the ease has snapped onto it."""
    v = _fit_view(bare_view)
    clock = {"now": 100.0}
    monkeypatch.setattr(clouds.time, "monotonic", lambda: clock["now"])
    v._rest_cam = None
    fit0 = v._fit_all()
    v._rest_ease(fit0, clock["now"])            # seeded: at the target, still
    assert v._rest_ease(v._fit_all(), clock["now"]) == v._fit_all()
    v.clouds[0].pack = 30.0                     # the scene grows: easing starts
    target = v._fit_all()
    assert v._rest_ease(target, clock["now"]) != target      # keeps frames alive
    for _ in range(240):                        # ~4 s: the glide lands and snaps
        _rest_tick(v, clock)
    assert v._rest_ease(v._fit_all(), clock["now"]) == v._fit_all()   # still: no repaint


def test_rest_cam_out_of_band_fit_change_snaps(bare_view, monkeypatch):
    """A fit change no tick advanced toward (a scene edited out of band, e.g.
    homes rearranged between frames) must not read a stale eased camera: the
    state carries its last target, and ``_fit()`` snaps onto a fresh one."""
    v = _fit_view(bare_view)
    clock = {"now": 100.0}
    monkeypatch.setattr(clouds.time, "monotonic", lambda: clock["now"])
    v._rest_cam = None
    fit0 = v._fit_all()
    assert v._fit() == fit0
    _rest_tick(v, clock)                        # state seeded at fit0, still there
    assert v._rest_cam[7] == fit0
    v.clouds[0].pack = 30.0                     # out of band: no tick in between
    fit1 = v._fit_all()
    assert fit1 != fit0
    assert v._fit() == fit1                     # snaps onto the new fit
    assert v._rest_cam[:3] == fit1 and v._rest_cam[7] == fit1
    # and the ease continues from the snapped camera on the next rest frame
    assert _rest_tick(v, clock) == fit1


# --------------------------------------------------------------------------- #
# link culling (_link_offscreen)                                              #
# --------------------------------------------------------------------------- #


def link_cp(x0, y0, x3, y3, bend=0.0):
    """Bezier control points shaped like ``_link_ctrl``: the chord endpoints plus
    25 % / 75 % control points offset by ``bend`` along the chord normal."""
    dx, dy = x3 - x0, y3 - y0
    dist = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / dist, dx / dist
    return (x0, y0, x0 + dx * 0.25 + nx * bend, y0 + dy * 0.25 + ny * bend,
            x0 + dx * 0.75 + nx * bend, y0 + dy * 0.75 + ny * bend, x3, y3)


def test_link_offscreen_inside_viewport_is_kept(bare_view):
    off = bare_view._link_offscreen
    assert off(link_cp(20, 20, 80, 80, bend=10), 100, 100, 5.0) is False
    assert off(link_cp(10, 50, 90, 50), 100, 100, 5.0) is False


def test_link_offscreen_far_away_is_culled(bare_view):
    off = bare_view._link_offscreen
    assert off(link_cp(-400, -400, -300, -300), 100, 100, 5.0) is True
    assert off(link_cp(200, 500, 400, 600), 100, 100, 5.0) is True


def test_link_offscreen_on_screen_endpoint_is_kept(bare_view):
    off = bare_view._link_offscreen
    # the mid-point is off screen, but one endpoint is on screen
    assert off(link_cp(50, 50, -500, -500), 100, 100, 5.0) is False


def test_link_offscreen_midpoint_in_view_is_kept(bare_view):
    off = bare_view._link_offscreen
    # both endpoints off screen, straight chord crosses the viewport
    cp = link_cp(-200, 50, 300, 50)
    mx, my = CloudView._bez(cp, 0.5)
    assert 0 <= mx <= 100 and 0 <= my <= 100
    assert off(cp, 100, 100, 5.0) is False
    # the curve bulges into the viewport (control points pushed into the view)
    cp = link_cp(-200, 10, 300, 10, bend=100)
    mx, my = CloudView._bez(cp, 0.5)
    assert 0 <= mx <= 100 and 0 <= my <= 100
    assert off(cp, 100, 100, 5.0) is False


def test_link_offscreen_control_points_outside_one_edge_are_culled(bare_view):
    off = bare_view._link_offscreen
    # both endpoints off screen and the bulge is pushed away from the viewport
    cp = link_cp(-200, -50, 300, -50, bend=-300)
    mx, my = CloudView._bez(cp, 0.5)
    assert my < 0
    assert off(cp, 100, 100, 5.0) is True


def test_link_offscreen_margin_covers_the_halo_and_the_wave(bare_view):
    off = bare_view._link_offscreen
    cp = link_cp(-700, 150, 700, 150)
    mx, my = CloudView._bez(cp, 0.5)
    assert close(mx, 0.0, 1e-9) and my > 100   # mid-point below the 100 px viewport
    # the wave (WAVE * span = 84 px) reaches into the viewport: the link stays
    assert off(cp, 100, 100, 5.0) is False
    # a big halo is kept all the more
    assert off(cp, 100, 100, 300.0) is False
    # the wave pad does not keep a link that misses even with it: the mid-point
    # 200 px below cannot reach the viewport (wave 84 + halo 12.6 < 200)
    cp2 = link_cp(-700, 300, 700, 300)
    assert off(cp2, 100, 100, 5.0) is True


def test_link_offscreen_keeps_curve_crossing_viewport_between_sample_points(bare_view):
    cp = (-600, 395, 50, -189, 1350, -189, 2000, 395)
    x, y = CloudView._bez(cp, 0.27)
    assert 0 < x < 100 and 0 < y < 100
    assert not bare_view._link_offscreen(cp, 100, 100, 5.0)


# --------------------------------------------------------------------------- #
# plasma links (120d/120S): _link_poly, stroked taper, width/tint buckets     #
# --------------------------------------------------------------------------- #


def _dupe_view(bare_view, sep=400.0, r=5.0, pairs=1):
    """A bare view with ``pairs`` dupe links: two clouds, ``pairs`` dots each,
    link ``i`` joining dot ``i`` of cloud A to dot ``i`` of cloud B.  The dots
    sit ``sep`` world units apart in x (rows every 300), the clouds at the
    origin; scale 1, no offsets, motion off unless a test sets it."""
    a = Cloud(1, "a", "a", 1, 0, 0, "loose")
    b = Cloud(2, "b", "b", 1, 0, 0, "loose")
    a.dots = [dot(r, i * 2 * sep, (i // 2) * 300.0) for i in range(pairs)]
    b.dots = [dot(r, i * 2 * sep + sep, (i // 2) * 300.0) for i in range(pairs)]
    bare_view.clouds = [a, b]
    bare_view.links = [(0, i, 1, i, 1 << 20) for i in range(pairs)]
    bare_view.hover_link = -1
    return bare_view


def _bezier_dist(cp, p, samples=1024):
    """Distance from ``p`` to the cubic bezier ``cp``: dense sampling, then a
    ternary refinement inside the bracketing cell (|p - B(u)| is unimodal
    there for a smooth curve)."""
    pts = [CloudView._bez(cp, i / samples) for i in range(samples + 1)]
    k = min(range(samples + 1), key=lambda i: (pts[i][0] - p[0]) ** 2 + (pts[i][1] - p[1]) ** 2)
    lo, hi = max(0.0, (k - 1) / samples), min(1.0, (k + 1) / samples)

    def d2(u):
        x, y = CloudView._bez(cp, u)
        return (x - p[0]) ** 2 + (y - p[1]) ** 2

    for _ in range(60):
        m1, m2 = lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0
        if d2(m1) < d2(m2):
            hi = m2
        else:
            lo = m1
    return math.sqrt(d2((lo + hi) / 2))


def test_link_poly_ends_match_the_link_ends(bare_view):
    view = _dupe_view(bare_view)
    cp = view._link_ctrl(0, 1.0, 0.0, 0.0, 0.0)
    poly = view._link_poly(0, cp, 0.0)
    assert poly[0] == (cp[0], cp[1])
    assert poly[-1] == (cp[6], cp[7])
    # 6 points, 5 catmull-rom segments, 24 samples -> 5 steps per segment,
    # the segment ends skipped and the last point appended exactly
    assert len(poly) == 5 * 5 + 1


def test_link_poly_freezes_with_motion_off(bare_view):
    view = _dupe_view(bare_view)                    # motion off (fixture default)
    cp = view._link_ctrl(0, 1.0, 0.0, 0.0, 0.0)
    # the wave time freezes: the shape is static whatever the wall time is
    assert view._link_poly(0, cp, 0.0) == view._link_poly(0, cp, 123.456)


def test_link_poly_wave_offset_stays_under_the_amplitude(bare_view):
    view = _dupe_view(bare_view)
    view.motion = True
    for t in (0.0, 3.7, 11.0, 26.167, 50.0):
        cp = view._link_ctrl(0, 1.0, 0.0, 0.0, t)
        span = math.hypot(cp[6] - cp[0], cp[7] - cp[1])
        for x, y in view._link_poly(0, cp, t):
            assert _bezier_dist(cp, (x, y)) <= WAVE * span * 1.0 + 1e-9


def test_link_poly_short_link_sits_on_the_base_bezier(bare_view):
    # 10 world units < 3 * 5: a short link carries no wave, however it is timed
    view = _dupe_view(bare_view, sep=10.0)
    view.motion = True
    cp = view._link_ctrl(0, 1.0, 0.0, 0.0, 7.5)
    for x, y in view._link_poly(0, cp, 7.5):
        assert _bezier_dist(cp, (x, y)) <= 1e-6


def test_link_poly_wave_speed_first_sine_period(bare_view):
    """Speed check for the travelling wave: the first sine term runs at
    0.35 Hz * WAVE_SPEED, so its period is 1 / (0.35 * WAVE_SPEED) s.  The
    displacement at a fixed inner point matches the approved two-sine formula
    at t = 0 and one first-sine period later (the first term has then advanced
    exactly one cycle, the second 12/7 of its own); the whole field repeats
    after the two sines' joint period LCM(80/7 s, 20/3 s) = 80 s and does not
    repeat at 20 s or 40 s - which an unscaled 0.35 / 0.6 Hz wave would."""
    view = _dupe_view(bare_view)
    view.motion = True
    cp = view._link_ctrl(0, 1.0, 0.0, 0.0, 0.0)
    span = math.hypot(cp[6] - cp[0], cp[7] - cp[1])
    n, u = 0, 1 / 5
    amp = WAVE * span
    t1 = 1.0 / (0.35 * WAVE_SPEED)                  # first sine period: 80/7 s
    # 24 samples over 5 segments -> 5 steps per segment; the inner point at
    # u = 1/5 sits exactly on the start of segment 1 (sample index 5)
    idx = -(-24 // 5)

    def inner(t):
        poly = view._link_poly(n, cp, t)
        bx, by = CloudView._bez(cp, u)
        x, y = poly[idx]
        d = ((x - bx) * (-(cp[7] - cp[1])) + (y - by) * (cp[6] - cp[0])) / span
        return d, poly

    def formula(t):
        ts = t * WAVE_SPEED
        return amp * (0.6 * math.sin(2 * math.pi * 0.35 * ts + n * 1.7 + u * 5.1)
                      + 0.4 * math.sin(2 * math.pi * 0.6 * ts + n * 2.9 + u * 8.3))

    d0, poly0 = inner(0.0)
    assert close(d0, formula(0.0), 1e-9)
    d1, _ = inner(t1)
    assert close(d1, formula(t1), 1e-9)             # one full first cycle on
    assert not close(d1, d0, 1e-9)                  # the second term moved on
    d80, poly80 = inner(80.0)
    assert close(d80, d0, 1e-9)                     # joint period: both repeat
    assert max(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(poly0, poly80)) < 1e-9
    d20, _ = inner(20.0)
    d40, _ = inner(40.0)
    assert not close(d20, d0, 1e-9)                 # an unscaled wave would
    assert not close(d40, d0, 1e-9)                 # repeat exactly here


def test_taper_groups_cover_every_segment_wider_at_ends_than_middle():
    """Taper spans tile every segment of the polyline exactly once (adjacent
    spans share their boundary vertex) and taper monotonically from wider
    ends through shoulders to the narrowest middle."""
    assert not hasattr(CloudView, "_strand")
    for last in (25, 24, 1):
        groups = CloudView._taper_groups(last)
        covered: list[int] = []
        for _sv, ranges in groups:
            for i0, i1 in ranges:
                assert i0 < i1
                covered.extend(range(i0, i1))
        assert sorted(covered) == list(range(last))

    # For a standard 25-segment waved link (w_end = 3.0), end spans are widest,
    # shoulders intermediate, and the middle span narrowest.
    groups = CloudView._taper_groups(25)
    assert len(groups) == 3                          # 5 spans collapse into 3 symmetric widths
    w_end = 3.0
    by_span = {}
    for sv, ranges in groups:
        sw = round((w_end - w_end * TAPER * sv) / TAPER_WIDTH_STEP) * TAPER_WIDTH_STEP
        for r in ranges:
            by_span[r] = sw
    assert by_span[(0, 5)] == by_span[(20, 25)]      # symmetric ends
    assert by_span[(5, 10)] == by_span[(15, 20)]     # symmetric shoulders
    assert by_span[(0, 5)] > by_span[(5, 10)] > by_span[(10, 15)]


def test_paint_links_strokes_tapered_width_buckets_per_tint(qapp, bare_view):
    """Resting links are stroked tapered spans: spans sharing (tint alpha,
    quantised width) go into one batched drawLines call, so the call count is
    bounded by tints x width buckets (never one per link), ends are wider than
    the middle, and the hovered link keeps its dashed polyline stroke."""
    sizes = (1 << 20, 1 << 20, 1 << 20, 10 << 20, 10 << 20, 10 << 20)   # two tint buckets, 6 links
    view = _dupe_view(bare_view, sep=150.0, pairs=len(sizes))
    view.links = [(0, i, 1, i, size) for i, size in enumerate(sizes)]
    view.hover_link = 5
    view.width = lambda: 2000
    view.height = lambda: 1000
    view.display_quality = "low"                    # no streak particles: the spy sees the links only
    view.motion = False
    sprite = QImage(8, 8, QImage.Format_ARGB32_Premultiplied)
    view._synapse_sprite = lambda rr, big: (sprite, 1.0)

    class Spy(QPainter):
        def __init__(self, target):
            super().__init__(target)
            self.line_calls = []
            self.path_calls = []

        def drawLines(self, lines):
            pen = self.pen()
            self.line_calls.append((
                len(lines), pen.widthF(), pen.color().alpha(),
                pen.capStyle(), pen.isCosmetic(), self.brush().style(),
            ))
            return super().drawLines(lines)

        def drawPath(self, path):
            self.path_calls.append((path.elementCount(), self.pen().style(), self.brush().style()))
            return super().drawPath(path)

        def fillPath(self, path, brush=None):
            self.path_calls.append((path.elementCount(), self.pen().style(), self.brush().style()))
            return super().fillPath(path, brush)

    img = QImage(2000, 1000, QImage.Format_ARGB32_Premultiplied)
    qp = Spy(img)
    view._paint_links(qp, 1.0, 0.0, 100.0, 0.0)
    qp.end()

    # Resting links use stroked buckets only (no fills); hovered link keeps its dashed path
    assert len(qp.path_calls) == 1
    poly = view._link_poly(5, view._link_ctrl(5, 1.0, 0.0, 100.0, 0.0), 0.0)
    assert qp.path_calls[0] == (len(poly), Qt.CustomDashLine, Qt.NoBrush)

    # Every resting drawLines call is stroked with NoBrush, FlatCap, cosmetic,
    # and a width quantised to TAPER_WIDTH_STEP
    assert qp.line_calls
    for count, width, _alpha, cap, cosmetic, brush_style in qp.line_calls:
        assert count > 0
        assert brush_style == Qt.NoBrush
        assert cap == Qt.FlatCap
        assert cosmetic is True
        assert close(width / TAPER_WIDTH_STEP, round(width / TAPER_WIDTH_STEP), 1e-9)

    alphas = sorted({c[2] for c in qp.line_calls})
    widths = sorted({c[1] for c in qp.line_calls})
    want_alphas = sorted(int(cloud_dupes.LINK_REST_ALPHA[0] + cloud_dupes.LINK_REST_ALPHA[1] * min(1.0, math.log10(max(s / clouds.MIN_DUPE, 1)) * 0.35))
                         for s in (sizes[0], sizes[3]))
    assert alphas == want_alphas
    # Taper produces multiple width buckets (wider ends than middle)
    assert len(widths) >= 2 and widths[-1] > widths[0]
    # Bounded by tints x width buckets even with 5 resting links across 2 tints
    assert len(qp.line_calls) <= len(alphas) * len(widths)
    assert len(qp.line_calls) == len(alphas) * len(widths)
    # The tint bucket with 3 resting links carries 3/2 the segments of the 2-link tint
    by_alpha = {}
    for count, _w, alpha, *_ in qp.line_calls:
        by_alpha[alpha] = by_alpha.get(alpha, 0) + count
    assert by_alpha[want_alphas[0]] > by_alpha[want_alphas[1]] > 0


def test_link_poly_zero_span_does_not_crash(bare_view):
    """Coincident link endpoints (span == 0) must not divide by zero."""
    view = _dupe_view(bare_view, sep=400.0)
    cp = (100.0, 100.0, 100.0, 112.0, 100.0, 112.0, 100.0, 100.0)
    poly = view._link_poly(0, cp, 1.5)
    assert len(poly) == 25
    assert poly[0] == (100.0, 100.0) and poly[-1] == (100.0, 100.0)


def test_paint_links_culls_offscreen_before_poly_and_strokes_only(qapp, bare_view):
    """Off-screen resting links are culled before computing _link_poly, and
    visible resting links are drawn as stroked width buckets with no fills."""
    view = _dupe_view(bare_view, sep=150.0, pairs=2)
    view.clouds[0].dots[1].x = 5000.0
    view.clouds[1].dots[1].x = 5150.0
    view.width = lambda: 600
    view.height = lambda: 600
    view.display_quality = "low"
    view.motion = False
    sprite = QImage(8, 8, QImage.Format_ARGB32_Premultiplied)
    view._synapse_sprite = lambda rr, big: (sprite, 1.0)
    poly_called = []
    orig_poly = view._link_poly

    def spy_poly(n, cp, t):
        poly_called.append(n)
        return orig_poly(n, cp, t)

    view._link_poly = spy_poly
    line_widths = []
    path_calls = []

    class StrokeSpy(QPainter):
        def drawLines(self, lines):
            line_widths.append((self.pen().widthF(), self.brush().style(), len(lines)))
            return super().drawLines(lines)

        def drawPath(self, path):
            path_calls.append(path)
            return super().drawPath(path)

    img = QImage(600, 600, QImage.Format_ARGB32_Premultiplied)
    qp = StrokeSpy(img)
    view._paint_links(qp, 1.0, 0.0, 200.0, 0.0)
    qp.end()
    assert poly_called == [0], f"off-screen link 1 should be culled before _link_poly: {poly_called}"
    assert path_calls == []
    assert len(line_widths) == 3
    assert all(brush == Qt.NoBrush and count > 0 for _w, brush, count in line_widths)
    ws = sorted(w for w, _b, _c in line_widths)
    assert ws[-1] > ws[0]


def test_hover_link_hits_drawn_plasma_synapse(bare_view):
    """_update_hover hits the actual drawn synapse (_poly_point at 0.5) even
    when the plasma wave displaces it away from the plain bezier midpoint."""
    view = _dupe_view(bare_view, sep=500.0, r=5.0, pairs=1)
    view.motion = False
    view.crumb_rects = []
    view.search_open = False
    view.help_open = False
    view._menu_contains = lambda _p: False
    view._bar_hover_name = lambda _p: None
    view._dot_grid = lambda ci, c: (1000.0, {})
    view.panel = None
    view.show_subfolders = True
    view.focus = None
    view.focus_anchor = (0.0, 0.0)
    view.hover_cloud = -1
    view.hover_dot = None
    view.hover_group = None
    view.hover_link = -1
    view.startup_phase = None
    view.width = lambda: 1000
    view.height = lambda: 800
    view._fit = lambda: (1.0, 100.0, 300.0)
    view._now = lambda: 0.0
    cp = view._link_ctrl(0, 1.0, 100.0, 300.0, 0.0)
    poly = view._link_poly(0, cp, 0.0)
    sx, sy = view._poly_point(poly, 0.5)
    bx, by = CloudView._bez(cp, 0.5)
    assert math.hypot(sx - bx, sy - by) > 5.0, "wave must displace the synapse from the plain bezier"
    view.mouse = (sx, sy)
    view._mouse_dirty = True
    view._update_hover()
    assert view.hover_link == 0



def test_abs_joins_the_snapshot_root(bare_view):
    d = Dot("f", "a/b/c.txt", 1, 0)
    bare_view.root_dir = r"C:\data"
    assert bare_view._abs(d) == os.path.join(r"C:\data", "a", "b", "c.txt")
    bare_view.root_dir = "/mnt/data"
    assert bare_view._abs(d) == os.path.join("/mnt/data", "a", "b", "c.txt")


def test_folder_abs_with_and_without_relative_path(bare_view):
    bare_view.root_dir = "/data"
    bare_view.folder_path = ""
    assert bare_view._folder_abs() == "/data"
    bare_view.folder_path = "a/b"
    assert bare_view._folder_abs() == os.path.join("/data", "a", "b")


# --------------------------------------------------------------------------- #
# CloudView._panel_hit: hit testing of the duplicate-action menu               #
# --------------------------------------------------------------------------- #


def test_panel_hit_buttons_and_body(bare_view):
    view = bare_view
    view.panel = {
        "buttons": [(QPointF(300.0, 300.0), 22.0, "keep_left"),
                    (QPointF(500.0, 300.0), 46.0, "close")],
        "body": (QPointF(0.0, 0.0), 24.0),
    }
    assert view._panel_hit(QPointF(305.0, 305.0)) == (True, "keep_left")
    assert view._panel_hit(QPointF(520.0, 300.0)) == (True, "close")
    assert view._panel_hit(QPointF(10.0, 10.0)) == (True, None)   # inside the hub
    assert view._panel_hit(QPointF(900.0, 900.0)) == (False, None)
    # a button is chosen over the body when both contain the point
    view.panel["body"] = (QPointF(300.0, 300.0), 400.0)
    assert view._panel_hit(QPointF(305.0, 305.0)) == (True, "keep_left")


def test_panel_hit_empty_panel(bare_view):
    view = bare_view
    view.panel = {"buttons": []}
    assert view._panel_hit(QPointF(1.0, 1.0)) == (False, None)


def test_duplicate_panel_offers_only_the_move_actions(bare_view):
    """The panel keys are exactly keep_left, keep_right and close: the
    duplicate actions are only the two moves (bin or OS trash)."""
    assert [key for key, _, _ in bare_view.ACTIONS] == \
        ["keep_left", "keep_right", "close"]


# --------------------------------------------------------------------------- #
# CloudView text helpers: _metrics and _elide on Spleen                        #
# --------------------------------------------------------------------------- #


def test_metrics_returns_size_ascent_charwidth_and_caches(bare_view, qapp):
    from duplitree.ui import style
    f = style.font(16)
    m1 = bare_view._metrics(f)
    m2 = bare_view._metrics(f)
    assert m1 == m2
    assert m1 is m2                                  # the cached tuple
    height, ascent, charw = m1
    assert height > 0 and ascent > 0 and charw >= 1
    # a different size is cached separately and reads larger
    m3 = bare_view._metrics(style.font(24))
    assert m3 != m1 and m3[2] > m1[2]


def test_elide_returns_short_text_unchanged(bare_view, qapp):
    from duplitree.ui import style
    f = style.font(16)
    charw = bare_view._metrics(f)[2]
    text = "short name.png"
    width = len(text) * charw                        # exactly enough space
    assert bare_view._elide(f, text, width) == text
    assert bare_view._elide(f, "", width) == ""


def test_elide_middle_elides_long_names(bare_view, qapp):
    from PySide6.QtGui import QFontMetrics
    from duplitree.ui import style
    f = style.font(16)
    charw = bare_view._metrics(f)[2]
    long = "a" * 50
    out = bare_view._elide(f, long, 10 * charw)
    assert out != long
    assert len(out) <= 10                            # at most `fits` characters
    # the elided string carries the marker and fits the width
    assert QFontMetrics(f).horizontalAdvance(out) <= 10 * charw + charw
    # unicode and very long names elide as well
    uni = "ü" * 40
    assert len(bare_view._elide(f, uni, 10 * charw)) <= 10
    huge = "x" * 500
    assert len(bare_view._elide(f, huge, 10 * charw)) <= 10
    # the result is cached per (size, text, char count)
    again = bare_view._elide(f, long, 10 * charw)
    assert again == out
    assert (f.pixelSize(), long, 10) in bare_view.elide_cache


# --------------------------------------------------------------------------- #
# open_folder: an empty scan (no proxies) must not crash                      #
# --------------------------------------------------------------------------- #


@pytest.fixture
def empty_scan_view(qapp, tmp_path):
    """A real CloudView over a scan whose root has no subfolders and no loose
    files: no clouds, no proxies - the case that used to crash the
    aspect-ratio reshape in ``open_folder`` (``max()`` over the empty proxy
    list).  The view is never shown, so no window and no GL context exist;
    the loader thread builds the root scene off the UI thread (F6) and the
    fixture pumps the tick until the handoff installs it, so the tests run on
    the installed scene; the loader is stopped in teardown.
    """
    db = tmp_path / "empty.sqlite"
    con = sqlite3.connect(str(db))
    con.executescript(
        "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT); "
        "CREATE TABLE entries (id INTEGER PRIMARY KEY, name TEXT, path TEXT, "
        "parent_id INTEGER, is_dir INTEGER); "
        "CREATE TABLE stats (entry_id INTEGER PRIMARY KEY, bytes INTEGER, "
        "files INTEGER, subfolders INTEGER); "
        "INSERT INTO meta VALUES ('root', 'empty'); "
        "INSERT INTO entries VALUES (1, 'empty', '', NULL, 1); "
        "INSERT INTO stats VALUES (1, 0, 0, 0)")
    con.commit()
    con.close()
    view = clouds.CloudView(str(db))
    for timer in view.findChildren(QTimer):
        timer.stop()
    deadline = time.time() + 15.0
    while time.time() < deadline and view.folder_id is None:
        view._tick()
        qapp.processEvents()
        time.sleep(0.02)
    assert view.folder_id is not None, "the root scene never installed"
    yield view
    view.loader.stop()


def test_construction_of_a_view_on_an_empty_scan_survives(empty_scan_view):
    """The root scene install over the zero proxies (the aspect-ratio reshape
    of an empty proxy list) must run, not raise ValueError."""
    view = empty_scan_view
    assert view.folder_id == 1
    assert view.clouds == []
    assert view.crumbs == [(1, "empty")]


def test_open_folder_of_an_empty_scan_keeps_going(empty_scan_view, qapp):
    view = empty_scan_view
    view.open_folder(1)      # re-open: the proxy list is still empty
    # The re-open's scene is built on the loader thread: pump its handoff.
    deadline = time.time() + 15.0
    while time.time() < deadline and view.loader.gen < 2:
        view._tick()
        qapp.processEvents()
        time.sleep(0.02)
    assert view.clouds == []
    assert view.crumbs == [(1, "empty")]
    assert view.loader.gen == 2


# --------------------------------------------------------------------------- #
# device-pixel-ratio change: glyph cache invalidation                         #
# --------------------------------------------------------------------------- #


def test_device_pixel_ratio_change_resets_the_glyph_cache(empty_scan_view, qapp):
    """Moving between 1x and 2x monitors leaves the cached glyph images (rendered
    in the old device pixels) unusable: the event must reset the measured ratio
    and clear the cache so the next lookup re-renders at the new ratio."""
    view = empty_scan_view
    img = QImage(8, 8, QImage.Format_ARGB32_Premultiplied)
    view._dpr = 2                                  # a stale measured ratio
    view.glyph_cache = {("hello", 16, 0xFFFFFFFF, 2): img}
    view.event(QEvent(QEvent.Type.DevicePixelRatioChange))
    assert view._dpr == 0, "the cached ratio must be re-measured for the new screen"
    assert view.glyph_cache == {}


def test_other_events_keep_the_glyph_cache(empty_scan_view, qapp):
    view = empty_scan_view
    img = QImage(8, 8, QImage.Format_ARGB32_Premultiplied)
    view._dpr = 2
    view.glyph_cache = {("hello", 16, 0xFFFFFFFF, 2): img}
    view.event(QEvent(QEvent.Type.Paint))
    assert view._dpr == 2
    assert view.glyph_cache == {("hello", 16, 0xFFFFFFFF, 2): img}


# --------------------------------------------------------------------------- #
# text stability (F9-F12): device-pixel snap, whole-size text, elision        #
# freeze, label hysteresis, bounded-LRU label caches                          #
# --------------------------------------------------------------------------- #


def test_device_pixel_snap(bare_view):
    """F9: ``_sn`` rounds a blit position to the nearest *device* pixel: on a 2x
    panel a whole logical-pixel step is two device pixels, so snapping in device
    pixels keeps every label step a full device pixel on any screen (at 1x it is
    a plain whole-pixel snap)."""
    bare_view._dpr = 1
    assert bare_view._sn(12.0) == 12
    assert bare_view._sn(12.4) == 12
    assert bare_view._sn(12.6) == 13
    bare_view._dpr = 2
    assert bare_view._sn(12.1) == 12.0
    assert bare_view._sn(12.3) == 12.5      # half a logical pixel = one device pixel
    assert bare_view._sn(12.9) == 13.0


def test_two_whole_label_sizes_drawn_1_to_1(empty_scan_view):
    """F10: every Spleen size draws 1:1 (TEXT_SCALE is empty), so the on-screen
    text shows in two whole sizes - 16 and 24 - instead of three: the old 12 px
    head face drawn 3:1 read as a 36 px nearest-neighbour face."""
    view = empty_scan_view
    assert CloudView.TEXT_SCALE == {}
    assert view._sc_font == 1 and view._sc_small == 1
    assert view.font_head.pixelSize() == 16     # the breadcrumb; was a 12 px face
    assert view.font.pixelSize() == 16
    assert view.font_small.pixelSize() == 16
    assert view.font_bold.pixelSize() == 24
    sizes = {f.pixelSize() * CloudView.TEXT_SCALE.get(f.pixelSize(), 1)
             for f in (view.font_head, view.font, view.font_small, view.font_bold)}
    assert sizes == {16, 24}


def test_elision_scale_freezes_during_a_navigation(bare_view):
    """F10: while a navigation runs, label elision widths are pinned at the scale
    the navigation started from (the scene's fit for a zoom-in, the inside blend's
    scale for a reverse zoom), so labels keep the text they had at the switch; at
    rest the live camera scale is used."""
    view = bare_view
    view.clouds = []
    view.width = lambda: 1920
    view.height = lambda: 1080
    assert view._label_s(1.7) == 1.7
    # zoom in: the parent scene sits at its fit while the zoom runs
    view.zoom = (0.0, 0, 1, None, None, None)
    fit = view._fit_all()[0]
    assert view._label_s(0.4) == fit
    assert view._label_s(4.0) == fit
    # reverse zoom: pinned at the inside blend's start scale
    view.zoom = (0.0, 0, -1, (2.5, 10.0, 20.0), None, None)
    assert view._label_s(0.4) == 2.5
    # navigation over: the labels follow the live camera again
    view.zoom = None
    assert view._label_s(0.7) == 0.7


# --------------------------------------------------------------------------- #
# Interruptible navigation (task 71a): a scene request that arrives while the
# loader is parked in its quiet wait, and request-specific scene failures
# --------------------------------------------------------------------------- #


@pytest.fixture
def live_loader(tmp_path):
    """A fresh scanned tree plus a fresh Loader thread, for the
    interruptible-navigation tests (the module-scoped harness stays idle for
    the other loader tests); the thread is stopped in the teardown."""
    root = tmp_path / "nav"
    (root / "a").mkdir(parents=True)
    (root / "a" / "f.bin").write_bytes(b"x" * 1000)
    (root / "b.bin").write_bytes(b"x" * 500)
    db = str(tmp_path / "nav.sqlite")
    scan(str(root), db).close()
    out = queue.Queue()
    loader = Loader(db, out)
    loader.start()
    with closing(sqlite3.connect(ro_uri(db), uri=True)) as con:
        root_id = con.execute("SELECT id FROM entries WHERE path = ''").fetchone()[0]
    yield loader, out, root_id
    loader.stop()
    loader.join(timeout=10)
    assert not loader.is_alive()


def _park_cell_job(loader, out, root_id) -> None:
    """Park one cell job inside the loader's quiet wait, as a running
    navigation would: quiet clear, first already spent, job picked up."""
    wall = time.monotonic() + 10.0
    while loader.db_open_ms is None and time.monotonic() < wall:
        time.sleep(0.01)
    _label, scene = prepare_root(loader.db, 1280, 800)
    assert scene.clouds
    loader.first = False
    loader.quiet.clear()
    loader.jobs.put((loader.gen, 0, scene.clouds[0], 10, scene.row[4], root_id))
    time.sleep(0.2)      # the thread picks the job up and enters the quiet wait


def test_scene_request_interrupts_a_parked_cell_job(live_loader):
    """A scene request that arrives while a cell job is parked in the quiet
    wait is serviced promptly (well under the old 2.0 s wait), the cell work
    stays paused until the animation is over, and it then resumes and
    delivers (task 71a regression)."""
    loader, out, root_id = live_loader
    _park_cell_job(loader, out, root_id)
    assert out.empty()      # the cell job is parked, it has not run
    t0 = time.monotonic()
    loader.request_scene(1, loader.gen, root_id, "nav", None, 1280, 800, None)
    seq, built = loader.scene_out.get(timeout=30)
    elapsed = time.monotonic() - t0
    assert seq == 1
    assert built.row[0] == root_id
    assert elapsed < 0.5        # the old code paid the full 2.0 s quiet wait
    assert not loader.quiet.is_set()   # the animation is still playing
    assert out.empty()               # the cell work is still paused
    loader.quiet.set()               # the animation is over
    gen, idx, dots, _hull, _groups = out.get(timeout=30)
    assert (gen, idx) == (loader.gen, 0)
    assert dots                # the parked job resumed and its cells were delivered
    assert loader.is_alive()


def test_stop_wakes_a_parked_cell_job_promptly(live_loader):
    """A stop that arrives while a cell job is parked in the quiet wait ends
    the worker at once (it never waits out the old 2.0 s timeout)."""
    loader, out, root_id = live_loader
    _park_cell_job(loader, out, root_id)
    t0 = time.monotonic()
    loader.stop()
    loader.join(timeout=10)
    assert not loader.is_alive()
    assert time.monotonic() - t0 < 1.0


def test_scene_failure_keeps_the_worker_alive_for_the_retry(live_loader):
    """A scene request that fails (the folder is gone) reports the failure on
    the scene channel tagged with its request number; the worker stays alive
    and the next valid request is serviced (the fatal result channel is
    reserved for the worker exiting)."""
    loader, out, root_id = live_loader
    loader.request_scene(1, loader.gen, 999999, "nav", None, 1280, 800, None)
    seq, built = loader.scene_out.get(timeout=30)
    assert seq == 1
    assert isinstance(built, BaseException)
    assert loader.is_alive()          # a request error is not a worker death
    assert out.empty()                # the failure did not use the result channel
    loader.request_scene(2, loader.gen, root_id, "nav", None, 1280, 800, None)
    seq, built = loader.scene_out.get(timeout=30)
    assert seq == 2
    assert built.row[0] == root_id


def _view_on_nav_tree(qapp, tmp_path):
    """A CloudView over a small scanned tree (folder a, one file), its frame
    timers stopped; the root scene is pumped in on manual ticks."""
    root = tmp_path / "arch"
    (root / "a").mkdir(parents=True)
    (root / "a" / "f.bin").write_bytes(b"x" * 1000)
    db = str(tmp_path / "arch.sqlite")
    scan(str(root), db).close()
    v = clouds.CloudView(db)
    for timer in v.findChildren(QTimer):
        timer.stop()
    v.resize(1280, 800)
    wall = time.time() + 15.0
    while v.folder_id is None and time.time() < wall:
        v._tick()
        qapp.processEvents()
        time.sleep(0.02)
    assert v.folder_id is not None, "the root scene never installed"
    with closing(sqlite3.connect(ro_uri(db), uri=True)) as con:
        a_id = con.execute("SELECT id FROM entries WHERE path = 'a'").fetchone()[0]
    return v, a_id, db


def test_view_drops_a_stale_scene_failure_and_installs_the_new_scene(qapp, tmp_path):
    """A scene failure from a superseded request is discarded by the handoff
    drain; the newer request's scene installs as usual (task 71a)."""
    v, _a_id, db = _view_on_nav_tree(qapp, tmp_path)
    try:
        with closing(sqlite3.connect(ro_uri(db), uri=True)) as con:
            a_id = con.execute("SELECT id FROM entries WHERE path = 'a'").fetchone()[0]
            scene_a = read_folder(con, a_id, "arch", MAX_CLOUDS)
            layout_clouds(scene_a.clouds, scene_a.row[4],
                          1280 - 2 * CloudView.MARGIN,
                          800 - CloudView.HEAD - CloudView.FOOT - CloudView.LABEL)
        gen0 = v.loader.gen
        # A failure from the superseded request (seq 1), then the newer scene (seq 2).
        v._scene_seq = 2
        v.loader.scene_out.put((1, RuntimeError("the folder is gone")))
        v.loader.scene_out.put((2, scene_a))
        v._tick()
        assert v.folder_id == a_id            # the newer scene installed
        assert v.loader.gen == gen0 + 1
        assert v._scene_seq == 0 and v._scene_in is None and v._pending_nav is None
        assert v.loader.is_alive()            # the stale failure touched nothing
    finally:
        v.loader.stop()
        v.close()


def test_view_unwinds_a_failed_scene_and_still_navigates(qapp, tmp_path):
    """The destination scene of a running navigation fails: the view unwinds
    exactly that navigation (pending handoff, zoom), keeps its current
    scene, keeps the loader worker alive, and the next navigation completes
    on the same worker (task 71a)."""
    v, a_id, db = _view_on_nav_tree(qapp, tmp_path)
    try:
        v.navigate(a_id)                    # arm the zoom-in and its scene request
        assert v.zoom is not None
        # The destination build fails, as the loader thread reports it on the
        # scene channel (the loader is stopped, so nothing races the injection).
        v.loader.stop()
        v.loader.scene_out.put((v._scene_seq, RuntimeError("the folder is gone")))
        v._tick()
        assert v.zoom is None               # the failed zoom is unwound
        assert v._pending_nav is None and v._scene_in is None
        assert v.folder_id != a_id          # the view keeps its current scene
        assert v.toast is not None
        # The view keeps working: a fresh worker (a stopped thread cannot be
        # restarted; a real recoverable failure leaves the same worker alive,
        # see test_scene_failure_keeps_the_worker_alive_for_the_retry) serves
        # the next scene request and the navigation runs to its end.
        v.loader = Loader(db, v.results)
        v.loader.start()
        v.navigate(a_id)
        wall = time.time() + 30.0
        while v.folder_id != a_id and time.time() < wall:
            v._tick()
            qapp.processEvents()
            time.sleep(0.02)
        assert v.folder_id == a_id
    finally:
        v.loader.stop()
        v.close()


def test_navigate_is_rejected_after_a_terminal_loader_failure(qapp, tmp_path):
    """After the loader worker exits terminally, a further click is rejected
    before it touches the history stacks or the camera: no zoom, no pending
    navigation, no scene request (the view rests on its scene)."""
    v, a_id, _db = _view_on_nav_tree(qapp, tmp_path)
    try:
        v.results.put((v.loader.gen, -1, RuntimeError("unreadable snapshot"), 0.0, []))
        v._tick()                           # the fatal result channel
        v.loader.join(timeout=10)
        assert not v.loader.is_alive()
        assert v._loader_dead
        n_back = len(v.back_stack)
        v.navigate(a_id)
        assert v.zoom is None
        assert len(v.back_stack) == n_back
        assert v._scene_seq == 0 and v._scene_in is None and v._pending_nav is None
    finally:
        v.loader.stop()
        v.close()


# --------------------------------------------------------------------------- #
# Task 93 + 118a: the zoom-in landing - the picture never fades over the      #
# empty child scene, the tint crossfades                                      #
# --------------------------------------------------------------------------- #


def _landing_morph_view(qapp, tmp_path, monkeypatch, t0: float):
    """A real view on the nav tree with its loader stopped and a hand-built
    landing morph: one unloaded child cloud, the picture waiting (fade=None)
    for the child's first delivery, the clock driven by the test."""
    v, _a_id, _db = _view_on_nav_tree(qapp, tmp_path)
    v.loader.stop()
    v.loader.join(timeout=10)
    while not v.results.empty():
        v.results.get_nowait()
    clock = {"now": t0}
    monkeypatch.setattr(clouds.time, "monotonic", lambda: clock["now"])
    v.zoom = v.morph = None
    v.glow.clear()
    v.glow_t = t0                      # the fake clock must not jump the glow easing
    v.clouds = [Cloud(1, "k", "k", 100, 1, 0, "dir")]
    v.morph = (t0, None, (1.0, 0.0, 0.0), CloudView.MORPH_WAIT_FIRST, None)
    return v, clock


def test_landing_morph_waits_for_the_first_delivery(qapp, tmp_path, monkeypatch):
    """The landing's picture must never fade over the empty child scene: the
    morph keeps fade=None until a child cloud is loaded, then the fade starts
    at once - and the safety cap starts it even without a delivery, at the
    latest MORPH_WAIT_MAX_S after the morph was created."""
    v, clock = _landing_morph_view(qapp, tmp_path, monkeypatch, 1000.0)
    try:
        v._tick()
        assert v.morph[4] is None                 # nothing delivered: the picture stays opaque
        clock["now"] = 1000.0 + CloudView.MORPH_WAIT_MAX_S - 0.01
        v._tick()
        assert v.morph[4] is None                 # the cap has not been reached yet
        clock["now"] = 1000.0 + CloudView.MORPH_WAIT_MAX_S + 0.01
        v._tick()
        assert v.morph[4] == clock["now"]         # the cap starts the fade
        # A fresh picture: the first delivery installed starts the fade at once.
        v.morph = (1000.0, None, (1.0, 0.0, 0.0), CloudView.MORPH_WAIT_FIRST, None)
        clock["now"] = 1000.2
        v.clouds[0].loaded = True
        v._tick()
        assert v.morph[4] == 1000.2
        # Once the fade runs, it ends after MORPH_S like every other morph.
        clock["now"] = 1000.2 + CloudView.MORPH_S
        v._tick()
        assert v.morph is None
    finally:
        v.close()


def test_first_delivery_after_landing_glides_without_jumping(qapp, tmp_path, monkeypatch):
    """A growing first cell delivery arriving after the flight has landed must
    glide the resting camera, the grown cloud's radius and the relaxed sibling
    homes smoothly instead of snapping them in a single frame."""
    v, clock = _landing_morph_view(qapp, tmp_path, monkeypatch, 1000.0)
    try:
        v.resize(2560, 1371)
        big = Cloud(10, "big", "a/big", 900, 10, 1, "dir",
                    x=-40.0, y=0.0, hx=-40.0, hy=0.0, r=725.0, pack=725.0)
        side = Cloud(11, "side", "a/side", 100, 2, 0, "dir",
                     x=880.0, y=-40.0, hx=880.0, hy=-40.0, r=65.0, pack=65.0)
        v.clouds = [big, side]
        v.loader.scene = v.clouds
        v.sim_t = clock["now"]
        v._rest_cam = None
        fit0 = v._fit_all()
        v.morph = (clock["now"], None, fit0, CloudView.MORPH_WAIT_FIRST, None)
        # Seed resting state over two quiet frames before the first delivery arrives.
        for _ in range(2):
            clock["now"] += 1.0 / 60.0
            v._tick()
        assert v._fit() == fit0

        def screen_of():
            s, ox, oy = v._fit()
            return [(ox + c.x * s, oy + c.y * s, c.r * s) for c in v.clouds]

        prev = screen_of()
        # First delivery grows `big` and pushes `side`'s home outward.
        grown_hull = 840.0
        new_homes = [(-46.0, 0.0), (948.0, -46.0)]
        v.loader.settled[v.loader.gen, 0] = new_homes
        dot = Dot("payload.bin", "a/big/payload.bin", 900, 0, x=0.0, y=0.0, r=100.0)
        v.results.put((v.loader.gen, 0, [dot], grown_hull, []))

        clock["now"] += 1.0 / 60.0
        v._tick()
        assert big.loaded is True
        assert v.morph[4] == clock["now"]         # waiting morph released on first delivery
        fit1 = v._fit_all()
        assert fit1[0] < fit0[0] * 0.9            # scene bounds actually grew

        # On the delivery frame itself: camera and clouds must not snap.
        cam1 = v._fit()
        assert abs(cam1[0] - fit0[0]) < 0.2 * abs(fit1[0] - fit0[0])
        cur = screen_of()
        step1 = max(math.hypot(x - px, y - py) + abs(r - pr)
                    for (x, y, r), (px, py, pr) in zip(cur, prev))
        assert step1 < 3.0, f"delivery frame jumped {step1:.2f} px"

        # Glide to rest over ~1.5 s at 60 fps: continuous steps, exact final settle.
        prev = cur
        worst_step = step1
        for _ in range(90):
            clock["now"] += 1.0 / 60.0
            v._tick()
            cur = screen_of()
            step = max(math.hypot(x - px, y - py) + abs(r - pr)
                       for (x, y, r), (px, py, pr) in zip(cur, prev))
            worst_step = max(worst_step, step)
            prev = cur
        assert worst_step < 5.0, f"peak resting step {worst_step:.2f} px too large"
        assert v._fit() == fit1
        assert close(big.r, grown_hull, 1e-3) and big.pack == grown_hull
        assert close(side.x, new_homes[1][0], 0.5) and close(side.y, new_homes[1][1], 0.5)
    finally:
        v.close()


def test_tint_crossfades_when_a_delivery_brings_it(bare_view, monkeypatch):
    """A cloud painted while grey that then receives its tint (the first
    loader delivery) crossfades grey -> tint over TINT_FADE_S; a cloud that
    already had its tint when it was first painted (a way-back install) uses
    blend 1.0 at once."""
    view = bare_view
    view._tint_grey = set()
    view._tint_onset = {}
    t_start = t0 = 1000.0
    monkeypatch.setattr(clouds.time, "monotonic", lambda: t0)
    c = Cloud(1, "jpg", "a", 100, 1, 0, "dir")
    c.tint = None
    assert view._tint_blend(c) == 1.0             # grey: the target is neutral anyway
    c.tint = QColor(200, 80, 60)
    assert view._tint_blend(c) == 0.0             # the tint just arrived: fully grey
    t0 = t_start + CloudView.TINT_FADE_S / 2
    assert abs(view._tint_blend(c) - 0.5) < 1e-9
    t0 = t_start + CloudView.TINT_FADE_S * 1.01   # past the fade (exact-float safe)
    assert view._tint_blend(c) == 1.0             # the crossfade is over
    assert view._tint_grey == set() and view._tint_onset == {}
    # a cloud painted with its tint from the start never fades
    c2 = Cloud(2, "png", "b", 100, 1, 0, "dir")
    c2.tint = QColor(60, 90, 200)
    assert view._tint_blend(c2) == 1.0


def test_elide_cache_evicts_oldest_not_whole(bare_view, qapp):
    """F12: the elide cache is a bounded LRU - overflow drops the oldest entries
    (never the whole cache) and a hit refreshes an entry's recency, so a zoom
    through a big group cannot turn the next frame's labels cold."""
    from duplitree.ui import style
    view = bare_view
    view.ELIDE_CAP = 6
    view.ELIDE_EVICT = 2
    f = style.font(16)
    charw = view._metrics(f)[2]
    width = 10 * charw
    names = [f"very_long_name_number_{i:02d}_final_v2_master_take.bin" for i in range(10)]
    for nm in names:
        view._elide(f, nm, width)
    assert len(view.elide_cache) == 6
    keys = {k[1] for k in view.elide_cache}
    assert names[0] not in keys and names[1] not in keys    # the oldest were dropped
    assert names[5] in keys and names[9] in keys            # the newest are kept
    # a hit refreshes recency: the hit entry survives the next overflow
    view._elide(f, names[5], width)
    view._elide(f, "another_long_name_final_v2_master_take.bin", width)
    keys = {k[1] for k in view.elide_cache}
    assert names[5] in keys
    assert names[6] not in keys      # the now-oldest entry was evicted instead


def test_glyph_cache_evicts_oldest_not_whole(empty_scan_view):
    """F12: the glyph cache is a bounded LRU as well - overflow drops the oldest
    images, never the whole cache."""
    from duplitree.ui import theme
    view = empty_scan_view
    view.GLYPH_CAP = 5
    view.GLYPH_EVICT = 1
    color = theme.color("text")
    font = view.font_small
    texts = [f"glyph line number {i:02d} final master" for i in range(8)]
    for t in texts:
        view._glyphs(t, font, color, 1)
    assert len(view.glyph_cache) <= 5
    keys = {k[0] for k in view.glyph_cache}
    assert texts[0] not in keys and texts[1] not in keys
    assert texts[7] in keys
    # a hit refreshes recency
    assert view._glyphs(texts[3], font, color, 1) is not None
    view._glyphs(texts[7] + " extra", font, color, 1)
    keys = {k[0] for k in view.glyph_cache}
    assert texts[3] in keys


def test_file_label_hysteresis_and_ramp(empty_scan_view):
    """F11: the file-label on state runs a hysteresis band - it commits above
    22 px and leaves only once the opacity ramp has faded the label out at 16 px
    - so a dot crossing the gate while the camera moves cannot toggle its label
    off and on; re-committing needs to pass the on gate again."""
    from PySide6.QtGui import QPainter
    view = empty_scan_view
    view.resize(1200, 800)
    dot = Dot(name="a" * 40, path="/a", size=100, cat=0, x=0.0, y=0.0, r=10.0, g=1)
    c = Cloud(id=7, name="folder", path="/f", bytes=10 ** 6, files=1, folders=0,
              kind="dir", x=0.0, y=0.0, r=1.0, dots=[dot])
    c.loaded_t = -100.0
    view.clouds = [c]
    view.glow = {("g", 0, 1): 1.0}
    view.motion = False
    # the image must outlive the painter (PySide6 deletes the C++ QImage with its
    # wrapper, which would leave the painter on freed memory); a temp here crashes
    img = QImage(1200, 800, QImage.Format_ARGB32)
    qp = QPainter(img)

    def paint(rr: float) -> None:
        # the dot sits at the window centre; s = rr / d.r puts it at radius rr
        view._paint_file_labels(qp, rr / dot.r, 600.0, 400.0, 0.0, 1.0)

    # uncommitted dot inside the band: a faint pre-ghost, not committed
    paint(21.0)
    assert id(dot) not in view._file_label_on
    # crossing the on gate commits it
    paint(23.0)
    assert view._file_label_on.get(id(dot)) is True
    # the band below the gate: the committed state (and the label) survives
    paint(21.0)
    assert view._file_label_on.get(id(dot)) is True
    # the committed label fades through the band down to the ramp floor
    paint(17.0)
    assert view._file_label_on.get(id(dot)) is True
    # at the ramp floor the label is fully faded out: only now does it decommit
    paint(15.0)
    assert id(dot) not in view._file_label_on
    # re-committing needs to pass the on gate again (the hysteresis)
    paint(21.0)
    assert id(dot) not in view._file_label_on
    paint(24.0)
    assert view._file_label_on.get(id(dot)) is True
    qp.end()


def test_cloud_label_cull_band_hysteresis(qapp):
    """F11: a cloud label line enters once 50 px of it are on screen and keeps
    painting until it sits 70 px outside, so the cull edge passing the label
    cannot toggle it off and on within a few frames."""
    from duplitree.ui import theme
    view = CloudView.__new__(CloudView)
    view.width = lambda: 1920
    view.height = lambda: 1080
    view._dpr = 1
    view.font = clouds.spleen(16)
    view.font_small = clouds.spleen(16)
    view._sc_font = CloudView.TEXT_SCALE.get(view.font.pixelSize(), 1)
    view._sc_small = CloudView.TEXT_SCALE.get(view.font_small.pixelSize(), 1)
    view.metrics_cache = {}
    view.elide_cache = {}
    view.glyph_cache = {}
    view.total = 1
    theme.color("white")      # make sure the theme is loaded
    c = Cloud(1, "long folder name that gets elided", "/f", 10 ** 9, 100, 0, "dir")
    c.r = 100.0
    # Walk the cloud across the left screen edge at s = 1: the label's name line
    # spans cx - 110 .. cx + 110 (width = c.r * 2.2 = 220, centred on cx), and
    # the left cull band is at -50 px (enter) / -70 px (leave).  cx = 1920 - 2*x:
    #   x =  480 -> cx =  960: comfortably on screen
    #   x = 1040 -> cx = -160: right edge exactly at the enter band
    #   x = 1045 -> cx = -170: 60 px past the edge: out of the enter band, but
    #                     still inside the 20 px leave margin
    #   x = 1060 -> cx = -200: 70 px past: outside even the leave band
    def name_visible(x: float) -> bool:
        part = view._cloud_label_part(c, 1.0, 1920.0 - 2 * x, 534.0, 1920, 1080)
        return len(part) > 2 and part[4] is not None
    # well inside: the first sighting paints the name line
    assert name_visible(480.0)
    # 60 px past the edge: outside the enter band, but the label was on, so the
    # leave margin keeps it painted (no toggle at the band edge)
    assert name_visible(1045.0)
    # 70 px past: outside even the leave band -> culled
    assert not name_visible(1060.0)
    # back to 60 px past: a fresh sighting must pass the tighter enter band ->
    # still culled (the hysteresis), and
    assert not name_visible(1045.0)
    # back on screen: painted again
    assert name_visible(480.0)


# --------------------------------------------------------------------------- #
# duplicate grouping on a scanned temp tree: hard links and renamed copies    #
# --------------------------------------------------------------------------- #


def build_dupe_view(qapp, tmp_path, contents, links):
    """A CloudView over a freshly scanned temp folder.

    ``contents`` maps file name to exact bytes; each ``(link, target)`` in
    ``links`` is hard-linked onto the target with ``os.link`` (NTFS).  The
    loader thread and the fingerprint worker run exactly as in the app.
    """
    root = tmp_path / "dupe"
    root.mkdir()
    for name, data in contents.items():
        (root / name).write_bytes(data)
    for link, target in links:
        os.link(str(root / target), str(root / link))
    db = str(tmp_path / "dupe.sqlite")
    snap = scan(str(root), db)
    snap.close()
    view = CloudView(db)
    return view, str(root)


def wait_dupe_state(view, qapp, root, names, groups, waste, timeout=30.0):
    """Pump events until every named file has its fingerprint and the header
    reports the expected group/waste totals (both the print worker and the
    tick that rebuilds the groups run in the background, like in the app)."""
    keys = [os.path.join(root, n) for n in names]
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        qapp.processEvents()
        if (all(view.prints.get(k) is not None for k in keys)
                and view.dupe_groups == groups and view.dupe_waste == waste):
            return
    missing = [n for k, n in zip(keys, names) if view.prints.get(k) is None]
    raise AssertionError(f"timeout waiting for {groups} groups / {waste} B: "
                         f"groups={view.dupe_groups} waste={view.dupe_waste} "
                         f"missing fingerprints={missing}")


def stop_dupe_view(view):
    view.loader.stop()
    for timer in view.findChildren(QTimer):
        timer.stop()
    view.close()


@pytest.mark.parametrize(
    "action, change",
    [("keep_left", False), ("keep_left", True), ("keep_right", False), ("keep_right", True)],
)
def test_duplicate_panel_journals_removal_and_recovers_failed_actions(qapp, tmp_path, monkeypatch, action, change):
    data = b"x" * (2 * MB)
    view, root = build_dupe_view(qapp, tmp_path, {"a.bin": data, "b.bin": data}, [])
    try:
        wait_dupe_state(view, qapp, root, ["a.bin", "b.bin"], 1, len(data))
        view._open_panel(0)
        panel = view.panel
        deadline = time.monotonic() + 5.0
        while panel["status"] == "verify" and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.005)
        assert panel["status"] == "same"
        left, right = (f["path"] for f in panel["files"])
        keeper, victim = (left, right) if action == "keep_left" else (right, left)
        if change:
            with open(keeper, "wb") as stream:
                stream.write(b"y" * len(data))
        view._panel_click(action)
        view._panel_click(action)
        view._file_job[0].result(timeout=5)
        view._poll_file_job()
        if change:
            assert panel["status"] == "error"
            assert not view.removal_undo
        else:
            assert panel["status"] == "done" and not os.path.exists(victim)
            assert os.path.exists(keeper)
            journal, _ = view.removal_undo[-1]
            with open(journal, encoding="utf-8") as stream:
                assert '"bin"' in stream.read()
            view._undo_last_removal()
            view._file_job[0].result(timeout=5)
            view._poll_file_job()
            assert not view.removal_undo
        with open(victim, "rb") as stream:
            assert stream.read() == data
    finally:
        stop_dupe_view(view)


@pytest.mark.parametrize(
    "action, change",
    [("keep_left", False), ("keep_right", False), ("keep_right", True)],
)
def test_duplicate_panel_bin_off_uses_os_trash_and_rechecks_bytes(qapp, tmp_path, monkeypatch, action, change):
    """With the Duplitree bin off, keep_left / keep_right re-verify bytes and
    send the victim to OS trash (no Duplitree journal / undo entry)."""
    from duplitree import trash

    data = b"x" * (2 * MB)
    trashed: list[str] = []
    monkeypatch.setattr(shortcuts, "bin_use", lambda: False)
    monkeypatch.setattr(trash, "send_to_trash", lambda paths: trashed.extend(paths))
    view, root = build_dupe_view(qapp, tmp_path, {"a.bin": data, "b.bin": data}, [])
    try:
        wait_dupe_state(view, qapp, root, ["a.bin", "b.bin"], 1, len(data))
        view._open_panel(0)
        panel = view.panel
        deadline = time.monotonic() + 5.0
        while panel["status"] == "verify" and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.005)
        assert panel["status"] == "same"
        left, right = panel["files"]
        keeper, victim = (left, right) if action == "keep_left" else (right, left)
        if change:
            with open(keeper["path"], "wb") as stream:
                stream.write(b"y" * len(data))
        view._panel_click(action)
        view._panel_click(action)
        view._file_job[0].result(timeout=5)
        view._poll_file_job()
        assert not view.removal_undo
        if change:
            assert panel["status"] == "error"
            assert trashed == []
            assert victim["dot"].gone == ""
        else:
            assert panel["status"] == "done"
            assert len(trashed) == 1
            assert os.path.samefile(trashed[0], victim["path"])
            assert victim["dot"].gone == "trash"
            assert keeper["dot"].gone == ""
    finally:
        stop_dupe_view(view)


def test_recorder_preserves_existing_run_directory(tmp_path, monkeypatch):
    from tools import record_frames

    monkeypatch.setattr(record_frames._time, "strftime", lambda _: "run-20261202-120000")
    first = record_frames.fresh_run_dir(tmp_path)
    (first / "summary.txt").write_text("first run", encoding="utf-8")
    second = record_frames.fresh_run_dir(tmp_path)
    assert second != first and second.is_dir()
    assert (first / "summary.txt").read_text(encoding="utf-8") == "first run"


def test_recorder_reports_a_missing_offscreen_framebuffer():
    from types import SimpleNamespace
    from tools.record_frames import gl_strings, to_array

    with pytest.raises(RuntimeError, match="offscreen OpenGL framebuffer unavailable"):
        to_array(QImage())
    view = SimpleNamespace(context=lambda: SimpleNamespace(isValid=lambda: False))
    assert gl_strings(view) == ("(no context)", "")


def test_two_hard_links_of_one_file_form_no_group(qapp, tmp_path):
    """Hard links share one file identity: they use the space once, so a pair
    of them is not a duplicate group (no links, 0 waste)."""
    data = b"a" * (2 * MB)
    view, root = build_dupe_view(qapp, tmp_path, {"x.bin": data}, [("y.bin", "x.bin")])
    try:
        wait_dupe_state(view, qapp, root, ["x.bin", "y.bin"], 0, 0)
        assert view.links == []                      # no link lines
    finally:
        stop_dupe_view(view)


def test_hard_link_pair_plus_real_copy_is_one_group(qapp, tmp_path):
    """a.bin and b.bin are one file (hard links); c.bin is a real copy.  One
    group, waste = (2 identities - 1) * size."""
    data = b"b" * (2 * MB)
    view, root = build_dupe_view(qapp, tmp_path, {"a.bin": data, "c.bin": data},
                                 [("b.bin", "a.bin")])
    try:
        wait_dupe_state(view, qapp, root, ["a.bin", "b.bin", "c.bin"], 1, 2 * MB)
        assert view.dupe_waste == 2 * MB             # identities, not paths: 1 * size
        assert len(view.links) == 1                  # one link between the two identities
        _, _, _, _, size = view.links[0]
        assert size == 2 * MB
    finally:
        stop_dupe_view(view)


def test_renamed_copies_are_found_by_size_alone(qapp, tmp_path):
    """Candidates match by size (and fingerprint), not by name: two byte-identical
    files under different names are one group."""
    data = b"c" * (2 * MB)
    view, root = build_dupe_view(qapp, tmp_path, {"p.bin": data, "q.dat": data}, [])
    try:
        wait_dupe_state(view, qapp, root, ["p.bin", "q.dat"], 1, 2 * MB)
        assert len(view.links) == 1
    finally:
        stop_dupe_view(view)


def test_same_size_different_content_forms_no_group(qapp, tmp_path):
    """Equal size is only a candidate: differing fingerprints split the files,
    so different content never becomes a group."""
    view, root = build_dupe_view(qapp, tmp_path,
                                 {"r.bin": b"d" * (2 * MB), "s.bin": b"e" * (2 * MB)}, [])
    try:
        wait_dupe_state(view, qapp, root, ["r.bin", "s.bin"], 0, 0)
        assert view.links == []
    finally:
        stop_dupe_view(view)


def test_go_back_and_forward_do_not_mutate_history_when_loader_dead(qapp):
    """After a terminal loader failure, go_back/go_forward must reject before
    popping or pushing history stacks, and _scene_failed must restore saved
    history and clear the in-flight navigation state."""
    view = CloudView.__new__(CloudView)
    view._loader_dead = True
    view.loader = None
    view.folder_id = 20
    view.zoom = None
    view.back_stack = [10]
    view.fwd_stack = [30]
    view.go_back()
    view.go_forward()
    assert view.back_stack == [10]
    assert view.fwd_stack == [30]

    # Recoverable scene failure restores history and clears navigation/bar flags.
    view._loader_dead = False
    view.width = lambda: 1200
    view._nav_hist_saved = ([10], [30])
    view.back_stack = [10, 20]
    view.fwd_stack = []
    view.zoom = ("in-flight",)
    view._pending_nav = ("arrive",)
    view._scene_in = object()
    view._bar_keep = True
    view.bar_pending = ("dummy",)
    view._scene_failed(RuntimeError("missing folder"))
    assert view.back_stack == [10]
    assert view.fwd_stack == [30]
    assert view.zoom is None
    assert view._pending_nav is None and view._scene_in is None
    assert view._bar_keep is False
    assert view.bar_pending is None


def test_stale_cell_job_does_not_clobber_first_flag(tmp_path):
    """An obsolete-generation cell job dequeued while quiet is clear must be
    dropped immediately without clearing loader.first for the new generation."""
    root = tmp_path / "stale"
    root.mkdir()
    (root / "a.bin").write_bytes(b"x" * 1024)
    db = str(tmp_path / "stale.sqlite")
    snap = scan(str(root), db)
    snap.close()
    out = queue.Queue()
    loader = clouds.Loader(db, out)
    loader.gen = 2
    loader.first = True
    loader.quiet.clear()
    stale_cloud = Cloud(1, "old", "/old", 1024, 1, 0, "dir")
    # Enqueue a stale generation-1 cell job followed by a stop sentinel.
    loader.jobs.put((1, 0, stale_cloud, 0, 1024, 1))
    loader.jobs.put(None)
    loader.start()
    loader.join(timeout=5.0)
    assert not loader.is_alive()
    assert loader.first is True
    assert out.empty()


# --------------------------------------------------------------------------- #
# Inhomogeneous, file-size-representative dust specks (task 72a)               #
# --------------------------------------------------------------------------- #


def test_dust_specks_are_size_representative_and_inhomogeneous():
    """Each speck gets a size scale from the pool's mean file size (log scale:
    ~4 KiB -> 0.70, ~64 KiB -> 0.95, ~1 MiB -> 1.25, 16 MiB+ -> ~1.50,
    zero-byte files -> 0.60) plus a heavy-tailed organic factor, so a
    10 MB/file pool yields clearly larger grains than a 1 KB/file pool, most
    grains stay fine while a few stand out, and the layout is deterministic
    per path. The extension byte totals tilt the mean, so large media files
    in a mixed pool get bigger grains than tiny text files."""
    small = Dot("1,000 smaller files", "", 1000 * 1024, OTHER, dust=1000)
    big = Dot("1,000 smaller files", "", 1000 * 10 * MB, OTHER, dust=1000)
    Loader._dust_specks(small, Counter({"dat": 1000}), "p/small")
    Loader._dust_specks(big, Counter({"dat": 1000}), "p/big")

    for d in (small, big):
        assert d.speck_sizes and len(d.speck_sizes) == len(d.specks)
        assert min(d.speck_sizes) >= 0.45 and max(d.speck_sizes) <= 2.35
        # inhomogeneous: the largest grain stands well beyond the smallest
        assert max(d.speck_sizes) / min(d.speck_sizes) >= 1.8
    assert statistics.median(big.speck_sizes) > statistics.median(small.speck_sizes)

    # Deterministic per path: rebuilding from the same seed reproduces the
    # layout, the size scales and the extension assignment.
    rebuilt = Dot("1,000 smaller files", "", 1000 * 1024, OTHER, dust=1000)
    Loader._dust_specks(rebuilt, Counter({"dat": 1000}), "p/small")
    assert rebuilt.specks == small.specks
    assert rebuilt.speck_sizes == small.speck_sizes
    assert rebuilt.speck_extensions == small.speck_extensions

    # Extension byte totals tilt the pool's mean file size.
    media = Dot("200 smaller files", "", 200 * 32 * 1024, OTHER, dust=200)
    text = Dot("200 smaller files", "", 200 * 32 * 1024, OTHER, dust=200)
    Loader._dust_specks(media, Counter({"jpg": 200}), "p/media",
                        ext_bytes=Counter({"jpg": 200 * MB}))
    Loader._dust_specks(text, Counter({"txt": 200}), "p/text",
                        ext_bytes=Counter({"txt": 200 * 1024}))
    assert statistics.median(media.speck_sizes) > statistics.median(text.speck_sizes)


def test_dot_rows_carry_speck_scale_and_upload_preserves_it():
    """SPECK rows carry the per-speck size scale in column 8 with an alpha
    that varies with the grain size (small dust is airier), FILE/NUCLEUS/DUST
    rows keep 0.0 there, and _upload_dot_rows refreshes the hover glow on
    every non-speck row without overwriting the specks' size scales."""
    import numpy as np

    from duplitree.ui import gpu
    from duplitree.ui.cloud_paint import CloudPaint
    from duplitree.ui.cloud_loader import dot_rows

    dust = Dot("100 smaller files", "", 100 * 1024, OTHER, dust=100)
    dust.x, dust.y, dust.phase, dust.r = 1.0, 2.0, 0.25, 30.0
    dust.px, dust.py = 0.1, -0.2
    Loader._dust_specks(dust, Counter({"dat": 100}), "p/rows")
    file = Dot("f.bin", "p/f.bin", 10, OTHER)
    file.x, file.y, file.phase, file.r = 5.0, -3.0, 0.1, 8.0
    cloud = Cloud(None, "c", "", 0, 0, 0, "loose")
    cloud.dots = [file, dust]
    cloud.groups = []

    rows, _bx, _by, owner = dot_rows(cloud.dots)
    kind = rows[:, 3]
    speck_idx = [i for i in range(len(rows)) if kind[i] == gpu.SPECK]
    assert len(speck_idx) == len(dust.speck_sizes)
    for row, (_u, _angle), sz in zip(speck_idx, dust.specks, dust.speck_sizes):
        assert rows[row, 8] == pytest.approx(sz, rel=1e-6)
        assert rows[row, 7] == pytest.approx(
            min(0.94, 0.56 + 0.32 * min(1.0, sz / 1.8)), rel=1e-6)
    assert len({rows[i, 7] for i in speck_idx}) > 1      # size-varied alpha
    for i, k in enumerate(kind):
        if k != gpu.SPECK:
            assert rows[i, 8] == 0.0                     # plain rows carry no scale

    uploaded = {}

    class FakeGpu:
        def upload(self, key, data):
            uploaded[key] = data

    paint = CloudPaint.__new__(CloudPaint)
    paint.gpu = FakeGpu()
    before = rows.copy()
    paint._upload_dot_rows("k", cloud, rows, 100.0, 100.0, owner, [(1, 0.8)])
    data = uploaded["k"]
    data_kind = data[:, 3]
    speck_mask = data_kind == gpu.SPECK
    # the specks' size scales survive the glow refresh
    np.testing.assert_allclose(data[speck_mask, 8], before[speck_mask, 8], atol=1e-6)
    # the hover glow lands on the dust row, file rows stay at zero
    assert data[data_kind == gpu.DUST, 8][0] == pytest.approx(0.8, abs=1e-6)
    assert (data[(data_kind == gpu.FILE) | (data_kind == gpu.NUCLEUS), 8] == 0.0).all()


def test_copy_payload_preserves_speck_sizes():
    """A cache-hit delivery shares the read-only speck payload by reference;
    the per-speck size scales must travel with it, or the cached scene's dust
    would fall back to uniform size-1.0 grains."""
    src = Dot("500 smaller files", "", 500 * 1024, OTHER, dust=500,
              x=1.0, y=2.0, r=30.0, phase=0.5)
    Loader._dust_specks(src, Counter({"dat": 500}), "p/payload")
    copied_dots, _hull, _groups = Loader._copy_payload([src], 40.0, [])
    d = copied_dots[0]
    assert d.speck_sizes == src.speck_sizes
    assert d.speck_sizes is src.speck_sizes      # shared read-only payload
    assert d.specks is src.specks


# --------------------------------------------------------------------------- #
# task 72b: real proportional bubbles for crowded folders (no "more" blob)    #
# --------------------------------------------------------------------------- #


def test_read_folder_shows_all_subfolders_up_to_the_cap(tmp_path):
    """With MAX_CLOUDS = 250 a folder with 80 subfolders shows all of them as
    real "dir" clouds (no "+N more folders" blob); only beyond the cap does
    the "more" cloud collect the remainder."""
    root = tmp_path / "cap"
    (root / "big").mkdir(parents=True)
    (root / "big" / "b.bin").write_bytes(b"x" * (8 * MB))
    for i in range(80):
        (root / f"sub{i:02d}").mkdir()
        (root / f"sub{i:02d}" / "f.bin").write_bytes(b"x" * 1024)
    db = str(tmp_path / "cap.sqlite")
    scan(str(root), db).close()
    with closing(sqlite3.connect(ro_uri(db), uri=True)) as con:
        root_id = con.execute("SELECT id FROM entries WHERE path = ''").fetchone()[0]
        scene = read_folder(con, root_id, "cap", MAX_CLOUDS)
    assert MAX_CLOUDS == 250
    dirs = [c for c in scene.clouds if c.kind == "dir"]
    assert len(dirs) == 81 and not [c for c in scene.clouds if c.kind == "more"]
    with closing(sqlite3.connect(ro_uri(db), uri=True)) as con:
        root_id = con.execute("SELECT id FROM entries WHERE path = ''").fetchone()[0]
        capped = read_folder(con, root_id, "cap", 80)
    kinds = [c.kind for c in capped.clouds]
    assert kinds.count("dir") == 80 and kinds.count("more") == 1   # 81st folder merged
    assert capped.clouds[kinds.index("more")].name == "+1 more folders"


def test_layout_clouds_250_crowded_is_fast_and_non_overlapping():
    """Crowded branch: 250 clouds (10 large + 240 small) lay out on the
    vectorized relax well under the 120 ms budget, with finite positions and
    no two bubbles overlapping.  The app process is always numpy-warm (the GPU
    rows use it from startup on), so the first call here warms up and the
    timed call runs on fresh clouds, as in production."""
    total = 100_000_000

    def scene():
        big = [Cloud(100 + i, f"big{i}", f"/b{i}", total // 25, 10, 0, "dir")
               for i in range(10)]
        small = [Cloud(200 + i, f"s{i}", f"/s{i}", 10_000, 1, 0, "dir")
                 for i in range(240)]
        return big + small

    layout_clouds(scene(), total, 1600, 900)          # warm-up (untimed)
    clouds_ = scene()
    t0 = time.perf_counter()
    layout_clouds(clouds_, total, 1600, 900)
    ms = (time.perf_counter() - t0) * 1000
    assert ms < 120, f"250-cloud layout took {ms:.1f} ms"
    for c in clouds_:
        assert math.isfinite(c.x) and math.isfinite(c.y) and c.r > 0
    for i in range(len(clouds_)):
        a = clouds_[i]
        for b in clouds_[i + 1:]:
            d = math.hypot(a.x - b.x, a.y - b.y)
            assert d >= a.r + b.r - 1e-3, (a.name, b.name, d, a.r + b.r)


def _bare_paint_view(width=1920, height=1080, dpr=1.0) -> CloudView:
    """A never-initialized CloudView with just the label machinery (same
    pattern as test_cloud_label_cull_band_hysteresis): no GL context, no
    threads, no DB."""
    view = CloudView.__new__(CloudView)
    view.width = lambda: width
    view.height = lambda: height
    view._dpr = dpr
    view.font = clouds.spleen(16)
    view.font_small = clouds.spleen(16)
    view._sc_font = CloudView.TEXT_SCALE.get(view.font.pixelSize(), 1)
    view._sc_small = CloudView.TEXT_SCALE.get(view.font_small.pixelSize(), 1)
    view.metrics_cache = {}
    view.elide_cache = {}
    view.glyph_cache = {}
    view.label_inks = {}
    view.cloud_label_cache = {}
    view._cloud_label_boxes_cache = {}
    view._text_hit_budget = False
    view._glyph_blank = QImage(1, 1, QImage.Format_ARGB32_Premultiplied)
    view._glyph_blank.fill(0)
    view.glow = {}
    theme.color("white")      # make sure the theme is loaded
    return view


def test_cloud_label_min_r_suppresses_resting_but_hovers_full(qapp):
    """Task 72b: a bubble smaller than CLOUD_LABEL_MIN_R screen px has no
    resting label (force=False); hover/focus (force=True) renders the full
    two-line label, and the hovered label outranks every other in the
    overlap resolution (it always wins and stays legible)."""
    view = _bare_paint_view()
    view.total = 1_000
    small = Cloud(1, "tiny folder", "/tiny", 1000, 10, 0, "dir")
    small.r = 5.0                    # 5 px at s = 1: below CLOUD_LABEL_MIN_R
    big = Cloud(2, "large folder", "/large", 10**9, 100, 0, "dir")
    big.r = 100.0
    view.clouds = [big, small]
    ox, oy = 960.0, 540.0
    big.x, big.y = -300.0, 0.0
    small.x, small.y = 300.0, 0.0
    # resting: the small bubble's label is suppressed, the big one's is not
    rest_small = view._cloud_label_part(small, 1.0, ox, oy, 1920, 1080)
    assert rest_small == (small.r, small.bytes)
    rest_big = view._cloud_label_part(big, 1.0, ox, oy, 1920, 1080)
    assert len(rest_big) > 2 and rest_big[4] is not None
    # hover/focus: the full two lines are back (name + size/share)
    forced = view._cloud_label_part(small, 1.0, ox, oy, 1920, 1080, force=True)
    assert len(forced) > 2 and forced[4] == "tiny folder"
    assert forced[5] == "1000 B · 100.0 %"
    # painting: with nothing hovered only the big label reaches the glyphs;
    # hovering the tiny bubble adds its full label on top
    img = QImage(1920, 1080, QImage.Format_ARGB32)
    qp = QPainter(img)
    try:
        view.hover_cloud = -1
        view._paint_cloud_labels(qp, 1.0, ox, oy)
        names = {k[0] for k in view.glyph_cache if k[-1]}
        assert names == {"large folder"}
        view.hover_cloud = 1
        view.cloud_label_cache.clear()
        view._cloud_label_boxes_cache = {}
        view._paint_cloud_labels(qp, 1.0, ox, oy)
        names = {k[0] for k in view.glyph_cache if k[-1]}
        assert "tiny folder" in names and "large folder" in names
    finally:
        qp.end()


def test_cloud_label_alpha_ramp_between_min_and_full_r(qapp):
    """Task 94: the resting label no longer cuts in at a hard gate: below
    CLOUD_LABEL_MIN_R (16 px) there is no label part, between MIN_R and
    CLOUD_LABEL_FULL_R (32 px) part[9] ramps 0 -> 255 quantised to steps of 16,
    at/above FULL_R it is fully opaque, and force (hover / zoom focus) keeps
    alpha 255 at any radius."""
    view = _bare_paint_view()
    view.total = 1_000
    c = Cloud(1, "ramp folder", "/ramp", 1000, 10, 0, "dir")
    view.clouds = [c]
    ox, oy = 960.0, 540.0

    def part_at(r: float, **kw):
        c.r = r
        return view._cloud_label_part(c, 1.0, ox, oy, 1920, 1080, **kw)

    below = part_at(15.0)                   # below MIN_R: no label part at all
    assert below == (c.r, c.bytes)
    assert part_at(16.0) == (c.r, c.bytes)  # alpha 0: no part, no collision rect
    assert part_at(17.0)[9] == 16           # first visible step of the ramp
    assert part_at(24.0)[9] == 128          # mid-ramp: quantised to a step of 16
    assert 0 < part_at(31.0)[9] < 255       # still ramping just below FULL_R
    assert part_at(32.0)[9] == 255          # FULL_R: fully opaque
    assert part_at(100.0)[9] == 255
    assert part_at(10.0, force=True)[9] == 255   # force: full alpha below MIN_R


def test_cloud_label_ramp_alpha_dims_both_lines(qapp):
    """Task 94: the ramp alpha in part[9] dims the name AND the size line - both
    glyph blits run under the same reduced painter opacity, restored after."""
    view = _bare_paint_view()
    view.total = 1_000
    c = Cloud(1, "ramp folder", "/ramp", 1000, 10, 0, "dir")
    c.r = 24.0                               # mid-ramp: alpha 128
    view.clouds = [c]
    view.hover_cloud = -1
    part = view._cloud_label_part(c, 1.0, 960.0, 540.0, 1920, 1080)
    assert part[9] == 128 and part[4] is not None and part[5] is not None

    class OpRecorder:
        """Fake painter recording every setOpacity and glyph blit together with
        the opacity it ran under (not a QPainter, so _blit_glyph takes the
        drawImage path)."""

        def __init__(self):
            self._op = 1.0
            self.log: list[tuple] = []

        def opacity(self):
            return self._op

        def setOpacity(self, v):
            self._op = v
            self.log.append(("op", v))

        def drawImage(self, pt, img):
            self.log.append(("blit", round(self._op, 6)))

    rec = OpRecorder()
    view._paint_cloud_labels(rec, 1.0, 960.0, 540.0)
    dim = 128 / 255.0
    # both blits (name, then size) run under the dimmed opacity, then the
    # painter opacity is restored for the next overlay.
    assert [kind for kind, _ in rec.log] == ["op", "blit", "blit", "op"]
    assert rec.log[0][1] == pytest.approx(dim)
    assert rec.log[1][1] == pytest.approx(dim, abs=1e-6)
    assert rec.log[2][1] == pytest.approx(dim, abs=1e-6)
    assert rec.log[3][1] == pytest.approx(1.0)


def test_hud_fade_after_folder_install_and_keep_alive(qapp, tmp_path, monkeypatch):
    """Task 94: every folder install starts the header/footer cross-fade
    (_hud_onset over HUD_FADE_S): the paint-side factor is ~0 right after the
    install and exactly 1 once the window is over, and with the scene at rest
    the tick's repaint keep-alive condition is true during the window (the fade
    cannot freeze half-faded) and false after it."""
    root = tmp_path / "hud"
    root.mkdir()
    (root / "sub").mkdir()
    (root / "sub" / "f.bin").write_bytes(b"x" * 4096)
    db = str(tmp_path / "hud.sqlite")
    scan(str(root), db).close()
    view = clouds.CloudView(db)
    for timer in view.findChildren(QTimer):
        timer.stop()
    view.resize(640, 480)
    try:
        t_start = time.monotonic()
        wall = time.time() + 30.0
        while view.folder_id is None and time.time() < wall:
            view._tick()
            qapp.processEvents()
            time.sleep(0.02)
        assert view.folder_id is not None, "the root scene never installed"
        # the install itself started the HUD fade
        assert view._hud_onset >= t_start
        assert view._hud_fade(time.monotonic()) < 0.5        # right after: fading in
        assert view._hud_fade(view._hud_onset) == 0.0        # eased: exactly at onset
        assert view._hud_fade(view._hud_onset + view.HUD_FADE_S / 2) == pytest.approx(0.5)
        assert view._hud_fade(view._hud_onset + view.HUD_FADE_S) == 1.0
        assert view._hud_fade(view._hud_onset + view.HUD_FADE_S + 1.0) == 1.0
        # keep-alive: let the scene settle, rest everything else, then the HUD
        # window alone must keep the tick repainting - and stop doing so after.
        wall = time.time() + 30.0
        while not all(c.loaded for c in view.clouds) and time.time() < wall:
            view._tick()
            qapp.processEvents()
            time.sleep(0.02)
        assert all(c.loaded for c in view.clouds)
        # let the type bar's ease land too: only then can the keep-alive be
        # judged on the HUD window alone
        wall = time.time() + 30.0
        while view._ease_type_bar(time.monotonic()) and time.time() < wall:
            view._tick()
            qapp.processEvents()
            time.sleep(0.02)
        assert not view._ease_type_bar(time.monotonic()), "the type-bar ease never landed"
        view.motion = False
        monkeypatch.setattr(view, "_physics", lambda: False)
        monkeypatch.setattr(view, "_ease_glow", lambda now: False)
        monkeypatch.setattr(view, "_rows_pending", lambda *a, **k: False)
        paints = []
        monkeypatch.setattr(view, "update", lambda: paints.append(True))
        view._hud_onset = time.monotonic()
        view._tick()
        assert paints == [True], "the HUD fade window must keep repainting"
        view._hud_onset = time.monotonic() - view.HUD_FADE_S - 1.0
        view._tick()
        assert paints == [True], "past the window a resting scene must not repaint"
    finally:
        view.loader.stop()
        view.close()


def test_crowded_view_schedules_k0_lod_and_navigates_into_satellites(qapp, tmp_path):
    """Task 72b end-to-end: a folder with 34 subfolders (1 big, 33 tiny)
    installs all real dir clouds; the tiny ones (under 16 px on screen) take
    the k=0 colour-only LOD delivery (loaded, tinted, no dots) and navigating
    into one opens its scene normally with its files."""
    root = tmp_path / "crowded"
    root.mkdir()
    (root / "big").mkdir()
    (root / "big" / "b.bin").write_bytes(b"x" * (8 * MB))
    for i in range(33):
        (root / f"s{i:02d}").mkdir()
        (root / f"s{i:02d}" / "f.jpg").write_bytes(b"x" * 1024)
    db = str(tmp_path / "crowded.sqlite")
    scan(str(root), db).close()
    view = clouds.CloudView(db)
    for timer in view.findChildren(QTimer):
        timer.stop()
    view.resize(1280, 800)
    wall = time.time() + 30.0
    while view.folder_id is None and time.time() < wall:
        view._tick()
        qapp.processEvents()
        time.sleep(0.02)
    try:
        assert view.folder_id is not None, "the root scene never installed"
        dirs = [c for c in view.clouds if c.kind == "dir"]
        assert len(dirs) == 34 and not [c for c in view.clouds if c.kind == "more"]
        s = view._fit()[0]
        tiny = [c for c in dirs if c.r * s < 16.0]
        bigc = [c for c in dirs if c.r * s >= 16.0]
        assert len(tiny) >= 20, "the 1 KB folders must be satellite bubbles"
        assert len(bigc) == 1                       # only the 8 MB folder is readable
        wall = time.time() + 30.0
        while (not all(c.loaded for c in view.clouds)) and time.time() < wall:
            view._tick()
            qapp.processEvents()
            time.sleep(0.02)
        assert all(c.loaded for c in view.clouds)
        for c in tiny:
            assert c.dots == []                     # k=0 delivery: colour only
            assert c.tint is not None and c.extension_bytes
        assert len(bigc[0].dots) == 1               # the big cloud fetched its file
        # navigating into a satellite bubble opens its scene normally
        target = tiny[0].id
        view.navigate(target)
        wall = time.time() + 30.0
        while view.folder_id != target and time.time() < wall:
            view._tick()
            qapp.processEvents()
            time.sleep(0.02)
        assert view.folder_id == target
        assert any(c.kind == "loose" and c.bytes == 1024 for c in view.clouds)
    finally:
        view.loader.stop()
        view.close()


# --------------------------------------------------------------------------- #
# the drawn type bar eases its segment shares (task 102)                        #
# --------------------------------------------------------------------------- #


def _type_bar_view(ext_bytes: dict[str, int], total: int | None = None):
    """A bare label view with one loaded cloud (extension keys without the
    leading dot, like the loader delivers); the ease state starts empty, the
    way _install_folder leaves it for a fresh folder."""
    v = clouds.CloudView.__new__(clouds.CloudView)
    v.width = lambda: 1280
    v.height = lambda: 800
    c = Cloud(1, "Mix", "/Mix", sum(ext_bytes.values()), len(ext_bytes), 0, "dir")
    c.extension_bytes = dict(ext_bytes)
    v.clouds = [c]
    v.total = total if total is not None else sum(ext_bytes.values())
    v._bar_shown = {}
    v._bar_t = 0.0
    return v, c


def _shown_shares(v) -> dict[str, float]:
    return {name: ent[1] for name, ent in v._bar_shown.items()}


def test_type_bar_first_bar_of_a_folder_seeds_exact():
    """The first bar of a folder is drawn at the exact part shares at once:
    seeding is not an ease, so the step reports nothing moving."""
    v, _c = _type_bar_view({"jpg": 300, "png": 100})
    assert v._ease_type_bar(100.0) is False
    assert _shown_shares(v) == {".jpg": 0.75, ".png": 0.25}
    x, _y, w, _h = v._type_bar_rect()
    segs = v._type_bar_segments()
    assert abs(segs[0][3] - x) < 1e-6 and abs(segs[-1][4] - (x + w)) < 1e-6


def test_type_bar_delivery_eases_the_shares():
    """A delivery that changes the parts must not reshape the bar in one frame:
    one tick moves every share less than half way to its target, ~1 s of ticks
    land the shares exactly on the targets and the step goes quiet."""
    v, c = _type_bar_view({"jpg": 300, "png": 100})
    assert v._ease_type_bar(100.0) is False            # the first bar: exact
    start = {".jpg": 0.75, ".png": 0.25}
    c.extension_bytes = {"jpg": 500, "png": 50, "txt": 50}   # the delivery
    v.total = 600
    targets = {".jpg": 500 / 600, ".png": 50 / 600, ".txt": 50 / 600}
    t = 100.0 + 1.0 / 60.0
    assert v._ease_type_bar(t) is True                 # the ease is running
    shown = _shown_shares(v)
    for name, target in targets.items():
        base = start.get(name, 0.0)                    # a new name starts at 0
        assert abs(shown[name] - base) < 0.5 * abs(target - base)
    for _ in range(60):                                # ~1 s of ticks
        t += 1.0 / 60.0
        moving = v._ease_type_bar(t)
    assert moving is False
    assert _shown_shares(v) == targets                 # snapped onto the targets
    assert set(v._bar_shown) == set(targets)


def test_type_bar_vanishing_segment_fades_and_bar_stays_full():
    """A segment the delivery drops eases to 0 at the end of the bar and is
    removed below 1e-4; at every step the drawn spans still fill the full bar."""
    v, c = _type_bar_view({"jpg": 300, "png": 100})
    v._ease_type_bar(100.0)
    x, _y, w, _h = v._type_bar_rect()

    def spans_full() -> None:
        segs = v._type_bar_segments()
        assert abs(segs[0][3] - x) < 1e-6
        assert abs(segs[-1][4] - (x + w)) < 1e-6
        for a, b in zip(segs, segs[1:]):
            assert abs(a[4] - b[3]) < 1e-6             # contiguous, no gap

    spans_full()
    c.extension_bytes = {"jpg": 400}                   # .png vanishes, .jpg keeps the total
    t = 100.0
    for _ in range(6):
        t += 1.0 / 60.0
        assert v._ease_type_bar(t) is True
        assert ".png" in v._bar_shown                  # still fading at the end
        assert v._bar_shown[".png"][1] < 0.25          # ... and shrinking
        spans_full()
    for _ in range(120):
        t += 1.0 / 60.0
        v._ease_type_bar(t)
    assert ".png" not in v._bar_shown                  # removed below 1e-4
    assert _shown_shares(v) == {".jpg": 1.0}
    spans_full()


def test_type_bar_reset_makes_the_next_folder_bar_exact():
    """What _install_folder does for a new folder (clear the eased state) makes
    the next folder's first bar exact again - no glide from the old bar."""
    v, c = _type_bar_view({"jpg": 300, "png": 100})
    v._ease_type_bar(100.0)
    # (a different number of keys: _extension_totals caches by the key count)
    c.extension_bytes = {"jpg": 400}                   # a delivery mid-ease
    t = 100.0 + 1.0 / 60.0
    assert v._ease_type_bar(t) is True
    v._bar_shown = {}                                  # the _install_folder reset
    v._bar_t = 0.0
    c2 = Cloud(2, "New", "/New", 400, 1, 0, "dir")
    c2.extension_bytes = {"txt": 400}
    v.clouds = [c2]
    v.total = 400
    assert v._ease_type_bar(t + 1.0 / 60.0) is False
    assert _shown_shares(v) == {".txt": 1.0}


def test_type_bar_parts_and_segment_bytes_stay_exact_while_easing():
    """Easing is display-only: _type_bar_parts() keeps the exact byte counts at
    any time, and the drawn segments keep carrying the exact bytes too."""
    v, c = _type_bar_view({"jpg": 300, "png": 100})
    v._ease_type_bar(100.0)
    # (a different number of keys: _extension_totals caches by the key count;
    # the zero-byte "bin" never reaches the bar)
    c.extension_bytes = {"jpg": 500, "txt": 100, "bin": 0}
    v.total = 600
    t = 100.0
    for _ in range(10):                                # mid-ease, not landed
        t += 1.0 / 60.0
        v._ease_type_bar(t)
    assert _shown_shares(v) != {".jpg": 500 / 600, ".txt": 100 / 600}
    parts = {name: nbytes for name, _col, nbytes in v._type_bar_parts()}
    assert parts == {".jpg": 500, ".txt": 100}
    # the drawn segments keep the exact bytes too (the fading ".png" carries 0)
    seg_bytes = {name: nbytes for name, _col, nbytes, _x0, _x1 in v._type_bar_segments()
                 if nbytes > 0}
    assert seg_bytes == {".jpg": 500, ".txt": 100}


# --------------------------------------------------------------------------- #
# folder analysis host, badges, and the review dialog (task 82 coverage,     #
# moved here when the AI dialog was removed)                                 #
# --------------------------------------------------------------------------- #


def _build_tree(root: Path) -> None:
    """Tree with duplicates, a copy-named file, and an empty folder."""
    (root / "docs").mkdir()
    (root / "docs" / "sub").mkdir()
    (root / "docs" / "sub" / "nested.txt").write_bytes(b"nested-data" * 20)
    (root / "docs" / "report.txt").write_bytes(b"identical-payload" * 100)
    (root / "backup").mkdir()
    (root / "backup" / "report.txt").write_bytes(b"identical-payload" * 100)
    (root / "backup" / "notes - Copy.txt").write_bytes(b"notes-content" * 30)
    (root / "empty_dir").mkdir()
    (root / "loose.txt").write_bytes(b"loose-file-content" * 40)


def _press(view, x: float, y: float, button=Qt.LeftButton) -> None:
    view.mousePressEvent(QMouseEvent(
        QEvent.Type.MouseButtonPress, QPointF(x, y), QPointF(x, y),
        button, Qt.NoButton, Qt.KeyboardModifier.NoModifier,
    ))


def _move(view, x: float, y: float) -> None:
    view.mouseMoveEvent(QMouseEvent(
        QEvent.Type.MouseMove, QPointF(x, y), QPointF(x, y),
        Qt.NoButton, Qt.NoButton, Qt.KeyboardModifier.NoModifier,
    ))
    view._update_hover()


def _pump(qapp, pred, timeout: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout
    while not pred():
        qapp.processEvents()
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.01)
    qapp.processEvents()
    return True


def _open_menu(view, monkeypatch) -> QMenu:
    created: list[QMenu] = []

    class MenuSpy(QMenu):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created.append(self)

        def exec(self, *args, **kwargs):
            return True

    monkeypatch.setattr(cloud_input, "QMenu", MenuSpy)
    x, y = view.mouse
    _press(view, x, y, Qt.RightButton)
    assert created, "expected a context menu"
    return created[0]


def _aim_cloud_bg(view, ci: int) -> None:
    s, ox, oy = view._fit()
    c = view.clouds[ci]
    cx, cy = ox + c.x * s, oy + c.y * s
    t = view._now()
    dots = [view._dot_pos(c, d, s, ox, oy, t) for d in c.dots]
    groups = [
        (cx + g.x * s, cy + g.y * s, g.r * s)
        for g in c.groups
    ]
    for radius in (c.r * s * 0.94, c.r * s * 0.90, c.r * s * 0.85, c.r * s * 0.65, c.r * s * 0.4, 2.0):
        for k in range(72):
            ang = 2 * math.pi * k / 72
            px, py = cx + math.cos(ang) * radius, cy + math.sin(ang) * radius
            if (all(math.hypot(px - dx, py - dy) > dr + 4 for dx, dy, dr in dots)
                    and all(math.hypot(px - gx, py - gy) > gr + 4 for gx, gy, gr in groups)):
                _move(view, px, py)
                if view.hover_cloud == ci and view.hover_dot is None:
                    return
    raise AssertionError(f"no free background point inside cloud {ci}")


def _finish_file_job(view) -> None:
    assert view._file_job is not None
    future, _ = view._file_job
    future.result(timeout=15)
    view._poll_file_job()


@pytest.fixture()
def view(qapp, tmp_path, monkeypatch):
    settings = tmp_path / "settings.json"
    monkeypatch.setattr(shortcuts, "settings_path", lambda: settings)
    root = tmp_path / "root"
    root.mkdir()
    _build_tree(root)
    db = str(tmp_path / "snap.sqlite")
    scan(str(root), db).close()
    v = clouds.CloudView(db)
    for timer in v.findChildren(QTimer):
        timer.stop()
    v.resize(1280, 800)
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        v._tick()
        qapp.processEvents()
        if (v.folder_id is not None and v.results.empty()
                and all(c.loaded for c in v.clouds)):
            break
        time.sleep(0.01)
    assert v.folder_id is not None
    assert all(c.loaded for c in v.clouds)
    v.motion = False
    monkeypatch.setattr(v, "_bin_root", lambda: str(tmp_path / "bin"))
    v._test_root = root
    v._test_db = db
    v._test_bin = tmp_path / "bin"
    yield v
    v.close()


def test_context_menu_offers_analyse_on_folders_and_loose_bg(view, monkeypatch):
    # Folder cloud ("dir")
    dir_ci = next(i for i, c in enumerate(view.clouds) if c.kind == "dir" and c.name == "docs")
    _aim_cloud_bg(view, dir_ci)
    targets = []
    monkeypatch.setattr(view, "_start_analysis", lambda rel, at: targets.append(rel))
    menu = _open_menu(view, monkeypatch)
    labels = [a.text() for a in menu.actions()]
    assert "Analyse folder …" in labels
    for action in menu.actions():
        if action.text() == "Analyse folder …":
            action.trigger()
    assert targets == ["docs"]

    # Subfolder bubble ("group") inside docs
    g_ci = dir_ci
    c = view.clouds[g_ci]
    assert c.groups, "expected nested 'sub' group inside docs"
    view.hover_cloud = g_ci
    view.hover_dot = None
    view.hover_link = -1
    view.hover_group = (g_ci, 0)
    labels_group = [a.text() for a in _open_menu(view, monkeypatch).actions()]
    assert "Analyse folder …" in labels_group

    # Loose-files cloud background (current folder)
    loose_ci = next(i for i, c in enumerate(view.clouds) if c.kind == "loose")
    _aim_cloud_bg(view, loose_ci)
    labels_loose = [a.text() for a in _open_menu(view, monkeypatch).actions()]
    assert "Analyse folder …" in labels_loose
    assert "Delete…" not in labels_loose

    # File cell omits the folder-level Analyse entry
    view.hover_cloud = loose_ci
    view.hover_dot = (loose_ci, 0)
    view.hover_group = None
    labels_file = [a.text() for a in _open_menu(view, monkeypatch).actions()]
    assert "Analyse folder …" not in labels_file

    # During live_scan, Analyse is omitted
    view.live_scan = True
    _aim_cloud_bg(view, dir_ci)
    labels_live = [a.text() for a in _open_menu(view, monkeypatch).actions()]
    assert "Analyse folder …" not in labels_live


def test_shortcuts_listed_in_settings_dialog(qapp):
    dlg = settings_dialog.SettingsDialog(None)
    try:
        texts = {lbl.text() for lbl in dlg.findChildren(QLabel)}
        assert "Ctrl+Shift+A" in texts
    finally:
        dlg.close()


def test_analysis_runs_off_ui_thread_sets_badges_and_clears_on_folder_change(
    view, qapp, monkeypatch
):
    main_tid = threading.get_ident()
    worker_tids: list[int] = []
    real_run = analysis.run_analysis

    def spy_run(snap, **kwargs):
        worker_tids.append(threading.get_ident())
        return real_run(snap, **kwargs)

    monkeypatch.setattr(analysis, "run_analysis", spy_run)

    reviewed: list[dict] = []

    def fake_review(title, ops, *, op_sizes=None, dupes=None, notes=(),
                    folder_info=None, at=None):
        reviewed.append({
            "title": title, "ops": ops, "op_sizes": op_sizes,
            "dupes": dupes, "folder_info": folder_info,
        })

    monkeypatch.setattr(view, "_show_proposal_review", fake_review)

    view._start_analysis("docs")
    assert view._analysis_job is not None
    assert view.toast is not None and len(view.toast) == 5 and view.toast[4] == "cancel_analysis"

    assert _pump(qapp, lambda: (view._poll_analysis_job(), len(reviewed) == 1)[1])
    assert worker_tids and all(tid != main_tid for tid in worker_tids)
    assert view._analysis_job is None
    assert reviewed[0]["ops"], "expected duplicate / hygiene proposals"
    assert reviewed[0]["folder_info"] is not None
    assert reviewed[0]["folder_info"]["folder_table"]
    assert reviewed[0]["folder_info"]["age_histogram"]
    assert reviewed[0]["folder_info"]["top_files"]

    # Badges were populated from analysis.badges(result)
    assert view.analysis_badges
    assert "dup" in view.analysis_badges.get("docs/report.txt", set())
    assert "dup" in view.analysis_badges.get("backup/report.txt", set())

    # Painting badges changes pixels using theme highlight colours
    img_with = QImage(view.width(), view.height(), QImage.Format_ARGB32_Premultiplied)
    img_with.fill(theme.color("bg"))
    qp = QPainter(img_with)
    s, ox, oy = view._fit()
    view._paint_badges(qp, s, ox, oy, view._now())
    qp.end()
    img_empty = QImage(view.width(), view.height(), QImage.Format_ARGB32_Premultiplied)
    img_empty.fill(theme.color("bg"))
    assert img_with != img_empty

    # Hover info box includes analysis badges for a badged folder
    docs_ci = next(i for i, c in enumerate(view.clouds) if c.kind == "dir" and c.name == "docs")
    view.hover_cloud = docs_ci
    view.hover_dot = None
    view.hover_group = None
    info = view._info_layout()
    assert info is not None
    assert any(line.startswith("analysis:") for line in info[1])

    # Navigating into another folder clears the badges on scene install
    docs_id = view.clouds[docs_ci].id
    view.open_folder(docs_id)
    assert _pump(qapp, lambda: (view._tick(), view.folder_id == docs_id)[1])
    assert view.analysis_badges == {}


def test_analysis_is_cancellable_via_escape(view, qapp, monkeypatch):
    started = threading.Event()
    release = threading.Event()

    def slow_run(snap, *, progress=None, stop=None, **kwargs):
        started.set()
        if progress:
            progress("dupes", 1, 10)
        while not (stop and stop()):
            if release.wait(0.01):
                break
        return analysis.AnalysisResult(snapshot=snap, cancelled=True)

    monkeypatch.setattr(analysis, "run_analysis", slow_run)

    reviewed = []
    monkeypatch.setattr(view, "_show_proposal_review", lambda *a, **kw: reviewed.append(a))

    view._start_analysis("")
    assert started.wait(5.0)
    view._poll_analysis_job()
    assert "dupes (1/10)" in view.toast[0]

    # Esc cancels the running analysis instead of zooming out
    went_up = []
    monkeypatch.setattr(view, "go_up", lambda: went_up.append(True))
    view.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier))
    assert went_up == []

    assert _pump(qapp, lambda: (view._poll_analysis_job(), view._analysis_job is None)[1])
    release.set()
    assert reviewed == []
    assert view.toast is not None and "cancelled" in view.toast[0]


def test_cancel_after_analysis_finishes_discards_unreviewed_result(view, monkeypatch):
    reviewed = []
    monkeypatch.setattr(view, "_show_proposal_review", lambda *a, **kw: reviewed.append(a))
    view._start_analysis()
    view._analysis_job[0].result(timeout=15)
    view._cancel_analysis()
    view._poll_analysis_job()
    assert not reviewed and not view.analysis_badges


def test_analysis_is_cancellable_via_toast_click(view, qapp, monkeypatch):
    started = threading.Event()
    release = threading.Event()

    def slow_run(snap, *, progress=None, stop=None, **kwargs):
        started.set()
        if progress:
            progress("dupes", 2, 10)
        while not (stop and stop()):
            if release.wait(0.01):
                break
        return analysis.AnalysisResult(snapshot=snap, cancelled=True)

    monkeypatch.setattr(analysis, "run_analysis", slow_run)
    view._start_analysis("")
    assert started.wait(5.0)
    view._poll_analysis_job()
    rect = view._toast_rect()
    assert rect is not None
    _press(view, rect.center().x(), rect.center().y(), Qt.LeftButton)
    assert _pump(qapp, lambda: (view._poll_analysis_job(), view._analysis_job is None)[1])
    release.set()
    assert view.toast is not None and "cancelled" in view.toast[0]


def test_proposal_dialog_defaults_summary_folder_info_and_report_export(
    view, qapp, tmp_path, monkeypatch
):
    op_high = Operation(
        "remove", "backup/report.txt", stage="dupes", source="rule",
        reason="Duplicate of docs/report.txt", confidence=0.95, status="proposed",
    )
    op_low = Operation(
        "rename", "backup/notes - Copy.txt", "notes.txt", stage="hygiene",
        source="rule", reason="Strip copy suffix", confidence=0.85, status="proposed",
    )
    size_high = (view._test_root / "backup" / "report.txt").stat().st_size

    from duplitree import stats
    from duplitree.snapshot import Snapshot

    with Snapshot(view._test_db) as snap:
        folder_info = {
            "path": "",
            "folder_table": stats.folder_table(snap, ""),
            "age_histogram": stats.age_histogram(snap, ""),
            "top_files": stats.top_files(snap, "", n=10, by="size"),
        }

    dlg = proposal_dialog.ProposalDialog(
        "Folder analysis",
        [op_high, op_low],
        db_path=view._test_db,
        op_sizes={"backup/report.txt": size_high},
        folder_info=folder_info,
        parent=view,
    )
    try:
        # Default checked ONLY for confidence >= 0.9
        assert [op.id for op in dlg.selected_ops()] == [op_high.id]
        expected_summary = proposals.summary([op_high], type("S", (), {
            "by_path": lambda _s, p: type("E", (), {"size": size_high})() if p == "backup/report.txt" else None
        })())
        assert dlg.current_summary() == expected_summary
        assert "1 of 2" in dlg._summary_label.text()

        # Folder info tab is present and populated (read-only)
        assert dlg._tabs is not None
        assert dlg._tabs.tabText(1) == "Folder info"
        assert dlg._folder_table_widget.rowCount() >= 3
        assert dlg._age_table_widget.rowCount() == 7
        assert dlg._top_files_widget.rowCount() >= 3

        # Unchecking all disables Apply
        dlg._table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)
        assert dlg.selected_ops() == []
        assert not dlg._apply_btn.isEnabled()

        # Re-check high-confidence op
        dlg._table.item(0, 0).setCheckState(Qt.CheckState.Checked)
        assert dlg._apply_btn.isEnabled()

        # Export report runs off the UI thread and writes valid HTML
        out_html = tmp_path / "exported.html"
        monkeypatch.setattr(dlg, "_choose_report_path", lambda: str(out_html))
        dlg._export_report()
        assert _pump(qapp, lambda: not dlg._export_busy and out_html.is_file())
        html_text = out_html.read_text(encoding="utf-8")
        assert "Folder analysis" in html_text
        assert "backup/report.txt" in html_text
        assert "Report written to" in dlg._status.text()
    finally:
        dlg.close()


def test_review_dialog_applies_only_checked_ops_through_bin_and_undoes(view, qapp, monkeypatch):
    op_high = Operation(
        "remove", "backup/report.txt", stage="dupes", source="rule",
        reason="Duplicate of docs/report.txt", confidence=0.95, status="proposed",
    )
    op_low = Operation(
        "rename", "backup/notes - Copy.txt", "notes.txt", stage="hygiene",
        source="rule", reason="Strip copy suffix", confidence=0.80, status="proposed",
    )
    target_removed = view._test_root / "backup" / "report.txt"
    target_kept = view._test_root / "docs" / "report.txt"
    target_unchecked = view._test_root / "backup" / "notes - Copy.txt"
    original_bytes = target_removed.read_bytes()

    # Cancel applies nothing
    class CancelDialog(proposal_dialog.ProposalDialog):
        def exec(self):
            self.reject()
            return QDialog.DialogCode.Rejected

    monkeypatch.setattr(
        view, "_make_proposal_dialog",
        lambda title, ops, **kw: CancelDialog(title, ops, db_path=view._test_db, **kw),
    )
    view._show_proposal_review("Test", [op_high, op_low], op_sizes={"backup/report.txt": len(original_bytes)})
    assert view._file_job is None
    assert target_removed.exists()
    assert target_unchecked.exists()

    # Apply executes ONLY the default-checked op (op_high, confidence 0.95) via the bin
    class ApplyDialog(proposal_dialog.ProposalDialog):
        def exec(self):
            self._on_apply()
            return QDialog.DialogCode.Accepted

    monkeypatch.setattr(
        view, "_make_proposal_dialog",
        lambda title, ops, **kw: ApplyDialog(title, ops, db_path=view._test_db, **kw),
    )
    view._show_proposal_review("Test", [op_high, op_low], op_sizes={"backup/report.txt": len(original_bytes)})
    _finish_file_job(view)

    assert not target_removed.exists(), "checked dupe remove must move file to the Duplitree bin"
    assert target_kept.exists(), "keeper must stay untouched"
    assert target_unchecked.exists(), "unchecked low-confidence op must not run"
    assert not (view._test_root / "backup" / "notes.txt").exists()
    assert view.removal_undo, "applied run must be recorded for Ctrl+Z undo"
    assert (view._test_bin).exists(), "Duplitree bin folder must hold the run"

    # Ctrl+Z restores the binned file byte-for-byte
    view._undo_last_removal()
    _finish_file_job(view)
    assert target_removed.exists()
    assert target_removed.read_bytes() == original_bytes
    assert view.removal_undo == []


def test_click_target_is_the_hovered_subfolder_bubble(bare_view):
    """A click (or wheel) opens the subfolder bubble the tooltip names, not its
    parent cloud; a hovered file or the cloud body opens the cloud itself."""
    from duplitree.ui.cloud_loader import Cloud, Group
    c = Cloud.__new__(Cloud)
    c.id, c.kind = 10, "dir"
    c.groups = [Group(11, "custom_nodes", "models/custom_nodes", 1, 1)]
    bare_view.clouds = [c]
    bare_view.hover_cloud, bare_view.hover_dot = 0, None
    bare_view.hover_group = (0, 0)
    assert bare_view._hover_folder() == 11
    bare_view.hover_group = (0, -1)
    assert bare_view._hover_folder() == 10
    bare_view.hover_group, bare_view.hover_dot = (0, 0), (0, 3)
    assert bare_view._hover_folder() == 10
    c.kind, bare_view.hover_dot, bare_view.hover_group = "loose", None, (0, -1)
    assert bare_view._hover_folder() is None
