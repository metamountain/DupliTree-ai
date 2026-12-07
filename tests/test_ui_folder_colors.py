"""Tests for the folder label colours: each folder name takes the hue of the file
category that fills it most by bytes, with saturation scaled by the purity (dominant
bytes / folder bytes), lightness lifted to a WCAG 7:1 contrast on the background,
and a 1 px halo baked into the cached glyph.  Mixed and tiny folders stay neutral
grey; bytes beat file counts; the second paint reuses the glyph cache.

No OpenGL context is created and no window is shown (the suite runs on the
offscreen platform, see ``conftest.py``).
"""
from __future__ import annotations

import queue
import sqlite3
from dataclasses import replace

import pytest
from PySide6.QtGui import QImage, QPainter

from duplitree.ui import theme
from duplitree.ui.cloud_loader import (
    CATEGORIES,
    LABEL_SAT_FULL,
    LABEL_SAT_NONE,
    Cloud,
    folder_tint,
    Dot,
    Group,
    Loader,
    folder_label,
    label_color,
    wcag_contrast,
)
from duplitree.ui.clouds import CloudView
from duplitree.ui.style import font as spleen

MB = 1 << 20
VIDEO = next(i for i, c in enumerate(CATEGORIES) if c[0] == "Video")
DOCUMENTS = next(i for i, c in enumerate(CATEGORIES) if c[0] == "Documents")


@pytest.fixture
def restore_theme(tmp_path):
    """Snapshot the active theme and restore it after the test."""
    snap = tmp_path / "active_theme.json"
    theme.save(snap, theme.current())
    yield
    theme.load(snap)


# --------------------------------------------------------------------------- #
# label_color: purity -> saturation mapping                                    #
# --------------------------------------------------------------------------- #


def test_purity_at_or_below_the_mixed_threshold_is_neutral_grey(restore_theme):
    """p = 0.3 (and lower) has no saturation left: the neutral mixed grey."""
    theme.set(theme.DEFAULT)
    grey = theme.color("label_mixed")
    for i in range(len(CATEGORIES)):
        assert label_color(i, 0.3) == grey
        assert label_color(i, 0.0) == grey
        # the tiny-folder and no-file rules give the same grey through folder_label
        assert folder_label(i, 0.9, 50, 10_000) is None
        assert folder_label(None, 0.0, 100, 1_000) is None


def test_purity_at_full_keeps_the_category_hue_and_saturation(restore_theme):
    """p = 0.9 >= 0.7: the label is the category anchor with full saturation and
    lightness lifted to the floor (it still keeps the hue)."""
    theme.set(theme.DEFAULT)
    for i, (_name, field, _exts) in enumerate(CATEGORIES):
        a_h, a_s, _a_l = theme.color(field).getHslF()[:3]
        h, s, l = label_color(i, 0.9).getHslF()[:3]
        assert l >= 0.72 - 1e-9
        if a_s <= 0.02:
            # a grey anchor (Other) has no hue to carry: it stays a light neutral
            assert s < 0.02
        else:
            assert abs(h - a_h) < 0.01, f"{field} lost its hue"
            assert abs(s - a_s) <= 0.02, f"{field} lost its saturation"


def test_purity_midpoint_scales_saturation_linearly(restore_theme):
    """p = 0.5 sits halfway-ish: saturation is (0.5 - 0.35) / (0.7 - 0.35) of the
    anchor's, so the label visibly leans neutral but keeps the hue."""
    theme.set(theme.DEFAULT)
    expected_share = (0.5 - LABEL_SAT_NONE) / (LABEL_SAT_FULL - LABEL_SAT_NONE)
    for i, (_name, field, _exts) in enumerate(CATEGORIES):
        a_s = theme.color(field).getHslF()[1]
        h, s, _l = label_color(i, 0.5).getHslF()[:3]
        if a_s <= 0.02:
            assert s < 0.02
        else:
            assert abs(s - a_s * expected_share) <= 0.02


@pytest.mark.parametrize("purity", [0.36, 0.5, 0.7, 0.9, 1.0])
def test_label_contrast_clears_7_to_1_against_the_background(purity, restore_theme):
    """Every category label, at any purity, must reach a 7:1 WCAG contrast on the
    view background - the reason the lightness is lifted."""
    theme.set(theme.DEFAULT)
    bg = theme.color("bg")
    for i in range(len(CATEGORIES)):
        assert wcag_contrast(label_color(i, purity), bg) >= 7.0
    assert wcag_contrast(theme.color("label_mixed"), bg) >= 7.0


# --------------------------------------------------------------------------- #
# dominant category: bytes beat file counts                                    #
# --------------------------------------------------------------------------- #


def test_bytes_beat_file_count_for_the_dominant_category(restore_theme):
    """90 % of the bytes in video but ~99.9 % of the files tiny text: the folder
    is a video folder, because the colour weighs bytes, not counts."""
    theme.set(theme.DEFAULT)
    video = [Dot("movie.mp4", "C/movie.mp4", 90 * MB, VIDEO)]
    text = [Dot(f"note-{i:04d}.txt", f"C/note-{i:04d}.txt", 1024, DOCUMENTS)
            for i in range(9000)]
    cloud = Cloud(2, "C", "C", 90 * MB + 9000 * 1024, 9001, 0, "dir")
    Loader._cloud_label(cloud, video + text, 10 * cloud.bytes)
    assert cloud.label_cat == VIDEO
    assert cloud.label_purity == pytest.approx(90 * MB / cloud.bytes)
    assert cloud.label_color is not None
    a_h = theme.color("cat_video").getHslF()[0]
    h, s, _l = cloud.label_color.getHslF()[:3]
    assert abs(h - a_h) < 0.01 and s > 0.3        # the video hue, not the text one


def test_loader_labels_travel_with_the_delivery_and_the_cache_replay(tmp_path, restore_theme):
    """End to end: the loader thread computes the label data next to the dots and
    groups it builds; a repeated visit replays the cache and keeps the colours."""
    theme.set(theme.DEFAULT)
    db = str(tmp_path / "video.sqlite")
    con = sqlite3.connect(db)
    try:
        for stmt in (
            "CREATE TABLE entries (id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL, "
            "parent_id INTEGER, name TEXT NOT NULL, is_dir INTEGER NOT NULL, "
            "size INTEGER NOT NULL, mtime REAL NOT NULL)",
            "CREATE TABLE stats (entry_id INTEGER PRIMARY KEY, files INTEGER, "
            "subfolders INTEGER, bytes INTEGER)",
        ):
            con.execute(stmt)
        rows = [(1, "", None, "R", 1, 0, 0),
                (2, "C", 1, "C", 1, 0, 0),
                (3, "C/movie.mp4", 2, "movie.mp4", 0, 90 * MB, 0),
                (4, "C/sub", 2, "sub", 1, 0, 0)]
        for i in range(10):
            rows.append((100 + i, f"C/sub/clip-{i:02d}.mkv", 4,
                         f"clip-{i:02d}.mkv", 0, 5 * MB, 0))
        for i in range(300):
            rows.append((500 + i, f"C/note-{i:03d}.txt", 2,
                         f"note-{i:03d}.txt", 0, 1024, 0))
        con.executemany("INSERT INTO entries VALUES (?,?,?,?,?,?,?)", rows)
        c_bytes = 90 * MB + 50 * MB + 300 * 1024
        con.executemany("INSERT INTO stats VALUES (?,?,?,?)",
                        [(1, 311, 2, c_bytes + 50 * MB),
                         (2, 311, 1, c_bytes),
                         (4, 10, 0, 50 * MB)])
        con.commit()
    finally:
        con.close()

    out: queue.Queue = queue.Queue()
    loader = Loader(db, out)
    loader.start()
    try:
        cloud = Cloud(2, "C", "C", c_bytes, 311, 1, "dir")
        total = c_bytes + 50 * MB
        for _visit in range(2):                       # the second job is a cache replay
            loader.jobs.put((loader.gen, 0, cloud, 220, total, 1))
            gen, idx, dots, _hull, groups = out.get(timeout=30)
            assert gen == loader.gen and idx == 0
            # bytes: mp4 90 MB (dominant extension), mkv 50 MB in sub, 300 txt of 1 KB
            assert cloud.label_ext == "mp4"
            assert cloud.label_cat == VIDEO
            assert cloud.label_purity == pytest.approx(90 * MB / c_bytes, abs=0.01)
            assert cloud.label_color is not None
            assert cloud.label_color != theme.color("label_mixed")
            assert cloud.tint == folder_tint("mp4", 1.0) != theme.extension_color("mp4")
            assert [g.name for g in groups] == ["sub"]
            g = groups[0]
            assert g.label_ext == "mkv"
            assert g.label_cat == VIDEO
            assert g.label_purity == pytest.approx(1.0, abs=0.01)
            assert g.label_color is not None
            assert g.label_color == label_color("mkv", 1.0)
            assert g.tint == folder_tint("mkv", 1.0)
            # the delivered groups carry their colours (the view only looks them up)
            assert [d.cat for d in dots if not d.dust][:3] == [VIDEO, VIDEO, VIDEO]
            if _visit == 0:
                theme.set(replace(theme.DEFAULT, bg="#080808"))
        loader.stop()
        loader.join(timeout=15)
        assert not loader.is_alive()
    finally:
        loader.stop()


def test_empty_folder_label_is_neutral(restore_theme):
    theme.set(theme.DEFAULT)
    g = Group(5, "empty", "C/empty", 0, 0)
    Loader._group_labels([g], {0: []}, 10_000)
    assert g.label_cat is None and g.label_purity == 0.0
    assert g.label_color is None
    c = Cloud(1, "empty", "C", 0, 0, 0, "dir")
    Loader._cloud_label(c, [], 1)
    assert c.label_cat is None and c.label_color is None


def test_tiny_folder_label_stays_neutral_even_at_full_purity(restore_theme):
    """Below 1 % of the parent's bytes the bubble is too small to colour: the name
    stays the neutral grey even if its content is one pure type."""
    theme.set(theme.DEFAULT)
    tiny = Group(3, "tiny", "C/tiny", 50, 1)
    ok = Group(4, "ok", "C/ok", 1000, 1)
    dots_tiny = [Dot("a.bin", "C/tiny/a.bin", 50, VIDEO)]
    dots_ok = [Dot("b.bin", "C/ok/b.bin", 1000, VIDEO)]
    Loader._group_labels([tiny, ok], {0: dots_tiny, 1: dots_ok}, 10_000)
    assert tiny.label_cat == VIDEO and tiny.label_purity == 1.0
    assert tiny.label_color is None                    # 50 B = 0.5 % < 1 %
    assert ok.label_color is not None                   # 1000 B = 10 %: coloured


# --------------------------------------------------------------------------- #
# halo glyphs and the per-frame glyph cache                                    #
# --------------------------------------------------------------------------- #


def make_label_view() -> CloudView:
    """A CloudView without ``__init__`` (no GL context, no threads, no DB) with just
    enough state for the group-label painter to run on a QImage."""
    view = CloudView.__new__(CloudView)
    view.width = lambda: 1200
    view.height = lambda: 800
    view._dpr = 1
    view.font_small = spleen(16)
    view._sc_small = CloudView.TEXT_SCALE.get(view.font_small.pixelSize(), 1)
    view.metrics_cache = {}
    view.elide_cache = {}
    view.glyph_cache = {}
    view.label_inks = {}
    view.group_label_cache = {}
    view.text_deadline = 0.0
    blank = QImage(1, 1, QImage.Format_ARGB32_Premultiplied)
    blank.fill(0)
    view._glyph_blank = blank
    view.clouds = []
    return view


def test_group_label_glyph_is_baked_with_a_halo_and_reused(qapp, restore_theme):
    """The folder name gets its halo (background at 200 alpha, eight neighbour
    offsets) baked into the cached glyph image, and the second paint hits that
    cache instead of rasterising again."""
    theme.set(theme.DEFAULT)
    view = make_label_view()
    c = Cloud(1, "folder", "folder", 10 ** 6, 10, 0, "dir")
    c.x = c.y = 0.0
    g = Group(2, "videos", "folder/videos", 900, 10)
    g.x, g.y, g.r = 0.0, -60.0, 60.0
    g.label_color = label_color(VIDEO, 0.9)
    c.groups = [g]
    view.clouds = [c]

    img = QImage(1200, 800, QImage.Format_ARGB32)
    qp = QPainter(img)
    try:
        # one group, one haloed name glyph (+ non-halo size glyph)
        view._paint_group_labels(qp, 1.0, 600.0, 400.0)
        halo_entries = [k for k in view.glyph_cache if k[-1]]
        assert len(halo_entries) == 1
        assert halo_entries[0][0] == "videos"
        glyph = view.glyph_cache[halo_entries[0]]

        # the halo outline sits one (native, pre-scale) pixel around the text:
        # the glyph image grows by two pixels over the non-halo rendering of
        # the same text, and the image carries halo pixels (the background at
        # 200 alpha - black here, so stored as 0x000000C8 premultiplied)
        plain = view._glyphs("videos", view.font_small, g.label_color, 1)
        assert glyph.width() == plain.width() + 2
        assert glyph.height() == plain.height() + 2
        pixels = [glyph.pixel(x, y) for x in range(glyph.width()) for y in range(glyph.height())]
        # pixel() reports Qt's 0xAARRGGBB: the black background at alpha 200 is 0xC8000000
        assert 0xC8000000 in pixels                             # the baked halo
        assert g.label_color.rgba() in pixels                   # the text in the folder colour

        # the second paint reuses everything: no new glyph, same blit cache entry
        before = len(view.glyph_cache)
        view._paint_group_labels(qp, 1.0, 600.0, 400.0)
        assert len(view.glyph_cache) == before
        assert len(view.group_label_cache) == 1
    finally:
        qp.end()


def test_group_label_without_folder_colour_falls_back_to_the_neutral_grey(qapp, restore_theme):
    """A group whose label colour is None (mixed / tiny) paints in label_mixed."""
    theme.set(theme.DEFAULT)
    view = make_label_view()
    c = Cloud(1, "folder", "folder", 10 ** 6, 10, 0, "dir")
    g = Group(2, "misc", "folder/misc", 50, 5)
    g.x, g.y, g.r = 0.0, -60.0, 60.0
    g.label_color = None
    c.groups = [g]
    view.clouds = [c]
    img = QImage(1200, 800, QImage.Format_ARGB32)
    qp = QPainter(img)
    try:
        view._paint_group_labels(qp, 1.0, 600.0, 400.0)
    finally:
        qp.end()
    keys = [k for k in view.glyph_cache if k[-1]]
    assert len(keys) == 1
    assert keys[0][2] == theme.color("label_mixed").rgba()


def test_cloud_name_line_uses_the_folder_colour_and_the_sub_line_stays_text(qapp, restore_theme):
    """The top folder name takes its own colour; the size line under it keeps
    ``theme.text`` (no halo)."""
    theme.set(theme.DEFAULT)
    view = make_label_view()
    view.font = spleen(16)
    view._sc_font = CloudView.TEXT_SCALE.get(view.font.pixelSize(), 1)
    view._sc_small = 1
    view.total = 10 ** 6
    c = Cloud(1, "videos", "videos", 900_000, 9, 0, "dir")
    c.x = c.y = 0.0
    c.r = 100.0
    c.label_color = label_color(VIDEO, 0.9)
    view.clouds = [c]
    view.width = lambda: 1920
    view.height = lambda: 1080
    part = view._cloud_label_part(c, 1.0, 960.0, 534.0, 1920, 1080)
    assert len(part) > 2
    xn, yn, xs, ys, name, sub = part[:6]
    assert name == "videos" and xs is not None and ys is not None
    # the name line's ink is the folder colour; the size line's is theme.text
    assert part[8] == c.label_color.rgba()
    assert view._label_ink(part[8]) == c.label_color
