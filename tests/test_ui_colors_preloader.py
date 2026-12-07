"""Tests for per-file-type colours, dust speck distribution, preloader cluster & mouse
physics, progressive cell loading responsiveness, 150% scaling layout, and test log hygiene.
"""
from __future__ import annotations

import json
import logging
import math
import os
import queue
import subprocess
import sys
import time

import pytest
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QImage, QMouseEvent, QPainter

from duplitree.snapshot import scan
from duplitree.ui import app as app_module
from duplitree.ui import gpu, theme
from duplitree.ui.cloud_loader import Cloud, Loader, dot_rows, prepare_root
from duplitree.ui.clouds import CloudView, RasterCloudView
from duplitree.ui.style import font as spleen


COMMON_50 = [
    "jpg", "jpeg", "png", "gif", "bmp", "webp", "psd", "svg", "tiff", "ico",
    "mp4", "mkv", "mov", "avi", "webm",
    "mp3", "wav", "flac", "ogg", "m4a",
    "pdf", "doc", "docx", "xls", "xlsx", "txt", "md", "csv",
    "zip", "7z", "rar", "tar", "gz", "iso",
    "gguf", "safetensors", "ckpt", "pt", "bin",
    "exe", "dll", "pdb", "obj",
    "sqlite", "db", "glb", "blend", "ttf", "log",
    "py", "js", "ts", "json", "html", "css", "cpp", "rs",
]


def _rgb_dist(a, b) -> float:
    return math.sqrt(
        (a.red() - b.red()) ** 2
        + (a.green() - b.green()) ** 2
        + (a.blue() - b.blue()) ** 2
    )


def _is_green_rgb(r: float, g: float, b: float) -> bool:
    """True if an RGB 0..1 colour is visibly green-dominant."""
    return g > r + 0.12 and g > b + 0.12


# --------------------------------------------------------------------------- #
# 1. Per-file-type colours, dust specks, and legend                           #
# --------------------------------------------------------------------------- #


def test_extension_colors_stable_across_processes():
    """Known, unknown, and empty extensions yield identical colours across processes."""
    sample = ["jpg", "png", "psd", "mp4", "customext", "rarefmt42", "zzunknown", ""]
    code = (
        "import json; from duplitree.ui import theme; "
        f"print(json.dumps({{e: theme.extension_color(e).name() for e in {sample!r}}}))"
    )
    results = []
    for seed in ("1", "987654321"):
        env = dict(os.environ, PYTHONHASHSEED=seed, QT_QPA_PLATFORM="offscreen")
        out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True)
        results.append(json.loads(out))
    expected = {e: theme.extension_color(e).name() for e in sample}
    assert results[0] == results[1] == expected


def test_fifty_common_extensions_have_distinct_colors():
    """50+ common extensions have clearly separated colours, including jpg/png/psd."""
    assert len(COMMON_50) >= 50
    cols = {ext: theme.extension_color(ext) for ext in COMMON_50}
    min_dist = min(
        _rgb_dist(cols[a], cols[b])
        for i, a in enumerate(COMMON_50)
        for b in COMMON_50[i + 1:]
    )
    assert min_dist >= 11.0  # matte palette: closer, still distinguishable
    for a, b in (("jpg", "png"), ("jpg", "psd"), ("png", "psd")):
        assert _rgb_dist(cols[a], cols[b]) >= 35.0


def test_extensionless_files_use_neutral_grey():
    grey = theme.color("cat_other")
    for name in ("README", "Makefile", ".gitignore", "trailing."):
        ext = theme.file_extension(name)
        assert ext == ""
        assert theme.extension_color(ext) == grey


def test_dust_specks_match_extension_counts_and_have_no_green_for_jpg_mp4(tmp_path):
    """Hidden small files sample the folder's extension distribution deterministically
    and produce zero green specks when the folder contains only .jpg and .mp4 files."""
    root = tmp_path / "media"
    folder = root / "Media"
    folder.mkdir(parents=True)
    # 1 large file shown directly + 80 small .jpg and 20 small .mp4 hidden in dust.
    (folder / "hero.mp4").write_bytes(b"v" * 200_000)
    for i in range(80):
        (folder / f"pic_{i:03d}.jpg").write_bytes(b"j" * 1000)
    for i in range(20):
        (folder / f"clip_{i:03d}.mp4").write_bytes(b"m" * 1000)
    db = str(tmp_path / "media.sqlite")
    scan(str(root), db).close()

    _, scene = prepare_root(db, 1600, 900)
    cloud = next(c for c in scene.clouds if c.name == "Media")
    out: queue.Queue = queue.Queue()
    loader = Loader(db, out)
    loader.start()
    try:
        # k=1 forces the 100 small files into the dust circle.
        loader.jobs.put((0, 0, cloud, 1, scene.row[4], scene.row[0]))
        _, _, dots, _, _ = out.get(timeout=15)
        dust_dots = [d for d in dots if d.dust > 0]
        assert len(dust_dots) == 1
        dust = dust_dots[0]
        assert dust.dust == 100
        assert set(dust.speck_extensions) == {"jpg", "mp4"}
        jpg_share = dust.speck_extensions.count("jpg") / len(dust.speck_extensions)
        assert 0.72 <= jpg_share <= 0.88
        # Verify GPU SPECK rows carry zero green specks.
        rows, _, _, _ = dot_rows(dots)
        speck_rows = rows[rows[:, 3] == gpu.SPECK]
        assert len(speck_rows) == len(dust.specks)
        for row in speck_rows:
            assert not _is_green_rgb(float(row[4]), float(row[5]), float(row[6]))
        # Extension byte totals include all files (shown + dust).
        assert cloud.extension_bytes["jpg"] == 80_000
        assert cloud.extension_bytes["mp4"] == 220_000
    finally:
        loader.stop()
        loader.join(timeout=5)


def test_extension_counts_do_not_double_count_hyphen_or_dot_subfolders(tmp_path):
    """Subfolders whose names contain '-' or '.' (ASCII < '/') must never be double-counted."""
    root = tmp_path / "tree"
    for rel, size in (
        ("Top/a/x.jpg", 1000),
        ("Top/a-2/y.mp4", 2000),
        ("Top/a.b/z.png", 3000),
        ("Top/loose.pdf", 4000),
    ):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"d" * size)
    db = str(tmp_path / "tree.sqlite")
    scan(str(root), db).close()
    _, scene = prepare_root(db, 1600, 900)
    cloud = next(c for c in scene.clouds if c.name == "Top")
    out: queue.Queue = queue.Queue()
    loader = Loader(db, out)
    loader.start()
    try:
        loader.jobs.put((0, 0, cloud, 10, scene.row[4], scene.row[0]))
        out.get(timeout=15)
        assert cloud.extension_bytes == {"jpg": 1000, "mp4": 2000, "png": 3000, "pdf": 4000}
    finally:
        loader.stop()
        loader.join(timeout=5)


def test_footer_legend_lists_top_extensions_and_elides_without_overlap(qapp):
    """Bottom legend displays top extensions by bytes and elides cleanly before the scale ref."""
    view = _make_bare_label_view(width=900, height=600, dpr=1.0)
    c = Cloud(1, "Mix", "Mix", 10_000_000, 100, 0, "dir")
    c.extension_bytes = {f"ext{i}": (20 - i) * 100_000 for i in range(18)}
    view.clouds = [c]
    view.total = sum(c.extension_bytes.values())

    drawn_texts: list[tuple[QRectF, str]] = []
    orig_text = view._text

    def spy_text(qp, where, a, b=None):
        txt = a if b is None else b
        if isinstance(where, QRectF):
            drawn_texts.append((QRectF(where), str(txt)))
        return orig_text(qp, where, a, b)

    view._text = spy_text
    img = QImage(900, 600, QImage.Format_ARGB32)
    qp = QPainter(img)
    try:
        view._paint_footer(qp, 0.5)
    finally:
        qp.end()

    legend_items = [(r, t) for r, t in drawn_texts if t.startswith(".ext") or t == "..."]
    assert any(t.startswith(".ext0") for _, t in legend_items)
    assert any(t == "..." for _, t in legend_items)  # elided on narrow 900px viewport
    # No two footer text boxes may overlap.
    for i, (ra, ta) in enumerate(drawn_texts):
        for rb, tb in drawn_texts[i + 1:]:
            assert not ra.intersects(rb), f"overlap between {ta!r} {ra} and {tb!r} {rb}"


# --------------------------------------------------------------------------- #
# 2. Embryonic startup cluster and smooth mouse influence field               #
# --------------------------------------------------------------------------- #


def test_preloader_clusters_small_bubbles_in_center_preserving_relative_sizes(qapp):
    v = RasterCloudView(None)
    v._frame_timer.stop()
    v.resize(2560, 1440)
    v.begin_startup_scan("source")
    top = {f"Folder{i}": (i + 1) * 10_000_000 for i in range(12)}
    v.push_startup_state({"entries": 5000, "bytes": sum(top.values()), "top": top})
    for _ in range(160):
        v.step_startup(0.016)
    bounds = v.startup_cluster_bounds()
    assert bounds is not None
    x0, y0, x1, y1 = bounds
    assert (y1 - y0) <= 1440 * 0.30
    assert abs((x0 + x1) * 0.5 - 1280.0) < 60.0
    assert abs((y0 + y1) * 0.5 - 720.0) < 60.0
    by_name = {c.name: v._embryos[id(c)].disp_r for c in v.clouds}
    assert by_name["Folder11"] > by_name["Folder0"] * 1.5
    v.close()


def test_preloader_mouse_influence_displaces_smoothly_and_relaxes_back(qapp):
    v = RasterCloudView(None)
    v._frame_timer.stop()
    v.resize(1280, 720)
    v.begin_startup_scan("source")
    v.push_startup_state({"entries": 10, "bytes": 500, "top": {"Alpha": 300, "Beta": 200}})
    for _ in range(120):
        v.step_startup(0.016)
    alpha = next(c for c in v.clouds if c.name == "Alpha")
    emb = v._embryos[id(alpha)]
    # Place pointer gently offset from Alpha to induce smooth displacement.
    v.mouse = (640.0 + emb.disp_x - 30.0, 360.0 + emb.disp_y)
    for _ in range(30):
        v.step_startup(0.016)
    displaced = math.hypot(emb.mdx, emb.mdy)
    assert displaced > 2.0
    # Once the pointer leaves, displacement decays smoothly back to 0.
    v.mouse = None
    for _ in range(240):
        v.step_startup(0.016)
    assert math.hypot(emb.mdx, emb.mdy) < 0.2
    v.close()


# --------------------------------------------------------------------------- #
# 3. Progressive cell loading keeps UI event loop turning (< 100 ms gap)      #
# --------------------------------------------------------------------------- #


def test_event_loop_keeps_turning_while_cells_load(qapp, tmp_path, caplog):
    """While Loader processes multiple folders, Qt timer gaps stay below 100 ms
    and completion logs 'File cells loaded in X s'."""
    root = tmp_path / "big"
    exts = ("jpg", "mp4", "pdf", "py", "zip")
    for i in range(10):
        sub = root / f"Folder_{i:02d}" / "Sub"
        sub.mkdir(parents=True)
        for j in range(120):
            (sub / f"f_{j:03d}.{exts[(i + j) % len(exts)]}").write_bytes(b"a" * (500 + j * 10))
    db = str(tmp_path / "big.sqlite")
    scan(str(root), db).close()

    prep = prepare_root(db, 1600, 900)
    gaps: list[float] = []
    last = [time.perf_counter()]

    def heartbeat():
        now = time.perf_counter()
        gaps.append(now - last[0])
        last[0] = now

    timer = QTimer(interval=10, timerType=Qt.TimerType.PreciseTimer, timeout=heartbeat)
    with caplog.at_level(logging.INFO, logger="duplitree.ui.app.cells"):
        view = RasterCloudView(db, prep)
        view.resize(1600, 900)
        timer.start()
        deadline = time.monotonic() + 15.0
        while not all(c.loaded for c in view.clouds) and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.004)
        timer.stop()
        view.close()
    assert all(c.loaded for c in view.clouds)
    assert gaps and max(gaps) < 0.100, f"max UI timer gap {max(gaps) * 1000:.1f} ms >= 100 ms"
    assert "File cells loaded in " in caplog.text


# --------------------------------------------------------------------------- #
# 4. 150 % scaling: whole-pixel Spleen & zero overlap                         #
# --------------------------------------------------------------------------- #


def _make_bare_label_view(width: int = 1707, height: int = 960, dpr: float = 1.5) -> CloudView:
    view = CloudView.__new__(CloudView)
    view.width = lambda: width
    view.height = lambda: height
    view._dpr = dpr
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
    view.text_deadline = 0.0
    view._text_hit_budget = False
    view._glyph_blank = QImage(1, 1, QImage.Format_ARGB32_Premultiplied)
    view._glyph_blank.fill(0)
    view.clouds = []
    view.crumbs = [(1, "36-test-tree-large")]
    view.crumb_rects = []
    view.hover_crumb = -1
    view.hover_cloud = -1
    view.glow = {}
    view.total = 3_400_000_000
    view.total_files = 97_200
    view.total_folders = 235
    view.dupe_groups = 0
    view.dupe_waste = 0
    view.panel = None
    view.mouse = None
    return view


def test_fractional_dpr_scales_spleen_by_whole_pixels(qapp):
    """At DPR 1.5, Spleen scales to k = 2 whole physical pixels (not 1.5x)."""
    view = _make_bare_label_view(dpr=1.5)
    img = view._glyphs("Photos", view.font, theme.color("text"), 1, halo=False)
    native_h = view._metrics(view.font)[0]
    assert img.height() == native_h * 2
    assert img.devicePixelRatio() == pytest.approx(1.5)


def test_header_footer_and_cloud_labels_do_not_overlap_at_150_percent(qapp):
    """At 150 % scaling (2560x1440 physical = 1707x960 logical), header lines,
    footer legend items, and neighbouring folder labels never overlap."""
    view = _make_bare_label_view(width=1707, height=960, dpr=1.5)
    # Create tight neighbours like Exports / Legacy / Models from package 36.
    exports = Cloud(1, "Exports", "Exports", 170_100_000, 500, 1, "dir", x=300, y=0, r=55, pack=55, loaded=True)
    legacy = Cloud(2, "Legacy", "Legacy", 0, 0, 0, "dir", x=345, y=-45, r=0, pack=30, loaded=True)
    models = Cloud(3, "Models", "Models", 58_000_000, 200, 1, "dir", x=415, y=10, r=38, pack=38, loaded=True)
    exports.extension_bytes = {"jpg": 90_000_000, "png": 80_100_000}
    models.extension_bytes = {"gguf": 40_000_000, "safetensors": 18_000_000}
    view.clouds = [exports, models, legacy]

    drawn_header: list[tuple[QRectF, str]] = []
    orig_text = view._text

    def spy_text(qp, where, a, b=None):
        txt = a if b is None else b
        if isinstance(where, QRectF) and str(txt).strip():
            # Compute tight rendered rect using actual scaled glyph width & height.
            f = qp.font()
            w = view._text_width(f, str(txt))
            h = view._text_height(f)
            flags = 0 if b is None else (a.value if hasattr(a, "value") else int(a))
            if flags & Qt.AlignRight.value:
                x = where.right() - w
            elif flags & Qt.AlignHCenter.value:
                x = where.center().x() - w / 2
            else:
                x = where.left()
            y = where.center().y() - h / 2 if (flags & Qt.AlignVCenter.value) else where.top()
            drawn_header.append((QRectF(x, y, w, h), str(txt)))
        return orig_text(qp, where, a, b)

    view._text = spy_text
    img = QImage(1707, 960, QImage.Format_ARGB32)
    qp = QPainter(img)
    try:
        view._paint_header(qp)
        header_boxes = list(drawn_header)
        drawn_header.clear()
        view._paint_footer(qp, 1.0)
        footer_boxes = list(drawn_header)
        view._paint_cloud_labels(qp, 1.0, 600.0, 480.0)
    finally:
        qp.end()

    for label_set, boxes in (("header", header_boxes), ("footer", footer_boxes)):
        for i, (ra, ta) in enumerate(boxes):
            for rb, tb in boxes[i + 1:]:
                assert not ra.intersects(rb), f"{label_set} overlap: {ta!r} {ra} vs {tb!r} {rb}"

    # Verify resolved cloud label boxes are pairwise disjoint.
    (hits,) = view.cloud_label_cache.values()
    lh = view._text_height(view.font, 1)
    lh2 = view._text_height(view.font_small, 1)
    cloud_boxes = []
    for _ci, part in hits:
        xn, yn, xs, ys, name, sub = part[:6]
        if name is not None:
            cloud_boxes.append((QRectF(xn, yn, view._text_width(view.font, name), lh), name))
        if sub is not None:
            cloud_boxes.append((QRectF(xs, ys, view._text_width(view.font_small, sub), lh2), sub))
    assert len(cloud_boxes) >= 3
    for i, (ra, ta) in enumerate(cloud_boxes):
        for rb, tb in cloud_boxes[i + 1:]:
            assert not ra.intersects(rb), f"cloud label overlap: {ta!r} {ra} vs {tb!r} {rb}"


# --------------------------------------------------------------------------- #
# 5. Test hygiene: diagnostic log isolated to tmp_path                        #
# --------------------------------------------------------------------------- #


def test_diagnostic_log_is_isolated_from_user_appdata(_isolate_diagnostic_log):
    handler = app_module._configure_diagnostics()
    assert handler is not None
    log_path = os.path.abspath(handler.baseFilename)
    assert log_path.startswith(os.path.abspath(str(_isolate_diagnostic_log)))
