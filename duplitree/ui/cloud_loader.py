"""Cloud scene data and the background snapshot loader."""
from __future__ import annotations

import logging
import math
import queue
import random
import re
import sqlite3
from contextlib import closing
import threading
import time
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass, field
from zlib import crc32

import numpy as np
from PySide6.QtGui import QColor

from duplitree.snapshot import root_of, ro_uri
from duplitree.ui import gpu, theme
from duplitree.ui.cloud_layout import pack_colonies, relax, seed, world_radius


CATEGORIES = theme.FILE_CATEGORIES
OTHER = len(CATEGORIES) - 1
EXT_CAT = {ext: i for i, (_, _, exts) in enumerate(CATEGORIES) for ext in exts.split()}
#: Archive/container extensions draw as capsules, text/data extensions as
#: ellipses (the shape vocabulary of tmp/look/cells.html, case-insensitive).
ARCHIVE_EXTS = frozenset("zip 7z rar iso kra tar gz".split())
TEXT_EXTS = frozenset("json txt csv xml md yaml yml ini log".split())
DUST_MAX_SHARE = 0.4   # most of a packing level the "smaller files" puff may take by file count
#: One trailing version token of a file name: a number (optionally v-prefixed),
#: a bracketed number, or the words copy/kopie (120c version series).
_VERSION_TAIL = re.compile(r"^(.*?)[\s_.\-]*(?:v?\d+|\(\d+\)|copy|kopie)$")
_log = logging.getLogger("duplitree.ui.app.cells")


def _version_key(name: str) -> str | None:
    """The series key of a file name: its lower-cased stem with one trailing
    version token removed (``render_001`` -> ``render``, ``report (3)`` ->
    ``report``); ``None`` when the stem carries no version token or the key is
    shorter than three characters.  Two dots of the same extension and key
    form a version series (chromosomes, 120c)."""
    ext = theme.file_extension(name)
    stem = name[: -len(ext) - 1] if ext else name
    m = _VERSION_TAIL.match(stem.lower())
    if m is None or len(m.group(1)) < 3:
        return None
    return m.group(1)


def _chromo_orient(level: list) -> None:
    """Point every chromosome member's long axis at its nearest series member
    (level coordinates, 120c): series members share the level, the extension
    and the name key ``_version_key`` extracted at load."""
    series: dict[tuple[str, str], list] = {}
    for d in level:
        if d.shape == gpu.CHROMO:
            key = _version_key(d.name)
            if key is not None:
                series.setdefault((theme.file_extension(d.name), key), []).append(d)
    for members in series.values():
        for d in members:
            best = None
            for o in members:
                if o is d:
                    continue
                dx, dy = o.x - d.x, o.y - d.y
                d2 = dx * dx + dy * dy
                if best is None or d2 < best[0]:
                    best = (d2, dx, dy)
            if best is not None:
                d.orient = math.atan2(best[2], best[1])


def cat_color(i: int) -> QColor:
    """Anchor colour of category i, from the active theme."""
    return theme.color(CATEGORIES[i][1])

def file_color(cat: int, name: str) -> QColor:
    """Look up a file's colour by extension."""
    return theme.extension_color(theme.file_extension(name))


_file_color = file_color


MODELS = next(i for i, c in enumerate(CATEGORIES) if c[0] == "Models")

#: The mono look's Bayer ordered-dither brightness level (1..8; absent = 0, no
#: dots) per theme anchor of ``FILE_CATEGORIES``.  One source of truth shared by
#: GPU rows, raster cells, the type bar, the legend and the dupes panel.
MONO_LEVEL = {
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

# Folder label colour (see label_color): the hue of the dominant file category,
# saturated in proportion to how much of the folder it fills.
LABEL_SAT_FULL = 0.7       # purity at which the label takes the category's full saturation
LABEL_SAT_NONE = 0.35      # at or below this the folder reads as mixed: neutral grey
LABEL_TINY = 0.01          # below this share of the parent's bytes the label stays neutral
LABEL_MIN_LIGHT = 0.72     # HSL lightness floor, so a label always sits above the dust
LABEL_CONTRAST = 7.0       # WCAG contrast of the label against the view background


def _wcag_lum(color: QColor) -> float:
    """Relative luminance (WCAG) of an sRGB colour, 0..1."""
    def linear(v: int) -> float:
        v /= 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    return 0.2126 * linear(color.red()) + 0.7152 * linear(color.green()) \
        + 0.0722 * linear(color.blue())


def wcag_contrast(a: QColor, b: QColor) -> float:
    """WCAG contrast ratio of two colours (>= 1; 7:1 is the target for these labels)."""
    la, lb = _wcag_lum(a), _wcag_lum(b)
    hi, lo = (la, lb) if la >= lb else (lb, la)
    return (hi + 0.05) / (lo + 0.05)


def label_color(cat: int | str, purity: float) -> QColor:
    """Label colour for a folder's dominant extension (or legacy category index) at `purity`."""
    if purity <= LABEL_SAT_NONE:
        return theme.color("label_mixed")
    base = theme.extension_color(cat) if isinstance(cat, str) else cat_color(cat)
    # The binding's getHslF() gives h in 0..1; fromHsl takes degrees and 0..255 scales.
    h, s, l = base.getHslF()[:3]
    h_deg = h * 360.0
    share = 1.0 if purity >= LABEL_SAT_FULL \
        else (purity - LABEL_SAT_NONE) / (LABEL_SAT_FULL - LABEL_SAT_NONE)
    s *= share
    l = max(l, LABEL_MIN_LIGHT)
    bg = theme.color("bg")
    for _ in range(24):
        col = QColor.fromHsl(int(round(h_deg)), int(round(s * 255)), int(round(l * 255)))
        if wcag_contrast(col, bg) >= LABEL_CONTRAST:
            return QColor(col.red(), col.green(), col.blue())
        l = min(1.0, l + 0.02)
    return QColor(255, 255, 255)


def folder_label(cat: int | str | None, purity: float, folder_bytes: int, parent_bytes: int):
    """The label colour of one folder, or None for neutral grey (no files or tiny share)."""
    if cat is None or parent_bytes <= 0 or folder_bytes < LABEL_TINY * parent_bytes:
        return None
    return label_color(cat, purity)


def folder_tint(ext: str | None, purity: float) -> QColor | None:
    """Membrane tint for a folder: its dominant extension colour, or neutral grey when mixed."""
    if ext is None:
        return None
    if purity <= LABEL_SAT_NONE:
        return theme.color("label_mixed")
    return theme.extension_color(ext)


def _dominant_extension(ext_bytes: dict[str, int], total_bytes: int) -> tuple[str | None, int | None, float]:
    """Return (dominant_ext, category_index, purity) from recursive per-extension byte totals."""
    best_ext: str | None = None
    best_bytes = 0
    for ext, nbytes in ext_bytes.items():
        if nbytes > best_bytes or (nbytes == best_bytes and nbytes > 0 and (best_ext is None or ext < best_ext)):
            best_ext, best_bytes = ext, nbytes
    if best_ext is None or total_bytes <= 0:
        return None, None, 0.0
    return best_ext, EXT_CAT.get(best_ext, OTHER), min(1.0, best_bytes / total_bytes)


def categorize(name: str, path: str = "") -> int:
    ext = name.rsplit(".", 1)[-1].lower().rstrip("~") if "." in name else ""
    if not ext and ("/blobs/" in path or "huggingface/" in path or "/xet/" in path):
        return MODELS      # model caches store weights as extensionless content blobs
    return EXT_CAT.get(ext, OTHER)


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


@dataclass
class Dot:
    name: str
    path: str
    size: int
    cat: int
    dust: int = 0            # > 0: aggregate of this many smaller files
    x: float = 0.0
    y: float = 0.0
    r: float = 0.0
    phase: float = 0.0
    shape: int = 0           # gpu.CIRCLE/BEAN/CHROMO/CAPSULE/ELLIPSE/AMOEBA
    orient: float = 0.0      # long-axis orientation of a capsule/ellipse (rad)
    twin_dir: float | None = None   # world angle toward the dupe twin (bean, 120c)
    specks: list = field(default_factory=list)   # dust only: (radius share, angle) per speck
    gone: str = ""            # "bin", "trash" or "moved" after a removal
    px: float = 0.0           # physics offset from the packed home position (world units)
    py: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    hscale: float = 1.0       # organic hover scale factor (1.0 at rest)
    hscale_v: float = 0.0
    g: int = -1               # subfolder group inside its cloud, -1 = directly in the cloud
    speck_extensions: tuple[str, ...] = ()
    speck_sizes: tuple[float, ...] = ()   # per-speck size scale (1.0 = the old uniform dust)


@dataclass
class Group:
    """Second level: a subfolder bubble inside a folder cloud (position relative to the cloud)."""
    id: int
    name: str
    path: str
    bytes: int
    files: int
    x: float = 0.0
    y: float = 0.0
    r: float = 0.0
    px: float = 0.0
    py: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    sx: float = 0.0
    sy: float = 0.0
    dots: list = field(default_factory=list)
    label_ext: str | None = None      # dominant extension by recursive bytes (None: no files)
    label_cat: int | None = None      # dominant file category by bytes (None: no files)
    label_purity: float = 0.0         # dominant bytes / folder bytes, 0..1
    label_color: QColor | None = None  # the folder's name colour (None: neutral grey)
    tint: QColor | None = None        # membrane colour from dominant extension
    extension_bytes: dict[str, int] = field(default_factory=dict)


@dataclass
class Cloud:
    id: int | None
    name: str
    path: str
    bytes: int
    files: int
    folders: int
    kind: str                # "dir", "loose" (files directly in the folder) or "more"
    x: float = 0.0
    y: float = 0.0
    r: float = 0.0
    hx: float = 0.0          # home position from the layout; x, y move around it
    hy: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    sx: float = 0.0
    sy: float = 0.0
    dots: list[Dot] = field(default_factory=list)
    groups: list = field(default_factory=list)   # subfolder bubbles (Group), second level
    loaded: bool = False
    loaded_t: float = 0.0    # when its files arrived; they fade in from then
    tint: QColor | None = None
    pack: float = 0.0        # packing radius: r, but at least room for the label
    label_ext: str | None = None      # dominant extension by recursive bytes (None: no files)
    label_cat: int | None = None      # dominant file category by bytes (None: no files)
    label_purity: float = 0.0         # dominant bytes / folder bytes, 0..1
    label_color: QColor | None = None  # the folder's name colour (None: neutral grey)
    members: tuple[str, ...] = ()      # positive-byte folder paths represented by a "more" cloud
    extension_bytes: dict[str, int] = field(default_factory=dict)  # total bytes per extension in this cloud
    tint_cat: int | None = None
    root_cloud: bool = False


@dataclass
class FolderScene:
    row: tuple
    crumbs: list
    clouds: list[Cloud]


def read_folder(con, folder_id, root_label, limit) -> FolderScene:
    row = con.execute(
        "SELECT e.id, e.name, e.path, e.parent_id, COALESCE(s.bytes, 0), COALESCE(s.files, 0), "
        "COALESCE(s.subfolders, 0) FROM entries e LEFT JOIN stats s ON s.entry_id = e.id WHERE e.id = ?",
        (folder_id,)).fetchone()
    _, name, _, _, total, files, _ = row
    crumbs, cur = [], folder_id
    while cur is not None:
        cid, cname, cur = con.execute(
            "SELECT id, name, parent_id FROM entries WHERE id = ?", (cur,)).fetchone()
        crumbs.append((cid, cname or root_label.rstrip("\\/")))
    kids = con.execute(
        "SELECT e.id, e.name, e.path, COALESCE(s.bytes, 0), COALESCE(s.files, 0), COALESCE(s.subfolders, 0) "
        "FROM entries e LEFT JOIN stats s ON s.entry_id = e.id WHERE e.parent_id = ? AND e.is_dir = 1 "
        "ORDER BY 4 DESC", (folder_id,)).fetchall()
    clouds = [Cloud(i, n, p, b, f, s, "dir")
              for i, n, p, b, f, s in kids[:limit]
              if b > 0 or f > 0]
    # Zero-byte folders are not empty (they have files): they stay in the scene
    # by file count, not by bytes.
    more = [k for k in kids[limit:] if k[3] > 0 or k[4] > 0]
    if more:
        clouds.append(Cloud(None, f"+{len(more)} more folders", "", sum(k[3] for k in more),
                            sum(k[4] for k in more), sum(k[5] for k in more), "more",
                            members=tuple(k[2] for k in more)))
    loose_bytes = total - sum(k[3] for k in kids)
    loose_files = files - sum(k[4] for k in kids)
    if loose_files > 0:
        loose_name = name or root_label.rstrip("\\/")
        clouds.append(Cloud(None, f"{loose_name} (files)", "", loose_bytes, loose_files, 0, "loose"))
    if row[3] is None:
        for cloud in clouds:
            cloud.root_cloud = True
    return FolderScene(row, crumbs[::-1], clouds)


#: Smallest radius a cloud, cell or subfolder bubble is drawn with: content that
#: has files but zero bytes (a 0-byte file, an empty folder with empties in it)
#: would compute a world radius of 0 and vanish from the picture.
MIN_DRAWABLE_RADIUS = 6.0
#: Seam between size colonies as a share of the level's median packing radius.
COLONY_GAP_RATIO = 0.08


def layout_clouds(clouds: list[Cloud], total: int, width: int, height: int,
                  bubble_of=None, *, preview: bool = False) -> None:
    from duplitree.ui.clouds import DENSITY

    for c in clouds:
        r = world_radius(c.bytes, total) / math.sqrt(DENSITY)
        # Zero-byte content keeps a minimum drawable size: it has files, so it
        # must stay visible; true-size radii are untouched.
        c.r = r if r > 0 else MIN_DRAWABLE_RADIUS
    avail_w, avail_h = max(width, 300), max(height, 200)
    aspect = avail_w / avail_h
    if len(clouds) > 32:
        # Crowded folder (many subfolders): only the bubbles large enough to
        # carry a resting label (screen radius >= 24 px, at most the top 24)
        # reserve label space; every smaller satellite keeps its true
        # proportional size with a small clickable floor, so the pack stays
        # dense and the layout fast.
        scale = 1.0
        for _ in range(2):
            area = math.pi * sum(
                (max(c.r, 42.0 / scale) if c.r * scale >= 24.0 else max(c.r, 7.0 / scale)
                 + 6.0 / scale) ** 2 for c in clouds) or 1.0
            scale = math.sqrt(avail_w * avail_h * 0.62 / area)
        label = set()
        for c in sorted(clouds, key=lambda c: -c.r * scale):
            if c.r * scale < 24.0:
                break                       # sorted descending: the rest are smaller
            label.add(id(c))
            if len(label) == 24:
                break
        for c in clouds:
            c.pack = max(c.r, 42.0 / scale) if id(c) in label else max(c.r, 7.0 / scale)
        gap = 6.0 / scale
        # The initial pass converges fast (the vectorized relax stops as soon
        # as no pair overlaps, so the high caps cost nothing when settling
        # comes early); the aspect passes then correct one large stretch per
        # pass (g clamp 0.75..1.33), so a dense pack settles in one or two
        # passes instead of four or five small ones.
        iters0, iters1 = (30, 12) if preview else (75, 16)
        g_lo, g_hi, g_exp = 0.75, 1.33, -0.5
        passes = 6
    else:
        scale = 1.0
        for _ in range(2):
            area = math.pi * sum((max(c.r, 62 / scale) + 13 / scale) ** 2 for c in clouds) or 1.0
            scale = math.sqrt(avail_w * avail_h * 0.62 / area)
        for c in clouds:
            c.pack = max(c.r, 62 / scale)
        gap = 14 / scale
        iters0, iters1 = (40, 12) if preview else (160, 50)
        g_lo, g_hi, g_exp = 0.87, 1.15, -0.35
        passes = 2 if preview else 12
    clouds.sort(key=lambda c: -c.pack)
    proxies = [Cloud(None, "", "", 0, 0, 0, "", r=c.pack) for c in clouds]
    seed(proxies, aspect)
    if bubble_of is not None:
        pairs = [(p, b) for c, p in zip(clouds, proxies) if (b := bubble_of(c))]
        if pairs:
            f = math.sqrt(sum(p.r * p.r for p, _ in pairs) / max(sum(b[2] ** 2 for _, b in pairs), 1e-12))
            stretch = math.sqrt(aspect)
            for p, (bx, by, _) in pairs:
                p.x, p.y = bx * f * stretch, by * f / stretch
    if proxies:
        relax(proxies, gap=gap, iters=iters0, pull=0.04, aspect=aspect)
        for _ in range(passes):
            bw = max(p.x + p.r for p in proxies) - min(p.x - p.r for p in proxies)
            bh = max(p.y + p.r for p in proxies) - min(p.y - p.r for p in proxies)
            ratio = (bw / max(bh, 1e-6)) / aspect
            if abs(ratio - 1) < 0.04:
                break
            g = min(g_hi, max(g_lo, ratio ** g_exp))
            for p in proxies:
                p.x, p.y = p.x * g, p.y / g
            relax(proxies, gap=gap, iters=iters1, pull=0.008, aspect=aspect)
    for c, p in zip(clouds, proxies):
        c.x = c.hx = p.x
        c.y = c.hy = p.y


def prepare_root(db: str, width: int, height: int) -> tuple[str, FolderScene]:
    from duplitree.ui.clouds import MAX_CLOUDS, CloudView

    with closing(sqlite3.connect(ro_uri(db), uri=True)) as con:
        root_id, root_label = root_of(con)
        scene = read_folder(con, root_id, root_label, MAX_CLOUDS)
    layout_clouds(scene.clouds, scene.row[4], width - 2 * CloudView.MARGIN,
                  height - CloudView.HEAD - CloudView.FOOT - CloudView.LABEL)
    return root_label, scene


def most_type_folder(db: str, pred_sql: str, params: tuple) -> tuple[int, str] | None:
    """The (id, path) of the folder holding the most bytes of the files matching
    ``pred_sql`` (a ``file_extension`` predicate), over the whole snapshot.

    A fresh read-only connection is opened for the queries, so the call is safe
    from any thread (the type-bar click runs it on a worker thread; the UI thread
    never waits on it and never runs the SQL itself)."""
    with closing(sqlite3.connect(ro_uri(db), uri=True)) as con:
        con.create_function("file_extension", 1, theme.file_extension, deterministic=True)
        row = con.execute(
            "SELECT parent_id, SUM(size) FROM entries "
            f"WHERE is_dir = 0 AND {pred_sql} "
            "GROUP BY parent_id ORDER BY 2 DESC LIMIT 1", params).fetchone()
        if row is None:
            return None
        path = con.execute("SELECT path FROM entries WHERE id = ?", (row[0],)).fetchone()[0]
    return row[0], path


def dot_rows(dots, mono: bool = False) -> tuple:
    """The circle rows of one file list in world units, as (rows, bx, by, owner).

    A pure function of the dots (positions, radii, colours, dust, phases), so the
    loader thread builds it where the layout is computed; the view only uploads the
    buffer.  Spreading that build over frames (the old ROWS_PER_FRAME budget) made
    late deliveries pop in after the scene fade once the loader started yielding the
    GIL (F2), so the build now travels with the delivery instead.

    Columns 10/11 carry the cell shape: FILE rows the shape id and its orientation,
    DUST rows the amoeba shape (the puff is the aggregate's organic outline), SPECK
    rows the speck's polar position (its radial share scaled to stay inside the
    amoeba); NUCLEUS, GONE rows keep zeros.

    With ``mono`` (the mono look) the FILE rows carry the category's Bayer
    level (``MONO_LEVEL``, 0 = none) in the red colour slot (g = b = 0, alpha
    unchanged); the fragment shader reads it from there and paints the mono look.
    DUST and SPECK rows stay identical to colour (mono desaturates them to grey).
    Every other column and every other row kind stays exactly as in colour."""
    out, owner = [], []
    # The amoeba's narrowest drawn radius share: a speck at this share of the
    # dust radius is inside the contour at every angle and flow phase.
    u_scale = (1.0 - gpu.AMOEBA_AMP) * gpu.SHAPE_NORM[gpu.AMOEBA]
    for di, d in enumerate(dots):
        if d.gone:
            out.append((d.x, d.y, d.r, gpu.GONE, 0.0, 0.0, 0.0, 1.0, 0.0, d.phase, 0.0, 0.0))
            owner.append(di)
        elif d.dust:
            out.append((d.x, d.y, d.r, gpu.DUST, 0.0, 0.0, 0.0, 1.0, 0.0, d.phase,
                        float(gpu.AMOEBA), 0.0))
            owner.append(di)
            exts = d.speck_extensions
            sizes = d.speck_sizes
            for idx_s, (u, angle) in enumerate(d.specks):
                extension = exts[idx_s] if idx_s < len(exts) else ""
                rgb = theme.extension_color(extension)
                # the swirl stays inside the dust circle: the row carries the plain
                # dust radius and the speck's size scale (column 8, shader-sized);
                # small dust is airier, larger grains slightly more present
                sz = sizes[idx_s] if idx_s < len(sizes) else 1.0
                alpha = min(0.94, 0.56 + 0.32 * min(1.0, sz / 1.8))
                out.append((d.x, d.y, d.r, gpu.SPECK, rgb.redF(), rgb.greenF(), rgb.blueF(),
                            alpha, sz, d.phase, u * u_scale, angle))
                owner.append(di)
        else:
            if mono:
                # Dot.cat is the FILE_CATEGORIES index (categorize()); its anchor
                # name keys the level table.  Categories without an entry (0) draw
                # no dots.
                level = float(MONO_LEVEL.get(CATEGORIES[d.cat][1], 0))
                r, g, b = level, 0.0, 0.0
            else:
                rgb = file_color(d.cat, d.name)
                r, g, b = rgb.redF(), rgb.greenF(), rgb.blueF()
            # A bean wins over every other shape (120c): the dupe link is the
            # newest fact about the dot, and the bean is drawn at its packed
            # radius, scaled to fit inside it (gpu._BEAN_FIT).
            if d.twin_dir is not None:
                shape, orient = float(gpu.BEAN), d.twin_dir
            else:
                shape, orient = float(d.shape), d.orient
            out.append((d.x, d.y, d.r, gpu.FILE, r, g, b, 1.0, 0.0, d.phase,
                        shape, orient))
            # The nucleus row keeps the file colour (the mono look hides it;
            # only the FILE rows carry the Bayer level).
            if mono:
                rgb = file_color(d.cat, d.name)
                nr, ng, nb = rgb.redF(), rgb.greenF(), rgb.blueF()
            else:
                nr, ng, nb = r, g, b
            out.append((d.x, d.y, d.r, gpu.NUCLEUS, nr, ng, nb, 1.0, 0.0, d.phase, 0.0, 0.0))
            owner += [di, di]
    rows = gpu.rows(out)
    return rows, rows[:, 0].copy(), rows[:, 1].copy(), np.asarray(owner, dtype=np.intp)


#: A jobs-queue entry that only wakes the loader thread (it is blocked on
#: ``jobs.get()``); the loop then drains the scene-request queue at its top.
_WAKE = object()
PREFETCH = -1            # cell job index of a soft prefetch job: fills the cache, delivers nothing
PREFETCH_PAUSE = 0.05    # least pause (s) after each prefetch job
PREFETCH_SHARE = 0.8     # prefetch stops once the cache holds this share of its budget


class Loader(threading.Thread):
    """Fills clouds with their largest files on its own read-only connection."""

    def __init__(self, db: str, out: queue.Queue, unwrap_subfolders: bool = False):
        super().__init__(daemon=True)
        self.db, self.out, self.jobs, self.gen = db, out, queue.Queue(), 0
        # Strictly linear folder hierarchy (the default): a cloud shows its
        # direct child subfolders.  Only when the flag is on does a child that
        # holds most (>= 80 %) of the cloud get opened up into its own
        # subfolders.  The loader thread reads it per job, so the settings
        # window may flip it live (it then re-opens the current folder).
        self.unwrap_subfolders = unwrap_subfolders
        # Scene requests (navigation destinations): built here on the loader
        # thread and handed back on scene_out, so the UI thread never runs the
        # destination's SQL or pack (F5).
        self.scene_jobs: queue.Queue = queue.Queue()
        self.scene_out: queue.Queue = queue.Queue()
        # Cleared while a zoom animation runs: background work (pure Python, holds the GIL)
        # waits, so every frame of the animation gets the whole interpreter.
        self.quiet = threading.Event()
        self.quiet.set()
        # Set by request_scene: a queued scene request interrupts a parked
        # cell job's quiet wait, so the destination is built while it plays.
        self._scene_wake = threading.Event()
        self._stopping = threading.Event()
        self.first = True              # the first job of a folder may run during the zoom
        # The scene the jobs fill: the view's cloud list, handed over by open_folder.
        # Settled home positions of a grown scene go back with the delivery (F3).
        self.scene: list[Cloud] = []
        self.settled: dict[tuple[int, int], list[tuple[float, float]]] = {}
        # Per-cloud (query_ms, layout_ms) recorded in-thread before the delivery
        # is queued; keyed by cloud index (bounded by the clouds per folder).
        # Read by tools/bench_load.py; the view never touches it.
        self.timings: dict[int, tuple[float, float]] = {}
        # Time the read-only connection took to open, in the loader thread;
        # read by tools/bench_load.py and the startup probes.
        self.db_open_ms: float | None = None
        # The view's look ("colour" / "mono"): the row builds read it per job,
        # so a mono view gets pitch-carrying rows on the loader thread too.
        self.look = "colour"
        # Bounded LRU of finished deliveries so a repeated visit to a folder is
        # instant: keyed by the full job signature (a changed folder misses), the
        # value is a snapshot of (dots, hull, groups).  Each snapshot holds fresh
        # Dot/Group copies that share only the read-only speck lists, so the view's
        # later mutations (physics offsets, "gone" flags) of the delivered originals
        # never reach the cache; a hit hands out another fresh copy of the snapshot.
        self._cache: OrderedDict[tuple, tuple] = OrderedDict()
        self._cache_dots = 0
        # Soft prefetch (see _next_job): subfolder ids of the scene of _prefetch_gen, then
        # their clouds' cell jobs (cloud, k, total, folder_id).
        self._prefetch: deque = deque()
        self._prefetch_gen = -1
        self._prefetch_t0: float | None = None
        # GPU row buffers prebuilt on this thread (dot_rows), keyed by (gen, cloud
        # index) until the view takes them.  A side channel keeps the delivery
        # queue in its five-element shape, which tools/bench_*.py also unpack.
        self._rowlock = threading.Lock()
        self._rowdata: dict[tuple[int, int], tuple | None] = {}

    CACHE_MAX_DOTS = 60000    # budget of the delivery cache: at most this many dots

    @staticmethod
    def _copy_payload(dots, hull, groups):
        """A fresh delivery copy of a finished (dots, hull, groups) payload.

        New Dot/Group objects so the view's per-visit mutations (px/py/vx/vy
        physics offsets, the ``gone`` flag) cannot corrupt the cached snapshot;
        the speck lists are read-only after delivery and are shared, which keeps
        the copy far cheaper than a deepcopy (a dust dot can carry hundreds of
        specks).
        """
        return ([Dot(d.name, d.path, d.size, d.cat, dust=d.dust,
                     x=d.x, y=d.y, r=d.r, phase=d.phase, shape=d.shape, orient=d.orient,
                     specks=d.specks, g=d.g, speck_extensions=d.speck_extensions,
                     speck_sizes=d.speck_sizes) for d in dots],
                hull,
                [Group(g.id, g.name, g.path, g.bytes, g.files,
                       x=g.x, y=g.y, r=g.r,
                       label_ext=g.label_ext, label_cat=g.label_cat,
                       label_purity=g.label_purity, label_color=g.label_color,
                       tint=g.tint, extension_bytes=dict(g.extension_bytes)) for g in groups])

    @staticmethod
    def _cloud_label(cloud: Cloud, dots: list[Dot], parent_bytes: int,
                     ext_bytes: dict[str, int] | None = None) -> None:
        """Compute cloud membrane tint and label colour from recursive per-extension bytes."""
        if ext_bytes is not None:
            ext, cat, purity = _dominant_extension(ext_bytes, cloud.bytes)
        else:
            by_ext: dict[str, int] = {}
            by_cat: dict[int, int] = {}
            for d in dots:
                if not d.dust:
                    ex = theme.file_extension(d.name)
                    by_ext[ex] = by_ext.get(ex, 0) + d.size
                    by_cat[d.cat] = by_cat.get(d.cat, 0) + d.size
            ext, cat, purity = _dominant_extension(by_ext, cloud.bytes)
            if by_cat:
                cat = max(by_cat, key=by_cat.get)
        cloud.label_ext, cloud.label_cat, cloud.label_purity = ext, cat, purity
        cloud.label_color = folder_label(ext, purity, cloud.bytes, parent_bytes)
        cloud.tint = folder_tint(ext, purity)
        cloud.tint_cat = cat

    @staticmethod
    def _group_labels(groups: list[Group], by_group: dict[int, list[Dot]],
                      parent_bytes: int,
                      group_bytes: dict[int, Counter] | None = None) -> None:
        """Compute each subfolder bubble's membrane tint and label colour recursively."""
        for gi, g in enumerate(groups):
            if group_bytes is not None:
                gb = group_bytes.get(gi, {})
                g.extension_bytes = dict(gb)
                ext, cat, purity = _dominant_extension(gb, g.bytes)
            else:
                by_ext: dict[str, int] = {}
                by_cat: dict[int, int] = {}
                for d in by_group.get(gi, ()):
                    if not d.dust:
                        ex = theme.file_extension(d.name)
                        by_ext[ex] = by_ext.get(ex, 0) + d.size
                        by_cat[d.cat] = by_cat.get(d.cat, 0) + d.size
                g.extension_bytes = dict(by_ext)
                ext, cat, purity = _dominant_extension(by_ext, g.bytes)
                if by_cat:
                    cat = max(by_cat, key=by_cat.get)
            g.label_ext, g.label_cat, g.label_purity = ext, cat, purity
            g.label_color = folder_label(ext, purity, g.bytes, parent_bytes)
            g.tint = folder_tint(ext, purity)

    def stop(self) -> None:
        """End the thread (it is a daemon and also exits with the process)."""
        self._stopping.set()
        self.quiet.set()          # a worker parked in the quiet wait wakes at once
        self.jobs.put(None)

    def clear_cache(self) -> None:
        """Drop every cached delivery (e.g. after a rescan replaces the data)."""
        self._cache.clear()
        self._cache_dots = 0
        with self._rowlock:
            self._rowdata.clear()
            self.settled.clear()

    def _publish_rows(self, gen: int, idx: int, rowdata, look: str = "colour") -> None:
        """Hand a prebuilt GPU row buffer to the view (see ``take_rows``).  Entries
        of older generations are dropped, which bounds the channel to one folder."""
        with self._rowlock:
            self._rowdata[(gen, idx)] = (look, rowdata) if rowdata is not None else None
            for key in [k for k in self._rowdata if k[0] != gen]:
                del self._rowdata[key]
                self.settled.pop(key, None)

    def take_rows(self, gen: int, idx: int, look: str | None = None):
        """The row buffer published for one delivery, or None (taken once, or
        discarded when built for a different look than ``look``)."""
        with self._rowlock:
            entry = self._rowdata.pop((gen, idx), None)
        if entry is None:
            return None
        built_look, rowdata = entry
        if look is not None and built_look != look:
            return None
        return rowdata

    def take_homes(self, gen: int, idx: int):
        with self._rowlock:
            return self.settled.pop((gen, idx), None)

    def _settle_homes(self, gen: int, idx: int, scene: list[Cloud], cloud: Cloud, hull: float) -> None:
        if not scene or hull <= cloud.pack:
            return
        proxies = [Cloud(None, "", "", 0, 0, 0, "", x=c.hx, y=c.hy, r=c.r,
                         pack=hull if c is cloud else c.pack) for c in scene]
        relax(proxies, gap=0, iters=40, pull=0.0, radius="pack")
        with self._rowlock:
            if gen == self.gen:
                self.settled[gen, idx] = [(p.x, p.y) for p in proxies]

    def run(self) -> None:
        t0 = time.perf_counter()
        try:
            with closing(sqlite3.connect(ro_uri(self.db), uri=True)) as con:
                self.db_open_ms = time.perf_counter() - t0
                self._load_jobs(con)
        except Exception as exc:
            # The snapshot became unreadable (or a query raised) and this thread
            # is about to die: deliver the failure on the result channel (the
            # exception in the dots slot, idx -1) so the view never waits for
            # deliveries that will never come.  A failed scene request reports
            # on scene_out instead and leaves this worker alive.
            self.out.put((self.gen, -1, exc, 0.0, []))

    def request_scene(self, seq: int, gen: int, folder_id: int, root_label: str, seed_from,
                      width: int, height: int, first_path: str | None = None) -> None:
        """Ask this thread to build the destination scene (SQL + pack); the
        result is handed back on ``scene_out`` tagged with the view's request
        number ``seq`` (``gen`` drops the job if a newer scene was installed
        in the meantime)."""
        self.scene_jobs.put((seq, gen, folder_id, root_label, seed_from, width, height, first_path))
        self.jobs.put(_WAKE)      # wake the thread if it is blocked on jobs.get()
        self._scene_wake.set()    # ... or parked in a cell job's quiet wait

    def _run_scene_job(self, job) -> None:
        seq, gen, folder_id, root_label, seed_from, width, height, _first_path = job
        if gen != self.gen or self._stopping.is_set():
            return
        from duplitree.ui import clouds as _clouds
        from duplitree.ui.clouds import CloudView
        from duplitree.ui.cloud_motion import CloudMotion
        try:
            with closing(sqlite3.connect(ro_uri(self.db), uri=True)) as con:
                scene = read_folder(con, folder_id, root_label, _clouds.MAX_CLOUDS)
            bubble_of = None
            if seed_from is not None and seed_from.groups:
                bubble_of = lambda c: CloudMotion._bubble_of(seed_from, c)
            layout_clouds(scene.clouds, scene.row[4],
                          width - 2 * CloudView.MARGIN,
                          height - CloudView.HEAD - CloudView.FOOT - CloudView.LABEL,
                          bubble_of)
        except Exception as exc:
            # The destination is unreadable (e.g. the folder is gone): report it
            # on the scene channel tagged with the request number, so the view
            # can discard a superseded failure and unwind only the matching
            # navigation; the worker keeps running for the next request.
            if gen == self.gen and not self._stopping.is_set():
                self.scene_out.put((seq, exc))
            return
        if gen == self.gen and not self._stopping.is_set():
            self.scene_out.put((seq, scene))

    # Pure SQL handles 0-dot and 1-dot names without acquiring the Python GIL;
    # multi-dot names and leading-dot names fall back to the registered UDF.
    _EXT_SQL = (
        "CASE "
        "WHEN instr(name, '.') = 0 THEN '' "
        "WHEN instr(name, '.') = 1 THEN file_extension(name) "
        "WHEN instr(substr(name, instr(name, '.') + 1), '.') = 0 "
        "THEN lower(substr(name, instr(name, '.') + 1)) "
        "ELSE file_extension(name) END"
    )

    def _extension_counts(self, con, cloud: Cloud, groups: list[Group],
                          folder_id: int, gen: int | None = None):
        """Return full recursive byte totals, per-bucket file counts, and per-group byte totals."""
        counts = {-1: Counter()}
        group_bytes: dict[int, Counter] = {}
        totals = Counter()

        def add(where, args, index):
            if gen is not None and (gen != self.gen or self._stopping.is_set()):
                return
            bucket = counts.setdefault(index, Counter())
            gbytes = group_bytes.setdefault(index, Counter()) if index >= 0 else None
            for ext, count, size in con.execute(
                f"SELECT {self._EXT_SQL} AS ext, COUNT(*), SUM(size) FROM entries "
                f"WHERE is_dir = 0 AND {where} GROUP BY ext", args
            ):
                key = ext.lower() if ext else ""
                nbytes = size or 0
                bucket[key] += count
                totals[key] += nbytes
                if gbytes is not None:
                    gbytes[key] += nbytes
            time.sleep(0)

        if cloud.kind == "loose":
            add("parent_id = ?", (folder_id,), -1)
        elif cloud.kind == "more":
            for path in cloud.members:
                add("path > ? AND path < ?", (path + "/", path + "0"), -1)
        elif cloud.kind == "dir" and cloud.files:
            low, high = cloud.path + "/", cloud.path + "0"
            # Sort by group.path + "/" so the half-open subtree intervals (g+"/", g+"0")
            # are strictly disjoint and ordered even when names contain '-' or '.' (< '/').
            for index, group in sorted(enumerate(groups), key=lambda item: item[1].path + "/"):
                start = group.path + "/"
                if low < start:
                    add("path >= ? AND path < ?", (low, start), -1)
                low = group.path + "0"
                add("path > ? AND path < ?", (start, low), index)
            if low < high:
                add("path >= ? AND path < ?", (low, high), -1)
        return totals, counts, group_bytes

    @staticmethod
    def _dust_specks(dot: Dot, counts: Counter, path: str, fallback: Counter | None = None,
                     *, ext_bytes: Counter | None = None, ref_bytes: float = 0) -> None:
        seed = crc32(path.encode("utf-8", "surrogatepass"), 0xD057)
        rng = random.Random(seed)
        n = min(140, max(1, int(20 * math.log10(dot.dust + 1) ** 1.4)))
        types = sorted((ext, count) for ext, count in counts.items() if count > 0)
        if not types and fallback:
            types = sorted((ext, count) for ext, count in fallback.items() if count > 0)
        if not types:
            types = [("", 1)]
        extensions, weights = zip(*types)
        # Stratified sampling keeps even a small set of specks close to the observed mix.
        population = sum(weights)
        offset = rng.random()
        samples = []
        index, end = 0, weights[0]
        for i in range(n):
            position = (i + offset) * population / n
            while position >= end:
                index += 1
                end += weights[index]
            samples.append(extensions[index])
        rng.shuffle(samples)
        dot.speck_extensions = tuple(samples)
        # Size-representative grains: the pool's mean file size (blended with the
        # speck's own extension mean) maps to a log-scaled baseline (4 KiB -> ~0.70,
        # 64 KiB -> ~0.95, 1 MiB -> ~1.25, 16 MiB+ -> ~1.50, zero bytes -> 0.60),
        # mildly moderated by the pool's total size; a heavy-tailed random factor
        # then makes ~10-15% of the grains stand out as larger soft blobs.
        mean_b = max(dot.size, 0) / max(dot.dust, 1)
        specks: list[tuple[float, float]] = []
        sizes: list[float] = []
        for ext in samples:
            file_b = mean_b
            if ext_bytes is not None and counts.get(ext, 0) > 0 and ext in ext_bytes:
                ext_mean = max(ext_bytes.get(ext, 0), 0) / max(counts.get(ext, 0), 1)
                file_b = (mean_b + ext_mean) / 2
            if file_b <= 0:
                base = 0.60
            else:
                base = 0.70 + (math.log2(file_b) - 12) * 0.066
                if ref_bytes > 0:
                    base *= min(1.2, max(0.8, (file_b / ref_bytes) ** 0.25))
                base = min(1.55, max(0.65, base))
            sz = min(2.35, max(0.45, base * (0.55 + 1.15 * rng.random() ** 2.1)))
            u_max = max(0.35, 1.0 - 0.14 * sz)
            specks.append((math.sqrt(rng.random()) * u_max, rng.random() * math.tau))
            sizes.append(sz)
        dot.specks = specks
        dot.speck_sizes = tuple(sizes)

    def _load_jobs(self, con: sqlite3.Connection) -> None:
        from duplitree.ui import clouds

        con.create_function("file_extension", 1, theme.file_extension, deterministic=True)

        parked = None
        while not self._stopping.is_set():
            # Scene requests run regardless of quiet: while a zoom plays
            # (the loader otherwise idle) this is exactly when the destination
            # scene must be built.  Clear _scene_wake *before* draining so any
            # request arriving concurrently sets it again without a lost wake.
            self._scene_wake.clear()
            best = None
            while True:
                try:
                    sjob = self.scene_jobs.get_nowait()
                except queue.Empty:
                    break
                if sjob[1] == self.gen and (best is None or sjob[0] > best[0]):
                    best = sjob
            if best is not None:
                self._run_scene_job(best)
                continue
            if parked is not None:
                job, parked = parked, None
            else:
                job = self._next_job(con)
            if job is None:
                break
            if job is _WAKE:
                continue      # only here to wake this thread: drain scene_jobs again
            try:
                gen, idx, cloud, k, total, folder_id = job
                if gen != self.gen or self._stopping.is_set():
                    continue
                if idx != PREFETCH and self._prefetch_gen != gen:
                    # A new scene: once its own cells are in, its subfolders load softly.
                    self._prefetch_gen = gen
                    self._prefetch = deque(c.id for c in sorted(self.scene, key=lambda c: -c.bytes)
                                           if c.kind == "dir" and c.id is not None)
                con.set_progress_handler(self._prefetch_yield if idx == PREFETCH else None, 20000)
                scene = self.scene
                # Every job waits out a running zoom flight (quiet is clear during
                # zoom).  Only the first job of a newly opened folder may run while
                # the zoom plays so the first delivery arrives promptly for the
                # landing picture's dissolve gate.
                if not self.first:
                    # Park until the animation is over; a queued scene request or a
                    # stop interrupts the wait without rotating this job behind later
                    # clouds in self.jobs.
                    woken = False
                    while not self.quiet.is_set() and not self._stopping.is_set():
                        if self._scene_wake.is_set():
                            woken = True
                            break
                        self.quiet.wait(0.05)
                        if self._scene_wake.is_set():
                            woken = True
                            break
                    if woken:
                        if gen == self.gen and not self._stopping.is_set():
                            parked = job
                        continue
                if gen != self.gen or self._stopping.is_set():
                    continue
                if idx != PREFETCH:
                    self.first = False
                t0 = time.perf_counter()
                # The startup layout is visible before the first delivery. Its
                # membranes already represent the folder byte totals.
                content_radius = cloud.r if cloud.root_cloud else None
                key = (cloud.kind, cloud.id, cloud.path, cloud.bytes, cloud.files,
                       cloud.folders, k, total, folder_id, cloud.members,
                       self.unwrap_subfolders, content_radius)
                hit = self._cache.get(key)
                if hit is not None:
                    self._cache.move_to_end(key)
                    if idx == PREFETCH:
                        continue
                    dots, hull, groups = self._copy_payload(*hit[:3])
                    cloud.extension_bytes = dict(hit[3])
                    # The theme may have changed since the cached payload was packed.
                    self._cloud_label(cloud, dots, total, cloud.extension_bytes)
                    for g in groups:
                        g.label_color = folder_label(g.label_ext, g.label_purity, g.bytes, cloud.bytes)
                        g.tint = folder_tint(g.label_ext, g.label_purity)
                    self._settle_homes(gen, idx, scene, cloud, hull)
                    t1 = time.perf_counter()
                    job_look = self.look
                    self._publish_rows(gen, idx,
                                       dot_rows(dots, mono=job_look == "mono") if dots else None,
                                       job_look)
                    self.timings[idx] = ((t1 - t0) * 1e3,
                                         (time.perf_counter() - t0) * 1e3 - (t1 - t0) * 1e3)
                    self.out.put((gen, idx, dots, hull, groups))
                    continue
                if k == 0 and cloud.kind == "dir":
                    # LOD path for tiny satellite bubbles (task 72b): no file
                    # fetch, no subfolder groups, no pack, no GPU rows - just the
                    # recursive per-extension byte totals, so the bubble gets its
                    # real dominant content colour (label/tint) in well under a
                    # millisecond; the delivery carries the empty dots list.
                    totals, _counts, _group_bytes = self._extension_counts(con, cloud, [], folder_id, gen)
                    if gen != self.gen or self._stopping.is_set():
                        continue
                    cloud.extension_bytes = dict(totals)
                    self._cloud_label(cloud, [], total, cloud.extension_bytes)
                    self._cache[key] = ([], 0.0, [], dict(totals))
                    if idx != PREFETCH:
                        self.out.put((gen, idx, [], 0.0, []))
                    continue
                if cloud.kind == "dir":
                    rows = con.execute(
                        "SELECT path, name, size FROM entries WHERE path > ? AND path < ? AND is_dir = 0 "
                        "ORDER BY size DESC LIMIT ?", (cloud.path + "/", cloud.path + "0", k)).fetchall()
                elif cloud.kind == "loose":
                    rows = con.execute(
                        "SELECT path, name, size FROM entries WHERE parent_id = ? AND is_dir = 0 "
                        "ORDER BY size DESC LIMIT ?", (folder_id, k)).fetchall()
                else:
                    rows = []
                if gen != self.gen:
                    continue
                t1 = time.perf_counter()
                # Zero-byte files are real content: they get the minimum drawable size.
                dots = [Dot(name, path, size, categorize(name, path)) for path, name, size in rows]
                time.sleep(0)      # yield the GIL: the UI thread keeps its frames while we crunch
                groups = (self._groups(con, cloud, dots, self.unwrap_subfolders)
                          if cloud.kind == "dir" and cloud.id is not None else [])
                types_started = time.perf_counter()
                totals, counts, group_bytes = self._extension_counts(con, cloud, groups, folder_id, gen)
                if gen != self.gen or self._stopping.is_set():
                    continue
                types_done = time.perf_counter()
                # One pass over the dots: per-group buckets and the loose list.  Only sums and
                # lengths are taken of them, so the pre-sort order is irrelevant and these
                # replace one loose filter plus one filter per group.
                by_group: dict[int, list[Dot]] = {}
                loose = []
                # Dust-only extension byte totals per bucket (subtracting subfolder
                # groups from loose totals and subtracting every displayed top-k file)
                # so ext_bytes[ext] / counts[ext] matches the remaining dust pool.
                dust_bytes: dict[int, dict[str, int]] = {
                    gi: dict(gb) for gi, gb in group_bytes.items()
                }
                loose_ebytes = dict(totals)
                for gb in group_bytes.values():
                    for ext, nb in gb.items():
                        loose_ebytes[ext] = max(0, loose_ebytes.get(ext, 0) - nb)
                dust_bytes[-1] = loose_ebytes
                for d in dots:
                    (by_group.setdefault(d.g, []) if d.g >= 0 else loose).append(d)
                    ext = theme.file_extension(d.name)
                    counts.setdefault(d.g, Counter())[ext] -= 1
                    eb = dust_bytes.get(d.g)
                    if eb is not None and ext in eb:
                        eb[ext] = max(0, eb[ext] - d.size)
                rest = cloud.bytes - sum(g.bytes for g in groups) - sum(d.size for d in loose)
                rest_n = cloud.files - sum(g.files for g in groups) - len(loose)
                # Count, not bytes: a folder of zero-byte files still shows its dust.
                if rest_n > 0:
                    dots.append(Dot(f"{rest_n:,} smaller files", "", rest, OTHER, dust=rest_n))
                for gi, g in enumerate(groups):
                    mine = by_group.get(gi, [])
                    g_rest = g.bytes - sum(d.size for d in mine)
                    g_rest_n = g.files - len(mine)
                    if g_rest_n > 0:
                        rest_dot = Dot(f"{g_rest_n:,} smaller files", "", g_rest, OTHER,
                                       dust=g_rest_n, g=gi)
                        dots.append(rest_dot)
                        # The group's inner pack must see its rest dot, so keep the
                        # bucket in sync (it was built from the query dots only).
                        by_group.setdefault(gi, []).append(rest_dot)
                for d in dots:
                    d.r = world_radius(d.size, total) or MIN_DRAWABLE_RADIUS
                    d.phase = random.random() * math.tau
                    if d.dust:
                        d.shape = gpu.AMOEBA
                        path = groups[d.g].path if d.g >= 0 else f"{folder_id}:{cloud.kind}:{cloud.path}"
                        ebytes = dust_bytes.get(d.g)
                        ref = (groups[d.g].bytes / max(groups[d.g].files, 1)
                               if d.g >= 0 else cloud.bytes / max(cloud.files, 1))
                        self._dust_specks(d, counts.get(d.g, Counter()), path, fallback=totals,
                                          ext_bytes=ebytes, ref_bytes=ref)
                    else:
                        ext = theme.file_extension(d.name)
                        d.shape = (gpu.CAPSULE if ext in ARCHIVE_EXTS
                                   else gpu.ELLIPSE if ext in TEXT_EXTS else gpu.CIRCLE)
                # Many small files carry few bytes: a byte-true dust puff would lock thousands of
                # specks into a tiny circle.  Its area share follows the file count instead, up to
                # DUST_MAX_SHARE of its packing level, so the specks spread through the bubble.
                for d in dots:
                    if d.dust:
                        level = [o for o in dots if o.g == d.g and not o.dust]
                        area = sum(o.r * o.r for o in level)
                        share = min(DUST_MAX_SHARE, d.dust / (d.dust + len(level)))
                        if area > 0.0:
                            d.r = max(d.r, math.sqrt(area * share / (1.0 - share)))
                # Version series (chromosomes, 120c): per packing level - one
                # subfolder group's files or the cloud's direct files - two or more
                # non-dust dots with the same extension and the same name key form
                # a series; its members take CHROMO before packing (status wins
                # over capsule/ellipse), so they pack with the chromosome
                # circumradius.
                for level in (*by_group.values(), [d for d in dots if d.g < 0]):
                    series: dict[tuple[str, str], list] = {}
                    for d in level:
                        if d.dust:
                            continue
                        vkey = _version_key(d.name)
                        if vkey is not None:
                            series.setdefault((theme.file_extension(d.name), vkey),
                                              []).append(d)
                    for members in series.values():
                        if len(members) >= 2:
                            for d in members:
                                d.shape = gpu.CHROMO
                dots.sort(key=lambda d: -d.r)
                # Pack with a hair of air between files, then measure with the true radii.
                air = 0.015 * dots[0].r if dots else 0.0
                for d in dots:
                    d.r += air
                # Level 2: every subfolder group packs its own files; its membrane has the same density
                # as a folder cloud (area = size / DENSITY), widened only if the pack does not fit.
                for gi, g in enumerate(groups):
                    # A shaped dot packs with its circumradius (the temporary trick of
                    # `air`: scale in, pack, scale out); sort by the final packing
                    # radius so both the median gap and small-level pack() see the
                    # descending circumradii.  d.r itself stays the area-true radius.
                    mine = by_group.get(gi, [])
                    packed_r = [(d, d.r) for d in mine]
                    for d in mine:
                        d.r *= gpu.SHAPE_CIRC[d.shape]
                    mine = sorted(mine, key=lambda d: -d.r)
                    inner = pack_colonies(mine, COLONY_GAP_RATIO * mine[(len(mine) - 1) // 2].r) if mine else 0.0
                    for d, r0 in packed_r:
                        d.r = r0
                    # After the pack: the long axis of a capsule/ellipse sits
                    # tangential to the group it was packed in (centre = origin).
                    for d in mine:
                        if d.shape in (gpu.CAPSULE, gpu.ELLIPSE):
                            d.orient = math.atan2(d.y, d.x) + math.pi / 2
                    _chromo_orient(mine)      # chromosomes point at their series
                    time.sleep(0)   # yield the GIL between the group packs
                    g.r = max(world_radius(g.bytes, total) / math.sqrt(clouds.DENSITY),
                              inner * 1.03, air, MIN_DRAWABLE_RADIUS)
                    g.dots = mine
                # The cloud level: shaped loose dots pack with their circumradius
                # (same temporary trick); the subfolder bubbles stay plain circles.
                loose = [d for d in dots if d.g < 0]
                packed_r = [(d, d.r) for d in loose]
                for d in loose:
                    d.r *= gpu.SHAPE_CIRC[d.shape]
                for g in groups:
                    g.r += air
                items = sorted(groups + loose, key=lambda it: -it.r)
                # Colony layout of the cloud level; gap = COLONY_GAP_RATIO * the median item radius
                # (the upper of the two middles).
                hull = pack_colonies(items, COLONY_GAP_RATIO * items[(len(items) - 1) // 2].r) if items else 0.0
                for d, r0 in packed_r:
                    d.r = r0
                for d in loose:
                    if d.shape in (gpu.CAPSULE, gpu.ELLIPSE):
                        d.orient = math.atan2(d.y, d.x) + math.pi / 2
                _chromo_orient(loose)        # chromosomes point at their series
                time.sleep(0)      # yield the GIL after the pack before the rest of the job
                for g in groups:
                    g.r -= air
                    for d in g.dots:
                        d.x += g.x
                        d.y += g.y
                    g.dots = []
                for d in dots:
                    d.r -= air
                if content_radius is not None and hull > content_radius:
                    # Group and dot centres are now in the same cloud coordinates.
                    # Scale them together before caching or building GPU rows.
                    scale = content_radius / hull
                    for cell in (*groups, *dots):
                        cell.x *= scale
                        cell.y *= scale
                        cell.r *= scale
                    hull = content_radius
                # A delivery that grows the cloud must also settle the whole scene's home
                # layout: the view used to run that relax (40 iters over every cloud) inside
                # its tick, freezing the UI for 75-257 ms per delivery (F3).  It now runs
                # here, on the loader thread, on proxies of the homes only (the view's live
                # positions are never touched); the settled homes go back with the delivery
                # and are applied keeping every cloud's live offset.
                if idx != PREFETCH:
                    self._settle_homes(gen, idx, scene, cloud, hull)
                # The folder label colours are computed right here, next to the file
                # data they describe (see _cloud_label / _group_labels): the results
                # are stored on the cloud and its groups and travel with the
                # delivery, so the view only ever looks them up.
                self._cloud_label(cloud, dots, total, totals)
                if groups:
                    self._group_labels(groups, by_group, cloud.bytes, group_bytes)
                cloud.extension_bytes = dict(totals)
                # The GPU row buffer travels with the delivery: building it here (pure
                # Python + numpy, off the UI thread) keeps the one-time cost out of the
                # frame that would otherwise pay it, so a cloud's files can never pop in
                # after the scene fade (see dot_rows).
                rows_started = time.perf_counter()
                job_look = self.look
                rowdata = dot_rows(dots, mono=job_look == "mono") if dots and idx != PREFETCH else None
                time.sleep(0)   # yield the GIL around the row build
                # Keep a clean copy for repeat visits (the delivered originals are the
                # objects the view mutates from here on).
                self._cache[key] = (*self._copy_payload(dots, hull, groups), totals)
                self._cache_dots += len(dots)
                while self._cache_dots > self.CACHE_MAX_DOTS and self._cache:
                    _, old = self._cache.popitem(last=False)
                    self._cache_dots -= len(old[0])
                if idx == PREFETCH:
                    continue
                self._publish_rows(gen, idx, rowdata, job_look)
                done = time.perf_counter()
                self.timings[idx] = ((t1 - t0) * 1e3, (done - t1) * 1e3)
                _log.debug("Cells for %s in %.1f ms (select %.1f, extensions %.1f, rows %.1f)",
                           cloud.name, (done - t0) * 1e3, (t1 - t0) * 1e3,
                           (types_done - types_started) * 1e3, (done - rows_started) * 1e3)
                self.out.put((gen, idx, dots, hull, groups))
            except sqlite3.OperationalError:
                # A prefetch query is interrupted (progress handler) for real work: it
                # goes back to the front of the prefetch queue unless its scene is gone.
                if idx != PREFETCH or not self._prefetch_yield():
                    raise
                if gen == self.gen:
                    self._prefetch.appendleft((cloud, k, total, folder_id))

    def _prefetch_yield(self) -> int:
        """SQLite progress handler of a prefetch job: interrupt it for real work."""
        return int(self.gen != self._prefetch_gen or self._scene_wake.is_set()
                   or not self.jobs.empty() or self._stopping.is_set())

    def _next_job(self, con: sqlite3.Connection):
        """The next queued job.  With none queued, no zoom playing and room in the cache,
        the subfolders of the current scene load into the delivery cache, softly: each
        prefetch job is followed by at least as long a pause, so frames keep the GIL and
        a later click into one of them finds its cells ready."""
        while True:
            spent = time.perf_counter() - self._prefetch_t0 if self._prefetch_t0 else 0.0
            self._prefetch_t0 = None
            if (not self._prefetch or self._prefetch_gen != self.gen
                    or self._cache_dots > self.CACHE_MAX_DOTS * PREFETCH_SHARE):
                return self.jobs.get()
            try:
                return self.jobs.get(timeout=max(PREFETCH_PAUSE, spent))
            except queue.Empty:
                pass
            if not self.quiet.is_set():
                continue
            item = self._prefetch.popleft()
            self._prefetch_t0 = time.perf_counter()
            if isinstance(item, tuple):
                return (self.gen, PREFETCH, *item)
            from duplitree.ui.clouds import FILE_BUDGET, MAX_CLOUDS
            con.set_progress_handler(self._prefetch_yield, 20000)
            try:
                scene = read_folder(con, item, "", MAX_CLOUDS)
            except sqlite3.OperationalError:
                if not self._prefetch_yield():
                    raise
                self._prefetch.appendleft(item)
                continue
            total = scene.row[4]
            # The same cell budget open_folder gives each cloud, so the cache keys match.
            self._prefetch.extendleft(reversed([
                (c, max(4, min(220, int(FILE_BUDGET * c.bytes / max(total, 1)) + 4)), total, item)
                for c in sorted(scene.clouds, key=lambda c: -c.bytes)[:32] if not c.root_cloud]))

    MAX_GROUPS = 30

    @staticmethod
    def _groups(con: sqlite3.Connection, cloud: Cloud, dots: list[Dot],
                unwrap: bool = False) -> list[Group]:
        """Subfolder bubbles of a cloud: its direct children (a strictly linear
        hierarchy).  With ``unwrap`` on, a child that holds most of the folder
        is opened up (its children take its place), so one giant subfolder
        does not swallow the picture."""
        def children(entry_id: int) -> list[Group]:
            return [Group(i, n, p, b, f) for i, n, p, b, f in con.execute(
                "SELECT e.id, e.name, e.path, s.bytes, s.files FROM entries e JOIN stats s ON s.entry_id = e.id "
                "WHERE e.parent_id = ? AND e.is_dir = 1 AND (s.bytes > 0 OR s.files > 0)", (entry_id,))]
        groups = children(cloud.id)
        if unwrap:
            for _ in range(4):
                if not groups:
                    break
                top = max(groups, key=lambda g: g.bytes)
                if top.bytes < 0.8 * cloud.bytes:
                    break
                kids = children(top.id)
                if not kids:
                    break
                prefix = top.name + "/"
                for k in kids:
                    k.name = prefix + k.name
                groups = [g for g in groups if g is not top] + kids
        groups.sort(key=lambda g: -g.bytes)
        # A dot sits in at most one group (the groups are disjoint subtrees), so the
        # first match in list order is the only match: find it once per dot and reuse
        # it for the keep decision and the assignment instead of scanning twice.
        by_path = {g.path: i for i, g in enumerate(groups)}
        match = []
        for dot in dots:
            parent = dot.path.rpartition("/")[0]
            while parent and parent not in by_path:
                parent = parent.rpartition("/")[0]
            match.append(by_path.get(parent, -1))
        holds = {i for i in match if i >= 0}
        keep = [g for gi, g in enumerate(groups) if gi < Loader.MAX_GROUPS or gi in holds]
        kept = {id(g): i for i, g in enumerate(keep)}
        for d, gi in zip(dots, match):
            d.g = kept.get(id(groups[gi]), -1) if gi >= 0 else -1
        return keep
