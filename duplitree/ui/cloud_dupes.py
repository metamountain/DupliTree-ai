"""Duplicate fingerprints, links, actions."""
from __future__ import annotations

import bisect
import math
import os
import queue
import re
import threading
import time

from PySide6.QtCore import QLineF, QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFontMetrics, QPainter, QPainterPath, QPen, QRadialGradient

from duplitree.ui import dupe_actions, gpu, shortcuts, theme
from duplitree.ui.cloud_loader import CATEGORIES, MONO_LEVEL, Dot, file_color, human


HASH_NAME = re.compile(r"[0-9a-f]{32,}", re.IGNORECASE)


def hash_note(name: str) -> str:
    """Files named after a content hash (caches, object stores) are identical whenever the names match."""
    stem = name.split(".", 1)[0]
    if not HASH_NAME.fullmatch(stem):
        return ""
    return ("  ·  the name is a content hash, so the copies are identical; such files usually sit in a "
            "tool's cache and each program may need its own copy")

MISSING = b"missing"      # fingerprint of a file that no longer exists
MAX_LINKS = 300

# Plasma-link look (120): the approved preview's wave constants, module level
# so the tests can pin them.
WAVE = 0.06               # link displacement, fraction of the link span
WAVE_SPEED = 0.25         # multiplies the sines' 0.35 / 0.6 Hz travelling terms
TAPER = 0.45              # strand width: wEnd px at the ends, wEnd*(1-TAPER) in the middle
TAPER_SPANS = 5           # polyline spans per link (end, shoulder, middle, shoulder, end)
TAPER_WIDTH_STEP = 0.25   # pen width quantisation in px for shared (alpha, width) buckets
LINK_REST_ALPHA = (12, 40)  # resting strand alpha: base + span * size weight (0..1); small files fade out
SYN_REST_OPACITY = (0.2, 0.8)  # resting synapse opacity: base + span * size weight
_LINE_BBOX_LIMIT = 120.0  # subdivide diagonal segments above this |dx*dy| px^2 for Qt raster speed
_LINE_BBOX_INV = 1.0 / math.sqrt(_LINE_BBOX_LIMIT)
_CR_WEIGHTS: dict[int, tuple[tuple[float, float, float, float], ...]] = {}
_SPAN_GROUPS: dict[int, tuple[tuple[float, tuple[tuple[int, int], ...]], ...]] = {}


def _size_weight(size: int, min_dupe: int) -> float:
    """0 for a file at the smallest duplicate size, 1 from ~700x that size:
    how present a resting link and its synapse are."""
    ratio = size / min_dupe
    return min(1.0, math.log10(ratio) * 0.35) if ratio > 1.0 else 0.0


def _under_abs(path: str, folder: str) -> bool:
    """True if the absolute ``path`` equals ``folder`` or lies below it
    (case-insensitive on case-insensitive platforms, the ``\\\\?\\`` prefix
    stripped, and an extended-length UNC form ``\\\\?\\UNC\\server\\share``
    folded back to the plain ``\\\\server\\share``).  Unlike a
    separator-appending prefix test, a volume root (``C:\\``) stays a prefix
    of ``C:\\folder``: no separator is added to a folder that already ends in
    one, so a volume-root scan accepts its direct children."""

    def _bare(x: str) -> str:
        # an extended-length UNC path spells the share as
        # ``\\\\?\\UNC\\server\\share`` (any case for the ``UNC``); fold
        # it back to the plain ``\\\\server\\share`` so it compares equal
        # to (and under) the plain UNC form a scan root carries.  The
        # prefix is matched case-insensitively because ``normcase`` runs
        # only after this folding.
        if x[:8].upper() == "\\\\?\\UNC\\":
            return "\\\\" + x[8:]
        if x.startswith("\\\\?\\"):
            return x[len("\\\\?\\"):]
        return x

    p, f = os.path.normcase(_bare(path)), os.path.normcase(_bare(folder))
    if p == f:
        return True
    if not f.endswith(os.sep):
        f += os.sep
    return p.startswith(f)


class CloudDupes:
    def _print_worker(self) -> None:
        """Background: fingerprint queued candidates, biggest first."""
        while True:
            _, path = self.print_q.get()
            try:
                if path is None:
                    return
                self.loader.quiet.wait(2.0)
                try:
                    fp = dupe_actions.sample_print(path)
                    self._file_identity(path)
                except OSError:
                    fp = MISSING            # missing or unreadable: cannot confirm a match
                self.prints[path] = fp
                self.prints_new = True
            finally:
                self.print_q.task_done()

    def _file_identity(self, path: str) -> tuple:
        """File identity of a path: (st_dev, st_ino) where the filesystem reports one,
        else a per-path unique marker.  Cached per path; only ever asked for duplicate
        candidates (the fingerprint step already opened those files), never per file
        in a scan (DirEntry.stat() has no st_ino on Windows anyway)."""
        ident = self.ident.get(path)
        if ident is None:
            try:
                st = os.stat(path)
                ident = (st.st_dev, st.st_ino) if st.st_ino else ("?", path)
            except OSError:
                ident = ("?", path)      # vanished since the fingerprint: its own identity
            self.ident[path] = ident
        return ident

    def _dupe_sets(self) -> list[tuple[int, list[tuple[int, int]], dict[tuple[int, int], tuple[int, int]]]]:
        """Duplicate groups as (size, members, hard links), members being [(cloud, dot)].

        Candidates are the shown files of equal size (>= MIN_DUPE, any name); the
        matching fingerprint confirms the content.  Members that share one file
        identity (st_dev, st_ino) are hard links of a single file and collapse to
        its first path: one identity is one copy, and a group left with a single
        identity is not a duplicate.  A group is held back until all its
        fingerprints are in, so links never appear and vanish.
        """
        from duplitree.ui.clouds import MIN_DUPE

        groups: dict[int, list[tuple[int, int]]] = {}
        for ci, c in enumerate(self.clouds):
            for di, d in enumerate(c.dots):
                if not d.dust and not d.gone and d.size >= MIN_DUPE:
                    groups.setdefault(d.size, []).append((ci, di))
        out = []
        for size, members in groups.items():
            if len(members) < 2:
                continue
            paths = [self._abs(self.clouds[ci].dots[di]) for ci, di in members]
            prints = [self.prints.get(path) for path in paths]
            if any(fp is None for fp in prints):
                for path, fp in zip(paths, prints):
                    if fp is None and path not in self.print_seen:
                        self.print_seen.add(path)
                        self.print_q.put((-size, path))
                continue
            split: dict[bytes, list[tuple[int, int]]] = {}
            for m, fp in zip(members, prints):
                if fp != MISSING:
                    split.setdefault(fp, []).append(m)
            for ms in split.values():
                if len(ms) < 2:
                    continue
                by_id: dict[tuple, list[tuple[int, int]]] = {}
                for m in ms:
                    path = self._abs(self.clouds[m[0]].dots[m[1]])
                    by_id.setdefault(self.ident.get(path, ("?", path)), []).append(m)
                if len(by_id) < 2:
                    continue                      # hard links of one file: one copy, not a duplicate
                out.append((size, ms, {m: ms_of_id[0] for ms_of_id in by_id.values() for m in ms_of_id[1:]}))
        return out

    def _rebuild_dupes(self) -> None:
        if not self.show_dupes:
            # Duplicate display off: clear the links (a stale link hover would
            # index the emptied list), the open panel, and the queued
            # fingerprint candidates (the print worker stays up: it finishes
            # its in-flight files and goes idle again).
            self.links, self.dupe_groups, self.dupe_waste = [], 0, 0
            self.hover_link = -1
            if self.panel is not None:
                self._close_panel()
            while True:
                try:
                    self.print_q.get_nowait()
                except queue.Empty:
                    break
            self.prints.clear()
            self.print_seen.clear()
            self._apply_twin_dirs({})    # every bean falls back to its plain shape
            return
        links, n_groups, waste = [], 0, 0
        for size, members, hard in self._dupe_sets():
            n_groups += 1
            waste += size * (len(members) - len(hard) - 1)   # (identities - 1) * size: hard links add no bytes
            first = members[0]
            links += [(first[0], first[1], m[0], m[1], size) for m in members[1:] if m not in hard]
        links.sort(key=lambda link: -link[4])
        self.links, self.dupe_groups, self.dupe_waste = links[:MAX_LINKS], n_groups, waste
        self._apply_twin_dirs(self._twin_dirs())

    @staticmethod
    def _dupe_world(ci: int, di: int, clouds) -> tuple[float, float]:
        """The world position of a dupe member: its cloud position plus its
        packed dot position (the rest pose the bean's dent aims from)."""
        c, d = clouds[ci], clouds[ci].dots[di]
        return c.x + d.x, c.y + d.y

    def _twin_dirs(self) -> dict[tuple[int, int], float]:
        """The world angle from each dupe-link end toward its linked partner
        (120c: the bean's dent faces the twin), keyed by (cloud, dot) index.
        A group's first member carries one link per partner: it points at its
        nearest linked member."""
        partners: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for ci, di, cj, dj, _size in self.links:
            partners.setdefault((ci, di), []).append((cj, dj))
            partners.setdefault((cj, dj), []).append((ci, di))
        want: dict[tuple[int, int], float] = {}
        for end, ps in partners.items():
            x0, y0 = self._dupe_world(*end, self.clouds)
            pj = ps[0] if len(ps) == 1 else min(
                ps, key=lambda e: (self._dupe_world(*e, self.clouds)[0] - x0) ** 2
                + (self._dupe_world(*e, self.clouds)[1] - y0) ** 2)
            x1, y1 = self._dupe_world(*pj, self.clouds)
            want[end] = math.atan2(y1 - y0, x1 - x0)
        return want

    def _apply_twin_dirs(self, want: dict[tuple[int, int], float]) -> None:
        """Write the bean directions onto every dot and drop the cached GPU
        rows of the clouds a direction changed only: the rows bake the shape
        in, but a cloud whose twins did not move keeps its buffer."""
        changed: set[int] = set()
        for ci, c in enumerate(self.clouds):
            for di, d in enumerate(c.dots):
                v = want.get((ci, di))
                if d.twin_dir != v:
                    d.twin_dir = v
                    changed.add(ci)
        if not changed:
            return
        slot_dots = getattr(self, "gpu_slot_dots", None)
        for ci in changed:
            self.gpu_static.pop(ci, None)
            if slot_dots:
                for key in [k for k in slot_dots if isinstance(k, tuple) and len(k) >= 2 and k[1] == ci]:
                    del slot_dots[key]

    def _link_ctrl(self, n: int, s: float, ox: float, oy: float, t: float) -> tuple[float, ...]:
        """Control points (x0, y0, x1, y1, x2, y2, x3, y3) of the link's cubic bezier."""
        ci, di, cj, dj, _ = self.links[n]
        a, b = self.clouds[ci], self.clouds[cj]
        x0, y0, _ = self._dot_pos(a, a.dots[di], s, ox, oy, t)
        x3, y3, _ = self._dot_pos(b, b.dots[dj], s, ox, oy, t)
        dx, dy = x3 - x0, y3 - y0
        dist = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / dist, dx / dist
        bend = (0.22 * dist + 12) * (1 if n % 2 else -1)
        return (x0, y0, x0 + dx * 0.25 + nx * bend, y0 + dy * 0.25 + ny * bend,
                x0 + dx * 0.75 + nx * bend, y0 + dy * 0.75 + ny * bend, x3, y3)

    @staticmethod
    def _bez(cp: tuple[float, ...], u: float) -> tuple[float, float]:
        m = 1.0 - u
        a, b, c, d = m * m * m, 3 * m * m * u, 3 * m * u * u, u * u * u
        return (a * cp[0] + b * cp[2] + c * cp[4] + d * cp[6],
                a * cp[1] + b * cp[3] + c * cp[5] + d * cp[7])

    def _link_poly(self, n: int, cp: tuple[float, ...], t: float) -> list[tuple[float, float]]:
        """The drawn polyline of link ``n``: the base bezier with 4 inner points
        (u = i/5) displaced sideways by two travelling sines (port of the
        preview's ``drawPlasmaLink``), smoothed by a Catmull-Rom spline.  A
        short link (its ends closer than 3 of the larger dot radius - a
        scale-invariant world comparison) carries no wave: a quiet short bridge
        that stays on the plain bezier.  With motion off the wave time freezes
        (ts = 0), so the shape is static.
        """
        x0, y0, x3, y3 = cp[0], cp[1], cp[6], cp[7]
        dx, dy = x3 - x0, y3 - y0
        span = math.hypot(dx, dy)
        ci, di, cj, dj, _ = self.links[n]
        a, b = self.clouds[ci], self.clouds[cj]
        da, db = a.dots[di], b.dots[dj]
        # Short-link rule, 1:1 from the preview (scale-invariant: world distance
        # against the larger world dot radius): a quiet short bridge carries no
        # wave and stays exactly on the base bezier.
        if span < 1e-9 or math.hypot((b.x + db.x) - (a.x + da.x), (b.y + db.y) - (a.y + da.y)) < 3.0 * max(da.r, db.r):
            return [self._bez(cp, i / 24.0) for i in range(25)]
        nx, ny = -dy / span, dx / span          # chord normal
        ts = t * WAVE_SPEED if self.motion else 0.0
        amp = WAVE * span
        ph1, ph2 = n * 1.7, n * 2.9
        pts = [(x0, y0)]
        for i in range(1, 5):
            u = i / 5.0
            bx, by = self._bez(cp, u)
            d = amp * (0.6 * math.sin(2 * math.pi * 0.35 * ts + ph1 + u * 5.1)
                       + 0.4 * math.sin(2 * math.pi * 0.6 * ts + ph2 + u * 8.3))
            pts.append((bx + nx * d, by + ny * d))
        pts.append((x3, y3))
        return self._catmull_rom(pts, 24)

    @staticmethod
    def _catmull_rom(pts: list[tuple[float, float]], samples: int) -> list[tuple[float, float]]:
        """Catmull-Rom through ``pts``, sampled with ``samples`` steps (port of
        the preview's ``catmullRom``): the endpoints duplicated, uniform steps
        per segment, the last point appended exactly."""
        p = [pts[0], *pts, pts[-1]]
        segs = len(p) - 3
        steps = -(-samples // segs)             # ceil(samples / segs)
        weights = _CR_WEIGHTS.get(steps)
        if weights is None:
            wlist = []
            for i in range(1, steps):
                u = i / steps
                u2 = u * u
                u3 = u2 * u
                wlist.append((
                    0.5 * (-u + 2.0 * u2 - u3),
                    0.5 * (2.0 - 5.0 * u2 + 3.0 * u3),
                    0.5 * (u + 4.0 * u2 - 3.0 * u3),
                    0.5 * (-u2 + u3),
                ))
            weights = _CR_WEIGHTS[steps] = tuple(wlist)
        out: list[tuple[float, float]] = []
        append = out.append
        for k in range(segs):
            x0, y0 = p[k]
            x1, y1 = p[k + 1]
            x2, y2 = p[k + 2]
            x3, y3 = p[k + 3]
            append((x1, y1))
            for w0, w1, w2, w3 in weights:
                append((w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3,
                        w0 * y0 + w1 * y1 + w2 * y2 + w3 * y3))
        append(pts[-1])
        return out

    @staticmethod
    def _taper_groups(last: int) -> tuple[tuple[float, tuple[tuple[int, int], ...]], ...]:
        """Symmetric span ranges for a polyline of ``last`` segments: groups
        adjacent-vertex spans ``[i0..i1]`` that share the same ``sin(pi * uc)``
        (ends, shoulders, middle) so each link computes only the distinct
        taper widths once."""
        groups = _SPAN_GROUPS.get(last)
        if groups is None:
            by_sin: dict[int, list[tuple[int, int, float]]] = {}
            for k in range(TAPER_SPANS):
                i0 = (k * last) // TAPER_SPANS
                i1 = ((k + 1) * last) // TAPER_SPANS
                if i1 <= i0:
                    continue
                sv = math.sin(math.pi * ((i0 + i1) * 0.5 / last))
                by_sin.setdefault(round(sv * 1e6), []).append((i0, i1, sv))
            groups = tuple((g[0][2], tuple((a, b) for a, b, _ in g)) for g in by_sin.values())
            _SPAN_GROUPS[last] = groups
        return groups

    @staticmethod
    def _poly_point(poly: list[tuple[float, float]], frac: float) -> tuple[float, float]:
        """The point at ``frac`` of the polyline's arc length."""
        hypot = math.hypot
        acc = [0.0]
        append = acc.append
        total = 0.0
        px, py = poly[0]
        for x, y in poly[1:]:
            total += hypot(x - px, y - py)
            append(total)
            px, py = x, y
        g = (0.0 if frac < 0.0 else (1.0 if frac > 1.0 else frac)) * total
        last = len(poly) - 1
        i = bisect.bisect_right(acc, g) - 1
        if i >= last:
            i = last - 1
        seg = acc[i + 1] - acc[i]
        u = (g - acc[i]) / seg if seg else 0.0
        x0, y0 = poly[i]
        x1, y1 = poly[i + 1]
        return (x0 + (x1 - x0) * u, y0 + (y1 - y0) * u)

    def _syn_radius(self, n: int, s: float) -> float:
        """Synapse radius: the same area-true radius as the duplicate file itself."""
        ci, di = self.links[n][0], self.links[n][1]
        return max(2.5, self.clouds[ci].dots[di].r * s)

    @staticmethod
    def _link_offscreen(cp: tuple[float, ...], w: int, h: int, syn_r: float) -> bool:
        """Cull only when the padded control-point bounds miss the viewport.
        The pad carries the wave amplitude: the polyline may leave the control
        bounds by up to ``WAVE * span`` sideways."""
        x0, y0, x1, y1, x2, y2, x3, y3 = cp
        span = math.hypot(x3 - x0, y3 - y0)
        margin = 1.6 * 1.08 * syn_r + 4.0 + WAVE * span
        return (max(x0, x1, x2, x3) < -margin
                or min(x0, x1, x2, x3) > w + margin
                or max(y0, y1, y2, y3) < -margin
                or min(y0, y1, y2, y3) > h + margin)

    def _paint_links(self, qp: QPainter, s: float, ox: float, oy: float, t: float) -> None:
        from duplitree.ui.clouds import MIN_DUPE

        mono = self.look == "mono"
        qp.setRenderHint(QPainter.Antialiasing, True)
        qp.setPen(Qt.NoPen)
        qp.setBrush(Qt.NoBrush)
        w, h = self.width(), self.height()
        pad = 4.0
        w_hi, h_hi = w + pad, h + pad
        synapses = []
        # Resting links are cut into TAPER_SPANS width-tapered spans collected
        # by (alpha, quantised width) and stroked via drawLines with FlatCap:
        # Qt's raster engine skips QStroker on drawLines (fast fat-line path),
        # and subdividing diagonal segments above _LINE_BBOX_LIMIT keeps each
        # segment's bounding box small without visible seams at colinear joins.
        buckets: dict[tuple[int, float], list[QLineF]] = {}
        inv_q = 1.0 / TAPER_WIDTH_STEP
        hypot = math.hypot
        sqrt = math.sqrt
        QLineF_ = QLineF
        hover_link = self.hover_link
        panel_link = self.panel["link"] if self.panel is not None else None
        clouds_list = self.clouds
        for n, link in enumerate(self.links):
            ci, di, cj, dj, size = link
            a, b = clouds_list[ci], clouds_list[cj]
            if di >= len(a.dots) or dj >= len(b.dots):
                continue
            cp = self._link_ctrl(n, s, ox, oy, t)
            pinned = panel_link is not None and panel_link == link
            if n == hover_link or pinned:
                # The hovered link: a bright line with marching dashes along the
                # very polyline the strand follows (mono_rim in mono, white in
                # colour - both neutral greys).
                poly = self._link_poly(n, cp, t)
                pen = QPen(theme.color("mono_rim") if mono else theme.color("white"), 1)
                pen.setCosmetic(True)
                pen.setDashPattern([3, 2])
                pen.setDashOffset(-t * 12)
                path = QPainterPath()
                path.moveTo(poly[0][0], poly[0][1])
                for px, py in poly[1:]:
                    path.lineTo(px, py)
                qp.setPen(pen)
                qp.drawPath(path)
                qp.setPen(Qt.NoPen)
                synapses.append((n, poly, pinned, self._syn_radius(n, s)))
                continue
            # A link that is fully off screen paints no pixel, so it is skipped
            # before the polyline, stroke, sprite and flow work (see
            # _link_offscreen for the safe margin).  The hovered and pinned
            # links are never culled: they draw their highlight, flow and
            # action markers on top.
            syn_r = self._syn_radius(n, s)
            if self._link_offscreen(cp, w, h, syn_r):
                continue
            poly = self._link_poly(n, cp, t)
            last = len(poly) - 1
            if last <= 0:
                continue
            weight = _size_weight(size, MIN_DUPE)
            alpha = int(LINK_REST_ALPHA[0] + LINK_REST_ALPHA[1] * weight)
            x0, y0 = poly[0]
            x1, y1 = poly[-1]
            w_end = min(3.0, max(1.4, hypot(x1 - x0, y1 - y0) * 0.09))
            w_drop = w_end * TAPER
            for sv, ranges in self._taper_groups(last):
                sw = round((w_end - w_drop * sv) * inv_q) * TAPER_WIDTH_STEP
                key = (alpha, sw)
                lst = buckets.get(key)
                if lst is None:
                    lst = buckets[key] = []
                append = lst.append
                for i0, i1 in ranges:
                    ax, ay = poly[i0]
                    for i in range(i0 + 1, i1 + 1):
                        bx, by = poly[i]
                        if not ((ax < -pad and bx < -pad) or (ax > w_hi and bx > w_hi)
                                or (ay < -pad and by < -pad) or (ay > h_hi and by > h_hi)):
                            dx, dy = bx - ax, by - ay
                            area = dx * dy
                            if area < 0.0:
                                area = -area
                            if area > _LINE_BBOX_LIMIT:
                                k = int(sqrt(area) * _LINE_BBOX_INV) + 1
                                step_x, step_y = dx / k, dy / k
                                px, py = ax, ay
                                for _ in range(k - 1):
                                    nx, ny = px + step_x, py + step_y
                                    append(QLineF_(px, py, nx, ny))
                                    px, py = nx, ny
                                append(QLineF_(px, py, bx, by))
                            else:
                                append(QLineF_(ax, ay, bx, by))
                        ax, ay = bx, by
            synapses.append((n, poly, pinned, syn_r))
        for (alpha, sw), lines in buckets.items():
            if not lines:
                continue
            # Resting strand: link_rest in colour (a slightly blue grey), the
            # neutral mono_memb grey in mono - same alpha and width buckets.
            pen = QPen(theme.tint("mono_memb" if mono else "link_rest", alpha),
                       sw, Qt.SolidLine, Qt.FlatCap)
            pen.setCosmetic(True)
            qp.setPen(pen)
            qp.drawLines(lines)
        qp.setPen(Qt.NoPen)
        qp.setRenderHint(QPainter.Antialiasing, False)
        # Synapses and particles on top of all lines.
        motion = self.motion
        for n, poly, pinned, syn_r in synapses:
            mx, my = self._poly_point(poly, 0.5)
            big = n == hover_link or pinned
            rr = syn_r * (1.0 + (0.08 * math.sin(t * 3 + n) if motion and not big else 0))
            pad_s = rr * 2.0 + 4.0
            if not big and (mx + pad_s < 0.0 or mx - pad_s > w or my + pad_s < 0.0 or my - pad_s > h):
                continue
            # Resting synapses fade with the file size, like their strands.
            fade = (1.0 if big else
                    SYN_REST_OPACITY[0] + SYN_REST_OPACITY[1] * _size_weight(self.links[n][4], MIN_DUPE))
            qp.setOpacity(fade)
            if mono:
                # The colour synapse is a soft gradient sprite; the mono look
                # gets the plain disc the tiny cells fall back to (mono_memb at
                # rest, mono_rim hovered/pinned), no halo, no glow.
                qp.setRenderHint(QPainter.Antialiasing, True)
                qp.setPen(Qt.NoPen)
                qp.setBrush(theme.color("mono_rim") if big else theme.color("mono_memb"))
                qp.drawEllipse(QPointF(mx, my), rr, rr)
                qp.setRenderHint(QPainter.Antialiasing, False)
            else:
                img, scale = self._synapse_sprite(rr, big)
                self._blit(qp, img, mx, my, scale)
            qp.setOpacity(1.0)
            if n == hover_link and not pinned:   # the open menu draws its own live flow on top
                self._paint_flow(qp, n, poly, pinned, s, ox, oy, t)

    def _toast_lifetime(self) -> float:
        """Seconds a toast stays on screen: the 4th slot of a 5-tuple
        (the clickable bin-size warning), 2.2 for the plain 3-tuples."""
        toast = self.toast
        if toast is not None and len(toast) == 5:
            return float(toast[3])
        return 2.2

    def _toast_rect(self) -> QRectF | None:
        """The box the toast paints in (the same formula as ``_paint_toast``);
        ``None`` while no toast is on screen.  A left click inside a clickable
        toast dispatches its action (e.g. ``"open_bin"`` or ``"cancel_analysis"``)."""
        toast = self.toast
        if toast is None:
            return None
        if time.monotonic() - toast[1] > self._toast_lifetime():
            return None
        fm = QFontMetrics(self.font_small)
        bw = fm.horizontalAdvance(toast[0]) + 20
        x = round(toast[2].x() + 8)
        y = round(toast[2].y() - 30)
        w, h = self.width(), self.height()
        if w > 0 and h > 0:
            x = max(8, min(x, max(8, w - bw - 8)))
            y = max(8, min(y, max(8, h - 32)))
        return QRectF(x, y, bw, 24)

    def _paint_toast(self, qp: QPainter) -> None:
        if self.toast is None:
            return
        text, t0 = self.toast[0], self.toast[1]
        lifetime = self._toast_lifetime()
        age = time.monotonic() - t0
        if age > lifetime:
            self.toast = None
            return
        box = self._toast_rect()
        if box is None:
            return
        qp.setOpacity(min(1.0, (lifetime - age) / 0.5))
        qp.setPen(QPen(theme.color("text_bright"), 1))
        qp.setBrush(theme.tint("toast_bg", 245))
        qp.drawRect(box)
        qp.setFont(self.font_small)
        self._text(qp, box, Qt.AlignCenter, text)
        qp.setOpacity(1.0)

    def _copies_of(self, d0: Dot) -> list[tuple[Dot, Dot | None]]:
        """Every copy in d0's duplicate group (same size and fingerprint, any name), as
        (copy, kept copy it is a hard link of or None), or just d0."""
        found = next(((ds, hard) for _size, ds, hard in self._dupe_members()
                      if any(d is d0 for d in ds)), None)
        if found is None:
            return [(d0, None)]
        ds, hard = found
        kept = {id(d): k for d, k in hard}      # Dots are not hashable: key by identity
        return [(d, kept.get(id(d))) for d in ds]

    def _paint_flow(self, qp: QPainter, n: int, poly: list[tuple[float, float]], pinned: bool,
                    s: float, ox: float, oy: float, t: float) -> None:
        """Light particles along a duplicate link that show what an action would do.

        Hovered link: particles run both ways (two identical copies).
        Hovered action: particles run from the file that goes away into the
        file that stays; the leaving file is marked red.
        """
        action = (self.panel.get("hover") or self.panel.get("confirm")) if pinned and self.panel else None
        if action in (None, "close"):
            if n != self.hover_link and not pinned:
                return
            self._streaks(qp, poly, +1, theme.color("white"), t, 3)
            self._streaks(qp, poly, -1, theme.color("white"), t + 0.5, 3)
            return
        left, right = (f["end"] for f in self.panel["files"])
        victim = right if action == "keep_left" else left
        ci, di = self.links[n][0], self.links[n][1]
        direction = +1 if victim == (ci, di) else -1        # the curve runs from (ci, di) to (cj, dj)
        # The action flow: the delete tint in colour, the mono grey in mono.
        mono = self.look == "mono"
        color = theme.color("mono_rim" if mono else "flow_delete")
        self._streaks(qp, poly, direction, color, t, 5)
        c = self.clouds[victim[0]]
        x, y, rr = self._dot_pos(c, c.dots[victim[1]], s, ox, oy, t)
        rr = max(rr, 6.0)
        pulse = 0.5 + 0.5 * math.sin(t * 6)
        qp.setRenderHint(QPainter.Antialiasing, True)
        # The file goes to the Recycle Bin: red pulse and a cross (mono greys).
        qp.setPen(QPen(theme.tint("mono_rim" if mono else "status_error",
                                  int(140 + 110 * pulse)), 2.0))
        qp.setBrush(theme.tint("mono_memb" if mono else "conflict", int(30 + 50 * pulse)))
        qp.drawEllipse(QPointF(x, y), rr, rr)
        k = rr * 0.45
        qp.drawLine(QPointF(x - k, y - k), QPointF(x + k, y + k))
        qp.drawLine(QPointF(x - k, y + k), QPointF(x + k, y - k))
        qp.setRenderHint(QPainter.Antialiasing, False)

    def _streaks(self, qp: QPainter, poly: list[tuple[float, float]], direction: int, color: QColor,
                 t: float, count: int) -> None:
        """Tiny light particles drifting along the polyline; +1 runs start -> end, -1 end -> start."""
        # Arc-length table over the polyline samples, then every particle is a
        # lerp plus one sprite blit.
        acc = [0.0]
        for i in range(len(poly) - 1):
            acc.append(acc[-1] + math.hypot(poly[i + 1][0] - poly[i][0], poly[i + 1][1] - poly[i][1]))
        last = len(poly) - 1
        length = max(acc[-1], 1.0)
        # The display quality scales the streaks: high keeps them all, medium
        # half, low drops the particles entirely (lines and synapses remain).
        mult = 8 if self.display_quality == "high" else 4 if self.display_quality == "medium" else 0
        for k in range(count * mult):
            speed = (70.0 + 50.0 * ((k * 37) % 11) / 10) / length      # 70..120 px per second
            f = (t * speed + k * 0.618034) % 1.0
            g = (f if direction > 0 else 1.0 - f) * length
            i = min(last - 1, bisect.bisect_right(acc, g) - 1)
            seg = (acc[i + 1] - acc[i]) or 1.0
            u = (g - acc[i]) / seg
            sx, sy = poly[i + 1][0] - poly[i][0], poly[i + 1][1] - poly[i][1]
            off = 1.6 * math.sin(t * 2.3 + k * 1.7) / seg                 # slight sideways drift
            px = poly[i][0] + sx * u - sy * off
            py = poly[i][1] + sy * u + sx * off
            level = int(15 * math.sin(math.pi * f) * (0.65 + 0.35 * math.sin(t * 9 + k * 2.1)))
            if level > 0:
                img = self._particle_sprite(color, level)
                qp.drawImage(round(px) - img.width() // 2, round(py) - img.height() // 2, img)

    # -- duplicate pair actions -----------------------------------------------

    def _abs(self, d: Dot) -> str:
        return os.path.join(self.root_dir, d.path.replace("/", os.sep))

    def _open_panel(self, n: int, at: QPointF | None = None) -> None:
        link = self.links[n]
        ci, di, cj, dj, size = link
        s, ox, oy = self._fit()
        t = self._now()
        ends = [(ci, di), (cj, dj)]
        ends.sort(key=lambda e: self._dot_pos(self.clouds[e[0]], self.clouds[e[0]].dots[e[1]], s, ox, oy, t)[0])
        files = []
        for e in ends:
            d = self.clouds[e[0]].dots[e[1]]
            row = self.con.execute("SELECT mtime FROM entries WHERE path = ?", (d.path,)).fetchone()
            mtime = time.strftime("%Y-%m-%d %H:%M", time.localtime(row[0])) if row and row[0] else "?"
            files.append({"end": e, "dot": d, "path": self._abs(d), "mtime": mtime})
        panel = {"link": link, "size": size, "files": files, "status": "verify", "progress": 0.0,
                 "confirm": None, "hover": None, "msg": "", "cancel": False, "buttons": [], "t": t,
                 "at": at}
        self.panel = panel
        self.focus = None

        def work() -> None:
            try:
                same = dupe_actions.same_content(files[0]["path"], files[1]["path"],
                                                 lambda f: panel.__setitem__("progress", f),
                                                 lambda: panel["cancel"])
                panel["status"] = "same" if same else "differ"
            except InterruptedError:
                pass
            except OSError as exc:
                panel["status"], panel["msg"] = "error", str(exc)

        threading.Thread(target=work, daemon=True).start()

    def _close_panel(self) -> None:
        if getattr(self, "panel", None) is not None:
            self.panel["cancel"] = True
        self.panel = None

    def _panel_click(self, key: str | None) -> None:
        panel = self.panel
        if key is None or panel is None:
            return
        if key == "close":
            self._close_panel()
            return
        if panel["status"] != "same":
            return
        if panel["confirm"] != key:
            panel["confirm"] = key          # first click arms, second click acts
            return
        left, right = panel["files"]
        keeper, victim = (left, right) if key == "keep_left" else (right, left)
        from duplitree.execute import ExecResult
        from duplitree.plan import Operation, Plan

        root = self.root_dir
        rel = victim["dot"].path
        use_bin = shortcuts.bin_use()
        kind = "bin" if use_bin else "trash"
        op = Operation("remove", rel, stage="dupes", source="user", status="accepted")
        plan = Plan()
        plan.add(op)
        verify = {op.id: keeper["dot"].path}

        def work():
            if use_bin:
                from duplitree.execute import execute, undo
                result = execute(root, plan, bin_root=self._bin_root(), dry_run=False,
                                 verify_dupes=verify)
                recovery_needed = False
                if not result.done and os.path.isfile(result.journal_path):
                    # Reverse any completed step after a partial failure. An occupied
                    # source can block recovery; its journal remains available to retry.
                    recovery = undo(result.journal_path)
                    recovery_needed = bool(recovery.skipped)
                return result, recovery_needed
            # bin off: the panel verified the bytes on open; like the executor,
            # re-verify right before the move (the files may have changed) and
            # then send the victim file to the OS trash, never deleting it
            # permanently.  There is no Duplitree journal for such a removal.
            from duplitree import trash
            from duplitree.execute.migration import _is_redirect
            from duplitree.execute.paths import (abs_path, _invalid_rel_path,
                                                 _same_entry)
            from duplitree.execute.verify import _verify
            src = abs_path(root, rel)
            result = ExecResult(journal_path=src)
            # Re-checked on the worker thread right before the move:
            # the plan path must still be well-formed and the bytes must
            # still match the kept file (they may have changed).  The
            # containment check runs last, right before the trash call:
            # after the byte verification the least time remains for a
            # parent to be replaced in between, and a scan root that
            # became a link or junction itself is refused outright (it
            # would resolve the target and the root into the same
            # external tree and any containment check would pass).
            reason = _invalid_rel_path(rel)
            if reason is not None:
                result.skipped.append((op.id, reason))
                return result, False
            if _same_entry(src, abs_path(root, keeper["dot"].path)):
                result.skipped.append((op.id, "the kept file is the removed file itself"))
                return result, False
            if _verify(op, root, keeper["dot"].path) is None:
                result.skipped.append((op.id, "kept and removed file differ"))
                return result, False
            if _is_redirect(root):
                result.skipped.append(
                    (op.id, "the scan folder is a link or junction"))
                return result, False
            root_real = os.path.realpath(root)
            if not _under_abs(os.path.realpath(os.path.dirname(src)), root_real):
                result.skipped.append(
                    (op.id, "the path no longer resolves inside the scan folder"))
                return result, False
            try:
                trash.send_to_trash([src])
            except trash.TrashError as exc:
                result.skipped.append((op.id, str(exc)))
                return result, False
            result.done.append(op.id)
            return result, False

        def finish(outcome):
            if isinstance(outcome, Exception):
                panel["status"], panel["msg"] = "error", str(outcome)
            else:
                result, recovery_needed = outcome
                if use_bin and (result.done or recovery_needed):
                    self.removal_undo.append((result.journal_path, {op.id: (rel, kind)}))
                if result.done:
                    self.removed_dupes[rel] = kind
                    self._refresh_removed_dots({rel})
                    panel["status"] = "done"
                    if kind == "trash":
                        from duplitree.trash import trash_name
                        action = f"moved to the {trash_name()}"
                    else:
                        action = "moved to the Duplitree bin"
                    if use_bin:
                        note = " · Ctrl+Z undoes"
                    else:
                        note = " · the file is restorable from the Recycle Bin"
                    panel["msg"] = f"{victim['dot'].name} {action}{note}"
                    if use_bin:
                        self._check_bin_size(panel["at"])
                else:
                    panel["status"] = "error"
                    panel["msg"] = result.skipped[0][1] if result.skipped else "file unchanged"
                    if recovery_needed:
                        panel["msg"] += " · Ctrl+Z retries recovery"
            self.update()

        if self._start_file_job(work, finish):
            panel["status"] = "acting"
        panel["confirm"] = None

    def _refresh_removed_dots(self, paths: set[str]) -> None:
        for c in self.clouds:
            for d in c.dots:
                if d.path in paths:
                    d.gone = self.removed_dupes.get(d.path, "")
        self.gpu_static.clear()
        if hasattr(self, "gpu_slot_dots"):
            self.gpu_slot_dots.clear()
        self._rebuild_dupes()

    @property
    def ACTIONS(self):
        # Two actions, named by where the content ends up: the left column sends it left, the
        # right column sends it right.  "move" keeps one file and moves the other to the
        # Duplitree bin (or to the OS trash with the bin off in the settings).
        move = "bin" if shortcuts.bin_use() else "recycle"
        return [("keep_left", "move left", f"keep [L], {move} [R]"),
                ("keep_right", "move right", f"keep [R], {move} [L]"),
                ("close", "close", "close this menu (Esc)")]

    def _paint_panel(self, qp: QPainter) -> None:
        """Pinned pair: full paths on top, the action cells around a fixed menu hub."""
        panel = self.panel
        if panel is None:
            return
        mono = self.look == "mono"
        s, ox, oy = self._fit()
        t, tf = self._now(), panel["t"]          # tf: the frozen moment the menu was opened
        n = next((i for i, link in enumerate(self.links) if link == panel["link"]), -1)
        if n < 0:
            self._close_panel()
            return
        cp = self._link_ctrl(n, s, ox, oy, tf)
        poly = self._link_poly(n, cp, tf)
        syn = QPointF(*self._poly_point(poly, 0.5))
        status = panel["status"]
        if mono:
            ring = theme.color("mono_rim" if status in ("same", "error", "done") else "mono_memb")
        else:
            ring = {"same": theme.color("status_same"), "differ": theme.color("status_differ"),
                    "error": theme.color("status_error"), "done": theme.color("status_same")}.get(
                        status, theme.color("link"))
        hover = panel.get("hover")
        chosen = panel["confirm"] or (hover if hover != "close" else None)
        labels = {key: (title, desc) for key, title, desc in self.ACTIONS}

        # Details box: monochrome type. Grey for context, white only for what matters: the part
        # of each path that differs (the folder), the action and its outcome.
        WHITE, GREY, FAINT = (theme.color("text_bright"), theme.color("text_faint"),
                              theme.color("text_ghost"))
        left, right = panel["files"]
        w = self.width() - 2 * self.MARGIN
        rows: list[tuple[QFont, list[tuple[str, QColor]]]] = []

        def add(fnt, segs, indent=0):
            """One logical row of coloured segments, wrapped by character count (monospace)."""
            per = max(20, int((w - 24) // max(QFontMetrics(fnt).horizontalAdvance("M"), 1)))
            line, used = [], 0
            for txt, col in segs:
                while txt:
                    if used >= per:
                        rows.append((fnt, line))
                        line, used = [(" " * indent, GREY)], indent
                    take = txt[:per - used]
                    line.append((take, col))
                    used += len(take)
                    txt = txt[len(take):]
            rows.append((fnt, line))

        def split_path(p, other):
            """Grey shared prefix, white from the first folder that differs."""
            p, other = os.path.dirname(p), os.path.dirname(other)
            k = 0
            while k < min(len(p), len(other)) and p[k] == other[k]:
                k += 1
            cut = max(p.rfind("/", 0, k), p.rfind(os.sep, 0, k)) + 1
            return [(p[:cut], GREY), (p[cut:], WHITE)]

        add(self.font_bold, [(f"{human(panel['size'])} each", GREY)])
        for tag, f, other in (("L", left, right), ("R", right, left)):
            extra = {"bin": "   binned",
                     "trash": "   in the Recycle Bin",
                     "moved": "   moved"}.get(f["dot"].gone, "")
            add(self.font, [(f"{tag}  ", GREY)] + split_path(f["path"], other["path"])
                + [(f"   {f['mtime']}{extra}", FAINT)], indent=3)
        state = {"verify": f"comparing bytes ... {panel['progress'] * 100:.0f} %",
                 "acting": "applying verified action ...",
                 "same": "identical content",
                 "differ": "content differs - not a duplicate, nothing to do",
                 "error": f"error: {panel['msg']}", "done": panel["msg"]}[status]
        add(self.font, [(state, WHITE if status in ("differ", "error", "done") else GREY)])
        add(self.font_small, [("", GREY)])
        # Action section: always three rows, so the box never jumps while hovering.
        if chosen and chosen != "close":
            title = labels[chosen][0]
            keep, gone = (left, right) if chosen == "keep_left" else (right, left)
            confirm = "   click again to confirm" if panel["confirm"] == chosen else ""
            add(self.font_bold, [(title, WHITE), (confirm, GREY)])
            dest = "the Recycle Bin" if not shortcuts.bin_use() else "the Duplitree bin"
            add(self.font, [("from  ", GREY)] + split_path(gone["path"], keep["path"])
                + [(f"   goes to {dest}", FAINT)], indent=6)
            add(self.font, [("to    ", GREY)] + split_path(keep["path"], gone["path"])
                + [("   stays", FAINT)], indent=6)
        else:
            add(self.font_bold, [("choose an action", GREY)])
            dest = "recycle" if not shortcuts.bin_use() else "bin"
            add(self.font, [(f"move  keep one copy, {dest} the other", FAINT)])
            add(self.font, [("click twice to confirm  ·  Esc closes", FAINT)])
        h = sum(QFontMetrics(fnt).height() + 4 for fnt, _ in rows) + 16
        box = QRectF(self.MARGIN, 8, w, h)
        ends = [self._dot_pos(self.clouds[f["end"][0]], f["dot"], s, ox, oy, tf) for f in panel["files"]]
        if min(y - max(r, 5.0) - 30 for _, y, r in ends) < box.bottom():
            box.moveTop(self.height() - self.FOOT - h - 6)     # the pair sits up top: details go below

        # Dim the scene; bring the pair, its link and the flow back on top (frozen in place).
        qp.fillRect(self.rect(), theme.tint("scrim", 215))
        # The pinned pair's link: panel_link in colour, the bright mono_rim grey
        # in mono (a strand, so it follows the link greys).
        qp.setPen(QPen(theme.tint("mono_rim" if mono else "panel_link", 200), 1.0))
        qp.setBrush(Qt.NoBrush)
        link_path = QPainterPath(QPointF(*poly[0]))
        for pt in poly[1:]:
            link_path.lineTo(QPointF(*pt))
        qp.drawPath(link_path)
        for i, f in enumerate(panel["files"]):
            ci, di = f["end"]
            dot = self.clouds[ci].dots[di]
            fx, fy, frr = self._dot_pos(self.clouds[ci], dot, s, ox, oy, tf)
            frr = max(frr, 5.0)
            if mono:
                shape, orient = ((gpu.BEAN, dot.twin_dir) if dot.twin_dir is not None
                                 else (dot.shape, dot.orient))
                self._paint_mono_cell(qp, fx, fy, frr,
                                      MONO_LEVEL.get(CATEGORIES[dot.cat][1], 0),
                                      shape, orient)
            else:
                self._paint_cell(qp, fx, fy, frr,
                                 QColor(file_color(dot.cat, dot.name)), True, 0.0, tf)
            tag = QRectF(round(fx + frr * 0.75), round(fy - frr * 0.75 - 24), 24, 24)
            qp.setPen(QPen(theme.color("text_faint"), 1.0))
            qp.setBrush(theme.tint("tag_bg", 230))
            qp.drawRect(tag)
            qp.setPen(theme.color("text_bright"))
            qp.setFont(self.font_bold)
            self._text(qp, tag, Qt.AlignCenter, "LR"[i])
        self._paint_flow(qp, n, poly, True, s, ox, oy, t)

        # Menu hub: at the cursor the link was clicked, pushed inside the screen
        # and clear of the details box (the synapse midpoint when no cursor known).
        BR, DIST = 46.0, 112.0
        reach = DIST + BR + 12
        anchor = panel.get("at") or syn
        top_room = box.bottom() + reach if box.top() < self.height() / 2 else reach
        low_room = (box.top() if box.top() > self.height() / 2 else self.height() - self.FOOT) - reach
        hub = QPointF(min(max(anchor.x(), reach), self.width() - reach), min(max(anchor.y(), top_room), low_room))
        if hub != syn:
            qp.setPen(QPen(theme.tint("mono_memb" if mono else "link_rest", 120), 1.0, Qt.DotLine))
            qp.drawLine(syn, hub)
        qp.setPen(Qt.NoPen)
        if mono:
            qp.setBrush(theme.color("mono_rim"))
            qp.drawEllipse(hub, 12.0, 12.0)
        else:
            img, scale = self._synapse_sprite(12.0, True)
            self._blit(qp, img, hub.x(), hub.y(), scale)
        qp.setPen(QPen(ring, 2.0))
        qp.setBrush(Qt.NoBrush)
        span = panel["progress"] if status == "verify" else 1.0
        qp.drawArc(QRectF(hub.x() - 22, hub.y() - 22, 44, 44), 90 * 16, -int(360 * 16 * span))
        panel["body"] = (hub, 24.0)

        # Action button tints: the colour look's move tint, the mono grey in
        # mono; close and disabled stay.
        tints = {"keep_left": theme.color("mono_rim" if mono else "action_move"),
                 "keep_right": theme.color("mono_rim" if mono else "action_move"),
                 "close": theme.color("action_close")}
        spots = {"keep_left": (-1.0, 0.0),
                 "keep_right": (1.0, 0.0), "close": (0.0, 0.78)}
        buttons = []
        for key, title, _ in self.ACTIONS:
            sx, sy = spots[key]
            br = 22.0 if key == "close" else BR
            bc = QPointF(round(hub.x() + sx * DIST), round(hub.y() + sy * DIST))
            enabled = key == "close" or status == "same"
            lit = enabled and (key == chosen or key == hover)
            tint = tints[key] if enabled else theme.color("action_disabled")
            qp.setPen(QPen(theme.tint("white", 200) if lit
                           else theme.tint("mono_memb" if mono else "link_rest", 70), 1.0, Qt.DotLine))
            qp.drawLine(hub, bc)
            if lit:
                # the chosen option glows white
                glow = QRadialGradient(bc, br + 18)
                glow.setColorAt(0.0, theme.tint("white", 150))
                glow.setColorAt(0.7, theme.tint("white", 60))
                glow.setColorAt(1.0, theme.tint("white", 0))
                qp.setPen(Qt.NoPen)
                qp.setBrush(QBrush(glow))
                qp.drawEllipse(bc, br + 18, br + 18)
                tint = theme.color("white")
            qp.setPen(Qt.NoPen)
            qp.setBrush(theme.color("mono_fill" if mono else "button_bg"))   # opaque base: the scene must not show through the label
            qp.drawEllipse(bc, br, br)
            self._paint_cell(qp, bc.x(), bc.y(), br, tint, lit, len(buttons) * 1.3, tf)
            qp.setFont(self.font_small)
            qp.setPen(theme.color("mono_fill" if mono else "label_lit") if lit
                      else theme.color("text_bright") if enabled
                      else theme.color("label_off"))
            if key == "close":
                self._text(qp, QRectF(bc.x() - br, bc.y() - 8, 2 * br, 16), Qt.AlignCenter, "x")
            else:
                verb = title.split(" ")[0]
                # Second line: the folder the content ends up in.
                f_to = panel["files"][0 if sx < 0 else 1]["path"]
                folder = os.path.basename(os.path.dirname(f_to)) or f_to
                fm_b = QFontMetrics(self.font_small)
                folder = fm_b.elidedText(folder, Qt.ElideMiddle, int(2 * br - 22))
                arrow = "<- " + folder if sx < 0 else folder + " ->"
                self._text(qp, QRectF(bc.x() - br, bc.y() - 17, 2 * br, 16), Qt.AlignCenter, verb)
                self._text(qp, QRectF(bc.x() - br, bc.y() + 1, 2 * br, 16), Qt.AlignCenter, arrow)
            buttons.append((bc, br, key))
        panel["buttons"] = buttons
        # Column heads: the folder each side stands for, directly above that side's
        # action buttons (the [L]/[R] ends) - a few px above their top edge, centred
        # on the node's x, clamped inside the window and never overlapping (Spleen is
        # monospace, so the elision is by character count).  The file name sits once,
        # bright, above the hub between both heads (both copies usually share it);
        # only renamed copies carry it as a second line under each head's folder.
        qp.setFont(self.font_small)
        fm_s = QFontMetrics(self.font_small)
        same_name = left["dot"].name == right["dot"].name
        # One shared reference for both heads: a few px above the top edge of the
        # side's action buttons (the [L]/[R] ends), never below the footer.
        head_h = 22 if same_name else 2 * fm_s.height() + 8
        head_top = max(32 if same_name else 4, min(hub.y() - BR - head_h - 12,
                                                   self.height() - self.FOOT - head_h - 2))
        if same_name:
            # The file name once, bright, above the hub between both heads.
            name_txt = fm_s.elidedText(left["dot"].name, Qt.ElideMiddle, max(0, min(400, self.width() - 24)))
            name_w = fm_s.horizontalAdvance(name_txt) + 16
            name_cx = min(max(hub.x(), name_w / 2 + 4), self.width() - name_w / 2 - 4)
            name = QRectF(round(name_cx - name_w / 2), round(head_top - 28),
                          round(name_w), 22)
            qp.setPen(QPen(theme.color("head_line"), 1.0))
            qp.setBrush(theme.tint("scrim", 235))
            qp.drawRect(name)
            qp.setPen(theme.color("text_bright"))
            self._text(qp, name, Qt.AlignCenter, name_txt)
        seam = min(max(hub.x(), 24), self.width() - 24)
        for i, f in enumerate(panel["files"]):
            folder = os.path.basename(os.path.dirname(f["path"])) or f["path"]
            line1 = folder if same_name else f"[{'LR'[i]}] {folder}"
            line2 = "" if same_name else f["dot"].name
            lit = chosen == ("keep_left" if i == 0 else "keep_right")
            x_min, x_max = (4, seam - 2) if i == 0 else (seam + 2, self.width() - 4)
            if x_max - x_min < 16:
                continue
            width = int(x_max - x_min - 16)
            line1 = fm_s.elidedText(line1, Qt.ElideMiddle, width)
            line2 = fm_s.elidedText(line2, Qt.ElideMiddle, width)
            boxw = max(fm_s.horizontalAdvance(line1), fm_s.horizontalAdvance(line2)) + 16
            cx = hub.x() + (-DIST if i == 0 else DIST)
            cx = min(max(cx, x_min + boxw / 2), x_max - boxw / 2)
            head = QRectF(round(cx - boxw / 2), round(head_top), boxw, head_h)
            qp.setPen(QPen(theme.color("head_lit") if lit else theme.color("head_dim"), 1.0))
            qp.setBrush(theme.tint("scrim", 235))
            qp.drawRect(head)
            qp.setPen(theme.color("head_lit") if lit else theme.color("text_faint"))
            if line2:
                self._text(qp, QRectF(head.left(), head.top() + 4, head.width(), fm_s.height()),
                           Qt.AlignHCenter | Qt.AlignTop, line1)
                self._text(qp, QRectF(head.left(), head.top() + 4 + fm_s.height(), head.width(),
                                      fm_s.height()), Qt.AlignHCenter | Qt.AlignTop, line2)
            else:
                self._text(qp, head, Qt.AlignCenter, line1)

        qp.setPen(QPen(theme.color("head_line"), 1.0))
        qp.setBrush(theme.tint("panel_bg", 248))
        qp.drawRect(box)
        yy = box.top() + 8
        for fnt, segs in rows:
            fm = QFontMetrics(fnt)
            qp.setFont(fnt)
            x = box.left() + 12
            for txt, col in segs:
                if txt.strip():
                    qp.setPen(col)
                    self._text(qp, QPointF(x, yy + fm.ascent()), txt)
                x += fm.horizontalAdvance(txt)
            yy += fm.height() + 4

    def _panel_hit(self, p: QPointF) -> tuple[bool, str | None]:
        """(inside the menu at all, action key under the point)."""
        panel = self.panel
        for bc, br, key in panel.get("buttons", []):
            if math.hypot(p.x() - bc.x(), p.y() - bc.y()) <= br:
                return True, key
        body = panel.get("body")
        inside = body is not None and math.hypot(p.x() - body[0].x(), p.y() - body[0].y()) <= body[1]
        return inside, None

    def _dupe_members(self) -> list[tuple[int, list[Dot], list[tuple[Dot, Dot]]]]:
        """Duplicate-candidate groups as (size, copies, [(hard link, kept copy)]), biggest waste first."""
        out = []
        for size, ms, hard in self._dupe_sets():
            ds = [self.clouds[ci].dots[di] for ci, di in ms]
            links = [(self.clouds[a[0]].dots[a[1]], self.clouds[b[0]].dots[b[1]]) for a, b in hard.items()]
            out.append((size, ds, links))
        out.sort(key=lambda g: -g[0] * (len(g[1]) - len(g[2]) - 1))
        return out

    def _folder_abs(self) -> str:
        return os.path.join(self.root_dir, self.folder_path.replace("/", os.sep)) if self.folder_path else self.root_dir
