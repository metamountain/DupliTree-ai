"""World sizing, circle placement and packing for folder clouds."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

WORLD = 1_000_000.0      # world area of the whole current folder


def world_radius(nbytes: int, total: int) -> float:
    return math.sqrt(max(nbytes, 0) / total * WORLD / math.pi) if total > 0 else 0.0


def fit_clouds(circles, width, height, margin, head, foot, label):
    """Fit the cloud homes and their label clearance in the scene viewport."""
    if not circles:
        return 1.0, width / 2, height / 2
    x0 = min(c.hx - c.pack for c in circles)
    x1 = max(c.hx + c.pack for c in circles)
    y0 = min(c.hy - c.pack for c in circles)
    y1 = max(c.hy + c.pack for c in circles)
    w, h = width - 2 * margin, height - head - foot - label
    s = min(w / max(x1 - x0, 1e-6), h / max(y1 - y0, 1e-6))
    ox = margin + (w - (x1 - x0) * s) / 2 - x0 * s
    oy = head + label + (h - (y1 - y0) * s) / 2 - y0 * s
    return s, ox, oy


def seed(items, aspect: float = 1.0) -> None:
    """Sunflower start positions, largest item in the middle, stretched to `aspect` (width/height)."""
    golden = math.pi * (3 - math.sqrt(5))
    stretch = math.sqrt(aspect)
    area = 0.0
    for i, it in enumerate(items):
        area += math.pi * it.r * it.r
        dist = max(0.0, math.sqrt(area / math.pi / 0.75) - it.r) if i else 0.0
        it.x = dist * math.cos(i * golden) * stretch
        it.y = dist * math.sin(i * golden) / stretch


def relax(items, gap: float, iters: int, pull: float, bound: float | None = None,
          aspect: float = 1.0, radius: str = "r") -> None:
    """Push overlapping circles apart (light ones move more), pull towards the centre.

    With `aspect` > 1 the vertical pull is stronger, so the pack spreads wide like the screen.
    For n > 40 the forces run on the vectorized numpy twin (_relax_fast), which
    skips the centre pull (it deadlocks the Jacobi sweep on dense packs; the
    callers recentre afterwards anyway). The Python loop below stays verbatim
    for n <= 40 (pinned geometry).
    """
    if len(items) > 40:
        _relax_fast(items, gap, iters, pull, bound=bound, aspect=aspect, radius=radius)
        return
    pull_x, pull_y = pull / math.sqrt(aspect), pull * math.sqrt(aspect)
    n = len(items)
    rad = [getattr(it, radius) for it in items]
    for step in range(iters):
        last = step >= iters - 8
        for i in range(n):
            a = items[i]
            ra = rad[i]
            wb = ra * ra
            for j in range(i + 1, n):
                b = items[j]
                need = ra + rad[j] + gap
                need2 = need * need
                dx = b.x - a.x
                dx2 = dx * dx
                if dx2 >= need2:
                    continue                    # disjoint even before dy is known
                dy = b.y - a.y
                d2 = dx2 + dy * dy
                if d2 >= need2:
                    continue
                d = math.sqrt(d2)
                if d < 1e-9:
                    dx, dy, d = 1.0, 0.0, 1.0
                push = need - d
                wa = rad[j] * rad[j]
                s = (wa + wb) or 1.0
                ux, uy = dx / d, dy / d
                a.x -= ux * push * wa / s
                a.y -= uy * push * wa / s
                b.x += ux * push * wb / s
                b.y += uy * push * wb / s
        for a, ra in zip(items, rad):
            if not last:
                a.x *= 1 - pull_x
                a.y *= 1 - pull_y
            if bound is not None:
                d = math.hypot(a.x, a.y)
                lim = max(bound - ra, 0.0)
                if d > lim > 0:
                    a.x, a.y = a.x * lim / d, a.y * lim / d


def _relax_fast(items, gap: float, iters: int, pull: float,
                bound: float | None = None, aspect: float = 1.0,
                radius: str = "r") -> None:
    """Vectorized twin of the Python relax loop for n > 40: same weighted
    pairwise separation forces and the optional bound clamp, numpy float64
    over the n x n pair grid (Jacobi style: one pass over every pair at a
    time, so a step sees the positions of the step before it).

    The centre ``pull`` of the Python loop is deliberately not applied here:
    its multiplicative shrink fights the repulsion and the slow Jacobi
    propagation stalls in a limit cycle once the pack is dense (the Python
    loop's in-place sweep hides it at n <= 40).  Nothing is lost: seed()
    starts the pack at the origin, pure repulsion conserves the centre of
    mass, and the caller recentres the bounding box afterwards (layout
    aspect passes, fit_clouds, startup re-centring).
    """
    rad = np.array([getattr(it, radius) for it in items], dtype=np.float64)
    x = np.array([it.x for it in items], dtype=np.float64)
    y = np.array([it.y for it in items], dtype=np.float64)
    n = len(items)
    upper = np.triu(np.ones((n, n), dtype=bool), k=1)
    need = rad[:, None] + rad[None, :] + gap
    need2 = need * need
    # a (row i) is pushed by b's weight, b (column j) by a's weight, as in
    # the Python loop; the 1.0 floor mirrors `s = (wa + wb) or 1.0`.
    w_a = np.square(rad)[None, :]
    w_b = np.square(rad)[:, None]
    s = np.where(w_a + w_b > 0, w_a + w_b, 1.0)
    for _ in range(iters):
        dx = x[None, :] - x[:, None]
        dy = y[None, :] - y[:, None]
        d2 = dx * dx + dy * dy
        m = upper & (d2 < need2)
        if not m.any() and bound is None:
            break                   # settled: no unordered pair within need
        d = np.sqrt(d2)
        dsafe = np.where(d2 > 0.0, d, 1.0)
        ux = np.where(m, dx / dsafe, 0.0)
        uy = np.where(m, dy / dsafe, 0.0)
        zero = m & (d2 < 1e-18)        # coincident: same fallback direction as the loop
        ux[zero] = 1.0
        uy[zero] = 0.0
        f = np.where(m, (need - d) / s, 0.0)
        mx = ux * f
        my = uy * f
        x = x - (mx * w_a).sum(axis=1) + (mx * w_b).sum(axis=0)
        y = y - (my * w_a).sum(axis=1) + (my * w_b).sum(axis=0)
        if bound is not None:
            d = np.hypot(x, y)
            lim = np.maximum(bound - rad, 0.0)
            over = (d > lim) & (lim > 0)
            k = np.where(over, lim / np.where(d > 0, d, 1.0), 1.0)
            x *= k
            y *= k
    for it, xx, yy in zip(items, x, y):
        it.x, it.y = float(xx), float(yy)


class _Ring:
    __slots__ = ("c", "next", "prev")

    def __init__(self, c):
        self.c, self.next, self.prev = c, None, None


def _place(b, a, c) -> None:
    """Put circle c tangent to circles a and b."""
    dx, dy = b.x - a.x, b.y - a.y
    d2 = dx * dx + dy * dy
    if d2 > 1e-24:
        a2, b2 = (a.r + c.r) ** 2, (b.r + c.r) ** 2
        if a2 > b2:
            x = (d2 + b2 - a2) / (2 * d2)
            y = math.sqrt(max(0.0, b2 / d2 - x * x))
            c.x, c.y = b.x - x * dx - y * dy, b.y - x * dy + y * dx
        else:
            x = (d2 + a2 - b2) / (2 * d2)
            y = math.sqrt(max(0.0, a2 / d2 - x * x))
            c.x, c.y = a.x + x * dx - y * dy, a.y + x * dy + y * dx
    else:
        c.x, c.y = a.x + c.r, a.y


def _intersects(a, b) -> bool:
    dr = a.r + b.r - 1e-6 * max(a.r + b.r, 1.0)
    dx, dy = b.x - a.x, b.y - a.y
    return dr > 0 and dr * dr > dx * dx + dy * dy


def _score(node: _Ring) -> float:
    a, b = node.c, node.next.c
    ab = a.r + b.r
    if ab <= 1e-12:
        dx, dy = (a.x + b.x) / 2, (a.y + b.y) / 2
    else:
        weight = b.r / ab
        dx, dy = a.x * weight + b.x * (1 - weight), a.y * weight + b.y * (1 - weight)
    return dx * dx + dy * dy


# --------------------------------------------------------------------------- #
# smallest enclosing circle (Matousek-Sharir-Welzl, as in d3.packEnclose)      #
# --------------------------------------------------------------------------- #
# Basis entries are (x, y, r) tuples; the helpers read them positionally.

def _encloses_weak(a, b) -> bool:
    dr = a[2] - b[2] + max(a[2], b[2], 1.0) * 1e-9
    dx, dy = b[0] - a[0], b[1] - a[1]
    return dr > 0 and dr * dr > dx * dx + dy * dy


def _encloses_weak_all(a, basis) -> bool:
    for b in basis:
        if not _encloses_weak(a, b):
            return False
    return True


def _encloses_not(a, b) -> bool:
    dr = a[2] - b[2]
    dx, dy = b[0] - a[0], b[1] - a[1]
    return dr < 0 or dr * dr < dx * dx + dy * dy


def _enclose_basis1(a):
    return (a[0], a[1], a[2])


def _enclose_basis2(a, b):
    x1, y1, r1 = a
    x2, y2, r2 = b
    x21, y21, r21 = x2 - x1, y2 - y1, r2 - r1
    length = math.hypot(x21, y21)
    if length < 1e-12:
        return _enclose_basis1(a) if r1 >= r2 else _enclose_basis1(b)
    return ((x1 + x2 + (x21 / length) * r21) / 2,
            (y1 + y2 + (y21 / length) * r21) / 2,
            (length + r1 + r2) / 2)


def _enclose_basis3(a, b, c):
    x1, y1, r1 = a
    x2, y2, r2 = b
    x3, y3, r3 = c
    a2, a3 = x1 - x2, x1 - x3
    b2, b3 = y1 - y2, y1 - y3
    c2, c3 = r2 - r1, r3 - r1
    d1 = x1 * x1 + y1 * y1 - r1 * r1
    d2 = d1 - x2 * x2 - y2 * y2 + r2 * r2
    d3 = d1 - x3 * x3 - y3 * y3 + r3 * r3
    ab = a3 * b2 - a2 * b3
    if abs(ab) < 1e-12:
        # Degenerate (collinear) basis: the largest of the three two-circle circles.
        cands = [_enclose_basis2(a, b), _enclose_basis2(a, c), _enclose_basis2(b, c)]
        cands.sort(key=lambda t: -t[2])
        return cands[0]
    xa = (b2 * d3 - b3 * d2) / (ab * 2) - x1
    xb = (b3 * c2 - b2 * c3) / ab
    ya = (a3 * d2 - a2 * d3) / (ab * 2) - y1
    yb = (a2 * c3 - a3 * c2) / ab
    A = xb * xb + yb * yb - 1
    B = 2 * (r1 + xa * xb + ya * yb)
    C = xa * xa + ya * ya - r1 * r1
    if abs(A) > 1e-6:
        r = -(B + math.sqrt(max(0.0, B * B - 4 * A * C))) / (2 * A)
    elif abs(B) > 1e-12:
        r = -C / B
    else:
        cands = [_enclose_basis2(a, b), _enclose_basis2(a, c), _enclose_basis2(b, c)]
        cands.sort(key=lambda t: -t[2])
        return cands[0]
    return (x1 + xa + xb * r, y1 + ya + yb * r, r)


def _enclose_basis(basis):
    if len(basis) == 1:
        return _enclose_basis1(basis[0])
    if len(basis) == 2:
        return _enclose_basis2(basis[0], basis[1])
    return _enclose_basis3(basis[0], basis[1], basis[2])


def _extend_basis(basis, p):
    if _encloses_weak_all(p, basis):
        return [p]
    for i in range(len(basis)):
        if (_encloses_not(p, basis[i])
                and _encloses_weak_all(_enclose_basis2(basis[i], p), basis)):
            return [basis[i], p]
    for i in range(len(basis) - 1):
        for j in range(i + 1, len(basis)):
            bi, bj = basis[i], basis[j]
            if (_encloses_not(_enclose_basis2(bi, bj), p)
                    and _encloses_not(_enclose_basis2(bi, p), bj)
                    and _encloses_not(_enclose_basis2(bj, p), bi)
                    and _encloses_weak_all(_enclose_basis3(bi, bj, p), basis)):
                return [bi, bj, p]
    # Numeric fallback for a degenerate tie: the smallest two-circle circle
    # that still encloses the whole basis.
    best = None
    for b in basis:
        e = _enclose_basis2(b, p)
        if _encloses_weak_all(e, basis) and (best is None or e[2] < best[0][2]):
            best = (e, [b, p])
    if best:
        return best[1]
    return [p]


def _pack_enclose(circles):
    """Smallest enclosing circle of ``circles`` (objects with ``x``/``y``/``r``).

    The input order is shuffled with a local LCG so the expected runtime of the
    Welzl sweep stays linear.  Returns ``(x, y, r)``; ``(0, 0, 0)`` when empty.
    """
    n = len(circles)
    if not n:
        return (0.0, 0.0, 0.0)
    points = [(c.x, c.y, c.r) for c in circles]
    s = 0x1234567
    for i in range(n - 1, 0, -1):
        s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
        j = s % (i + 1)
        points[i], points[j] = points[j], points[i]
    basis: list = []
    enc = None
    i = 0
    while i < n:
        p = points[i]
        if enc is not None and _encloses_weak(enc, p):
            i += 1
        else:
            basis = _extend_basis(basis, p)
            enc = _enclose_basis(basis)
            i = 0
    return enc


def pack(circles) -> float:
    """Front-chain circle packing (Wang et al., as in d3.packSiblings): no two circles overlap.

    Positions the circles around (0, 0) centred on their smallest enclosing
    circle and returns that circle's radius.
    """
    points = [c for c in circles if c.r <= 1e-12]
    for point in points:
        point.x = point.y = 0.0
    if points:
        circles = [c for c in circles if c.r > 1e-12]
    n = len(circles)
    if n == 0:
        return 0.0
    a = circles[0]
    a.x = a.y = 0.0
    if n > 1:
        b = circles[1]
        a.x, b.x, b.y = -b.r, a.r, 0.0
    if n > 2:
        c = circles[2]
        _place(b, a, c)
        a, b, c = _Ring(a), _Ring(b), _Ring(c)
        a.next = c.prev = b
        b.next = a.prev = c
        c.next = b.prev = a
        i = 3
        while i < n:
            circ = circles[i]
            _place(a.c, b.c, circ)
            c = _Ring(circ)
            j, k, sj, sk = b.next, a.prev, b.c.r, a.c.r
            retry = False
            while True:
                if sj <= sk:
                    if _intersects(j.c, c.c):
                        b = j
                        a.next, b.prev = b, a
                        retry = True
                        break
                    sj += j.c.r
                    j = j.next
                else:
                    if _intersects(k.c, c.c):
                        a = k
                        a.next, b.prev = b, a
                        retry = True
                        break
                    sk += k.c.r
                    k = k.prev
                if j is k.next:
                    break
            if retry:
                continue
            c.prev, c.next = a, b
            a.next = c
            b.prev = c
            b = c
            aa = _score(a)
            node = c.next
            while node is not b:
                ca = _score(node)
                if ca < aa:
                    a, aa = node, ca
                node = node.next
            b = a.next
            i += 1
    # Centre on the smallest enclosing circle of the pack, then return its radius.
    ex, ey, er = _pack_enclose(circles)
    for p in circles:
        p.x -= ex
        p.y -= ey
    return er


_FLEX_ITERS = 24
_FLEX_PULL = 0.030
_FLEX_CORE_SCALE = 0.5


def _flex_colonies(items, cls_ids: np.ndarray, seam: float,
                   iters: int = _FLEX_ITERS, pull: float = _FLEX_PULL) -> None:
    """Gently pull packed colonies inward toward the largest class's centre
    while enforcing hard non-overlap (plus ``seam`` between distinct classes).

    A short weighted Gauss-Seidel pull phase lets smaller colonies nestle into
    the concave bays of larger ones instead of sitting as rigid discs; a final
    weighted + inside-out wavefront polish (and exact breathe-out guard if any
    sub-epsilon overlap survives) guarantees zero overlaps deterministically.
    """
    n = len(items)
    if n < 2 or iters <= 0:
        return
    rad = np.array([it.r for it in items], dtype=np.float64)
    x = np.array([it.x for it in items], dtype=np.float64)
    y = np.array([it.y for it in items], dtype=np.float64)
    r2 = rad * rad

    # Anchor the pull on class 0's area-weighted centre so the largest class
    # stays near the middle while smaller colonies wrap around it.
    c0 = cls_ids == 0
    w0 = r2[c0]
    ws = float(w0.sum()) or 1.0
    x -= float((x[c0] * w0).sum() / ws)
    y -= float((y[c0] * w0).sum() / ws)

    upper = np.triu(np.ones((n, n), dtype=bool), k=1)
    need = rad[:, None] + rad[None, :]
    if seam > 0.0:
        need = need + np.where(cls_ids[:, None] != cls_ids[None, :], seam, 0.0)
    need2 = (need - 1e-10) ** 2
    radl = rad.tolist()
    r2l = r2.tolist()
    clsl = cls_ids.tolist()
    pull_vec = np.where(c0, 1.0 - pull * _FLEX_CORE_SCALE, 1.0 - pull)

    def _gs_weighted(max_passes: int) -> None:
        xl = x.tolist()
        yl = y.tolist()
        for _ in range(max_passes):
            dx = x[None, :] - x[:, None]
            dy = y[None, :] - y[:, None]
            m = upper & ((dx * dx + dy * dy) < need2)
            if not m.any():
                return
            ii, jj = np.nonzero(m)
            for i, j in zip(ii.tolist(), jj.tolist()):
                ddx = xl[j] - xl[i]
                ddy = yl[j] - yl[i]
                nd = radl[i] + radl[j] + (seam if clsl[i] != clsl[j] else 0.0)
                dd2 = ddx * ddx + ddy * ddy
                if dd2 >= nd * nd:
                    continue
                dd = math.sqrt(dd2)
                ux, uy = (1.0, 0.0) if dd < 1e-12 else (ddx / dd, ddy / dd)
                push = (nd - dd) + 1e-10
                wa, wb = r2l[j], r2l[i]
                s = (wa + wb) or 1.0
                xl[i] -= ux * push * wa / s
                yl[i] -= uy * push * wa / s
                xl[j] += ux * push * wb / s
                yl[j] += uy * push * wb / s
            x[:] = xl
            y[:] = yl

    def _gs_outward(max_passes: int) -> None:
        xl = x.tolist()
        yl = y.tolist()
        for _ in range(max_passes):
            dx = x[None, :] - x[:, None]
            dy = y[None, :] - y[:, None]
            m = upper & ((dx * dx + dy * dy) < need2)
            if not m.any():
                return
            dist2 = (x * x + y * y).tolist()
            ii, jj = np.nonzero(m)
            pairs = list(zip(ii.tolist(), jj.tolist()))
            pairs.sort(key=lambda ij: dist2[ij[0]] if dist2[ij[0]] < dist2[ij[1]] else dist2[ij[1]])
            for i, j in pairs:
                ddx = xl[j] - xl[i]
                ddy = yl[j] - yl[i]
                nd = radl[i] + radl[j] + (seam if clsl[i] != clsl[j] else 0.0)
                dd2 = ddx * ddx + ddy * ddy
                if dd2 >= nd * nd:
                    continue
                dd = math.sqrt(dd2)
                ux, uy = (1.0, 0.0) if dd < 1e-12 else (ddx / dd, ddy / dd)
                push = (nd - dd) + 1e-10
                if dist2[i] <= dist2[j]:
                    xl[j] += ux * push
                    yl[j] += uy * push
                else:
                    xl[i] -= ux * push
                    yl[i] -= uy * push
            x[:] = xl
            y[:] = yl

    for _ in range(iters):
        x *= pull_vec
        y *= pull_vec
        _gs_weighted(3)

    _gs_weighted(35)
    _gs_outward(80)

    d = np.hypot(x[None, :] - x[:, None], y[None, :] - y[:, None])
    m = upper & (d < need - 1e-9)
    if m.any():
        k = float(np.max(need[m] / np.maximum(d[m], 1e-12))) * (1.0 + 1e-9)
        x *= k
        y *= k

    for it, xx, yy in zip(items, x, y):
        it.x, it.y = float(xx), float(yy)


def pack_colonies(items, gap: float) -> float:
    """Pack ``items`` as size colonies with a short flex settle and return the enclosing radius.

    A copy of ``items`` is sorted by radius descending and split into four
    equal-count classes (``min(3, i * 4 // n)``); each class is packed tightly
    with ``pack()``, the class circles (radius ``bound + gap / 2``, largest
    first) are front-chain packed with the same code, every member is
    translated with its class, and ``_flex_colonies`` pulls the colonies gently
    inward with hard non-overlap (keeping ``gap`` between distinct classes) so
    they close inter-disc voids and nestle into each other's contours.
    Everything is then centred on the smallest enclosing circle of all members.
    Fewer than 8 items: a plain ``pack()`` (no colonies for tiny folders).
    Positions are written in place; the item objects (Dot / Group) keep their
    identity.
    """
    if len(items) < 8:
        return pack(items)
    ordered = sorted(items, key=lambda it: -it.r)
    n = len(ordered)
    classes: list[list] = [[], [], [], []]
    for i, it in enumerate(ordered):
        classes[min(3, i * 4 // n)].append(it)
    colonies = [(pack(cls), cls) for cls in classes if cls]
    discs = [SimpleNamespace(r=bound + gap / 2, x=0.0, y=0.0, col=cls)
             for bound, cls in colonies]
    discs.sort(key=lambda d: -d.r)
    pack(discs)
    for d in discs:
        for it in d.col:
            it.x += d.x
            it.y += d.y
    cls_ids = np.array([min(3, i * 4 // n) for i in range(n)], dtype=np.int32)
    _flex_colonies(ordered, cls_ids, seam=max(0.0, float(gap)))
    ex, ey, er = _pack_enclose(items)
    for it in items:
        it.x -= ex
        it.y -= ey
    return er


# --------------------------------------------------------------------------- #
# Push-aside inner stage & loose organic sibling ring band (ported from 127U) #
# --------------------------------------------------------------------------- #

RING_MOAT_GAP = 14.0
RING_EDGE_PAD = 14.0
RING_TARGET_GAP = 2.4


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def _wrap_pi(a: float) -> float:
    while a > math.pi:
        a -= math.tau
    while a < -math.pi:
        a += math.tau
    return a


def _hash01(text: str, salt: int) -> float:
    """Deterministic FNV-1a 32-bit hash mapped to [0, 1) (matches prototype)."""
    h = (2166136261 ^ salt) & 0xFFFFFFFF
    for ch in text:
        h ^= ord(ch)
        h = (h * 16777619) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 1274126177) & 0xFFFFFFFF
    h ^= h >> 16
    return h / 4294967296.0


def _ray_to_inset_rect(cx: float, cy: float, ux: float, uy: float,
                       left: float, right: float, top: float, bottom: float) -> float:
    best = float("inf")
    if ux > 1e-8:
        best = min(best, (right - cx) / ux)
    elif ux < -1e-8:
        best = min(best, (left - cx) / ux)
    if uy > 1e-8:
        best = min(best, (bottom - cy) / uy)
    elif uy < -1e-8:
        best = min(best, (top - cy) / uy)
    return max(0.0, best) if math.isfinite(best) else 0.0


def compute_stage_box(width: int, height: int, has_ring: bool,
                      margin: float = 30.0, head: float = 78.0,
                      foot: float = 112.0, label: float = 34.0) -> dict:
    """Compute the active stage geometry inside the viewport chrome.

    At root (``has_ring=False``), active clouds use the full viewport stage.
    When opened into a folder (``has_ring=True``), active contents pack inside
    an inner ellipse surrounded by a loose organic band for sibling bubbles,
    strictly between ``head`` and ``height - foot``.
    """
    w_view = max(1, int(width))
    h_view = max(1, int(height))
    bound_left = 0.0
    bound_right = float(w_view)
    bound_top = float(head)
    bound_bottom = max(bound_top + 120.0, float(h_view - foot))

    if not has_ring:
        w = max(100.0, float(w_view) - 2.0 * margin)
        h = max(100.0, float(h_view) - head - foot - label)
        cx = w_view * 0.5
        cy = head + label + h * 0.5
        return {
            "left": margin,
            "right": w_view - margin,
            "top": head + label,
            "bottom": h_view - foot,
            "w": w,
            "h": h,
            "cx": cx,
            "cy": cy,
            "inner_rx": w * 0.5,
            "inner_ry": h * 0.5,
            "bound_left": bound_left,
            "bound_right": bound_right,
            "bound_top": bound_top,
            "bound_bottom": bound_bottom,
            "w_view": w_view,
            "h_view": h_view,
            "has_ring": False,
        }

    usable_w = max(160.0, float(w_view))
    usable_h = max(120.0, bound_bottom - bound_top)
    band_x = float(round(_clamp(usable_w * 0.118, min(86.0, usable_w * 0.18), 184.0)))
    band_y = float(round(_clamp(usable_h * 0.138, min(72.0, usable_h * 0.22), 120.0)))
    left = band_x
    right = max(left + 100.0, w_view - band_x)
    top = bound_top + band_y
    bottom = max(top + 80.0, bound_bottom - band_y)
    w = right - left
    h = bottom - top
    cx = (left + right) * 0.5
    cy = (top + bottom) * 0.5
    return {
        "left": left,
        "right": right,
        "top": top,
        "bottom": bottom,
        "w": w,
        "h": h,
        "cx": cx,
        "cy": cy,
        "inner_rx": w * 0.5,
        "inner_ry": h * 0.5,
        "bound_left": bound_left,
        "bound_right": bound_right,
        "bound_top": bound_top,
        "bound_bottom": bound_bottom,
        "w_view": w_view,
        "h_view": h_view,
        "has_ring": True,
    }


def separate_cloud_homes(circles, gap: float, min_r: float = 0.0, max_iters: int = 80) -> bool:
    """Resolve any pairwise home overlaps among grown clouds (area-weighted, zero overlap at rest).

    Runs only on the active cloud list (<= MAX_CLOUDS) when a loader delivery grows
    a cloud's hull past its initial pack radius. Returns True if any cloud moved.
    """
    n = len(circles)
    if n < 2:
        return False
    rad = [max(getattr(c, "_base_r", c.r), min_r) for c in circles]
    xs = [c.hx for c in circles]
    ys = [c.hy for c in circles]
    ws = [1.0 / max(r * r, 1e-6) for r in rad]
    any_moved = False
    for _ in range(max_iters):
        moved = False
        for i in range(n):
            xi, yi, ri, wi = xs[i], ys[i], rad[i], ws[i]
            for j in range(i + 1, n):
                dx = xs[j] - xi
                dy = ys[j] - yi
                need = ri + rad[j] + gap
                d2 = dx * dx + dy * dy
                if d2 >= need * need:
                    continue
                d = math.sqrt(d2)
                pen = need - d
                if d > 1e-6:
                    ux, uy = dx / d, dy / d
                else:
                    ang = i * 1.7 + j
                    ux, uy = math.cos(ang), math.sin(ang)
                wj = ws[j]
                inv_w = 1.0 / (wi + wj)
                xi -= ux * pen * (wi * inv_w)
                yi -= uy * pen * (wi * inv_w)
                xs[j] += ux * pen * (wj * inv_w)
                ys[j] += uy * pen * (wj * inv_w)
                moved = True
                any_moved = True
            xs[i], ys[i] = xi, yi
        if not moved:
            break
    if any_moved:
        for c, x, y in zip(circles, xs, ys):
            c.hx, c.hy = x, y
    return any_moved


def fit_clouds_in_ellipse(circles, stage: dict) -> tuple[float, float, float]:
    """Fit packed cloud homes strictly inside ``stage``'s inner ellipse.

    Reads ``c.hx``, ``c.hy``, and ``getattr(c, '_base_r', c.r)`` (never the
    live animated position/radius), so the resting transform stays invariant
    while physics bodies pour out and settle.
    """
    cx, cy = stage["cx"], stage["cy"]
    inner_rx, inner_ry = stage["inner_rx"], stage["inner_ry"]
    if not circles:
        return 1.0, cx, cy
    if len(circles) == 1:
        c = circles[0]
        br = max(getattr(c, "_base_r", c.r), 1e-6)
        s = (min(inner_rx, inner_ry) * 0.68) / br
        return s, cx - c.hx * s, cy - c.hy * s

    min_x = min(c.hx - getattr(c, "_base_r", c.r) for c in circles)
    max_x = max(c.hx + getattr(c, "_base_r", c.r) for c in circles)
    min_y = min(c.hy - getattr(c, "_base_r", c.r) for c in circles)
    max_y = max(c.hy + getattr(c, "_base_r", c.r) for c in circles)
    bb_w = max(1e-6, max_x - min_x)
    bb_h = max(1e-6, max_y - min_y)
    bb_cx = (min_x + max_x) * 0.5
    bb_cy = (min_y + max_y) * 0.5

    hi = min((stage["w"] * 0.98) / bb_w, (stage["h"] * 0.98) / bb_h)
    lo = hi * 0.18
    upper = hi
    coords = [(c.hx - bb_cx, c.hy - bb_cy, getattr(c, "_base_r", c.r)) for c in circles]
    for _ in range(16):
        mid = (lo + upper) * 0.5
        fits = True
        for dx, dy, br in coords:
            r_px = max(2.5, br * mid)
            rx_eff = inner_rx - r_px
            ry_eff = inner_ry - r_px
            if rx_eff <= 2.0 or ry_eff <= 2.0:
                fits = False
                break
            ux = (dx * mid) / rx_eff
            uy = (dy * mid) / ry_eff
            if ux * ux + uy * uy > 0.95:
                fits = False
                break
        if fits:
            lo = mid
        else:
            upper = mid
    s = lo
    return s, cx - bb_cx * s, cy - bb_cy * s


def compute_ring_targets(sibling_specs: list[tuple],
                         click_ref_x: float, click_ref_y: float,
                         stage: dict) -> dict:
    """Compute loose, organic ring-band targets around the opened contents.

    Each entry in ``sibling_specs`` is ``(key, uid_str, is_dir, raw_r, ref_x, ref_y, parent_r)``.
    Preserves cyclic angular order relative to ``(click_ref_x, click_ref_y)`` with
    organic non-uniform angular spacing and radial jitter, guaranteed 0 overlaps
    with the inner content ellipse + moat or with each other, strictly inside the
    viewport chrome bounds.

    Returns ``{key: (x, y, r, phi)}``.
    """
    out: dict = {}
    n = len(sibling_specs)
    if n == 0 or not stage or not stage.get("has_ring"):
        return out

    cx = stage["cx"]
    cy = stage["cy"]
    inner_rx = stage["inner_rx"]
    inner_ry = stage["inner_ry"]
    b_left = stage["bound_left"]
    b_right = stage["bound_right"]
    b_top = stage["bound_top"]
    b_bottom = stage["bound_bottom"]

    max_raw = max((s[3] for s in sibling_specs), default=1.0)
    if max_raw <= 0.0:
        max_raw = 1.0

    count_scale = _clamp(math.sqrt(36.0 / max(1, n)), 0.36, 1.0)
    margin_x = min(cx - b_left, b_right - cx) - inner_rx
    margin_y = min(cy - b_top, b_bottom - cy) - inner_ry
    narrow_band = max(24.0, min(margin_x, margin_y) - RING_EDGE_PAD - RING_MOAT_GAP)
    max_ring_r = _clamp(narrow_band * 0.43 * count_scale, 11.0, 38.0)
    min_dir_r = _clamp(10.0 * count_scale, 4.5, 11.0)
    min_file_r = _clamp(5.5 * count_scale, 3.0, 6.5)

    entries = []
    for i, (key, uid_str, is_dir, raw_r, ref_x, ref_y, parent_r) in enumerate(sibling_specs):
        norm = _clamp(raw_r / max_raw, 0.01, 1.0) ** 0.56
        base_min = min_dir_r if is_dir else min_file_r
        raw_ring_r = base_min + (max_ring_r - base_min) * norm
        base_r = max(2.5, min(max(3.0, parent_r * 0.84), raw_ring_r))

        dx = ref_x - click_ref_x
        dy = ref_y - click_ref_y
        if dx * dx + dy * dy < 1e-4:
            dx = ref_x - cx
            dy = ref_y - cy
        if dx * dx + dy * dy > 1e-4:
            raw_angle = math.atan2(dy, dx)
        else:
            raw_angle = (i * 2.399963229728653) % math.tau - math.pi

        entries.append({
            "key": key,
            "uid": uid_str,
            "base_r": base_r,
            "r": base_r,
            "raw_angle": raw_angle,
            "phi": raw_angle,
            "x": cx,
            "y": cy,
        })

    entries.sort(key=lambda e: (e["raw_angle"], e["uid"]))

    if n == 1:
        entries[0]["phi"] = entries[0]["raw_angle"]
    else:
        base_arc_gap = 22.0 if n <= 32 else 5.0
        weights = []
        total_w = 0.0
        for e in entries:
            jitter_w = 0.70 + 0.60 * _hash01(e["uid"], 1)
            w_i = (e["base_r"] * 2.0 + base_arc_gap) * jitter_w
            weights.append(w_i)
            total_w += w_i

        u = []
        acc = 0.0
        for w_i in weights:
            u.append(((acc + w_i * 0.5) / max(total_w, 1e-9)) * math.tau - math.pi)
            acc += w_i

        sum_sin = 0.0
        sum_cos = 0.0
        for i, e in enumerate(entries):
            diff = e["raw_angle"] - u[i]
            sum_sin += math.sin(diff)
            sum_cos += math.cos(diff)
        phi0 = math.atan2(sum_sin, sum_cos)
        for i, e in enumerate(entries):
            e["phi"] = u[i] + phi0

        nudged = [0.0] * n
        for i in range(n):
            prev_idx = (i - 1) % n
            next_idx = (i + 1) % n
            gap_prev = entries[i]["phi"] - entries[prev_idx]["phi"]
            if i == 0:
                gap_prev += math.tau
            gap_next = entries[next_idx]["phi"] - entries[i]["phi"]
            if i == n - 1:
                gap_next += math.tau
            delta = _wrap_pi(entries[i]["raw_angle"] - entries[i]["phi"])
            shift = _clamp(delta * 0.22, -gap_prev * 0.32, gap_next * 0.32)
            nudged[i] = entries[i]["phi"] + shift
        for i in range(n):
            entries[i]["phi"] = nudged[i]

    def place_initial(scale_mul: float) -> None:
        half_w = min(cx - b_left, b_right - cx)
        half_h = min(cy - b_top, b_bottom - cy)
        for i, e in enumerate(entries):
            r = max(2.5, e["base_r"] * scale_mul)
            e["r"] = r
            ux = math.cos(e["phi"])
            uy = math.sin(e["phi"])

            e_rx = inner_rx + RING_MOAT_GAP + r
            e_ry = inner_ry + RING_MOAT_GAP + r
            r_in = 1.0 / math.hypot(ux / e_rx, uy / e_ry)

            r_out_rect = _ray_to_inset_rect(
                cx, cy, ux, uy,
                b_left + RING_EDGE_PAD + r, b_right - RING_EDGE_PAD - r,
                b_top + RING_EDGE_PAD + r, b_bottom - RING_EDGE_PAD - r,
            )
            outer_ell_rx = max(e_rx + 4.0, (half_w - RING_EDGE_PAD - r) * 1.15)
            outer_ell_ry = max(e_ry + 4.0, (half_h - RING_EDGE_PAD - r) * 1.15)
            r_out_ell = 1.0 / math.hypot(ux / outer_ell_rx, uy / outer_ell_ry)
            r_max = min(r_out_rect, r_out_ell)
            r_min = min(r_in, r_max)

            h_rad = _hash01(e["uid"], 2)
            if n <= 36:
                t_rad = _clamp(0.42 + (h_rad - 0.5) * 0.62, 0.08, 0.90)
            else:
                t_rad = _clamp(0.14 + (i % 3) * 0.31 + (h_rad - 0.5) * 0.22, 0.06, 0.92)
            dist = r_min + max(0.0, r_max - r_min) * t_rad
            e["x"] = _clamp(cx + ux * dist, b_left + RING_EDGE_PAD + r, b_right - RING_EDGE_PAD - r)
            e["y"] = _clamp(cy + uy * dist, b_top + RING_EDGE_PAD + r, b_bottom - RING_EDGE_PAD - r)

    for scale_mul in (1.0, 0.86, 0.74, 0.62):
        place_initial(scale_mul)
        for _ in range(44):
            max_corr = 0.0
            for i in range(n):
                a = entries[i]
                ax, ay, ar = a["x"], a["y"], a["r"]
                wa = 1.0 / (ar * ar)
                for j in range(i + 1, n):
                    b = entries[j]
                    dx = b["x"] - ax
                    dy = b["y"] - ay
                    min_d = ar + b["r"] + RING_TARGET_GAP
                    d2 = dx * dx + dy * dy
                    if d2 < min_d * min_d:
                        d = math.sqrt(d2)
                        pen = min_d - d
                        if d > 1e-5:
                            ux, uy = dx / d, dy / d
                        else:
                            ang = i * 1.7 + j
                            ux, uy = math.cos(ang), math.sin(ang)
                        wb = 1.0 / (b["r"] * b["r"])
                        inv_w = 1.0 / (wa + wb)
                        ax -= ux * pen * (wa * inv_w)
                        ay -= uy * pen * (wa * inv_w)
                        b["x"] += ux * pen * (wb * inv_w)
                        b["y"] += uy * pen * (wb * inv_w)
                        if pen > max_corr:
                            max_corr = pen
                a["x"], a["y"] = ax, ay

            for e in entries:
                r = e["r"]
                e_rx = inner_rx + RING_MOAT_GAP + r
                e_ry = inner_ry + RING_MOAT_GAP + r
                nx = (e["x"] - cx) / e_rx
                ny = (e["y"] - cy) / e_ry
                eu = math.hypot(nx, ny)
                if eu < 1.0:
                    if eu > 1e-5:
                        scale_out = 1.004 / eu
                        ox = (e["x"] - cx) * scale_out
                        oy = (e["y"] - cy) * scale_out
                    else:
                        ox = math.cos(e["phi"]) * e_rx
                        oy = math.sin(e["phi"]) * e_ry
                    corr = math.hypot(cx + ox - e["x"], cy + oy - e["y"])
                    e["x"], e["y"] = cx + ox, cy + oy
                    if corr > max_corr:
                        max_corr = corr

                min_x = b_left + RING_EDGE_PAD + r
                max_x = b_right - RING_EDGE_PAD - r
                min_y = b_top + RING_EDGE_PAD + r
                max_y = b_bottom - RING_EDGE_PAD - r
                cx_pos = _clamp(e["x"], min_x, max_x) if min_x <= max_x else cx
                cy_pos = _clamp(e["y"], min_y, max_y) if min_y <= max_y else cy
                if cx_pos != e["x"] or cy_pos != e["y"]:
                    corr = math.hypot(cx_pos - e["x"], cy_pos - e["y"])
                    if corr > max_corr:
                        max_corr = corr
                    e["x"], e["y"] = cx_pos, cy_pos

            if max_corr < 0.05:
                break

        clean = True
        for i in range(n):
            a = entries[i]
            e_rx = inner_rx + RING_MOAT_GAP + a["r"]
            e_ry = inner_ry + RING_MOAT_GAP + a["r"]
            if math.hypot((a["x"] - cx) / e_rx, (a["y"] - cy) / e_ry) < 0.992:
                clean = False
                break
            for j in range(i + 1, n):
                b = entries[j]
                min_d = a["r"] + b["r"] + RING_TARGET_GAP * 0.72
                dx = b["x"] - a["x"]
                dy = b["y"] - a["y"]
                if dx * dx + dy * dy < min_d * min_d:
                    clean = False
                    break
            if not clean:
                break
        if clean:
            break

    for e in entries:
        out[e["key"]] = (e["x"], e["y"], e["r"], e["phi"])
    return out
