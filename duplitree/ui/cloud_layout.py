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
