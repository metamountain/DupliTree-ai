"""Push-aside + loose ring zoom physics, scene geometry, and cloud/cell motion."""
from __future__ import annotations

import math
import time
from zlib import crc32

from PySide6.QtGui import QColor

from duplitree.ui import theme
from duplitree.ui.cloud_layout import (
    RING_EDGE_PAD,
    RING_MOAT_GAP,
    _clamp,
    _wrap_pi,
    compute_ring_targets,
    compute_stage_box,
    fit_clouds,
    fit_clouds_in_ellipse,
)
from duplitree.ui.cloud_loader import Cloud, Dot


def damp_spring(x: float, v: float, target: float, omega: float, dt: float) -> tuple[float, float]:
    """Exact dt-independent critically damped spring step toward `target` (zero overshoot)."""
    dx = x - target
    e = math.exp(-omega * dt)
    c2 = v + omega * dx
    return target + (dx + c2 * dt) * e, (v - omega * c2 * dt) * e


def _separate_targets(xs: list[float], ys: list[float], rs: list[float],
                      sxs: list[float], sys_: list[float], anchor: int,
                      gap: float, dt: float) -> None:
    """Soft pairwise sibling separation on rest offsets (sxs, sys_); zero when non-overlapping."""
    n = len(xs)
    if n < 2:
        return
    decay = math.exp(-2.5 * dt)
    for i in range(n):
        if sxs[i] == 0.0 and sys_[i] == 0.0:
            continue
        nx, ny = xs[i] + sxs[i] * decay, ys[i] + sys_[i] * decay
        ri = rs[i]
        clear = True
        for j in range(n):
            if i == j:
                continue
            dx = (xs[j] + sxs[j]) - nx
            dy = (ys[j] + sys_[j]) - ny
            need = ri + rs[j] + gap
            if dx * dx + dy * dy < need * need:
                clear = False
                break
        if clear:
            sxs[i] *= decay
            sys_[i] *= decay
    for _ in range(4):
        any_hit = False
        for i in range(n):
            xi, yi, ri = xs[i] + sxs[i], ys[i] + sys_[i], rs[i]
            for j in range(i + 1, n):
                dx = (xs[j] + sxs[j]) - xi
                dy = (ys[j] + sys_[j]) - yi
                need = ri + rs[j] + gap
                d2 = dx * dx + dy * dy
                if d2 >= need * need:
                    continue
                any_hit = True
                dist = math.sqrt(d2)
                ov = need - dist
                ux, uy = (dx / dist, dy / dist) if dist > 1e-9 else (1.0, 0.0)
                if i == anchor:
                    wi, wj = 0.0, 1.0
                elif j == anchor:
                    wi, wj = 1.0, 0.0
                else:
                    wi = wj = 0.5
                sxs[i] -= ux * ov * wi
                sys_[i] -= uy * ov * wi
                sxs[j] += ux * ov * wj
                sys_[j] += uy * ov * wj
                xi, yi = xs[i] + sxs[i], ys[i] + sys_[i]
        if not any_hit:
            break


# --------------------------------------------------------------------------- #
# Push-aside + loose ring physics constants (ported from 127U prototype)      #
# --------------------------------------------------------------------------- #

FIXED_DT = 1.0 / 120.0
MAX_FRAME_DT = 0.05
MAX_SUBSTEPS = 6

# Area-based mass: linear in area across normal sizes, gently bounded for giants
MASS_REF_R = 110.0
MASS_BASE = 0.62
MASS_SPAN = 1.58
MASS_DECAY = 4.2

# Active magnetic spring & liquid Stokes damping
K_SPRING = 95.0
MAX_PULL_FORCE = 42000.0
K_RADIUS_FACTOR = 1.22
BASE_ZETA = 0.80
MIN_RADIUS_ZETA = 0.90

# Sweep-and-prune soft pairwise repulsion (zero at packed rest)
K_REPEL = 32.0
MAX_REPEL_FORCE = 5200.0
REPEL_PAD = 1.0
MAX_REPEL_PAIRS = 6000

# Soft push-aside pressure & loose organic ring band
K_RING_SPRING = 66.0
MAX_RING_PULL = 12500.0
K_RING_RADIUS_FACTOR = 1.08
RING_SPRING_RAMP = 0.18
RING_ZETA_MULT = 1.06
ACTIVE_PUSH_ON_RING = 1.15
RING_PUSH_ON_ACTIVE = 0.14
MAX_PUSH_FORCE = 2600.0
MAX_RING_EXT_FORCE = 5200.0
MAX_RING_NET_ACCEL = 6800.0
K_MOAT_PUSH = 34.0
MAX_MOAT_FORCE = 2800.0
RING_TANGENT_STEER = 0.55

# Viewport wall cushion & non-bouncing hard on-screen containment
K_WALL_PUSH = 85.0
WALL_PAD = 12.0
WALL_HARD_MIN = 4.0

# Sub-pixel sleep thresholds
SLEEP_POS_ERR = 0.45
SLEEP_VEL = 2.5
SLEEP_R_ERR = 0.25
SLEEP_VR = 1.8
SLEEP_ALPHA_ERR = 0.012

# Dissolving / coalescing membrane shell alpha defaults
SHELL_RIM_ALPHA = 0.72
SHELL_FILL_ALPHA = 0.26


def compute_mass(radius: float) -> float:
    """Area-proportional body mass (bounded for giant bubbles so settle stays ~1.5 s)."""
    r = max(2.0, radius)
    area_norm = (r / MASS_REF_R) ** 2
    return MASS_BASE + MASS_SPAN * (1.0 - math.exp(-area_norm / MASS_DECAY))


def _body_key(cloud: Cloud, owner_folder_id: int | None) -> tuple:
    """Stable identity key for reclaiming live bodies across mid-flight interrupts."""
    if cloud.id is not None:
        return ("id", cloud.id)
    return ("k", owner_folder_id, cloud.kind, cloud.name)


class _Body:
    """One live screen-space physics body (active content, ring sibling, or gathering child)."""
    __slots__ = (
        "key", "cloud", "role",
        "x", "y", "r", "vx", "vy", "vr", "fx", "fy",
        "tx", "ty", "tr",
        "alpha", "target_alpha", "alpha_rate",
        "mass", "inv_mass", "sqrt_mass",
        "ring_age",
        "gather_target_key", "gather_ux", "gather_uy", "gather_ur",
        "gather_fade", "gather_age",
        "coalescing",
    )

    def __init__(self, key: tuple, cloud: Cloud, role: str,
                 x: float, y: float, r: float, alpha: float,
                 tx: float, ty: float, tr: float, target_alpha: float) -> None:
        self.key = key
        self.cloud = cloud
        self.role = role
        self.x = x
        self.y = y
        self.r = max(0.8, r)
        self.vx = 0.0
        self.vy = 0.0
        self.vr = 0.0
        self.fx = 0.0
        self.fy = 0.0
        self.tx = tx
        self.ty = ty
        self.tr = max(0.8, tr)
        self.alpha = alpha
        self.target_alpha = target_alpha
        self.alpha_rate = 7.5
        self.mass = 1.0
        self.inv_mass = 1.0
        self.sqrt_mass = 1.0
        self.ring_age = 0.0
        self.gather_target_key: tuple | None = None
        self.gather_ux = 0.0
        self.gather_uy = 0.0
        self.gather_ur = 0.1
        self.gather_fade = False
        self.gather_age = 0.0
        self.coalescing = False
        self.set_mass(self.r if role == "ring" else self.tr)

    def set_mass(self, radius: float) -> None:
        m = compute_mass(radius)
        self.mass = m
        self.inv_mass = 1.0 / m
        self.sqrt_mass = math.sqrt(m)


class _Shell:
    """Dissolving or coalescing membrane shell for the opened/closing folder only."""
    __slots__ = (
        "folder_id", "path", "color", "world_r", "mode",
        "x", "y", "rx", "ry", "vx", "vy", "vrx", "vry",
        "tx", "ty", "trx", "try_",
        "rim_alpha", "fill_alpha", "target_rim_alpha", "target_fill_alpha",
        "target_body_key", "age",
    )

    def __init__(self, folder_id: int | None, path: str, color: QColor | None,
                 world_r: float, mode: str,
                 x: float, y: float, rx: float, ry: float,
                 vx: float, vy: float,
                 tx: float, ty: float, trx: float, try_: float,
                 rim_alpha: float, fill_alpha: float) -> None:
        self.folder_id = folder_id
        self.path = path
        self.color = color
        self.world_r = max(1.0, world_r)
        self.mode = mode
        self.x = x
        self.y = y
        self.rx = max(2.0, rx)
        self.ry = max(2.0, ry)
        self.vx = vx
        self.vy = vy
        self.vrx = 0.0
        self.vry = 0.0
        self.tx = tx
        self.ty = ty
        self.trx = max(2.0, trx)
        self.try_ = max(2.0, try_)
        self.rim_alpha = rim_alpha
        self.fill_alpha = fill_alpha
        self.target_rim_alpha = 0.0 if mode == "dissolving" else SHELL_RIM_ALPHA
        self.target_fill_alpha = 0.0 if mode == "dissolving" else 0.24
        self.target_body_key: tuple | None = None
        self.age = 0.0


class CloudMotion:
    # -- hover & cell physics ---------------------------------------------------
    HOVER_GAP_PX = 8.0      # free screen-space gap opened around a hovered folder
    HOVER_OMEGA = 5.4       # critically damped natural frequency: 95% settle in ~0.88 s
    CELL_OMEGA = 5.4        # per-cell hover spring frequency (varied per cell phase)
    CELL_HOVER_SCALE = 1.08 # subtle organic scale-up on the hovered cell

    # Grey -> folder tint crossfade when a delivery brings a cloud's tint.
    TINT_FADE_S = 0.3

    # Resting camera ease: critically damped spring natural frequency (rad/s)
    REST_CAM_OMEGA = 11.5

    # Geometry margins (header, footer, side margin, label band)
    HEAD, FOOT, MARGIN, LABEL = 78, 112, 30, 34

    FILES_IN_S = 0.35
    GLOW_S = 0.25

    # -- navigation physics state helpers ---------------------------------------

    def _init_nav_state(self) -> None:
        self.hover_ring: int = -1
        self._ring_clouds: list[Cloud] = []
        self._gathering_clouds: list[Cloud] = []
        self._shells: list[_Shell] = []
        self._bodies: list[_Body] = []
        self._nav_stack: list[dict] = []
        self._level_cache: dict[int, dict] = {}
        self._active_stage: dict | None = None
        self._nav_animating: bool = False
        self._nav_pending: dict | None = None
        self._sim_accum: float = 0.0
        self._last_size: tuple[int, int] = (0, 0)

    def _clear_nav_state(self) -> None:
        self.hover_ring = -1
        self._ring_clouds = []
        self._gathering_clouds = []
        self._shells = []
        self._bodies = []
        self._nav_stack = []
        self._active_stage = None
        self._nav_animating = False
        self._nav_pending = None
        self._sim_accum = 0.0

    def _nav_busy(self) -> bool:
        """True while a push-aside/loose-ring transition or scene load is active."""
        return bool(
            getattr(self, "_nav_animating", False)
            or getattr(self, "_nav_pending", None) is not None
            or getattr(self, "_shells", None)
        )

    def _current_stage(self, has_ring: bool) -> dict:
        w = max(1, self.width())
        h = max(1, self.height())
        return compute_stage_box(w, h, has_ring, self.MARGIN, self.HEAD, self.FOOT, self.LABEL)

    def _view_bounds(self) -> tuple[float, float, float, float]:
        w = float(max(1, self.width()))
        h = float(max(1, self.height()))
        top = float(self.HEAD)
        bot = max(top + 120.0, h - float(self.FOOT))
        return 0.0, w, top, bot

    def _live_body_map(self) -> dict[tuple, _Body]:
        return {b.key: b for b in getattr(self, "_bodies", ())}

    def _cloud_screen_state(self, c: Cloud, owner_id: int | None,
                            s: float, ox: float, oy: float,
                            live: dict[tuple, _Body]) -> tuple[float, float, float, float, float, float, float]:
        b = live.get(_body_key(c, owner_id))
        if b is not None and (self._nav_animating or b.role == "ring"):
            return b.x, b.y, b.r, b.vx, b.vy, b.vr, b.alpha
        return ox + c.x * s, oy + c.y * s, max(0.8, c.r * s), c.vx * s, c.vy * s, 0.0, 1.0

    def _sibling_specs(self, siblings: list[Cloud], owner_id: int | None,
                       coords: dict[tuple, tuple[float, float, float]]) -> list[tuple]:
        specs = []
        for c in siblings:
            key = _body_key(c, owner_id)
            uid = f"d:{c.id}" if c.id is not None else f"k:{owner_id}:{c.kind}:{c.name}"
            ref = coords.get(key)
            if ref is not None:
                rx, ry, pr = ref
            else:
                rx, ry, pr = self.width() * 0.5, self.height() * 0.5, 26.0
            raw_r = math.sqrt(max(c.bytes, 1))
            specs.append((key, uid, c.kind == "dir", raw_r, rx, ry, pr))
        return specs

    def _snapshot_level(self, folder_id: int | None, clouds: list[Cloud],
                        s: float, ox: float, oy: float) -> dict:
        coords: dict[tuple, tuple[float, float, float]] = {}
        for c in clouds:
            key = _body_key(c, folder_id)
            br = getattr(c, "_base_r", c.r)
            coords[key] = (ox + c.hx * s, oy + c.hy * s, max(2.5, br * s))
        return {
            "folder_id": folder_id,
            "clouds": list(clouds),
            "coords": coords,
        }

    def _gather_active_meta(self, leaving_id: int | None) -> dict:
        """Compute live center, span, velocity, and shell handoff of current active bodies."""
        live_active = [b for b in self._bodies if b.role == "active"]
        if live_active and not self._nav_animating:
            # At rest, _cloud_physics (hover push / growth ease) owns c.x/c.y/c.r
            s, ox, oy = self._fit()
            for b in live_active:
                c = b.cloud
                b.x = ox + c.x * s
                b.y = oy + c.y * s
                b.r = max(0.8, c.r * s)
                b.vx = c.vx * s
                b.vy = c.vy * s
                b.vr = 0.0
        if not live_active and self.clouds:
            s, ox, oy = self._fit()
            live_active = [
                _Body(
                    _body_key(c, self.folder_id), c, "active",
                    ox + c.x * s, oy + c.y * s, max(0.8, c.r * s), 1.0,
                    ox + c.hx * s, oy + c.hy * s, max(0.8, getattr(c, "_base_r", c.r) * s), 1.0,
                )
                for c in self.clouds
            ]
        sum_x = sum_y = sum_w = 0.0
        for b in live_active:
            w = b.r * b.r
            sum_x += b.x * w
            sum_y += b.y * w
            sum_w += w
        w_view = max(1, self.width())
        h_view = max(1, self.height())
        b_left, b_right, b_top, b_bot = self._view_bounds()
        live_cx = sum_x / sum_w if sum_w > 0.0 else (b_left + b_right) * 0.5
        live_cy = sum_y / sum_w if sum_w > 0.0 else (b_top + b_bot) * 0.5
        max_span = 0.0
        avg_vx = avg_vy = 0.0
        for b in live_active:
            d = math.hypot(b.x - live_cx, b.y - live_cy) + b.r
            if d > max_span:
                max_span = d
            avg_vx += b.vx
            avg_vy += b.vy
        if live_active:
            avg_vx /= len(live_active)
            avg_vy /= len(live_active)

        usable_h = max(120.0, b_bot - b_top)
        shell_x, shell_y = live_cx, live_cy
        shell_rx = max(48.0, max_span * 0.92)
        shell_ry = max(48.0, min(usable_h * 0.44, max_span * 0.72))
        shell_vx = avg_vx * 0.35
        shell_vy = avg_vy * 0.35
        shell_rim = 0.06
        shell_fill = 0.02

        for i in range(len(self._shells) - 1, -1, -1):
            sh = self._shells[i]
            if leaving_id is not None and sh.folder_id == leaving_id:
                shell_x, shell_y = sh.x, sh.y
                shell_rx, shell_ry = sh.rx, sh.ry
                shell_vx, shell_vy = sh.vx, sh.vy
                shell_rim, shell_fill = sh.rim_alpha, sh.fill_alpha
                self._shells.pop(i)
                break

        return {
            "active_bodies": live_active,
            "shell_x": shell_x,
            "shell_y": shell_y,
            "shell_rx": shell_rx,
            "shell_ry": shell_ry,
            "shell_vx": shell_vx,
            "shell_vy": shell_vy,
            "shell_rim": shell_rim,
            "shell_fill": shell_fill,
            "live_cx": live_cx,
            "live_cy": live_cy,
        }

    def _spawn_dissolving_shell(self, folder_id: int | None, path: str,
                                color: QColor | None, world_r: float,
                                click_x: float, click_y: float, click_r: float,
                                click_vx: float, click_vy: float, click_alpha: float,
                                stage: dict) -> None:
        sx, sy, srx, sry = click_x, click_y, click_r, click_r
        svx, svy = click_vx, click_vy
        srim = max(0.25, SHELL_RIM_ALPHA * click_alpha)
        sfill = SHELL_FILL_ALPHA * click_alpha
        for i in range(len(self._shells) - 1, -1, -1):
            if folder_id is not None and self._shells[i].folder_id == folder_id:
                prev = self._shells.pop(i)
                sx, sy, srx, sry = prev.x, prev.y, prev.rx, prev.ry
                svx, svy = prev.vx, prev.vy
                srim = max(0.20, prev.rim_alpha)
                sfill = max(0.08, prev.fill_alpha)
                break
        self._shells.append(_Shell(
            folder_id, path, color, world_r, "dissolving",
            sx, sy, srx, sry, svx, svy,
            stage["cx"], stage["cy"], stage["inner_rx"] * 1.06, stage["inner_ry"] * 1.06,
            srim, sfill,
        ))

    # -- fixed-timestep physics integration (120 Hz accumulator) ----------------

    @staticmethod
    def _effective_wall_margins(b: _Body, b_left: float, b_right: float,
                                b_top: float, b_bot: float,
                                cap: float) -> tuple[float, float, float, float]:
        """Wall cushion/clamp margin on each side, never intruding past the body's target."""
        return (
            min(cap, max(0.0, (b.tx - b.tr) - b_left)),
            min(cap, max(0.0, b_right - (b.tx + b.tr))),
            min(cap, max(0.0, (b.ty - b.tr) - b_top)),
            min(cap, max(0.0, b_bot - (b.ty + b.tr))),
        )

    def _clamp_body_on_screen(self, b: _Body, b_left: float, b_right: float,
                              b_top: float, b_bot: float) -> None:
        m_left, m_right, m_top, m_bot = self._effective_wall_margins(
            b, b_left, b_right, b_top, b_bot, WALL_HARD_MIN
        )
        min_x = b_left + m_left + b.r
        max_x = b_right - m_right - b.r
        min_y = b_top + m_top + b.r
        max_y = b_bot - m_bot - b.r
        if min_x <= max_x:
            if b.x < min_x:
                b.x = min_x
                if b.vx < 0.0:
                    b.vx = 0.0
            elif b.x > max_x:
                b.x = max_x
                if b.vx > 0.0:
                    b.vx = 0.0
        else:
            b.x = (b_left + b_right) * 0.5
            b.vx = 0.0
        if min_y <= max_y:
            if b.y < min_y:
                b.y = min_y
                if b.vy < 0.0:
                    b.vy = 0.0
            elif b.y > max_y:
                b.y = max_y
                if b.vy > 0.0:
                    b.vy = 0.0
        else:
            b.y = (b_top + b_bot) * 0.5
            b.vy = 0.0

    @classmethod
    def _apply_wall_cushion(cls, b: _Body, b_left: float, b_right: float,
                            b_top: float, b_bot: float) -> None:
        m_left, m_right, m_top, m_bot = cls._effective_wall_margins(
            b, b_left, b_right, b_top, b_bot, WALL_PAD
        )
        left_pen = (b_left + m_left + b.r) - b.x
        if left_pen > 0.0:
            b.fx += min(K_WALL_PUSH * left_pen, 3500.0)
        right_pen = b.x - (b_right - m_right - b.r)
        if right_pen > 0.0:
            b.fx -= min(K_WALL_PUSH * right_pen, 3500.0)
        top_pen = (b_top + m_top + b.r) - b.y
        if top_pen > 0.0:
            b.fy += min(K_WALL_PUSH * top_pen, 3500.0)
        bot_pen = b.y - (b_bot - m_bot - b.r)
        if bot_pen > 0.0:
            b.fy -= min(K_WALL_PUSH * bot_pen, 3500.0)

    def _step_physics_substep(self, dt: float) -> None:
        bodies = self._bodies
        shells = self._shells
        stage = self._active_stage if (self._active_stage and self._active_stage.get("has_ring")) else None
        b_left, b_right, b_top, b_bot = self._view_bounds()

        c0 = 2.0 * BASE_ZETA * math.sqrt(K_SPRING)
        zeta_ring = BASE_ZETA * RING_ZETA_MULT
        c_ring = 2.0 * zeta_ring * math.sqrt(K_RING_SPRING)
        kr = K_SPRING * K_RADIUS_FACTOR
        kr_ring = K_SPRING * K_RING_RADIUS_FACTOR
        zeta_r = max(MIN_RADIUS_ZETA, BASE_ZETA * 1.06)
        cr = 2.0 * zeta_r * math.sqrt(kr)
        cr_ring = 2.0 * zeta_r * math.sqrt(kr_ring)

        # Index active & ring bodies for sweep-and-prune repulsion and gathering host lookup
        host_by_key: dict[tuple, _Body] = {}
        repel: list[_Body] = []
        for b in bodies:
            b.fx = 0.0
            b.fy = 0.0
            if b.role == "active" or b.role == "ring":
                repel.append(b)
                host_by_key[b.key] = b

        # 1. Sweep-and-prune pairwise soft repulsion along X
        n_rep = len(repel)
        if n_rep > 1:
            for i in range(1, n_rep):
                cur = repel[i]
                key_x = cur.x - cur.r
                j = i - 1
                while j >= 0 and (repel[j].x - repel[j].r) > key_x:
                    repel[j + 1] = repel[j]
                    j -= 1
                repel[j + 1] = cur

            pair_checks = 0
            stop_repel = False
            for i in range(n_rep):
                if stop_repel:
                    break
                a = repel[i]
                a_right = a.x + a.r + REPEL_PAD
                a_is_ring = a.role == "ring"
                for j in range(i + 1, n_rep):
                    b = repel[j]
                    if b.x - b.r > a_right:
                        break
                    pair_checks += 1
                    if pair_checks > MAX_REPEL_PAIRS:
                        stop_repel = True
                        break
                    dx = b.x - a.x
                    dy = b.y - a.y
                    min_d = a.r + b.r + REPEL_PAD
                    d2 = dx * dx + dy * dy
                    if d2 < min_d * min_d:
                        d = math.sqrt(d2)
                        pen = min_d - d
                        if d > 1e-4:
                            ux, uy = dx / d, dy / d
                        else:
                            ang = (i * 1.6180339 + j * 0.7548776) * math.pi
                            ux, uy = math.cos(ang), math.sin(ang)
                        b_is_ring = b.role == "ring"
                        if a_is_ring == b_is_ring:
                            cap = MAX_PUSH_FORCE if a_is_ring else MAX_REPEL_FORCE
                            f_rep = min(K_REPEL * pen, cap)
                            a.fx -= ux * f_rep
                            a.fy -= uy * f_rep
                            b.fx += ux * f_rep
                            b.fy += uy * f_rep
                        elif not a_is_ring and b_is_ring:
                            f_ring = min(K_REPEL * ACTIVE_PUSH_ON_RING * pen, MAX_PUSH_FORCE)
                            f_act = min(K_REPEL * RING_PUSH_ON_ACTIVE * pen, MAX_PUSH_FORCE * 0.35)
                            a.fx -= ux * f_act
                            a.fy -= uy * f_act
                            b.fx += ux * f_ring
                            b.fy += uy * f_ring
                        else:
                            f_ring = min(K_REPEL * ACTIVE_PUSH_ON_RING * pen, MAX_PUSH_FORCE)
                            f_act = min(K_REPEL * RING_PUSH_ON_ACTIVE * pen, MAX_PUSH_FORCE * 0.35)
                            a.fx -= ux * f_ring
                            a.fy -= uy * f_ring
                            b.fx += ux * f_act
                            b.fy += uy * f_act

        # 2. Integrate all bodies
        gathering_hosts: set[tuple] = set()
        next_bodies: list[_Body] = []
        kg = K_SPRING * 1.18
        f_max_g = MAX_PULL_FORCE * 1.15
        cg = 2.0 * max(0.86, BASE_ZETA) * math.sqrt(kg)

        for b in bodies:
            role = b.role
            if role == "active":
                dx = b.tx - b.x
                dy = b.ty - b.y
                d = math.hypot(dx, dy)
                if d > 1e-6:
                    kd = K_SPRING * d
                    f_pull = kd / math.hypot(1.0, kd / MAX_PULL_FORCE)
                    b.fx += (dx / d) * f_pull
                    b.fy += (dy / d) * f_pull

                self._apply_wall_cushion(b, b_left, b_right, b_top, b_bot)

                ax = (b.fx - c0 * b.sqrt_mass * b.vx) * b.inv_mass
                ay = (b.fy - c0 * b.sqrt_mass * b.vy) * b.inv_mass
                b.vx += ax * dt
                b.vy += ay * dt
                b.x += b.vx * dt
                b.y += b.vy * dt

                ar = (kr * (b.tr - b.r) - cr * b.sqrt_mass * b.vr) * b.inv_mass
                b.vr += ar * dt
                b.r = max(0.8, b.r + b.vr * dt)

                self._clamp_body_on_screen(b, b_left, b_right, b_top, b_bot)

                a_rate = 1.0 - math.exp(-b.alpha_rate * dt)
                b.alpha += (b.target_alpha - b.alpha) * a_rate
                next_bodies.append(b)

            elif role == "ring":
                b.ring_age += dt
                # Live area-based mass: heavy yield while large, nimble settle as it shrinks
                b.set_mass(b.r)

                ext_mag = math.hypot(b.fx, b.fy)
                if ext_mag > MAX_RING_EXT_FORCE:
                    s_ext = MAX_RING_EXT_FORCE / ext_mag
                    b.fx *= s_ext
                    b.fy *= s_ext

                band_engage = 1.0 - math.exp(-b.ring_age / RING_SPRING_RAMP)
                dx = b.tx - b.x
                dy = b.ty - b.y
                d = math.hypot(dx, dy)
                if d > 1e-6:
                    kd = K_RING_SPRING * band_engage * d
                    f_pull = kd / math.hypot(1.0, kd / MAX_RING_PULL)
                    px = (dx / d) * f_pull
                    py = (dy / d) * f_pull

                    if stage is not None and d > 40.0:
                        icx, icy = stage["cx"], stage["cy"]
                        phi_cur = math.atan2(b.y - icy, b.x - icx)
                        phi_dst = math.atan2(b.ty - icy, b.tx - icx)
                        d_phi = _wrap_pi(phi_dst - phi_cur)
                        abs_phi = abs(d_phi)
                        if abs_phi > 0.45:
                            sgn = 1.0 if d_phi >= 0.0 else -1.0
                            txu = -math.sin(phi_cur) * sgn
                            tyu = math.cos(phi_cur) * sgn
                            steer = (
                                RING_TANGENT_STEER
                                * _clamp((abs_phi - 0.45) / 1.4, 0.0, 1.0)
                                * _clamp((d - 40.0) / 80.0, 0.0, 1.0)
                            )
                            px = px * (1.0 - steer * 0.45) + txu * f_pull * steer
                            py = py * (1.0 - steer * 0.45) + tyu * f_pull * steer

                    b.fx += px
                    b.fy += py

                # Soft outward pressure inside inner ellipse (identically 0 in band)
                if stage is not None:
                    icx, icy = stage["cx"], stage["cy"]
                    m_rx = stage["inner_rx"] + RING_MOAT_GAP + b.r
                    m_ry = stage["inner_ry"] + RING_MOAT_GAP + b.r
                    ex = (b.x - icx) / m_rx
                    ey = (b.y - icy) / m_ry
                    eu = math.hypot(ex, ey)
                    if eu < 1.0:
                        if eu > 1e-4:
                            ox_u, oy_u = ex / eu, ey / eu
                        else:
                            ang = math.atan2(b.ty - icy, b.tx - icx)
                            ox_u, oy_u = math.cos(ang), math.sin(ang)
                        pen_px = (1.0 - eu) * min(m_rx, m_ry)
                        f_moat = min(K_MOAT_PUSH * pen_px, MAX_MOAT_FORCE)
                        b.fx += ox_u * f_moat
                        b.fy += oy_u * f_moat

                self._apply_wall_cushion(b, b_left, b_right, b_top, b_bot)

                ax = (b.fx - c_ring * b.sqrt_mass * b.vx) * b.inv_mass
                ay = (b.fy - c_ring * b.sqrt_mass * b.vy) * b.inv_mass
                a_mag = math.hypot(ax, ay)
                if a_mag > 1e-4:
                    a_scale = 1.0 / math.hypot(1.0, a_mag / MAX_RING_NET_ACCEL)
                    ax *= a_scale
                    ay *= a_scale
                b.vx += ax * dt
                b.vy += ay * dt
                b.x += b.vx * dt
                b.y += b.vy * dt

                ar = (kr_ring * (b.tr - b.r) - cr_ring * b.sqrt_mass * b.vr) * b.inv_mass
                b.vr += ar * dt
                b.r = max(0.8, b.r + b.vr * dt)

                self._clamp_body_on_screen(b, b_left, b_right, b_top, b_bot)

                a_rate = 1.0 - math.exp(-b.alpha_rate * dt)
                b.alpha += (b.target_alpha - b.alpha) * a_rate
                next_bodies.append(b)

            else:  # "gathering"
                b.gather_age += dt
                host = host_by_key.get(b.gather_target_key) if b.gather_target_key is not None else None
                if host is not None:
                    b.tx = host.x + b.gather_ux * host.r
                    b.ty = host.y + b.gather_uy * host.r
                    b.tr = max(0.8, b.gather_ur * host.r)

                dx = b.tx - b.x
                dy = b.ty - b.y
                d = math.hypot(dx, dy)
                if d > 1e-6:
                    kd = kg * d
                    f_pull = kd / math.hypot(1.0, kd / f_max_g)
                    b.fx += (dx / d) * f_pull
                    b.fy += (dy / d) * f_pull

                ax = (b.fx - cg * b.sqrt_mass * b.vx) * b.inv_mass
                ay = (b.fy - cg * b.sqrt_mass * b.vy) * b.inv_mass
                b.vx += ax * dt
                b.vy += ay * dt
                b.x += b.vx * dt
                b.y += b.vy * dt

                ar = (kr * 1.2 * (b.tr - b.r) - cr * b.sqrt_mass * b.vr) * b.inv_mass
                b.vr += ar * dt
                b.r = max(0.5, b.r + b.vr * dt)

                self._clamp_body_on_screen(b, b_left, b_right, b_top, b_bot)

                host_near = host is None or (
                    math.hypot(host.tx - host.x, host.ty - host.y) < (30.0 if host.role == "ring" else 18.0)
                    and abs(host.tr - host.r) < (22.0 if host.role == "ring" else 16.0)
                )
                close_slot = (
                    d < max(6.0, b.tr * 0.65)
                    and abs(b.tr - b.r) < max(4.0, b.tr * 0.55)
                )
                if b.gather_fade or (host_near and close_slot) or b.gather_age > 0.78:
                    fade_rate = 10.5 if b.gather_fade else 18.0
                    b.alpha += (0.0 - b.alpha) * (1.0 - math.exp(-fade_rate * dt))

                if b.alpha > 0.015 and (host is not None or b.r > 0.65):
                    next_bodies.append(b)
                    if host is not None:
                        gathering_hosts.add(host.key)

        self._bodies = next_bodies

        for b in repel:
            if b.coalescing and b.key not in gathering_hosts:
                b.coalescing = False

        # 3. Integrate dissolving / coalescing membrane shells
        ks = K_SPRING * 1.05
        cs = 2.0 * max(0.86, BASE_ZETA) * math.sqrt(ks)
        next_shells: list[_Shell] = []
        for s in shells:
            s.age += dt
            if s.mode == "coalescing" and s.target_body_key is not None:
                host = host_by_key.get(s.target_body_key)
                if host is not None:
                    s.tx, s.ty = host.x, host.y
                    s.trx, s.try_ = host.r, host.r

            s.vx += (ks * (s.tx - s.x) - cs * s.vx) * dt
            s.vy += (ks * (s.ty - s.y) - cs * s.vy) * dt
            s.x += s.vx * dt
            s.y += s.vy * dt

            s.vrx += (ks * (s.trx - s.rx) - cs * s.vrx) * dt
            s.vry += (ks * (s.try_ - s.ry) - cs * s.vry) * dt
            s.rx = max(1.5, s.rx + s.vrx * dt)
            s.ry = max(1.5, s.ry + s.vry * dt)

            if s.mode == "dissolving":
                s.fill_alpha *= math.exp(-9.5 * dt)
                s.rim_alpha *= math.exp(-5.4 * dt)
                if s.rim_alpha > 0.008 or s.fill_alpha > 0.004:
                    next_shells.append(s)
            else:
                host = host_by_key.get(s.target_body_key) if s.target_body_key is not None else None
                pos_err = math.hypot(s.tx - s.x, s.ty - s.y)
                rad_err = max(abs(s.trx - s.rx), abs(s.try_ - s.ry))
                if host is None or not host.coalescing or (pos_err < 4.5 and rad_err < 4.5 and s.age > 0.14):
                    out_decay = math.exp(-20.0 * dt)
                    s.rim_alpha *= out_decay
                    s.fill_alpha *= out_decay
                else:
                    in_rate = 1.0 - math.exp(-8.5 * dt)
                    s.rim_alpha += (s.target_rim_alpha - s.rim_alpha) * in_rate
                    s.fill_alpha += (s.target_fill_alpha - s.fill_alpha) * in_rate
                if s.rim_alpha > 0.008 or s.fill_alpha > 0.004 or s.age < 0.12:
                    next_shells.append(s)
        self._shells = next_shells

    def _is_sim_settled(self) -> bool:
        if self._shells or self._nav_pending is not None:
            return False
        for b in self._bodies:
            if b.role != "active" and b.role != "ring":
                return False
            if b.coalescing:
                return False
            if math.hypot(b.tx - b.x, b.ty - b.y) > SLEEP_POS_ERR:
                return False
            if math.hypot(b.vx, b.vy) > SLEEP_VEL:
                return False
            if abs(b.tr - b.r) > SLEEP_R_ERR:
                return False
            if abs(b.vr) > SLEEP_VR:
                return False
            if abs(b.target_alpha - b.alpha) > SLEEP_ALPHA_ERR:
                return False
        return True

    def _settle_to_sleep(self) -> None:
        for b in self._bodies:
            b.x = b.tx
            b.y = b.ty
            b.r = b.tr
            b.vx = 0.0
            b.vy = 0.0
            b.vr = 0.0
            b.alpha = b.target_alpha
            b.coalescing = False
        self._nav_animating = False
        self._sim_accum = 0.0

    def _sync_bodies_to_clouds(self) -> None:
        """Project live screen-space bodies onto Cloud world coordinates & lists."""
        s, ox, oy = self._fit_all()
        inv_s = 1.0 / max(s, 1e-9)
        rings: list[Cloud] = []
        gatherings: list[Cloud] = []
        for b in self._bodies:
            c = b.cloud
            base_r = getattr(c, "_base_r", c.r)
            if base_r <= 0.0:
                base_r = c.r or 1.0
                c._base_r = base_r
            c.x = (b.x - ox) * inv_s
            c.y = (b.y - oy) * inv_s
            c.r = b.r * inv_s
            c._rad_scale = c.r / max(base_r, 1e-6)
            c._body_alpha = b.alpha
            c._coalescing = b.coalescing
            if b.role == "ring":
                rings.append(c)
            elif b.role == "gathering":
                gatherings.append(c)
        self._ring_clouds = rings
        self._gathering_clouds = gatherings

    def _sync_ring_world_coords(self) -> None:
        """Keep settled ring clouds locked to their screen targets when fit_all shifts."""
        if not self._ring_clouds or not self._bodies:
            return
        s, ox, oy = self._fit_all()
        inv_s = 1.0 / max(s, 1e-9)
        for b in self._bodies:
            if b.role != "ring":
                continue
            c = b.cloud
            base_r = getattr(c, "_base_r", c.r) or 1.0
            c.x = (b.x - ox) * inv_s
            c.y = (b.y - oy) * inv_s
            c.r = b.r * inv_s
            c._rad_scale = c.r / max(base_r, 1e-6)

    def _refresh_body_targets(self) -> None:
        """Update active body targets smoothly when a cell delivery grows cloud bounds."""
        if not self._bodies or self._nav_pending is not None:
            return
        s, ox, oy = self._fit_all()
        by_cloud = {id(b.cloud): b for b in self._bodies if b.role == "active"}
        changed = False
        for c in self.clouds:
            b = by_cloud.get(id(c))
            if b is None:
                continue
            br = getattr(c, "_base_r", c.r)
            tx = ox + c.hx * s
            ty = oy + c.hy * s
            tr = max(2.5, br * s)
            if abs(b.tx - tx) > 0.25 or abs(b.ty - ty) > 0.25 or abs(b.tr - tr) > 0.25:
                b.tx, b.ty, b.tr = tx, ty, tr
                b.set_mass(tr)
                changed = True
        if changed:
            self._nav_animating = True

    def _relayout_for_resize(self) -> None:
        """Recompute inner stage and loose ring targets smoothly on viewport resize."""
        if self._nav_pending is not None:
            return
        has_ring = bool(self._ring_clouds)
        if has_ring:
            self._active_stage = self._current_stage(True)
        else:
            self._active_stage = None
        if not self._bodies:
            return
        s, ox, oy = self._fit_all()
        active_by_cloud = {id(b.cloud): b for b in self._bodies if b.role == "active"}
        ring_by_key = {b.key: b for b in self._bodies if b.role == "ring"}
        any_changed = False
        for c in self.clouds:
            b = active_by_cloud.get(id(c))
            if b is not None:
                br = getattr(c, "_base_r", c.r)
                b.tx = ox + c.hx * s
                b.ty = oy + c.hy * s
                b.tr = max(2.5, br * s)
                b.set_mass(b.tr)
                any_changed = True
        if has_ring and self._nav_stack:
            parent_lvl = self._nav_stack[-1]
            parent_id = parent_lvl["folder_id"]
            # Re-fit parent clouds to current viewport to preserve natural angular reference
            parent_has_ring = len(self._nav_stack) > 1
            p_stage = self._current_stage(parent_has_ring)
            p_clouds = parent_lvl["clouds"]
            if parent_has_ring:
                ps, pox, poy = fit_clouds_in_ellipse(p_clouds, p_stage)
            else:
                ps, pox, poy = fit_clouds(p_clouds, self.width(), self.height(),
                                          self.MARGIN, self.HEAD, self.FOOT, self.LABEL)
            p_coords = {
                _body_key(pc, parent_id): (pox + pc.hx * ps, poy + pc.hy * ps, max(2.5, getattr(pc, "_base_r", pc.r) * ps))
                for pc in p_clouds
            }
            parent_lvl["coords"] = p_coords
            clicked_key = ("id", self.folder_id) if self.folder_id is not None else None
            c_ref = p_coords.get(clicked_key) if clicked_key is not None else None
            ref_x, ref_y = (c_ref[0], c_ref[1]) if c_ref is not None else (self._active_stage["cx"], self._active_stage["cy"])
            ring_clouds = [b.cloud for b in ring_by_key.values()]
            specs = self._sibling_specs(ring_clouds, parent_id, p_coords)
            rt = compute_ring_targets(specs, ref_x, ref_y, self._active_stage)
            for key, (rx, ry, rr, _phi) in rt.items():
                b = ring_by_key.get(key)
                if b is not None:
                    b.tx, b.ty, b.tr = rx, ry, rr
                    any_changed = True
        if any_changed:
            self._nav_animating = True

    def _step_nav_physics(self, dt: float) -> bool:
        if not self._nav_animating and not self._shells:
            return False
        frame_dt = min(MAX_FRAME_DT, max(0.0, dt))
        self._sim_accum += frame_dt
        steps = 0
        while self._sim_accum >= FIXED_DT and steps < MAX_SUBSTEPS:
            self._step_physics_substep(FIXED_DT)
            self._sim_accum -= FIXED_DT
            steps += 1
        if steps == MAX_SUBSTEPS and self._sim_accum > FIXED_DT:
            self._sim_accum = 0.0
        if self._is_sim_settled():
            self._settle_to_sleep()
            self._sync_bodies_to_clouds()
            # Ensure settled active clouds sit at exact home world coords with rad_scale 1
            for c in self.clouds:
                c.x, c.y = c.hx, c.hy
                c.r = getattr(c, "_base_r", c.r)
                c._rad_scale = 1.0
                c._body_alpha = 1.0
                c._coalescing = False
            self._cloud_rest_sig = None
            return False
        self._sync_bodies_to_clouds()
        return True

    # -- main physics entry -----------------------------------------------------

    def _physics(self) -> bool:
        now = time.monotonic()
        dt = min(MAX_FRAME_DT, max(0.0, now - self.sim_t))
        self.sim_t = now
        if self.panel is not None:
            return False                 # the pinned pair and its menu stay where they are
        if getattr(self, "_nav_animating", False) or getattr(self, "_shells", None):
            return self._step_nav_physics(dt)
        self._sync_ring_world_coords()
        moving = self._cloud_physics(min(1.0 / 30.0, dt))
        if self._group_physics(min(1.0 / 30.0, dt)):
            moving = True
        if self.focus is not None and self.focus[0] < len(self.clouds):
            self.sim.add(self.focus[0])
        for ci in list(self.sim):
            if ci >= len(self.clouds) or not self._step_cloud(ci, min(1.0 / 30.0, dt)):
                self.sim.discard(ci)
            else:
                moving = True
        return moving

    def _cloud_omega(self, c: Cloud) -> float:
        omega = getattr(c, "_omega", None)
        if omega is None:
            h = crc32((c.path or c.name).encode("utf-8", "surrogatepass")) & 0xFFFF
            omega = self.HOVER_OMEGA * (0.88 + 0.24 * (h / 65535.0))
            c._omega = omega
        return omega

    def _cloud_physics(self, dt: float) -> bool:
        """Folders at rest: organic hover push, radius ease on growth, and membrane separation."""
        cl = self.clouds
        if not cl or dt <= 0:
            return False
        rad_moving = False
        s_all = max(self._fit_all()[0], 1e-6)
        r_eps = 0.05 / s_all
        for c in cl:
            tr = getattr(c, "_target_r", None)
            if tr is None:
                continue
            vr = getattr(c, "_vr", 0.0)
            c.r, vr = damp_spring(c.r, vr, tr, self.REST_CAM_OMEGA, dt)
            if abs(c.r - tr) > r_eps or abs(vr) > r_eps:
                c._vr = vr
                c._base_r = c.r
                rad_moving = True
            else:
                c.r = tr
                c._base_r = tr
                c._vr = 0.0
                del c._target_r
        hc_idx = self.hover_cloud if 0 <= self.hover_cloud < len(cl) else -1
        if (not rad_moving and not any(c.vx or c.vy for c in cl)
                and (hc_idx, id(cl), tuple((c.x, c.y, c.hx, c.hy, c.r) for c in cl))
                == getattr(self, "_cloud_rest_sig", None)):
            return False
        hc = cl[hc_idx] if hc_idx >= 0 else None
        s = s_all
        hvr = (hc.pack if getattr(hc, "empty", False) else hc.r) if hc is not None else 0.0
        txs: list[float] = []
        tys: list[float] = []
        rs: list[float] = []
        sxs: list[float] = []
        sys_: list[float] = []
        for c in cl:
            vr = c.pack if getattr(c, "empty", False) else c.r
            tx, ty = c.hx, c.hy
            if hc is not None and c is not hc:
                dx, dy = c.hx - hc.hx, c.hy - hc.hy
                dist = math.hypot(dx, dy)
                if dist > 1e-9:
                    need = self.HOVER_GAP_PX / s + hvr + vr - dist
                    rim_gap = max(0.0, dist - hvr - vr)
                    sigma = max(hvr * 1.5, 40.0 / s)
                    soft = (self.HOVER_GAP_PX * 0.45 / s) * math.exp(-0.5 * (rim_gap / sigma) ** 2)
                    push = max(need, soft) if need > 0 else soft
                    if push > 1e-6:
                        tx = c.hx + dx / dist * push
                        ty = c.hy + dy / dist * push
            txs.append(tx)
            tys.append(ty)
            rs.append(vr)
            sxs.append(c.sx)
            sys_.append(c.sy)
        _separate_targets(txs, tys, rs, sxs, sys_, hc_idx, 0.5 / s, dt)
        moving = False
        eps = 0.05 / s
        for i, c in enumerate(cl):
            c.sx, c.sy = sxs[i], sys_[i]
            gx, gy = txs[i] + c.sx, tys[i] + c.sy
            omega = self._cloud_omega(c)
            c.x, c.vx = damp_spring(c.x, c.vx, gx, omega, dt)
            c.y, c.vy = damp_spring(c.y, c.vy, gy, omega, dt)
            if abs(c.x - gx) > eps or abs(c.y - gy) > eps or abs(c.vx) > eps or abs(c.vy) > eps:
                moving = True
            else:
                c.x, c.y, c.vx, c.vy = gx, gy, 0.0, 0.0
        if not moving and not rad_moving:
            self._cloud_rest_sig = (hc_idx, id(cl), tuple((c.x, c.y, c.hx, c.hy, c.r) for c in cl))
        else:
            self._cloud_rest_sig = None
        return moving or rad_moving

    def _group_physics(self, dt: float) -> bool:
        """Sibling subfolder bubbles inside a cloud spring apart gently if overlapping."""
        if dt <= 0:
            return False
        s = max(self._fit()[0], 1e-6)
        gap = 0.5 / s
        eps = 0.05 / s
        moving = False
        hg = self.hover_group
        for ci, c in enumerate(self.clouds):
            groups = c.groups
            if len(groups) < 2:
                continue
            anchor = hg[1] if hg is not None and hg[0] == ci and 0 <= hg[1] < len(groups) else -1
            if getattr(c, "_groups_rest", False) and not any(
                g.px or g.py or g.vx or g.vy or g.sx or g.sy for g in groups
            ):
                continue
            xs = [g.x for g in groups]
            ys = [g.y for g in groups]
            rs = [g.r for g in groups]
            sxs = [g.sx for g in groups]
            sys_ = [g.sy for g in groups]
            _separate_targets(xs, ys, rs, sxs, sys_, anchor, gap, dt)
            cloud_moved = False
            for i, g in enumerate(groups):
                g.sx, g.sy = sxs[i], sys_[i]
                omega = self.HOVER_OMEGA * (0.88 + 0.24 * ((i * 37) % 100) / 99.0)
                g.px, g.vx = damp_spring(g.px, g.vx, g.sx, omega, dt)
                g.py, g.vy = damp_spring(g.py, g.vy, g.sy, omega, dt)
                if abs(g.px - g.sx) > eps or abs(g.py - g.sy) > eps or abs(g.vx) > eps or abs(g.vy) > eps:
                    moving = True
                    cloud_moved = True
                else:
                    g.px, g.py, g.vx, g.vy = g.sx, g.sy, 0.0, 0.0
            c._groups_rest = not cloud_moved
            if cloud_moved:
                c._groups_gen = getattr(c, "_groups_gen", 0) + 1
                self.gpu_hot.add(ci)
        return moving

    def _step_cloud(self, ci: int, dt: float) -> bool:
        """Organic critically damped hover push and scale-up for one cloud's cells."""
        c = self.clouds[ci]
        if dt <= 0:
            return False
        fd = (c.dots[self.focus[1]]
              if self.focus is not None and self.focus[0] == ci and self.focus[1] < len(c.dots)
              else None)
        R = max(getattr(c, "_base_r", c.r), 1e-6)
        groups = c.groups
        sigma = max(fd.r * 2.2, R * 0.14) if fd is not None else 1.0
        amp_max = min(max(fd.r * 0.55, R * 0.045), R * 0.22) if fd is not None else 0.0
        inv_2s2 = -0.5 / (sigma * sigma)
        moving = fd is not None
        eps = R * 0.0004
        cutoff2 = (4.5 * sigma) ** 2
        live = False
        for d in c.dots:
            if d.gone:
                continue
            live = True
            if d.dust:
                continue
            tx = ty = 0.0
            if fd is not None and d is not fd:
                dx, dy = d.x - fd.x, d.y - fd.y
                d2 = dx * dx + dy * dy
                if 1e-18 < d2 < cutoff2:
                    w = math.exp(d2 * inv_2s2)
                    if w > 1e-4:
                        dist = math.sqrt(d2)
                        push = amp_max * w
                        tx, ty = dx / dist * push, dy / dist * push
            tscale = self.CELL_HOVER_SCALE if d is fd else 1.0
            if (tx == 0.0 and ty == 0.0 and tscale == 1.0
                    and d.px == 0.0 and d.py == 0.0 and d.vx == 0.0 and d.vy == 0.0
                    and d.hscale == 1.0 and d.hscale_v == 0.0):
                continue
            omega = self.CELL_OMEGA * (0.86 + 0.28 * (0.5 + 0.5 * math.sin(d.phase)))
            d.px, d.vx = damp_spring(d.px, d.vx, tx, omega, dt)
            d.py, d.vy = damp_spring(d.py, d.vy, ty, omega, dt)
            d.hscale, d.hscale_v = damp_spring(d.hscale, d.hscale_v, tscale, omega, dt)
            if 0 <= d.g < len(groups):
                g = groups[d.g]
                gx, gy, lim = g.x, g.y, g.r
            else:
                gx, gy, lim = 0.0, 0.0, R
            rx, ry = d.x + d.px - gx, d.y + d.py - gy
            rdist = math.hypot(rx, ry)
            if rdist + d.r > lim and rdist > 0:
                k = max(lim - d.r, 0.0) / rdist
                d.px, d.py = gx + rx * k - d.x, gy + ry * k - d.y
            if (abs(d.px - tx) > eps or abs(d.py - ty) > eps
                    or abs(d.vx) > eps or abs(d.vy) > eps
                    or abs(d.hscale - tscale) > 1e-4 or abs(d.hscale_v) > 1e-4):
                moving = True
        if not live:
            return False
        if not moving:
            for d in c.dots:
                if d.gone:
                    continue
                d.px = d.py = d.vx = d.vy = 0.0
                d.hscale, d.hscale_v = 1.0, 0.0
        return moving

    # -- navigation transitions (push aside + loose organic ring) ---------------

    def navigate(self, target: int | None, push: bool = True) -> None:
        """Navigate to ``target`` with continuous push-aside + loose-ring physics.

        Interruptible at any moment: mid-flight clicks/go-out reclaim live bodies
        by identity, preserving exact screen position and velocity with zero snaps.
        Scene data loads asynchronously on the loader thread so the UI never blocks.
        """
        if target is None or self._loader_dead:
            return
        pending = getattr(self, "_nav_pending", None)
        if pending is not None and pending["target"] == target:
            return
        if target == self.folder_id:
            if pending is not None:
                # Mid-flight cancel back to the folder we haven't left yet
                self._scene_seq = 0
                self._unwind_failed_nav(restore_history=False)
            return

        # Drop search/link landing cameras and pulses on navigation
        pulse = self.__dict__.get("search_pulse")
        self.__dict__["search_fly"] = self.__dict__["search_cam"] = self.__dict__["search_pulse"] = None
        if pulse is not None:
            self.glow.pop(pulse[2], None)
        lpulse = self.__dict__.get("link_pulse")
        self.__dict__["link_fly"] = self.__dict__["link_cam"] = self.__dict__["link_pulse"] = None
        if lpulse is not None:
            self.glow.pop(lpulse[2], None)

        if push:
            self._nav_hist_saved = (list(self.back_stack), list(self.fwd_stack))
            self.back_stack.append(self.folder_id)
            self.fwd_stack.clear()

        # 1. Ring sibling click: switch in place without leaving the band
        ring_hit = next((rc for rc in self._ring_clouds if rc.id == target), None)
        if ring_hit is not None and self._nav_stack:
            self._start_ring_switch(ring_hit, target)
            return

        # 2. Active cloud or subfolder bubble click: go in
        for c in self.clouds:
            if c.id == target:
                self._start_zoom_in(c, None, target)
                return
            for g in c.groups:
                if g.id == target:
                    self._start_zoom_in(c, g, target)
                    return

        # 3. One step out to immediate parent
        if target == self.parent_id and self._nav_stack:
            self._start_zoom_out(target)
            return

        # 4. Multi-step breadcrumb jump or cross-tree jump (search, type bar, history)
        self._start_jump(target)

    def _start_zoom_in(self, clicked: Cloud, group, target: int) -> None:
        """Start push-aside + loose ring immediately on click; child data streams in from loader."""
        s, ox, oy = self._fit_all()
        live = self._live_body_map()
        prev_clouds = list(self.clouds)
        prev_ring = list(self._ring_clouds)
        prev_stack_len = len(self._nav_stack)
        prev_stage = self._active_stage
        prev_level = self._snapshot_level(self.folder_id, prev_clouds, s, ox, oy)
        if self.folder_id is not None:
            self._level_cache[self.folder_id] = prev_level

        stage = self._current_stage(True)
        self._active_stage = stage

        if group is None:
            # Direct child cloud clicked
            cx, cy, cr, cvx, cvy, cvr, calpha = self._cloud_screen_state(clicked, self.folder_id, s, ox, oy, live)
            siblings = [c for c in prev_clouds if c is not clicked]
            sib_owner = self.folder_id
            sib_coords = prev_level["coords"]
            shell_path = clicked.path
            shell_color = clicked.tint
            shell_wr = getattr(clicked, "_base_r", clicked.r)
            seed_from = clicked
            self._nav_stack.append({
                "folder_id": self.folder_id,
                "clouds": prev_clouds,
                "coords": sib_coords,
                "clicked_id": target,
                "click_pt": (cx, cy),
            })
        else:
            # Subfolder bubble (2 levels down) clicked directly inside `clicked`
            px, py, pr, pvx, pvy, pvr, palpha = self._cloud_screen_state(clicked, self.folder_id, s, ox, oy, live)
            base_r = getattr(clicked, "_base_r", clicked.r) or 1.0
            scale_in = pr / base_r
            cx = px + (group.x + group.px) * scale_in
            cy = py + (group.y + group.py) * scale_in
            cr = max(2.0, group.r * scale_in)
            cvx, cvy, cvr, calpha = pvx, pvy, pvr * (group.r / base_r), palpha
            # Wrap `clicked`'s other subfolder bubbles as siblings of `group`
            siblings = []
            sib_coords = {}
            group_clouds = []
            for og in clicked.groups:
                gc = Cloud(
                    og.id, og.name, og.path, og.bytes, og.files, 0, "dir",
                    x=og.x, y=og.y, r=og.r, hx=og.x, hy=og.y, pack=og.r,
                    tint=og.tint, label_ext=og.label_ext, label_cat=og.label_cat,
                    label_purity=og.label_purity, label_color=og.label_color,
                    extension_bytes=dict(og.extension_bytes),
                )
                gc._base_r = og.r
                gc._rad_scale = 1.0
                gx = px + (og.x + og.px) * scale_in
                gy = py + (og.y + og.py) * scale_in
                gr = max(2.0, og.r * scale_in)
                group_clouds.append(gc)
                sib_coords[_body_key(gc, clicked.id)] = (gx, gy, gr)
                if og is not group:
                    siblings.append(gc)
            sib_owner = clicked.id
            shell_path = group.path
            shell_color = group.tint or clicked.tint
            shell_wr = group.r
            seed_from = None
            self._nav_stack.append({
                "folder_id": self.folder_id,
                "clouds": prev_clouds,
                "coords": prev_level["coords"],
                "clicked_id": clicked.id,
                "click_pt": (px, py),
            })
            self._nav_stack.append({
                "folder_id": clicked.id,
                "clouds": group_clouds,
                "coords": sib_coords,
                "clicked_id": target,
                "click_pt": (cx, cy),
            })

        specs = self._sibling_specs(siblings, sib_owner, sib_coords)
        ring_targets = compute_ring_targets(specs, cx, cy, stage)

        next_bodies: list[_Body] = []
        assigned: set[tuple] = set()
        # Retire previous ancestor-level ring items gently in place (stay on-screen)
        for b in self._bodies:
            if b.role == "ring" or b.role == "gathering":
                if b.key in ring_targets:
                    continue
                b.role = "gathering"
                b.gather_target_key = None
                b.gather_fade = True
                b.gather_age = 0.0
                b.tx, b.ty, b.tr = b.x, b.y, 0.6
                next_bodies.append(b)

        # Promote siblings to ring bodies with their live screen position & velocity
        for sc in siblings:
            key = _body_key(sc, sib_owner)
            rt = ring_targets.get(key)
            if rt is None:
                continue
            rtx, rty, rtr, _phi = rt
            existing = live.get(key)
            if existing is not None:
                if not self._nav_animating and existing.role == "active":
                    existing.x = ox + sc.x * s
                    existing.y = oy + sc.y * s
                    existing.r = max(0.8, sc.r * s)
                    existing.vx = sc.vx * s
                    existing.vy = sc.vy * s
                    existing.vr = 0.0
                existing.cloud = sc
                existing.role = "ring"
                existing.tx, existing.ty, existing.tr = rtx, rty, rtr
                existing.target_alpha = 1.0
                existing.alpha_rate = 8.5
                existing.ring_age = 0.0
                existing.coalescing = False
                existing.gather_target_key = None
                existing.gather_fade = False
                existing.set_mass(existing.r)
                next_bodies.append(existing)
            else:
                sx, sy, sr = sib_coords.get(key, (rtx, rty, rtr))
                body = _Body(key, sc, "ring", sx, sy, sr, 1.0, rtx, rty, rtr, 1.0)
                body.alpha_rate = 8.5
                body.ring_age = 0.0
                body.set_mass(sr)
                next_bodies.append(body)
            assigned.add(key)

        # Dissolve ONLY the opened bubble's membrane
        self._spawn_dissolving_shell(
            target, shell_path, shell_color, shell_wr,
            cx, cy, cr, cvx, cvy, calpha, stage,
        )

        # Hold the clicked bubble's interior preview (without its outer membrane) while SQL runs
        clicked._hide_membrane = True
        self.clouds = [clicked]
        self.links = []
        self.hover_link = -1
        self._bodies = next_bodies
        self._nav_animating = True
        self.sim_t = time.monotonic()
        self.hover_cloud = -1
        self.hover_ring = -1
        self.hover_dot = None
        self.hover_group = None

        self._nav_pending = {
            "kind": "in",
            "target": target,
            "clicked": clicked,
            "group": group,
            "click_state": (cx, cy, cr, cvx, cvy, cvr, calpha),
            "stage": stage,
            "hold_fit": (s, ox, oy),
            "rollback": {
                "clouds": prev_clouds,
                "ring_clouds": prev_ring,
                "stack_len": prev_stack_len,
                "stage": prev_stage,
                "coords": prev_level["coords"],
                "clicked": clicked,
            },
        }
        self._sync_bodies_to_clouds()
        self._request_scene(target, seed_from=seed_from)

    def _start_ring_switch(self, clicked_ring: Cloud, target: int) -> None:
        """Click a sibling in the loose band: switch in place without leaving the band."""
        s, ox, oy = self._fit_all()
        live = self._live_body_map()
        prev_clouds = list(self.clouds)
        prev_ring = list(self._ring_clouds)
        prev_stage = self._active_stage
        leaving_id = self.folder_id
        parent_lvl = self._nav_stack[-1]
        parent_id = parent_lvl["folder_id"]
        prev_clicked_id = parent_lvl.get("clicked_id")

        cx, cy, cr, cvx, cvy, cvr, calpha = self._cloud_screen_state(clicked_ring, parent_id, s, ox, oy, live)
        stage = self._current_stage(True)
        self._active_stage = stage

        p_coords = parent_lvl["coords"]
        c_ref = p_coords.get(_body_key(clicked_ring, parent_id))
        ref_x, ref_y = (c_ref[0], c_ref[1]) if c_ref is not None else (cx, cy)

        siblings = [pc for pc in parent_lvl["clouds"] if pc.id != target]
        specs = self._sibling_specs(siblings, parent_id, p_coords)
        ring_targets = compute_ring_targets(specs, ref_x, ref_y, stage)

        meta = self._gather_active_meta(leaving_id)
        next_bodies: list[_Body] = []

        # 1. Restore previously opened folder (`leaving`) as a ring bubble pushed out of center
        leaving_cloud = next((pc for pc in parent_lvl["clouds"] if pc.id == leaving_id), None)
        leaving_key = ("id", leaving_id) if leaving_id is not None else None
        leaving_rt = ring_targets.get(leaving_key) if leaving_key is not None else None
        leaving_body: _Body | None = None
        if leaving_cloud is not None and leaving_rt is not None:
            ltx, lty, ltr, _ = leaving_rt
            start_r = _clamp(
                (meta["shell_rx"] + meta["shell_ry"]) * 0.5,
                ltr * 1.1,
                min(self.width(), self.height()) * 0.34,
            )
            leaving_body = _Body(
                leaving_key, leaving_cloud, "ring",
                meta["shell_x"], meta["shell_y"], start_r, 1.0,
                ltx, lty, ltr, 1.0,
            )
            leaving_body.vx = meta["shell_vx"]
            leaving_body.vy = meta["shell_vy"]
            leaving_body.alpha_rate = 9.0
            leaving_body.ring_age = 0.04
            leaving_body.coalescing = bool(meta["active_bodies"])
            next_bodies.append(leaving_body)

            coal = _Shell(
                leaving_id, leaving_cloud.path, leaving_cloud.tint,
                getattr(leaving_cloud, "_base_r", leaving_cloud.r), "coalescing",
                meta["shell_x"], meta["shell_y"], meta["shell_rx"], meta["shell_ry"],
                meta["shell_vx"], meta["shell_vy"],
                ltx, lty, ltr, ltr,
                meta["shell_rim"], meta["shell_fill"],
            )
            coal.target_body_key = leaving_key
            self._shells.append(coal)

        # 2. Previous active contents coalesce into leaving_body as it glides to the ring
        lbx = leaving_rt[0] if leaving_rt is not None else stage["cx"]
        lby = leaving_rt[1] if leaving_rt is not None else stage["cy"]
        lbr = leaving_rt[2] if leaving_rt is not None else 24.0
        for idx, ab in enumerate(meta["active_bodies"]):
            pv = self._bubble_of(leaving_cloud, ab.cloud) if leaving_cloud is not None else None
            if pv is not None and leaving_cloud is not None:
                br_l = max(getattr(leaving_cloud, "_base_r", leaving_cloud.r), 1e-6)
                ux, uy, ur = pv[0] / br_l, pv[1] / br_l, pv[2] / br_l
            else:
                ang = idx * 2.399963229728653
                frac = 0.25 + 0.50 * math.sqrt((idx + 1) / (len(meta["active_bodies"]) + 1))
                ux, uy, ur = math.cos(ang) * frac, math.sin(ang) * frac, 0.14
            ab.role = "gathering"
            ab.gather_target_key = leaving_key if leaving_body is not None else None
            ab.gather_ux, ab.gather_uy, ab.gather_ur = ux, uy, ur
            ab.gather_fade = leaving_body is None
            ab.gather_age = 0.0
            ab.tx = lbx + ux * lbr
            ab.ty = lby + uy * lbr
            ab.tr = max(0.8, ur * lbr)
            next_bodies.append(ab)

        # 3. Other siblings in the ring reorganize smoothly around newly clicked sibling
        for sc in siblings:
            key = _body_key(sc, parent_id)
            if key == leaving_key:
                continue
            rt = ring_targets.get(key)
            if rt is None:
                continue
            rtx, rty, rtr, _ = rt
            existing = live.get(key)
            if existing is not None:
                if not self._nav_animating and existing.role == "active":
                    existing.x = ox + sc.x * s
                    existing.y = oy + sc.y * s
                    existing.r = max(0.8, sc.r * s)
                    existing.vx = sc.vx * s
                    existing.vy = sc.vy * s
                    existing.vr = 0.0
                existing.cloud = sc
                existing.role = "ring"
                existing.tx, existing.ty, existing.tr = rtx, rty, rtr
                existing.target_alpha = 1.0
                existing.alpha_rate = 8.0
                existing.ring_age = 0.14
                existing.coalescing = False
                existing.gather_target_key = None
                existing.gather_fade = False
                next_bodies.append(existing)
            else:
                ent = _Body(key, sc, "ring", rtx, rty, max(1.5, rtr * 0.35), 0.0, rtx, rty, rtr, 1.0)
                ent.ring_age = 0.25
                ent.alpha_rate = 9.0
                next_bodies.append(ent)

        # 4. Clicked ring bubble dissolves and awaits its loaded child contents
        self._spawn_dissolving_shell(
            target, clicked_ring.path, clicked_ring.tint,
            getattr(clicked_ring, "_base_r", clicked_ring.r),
            cx, cy, cr, cvx, cvy, calpha, stage,
        )
        parent_lvl["clicked_id"] = target
        parent_lvl["click_pt"] = (cx, cy)

        self.clouds = []
        self.links = []
        self.hover_link = -1
        self._bodies = next_bodies
        self._nav_animating = True
        self.sim_t = time.monotonic()
        self.hover_cloud = -1
        self.hover_ring = -1
        self.hover_dot = None
        self.hover_group = None

        self._nav_pending = {
            "kind": "ring_switch",
            "target": target,
            "clicked": clicked_ring,
            "group": None,
            "click_state": (cx, cy, cr, cvx, cvy, cvr, calpha),
            "stage": stage,
            "hold_fit": (s, ox, oy),
            "rollback": {
                "clouds": prev_clouds,
                "ring_clouds": prev_ring,
                "stack_len": len(self._nav_stack),
                "prev_clicked_id": prev_clicked_id,
                "stage": prev_stage,
                "coords": self._snapshot_level(leaving_id, prev_clouds, s, ox, oy)["coords"],
                "clicked": None,
            },
        }
        self._sync_bodies_to_clouds()
        self._request_scene(target, seed_from=clicked_ring)

    def _start_zoom_out(self, target: int) -> None:
        """Reverse one level: children gather into leaving bubble; ring siblings flow home."""
        s, ox, oy = self._fit_all()
        live = self._live_body_map()
        prev_clouds = list(self.clouds)
        prev_ring = list(self._ring_clouds)
        prev_stage = self._active_stage
        leaving_id = self.folder_id

        popped = self._nav_stack.pop()
        parent_has_ring = len(self._nav_stack) > 0
        next_stage = self._current_stage(parent_has_ring)
        self._active_stage = next_stage if parent_has_ring else None

        p_coords = popped["coords"]
        leaving_key = ("id", leaving_id) if leaving_id is not None else None
        leaving_cloud = next((pc for pc in popped["clouds"] if pc.id == leaving_id), None)
        dest_ref = p_coords.get(leaving_key) if leaving_key is not None else None
        bx, by, br = dest_ref if dest_ref is not None else (next_stage["cx"], next_stage["cy"], 64.0)

        meta = self._gather_active_meta(leaving_id)
        next_bodies: list[_Body] = []

        # 1. Restore leaving folder as active bubble pulling back to its parent spot
        leaving_body: _Body | None = None
        if leaving_cloud is not None and leaving_key is not None:
            start_r = _clamp(
                (meta["shell_rx"] + meta["shell_ry"]) * 0.5,
                br * 0.85,
                min(self.width(), self.height()) * 0.42,
            )
            leaving_body = _Body(
                leaving_key, leaving_cloud, "active",
                meta["shell_x"], meta["shell_y"], start_r, 0.08,
                bx, by, br, 1.0,
            )
            leaving_body.vx = meta["shell_vx"]
            leaving_body.vy = meta["shell_vy"]
            leaving_body.alpha_rate = 9.0
            leaving_body.coalescing = bool(meta["active_bodies"])
            next_bodies.append(leaving_body)

            coal = _Shell(
                leaving_id, leaving_cloud.path, leaving_cloud.tint,
                getattr(leaving_cloud, "_base_r", leaving_cloud.r), "coalescing",
                meta["shell_x"], meta["shell_y"], meta["shell_rx"], meta["shell_ry"],
                meta["shell_vx"], meta["shell_vy"],
                bx, by, br, br,
                meta["shell_rim"], meta["shell_fill"],
            )
            coal.target_body_key = leaving_key
            self._shells.append(coal)

        # 2. Current active children gather back into leaving_body (preserving live velocity!)
        for idx, ab in enumerate(meta["active_bodies"]):
            pv = self._bubble_of(leaving_cloud, ab.cloud) if leaving_cloud is not None else None
            if pv is not None and leaving_cloud is not None:
                br_l = max(getattr(leaving_cloud, "_base_r", leaving_cloud.r), 1e-6)
                ux, uy, ur = pv[0] / br_l, pv[1] / br_l, pv[2] / br_l
            else:
                ang = idx * 2.399963229728653
                frac = 0.25 + 0.50 * math.sqrt((idx + 1) / (len(meta["active_bodies"]) + 1))
                ux, uy, ur = math.cos(ang) * frac, math.sin(ang) * frac, 0.14
            ab.role = "gathering"
            ab.gather_target_key = leaving_key if leaving_body is not None else None
            ab.gather_ux, ab.gather_uy, ab.gather_ur = ux, uy, ur
            ab.gather_fade = leaving_body is None
            ab.gather_age = 0.0
            ab.tx = bx + ux * br
            ab.ty = by + uy * br
            ab.tr = max(0.8, ur * br)
            next_bodies.append(ab)

        # 3. Ring siblings immediately begin flowing back toward their saved parent positions!
        for b in self._bodies:
            if b.role == "ring" and b.key != leaving_key:
                dest = p_coords.get(b.key)
                if dest is not None:
                    b.role = "active"
                    b.tx, b.ty, b.tr = dest
                    b.target_alpha = 1.0
                    b.alpha_rate = 8.5
                    b.coalescing = False
                    b.gather_target_key = None
                    b.gather_fade = False
                    b.set_mass(dest[2])
                    next_bodies.append(b)
            elif b.role == "gathering" and b.gather_target_key is None:
                # Keep ancestor retiring ring items alive for potential reclaim when parent_has_ring
                next_bodies.append(b)

        self._bodies = next_bodies
        self.links = []
        self.hover_link = -1
        self._nav_animating = True
        self.sim_t = time.monotonic()
        self.hover_cloud = -1
        self.hover_ring = -1
        self.hover_dot = None
        self.hover_group = None

        self._nav_pending = {
            "kind": "out",
            "target": target,
            "popped": popped,
            "parent_has_ring": parent_has_ring,
            "stage": next_stage,
            "hold_fit": (s, ox, oy),
            "first_path": self.folder_path or "",
            "rollback": {
                "clouds": prev_clouds,
                "ring_clouds": prev_ring,
                "popped": popped,
                "stage": prev_stage,
                "coords": self._snapshot_level(leaving_id, prev_clouds, s, ox, oy)["coords"],
                "clicked": None,
            },
        }
        self._sync_bodies_to_clouds()
        self._request_scene(target, first_path=self.folder_path or None)

    def _start_jump(self, target: int) -> None:
        """Multi-step breadcrumb jump or cross-tree navigation (search / type bar / history)."""
        s, ox, oy = self._fit_all()
        prev_clouds = list(self.clouds)
        prev_ring = list(self._ring_clouds)
        prev_stack = list(self._nav_stack)
        prev_stage = self._active_stage

        # Trim nav_stack if jumping to a known ancestor
        dest_idx = next((i for i, lvl in enumerate(self._nav_stack) if lvl["folder_id"] == target), -1)
        branch_pt = (self.width() * 0.5, self.height() * 0.5, 60.0)
        if dest_idx >= 0:
            lvl = self._nav_stack[dest_idx]
            branch_id = lvl.get("clicked_id")
            if branch_id is not None and ("id", branch_id) in lvl["coords"]:
                branch_pt = lvl["coords"][("id", branch_id)]
            self._nav_stack = self._nav_stack[:dest_idx]
        else:
            self._nav_stack = []

        dest_has_ring = len(self._nav_stack) > 0
        next_stage = self._current_stage(dest_has_ring)
        self._active_stage = next_stage if dest_has_ring else None

        bx, by, br = branch_pt
        next_bodies: list[_Body] = []
        for b in self._bodies:
            if b.role == "active" or b.role == "ring":
                b.role = "gathering"
                b.gather_target_key = None
                b.gather_fade = True
                b.gather_age = 0.0
                b.tx, b.ty, b.tr = bx, by, max(1.2, br * 0.2)
                next_bodies.append(b)
        if not next_bodies and self.clouds:
            for c in self.clouds:
                sx, sy, sr = ox + c.x * s, oy + c.y * s, max(0.8, c.r * s)
                gb = _Body(_body_key(c, self.folder_id), c, "gathering",
                           sx, sy, sr, 1.0, bx, by, max(1.2, br * 0.2), 0.0)
                gb.gather_fade = True
                next_bodies.append(gb)

        self._bodies = next_bodies
        self.links = []
        self.hover_link = -1
        self._nav_animating = True
        self.sim_t = time.monotonic()
        self.hover_cloud = -1
        self.hover_ring = -1
        self.hover_dot = None
        self.hover_group = None

        self._nav_pending = {
            "kind": "jump",
            "target": target,
            "dest_has_ring": dest_has_ring,
            "stage": next_stage,
            "hold_fit": (s, ox, oy),
            "rollback": {
                "clouds": prev_clouds,
                "ring_clouds": prev_ring,
                "prev_stack": prev_stack,
                "stage": prev_stage,
                "coords": self._snapshot_level(self.folder_id, prev_clouds, s, ox, oy)["coords"],
                "clicked": None,
            },
        }
        self._sync_bodies_to_clouds()
        self._request_scene(target)

    def _complete_nav_handoff(self, scene) -> None:
        """Swap in the loader's built FolderScene and pour/reclaim live physics bodies."""
        pending = self._nav_pending
        self._nav_pending = None
        if pending is None:
            self._install_folder(scene)
            return
        if scene.row[0] != pending["target"]:
            self._install_folder(scene)
            return

        kind = pending["kind"]
        existing_by_key = self._live_body_map()

        if kind in ("in", "ring_switch"):
            clicked = pending["clicked"]
            if clicked is not None:
                clicked._hide_membrane = False
            stage = self._current_stage(True)
            self._active_stage = stage
            self._install_folder(scene, keep_bodies=True)
            s, ox, oy = self._fit_all()
            cx, cy, cr, cvx, cvy, cvr, calpha = pending["click_state"]
            group = pending.get("group")

            next_child_keys = {_body_key(c, self.folder_id) for c in self.clouds}
            next_bodies: list[_Body] = [
                b for b in self._bodies
                if b.role in ("ring", "gathering") and b.key not in next_child_keys
            ]

            n_kids = len(self.clouds)
            click_base_r = max(getattr(clicked, "_base_r", clicked.r), 1e-6) if clicked is not None else 1.0
            for idx, c in enumerate(self.clouds):
                key = _body_key(c, self.folder_id)
                tx = ox + c.hx * s
                ty = oy + c.hy * s
                tr = max(2.5, getattr(c, "_base_r", c.r) * s)
                live = existing_by_key.get(key)
                if live is not None:
                    # Reclaim mid-flight body with exact position & velocity!
                    live.cloud = c
                    live.role = "active"
                    live.tx, live.ty, live.tr = tx, ty, tr
                    live.target_alpha = 1.0
                    live.alpha_rate = 9.0
                    live.coalescing = False
                    live.gather_target_key = None
                    live.gather_fade = False
                    live.set_mass(tr)
                    next_bodies.append(live)
                    continue

                pv = (self._bubble_of(clicked, c)
                      if (clicked is not None and group is None) else None)
                if pv is not None:
                    sx = cx + (pv[0] / click_base_r) * cr
                    sy = cy + (pv[1] / click_base_r) * cr
                    sr = max(1.5, (pv[2] / click_base_r) * cr)
                    vr0 = cvr * (pv[2] / click_base_r)
                else:
                    ang = idx * 2.399963229728653
                    frac = 0.18 + 0.56 * math.sqrt((idx + 1) / (n_kids + 1)) if n_kids > 1 else 0.0
                    sx = cx + math.cos(ang) * frac * cr
                    sy = cy + math.sin(ang) * frac * cr
                    sr = max(1.5, min(cr * 0.36, tr * 0.32))
                    vr0 = 0.0
                child = _Body(
                    key, c, "active",
                    sx, sy, sr, min(1.0, max(0.85, calpha)),
                    tx, ty, tr, 1.0,
                )
                child.vx = cvx
                child.vy = cvy
                child.vr = vr0
                next_bodies.append(child)

            self._bodies = next_bodies
            self._nav_animating = True
            self._sync_bodies_to_clouds()
            return

        # kind == "out" or "jump"
        has_ring = pending["parent_has_ring"] if kind == "out" else pending["dest_has_ring"]
        if scene.row[3] is None:
            # Root folder never has a ring
            has_ring = False
            self._nav_stack = []
        stage = self._current_stage(has_ring) if has_ring else None
        self._active_stage = stage
        self._install_folder(scene, first_path=pending.get("first_path"), keep_bodies=True)
        s, ox, oy = self._fit_all()

        dest_keys = {_body_key(c, self.folder_id) for c in self.clouds}
        ring_targets: dict = {}
        ring_siblings: list[Cloud] = []
        grand_id = None
        if has_ring and self._nav_stack:
            grand_lvl = self._nav_stack[-1]
            grand_id = grand_lvl["folder_id"]
            grand_has_ring = len(self._nav_stack) > 1
            g_stage = self._current_stage(grand_has_ring)
            g_clouds = grand_lvl["clouds"]
            if grand_has_ring:
                gs, gox, goy = fit_clouds_in_ellipse(g_clouds, g_stage)
            else:
                gs, gox, goy = fit_clouds(g_clouds, self.width(), self.height(),
                                          self.MARGIN, self.HEAD, self.FOOT, self.LABEL)
            g_coords = {
                _body_key(gc, grand_id): (gox + gc.hx * gs, goy + gc.hy * gs, max(2.5, getattr(gc, "_base_r", gc.r) * gs))
                for gc in g_clouds
            }
            grand_lvl["coords"] = g_coords
            p_ref = g_coords.get(("id", self.folder_id))
            ref_x, ref_y = (p_ref[0], p_ref[1]) if p_ref is not None else (stage["cx"], stage["cy"])
            ring_siblings = [gc for gc in g_clouds if gc.id != self.folder_id]
            specs = self._sibling_specs(ring_siblings, grand_id, g_coords)
            ring_targets = compute_ring_targets(specs, ref_x, ref_y, stage)

        next_bodies: list[_Body] = []
        # Keep active gathering children flying into the restoring parent bubble
        for b in self._bodies:
            if b.role == "gathering" and b.key not in dest_keys and b.key not in ring_targets:
                next_bodies.append(b)

        # Reclaim or bloom destination active clouds
        for c in self.clouds:
            key = _body_key(c, self.folder_id)
            tx = ox + c.hx * s
            ty = oy + c.hy * s
            tr = max(2.5, getattr(c, "_base_r", c.r) * s)
            live = existing_by_key.get(key)
            if live is not None:
                live.cloud = c
                live.role = "active"
                live.tx, live.ty, live.tr = tx, ty, tr
                live.target_alpha = 1.0
                live.alpha_rate = 8.5
                live.gather_target_key = None
                live.gather_fade = False
                live.set_mass(tr)
                next_bodies.append(live)
            else:
                restored = _Body(key, c, "active", tx, ty, max(1.5, tr * 0.35), 0.0, tx, ty, tr, 1.0)
                restored.alpha_rate = 9.0
                next_bodies.append(restored)

        # Restore outer loose ring if destination is at depth >= 1
        for sc in ring_siblings:
            key = _body_key(sc, grand_id)
            rt = ring_targets.get(key)
            if rt is None:
                continue
            rtx, rty, rtr, _ = rt
            live = existing_by_key.get(key)
            if live is not None:
                live.cloud = sc
                live.role = "ring"
                live.tx, live.ty, live.tr = rtx, rty, rtr
                live.target_alpha = 1.0
                live.alpha_rate = 9.0
                live.ring_age = 0.25
                live.coalescing = False
                live.gather_target_key = None
                live.gather_fade = False
                next_bodies.append(live)
            else:
                ent = _Body(key, sc, "ring", rtx, rty, max(1.5, rtr * 0.25), 0.0, rtx, rty, rtr, 1.0)
                ent.ring_age = 0.35
                ent.alpha_rate = 9.0
                next_bodies.append(ent)

        self._bodies = next_bodies
        self._nav_animating = True
        self._sync_bodies_to_clouds()

    def _unwind_failed_nav(self, restore_history: bool = True) -> None:
        """Roll back an in-flight navigation smoothly if the loader fails or user cancels."""
        pending = getattr(self, "_nav_pending", None)
        self._nav_pending = None
        if restore_history:
            saved = getattr(self, "_nav_hist_saved", None)
            if saved is not None:
                self.back_stack, self.fwd_stack = saved
                self._nav_hist_saved = None
        if pending is None:
            return
        rb = pending.get("rollback")
        if not rb:
            return
        clicked = rb.get("clicked")
        if clicked is not None:
            clicked._hide_membrane = False
        if "prev_stack" in rb:
            self._nav_stack = rb["prev_stack"]
        elif "popped" in rb:
            self._nav_stack.append(rb["popped"])
        elif "stack_len" in rb:
            self._nav_stack = self._nav_stack[:rb["stack_len"]]
            if "prev_clicked_id" in rb and self._nav_stack:
                self._nav_stack[-1]["clicked_id"] = rb["prev_clicked_id"]
        self._active_stage = rb.get("stage")
        self.clouds = rb["clouds"]
        self._shells = []
        live = self._live_body_map()
        coords = rb.get("coords", {})
        next_bodies: list[_Body] = []
        for c in self.clouds:
            key = _body_key(c, self.folder_id)
            tx, ty, tr = coords.get(key, (self.width() * 0.5, self.height() * 0.5, 40.0))
            ex = live.get(key)
            if ex is not None:
                ex.cloud = c
                ex.role = "active"
                ex.tx, ex.ty, ex.tr = tx, ty, tr
                ex.target_alpha = 1.0
                ex.coalescing = False
                ex.gather_target_key = None
                ex.gather_fade = False
                ex.set_mass(tr)
                next_bodies.append(ex)
            else:
                next_bodies.append(_Body(key, c, "active", tx, ty, tr, 1.0, tx, ty, tr, 1.0))
        prev_ring = rb.get("ring_clouds", [])
        for rc in prev_ring:
            key = _body_key(rc, self._nav_stack[-1]["folder_id"] if self._nav_stack else None)
            ex = live.get(key)
            if ex is not None:
                ex.cloud = rc
                ex.role = "ring"
                ex.target_alpha = 1.0
                ex.coalescing = False
                ex.gather_target_key = None
                ex.gather_fade = False
                next_bodies.append(ex)
        self._bodies = next_bodies
        self._nav_animating = bool(next_bodies)
        self._sync_bodies_to_clouds()
        self._rebuild_dupes()

    def go_back(self) -> None:
        if self.back_stack and not self._loader_dead:
            self._nav_hist_saved = (list(self.back_stack), list(self.fwd_stack))
            self.fwd_stack.append(self.folder_id)
            self.navigate(self.back_stack.pop(), push=False)

    def go_forward(self) -> None:
        if self.fwd_stack and not self._loader_dead:
            self._nav_hist_saved = (list(self.back_stack), list(self.fwd_stack))
            self.back_stack.append(self.folder_id)
            self.navigate(self.fwd_stack.pop(), push=False)

    # -- geometry & camera ------------------------------------------------------

    def _fit(self, zoomed: bool = True) -> tuple[float, float, float]:
        """World-to-screen scale and offset."""
        if getattr(self, "startup_phase", None) == "scanning":
            return 1.0, self.width() * 0.5, self.height() * 0.5
        s, ox, oy = self._fit_all()
        if not zoomed:
            return s, ox, oy
        fly = self.__dict__.get("link_fly")
        if fly is not None:
            return self._link_fly_tf(fly)
        cam = self.__dict__.get("link_cam")
        if cam is not None:
            return cam
        fly = self.__dict__.get("search_fly")
        if fly is not None:
            return self._search_fly_tf(fly)
        cam = self.__dict__.get("search_cam")
        if cam is not None:
            wx, wy, sc = cam
            return sc, self.width() / 2.0 - wx * sc, self.height() / 2.0 - wy * sc
        st = getattr(self, "_rest_cam", None)
        if (st is None or st[3] != self.width() or st[4] != self.height()
                or st[5] != id(self.clouds) or st[7] != (s, ox, oy)):
            self._rest_cam = None
            return self._rest_ease((s, ox, oy), time.monotonic())
        return st[0], st[1], st[2]

    def _at_rest_cam(self) -> bool:
        """Whether the camera uses the resting ease (rest frames)."""
        return (not getattr(self, "_nav_animating", False)
                and getattr(self, "_nav_pending", None) is None
                and self.__dict__.get("link_fly") is None and self.__dict__.get("link_cam") is None
                and self.__dict__.get("search_fly") is None and self.__dict__.get("search_cam") is None)

    def _rest_ease(self, target: tuple[float, float, float], now: float) -> tuple[float, float, float]:
        """Advance the resting camera toward `target` one frame and return it."""
        st = getattr(self, "_rest_cam", None)
        w, h, cid = self.width(), self.height(), id(self.clouds)
        if st is None or st[3] != w or st[4] != h or st[5] != cid:
            s, ox, oy = target
            self._rest_cam = (s, ox, oy, w, h, cid, now, target, 0.0, 0.0, 0.0)
            return s, ox, oy
        s, ox, oy, _w, _h, _cid, t_last, _tgt, vls, vox, voy = st
        dt = max(0.0, min(now - t_last, 1.0 / 30.0))
        ts, tox, toy = target
        wx, wy = self._world_center()
        ls = math.log(max(s, 1e-12))
        tls = math.log(max(ts, 1e-12))
        px, vpx = ox + wx * s, vox + wx * s * vls
        py, vpy = oy + wy * s, voy + wy * s * vls
        ls, vls = damp_spring(ls, vls, tls, self.REST_CAM_OMEGA, dt)
        px, vpx = damp_spring(px, vpx, tox + wx * ts, self.REST_CAM_OMEGA, dt)
        py, vpy = damp_spring(py, vpy, toy + wy * ts, self.REST_CAM_OMEGA, dt)
        s = math.exp(ls)
        ox, oy = px - wx * s, py - wy * s
        vox, voy = vpx - wx * s * vls, vpy - wy * s * vls
        if (abs(s - ts) <= 1e-4 * ts and abs(ox - tox) <= 0.25 and abs(oy - toy) <= 0.25
                and abs(vls) <= 1e-3 and abs(vox) <= 1.0 and abs(voy) <= 1.0):
            s, ox, oy = ts, tox, toy
            vls = vox = voy = 0.0
        self._rest_cam = (s, ox, oy, w, h, cid, now, target, vls, vox, voy)
        return s, ox, oy

    def _world_center(self) -> tuple[float, float]:
        cl = self.clouds or [Cloud(None, "", "", 0, 0, 0, "")]
        return ((min(c.hx - c.pack for c in cl) + max(c.hx + c.pack for c in cl)) / 2,
                (min(c.hy - c.pack for c in cl) + max(c.hy + c.pack for c in cl)) / 2)

    @staticmethod
    def _bubble_of(parent: Cloud, kid: Cloud) -> tuple[float, float, float] | None:
        """Where subfolder `kid` sat inside `parent`: its own bubble, or the bubbles of its
        subfolders when the parent showed it opened up. (x, y relative to parent, radius) or None."""
        if kid.id is None:
            return None
        inner = [g for g in parent.groups if g.id == kid.id or g.path.startswith(kid.path + "/")]
        area = sum(g.r * g.r for g in inner)
        if area <= 0:
            return None
        return (sum(g.x * g.r * g.r for g in inner) / area, sum(g.y * g.r * g.r for g in inner) / area,
                math.sqrt(area))

    def _fit_all(self) -> tuple[float, float, float]:
        pending = getattr(self, "_nav_pending", None)
        if pending is not None and "hold_fit" in pending:
            return pending["hold_fit"]
        stage = getattr(self, "_active_stage", None)
        if stage is not None and stage.get("has_ring"):
            w, h = max(1, self.width()), max(1, self.height())
            if stage["w_view"] != w or stage["h_view"] != h:
                stage = self._active_stage = self._current_stage(True)
            return fit_clouds_in_ellipse(self.clouds, stage)
        return fit_clouds(self.clouds, self.width(), self.height(),
                          self.MARGIN, self.HEAD, self.FOOT, self.LABEL)

    def _dot_pos(self, c: Cloud, d: Dot, s: float, ox: float, oy: float, t: float) -> tuple[float, float, float]:
        """Screen centre and radius of a file circle (including organic hover offset/scale)."""
        gpx = gpy = 0.0
        if 0 <= d.g < len(c.groups):
            g = c.groups[d.g]
            gpx, gpy = g.px, g.py
        ds = s * getattr(c, "_rad_scale", 1.0)
        x = ox + c.x * s + (d.x + d.px + gpx) * ds
        y = oy + c.y * s + (d.y + d.py + gpy) * ds
        rr = d.r * d.hscale * ds
        if self.motion:
            amp = min(1.8, 0.05 * rr)
            x += amp * math.sin(t * 0.9 + d.phase)
            y += amp * math.cos(t * 0.7 + d.phase * 1.3)
        return x, y, rr

    def _now(self) -> float:
        return time.monotonic() - self.t0

    def _ease_glow(self, now: float) -> bool:
        """Ease hover glows and tooltip opacity; returns whether any still moves."""
        dt, self.glow_t = min(now - self.glow_t, 0.1), now
        want = set()
        if 0 <= self.hover_cloud < len(self.clouds):
            want.add(("c", self.hover_cloud))
        hr = getattr(self, "hover_ring", -1)
        if 0 <= hr < len(getattr(self, "_ring_clouds", ())):
            want.add(("r", hr))
        if self.hover_dot is not None:
            want.add(("d", *self.hover_dot))
        if self.hover_group is not None and not self._nav_busy():
            want.add(("g", *self.hover_group))
        k = 1.0 - math.exp(-dt / self.GLOW_S)
        moved = False
        for key in want | set(self.glow):
            v = self.glow.get(key, 0.0)
            v += ((1.0 if key in want else 0.0) - v) * k
            if abs(v - (1.0 if key in want else 0.0)) > 1e-4:
                moved = True
            if v < 0.01 and key not in want:
                self.glow.pop(key, None)
            else:
                self.glow[key] = v
        want_tip = 1.0 if (self.mouse is not None and self.panel is None and (
            self.hover_link >= 0 or self.hover_dot is not None
            or self.hover_cloud >= 0 or hr >= 0 or self.hover_bar is not None)) else 0.0
        ta = self.tip_alpha
        ta += (want_tip - ta) * k
        if abs(ta - want_tip) > 1e-3:
            moved = True
        else:
            ta = want_tip
        self.tip_alpha = ta
        return moved

    # -- type-bar click: fly to the folder, pulse its files of the type ---------

    TYPE_PULSE_S = 1.4
    TYPE_PICK_TIMEOUT_S = 3.0

    def _arm_type_pulse(self, key: tuple, target: int | None) -> None:
        if target is not None and target != self.folder_id:
            if self._nav_busy():
                return
            self._bar_keep = True
            self.bar_pending = (key, target, time.monotonic())
            self.navigate(target)
            if not self._nav_busy() and self.folder_id != target:
                self._bar_keep = False
                self.bar_pending = None
        else:
            self.bar_pending = (key, target, time.monotonic())

    def _type_pulse_keys(self, key: tuple) -> list[tuple]:
        keys = []
        for ci, c in enumerate(self.clouds):
            for di, d in enumerate(c.dots):
                if d.dust or d.gone:
                    continue
                if self._type_match(theme.file_extension(d.name), key):
                    keys.append(("d", ci, di))
        return keys

    def _type_anim(self, now: float) -> None:
        lookup = self.type_lookup
        if lookup is not None:
            future, key, ctrl, at = lookup
            if not future.done():
                return
            self.type_lookup = None
            try:
                found = future.result()
            except Exception:
                found = None
            if found is None:
                self.toast = (f"no folder found with {self._type_label(key)}", now, at)
                return
            target, path = found
            if ctrl:
                self._type_open_folder(path, at)
            else:
                self._arm_type_pulse(key, target)
            return
        if self.bar_pending is not None:
            key, target, armed = self.bar_pending
            if now - armed > self.TYPE_PICK_TIMEOUT_S:
                self.bar_pending = None
                return
            if self._nav_busy():
                return
            if target is not None and target != self.folder_id:
                self.bar_pending = None
                return
            self.bar_pending = None
            self.bar_pulse = (now, self.TYPE_PULSE_S, key)
        if self.bar_pulse is not None:
            t0, dur, key = self.bar_pulse
            t = now - t0
            if t >= dur:
                self.bar_pulse = None
                for k in self._type_pulse_keys(key):
                    self.glow.pop(k, None)
                return
            value = 0.5 - 0.5 * math.cos(2.0 * math.pi * 2.0 * t / dur)
            for k in self._type_pulse_keys(key):
                self.glow[k] = value

    def _arrival(self, c: Cloud) -> float:
        """Opacity of a cloud's files: small things may fade in, the folders themselves never do."""
        return min(1.0, (time.monotonic() - c.loaded_t) / self.FILES_IN_S)

    def go_up(self) -> None:
        pending = getattr(self, "_nav_pending", None)
        if pending is not None and pending["kind"] == "in":
            # Going out while still loading a child cancels cleanly back to current folder
            self._scene_seq = 0
            self._unwind_failed_nav(restore_history=True)
            return
        self.navigate(self.parent_id)

    def go_down(self) -> None:
        """Into the child we came from; otherwise into the hovered or the biggest folder."""
        dirs = [c for c in self.clouds if c.kind == "dir"]
        if not dirs:
            return
        target = self.last_child.get(self.folder_id)
        if target not in {c.id for c in dirs}:
            hovered = self.clouds[self.hover_cloud] if 0 <= self.hover_cloud < len(self.clouds) else None
            target = hovered.id if hovered is not None and hovered.kind == "dir" else max(dirs, key=lambda c: c.bytes).id
        self.navigate(target)
