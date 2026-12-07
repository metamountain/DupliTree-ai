"""Camera transitions, scene geometry and cloud and cell motion."""
from __future__ import annotations

import math
import time
from zlib import crc32

from PySide6.QtGui import QPixmap

from duplitree.ui import theme
from duplitree.ui.cloud_layout import fit_clouds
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
    # Only decay a sibling's separation offset toward 0 if doing so moves it strictly outside
    # all neighbours; overlapping or touching siblings hold their separated equilibrium (0 jitter).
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


class CloudMotion:
    # -- physics ----------------------------------------------------------------
    # Organic critically damped springs (settle ~0.8-1.0 s, zero overshoot, dt-independent)
    # with per-item speed variation, soft Gaussian hover field, and sibling membrane separation.

    HOVER_GAP_PX = 8.0      # free screen-space gap opened around a hovered folder
    HOVER_OMEGA = 5.4       # critically damped natural frequency: 95% settle in ~0.88 s
    CELL_OMEGA = 5.4        # per-cell hover spring frequency (varied per cell phase)
    CELL_HOVER_SCALE = 1.08 # subtle organic scale-up on the hovered cell

    def _physics(self) -> bool:
        now = time.monotonic()
        dt = min(1 / 30, now - self.sim_t)
        self.sim_t = now
        if self.panel is not None:
            return False                 # the pinned pair and its menu stay where they are
        moving = self._cloud_physics(dt)
        if self._group_physics(dt):
            moving = True
        if self.focus is not None and self.focus[0] < len(self.clouds):
            self.sim.add(self.focus[0])
        for ci in list(self.sim):
            if ci >= len(self.clouds) or not self._step_cloud(ci, dt):
                self.sim.discard(ci)
            else:
                moving = True
        return moving

    @staticmethod
    def _fly_target(c: Cloud, z: Cloud, u: float, span: float) -> tuple[float, float]:
        """Where folder c sits at zoom progress u: pushed radially away from the zoomed folder z."""
        if c is z:
            return c.hx, c.hy
        dx, dy = c.hx - z.hx, c.hy - z.hy
        dist = math.hypot(dx, dy) or 1e-9
        e = span * 1.5 * u * u
        return c.hx + dx / dist * e, c.hy + dy / dist * e

    def _cloud_omega(self, c: Cloud) -> float:
        omega = getattr(c, "_omega", None)
        if omega is None:
            h = crc32((c.path or c.name).encode("utf-8", "surrogatepass")) & 0xFFFF
            omega = self.HOVER_OMEGA * (0.88 + 0.24 * (h / 65535.0))
            c._omega = omega
        return omega

    def _cloud_physics(self, dt: float) -> bool:
        """Folders: organic hover push, sibling membrane separation, and zoom fly-off."""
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
                rad_moving = True
            else:
                c.r = tr
                c._vr = 0.0
                del c._target_r
        if self.zoom is not None and self.zoom[1] < len(cl):
            u = self._zoom_u()
            z = cl[self.zoom[1]]
            span = (max(c.hx for c in cl) - min(c.hx for c in cl) + max(c.hy for c in cl) - min(c.hy for c in cl))
            ease = 1.0 - math.exp(-20.0 * dt)
            for c in cl:
                c.vx = c.vy = c.sx = c.sy = 0.0
                tx, ty = self._fly_target(c, z, u, span)
                c.x += (tx - c.x) * ease
                c.y += (ty - c.y) * ease
            return True
        hc_idx = self.hover_cloud if 0 <= self.hover_cloud < len(cl) else -1
        # Cheap checks first: the O(C) rest_sig tuple is only built when no
        # spring is moving, so animating frames skip the allocation entirely
        # (same early-out conditions, all three predicates are pure reads).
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
        R = max(c.r, 1e-6)
        groups = c.groups
        sigma = max(fd.r * 2.2, R * 0.14) if fd is not None else 1.0
        amp_max = min(max(fd.r * 0.55, R * 0.045), R * 0.22) if fd is not None else 0.0
        inv_2s2 = -0.5 / (sigma * sigma)
        moving = fd is not None
        eps = R * 0.0004
        cutoff2 = (4.5 * sigma) ** 2
        # Iterate c.dots in place (gone dots skipped below) instead of copying
        # the list every frame; ``live`` reproduces the old "no dots" early-out.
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
            # Keep every cell inside its containing membrane.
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

    def navigate(self, target: int | None, push: bool = True) -> None:
        """Go to another folder: zoom into a child cloud, or open a folder that is
        not shown here through the zoom-out path (picture at rest, reverse flight)."""
        if (target is None or target == self.folder_id or self.zoom is not None
                or getattr(self, "_pending_nav", None) is not None):
            return
        if self._loader_dead:
            # The loader worker died: no destination scene can be built, so
            # reject before touching the camera or the history stacks.
            return
        # A new navigation replaces the search landing camera and its highlight;
        # a search pick arms its own pending target after calling us (it must
        # survive this call, so only the camera state is dropped here).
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
        # Resolve the target in the current scene without SQL (F6): a cloud by
        # id, or the cloud holding a subfolder bubble with that id.  Anything
        # else (an ancestor, or a folder hidden in a "more" cloud) is not shown
        # here: the zoom-out path opens it directly.
        idx = -1
        for i, c in enumerate(self.clouds):
            if c.id == target or any(g.id == target for g in c.groups):
                idx = i
                break
        if idx >= 0:
            # Deeper: zoom onto the cloud, or straight onto the subfolder bubble that is the target.
            c = self.clouds[idx]
            g = next((g for g in c.groups if g.id == target), None)
            focus = (c.hx + g.x, c.hy + g.y, g.r) if g is not None else (c.hx, c.hy, c.r)
            self._zoom_target = None
            self.zoom = (time.monotonic(), idx, 1, None, target, focus)
            # Build the destination scene while the zoom plays (F6); the tick
            # re-targets the zoom once it lands and installs it when the zoom ends.
            self._request_scene(target, seed_from=c if target == c.id else None)
            return
        old_path, kids = self.folder_path or "", self.clouds
        view = self._fit()
        pic = self._scene_picture()
        # The destination scene is built on the loader thread (F6); when it
        # lands, _zoomout_after installs it and starts the zoom-out.
        self._pending_nav = ("zoomout", target, pic, old_path, kids, view)
        self._request_scene(target)

    def go_back(self) -> None:
        if (self.back_stack and self.zoom is None
                and getattr(self, "_pending_nav", None) is None and not self._loader_dead):
            self._nav_hist_saved = (list(self.back_stack), list(self.fwd_stack))
            self.fwd_stack.append(self.folder_id)
            self.navigate(self.back_stack.pop(), push=False)

    def go_forward(self) -> None:
        if (self.fwd_stack and self.zoom is None
                and getattr(self, "_pending_nav", None) is None and not self._loader_dead):
            self._nav_hist_saved = (list(self.back_stack), list(self.fwd_stack))
            self.back_stack.append(self.folder_id)
            self.navigate(self.fwd_stack.pop(), push=False)

    def _zoomout_after(self, pic, old_path: str, kids: list, view: tuple) -> None:
        """Post-install half of a zoom-out (see ``navigate``): the destination
        scene was just installed from the loader's handoff - find the cloud
        that holds the folder we left, map the picture into it, and start the
        zoom and the picture morph."""
        idx = next((i for i, c in enumerate(self.clouds)
                    if c.id is not None and (old_path == c.path or old_path.startswith(c.path + "/"))), -1)
        if idx < 0:
            return      # the folder we left is not shown here: a plain scene switch
        a, bx, by = self._align(self.clouds[idx], kids)
        inside = (view[0] / a, view[1] - view[0] * bx / a, view[2] - view[0] * by / a)
        now = time.monotonic()
        self._zoom_target = None
        self.zoom = (now, idx, -1, inside, self.folder_id, None)
        self.morph = (now, pic, inside, idx, None)
        self.fade_t0 = 0.0
        cl = self.clouds
        span = max(c.hx for c in cl) - min(c.hx for c in cl) + max(c.hy for c in cl) - min(c.hy for c in cl)
        for c in cl:
            c.x, c.y = self._fly_target(c, cl[idx], 1.0, span)

    # -- geometry ---------------------------------------------------------------

    HEAD, FOOT, MARGIN, LABEL = 78, 112, 30, 34

    def _fit(self, zoomed: bool = True) -> tuple[float, float, float]:
        """World-to-screen scale and offset; while zooming, the clicked cloud grows to fill the view."""
        if getattr(self, "startup_phase", None) == "scanning":
            return 1.0, self.width() * 0.5, self.height() * 0.5
        s, ox, oy = self._fit_all()
        if not zoomed:
            return s, ox, oy
        if self.zoom is None:
            fly = self.__dict__.get("link_fly")
            if fly is not None:
                # The link flight: from the resting camera onto the far copy.
                return self._link_fly_tf(fly)
            cam = self.__dict__.get("link_cam")
            if cam is not None:
                # The link landing camera: a full transform, so a flight frozen
                # by the double-click can rest anywhere the camera is, not only
                # with its copy at the viewport centre.
                return cam
            fly = self.__dict__.get("search_fly")
            if fly is not None:
                # The search flight: from the scene's fit onto the picked hit.
                return self._search_fly_tf(fly)
            cam = self.__dict__.get("search_cam")
            if cam is not None:
                # The search landing camera: the hit stays at the viewport centre
                # until the next navigation replaces it.
                wx, wy, sc = cam
                return sc, self.width() / 2.0 - wx * sc, self.height() / 2.0 - wy * sc
            # Rest and landing frames: read the eased resting camera.  The tick
            # advances the ease once per frame; repeated _fit() calls only read
            # (seeding on the first read), so navigation stays bit-identical.
            # A fit the state never advanced toward (an out-of-band scene edit)
            # snaps instead of reading a stale camera.
            st = getattr(self, "_rest_cam", None)
            if (st is None or st[3] != self.width() or st[4] != self.height()
                    or st[5] != id(self.clouds) or st[7] != (s, ox, oy)):
                self._rest_cam = None
                return self._rest_ease((s, ox, oy), time.monotonic())
            return st[0], st[1], st[2]
        _, ci, direction, inside, _, focus = self.zoom
        c = self.clouds[ci]
        u = self._zoom_u()
        ax, ay = (focus[0], focus[1]) if focus is not None else (c.hx, c.hy)
        zt = getattr(self, "_zoom_target", None)
        if direction > 0 and zt is not None:
            u_r, goal0, goal1, zw, zh = zt
            if zw == self.width() and zh == self.height():
                # The one smooth retarget: the goal glides goal0 -> goal1 with a
                # smootherstep weight that has zero slope at u_r (and at u = 1),
                # so the camera velocity stays continuous - no kink at the
                # landing and no restart from the current camera.
                w = self._smooth((u - u_r) / (1.0 - u_r))
                g = self._blend(goal0, goal1, w, ax, ay)
                return self._blend((s, ox, oy), g, u, ax, ay)
            self._zoom_target = None
        goal = inside if inside is not None else self._focus_goal(focus or (c.hx, c.hy, c.r))
        return self._blend((s, ox, oy), goal, u, ax, ay)

    def _focus_goal(self, focus: tuple) -> tuple[float, float, float]:
        """Provisional zoom-in camera fitting `focus` into the scene viewport box."""
        fx, fy, fr = focus
        vw = max(self.width() - 2 * self.MARGIN, 1.0)
        vh = max(self.height() - self.HEAD - self.FOOT - self.LABEL, 1.0)
        sg = min(vw, vh) / max(2.0 * fr, 1e-6)
        return sg, self.width() / 2.0 - fx * sg, self.HEAD + self.LABEL + vh / 2.0 - fy * sg

    def _zoom_goal(self, c: Cloud, target: int, focus: tuple, kids: list) -> tuple[float, float, float] | None:
        """Child scene's final resting camera mapped into the parent world."""
        fit_c = fit_clouds(kids, self.width(), self.height(),
                           self.MARGIN, self.HEAD, self.FOOT, self.LABEL)
        a, bx, by = self._align(c, kids) if target == c.id else self._into_circle(focus, kids)
        if a <= 1e-12:
            return None
        return fit_c[0] / a, fit_c[1] - fit_c[0] * bx / a, fit_c[2] - fit_c[0] * by / a

    def _retarget_zoom(self, scene) -> None:
        """Aim an in-flight zoom-in once at `scene`'s final resting camera: the
        flight goal glides from the goal it had to the child goal with a
        zero-slope weight at the landing time (see ``_fit``), so the camera
        never kinks.  Later landings (u_r >= 0.85) do not retarget - the flight
        ends on its provisional goal and the resting ease corrects it."""
        if self.zoom is None or self.zoom[2] <= 0 or scene is None:
            return
        if self._zoom_target is not None:
            return                      # one smooth retarget per flight; later scenes never re-aim
        _, ci, _, _, target, focus = self.zoom
        if scene.row[0] != target or ci >= len(self.clouds):
            return
        u_r = self._zoom_u()
        if u_r >= 0.85:
            return
        c = self.clouds[ci]
        goal0 = self._focus_goal(focus or (c.hx, c.hy, c.r))
        goal1 = self._zoom_goal(c, target, focus, scene.clouds)
        if goal1 is None:
            return
        self._zoom_target = (u_r, goal0, goal1, self.width(), self.height())

    # Resting camera ease: critically damped spring natural frequency (rad/s);
    # starts from zero velocity (C1 smooth, zero overshoot) and settles within ~1 s.
    REST_CAM_OMEGA = 11.5

    def _at_rest_cam(self) -> bool:
        """Whether the camera uses the resting ease (rest frames and the landing settle)."""
        return (self.zoom is None
                and self.__dict__.get("link_fly") is None and self.__dict__.get("link_cam") is None
                and self.__dict__.get("search_fly") is None and self.__dict__.get("search_cam") is None)

    def _rest_ease(self, target: tuple[float, float, float], now: float) -> tuple[float, float, float]:
        """Advance the resting camera toward `target` one frame and return it.

        A delivery that grows a cloud's bounds changes the fit; instead of
        rescaling the whole resting scene in one frame, the camera eases onto
        the new fit with a critically damped spring (``damp_spring`` at
        ``REST_CAM_OMEGA``).  The state is
        ``self._rest_cam = (s, ox, oy, w, h, clouds_id, t_last, target, vls, vox, voy)``
        - index 7 is the target the ease last advanced toward - and the tick
        advances it once per frame before any ``_fit()`` read (``_fit`` only
        reads it).  A resize or a new scene (widget size or clouds id differ)
        seeds the state at the target: those snap, never glide.  The spring
        steps log-scale and the world-centre screen anchor so the scene's
        centre stays put during the glide; the last sliver snaps onto the
        exact target."""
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

    ZOOM_S = 1.1

    @staticmethod
    def _smooth(x: float) -> float:
        """Smootherstep 0..1: soft start, soft stop (C2, symmetric)."""
        x = min(1.0, max(0.0, x))
        return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)

    def _zoom_u(self) -> float:
        """Zoom progress 0..1 (1 = inside the clicked cloud), smootherstep: soft start, soft stop."""
        u = self._smooth((time.monotonic() - self.zoom[0]) / self.ZOOM_S)
        return u if self.zoom[2] > 0 else 1.0 - u

    MORPH_S = 0.45
    # The landing's picture must never fade over the empty child scene: it waits
    # for the child's first delivery, and starts fading at the latest this long
    # after the flight has ended (the tick's morph gate enforces both).
    MORPH_WAIT_MAX_S = 1.15
    # Grey -> folder tint crossfade when a delivery brings a cloud's tint.
    TINT_FADE_S = 0.3
    # Morph wait value: "the child scene's first delivery is installed" (any
    # cloud loaded); no cloud index, so the picture is never clipped to one.
    MORPH_WAIT_FIRST = -2

    @staticmethod
    def _blend(a: tuple, b: tuple, u: float, wx: float, wy: float) -> tuple[float, float, float]:
        """Between two world-to-screen transforms: scale geometric, the anchor point straight."""
        s = a[0] * (b[0] / a[0]) ** u
        px = (a[1] + wx * a[0]) * (1 - u) + (b[1] + wx * b[0]) * u
        py = (a[2] + wy * a[0]) * (1 - u) + (b[2] + wy * b[0]) * u
        return s, px - wx * s, py - wy * s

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

    @staticmethod
    def _align(parent: Cloud, kids: list) -> tuple[float, float, float]:
        """Map a child folder's world into its cloud in the parent's world: P = a * w + b.

        Subfolders that were bubbles in the parent give a least-squares fit; without them the
        child's pack is fitted into the parent membrane.
        """
        # Scale from the areas, so every folder keeps its size through the transition; the
        # offset from the area-weighted centres.
        pairs = [(k, b) for k in kids if (b := CloudMotion._bubble_of(parent, k))]
        area_k = sum(k.r * k.r for k, _ in pairs)
        area_b = sum(b[2] * b[2] for _, b in pairs)
        if pairs and area_k > 0 and area_b > 0:
            a = math.sqrt(area_b / area_k)
            wx = sum(k.hx * k.r * k.r for k, _ in pairs) / area_k
            wy = sum(k.hy * k.r * k.r for k, _ in pairs) / area_k
            px = parent.hx + sum(b[0] * b[2] * b[2] for _, b in pairs) / area_b
            py = parent.hy + sum(b[1] * b[2] * b[2] for _, b in pairs) / area_b
            return a, px - a * wx, py - a * wy
        return CloudMotion._into_circle((parent.hx, parent.hy, parent.r), kids)

    @staticmethod
    def _into_circle(circle: tuple, kids: list) -> tuple[float, float, float]:
        """Fit a folder's pack into a circle (x, y, r) of the parent's world: P = a * w + b."""
        if not kids:
            return 1.0, circle[0], circle[1]
        cx = (min(k.hx - k.pack for k in kids) + max(k.hx + k.pack for k in kids)) / 2
        cy = (min(k.hy - k.pack for k in kids) + max(k.hy + k.pack for k in kids)) / 2
        reach = max(math.hypot(k.hx - cx, k.hy - cy) + k.pack for k in kids)
        a = circle[2] / max(reach, 1e-12)
        return a, circle[0] - a * cx, circle[1] - a * cy

    def _scene_picture(self) -> QPixmap:
        self.scene_only = True
        try:
            return self.grab()
        finally:
            self.scene_only = False

    def _arrive_in(self, c: Cloud, target: int, focus: tuple) -> bool:
        """End of a zoom-in flight: the camera is at rest, so grab the parent
        picture, install the folder's scene and start the picture fade.  Every
        child cloud sits at its home from the first frame - nothing glides
        afterwards.  The flight already decelerated to rest on the child
        scene's final resting camera when the scene landed during the zoom (the
        one smooth retarget); if the scene arrives late, ``_pending_nav`` waits
        and the remaining correction glides via the critically damped rest
        ease."""
        if self._pending_nav is not None:
            return False      # stashed by an earlier tick: still waiting
        cam1 = self._fit()
        pic = self._scene_picture()
        if self._scene_in is None:
            self._pending_nav = ("arrive", c, target, focus, cam1, pic)
            return False
        if self._scene_in.row[0] != target:
            self._install_folder(self._scene_in)
            self.zoom = None
            self._zoom_target = None
            return True
        self._install_folder(self._scene_in)
        self._arrive_settle(c, target, focus, cam1, pic)
        return True

    def _arrive_settle(self, c: Cloud, target: int, focus: tuple,
                       cam1: tuple, pic) -> None:
        """Post-install half of a zoom-in: map the picture into the new scene,
        seed the resting camera at the switch transform (already equal to the
        final fit when the scene landed during the zoom; smooth rest-ease
        correction when it arrived late) and put every child cloud at its home."""
        s1, ox1, oy1 = cam1
        seed = target == c.id
        a, bx, by = self._align(c, self.clouds) if seed else self._into_circle(focus, self.clouds)
        start = (s1 * a, ox1 + s1 * bx, oy1 + s1 * by)
        for k in self.clouds:
            k.x, k.y = k.hx, k.hy
            k.vx = k.vy = 0.0
        now = time.monotonic()
        fit_c = self._fit_all()
        cam0 = (fit_c if (abs(start[0] - fit_c[0]) <= 1e-4 * fit_c[0]
                          and abs(start[1] - fit_c[1]) <= 0.25 and abs(start[2] - fit_c[2]) <= 0.25)
                else start)
        self._rest_cam = (*cam0, self.width(), self.height(), id(self.clouds), now, fit_c, 0.0, 0.0, 0.0)
        # The picture stays fully opaque until the child's first delivery is
        # installed (the tick's gate); it never fades over the empty scene.
        self.morph = (now, pic, start, self.MORPH_WAIT_FIRST, None)
        self.fade_t0 = 0.0

    def _fit_all(self) -> tuple[float, float, float]:
        return fit_clouds(self.clouds, self.width(), self.height(),
                          self.MARGIN, self.HEAD, self.FOOT, self.LABEL)

    def _dot_pos(self, c: Cloud, d: Dot, s: float, ox: float, oy: float, t: float) -> tuple[float, float, float]:
        """Screen centre and radius of a file circle (including organic hover offset/scale)."""
        gpx = gpy = 0.0
        if 0 <= d.g < len(c.groups):
            g = c.groups[d.g]
            gpx, gpy = g.px, g.py
        x = ox + (c.x + d.x + d.px + gpx) * s
        y = oy + (c.y + d.y + d.py + gpy) * s
        rr = d.r * d.hscale * s
        if self.motion:
            amp = min(1.8, 0.05 * rr)
            x += amp * math.sin(t * 0.9 + d.phase)
            y += amp * math.cos(t * 0.7 + d.phase * 1.3)
        return x, y, rr

    def _now(self) -> float:
        return time.monotonic() - self.t0

    FILES_IN_S = 0.35
    GLOW_S = 0.25          # hover highlight and tooltip fade time constant (~0.75 s to 95%)

    def _ease_glow(self, now: float) -> bool:
        """Ease hover glows and tooltip opacity; returns whether any still moves."""
        dt, self.glow_t = min(now - self.glow_t, 0.1), now
        want = set()
        if 0 <= self.hover_cloud < len(self.clouds):
            want.add(("c", self.hover_cloud))
        if self.hover_dot is not None:
            want.add(("d", *self.hover_dot))
        if self.hover_group is not None and self.zoom is None and self.morph is None:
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
            or self.hover_cloud >= 0 or self.hover_bar is not None)) else 0.0
        ta = self.tip_alpha
        ta += (want_tip - ta) * k
        if abs(ta - want_tip) > 1e-3:
            moved = True
        else:
            ta = want_tip
        self.tip_alpha = ta
        return moved


    # -- type-bar click: fly to the folder, pulse its files of the type -----------------

    TYPE_PULSE_S = 1.4           # the two-pulse window after the flight lands
    TYPE_PICK_TIMEOUT_S = 3.0    # give up on the pulse if the folder never lands

    def _arm_type_pulse(self, key: tuple, target: int | None) -> None:
        """Remember the pulse and fly to the target folder (when we are not
        inside it); the pulse starts once the scene is at rest (see ``_type_anim``).
        Armed only when the zoom actually starts, or the target is already the
        current folder: a navigation that cannot start must not leave a pulse
        that fires on whatever scene lands next."""
        if target is not None and target != self.folder_id:
            if self.zoom is not None or getattr(self, "_pending_nav", None) is not None:
                return      # a navigation is in flight: its landing wins
            self._bar_keep = True      # the install that follows the zoom keeps the pending pulse
            self.bar_pending = (key, target, time.monotonic())
            self.navigate(target)
            if self.zoom is None and self._pending_nav is None:
                # navigate() declined (defensive: the guards above rule this
                # out): the pulse would fire on a scene that is not the
                # target's - drop it, and the keep-flag must not leak into
                # a later, unrelated scene install.
                self._bar_keep = False
                self.bar_pending = None
        else:
            self.bar_pending = (key, target, time.monotonic())

    def _type_pulse_keys(self, key: tuple) -> list[tuple]:
        """The glow keys of every visible file of the type (dust and gone excluded);
        dots delivered while the pulse runs join it on the next tick."""
        keys = []
        for ci, c in enumerate(self.clouds):
            for di, d in enumerate(c.dots):
                if d.dust or d.gone:
                    continue
                if self._type_match(theme.file_extension(d.name), key):
                    keys.append(("d", ci, di))
        return keys

    def _type_anim(self, now: float) -> None:
        """One tick of the type-bar actions: wait for the in-flight snapshot lookup,
        wait for the scene to settle, then run the two-pulse glow of the clicked
        type's files (newly delivered dots join the pulse)."""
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
            if self.zoom is not None or self.morph is not None:
                return
            # The scene is at rest: fire the pulse only if the view is on the
            # folder it was armed for (an interrupted navigation may have left
            # it somewhere else).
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
            # Two full pulses over the window (one per 0.35 s), resting at 0.
            value = 0.5 - 0.5 * math.cos(2.0 * math.pi * 2.0 * t / dur)
            for k in self._type_pulse_keys(key):
                self.glow[k] = value

    def _arrival(self, c: Cloud) -> float:
        """Opacity of a cloud's files: small things may fade in, the folders themselves never do."""
        return min(1.0, (time.monotonic() - c.loaded_t) / self.FILES_IN_S)

    def go_up(self) -> None:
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
