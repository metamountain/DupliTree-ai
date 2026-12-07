"""OpenGL and software scene painting, including sprite and row caches."""
from __future__ import annotations

import logging
import math
import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (QBrush, QColor, QFontMetrics, QImage, QPainter, QPainterPath,
                           QPen, QRadialGradient, QTransform)

from duplitree.ui import gpu, theme
from duplitree.ui.cloud_loader import (CATEGORIES, MONO_LEVEL,
                                       Cloud, dot_rows, file_color, human)


_log = logging.getLogger(__name__)


def membrane_alpha_at(u):
    """The shared membrane alpha at radius share u (gpu.MEMBRANE_*): the airy
    interior ramp, then the smoothstep rise over the outer band to the rim.
    Accepts a float or a numpy array (the sprite bake samples per pixel)."""
    inner0, inner1 = gpu.MEMBRANE_INNER
    fall = gpu.MEMBRANE_FALL_START
    u = np.clip(u, 0.0, 1.0)
    a = inner0 + (inner1 - inner0) * np.minimum(u / fall, 1.0)
    s = np.clip((u - fall) / (1.0 - fall), 0.0, 1.0)
    return a + (gpu.MEMBRANE_RIM - a) * s * s * (3.0 - 2.0 * s)


def _membrane_gradient(cc: QPointF, r: float, base: QColor) -> QRadialGradient:
    """Software mirror of the GPU membrane curve: the gradient's stops sample
    membrane_alpha_at, because QRadialGradient interpolates linearly between
    stops while the GLSL smoothstep does not."""
    def tone(a: float) -> QColor:
        col = QColor(base)
        col.setAlphaF(a / 255.0)
        return col

    fall = gpu.MEMBRANE_FALL_START
    body = QRadialGradient(cc, r)
    body.setColorAt(0.0, tone(membrane_alpha_at(0.0)))
    body.setColorAt(fall, tone(membrane_alpha_at(fall)))
    for i in range(1, 9):
        t = fall + (1.0 - fall) * i / 8
        body.setColorAt(t, tone(membrane_alpha_at(t)))
    return body


def _membrane_pen(base: QColor) -> QPen:
    col = QColor(base)
    col.setAlphaF(gpu.MEMBRANE_PEN / 255.0)
    return QPen(col, 1.2)


# The 128 polar samples every shape polygon is built from (shared by the cell
# and dust sprites).
_SHAPE_TH = np.arange(gpu.SHAPE_SEG) * (2.0 * math.pi / gpu.SHAPE_SEG)


def _shape_outline(shape: int, c: QPointF, r: float) -> QPainterPath:
    """The shape's outline as a QPainterPath: SHAPE_SEG samples of
    ``shape_unit * SHAPE_NORM`` scaled to radius ``r`` around ``c`` - the area-
    true contour without the per-cell imperfection (the sprites are shared).
    The blit rotates it by the cell's orientation."""
    rad = gpu.shape_unit(shape, _SHAPE_TH) * gpu.SHAPE_NORM[shape] * r
    path = QPainterPath()
    path.moveTo(c.x() + rad[0], c.y())
    for i in range(1, gpu.SHAPE_SEG):
        path.lineTo(c.x() + rad[i] * math.cos(_SHAPE_TH[i]),
                    c.y() + rad[i] * math.sin(_SHAPE_TH[i]))
    path.closeSubpath()
    return path


_SHAPE_EXTENTS = {
    shape: float(np.max(gpu.shape_unit(shape, _SHAPE_TH) * gpu.SHAPE_NORM[shape]))
    for shape in (gpu.CIRCLE, gpu.BEAN, gpu.CHROMO, gpu.CAPSULE, gpu.ELLIPSE, gpu.AMOEBA)
}


def _shape_extent(shape: int) -> float:
    """The widest radius share of a shape's outline (shape_unit * SHAPE_NORM
    at its max): the gradient of a shaped sprite has to reach the tips."""
    return _SHAPE_EXTENTS[shape]


def _dirt_sample(atlas: np.ndarray, nx: np.ndarray, ny: np.ndarray,
                 bucket: int, variant: int) -> np.ndarray:
    """Bilinear sample of the dirt atlas at normalised ball coordinates
    (nx, ny in -1..1, ny growing downward) in the tile (bucket, variant);
    mirrors the GL texture fetch: texel centres at (i + 0.5) / N and
    clamp-to-edge at the atlas border.  Returns (..., 2) [light, shadow]."""
    h, w = atlas.shape[:2]
    tw, th = w // gpu.DIRT_COLS, h // gpu.DIRT_ROWS
    uf = (np.clip(nx, -1.0, 1.0) * 0.5 + 0.5 + bucket) * tw - 0.5
    vf = (np.clip(ny, -1.0, 1.0) * 0.5 + 0.5 + variant) * th - 0.5
    u0, v0 = np.floor(uf), np.floor(vf)
    fu, fv = uf - u0, vf - v0
    x0 = np.clip(u0, 0, w - 1).astype(np.intp)
    x1 = np.clip(u0 + 1, 0, w - 1).astype(np.intp)
    y0 = np.clip(v0, 0, h - 1).astype(np.intp)
    y1 = np.clip(v0 + 1, 0, h - 1).astype(np.intp)
    top = atlas[y0, x0] * (1.0 - fu[..., None]) + atlas[y0, x1] * fu[..., None]
    bot = atlas[y1, x0] * (1.0 - fu[..., None]) + atlas[y1, x1] * fu[..., None]
    out = (top * (1.0 - fv[..., None]) + bot * fv[..., None])[..., :2]
    # The atlas bytes are 0..255; the GL fetch (texture().rg) yields 0..1.
    return out.astype(np.float32) * (1.0 / 255.0)


def _membrane_bake(img: QImage, cc: QPointF, rb: float, bucket: int, variant: int,
                   base: QColor) -> None:
    """Raster mirror of the GLSL membrane block: the dirt-atlas-lit membrane
    fill plus the rim ring, written per pixel at fragment centres - the same
    point model the shader evaluates.  The sprite is Format_ARGB32_Premultiplied,
    whose bytes are BGRA."""
    th = theme.current()
    w, h = img.width(), img.height()
    px = np.arange(w, dtype=np.float32) + 0.5 - cc.x()
    py = np.arange(h, dtype=np.float32) + 0.5 - cc.y()
    qx, qy = np.meshgrid(px, py)
    d = np.sqrt(qx * qx + qy * qy)
    reff = rb                                # the sprite path carries no deformation
    mcov = np.clip(reff - d + 0.5, 0.0, 1.0)
    mu = d / max(reff, 1e-3)
    # R, G, B order (the GL rows carry rgb as red, green, blue); the byte
    # writes below map col[..., 2] -> B slot and col[..., 0] -> R slot.
    mb = np.clip(np.array([base.red(), base.green(), base.blue()], np.float32) / 255.0 * th.memb_tint, 0.0, 1.0)
    a = membrane_alpha_at(mu) * th.memb_opacity
    ls = _dirt_sample(gpu.dirt_atlas(), qx / max(reff, 1e-3), qy / max(reff, 1e-3),
                      bucket, variant) * th.dirt_strength
    a = a * (1.0 - th.dirt_shadow * ls[..., 1]) + 300.0 * th.dirt_light * ls[..., 0]
    lt = np.clip(th.dirt_light * ls[..., 0], 0.0, 1.0)
    c = mb + (0.8 - mb) * lt[..., None]
    fill_a = np.clip(a / 255.0, 0.0, 1.0) * mcov
    col = c * fill_a[..., None]
    # the rim ring composites over the fill (over(): src + dst * (1 - src.a))
    rk = np.clip(1.2 * 0.5 + 0.5 - np.abs(d - reff), 0.0, 1.0)
    pa = gpu.MEMBRANE_PEN / 255.0 * rk
    col = mb * pa[..., None] + col * (1.0 - pa)[..., None]
    buf = np.frombuffer(img.bits(), dtype=np.uint8, count=w * h * 4).reshape(h, w, 4)
    buf[..., 0] = np.clip(col[..., 2] * 255.0 + 0.5, 0, 255)      # B
    buf[..., 1] = np.clip(col[..., 1] * 255.0 + 0.5, 0, 255)      # G
    buf[..., 2] = np.clip(col[..., 0] * 255.0 + 0.5, 0, 255)      # R
    buf[..., 3] = np.clip((pa + fill_a * (1.0 - pa)) * 255.0 + 0.5, 0, 255)


def _mono_membrane_bake(img: QImage, cc: QPointF, rb: float, bucket: int, variant: int,
                        base: QColor | None) -> None:
    """Raster mirror of the GLSL mono membrane block: optional subtle greyscale
    dirt atlas fill scaled by 0.46 * mono_dirt (mono_dirt == 0: clean
    transparent interior) plus a pure white 1 px full rim (mono_rim)."""
    th = theme.current()
    w, h = img.width(), img.height()
    px = np.arange(w, dtype=np.float32) + 0.5 - cc.x()
    py = np.arange(h, dtype=np.float32) + 0.5 - cc.y()
    qx, qy = np.meshgrid(px, py)
    d = np.sqrt(qx * qx + qy * qy)
    reff = rb
    if th.mono_dirt > 0.0 and base is not None:
        mcov = np.clip(reff - d + 0.5, 0.0, 1.0)
        mu = d / max(reff, 1e-3)
        mb_rgb = np.clip(np.array([base.red(), base.green(), base.blue()], np.float32) / 255.0 * th.memb_tint, 0.0, 1.0)
        mb = float(0.299 * mb_rgb[0] + 0.587 * mb_rgb[1] + 0.114 * mb_rgb[2])
        a = membrane_alpha_at(mu) * th.memb_opacity
        ls = _dirt_sample(gpu.dirt_atlas(), qx / max(reff, 1e-3), qy / max(reff, 1e-3),
                          bucket, variant) * th.dirt_strength
        a = a * (1.0 - th.dirt_shadow * ls[..., 1]) + 300.0 * th.dirt_light * ls[..., 0]
        lt = np.clip(th.dirt_light * ls[..., 0], 0.0, 1.0)
        c = mb + (0.8 - mb) * lt
        fill_a = np.clip(a / 255.0, 0.0, 1.0) * mcov * 0.46 * th.mono_dirt
        col = c[..., None] * fill_a[..., None]
    else:
        fill_a = np.zeros((h, w), dtype=np.float32)
        col = np.zeros((h, w, 3), dtype=np.float32)
    rim_c = theme.color("mono_rim")
    rim = np.array([rim_c.red(), rim_c.green(), rim_c.blue()], np.float32) / 255.0
    rk = np.clip(1.0 * 0.5 + 0.5 - np.abs(d - reff), 0.0, 1.0)
    col = rim * rk[..., None] + col * (1.0 - rk)[..., None]
    buf = np.frombuffer(img.bits(), dtype=np.uint8, count=w * h * 4).reshape(h, w, 4)
    buf[..., 0] = np.clip(col[..., 2] * 255.0 + 0.5, 0, 255)      # B
    buf[..., 1] = np.clip(col[..., 1] * 255.0 + 0.5, 0, 255)      # G
    buf[..., 2] = np.clip(col[..., 0] * 255.0 + 0.5, 0, 255)      # R
    buf[..., 3] = np.clip((rk + fill_a * (1.0 - rk)) * 255.0 + 0.5, 0, 255)


def _look_values() -> tuple[float, ...]:
    """The membrane/dirt/cell look values of the active theme, in the order the
    shader reads them: sprite family keys and the backdrop FBO key carry them,
    so a theme change repaints (see PITFALLS.md)."""
    th = theme.current()
    return (th.memb_tint, th.memb_opacity, th.dirt_strength, th.dirt_light, th.dirt_shadow,
            th.cell_brightness, th.cell_saturation, th.cell_opacity, th.cell_gloss)


class CloudPaint:
    def initializeGL(self) -> None:
        self.load_marks["gl_init_start"] = time.perf_counter()
        try:
            self.gpu = gpu.CircleRenderer()
        except Exception:                            # no usable OpenGL 3.3: paint with QPainter
            _log.warning("Circle renderer unavailable. Using QPainter", exc_info=True)
            self.gpu = None
        self.load_marks["gl_init_end"] = time.perf_counter()

    def paintGL(self) -> None:
        if "first_paint_start" not in self.load_marks:
            self.load_marks["first_paint_start"] = time.perf_counter()
        t_paint = time.perf_counter()
        self.sprite_deadline = t_paint + self.SPRITE_BUDGET
        self.text_deadline = self.TEXT_BUDGET
        self._text_spent = 0.0
        self._text_new_glyphs = 0
        self._text_hit_budget = False
        if self.settle_frames > 0:
            # Settle frame: clear to the background only.  The scene is at ~0 fade
            # anyway, and the frame that pays the one-time costs (backdrop buffer,
            # first text, full present) runs a few frames later, on the view itself.
            self.settle_frames -= 1
            qp = QPainter(self)
            qp.fillRect(self.rect(), theme.color("bg"))
            qp.end()
            if "first_paint_end" not in self.load_marks:
                self.load_marks["first_paint_end"] = time.perf_counter()
            self.paint_ms = 0.9 * self.paint_ms + 0.1 * (time.perf_counter() - t_paint) * 1000
            return
        qp = QPainter(self)
        if not qp.isActive():
            return
        qp.setRenderHint(QPainter.SmoothPixmapTransform, False)
        # The hot-cloud set (moving, hovered, pulsing) feeds the software-GL
        # backdrop draw and the scene-ready check at the end of this frame;
        # nothing inside paintGL mutates sim/glow, so build it once and reuse.
        hot = frozenset(set(self.sim)
                        | ({self.hover_cloud} if 0 <= self.hover_cloud < len(self.clouds) else set())
                        | {k[1] for k in self.glow if k[0] == "d"})
        startup_phase = self.startup_phase
        if self.gpu is None or startup_phase is not None:
            qp.fillRect(self.rect(), theme.color("bg"))
        status_alpha, inner_alpha, links_alpha, labels_alpha, chrome_alpha = self._startup_layers()
        if startup_phase is not None:
            t = self._startup_sim_t
            motion_flag = True
            fade = 1.0
        else:
            t = self.panel["t"] if self.panel is not None else self._now()   # an open menu freezes the scene
            motion_flag = self.motion
            fade = min(1.0, (time.monotonic() - self.fade_t0) / 0.35)
        s, ox, oy = self._fit()
        qp.setOpacity(fade)
        if self.gpu is not None:
            has_links = links_alpha > 0.01 and bool(self.links)
            dpr = self._device_scale()
            pw, ph = max(1, round(self.width() * dpr)), max(1, round(self.height() * dpr))
            can_cache_bg = startup_phase is None
            if can_cache_bg:
                sw = self.gpu._software
                hot_set = hot if sw else frozenset()
                w_v, h_v = self.width(), self.height()
                vis_sig = tuple((
                    i, round(ox + c.x * s), round(oy + c.y * s), round(c.r * s),
                    round(self.glow.get(("c", i), 0.0) * 20),
                    round(self._arrival(c) * 20),
                    c.tint.rgba() if c.tint is not None else 0,
                    len(c.groups),
                    bool(getattr(c, "_coalescing", False)),
                    bool(getattr(c, "_hide_membrane", False)),
                    round(getattr(c, "_body_alpha", 1.0) * 20),
                    tuple((round(g.px * s), round(g.py * s)) for g in c.groups if g.px or g.py),
                ) for i, c in enumerate(self.clouds)
                  if not self._dot_cull(ox + c.x * s, oy + c.y * s, c.r * s, w_v, h_v))
                ring_sig = tuple((
                    ri, round(ox + rc.x * s), round(oy + rc.y * s), round(rc.r * s),
                    round(self.glow.get(("r", ri), 0.0) * 20),
                    bool(getattr(rc, "_coalescing", False)),
                    round(getattr(rc, "_body_alpha", 1.0) * 20),
                    # Cells arriving or swapped in a ring sibling must rebuild the backdrop.
                    id(rc.dots), len(rc.dots), round(getattr(rc, "_rad_scale", 1.0) * 100),
                ) for ri, rc in enumerate(getattr(self, "_ring_clouds", ()))
                  if not self._dot_cull(ox + rc.x * s, oy + rc.y * s, rc.r * s, w_v, h_v))
                gather_sig = tuple((
                    round(ox + gc.x * s), round(oy + gc.y * s), round(gc.r * s),
                    round(getattr(gc, "_body_alpha", 1.0) * 20),
                ) for gc in getattr(self, "_gathering_clouds", ()))
                shell_sig = tuple((
                    round(sh.x), round(sh.y), round(sh.rx), round(sh.ry),
                    round(sh.rim_alpha * 20),
                ) for sh in getattr(self, "_shells", ()))
                bg_key = (
                    pw, ph, round(s, 5), round(ox, 1), round(oy, 1),
                    # The motion flag drives the shaders' wobble/spin terms baked into the FBO.
                    round(fade, 3), round(inner_alpha, 3),
                    id(self.clouds), bool(motion_flag),
                    # The membrane/cell look uniforms are baked into the FBO
                    # too (the software backdrop draws the file cells, and the
                    # sprite caches key on them; PITFALLS.md).
                    _look_values(),
                    theme.current().mono_dirt if self.look == "mono" else 0.0,
                    self._rgbf(theme.color("bg")), vis_sig, ring_sig, gather_sig, shell_sig,
                    hot_set if sw else None,
                    self.show_subfolders,
                    self.display_quality,
                    self.look,
                )
                qp.beginNativePainting()
                self.gpu.begin(self.width(), self.height(), t, motion_flag,
                               mono=self.look == "mono", fb_height=ph)

                def _draw_bg():
                    self.gpu.upload("backdrop", self._backdrop_rows(s, ox, oy, inner_alpha=inner_alpha))
                    self.gpu.draw("backdrop", 0.0, 0.0, 1.0, fade)
                    if sw and inner_alpha > 0.01:
                        self._gpu_dots(s, ox, oy, fade * inner_alpha, exclude=hot_set)
                        self._gpu_dots(s, ox, oy, fade * inner_alpha, only=hot_set, dust_mode="only")

                if self._rows_pending(hot_set, backdrop=True):
                    # File rows are still building (a few clouds per frame):
                    # do not cache this incomplete backdrop frame, redraw
                    # until the build finishes or the key changes.  The
                    # backdrop holds the hot clouds' dust rows, so the gate
                    # waits for them too - caching earlier would bake the
                    # dust of a still-building cloud into the backdrop.
                    self.gpu._bg_key = None
                rebuilt = self.gpu.blit_backdrop(self.defaultFramebufferObject(), pw, ph, bg_key,
                                                 self._rgbf(theme.color("bg")), _draw_bg)
                if not has_links:
                    if inner_alpha > 0.01:
                        self._gpu_dots(s, ox, oy, fade * inner_alpha, only=hot_set if sw else None,
                                       dust_mode="skip" if sw else "all")
                    self.gpu.end(finish=rebuilt or inner_alpha > 0.01)
                else:
                    self.gpu.end(finish=rebuilt)
                qp.endNativePainting()
                if has_links:
                    qp.setOpacity(fade * links_alpha)
                    self._paint_links(qp, s, ox, oy, t)
                    if inner_alpha > 0.01 and (not sw or hot_set):
                        qp.beginNativePainting()
                        self.gpu.begin(self.width(), self.height(), t, motion_flag,
                                       mono=self.look == "mono", fb_height=ph)
                        self._gpu_dots(s, ox, oy, fade * inner_alpha, only=hot_set if sw else None,
                                       dust_mode="skip" if sw else "all")
                        self.gpu.end()
                        qp.endNativePainting()
            else:
                qp.beginNativePainting()
                self.gpu.begin(self.width(), self.height(), t, motion_flag,
                               mono=self.look == "mono", fb_height=ph)
                self.gpu.upload("backdrop", self._backdrop_rows(s, ox, oy, inner_alpha=inner_alpha))
                self.gpu.draw("backdrop", 0.0, 0.0, 1.0, fade)
                if not has_links:
                    if inner_alpha > 0.01:
                        self._gpu_dots(s, ox, oy, fade * inner_alpha)
                    elif startup_phase == "scanning" and self._startup_data_attached:
                        self._preupload_gpu_dots()
                self.gpu.end()
                qp.endNativePainting()
                if has_links:
                    qp.setOpacity(fade * links_alpha)
                    self._paint_links(qp, s, ox, oy, t)
                    if inner_alpha > 0.01:
                        qp.beginNativePainting()
                        self.gpu.begin(self.width(), self.height(), t, motion_flag,
                                       mono=self.look == "mono", fb_height=ph)
                        self._gpu_dots(s, ox, oy, fade * inner_alpha)
                        self.gpu.end()
                        qp.endNativePainting()
                    elif startup_phase == "scanning" and self._startup_data_attached:
                        qp.beginNativePainting()
                        self.gpu.begin(self.width(), self.height(), t, motion_flag,
                                       mono=self.look == "mono", fb_height=ph)
                        self._preupload_gpu_dots()
                        self.gpu.end()
                        qp.endNativePainting()
        else:
            self._paint_backdrop(qp, s, ox, oy, t, inner_alpha=inner_alpha)
            if links_alpha > 0.01:
                qp.setOpacity(fade * links_alpha)
                self._paint_links(qp, s, ox, oy, t)
            if inner_alpha > 0.01:
                qp.setOpacity(fade * inner_alpha)
                self._paint_dots(qp, s, ox, oy, t)
        if startup_phase is None and self.analysis_badges:
            qp.setOpacity(fade)
            self._paint_badges(qp, s, ox, oy, t)
        self._label_hits = []      # (box, ring?, index) of the folder names drawn this frame
        if labels_alpha > 0.01:
            self._frame_label_rects = []
            self._frame_exclude_rects = self._overlay_exclude_rects()
            try:
                qp.setOpacity(fade * labels_alpha)
                budget = self.text_deadline
                if self.live_scan and self._live_first_paint:
                    self._live_first_paint = False
                    if len(self.clouds) <= 32:
                        self.text_deadline = 0.0  # show small previews' folder names on the first frame
                self._paint_cloud_labels(qp, s, ox, oy)
                self.text_deadline = budget
                self._paint_group_labels(qp, s, ox, oy)
                if inner_alpha > 0.01 and startup_phase is None:
                    self._paint_file_labels(qp, s, ox, oy, t, fade * inner_alpha)
            finally:
                self._frame_label_rects = None
                self._frame_exclude_rects = None
        qp.setRenderHint(QPainter.Antialiasing, True)      # overlays only; the scene is sprites
        if chrome_alpha > 0.01:
            # Interactive overlays (header, footer, hover tip, info box) must never render
            # blank after scene file labels spend MAX_NEW_GLYPHS on a cold hover frame.
            self.text_deadline = 0.0
            # The header/footer rows cross-fade in after a folder install (the tick
            # keeps frames alive for HUD_FADE_S); the other overlays stay at chrome alpha.
            qp.setOpacity(chrome_alpha * self._hud_fade(time.monotonic()))
            self._paint_header(qp)
            self._paint_footer(qp, s)
            qp.setOpacity(chrome_alpha)
            self._paint_info(qp)
            self._paint_tip(qp)
            self._paint_panel(qp)
            self._paint_toast(qp)
            if status_alpha <= 0.01:
                self._paint_hint(qp)
            # The search overlay sits over the scene and under the help overlay (whose
            # scrim also dims it).
            self._paint_search(qp)
            self._paint_help(qp)
            # Keep the corner menu visible above the help overlay.
            self._paint_menu(qp)
            self._paint_fps(qp)
        if status_alpha > 0.01:
            self.text_deadline = 0.0
            qp.setOpacity(1.0)
            self._paint_startup_status(qp, status_alpha)
        qp.setOpacity(1.0)
        if self.gpu is not None and not getattr(self, "_qp_warmed", False):
            self._qp_warmed = True
            # Exercise each Qt GL2 paint-engine shader variant used by scene labels
            # and overlays during startup warm-up so Mesa llvmpipe compiles them
            # before the first real cloud frame.
            sample = QImage(4, 4, QImage.Format_ARGB32_Premultiplied)
            sample.fill(QColor(1, 1, 1, 1))
            for aa in (False, True):
                qp.setRenderHint(QPainter.Antialiasing, aa)
                for op in (1.0, 0.5):
                    qp.setOpacity(op)
                    qp.drawImage(QPointF(0, 0), sample)
            qp.setOpacity(1.0)
            qp.setPen(Qt.NoPen)
            qp.setBrush(theme.tint("bg", 1))
            qp.drawRect(QRectF(0, 0, 4, 4))
            qp.drawEllipse(QPointF(4, 4), 4.0, 4.0)
            qp.setBrush(Qt.NoBrush)
            qp.setPen(QPen(theme.tint("bg", 1), 1.0))
            qp.drawEllipse(QPointF(4, 4), 4.0, 4.0)
            qp.drawLine(QPointF(0, 0), QPointF(4, 4))
        qp.end()
        # A hot cloud (moving, hovered, pulsing) has no plain slot under
        # software GL: for those, readiness means both split slots are up,
        # so a fully painted frame can still mark the scene ready
        # (``hot`` was built once at the top of this frame).
        if fade >= 1.0 and not self._rows_pending(hot) and not self._text_hit_budget:
            self.scene_frame_ready = True
        if "first_paint_end" not in self.load_marks:
            self.load_marks["first_paint_end"] = time.perf_counter()
        dur_ms = (time.perf_counter() - t_paint) * 1000.0
        self.paint_ms = 0.9 * self.paint_ms + 0.1 * dur_ms
        if startup_phase is not None:
            if not self._startup_first_frame_logged:
                self._startup_first_frame_logged = True
                dt0 = time.monotonic() - self._startup_t0 if self._startup_t0 else 0.0
                self._startup_first_frame_s = dt0
                logging.getLogger("duplitree.ui.app").info(
                    "First startup frame painted at %.3f s (GPU=%s)", dt0, self.gpu is not None)
            if startup_phase == "scanning":
                self._startup_scan_frame_ms.append(dur_ms)

    # -- sprites ----------------------------------------------------------------
    # Demoscene rule: nothing soft is drawn twice. Every gradient blob (membrane, nucleus,
    # gloss, synapse, particle) is rendered once into a sprite and only blitted afterwards.
    # Radii snap to 32 steps per doubling; the blit scales the sprite back to the exact
    # radius, so areas stay true to the data.

    STEPS = 32

    # The subfolder rim takes its group's name hue at this alpha (<= 60), so name and
    # bubble read as one; the neutral membrane fill stays untouched.
    GROUP_RIM_ALPHA = 60

    SPRITE_BUDGET = 0.004   # seconds per frame for drawing new sprites; the rest waits a frame

    # The first frames after a scene load only clear the background: the scene fades in
    # over 350 ms, so at those opacities nothing skipped is visible, and the one-time
    # costs (backdrop buffer, cold text, first full present) land on frames where the
    # view itself - not the preloader behind it - is on screen.  Only the first frame
    # settles: the warm-up's later grab already does a full (empty) paint, so the GPU
    # pipelines are warm by the time the real scene's first full frame runs.
    SETTLE_FRAMES = 1

    # Per-frame budget for rasterising new text lines (Spleen glyphs); measured
    # strictly on glyph rasterisation time (not GL draw time) so frames always
    # make forward progress without stalling the UI thread.
    TEXT_BUDGET = 0.012
    MAX_NEW_GLYPHS = 12     # also cap cold QImage -> GL texture uploads per frame

    def _sprite(self, fam: tuple, b: int, ext: float, paint, exact: bool = False,
                rb: float | None = None) -> tuple[QImage, int]:
        """Sprite of family `fam` at size bucket b, as (image, bucket it was drawn at).

        While the view zooms, new sizes are needed every frame. Drawing all of them at once
        stalls a frame, so past the per-frame budget the nearest size already drawn stands in
        (scaled) and the exact one follows in a later frame.
        """
        key = (fam, b)
        img = self.sprites.get(key)
        if img is None and not exact and time.perf_counter() > self.sprite_deadline:
            near = self.sprite_family.get(fam)
            if near:
                nb = min(near, key=lambda x: (abs(x - b), -x))
                return self.sprites[(fam, nb)], nb
        if img is None:
            rb = rb if rb is not None else 2.0 ** (b / self.STEPS)
            half = math.ceil(rb * ext) + 2
            img = QImage(2 * half, 2 * half, QImage.Format_ARGB32_Premultiplied)
            img.fill(0)
            p = QPainter(img)
            p.setRenderHint(QPainter.Antialiasing)
            paint(p, QPointF(half, half), rb)
            p.end()
            self.sprite_bytes += img.sizeInBytes()
            if self.sprite_bytes > 384 << 20:
                self.sprites.clear()
                self.sprite_family.clear()
                self.sprite_bytes = img.sizeInBytes()
            self.sprites[key] = img
            self.sprite_family.setdefault(fam, set()).add(b)
        return img, b

    def _rb(self, b: int) -> float:
        return 2.0 ** (b / self.STEPS)

    def _bucket(self, rr: float) -> tuple[int, float]:
        b = round(math.log2(max(rr, 0.25)) * self.STEPS)
        return b, 2.0 ** (b / self.STEPS)

    def _overlay(self, qp: QPainter, img: QImage, x: float, y: float, scale: float,
                 alpha: float, rot: float = 0.0) -> None:
        old = qp.opacity()
        qp.setOpacity(old * alpha)
        self._blit(qp, img, x, y, scale, rot)
        qp.setOpacity(old)

    @staticmethod
    def _blit(qp: QPainter, img: QImage, x: float, y: float, scale: float,
              rot: float = 0.0) -> None:
        if rot:
            # A shaped sprite is shared between orientations: rotate it about
            # its centre at blit time (the cell's long-axis orientation).
            qp.save()
            qp.translate(x, y)
            qp.rotate(math.degrees(rot))
            w = img.width() * scale
            qp.drawImage(QRectF(-w / 2, -w / 2, w, w), img)
            qp.restore()
        elif abs(scale - 1.0) < 0.02:
            qp.drawImage(round(x) - img.width() // 2, round(y) - img.height() // 2, img)
        else:
            w = img.width() * scale
            qp.drawImage(QRectF(round(x - w / 2), round(y - w / 2), round(w), round(w)), img)

    def _cell_sprites(self, base: QColor, rr: float, hot: bool,
                      shape: int = gpu.CIRCLE) -> tuple[QImage, QImage, float]:
        """(membrane + gloss, nucleus, scale) for a jellyfish cell of radius rr.
        A shaped cell (capsule/ellipse/amoeba/...) draws its shape polygon as
        the outline; the sprite family carries the shape and the caller blits
        it rotated by the cell's orientation.  Circles keep the plain ellipse
        sprite path."""
        b, rb = self._bucket(rr)
        rgb = base.rgb()
        boost = 1.35 if hot else 1.0
        th = theme.current()
        # Cell look (theme): the base colour first goes through the vertex
        # shader's cb - a grey/colour saturation mix, scaled by the brightness
        # and clamped to 0..1 - and the body/pen alphas scale by cell_opacity,
        # the gloss centre by cell_gloss.  The nucleus keeps the untouched base
        # colour and alphas.
        r0, g0, b0 = base.redF(), base.greenF(), base.blueF()
        luma = 0.299 * r0 + 0.587 * g0 + 0.114 * b0
        adj = QColor(*[round(255 * min(1.0, max(0.0, (luma + (v - luma) * th.cell_saturation)
                                            * th.cell_brightness)))
                       for v in (r0, g0, b0)])

        def tone(alpha: float, light: int = 100) -> QColor:
            col = QColor(adj).lighter(light)
            col.setAlpha(max(0, min(255, int(alpha * boost * th.cell_opacity))))
            return col

        def nucleus_tone(alpha: float, light: int = 100) -> QColor:
            col = QColor(base).lighter(light)
            col.setAlpha(max(0, min(255, int(alpha * boost))))
            return col

        def membrane(p: QPainter, c: QPointF, r: float) -> None:
            # The body gradient reaches the shape's widest tip (a circle keeps
            # its own radius, today's sprite exactly).
            gr = r * (_shape_extent(shape) if shape != gpu.CIRCLE else 1.0)
            body = QRadialGradient(c, gr)
            body.setColorAt(0.00, tone(18, 130))
            body.setColorAt(0.55, tone(34))
            body.setColorAt(0.88, tone(85))
            body.setColorAt(0.97, tone(170, 115))
            body.setColorAt(1.00, tone(60, 140))
            p.setPen(QPen(theme.tint("white", 200), 1.5) if hot else QPen(tone(120, 150), 0.8))
            p.setBrush(QBrush(body))
            if shape == gpu.CIRCLE:
                p.drawEllipse(c, r, r)
            else:
                outline = _shape_outline(shape, c, r)
                p.drawPath(outline)
                p.setClipPath(outline)
            g = QPointF(c.x() - r * 0.38, c.y() - r * 0.42)
            gloss = QRadialGradient(g, r * 0.32)
            gloss.setColorAt(0.0, theme.tint("white", max(0, min(255, int(70 * th.cell_gloss * boost)))))
            gloss.setColorAt(1.0, theme.tint("white", 0))
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(gloss))
            p.drawEllipse(g, r * 0.32, r * 0.32)

        def nucleus(p: QPainter, c: QPointF, r: float) -> None:
            core = QRadialGradient(c, r * 0.38)
            core.setColorAt(0.0, nucleus_tone(90, 160))
            core.setColorAt(1.0, nucleus_tone(0))
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(core))
            p.drawEllipse(c, r * 0.38, r * 0.38)

        ext = 1.0 if shape == gpu.CIRCLE else _shape_extent(shape)
        mem, b = self._sprite(("cell", rgb, hot, shape) + _look_values(), b, ext, membrane)
        nuc, _ = self._sprite(("nuc", rgb, hot), b, 0.4, nucleus, exact=True)   # small, always matches
        return mem, nuc, rr / self._rb(b)

    # -- mono painting ------------------------------------------------------------
    # The mono look: black and white only - an opaque mono_fill body inside the
    # shape, a screen-space 8x8 Bayer ordered-dither dot mask (mono_dot at
    # alpha 0.9, 1 px whole pixels, clipped to the shape) once the screen radius
    # reaches 6 px, and a 1 px mono_rim contour (dotted L1-3, dashed L4-6, full
    # L7-8 and none) on top; membranes carry an optional greyscale dirt map
    # (mono_dirt) and a pure white 1 px full rim.  No gloss, no nucleus, no glow.
    # Mono cells paint directly in screen space so the Bayer mask never rotates
    # or scales with the cell; the cached disc and membrane families carry the
    # look so colour and mono sprites never mix.

    def _paint_mono_cell(self, qp: QPainter, x: float, y: float, rr: float,
                         level: int, shape: int, orient: float = 0.0) -> None:
        """One mono file cell painted directly in screen space: opaque
        mono_fill body, screen-space 8x8 Bayer ordered-dither mask clipped to
        the shape when rr >= 6 and level > 0, and a 1 px mono_rim contour
        (dotted/dashed/full by level) on top."""
        rr = max(rr, 1.0)
        if shape == gpu.CIRCLE:
            path = QPainterPath()
            path.addEllipse(QPointF(x, y), rr, rr)
        else:
            path = _shape_outline(shape, QPointF(0.0, 0.0), rr)
            tf = QTransform()
            tf.translate(x, y)
            if orient:
                tf.rotateRadians(orient)
            path = tf.map(path)
        qp.save()
        qp.setRenderHint(QPainter.Antialiasing, True)
        qp.setPen(Qt.NoPen)
        qp.setBrush(theme.color("mono_fill"))
        qp.drawPath(path)
        lv = int(level)
        if lv > 0 and rr >= 6.0:
            br = path.boundingRect().toAlignedRect()
            qp.save()
            qp.setClipPath(path)
            qp.setRenderHint(QPainter.Antialiasing, False)
            qp.setBrushOrigin(0, 0)
            qp.fillRect(br, QBrush(gpu.mono_tile(lv)))
            qp.restore()
        qp.setBrush(Qt.NoBrush)
        qp.setPen(gpu.mono_contour_pen(lv))
        qp.drawPath(path)
        qp.restore()

    def _mono_disc_sprite(self, rr: float) -> tuple[QImage, float]:
        """The mono tiny cell (rr < 4): a plain mono_memb disc, the one shape a
        cell that small can still carry."""
        b, _ = self._bucket(rr)

        def paint(p: QPainter, c: QPointF, r: float) -> None:
            p.setPen(Qt.NoPen)
            p.setBrush(theme.color("mono_memb"))
            p.drawEllipse(c, r, r)
        img, b = self._sprite(("mono_disc",), b, 1.0, paint)
        return img, rr / self._rb(b)

    def _mono_membrane_paint(self, base: QColor | None = None, bucket: int = 0, variant: int = 0):
        """The mono membrane: optional subtle greyscale dirt map (mono_dirt)
        and a pure white 1 px full rim (mono_rim)."""
        def paint(p: QPainter, c: QPointF, r: float) -> None:
            _mono_membrane_bake(p.device(), c, r, bucket, variant, base)
        return paint

    def _disc_sprite(self, color: QColor, rr: float) -> tuple[QImage, float]:
        b, rb = self._bucket(rr)

        def paint(p: QPainter, c: QPointF, r: float) -> None:
            p.setPen(Qt.NoPen)
            p.setBrush(color)
            p.drawEllipse(c, r, r)
        img, b = self._sprite(("disc", color.rgba()), b, 1.0, paint)
        return img, rr / self._rb(b)

    def _dust_sprite(self, rr: float, hot: bool, shape: int = gpu.CIRCLE) -> tuple[QImage, float]:
        """The dust puff: the aggregate's amoeba outline with the dotted rim
        (a shape-0 dot keeps today's circle sprite); the family carries the
        shape.  In mono, the dust colours are desaturated to greyscale luma."""
        b, rb = self._bucket(max(rr, 1.0))
        mono = getattr(self, "look", "colour") == "mono"

        def _grey(col: QColor) -> QColor:
            if not mono:
                return col
            lum = round(0.299 * col.red() + 0.587 * col.green() + 0.114 * col.blue())
            return QColor(lum, lum, lum, col.alpha())

        def paint(p: QPainter, c: QPointF, r: float) -> None:
            p.setPen(Qt.NoPen)
            p.setBrush(_grey(theme.tint("dust_fill", 24 if hot else 8)))
            if shape == gpu.CIRCLE:
                p.drawEllipse(c, r, r)
            else:
                p.drawPath(_shape_outline(shape, c, r))
        ext = 1.0 if shape == gpu.CIRCLE else _shape_extent(shape)
        fam = ("mono_dust", hot, shape) if mono else ("dust", hot, shape)
        img, b = self._sprite(fam, b, ext, paint)
        return img, max(rr, 1.0) / self._rb(b)

    def _synapse_sprite(self, rr: float, big: bool) -> tuple[QImage, float]:
        """Synapse bubble: a solid core with the duplicate's own area, plus a soft halo.
        Grey at rest; only the hovered one (big) lights up white."""
        b, rb = self._bucket(rr)

        def paint(p: QPainter, c: QPointF, r: float) -> None:
            halo = QRadialGradient(c, r * 1.6 + 4)
            halo.setColorAt(0.0, theme.tint("white", 200) if big else theme.tint("syn_halo", 40))
            halo.setColorAt(1.0, theme.tint("white", 0) if big else theme.tint("syn_halo", 0))
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(halo))
            p.drawEllipse(c, r * 1.6 + 4, r * 1.6 + 4)
            core = QRadialGradient(c, r)
            core.setColorAt(0.0, theme.tint("white", 240) if big else theme.tint("syn_core_0", 110))
            core.setColorAt(0.85, theme.tint("white", 200) if big else theme.tint("syn_core_1", 110))
            core.setColorAt(1.0, theme.tint("white", 255) if big else theme.tint("syn_core_2", 130))
            p.setBrush(QBrush(core))
            p.drawEllipse(c, r, r)
        img, b = self._sprite(("syn", big), b, 1.6 + 4 / rb, paint)
        return img, rr / self._rb(b)

    def _particle_sprite(self, color: QColor, level: int) -> QImage:
        """Light particle: one soft radial gradient (bright core, faint halo),
        at alpha level/15."""
        k = level / 15

        def paint(p: QPainter, c: QPointF, r: float) -> None:
            core = theme.color("white") if color.red() > 240 and color.green() > 240 else QColor(color).lighter(160)
            grad = QRadialGradient(c, r)
            grad.setColorAt(0.0, QColor(core.red(), core.green(), core.blue(), int(255 * k)))
            grad.setColorAt(0.35, QColor(color.red(), color.green(), color.blue(), int(45 * k)))
            grad.setColorAt(1.0, QColor(color.red(), color.green(), color.blue(), 0))
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(grad))
            p.drawEllipse(c, r, r)
        return self._sprite(("pt", color.rgb(), level), 0, 1.0, paint, exact=True, rb=4.4)[0]

    # -- scene ------------------------------------------------------------------

    def _seed(self, path: str) -> float:
        """The per-bubble dirt seed, stable across frames: crc32 of the path,
        cached per view (both _backdrop_rows and the raster paint ask every frame)."""
        cache = getattr(self, "_seed_cache", None)
        if cache is None:
            cache = self._seed_cache = {}
        s = cache.get(path)
        if s is None:
            s = cache[path] = gpu.membrane_seed(path)
        return s

    def _membrane_paint(self, base: QColor, bucket: int, variant: int):
        """The dirt-atlas-lit membrane baked into the sprite, so a blit is
        exactly what the GPU draws (one extra blit would measurably slow the
        raster path).  `bucket`/`variant` pick the atlas tile: the bucket from
        the bubble's unscaled world radius, the variant from its seed."""
        def paint(p: QPainter, cc: QPointF, r: float) -> None:
            _membrane_bake(p.device(), cc, r, bucket, variant, base)
        return paint

    def _rgbf(self, color: QColor) -> tuple[float, float, float]:
        key = color.rgb()
        v = self.rgb_cache.get(key)
        if v is None:
            v = self.rgb_cache[key] = (color.redF(), color.greenF(), color.blueF())
        return v

    def _hud_fade(self, now: float) -> float:
        """Header/footer HUD fade share 0..1 after a folder install: 0 at the
        install onset (``_hud_onset``, clouds.py), eased smoothstep to 1 over
        HUD_FADE_S; 1.0 once the window is over (or never started, 0.0 onset).
        The tick keeps frames alive for the same window (clouds.py keep-alive)."""
        hud = min(1.0, (now - self._hud_onset) / self.HUD_FADE_S)
        return hud * hud * (3.0 - 2.0 * hud)

    def _tint_blend(self, c) -> float:
        """Grey -> folder tint crossfade share for one cloud's membrane (paint side).

        1.0 when the cloud already carried its tint when it was first painted (a
        way-back install) or the crossfade is over; a cloud painted while its tint
        was still None that then receives one (the first loader delivery) fades in
        from the neutral grey over TINT_FADE_S, so the membrane never pops.  The
        state is keyed by path and cleared with the scene install.
        """
        if c.tint is None:
            self._tint_grey.add(c.path)
            self._tint_onset.pop(c.path, None)
            return 1.0
        if c.path not in self._tint_grey:
            return 1.0
        now = time.monotonic()
        onset = self._tint_onset.get(c.path)
        if onset is None:
            onset = self._tint_onset[c.path] = now
        blend = (now - onset) / self.TINT_FADE_S
        if blend >= 1.0:
            self._tint_grey.discard(c.path)
            self._tint_onset.pop(c.path, None)
            return 1.0
        return blend

    def _backdrop_rows(self, s: float, ox: float, oy: float, inner_alpha: float = 1.0):
        """Dissolving/coalescing shells, ring siblings, active clouds, and gathering
        membranes, plus subfolder bubbles, in screen pixels (culled to the viewport)."""
        out = []
        grp = self._rgbf(theme.color("subfolder"))
        neutral_rgb = self._rgbf(theme.color("folder_tint"))
        M = gpu.MEMBRANE
        startup_phase = self.startup_phase
        w, h = self.width(), self.height()
        mono = self.look == "mono"
        a0 = 0.46

        # Layer 1: Dissolving / coalescing opened-folder membrane shells
        if startup_phase is None:
            for sh in getattr(self, "_shells", ()):
                sr = 0.5 * (sh.rx + sh.ry)
                if sr < 1.0 or sh.rim_alpha < 0.008 or self._dot_cull(sh.x, sh.y, sr, w, h):
                    continue
                srgb = self._rgbf(sh.color or theme.color("folder_tint"))
                sa = sh.rim_alpha if mono else min(1.0, sh.rim_alpha * 0.72)
                out.append((sh.x, sh.y, sr, M, *srgb, sa, sh.world_r, self._seed(sh.path), 0.0, 0.0))

        # Layer 2: Loose ring sibling membranes (always fully opaque, never dissolved)
        if startup_phase is None:
            for ri, rc in enumerate(getattr(self, "_ring_clouds", ())):
                if getattr(rc, "_coalescing", False):
                    continue
                ba = getattr(rc, "_body_alpha", 1.0)
                rr = rc.r * s
                cx, cy = ox + rc.x * s, oy + rc.y * s
                if rr < 0.5 or ba < 0.012 or self._dot_cull(cx, cy, rr, w, h):
                    continue
                rgb = self._rgbf(rc.tint or theme.color("folder_tint"))
                glow = self.glow.get(("r", ri), 0.0)
                a_tot = 1.0 if mono else (a0 + 0.4 * glow * (1.0 - a0) if glow > 0.01 else a0)
                out.append((cx, cy, rr, M, *rgb, a_tot * ba,
                            getattr(rc, "_base_r", rc.r), self._seed(rc.path), 0.0, 0.0))
                if self.show_subfolders and inner_alpha > 0.01 and rc.groups:
                    gs = s * getattr(rc, "_rad_scale", 1.0)
                    ga = (1.0 if mono else 0.36) * inner_alpha * ba
                    for g in rc.groups:
                        gr = g.r * gs
                        if gr < 2.0:
                            continue
                        gx = cx + (g.x + g.px) * gs
                        gy = cy + (g.y + g.py) * gs
                        if self._dot_cull(gx, gy, gr, w, h):
                            continue
                        g_rgb = self._rgbf(g.tint) if g.tint is not None else grp
                        out.append((gx, gy, gr, M, *g_rgb, ga, g.r, self._seed(g.path), 0.0, 0.0))

        # Layer 3: Active folder clouds and their subfolder bubbles
        for ci, c in enumerate(self.clouds):
            cx, cy = ox + c.x * s, oy + c.y * s
            if startup_phase is not None:
                rr, deform_amp, phase_d, freq_d, tint_blend, rad_scale = self._startup_cell_visual(c, s)
                seed = phase_d            # the embryo's phase doubles as the dirt seed
                ba = 1.0
            else:
                rr = c.r * s
                deform_amp = freq_d = 0.0
                seed = self._seed(c.path)
                tint_blend = self._tint_blend(c)
                rad_scale = getattr(c, "_rad_scale", 1.0)
                ba = getattr(c, "_body_alpha", 1.0)
            if rr < 0.5 or ba < 0.012 or self._dot_cull(cx, cy, rr * (1.0 + deform_amp), w, h):
                continue
            target_rgb = self._rgbf(c.tint or theme.color("folder_tint"))
            rgb = (tuple(n + (v - n) * tint_blend for n, v in zip(neutral_rgb, target_rgb))
                   if tint_blend < 1.0 else target_rgb)
            glow = self.glow.get(("c", ci), 0.0) if startup_phase is None else 0.0
            a_tot = 1.0 if mono else (a0 + 0.4 * glow * (1.0 - a0) if glow > 0.01 else a0)
            if not getattr(c, "_coalescing", False) and not getattr(c, "_hide_membrane", False):
                world_r = getattr(c, "_base_r", c.r) if startup_phase is None else c.r
                out.append((cx, cy, rr, M, *rgb, a_tot * ba, world_r, seed, deform_amp, freq_d))
            if self.show_subfolders and inner_alpha > 0.01 and c.groups and not getattr(c, "_coalescing", False):
                a = (1.0 if mono else 0.36) * inner_alpha * self._arrival(c) * ba
                gs = s * rad_scale
                for g in c.groups:
                    gr = g.r * gs
                    if gr < 2.0:
                        continue
                    gx = cx + (g.x + g.px) * gs
                    gy = cy + (g.y + g.py) * gs
                    if self._dot_cull(gx, gy, gr, w, h):
                        continue
                    g_rgb = self._rgbf(g.tint) if g.tint is not None else grp
                    out.append((gx, gy, gr, M, *g_rgb, a, g.r, self._seed(g.path), 0.0, 0.0))

        # Layer 4: Transient gathering children coalescing back into a restoring parent bubble
        if startup_phase is None:
            for gc in getattr(self, "_gathering_clouds", ()):
                ba = getattr(gc, "_body_alpha", 1.0)
                rr = gc.r * s
                cx, cy = ox + gc.x * s, oy + gc.y * s
                if rr < 0.8 or ba < 0.012 or self._dot_cull(cx, cy, rr, w, h):
                    continue
                rgb = self._rgbf(gc.tint or theme.color("folder_tint"))
                a_tot = 1.0 if mono else a0
                out.append((cx, cy, rr, M, *rgb, a_tot * ba,
                            getattr(gc, "_base_r", gc.r), self._seed(gc.path), 0.0, 0.0))
        return gpu.rows(out)

    def _filter_quality_rows(self, rows, bx, by, owner):
        """The display quality thins the SPECK swirl rows: medium keeps every
        second one, low keeps none; file, dust and gone rows are untouched."""
        if self.display_quality == "high" or not len(rows):
            return rows, bx, by, owner
        speck = rows[:, 3] == gpu.SPECK
        if not speck.any():
            return rows, bx, by, owner
        if self.display_quality == "low":
            keep = ~speck
        else:
            keep = np.ones(len(rows), dtype=bool)
            keep[np.flatnonzero(speck)[1::2]] = False
        return rows[keep], bx[keep], by[keep], owner[keep]

    def _cloud_rows(self, c: Cloud) -> tuple:
        """(dots, rows, bx, by, owner) for one cloud's files; the rows come from dot_rows,
        which the loader thread runs with the delivery (fallback: built on demand).

        The display quality thins the SPECK swirl rows here, at the one point every
        GPU row build runs through; the loader-delivered rows get the same filter
        in _tick before they are installed (no dot_rows rebuild on the UI thread)."""
        rows, bx, by, owner = dot_rows(c.dots, mono=self.look == "mono")
        rows, bx, by, owner = self._filter_quality_rows(rows, bx, by, owner)
        return c.dots, rows, bx, by, owner

    ROWS_PER_FRAME = 6      # cloud row buffers built/uploaded per frame: spreads the one-time
                            # build and cold GPU upload cost over the first frames after a load

    @staticmethod
    def _dot_cull(cx: float, cy: float, rr: float, w: int, h: int) -> bool:
        """A cloud's file disk is off screen (the same test as the draw below)."""
        return cx + rr < 0 or cy + rr < 0 or cx - rr > w or cy - rr > h

    def _slot_dots(self) -> dict:
        """The dots object each GPU slot was uploaded from: the identity
        check of :meth:`_rows_pending`.  Created lazily, so a view built
        without the full init (test harnesses) still works."""
        dots = getattr(self, "gpu_slot_dots", None)
        if dots is None:
            dots = self.gpu_slot_dots = {}
        return dots

    def _rows_pending(self, hot_set: frozenset[int] | None = None,
                      backdrop: bool = False) -> bool:
        """True while GPU row buffers are still being built after a load (F13): the scene
        is not at rest until the last file cloud's buffer is up, so the tick keeps
        repainting (the idle-skip of F13 must not stall the tail of the build budget).

        A slot counts as ready only when the dots object its rows were uploaded
        from is still the cloud's current dots: a loader delivery replaces
        ``c.dots`` with a new list, so a slot still holding the previous
        generation's rows fails the identity check and stays pending until the
        next pass re-uploads it.  A cloud whose rows sit up to date in the
        plain ``("c", ci)`` slot is ready, except a hot cloud seen by the
        backdrop: the backdrop draws its dust from the split
        ``("c", ci, "only")`` slot, so that cloud is ready for the backdrop
        only once the dust is in (caching it earlier would bake the dust of a
        still-building cloud into the backdrop).  Any other plain cloud is
        still building.  The hot clouds of ``hot_set`` live in split slots
        instead under software GL (their dust rows in ``("c", ci, "only")``
        inside the backdrop, their file rows in ``("c", ci, "skip")`` redrawn
        every frame): with ``backdrop`` they count once their dust is in the
        backdrop, and for the scene-ready check once both split slots are up -
        a missing one means the last frame still owed that cloud a pass."""
        if self.gpu is None:
            return False
        if getattr(self, "_ring_rows_pending", False):
            return True
        slots = self.gpu.slots
        dots = self._slot_dots()
        for ci, c in enumerate(self.clouds):
            if not c.dots:
                continue
            st = self.gpu_static.get(ci)
            hot = hot_set is not None and ci in hot_set
            # a slot is fresh only if the dots its rows were uploaded from
            # are still the cloud's current dots (a delivery replaces
            # c.dots, the uploaded rows then hold the old generation)
            plain = ("c", ci) in slots and st is not None and st[0] is c.dots \
                and dots.get(("c", ci)) is c.dots
            only = ("c", ci, "only") in slots \
                and dots.get(("c", ci, "only")) is c.dots
            skip = ("c", ci, "skip") in slots \
                and dots.get(("c", ci, "skip")) is c.dots
            if not (backdrop and hot) and plain:
                continue
            if not hot:
                return True
            if not only:
                return True
            if not backdrop and not skip:
                return True
        return False

    def _preupload_gpu_dots(self) -> None:
        """Upload cold file-cell GPU buffers while still in embryonic prep, without drawing."""
        if self.gpu is None:
            return
        built = 0
        uploaded = 0
        for ci, c in enumerate(self.clouds):
            if not c.dots:
                continue
            st = self.gpu_static.get(ci)
            fresh = st is None or st[0] is not c.dots
            cold_slot = ("c", ci) not in self.gpu.slots
            if fresh:
                if built >= self.ROWS_PER_FRAME:
                    continue
                built += 1
                st = self.gpu_static[ci] = self._cloud_rows(c)
            if fresh or cold_slot:
                if cold_slot and uploaded >= self.ROWS_PER_FRAME:
                    continue
                if cold_slot:
                    uploaded += 1
                self.gpu.upload(("c", ci), st[1])
                self._slot_dots()[("c", ci)] = c.dots

    def _upload_dot_rows(self, slot_key, c: Cloud, rows, bx, by, owner, glows) -> None:
        if len(rows):
            n = len(c.dots)
            groups = c.groups
            if any(g.px or g.py for g in groups):
                px = np.array([d.px + (groups[d.g].px if 0 <= d.g < len(groups) else 0.0) for d in c.dots], dtype=np.float32)
                py = np.array([d.py + (groups[d.g].py if 0 <= d.g < len(groups) else 0.0) for d in c.dots], dtype=np.float32)
            else:
                px = np.array([d.px for d in c.dots], dtype=np.float32)
                py = np.array([d.py for d in c.dots], dtype=np.float32)
            rr_arr = np.array([d.r * d.hscale for d in c.dots], dtype=np.float32)
            rows[:, 0] = bx + px[owner]
            rows[:, 1] = by + py[owner]
            rows[:, 2] = rr_arr[owner]
            g = np.zeros(n, dtype=np.float32)
            for di, v in glows:
                if di < n:
                    g[di] = v
            # Column 8 on SPECK rows carries the per-speck size scale (read by the
            # shader); hover glow applies to every other row kind.
            mask = rows[:, 3] != gpu.SPECK
            rows[mask, 8] = g[owner[mask]]
        self.gpu.upload(slot_key, rows)
        self._slot_dots()[slot_key] = c.dots

    def _gpu_dots(self, s: float, ox: float, oy: float, fade: float,
                  only: frozenset[int] | None = None,
                  exclude: frozenset[int] | None = None,
                  dust_mode: str = "all") -> None:
        """Every cloud's files: uploaded once, then only moved by the camera."""
        startup_phase = getattr(self, "startup_phase", None)
        hot = set(self.sim)
        glow_of: dict[int, list] = {}
        for key, v in self.glow.items():
            if key[0] == "d":
                hot.add(key[1])
                glow_of.setdefault(key[1], []).append((key[2], v))
        w, h = self.width(), self.height()
        keys = {"backdrop"}
        built = 0
        uploaded = 0
        for ci in sorted((ci for ci, c in enumerate(self.clouds) if c.dots),
                         key=lambda ci: self._dot_cull(
                             ox + self.clouds[ci].x * s, oy + self.clouds[ci].y * s,
                             self.clouds[ci].r * s, w, h)):
            c = self.clouds[ci]
            slot_key = ("c", ci) if dust_mode == "all" else ("c", ci, dust_mode)
            keys.add(slot_key)
            if only is not None and ci not in only:
                continue
            if exclude is not None and ci in exclude:
                continue
            st = self.gpu_static.get(ci)
            fresh = st is None or st[0] is not c.dots
            cold_slot = slot_key not in self.gpu.slots
            if fresh:
                if built >= self.ROWS_PER_FRAME:
                    continue
                built += 1
                st = self.gpu_static[ci] = self._cloud_rows(c)
            if dust_mode == "only":
                # A cloud whose dots changed since the slot was last
                # uploaded (a loader delivery replaces c.dots) holds the
                # previous generation's dust rows in the "only" slot:
                # re-upload even though the slot exists and the static
                # rows are already rebuilt.
                if (fresh or cold_slot or ci in hot or ci in self.gpu_hot
                        or self._slot_dots().get(slot_key) is not c.dots):
                    rows = st[1]
                    mask = (rows[:, 3] == gpu.DUST) | (rows[:, 3] == gpu.SPECK)
                    self.gpu.upload(slot_key, rows[mask])
                    self._slot_dots()[slot_key] = c.dots
            elif dust_mode == "skip":
                if (ci in hot or ci in self.gpu_hot or fresh or cold_slot
                        or self._slot_dots().get(slot_key) is not c.dots):
                    _, rows, bx, by, owner = st[:5]
                    if len(st) < 6:
                        mask = (rows[:, 3] != gpu.DUST) & (rows[:, 3] != gpu.SPECK)
                        sub = (rows[mask].copy(), bx[mask].copy(), by[mask].copy(), owner[mask].copy())
                        st = self.gpu_static[ci] = (*st[:5], sub)
                    self._upload_dot_rows(slot_key, c, *st[5], glow_of.get(ci, ()))
            elif (ci in hot or ci in self.gpu_hot or fresh or cold_slot
                    or self._slot_dots().get(slot_key) is not c.dots):
                if cold_slot and uploaded >= self.ROWS_PER_FRAME:
                    continue
                if cold_slot:
                    uploaded += 1
                self._upload_dot_rows(slot_key, c, *st[1:5], glow_of.get(ci, ()))
            cx, cy = ox + c.x * s, oy + c.y * s
            if startup_phase is not None:
                rr, _, _, _, _, rad_scale = self._startup_cell_visual(c, s)
                draw_scale = s * rad_scale
                ba = 1.0
            else:
                rr = c.r * s
                rad_scale = getattr(c, "_rad_scale", 1.0)
                draw_scale = s * rad_scale
                ba = getattr(c, "_body_alpha", 1.0)
            if getattr(c, "_coalescing", False) or ba < 0.012 or self._dot_cull(cx, cy, rr, w, h):
                continue
            self.gpu.draw(slot_key, cx, cy, draw_scale, fade * self._arrival(c) * ba)
        # Draw already-loaded file cells inside loose ring siblings (shrinking with them)
        if startup_phase is None and only is None and dust_mode != "skip":
            ring_static = self.__dict__.setdefault("_gpu_ring_static", {})
            live_ring_ids: set[int] = set()
            ring_deferred = False
            for rc in getattr(self, "_ring_clouds", ()):
                if not rc.dots or getattr(rc, "_coalescing", False):
                    continue
                ba = getattr(rc, "_body_alpha", 1.0)
                rr = rc.r * s
                cx, cy = ox + rc.x * s, oy + rc.y * s
                if rr < 4.0 or ba < 0.012 or self._dot_cull(cx, cy, rr, w, h):
                    continue
                rid = id(rc)
                live_ring_ids.add(rid)
                rslot = ("ring", rid)
                keys.add(rslot)
                rst = ring_static.get(rid)
                if rst is None or rst[0] is not rc.dots or rst[1] != self.look or rst[2] != self.display_quality:
                    if built >= self.ROWS_PER_FRAME:
                        ring_deferred = True
                        continue
                    built += 1
                    rst = ring_static[rid] = (rc.dots, self.look, self.display_quality, *self._cloud_rows(rc))
                if rslot not in self.gpu.slots or self._slot_dots().get(rslot) is not rc.dots:
                    self.gpu.upload(rslot, rst[4])
                    self._slot_dots()[rslot] = rc.dots
                draw_scale = s * getattr(rc, "_rad_scale", 1.0)
                self.gpu.draw(rslot, cx, cy, draw_scale, fade * ba)
            self._ring_rows_pending = ring_deferred
            for rid in [k for k in ring_static if k not in live_ring_ids]:
                del ring_static[rid]
        if only is None and exclude is None:
            self.gpu_hot = hot
            for ci in [k for k in self.gpu_static if k >= len(self.clouds)]:
                del self.gpu_static[ci]
            dots = self._slot_dots()
            for key in [k for k in dots if k not in keys]:
                del dots[key]
            self.gpu.keep_only(keys)
        elif only is not None:
            self.gpu_hot = hot

    @staticmethod
    def _paint_deformed_membrane(qp: QPainter, cx: float, cy: float, rr: float, base: QColor,
                                 deform_amp: float, phase_d: float, freq_d: float, t: float,
                                 mono: bool = False) -> None:
        """QPainter mirror of the GLSL membrane deformation shader."""
        path = QPainterPath()
        steps = 48
        for i in range(steps):
            ang = i * math.tau / steps
            wave = (0.55 * math.sin(2.0 * ang + t * 0.75 + phase_d)
                    + 0.30 * math.cos(3.0 * ang - t * 0.55 + phase_d * 1.7)
                    + 0.15 * math.sin(4.0 * ang + t * 0.42 + freq_d))
            r_eff = rr * (1.0 + deform_amp * wave)
            px = cx + r_eff * math.cos(ang)
            py = cy + r_eff * math.sin(ang)
            if i == 0:
                path.moveTo(px, py)
            else:
                path.lineTo(px, py)
        path.closeSubpath()
        qp.save()
        qp.setRenderHint(QPainter.Antialiasing, True)
        if mono:
            qp.setPen(QPen(theme.color("mono_rim"), 1.0))
            qp.setBrush(Qt.NoBrush)
        else:
            qp.setPen(_membrane_pen(base))
            qp.setBrush(QBrush(_membrane_gradient(QPointF(cx, cy), rr * (1.0 + deform_amp), base)))
        qp.drawPath(path)
        qp.restore()

    def _blit_membrane(self, qp: QPainter, cx: float, cy: float, rr: float,
                       world_r: float, path: str, base: QColor) -> None:
        if self.look == "mono":
            b, _ = self._bucket(rr)
            th = theme.current()
            if th.mono_dirt > 0.0:
                seed = self._seed(path)
                variant = 0 if seed < 0.5 else 1
                bucket = gpu.dirt_bucket(world_r)
                fam = ("mono_cloud", base.rgb(), variant, bucket,
                       _look_values(), th.mono_dirt, theme.color("mono_rim").rgba())
                paint_fn = self._mono_membrane_paint(base, bucket, variant)
            else:
                fam = ("mono_cloud", 0, theme.color("mono_rim").rgba())
                paint_fn = self._mono_membrane_paint()
            img, b = self._sprite(fam, b, 1.0, paint_fn)
            self._blit(qp, img, cx, cy, rr / self._rb(b))
        else:
            b, _ = self._bucket(rr)
            seed = self._seed(path)
            variant = 0 if seed < 0.5 else 1
            bucket = gpu.dirt_bucket(world_r)
            img, b = self._sprite(("cloud", base.rgb(), variant, bucket, _look_values()),
                                  b, 1.0, self._membrane_paint(base, bucket, variant))
            self._blit(qp, img, cx, cy, rr / self._rb(b))

    def _paint_backdrop(self, qp: QPainter, s: float, ox: float, oy: float, t: float,
                        inner_alpha: float = 1.0) -> None:
        old = qp.opacity()
        neutral = theme.color("folder_tint")
        startup_phase = self.startup_phase
        a0 = 0.46

        # Layer 1: Dissolving / coalescing opened-folder membrane shells
        if startup_phase is None:
            for sh in getattr(self, "_shells", ()):
                sr = 0.5 * (sh.rx + sh.ry)
                if sr < 1.0 or sh.rim_alpha < 0.008:
                    continue
                sa = sh.rim_alpha if self.look == "mono" else min(1.0, sh.rim_alpha * 0.72)
                qp.setOpacity(old * sa)
                self._blit_membrane(qp, sh.x, sh.y, sr, sh.world_r, sh.path, sh.color or neutral)

        # Layer 2: Loose ring sibling membranes (always opaque)
        if startup_phase is None:
            for ri, rc in enumerate(getattr(self, "_ring_clouds", ())):
                if getattr(rc, "_coalescing", False):
                    continue
                ba = getattr(rc, "_body_alpha", 1.0)
                rr = rc.r * s
                if rr < 0.5 or ba < 0.012:
                    continue
                cx, cy = ox + rc.x * s, oy + rc.y * s
                base = rc.tint or neutral
                glow = self.glow.get(("r", ri), 0.0)
                a_tot = 1.0 if self.look == "mono" else (a0 + 0.4 * glow * (1.0 - a0) if glow > 0.01 else a0)
                qp.setOpacity(old * a_tot * ba)
                self._blit_membrane(qp, cx, cy, rr, getattr(rc, "_base_r", rc.r), rc.path, base)
                if self.show_subfolders and inner_alpha > 0.01 and rc.groups:
                    qp.setOpacity(old * (1.0 if self.look == "mono" else 0.36) * inner_alpha * ba)
                    gs = s * getattr(rc, "_rad_scale", 1.0)
                    for g in rc.groups:
                        gr = g.r * gs
                        if gr < 2.0:
                            continue
                        grp = g.tint or theme.color("subfolder")
                        self._blit_membrane(qp, cx + (g.x + g.px) * gs, cy + (g.y + g.py) * gs,
                                            gr, g.r, g.path, grp)

        # Layer 3: Active folder clouds and their subfolder bubbles
        for ci, c in enumerate(self.clouds):
            cx, cy = ox + c.x * s, oy + c.y * s
            if startup_phase is not None:
                rr, deform_amp, phase_d, freq_d, tint_blend, rad_scale = self._startup_cell_visual(c, s)
                ba = 1.0
            else:
                rr = c.r * s
                deform_amp = phase_d = freq_d = 0.0
                tint_blend = self._tint_blend(c)
                rad_scale = getattr(c, "_rad_scale", 1.0)
                ba = getattr(c, "_body_alpha", 1.0)
            if rr < 0.5 or ba < 0.012:
                continue
            target_col = c.tint or neutral   # hover never changes the colour, it only brightens
            if tint_blend < 1.0:
                base = QColor(
                    round(neutral.red() + (target_col.red() - neutral.red()) * tint_blend),
                    round(neutral.green() + (target_col.green() - neutral.green()) * tint_blend),
                    round(neutral.blue() + (target_col.blue() - neutral.blue()) * tint_blend),
                )
            else:
                base = target_col
            glow = self.glow.get(("c", ci), 0.0) if startup_phase is None else 0.0
            a_tot = 1.0 if self.look == "mono" else (a0 + 0.4 * glow * (1.0 - a0) if glow > 0.01 else a0)
            if not getattr(c, "_coalescing", False) and not getattr(c, "_hide_membrane", False):
                qp.setOpacity(old * a_tot * ba)
                if deform_amp > 0.001:
                    self._paint_deformed_membrane(qp, cx, cy, rr, base, deform_amp, phase_d, freq_d, t,
                                                  mono=self.look == "mono")
                else:
                    world_r = getattr(c, "_base_r", c.r) if startup_phase is None else c.r
                    self._blit_membrane(qp, cx, cy, rr, world_r, c.path, base)
            if self.show_subfolders and inner_alpha > 0.01 and c.groups and not getattr(c, "_coalescing", False):
                qp.setOpacity(old * (1.0 if self.look == "mono" else 0.36) * inner_alpha * self._arrival(c) * ba)
                gs = s * rad_scale
                for g in c.groups:
                    gr = g.r * gs
                    if gr < 2.0:
                        continue
                    grp = g.tint or theme.color("subfolder")
                    self._blit_membrane(qp, cx + (g.x + g.px) * gs, cy + (g.y + g.py) * gs,
                                        gr, g.r, g.path, grp)

        # Layer 4: Transient gathering children coalescing into a restoring bubble
        if startup_phase is None:
            for gc in getattr(self, "_gathering_clouds", ()):
                ba = getattr(gc, "_body_alpha", 1.0)
                rr = gc.r * s
                if rr < 0.8 or ba < 0.012:
                    continue
                cx, cy = ox + gc.x * s, oy + gc.y * s
                a_tot = 1.0 if self.look == "mono" else a0
                qp.setOpacity(old * a_tot * ba)
                self._blit_membrane(qp, cx, cy, rr, getattr(gc, "_base_r", gc.r), gc.path, gc.tint or neutral)
        qp.setOpacity(old)

    def _paint_dots(self, qp: QPainter, s: float, ox: float, oy: float, t: float) -> None:
        qp.setFont(self.font_small)
        fm = QFontMetrics(self.font_small)
        startup_phase = self.startup_phase
        moving = startup_phase is not None or getattr(self, "_nav_animating", False)
        base_opacity = qp.opacity()
        # Include ring clouds' already-loaded dots (shrinking cleanly inside their ring bubbles)
        ring_list = getattr(self, "_ring_clouds", ()) if startup_phase is None else ()
        all_clouds = [(ci, c, False) for ci, c in enumerate(self.clouds)] + [
            (-1 - ri, rc, True) for ri, rc in enumerate(ring_list)
            if rc.dots and rc.r * s >= 4.0
        ]
        for ci, c, is_ring in all_clouds:
            if getattr(c, "_coalescing", False):
                continue
            if startup_phase is not None:
                _, _, _, _, _, rad_scale = self._startup_cell_visual(c, s)
                ba = 1.0
            else:
                rad_scale = getattr(c, "_rad_scale", 1.0)
                ba = getattr(c, "_body_alpha", 1.0)
            if ba < 0.012:
                continue
            qp.setOpacity(base_opacity * (1.0 if is_ring else self._arrival(c)) * ba)
            cx, cy = ox + c.x * s, oy + c.y * s
            ds = s * rad_scale
            for di, d in enumerate(c.dots):
                if rad_scale < 0.999 or is_ring:
                    x = cx + (d.x + d.px) * ds
                    y = cy + (d.y + d.py) * ds
                    rr = d.r * ds
                else:
                    x, y, rr = self._dot_pos(c, d, s, ox, oy, t)
                glow = self.glow.get(("d", ci, di), 0.0) if (startup_phase is None and not is_ring) else 0.0
                if d.gone:
                    # Removed by an action: only a dashed outline stays, it takes no space any more.
                    qp.setPen(QPen(theme.tint("gone", 150), 1, Qt.DashLine))
                    qp.setBrush(Qt.NoBrush)
                    qp.drawEllipse(QPointF(x, y), rr, rr)
                    if rr > 14:
                        self._text(qp, QRectF(x - rr, y - 8, 2 * rr, 16), Qt.AlignCenter,
                                   {"bin": "binned", "trash": "recycled", "moved": "moved"}.get(d.gone, "removed"))
                    continue
                if d.dust:
                    # Many small files: a slowly swirling cloud of specks, one pixel each.
                    # In mono, the exact same amoeba body, rim and swirl draw in greyscale.
                    img, scale = self._dust_sprite(rr, False, d.shape)
                    self._blit(qp, img, x, y, scale)
                    if glow > 0.01:
                        img, scale = self._dust_sprite(rr, True, d.shape)
                        self._overlay(qp, img, x, y, scale, glow)
                    spin = t * 0.25 if self.motion else 0.0
                    step = int(spin * rr * 1.4)              # the rim moves about one pixel per step
                    # The display quality thins the swirl: medium keeps every second
                    # speck, low skips the specks (the dust puff above remains).
                    if self.display_quality != "low":
                        # Specks are kept for a unit circle and scaled by the painter, so a zoom
                        # does not recompute them; the swirl itself pauses while the view moves.
                        cache = self.speck_cache.get((ci, di))
                        if (cache is None or cache[2] is not d.specks
                                or cache[3] is not d.speck_sizes
                                or (len(cache) < 5 or cache[4] != self.look)
                                or (cache[0] != step and not moving)):
                            # Four cosmetic pen widths for the grain size buckets,
                            # matching the shader's clamped speck radii, so the
                            # software swirl stays inhomogeneous too.
                            by_col: dict[tuple[int, int], tuple[QPen, list[QPointF]]] = {}
                            exts = d.speck_extensions
                            sizes = d.speck_sizes
                            bucket_sz = (0.60, 0.95, 1.40, 1.80)
                            bucket_w = (1.0, 1.7, 2.6, 3.8)
                            u_scale = ((1.0 - gpu.AMOEBA_AMP) * gpu.SHAPE_NORM[gpu.AMOEBA]
                                       if d.shape == gpu.AMOEBA else 1.0)
                            mono_dust = self.look == "mono"
                            for idx_s, (u, a) in enumerate(d.specks):
                                if self.display_quality == "medium" and idx_s % 2:
                                    continue
                                us = u * u_scale
                                pt = QPointF(us * math.cos(a + spin * (1.4 - us)), us * math.sin(a + spin * (1.4 - us)))
                                ext = exts[idx_s] if idx_s < len(exts) else ""
                                col = theme.extension_color(ext) if exts else theme.tint("dust_spark", 170)
                                if mono_dust:
                                    lum = round(0.299 * col.red() + 0.587 * col.green() + 0.114 * col.blue())
                                    col = QColor(lum, lum, lum, col.alpha())
                                sz = sizes[idx_s] if idx_s < len(sizes) else 1.0
                                bucket = 0 if sz < 0.75 else 1 if sz < 1.15 else 2 if sz < 1.65 else 3
                                key_c = (col.rgba(), bucket)
                                entry = by_col.get(key_c)
                                if entry is None:
                                    # Deterministic bucket alpha: large grains slightly more present.
                                    alpha = int(255 * min(0.94, 0.56 + 0.32 * min(1.0, bucket_sz[bucket] / 1.8)))
                                    if not exts:
                                        alpha = min(alpha, 170)
                                    cpen = QColor(col.red(), col.green(), col.blue(), alpha)
                                    pen = QPen(cpen, bucket_w[bucket])
                                    pen.setCosmetic(True)
                                    pen.setCapStyle(Qt.RoundCap)
                                    entry = by_col[key_c] = (pen, [])
                                entry[1].append(pt)
                            cache = self.speck_cache[(ci, di)] = (step, list(by_col.values()), d.specks, d.speck_sizes, self.look)
                        qp.save()
                        qp.translate(round(x), round(y))
                        qp.scale(rr, rr)
                        for pen, pts in cache[1]:
                            qp.setPen(pen)
                            qp.drawPoints(pts)
                        qp.restore()
                elif rr < 0.8:
                    qp.setPen(QPen(theme.color("mono_rim"), 1) if self.look == "mono"
                              else file_color(d.cat, d.name))
                    qp.drawPoint(round(x), round(y))
                    continue
                elif rr < 4:
                    if self.look == "mono":
                        # mono tiny cell: a plain mono_memb disc
                        img, scale = self._mono_disc_sprite(rr)
                        self._blit(qp, img, x, y, scale)
                        continue
                    color = QColor(file_color(d.cat, d.name))
                    color.setAlpha(170)
                    img, scale = self._disc_sprite(color, rr)
                    self._blit(qp, img, x, y, scale)
                    if glow > 0.01:
                        self._overlay(qp, img, x, y, scale, glow * 0.6)
                else:
                    shape, orient = ((gpu.BEAN, d.twin_dir) if d.twin_dir is not None
                                     else (d.shape, d.orient))
                    if self.look == "mono":
                        # mono cell: mono_fill body, screen-space 8x8 Bayer dot
                        # mask (level per category, 0: no dots), and dotted/
                        # dashed/full mono_rim contour.
                        self._paint_mono_cell(
                            qp, x, y, rr,
                            MONO_LEVEL.get(CATEGORIES[d.cat][1], 0), shape, orient)
                        continue
                    self._paint_cell(qp, x, y, rr, QColor(file_color(d.cat, d.name)), glow,
                                     d.phase, t, shape, orient)
        qp.setOpacity(base_opacity)

    def _paint_cell(self, qp: QPainter, x: float, y: float, rr: float, base: QColor,
                    glow: float, phase: float, t: float,
                    shape: int = gpu.CIRCLE, orient: float = 0.0) -> None:
        """A translucent jellyfish cell: clear core, glowing membrane, gloss, drifting nucleus.
        Hover lays the lit membrane over it at `glow` opacity, so it brightens softly.
        A shaped cell blits its shape-polygon membrane rotated by `orient`."""
        membrane, nucleus, scale = self._cell_sprites(base, rr, False, shape)
        self._blit(qp, membrane, x, y, scale, orient)
        if glow > 0.01:
            lit, _, lit_scale = self._cell_sprites(base, rr, True, shape)
            self._overlay(qp, lit, x, y, lit_scale, glow, orient)
        drift = 0.18 * rr
        nx = x + drift * math.cos(t * 0.5 + phase) if self.motion else x
        ny = y + drift * math.sin(t * 0.4 + phase * 1.7) if self.motion else y
        self._blit(qp, nucleus, nx, ny, scale)

    # -- analysis badges -------------------------------------------------------

    _BADGE_COLORS = (
        ("dup", "conflict"),
        ("folderdup", "link"),
        ("hygiene", "status_differ"),
        ("similar", "hot"),
    )

    def _folder_badges(self, folder_path: str) -> set[str]:
        """Analysis badge labels on ``folder_path`` or any descendant inside it."""
        badges = getattr(self, "analysis_badges", None)
        if not badges or not folder_path:
            return set()
        return self._analysis_folder_badges.get(folder_path, set())

    def _badge_color(self, marks: set[str]) -> QColor | None:
        for label, role in self._BADGE_COLORS:
            if label in marks:
                return theme.color("mono_rim" if self.look == "mono" else role)
        return None

    def _paint_badges(self, qp: QPainter, s: float, ox: float, oy: float, t: float) -> None:
        """Draw crisp highlight rings and pips for paths flagged by analysis."""
        badges = self.analysis_badges
        if not badges:
            return
        w, h = self.width(), self.height()
        qp.save()
        qp.setRenderHint(QPainter.Antialiasing, True)
        bg = theme.color("bg")
        for c in self.clouds:
            cx, cy = ox + c.x * s, oy + c.y * s
            rr = c.r * s
            if rr < 0.5 or self._dot_cull(cx, cy, rr + 10.0, w, h):
                continue
            if c.kind == "dir":
                fmarks = self._folder_badges(c.path)
                col = self._badge_color(fmarks)
                if col is not None:
                    pen = QPen(col, 1.5)
                    pen.setCosmetic(True)
                    qp.setPen(pen)
                    qp.setBrush(Qt.NoBrush)
                    qp.drawEllipse(QPointF(cx, cy), max(rr, 3.0), max(rr, 3.0))
                    if rr >= 14.0:
                        ordered = [role for label, role in self._BADGE_COLORS if label in fmarks]
                        base_ang = -math.pi / 4.0
                        for idx_b, role in enumerate(ordered):
                            ang = base_ang + idx_b * (10.0 / max(rr, 14.0))
                            px = round(cx + rr * math.cos(ang))
                            py = round(cy + rr * math.sin(ang))
                            qp.setPen(QPen(bg, 1.0))
                            qp.setBrush(theme.color("mono_rim" if self.look == "mono" else role))
                            qp.drawEllipse(QPointF(px, py), 4.0, 4.0)
            if self.show_subfolders and c.groups:
                for g in c.groups:
                    gr = g.r * s
                    if gr < 2.0:
                        continue
                    gmarks = self._folder_badges(g.path)
                    gcol = self._badge_color(gmarks)
                    if gcol is None:
                        continue
                    gx = cx + (g.x + g.px) * s
                    gy = cy + (g.y + g.py) * s
                    if self._dot_cull(gx, gy, gr + 4.0, w, h):
                        continue
                    pen = QPen(gcol, 1.2)
                    pen.setCosmetic(True)
                    qp.setPen(pen)
                    qp.setBrush(Qt.NoBrush)
                    qp.drawEllipse(QPointF(gx, gy), gr, gr)
            for d in c.dots:
                if d.dust or d.gone:
                    continue
                dmarks = badges.get(d.path)
                if not dmarks:
                    continue
                dcol = self._badge_color(dmarks)
                if dcol is None:
                    continue
                dx, dy, drr = self._dot_pos(c, d, s, ox, oy, t)
                if self._dot_cull(dx, dy, max(drr, 4.0) + 4.0, w, h):
                    continue
                pen = QPen(dcol, 1.5)
                pen.setCosmetic(True)
                qp.setPen(pen)
                qp.setBrush(Qt.NoBrush)
                r_ring = max(drr + 1.5, 3.5)
                qp.drawEllipse(QPointF(dx, dy), r_ring, r_ring)
        qp.restore()
