"""Spleen glyph caches, scene labels, and view overlays."""
from __future__ import annotations

import math
import time

from PySide6.QtCore import QEvent, QPointF, QRect, QRectF, Qt
from PySide6.QtGui import (QBrush, QColor, QFont, QFontMetrics, QImage, QPainter,
                           QPainterPath, QPen, QPixmap)

from duplitree.ui import gpu, shortcuts, theme
from duplitree.ui.cloud_layout import world_radius
from duplitree.ui.cloud_loader import (CATEGORIES, EXT_CAT, LABEL_SAT_NONE, MONO_LEVEL,
                                       Cloud, cat_color, human)


def _clamp_x(labels: CloudLabels, x_val: float, width_val: float, w: int) -> float:
    """Clamp a label's x into the view margins and snap it to a device pixel."""
    return labels._sn(min(max(x_val, float(labels.MARGIN)),
                          max(float(labels.MARGIN), w - labels.MARGIN - width_val)))


def _fits_free(box: QRectF, placed: list[QRectF], min_y: float, max_y: float) -> bool:
    """True when `box` stays inside the label band and collides with nothing placed yet."""
    if box.top() < min_y or box.bottom() > max_y:
        return False
    return not any(box.intersects(other) for other in placed)


class CloudLabels:
    # Spleen pixel size -> integer upscale.  Empty on purpose: every size draws 1:1, so
    # the on-screen text shows in two whole sizes (16, 24) instead of three (16, 24 and
    # the 36 px nearest-neighbour upscale of the old 12 px head face, F10).
    TEXT_SCALE = {}

    # Bounded-LRU caps for the two per-label caches (F12): a zoom frame adds one fresh
    # (name, fits) key per visible file, so the old whole-cache clear above the cap made
    # the frame after it re-elide every label cold (~6 ms for 500 files, ~65 ms for
    # 5000).  Evicting only the oldest few per cent of the cap instead keeps the zoom's
    # recent widths warm and bounds the per-tick cost.
    ELIDE_CAP, ELIDE_EVICT = 20000, 2000
    GLYPH_CAP, GLYPH_EVICT = 4000, 500

    # Screen radius (px) band of the resting label: below MIN_R no label at all,
    # between MIN_R and FULL_R the label alpha ramps linearly 0 -> 255 (quantised
    # to steps of 16), at/above FULL_R fully opaque - so labels fade with the
    # camera instead of popping.  Hover and the zoom focus always re-enable the
    # label at full alpha (force).
    CLOUD_LABEL_MIN_R = 16.0
    CLOUD_LABEL_FULL_R = 32.0

    def _metrics(self, font: QFont) -> tuple[int, int, int]:
        """(height, ascent, char width) of a Spleen size, cached; Spleen is monospace."""
        ps = font.pixelSize()
        m = self.metrics_cache.get(ps)
        if m is None:
            fm = QFontMetrics(font)
            m = self.metrics_cache[ps] = (fm.height(), fm.ascent(), max(1, fm.horizontalAdvance("M")))
        return m

    def _elide(self, font: QFont, text: str, width: float) -> str:
        """Middle-elided `text` for `width` logical pixels. Spleen is monospace, so only the
        number of characters that fit matters, and the result is cached per character count."""
        char_w = self._metrics(font)[2] * self._glyph_ratio(self.TEXT_SCALE.get(font.pixelSize(), 1))
        fits = max(0, int(width / max(char_w, 1e-6)))
        if len(text) <= fits:
            return text
        if fits <= 0:
            return ""
        key = (font.pixelSize(), text, fits)
        out = self.elide_cache.get(key)
        if out is not None:
            self.elide_cache.pop(key)                    # LRU: the hit becomes the newest
            self.elide_cache[key] = out
        else:
            if len(self.elide_cache) >= self.ELIDE_CAP:
                for _ in range(self.ELIDE_EVICT):        # drop the oldest entries, not the cache
                    self.elide_cache.pop(next(iter(self.elide_cache)), None)
            out = self.elide_cache[key] = QFontMetrics(font).elidedText(
                text, Qt.ElideMiddle, fits * self._metrics(font)[2])
        return out

    def event(self, e) -> bool:
        if e.type() == QEvent.Type.DevicePixelRatioChange:
            # Qt reports the new scale here; nothing connects screenChanged on its own,
            # so the cached device-pixel glyphs would stay at the old monitor's ratio.
            self.screenChanged(self.screen())
        return super().event(e)

    def screenChanged(self, screen) -> None:
        # The cached glyph images are enlarged by whole *device* pixels, so a change of
        # screen (e.g. the window moved to a monitor with another scale) invalidates them.
        self._dpr = 0
        for name in ("glyph_cache", "cloud_label_cache", "group_label_cache", "_glyph_pix"):
            if cache := getattr(self, name, None):
                cache.clear()
        self.update()      # glyphs re-render at the new ratio even on a static scene (F13)

    def _device_scale(self) -> float:
        """The framebuffer's actual device-pixel ratio, including fractional scaling."""
        dpr = self.__dict__.get("_dpr", 0)
        if dpr == 0:
            try:
                dpr = float(self.devicePixelRatioF())
            except (AttributeError, RuntimeError):
                dpr = 1.0
            if dpr <= 0:
                dpr = 1.0
            self._dpr = dpr
        return float(dpr)

    def _glyph_ratio(self, scale: int = 1) -> float:
        """Logical-pixel scale of Spleen glyphs rendered at whole physical pixels."""
        dpr = self._device_scale()
        return (scale * max(1, round(dpr))) / dpr

    def _text_width(self, font: QFont, text: str, scale: int = 1) -> float:
        """Rendered logical width of a single Spleen line at the active DPR."""
        if not text:
            return 0.0
        ratio = self._glyph_ratio(scale)
        if text.isascii():
            return self._metrics(font)[2] * len(text) * ratio
        return QFontMetrics(font).horizontalAdvance(text) * ratio

    def _text_height(self, font: QFont, scale: int = 1) -> float:
        """Rendered logical height of a single Spleen line at the active DPR."""
        return self._metrics(font)[0] * self._glyph_ratio(scale)

    def _sn(self, v: float) -> float:
        """Snap a blit position to the nearest *device* pixel (F9).  Spleen glyphs are
        1:1 device-pixel blits, so a whole-logical-pixel step is dpr device pixels: on a
        dpr 2 panel each step then overshoots the camera by up to one device pixel and
        the text shimmers.  Snapping in device pixels keeps every step a full device
        pixel on any screen (at dpr 1 this is a plain whole-pixel snap)."""
        d = self._device_scale()
        return round(v * d) / d

    def _label_s(self, s: float) -> float:
        """Camera scale used for label elision widths (F10).  While a search or link
        flight runs, labels keep the scale the flight started from instead of
        re-eliding frame by frame; otherwise the live scale is used."""
        fly = self.__dict__.get("link_fly")
        if fly is not None:
            return fly[3][0]
        cam = self.__dict__.get("link_cam")
        if cam is not None:
            return cam[0]
        fly = self.__dict__.get("search_fly")
        if fly is not None:
            return fly[3][0]
        cam = self.__dict__.get("search_cam")
        if cam is not None:
            return cam[2]
        return s

    def _glyphs(self, text: str, font: QFont, color: QColor, scale: int, halo: bool = False) -> QImage:
        """`text` rendered once at the font's native pixel size without antialiasing, then
        enlarged by whole device pixels (nearest neighbour), so it is blitted 1:1.

        With ``halo`` (the folder names) a 1 px outline of the view background at
        200 alpha is baked into the image - the eight neighbour offsets of one text
        copy, not nine blits per frame - so the name stays legible over the bright
        file dots.  The image grows by one pixel per side, which keeps the text at
        the same spot: callers centre on the image, and the halo is symmetric."""
        dpr = self._device_scale()
        k = scale * max(1, round(dpr))
        ps = font.pixelSize()
        key = (text, ps, color.rgba(), k, dpr, halo)
        img = self.glyph_cache.get(key)
        if img is not None:
            self.glyph_cache.pop(key)                    # LRU: the hit becomes the newest
            self.glyph_cache[key] = img
        else:
            # paintGL arms the per-frame budget (0.0 or absent = unlimited, the
            # bare test views never paint): over budget the line stands in blank
            # for a frame and appears once rasterised on a following tick.
            budget = getattr(self, "text_deadline", 0.0)
            spent = getattr(self, "_text_spent", 0.0)
            new_count = getattr(self, "_text_new_glyphs", 0)
            cap = self.MAX_NEW_GLYPHS
            if budget and (spent >= budget or (cap and new_count >= cap)):
                self._text_hit_budget = True
                return self._glyph_blank
            t_g = time.perf_counter()
            if len(self.glyph_cache) >= self.GLYPH_CAP:
                for _ in range(self.GLYPH_EVICT):        # drop the oldest images, not the cache
                    self.glyph_cache.pop(next(iter(self.glyph_cache)), None)
            fm = QFontMetrics(font)
            off = 1 if halo else 0
            img = QImage(max(1, fm.horizontalAdvance(text)) + 2 * off, fm.height() + 2 * off,
                         QImage.Format_ARGB32_Premultiplied)
            img.fill(0)
            gp = QPainter(img)
            gp.setFont(font)
            if halo:
                base = theme.color("bg")
                gp.setPen(QColor(base.red(), base.green(), base.blue(), 200))
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        if dx or dy:
                            gp.drawText(off + dx, off + fm.ascent() + dy, text)
            gp.setPen(color)
            gp.drawText(off, off + fm.ascent(), text)
            gp.end()
            if k != 1:
                img = img.scaled(img.width() * k, img.height() * k, Qt.IgnoreAspectRatio, Qt.FastTransformation)
            img.setDevicePixelRatio(dpr)
            self.glyph_cache[key] = img
            if budget:
                self._text_spent = spent + (time.perf_counter() - t_g)
                self._text_new_glyphs = new_count + 1
        return img

    def _blit_glyph(self, qp: QPainter, pt: QPointF, img: QImage) -> None:
        """Blit a cached glyph via QPixmap on GL (3x faster than QImage in Qt GL2)."""
        if getattr(self, "gpu", None) is not None and isinstance(qp, QPainter):
            pix_cache = self.__dict__.setdefault("_glyph_pix", {})
            ck = img.cacheKey()
            pix = pix_cache.get(ck)
            if pix is None:
                if len(pix_cache) >= self.GLYPH_CAP:
                    pix_cache.clear()
                pix = pix_cache[ck] = QPixmap.fromImage(img)
            qp.drawPixmap(pt, pix)
        else:
            qp.drawImage(pt, img)

    def _label_ink(self, rgba: int) -> QColor:
        """The glyph ink of a folder label colour, cached by its rgba (the glyph cache
        keys off the same rgba, so the two caches always agree)."""
        ink = self.label_inks.get(rgba)
        if ink is None:
            ink = self.label_inks[rgba] = QColor(rgba)
        return ink

    @staticmethod
    def _folder_col(label_color: "QColor | None") -> QColor:
        """The name colour of one folder: its content-derived colour, or the neutral
        grey for a folder without a dominant file type (label colour None)."""
        return label_color if label_color is not None else theme.color("label_mixed")

    @staticmethod
    def _folder_note(label_cat: "int | None", purity: float, files: int) -> str:
        """One hover line about a folder's content: its dominant file type and share,
        or `mixed` below the mixed threshold; nothing for a folder without files."""
        if files <= 0 or label_cat is None:
            return ""
        if purity <= LABEL_SAT_NONE:
            return "mixed"
        return f"mostly {CATEGORIES[label_cat][0]} ({purity * 100:.0f} %)"

    _RIGHT, _HCENTER = Qt.AlignRight.value, Qt.AlignHCenter.value
    _BOTTOM, _VCENTER = Qt.AlignBottom.value, Qt.AlignVCenter.value

    def _text(self, qp: QPainter, where, a, b=None) -> None:
        """Drop-in for QPainter.drawText that keeps the bitmap font pixel-exact.

        The text is pre-enlarged only by whole factors (1:1, 2:1, 3:1) with nearest-neighbour
        sampling and blitted 1:1 at whole-pixel positions, so it never gets smeared.
        """
        flags, text = (0, a) if b is None else (a.value if hasattr(a, "value") else int(a), b)
        font, color = qp.font(), qp.pen().color()
        ps = font.pixelSize()
        scale = self.TEXT_SCALE.get(ps, 1)
        ratio = self._glyph_ratio(scale)
        height, ascent, _ = self._metrics(font)
        lines = text.split("\n") if isinstance(text, str) else str(text).split("\n")
        lh = height * ratio
        block = lh * len(lines)
        rect = isinstance(where, (QRectF, QRect))
        if rect:
            r = QRectF(where)
            if r.right() < -50 or r.left() > self.width() + 50 or r.bottom() < -50 or r.top() > self.height() + 50:
                return
        for i, line in enumerate(lines):
            img = self._glyphs(line, font, color, scale)
            w = img.deviceIndependentSize().width()
            if rect:
                if flags & self._RIGHT:
                    x = r.right() - w
                elif flags & self._HCENTER:
                    x = r.center().x() - w / 2
                else:
                    x = r.left()
                if flags & self._BOTTOM:
                    y = r.bottom() - block
                elif flags & self._VCENTER:
                    y = r.center().y() - block / 2
                else:
                    y = r.top()
                y += i * lh
            else:
                x, y = where.x(), where.y() - ascent * ratio + i * lh
            self._blit_glyph(qp, QPointF(self._sn(x), self._sn(y)), img)

    def _paint_fps(self, qp: QPainter) -> None:
        now = time.monotonic()
        self.frame_times = [f for f in self.frame_times if now - f < 1.0] + [now]
        fps = len(self.frame_times) - 1 if len(self.frame_times) > 1 else 0
        qp.setFont(self.font_small)
        qp.setPen(theme.color("hot") if fps >= 25
                  else theme.color("status_differ") if fps >= 15 else theme.color("status_error"))
        row2_y = max(44.0, 8.0 + self._text_height(self.font_bold) + 4.0)
        fps_y = row2_y + self._text_height(self.font_small) + 4.0
        self._text(qp, QRectF(0, fps_y, self.width() - self.MARGIN, self._text_height(self.font_small)),
                   Qt.AlignRight | Qt.AlignTop, f"{fps:3d} fps  {self.paint_ms:5.1f} ms/frame")

    def _group_label_part(self, cx: float, cy: float, g, s: float, w: int, h: int,
                          scale: int) -> tuple | None:
        """Cache-key part of one subfolder label centred above its bubble's top rim.

        Fades smoothly as the bubble's screen radius grows from 24 px to 48 px (never
        pops), carries both name and size like overview cloud labels, and sticks below
        the header when a zoomed subfolder's top rim rises above the viewport."""
        state = self.__dict__.setdefault("_group_label_on", {})
        gr = g.r * s
        if gr <= 32.0:
            state.pop(id(g), None)
            return None
        gx = cx + (g.x + g.px) * s
        gy = cy + (g.y + g.py) * s
        lh = self._text_height(self.font_small, scale)
        gap = 2.0
        top = gy - gr
        st = top - lh - 8.0
        ntop = st - lh - gap
        min_y = self.HEAD + 5.0
        block_h = 2.0 * lh + gap
        sticky = (ntop < min_y and gy + gr > min_y + block_h + 4.0
                  and gx + gr > 0.0 and gx - gr < w)
        if sticky:
            ntop = min_y
            st = min_y + lh + gap
        width = max(120.0, g.r * self._label_s(s) * 2.0)
        half_w = width / 2.0
        if sticky:
            inside = True
        elif state.get(id(g), False):
            inside = not (gx + half_w < -71 or gx - half_w > w + 71
                          or st + lh < -70 or ntop > h + 70)
        else:
            inside = not (gx + half_w < -51 or gx - half_w > w + 51
                          or st + lh < -50 or ntop > h + 50)
        state[id(g)] = inside
        if not inside:
            return None
        alpha = min(1.0, max(0.0, (gr - 32.0) / 24.0))
        # Keep the full name: an unwrapped dominant subfolder carries its skipped
        # parent as a prefix ("models/checkpoints"), which must stay visible.
        short_raw = g.name
        txt = self._elide(self.font_small, short_raw, width)
        sub = human(g.bytes) if g.bytes > 0 else None
        # Mono look: the folder name reads in mono_text, never in its category
        # colour (the label colour is a saturated tint of the dominant type).
        col = (theme.color("mono_text") if self.look == "mono"
               else self._folder_col(g.label_color))
        halo_pad = 2.0 * self._glyph_ratio(scale)
        xn = self._sn(gx - (self._text_width(self.font_small, txt, scale) + halo_pad) / 2.0)
        yn = self._sn(ntop)
        xs = ys = None
        if sub is not None:
            xs = self._sn(gx - self._text_width(self.font_small, sub, scale) / 2.0)
            ys = self._sn(st)
        return (xn, yn, xs, ys, txt, sub, col.rgba(), round(alpha, 3), g.bytes, gx, top, sticky, short_raw)

    def _paint_group_labels(self, qp: QPainter, s: float, ox: float, oy: float) -> None:
        """Subfolder names and sizes centred above each bubble's top rim.

        Ranked by folder size descending, sharing collision rects with cloud labels
        and hover overlays so labels never overlap, and fading smoothly with zoom."""
        if not self.show_subfolders:
            return
        scale = self._sc_small
        w, h = self.width(), self.height()
        frame_rects = self.__dict__.get("_frame_label_rects")
        exclude = self.__dict__.get("_frame_exclude_rects") or ()
        cloud_rects = frame_rects if frame_rects is not None else []
        cloud_key = tuple((round(r.x()), round(r.y()), round(r.width()), round(r.height()))
                          for r in cloud_rects)
        geom_key = (
            s, ox, oy, w, h, id(self.clouds), cloud_key, self._label_s(s),
            self.look,
            theme.color("text").rgba(),
            tuple((round(c.x, 3), round(c.y, 3), round(c.r, 3), len(c.groups),
                   getattr(c, "_groups_gen", 0))
                  for c in self.clouds if c.groups),
        )
        cached = self.group_label_cache.get(geom_key)
        if cached is None:
            parts = []
            for ci, c in enumerate(self.clouds):
                if not c.groups:
                    continue
                cx, cy = ox + c.x * s, oy + c.y * s
                cr = c.r * s
                if cx + cr < -80 or cx - cr > w + 80 or cy + cr < -80 or cy - cr > h + 80:
                    continue
                for g in c.groups:
                    part = self._group_label_part(cx, cy, g, s, w, h, scale)
                    if part is not None:
                        parts.append((ci, part))
            lh = self._text_height(self.font_small, scale)
            halo_pad = 2.0 * self._glyph_ratio(scale)
            min_y = self.HEAD + 4.0
            max_y = float(h - self.FOOT - 4.0)
            placed: list[QRectF] = list(cloud_rects)
            hits = []

            sub_col = theme.color("text")
            for ci, p in sorted(parts, key=lambda item: -item[1][8]):
                xn, yn, xs, ys, txt, sub, rgba, alpha, gbytes, gx, top, sticky, short_raw = p
                nw = self._text_width(self.font_small, txt, scale) + halo_pad
                sw = self._text_width(self.font_small, sub, scale) if sub is not None else 0.0
                fxn = _clamp_x(self, xn, nw, w)
                fxs = _clamp_x(self, xs, sw, w) if xs is not None else None
                box = QRectF(fxn - 2.0, yn - 1.0, nw + 4.0, lh + halo_pad + 2.0)
                if fxs is not None and ys is not None:
                    box = box.united(QRectF(fxs - 2.0, ys - 1.0, sw + 4.0, lh + 2.0))
                if _fits_free(box, placed, min_y, max_y):
                    placed.append(box)
                    nimg = self._glyphs(txt, self.font_small, self._label_ink(rgba), scale, True)
                    simg = self._glyphs(sub, self.font_small, sub_col, scale) if sub is not None else None
                    # Combine the two small lines into one tiny image on GL to halve texture binds.
                    if simg is not None and fxs is not None and ys is not None and getattr(self, "gpu", None) is not None:
                        dpr = self._device_scale()
                        x0 = min(fxn, fxs)
                        y0 = min(yn, ys)
                        cw = max(fxn + nimg.deviceIndependentSize().width(),
                                 fxs + simg.deviceIndependentSize().width()) - x0
                        ch = max(yn + nimg.deviceIndependentSize().height(),
                                 ys + simg.deviceIndependentSize().height()) - y0
                        comb = QImage(max(1, round(cw * dpr)), max(1, round(ch * dpr)),
                                      QImage.Format_ARGB32_Premultiplied)
                        comb.setDevicePixelRatio(dpr)
                        comb.fill(0)
                        cp = QPainter(comb)
                        cp.drawImage(QPointF(fxn - x0, yn - y0), nimg)
                        cp.drawImage(QPointF(fxs - x0, ys - y0), simg)
                        cp.end()
                        hits.append((ci, QPointF(x0, y0), None, comb, None, alpha, box))
                    else:
                        hits.append((ci, QPointF(fxn, yn), QPointF(fxs, ys) if fxs is not None else None,
                                     nimg, simg, alpha, box))
                    continue
                if sub is not None:
                    one = f"{short_raw}  {sub}"
                    one_w = self._text_width(self.font_small, one, scale) + halo_pad
                    max_one = max(80.0, w - 2.0 * self.MARGIN)
                    if one_w > max_one:
                        one = self._elide(self.font_small, one, max_one - halo_pad)
                        one_w = self._text_width(self.font_small, one, scale) + halo_pad
                    oxn = _clamp_x(self, gx - one_w / 2.0, one_w, w)
                    oyn = self._sn(min_y + 1.0 if sticky else (top - lh - 8.0))
                    obox = QRectF(oxn - 2.0, oyn - 1.0, one_w + 4.0, lh + halo_pad + 2.0)
                    if _fits_free(obox, placed, min_y, max_y):
                        placed.append(obox)
                        nimg = self._glyphs(one, self.font_small, self._label_ink(rgba), scale, True)
                        hits.append((ci, QPointF(oxn, oyn), None, nimg, None, alpha, obox))
            # Sort by opacity bucket so GL2 batches matching opacities with minimal state flushes.
            hits.sort(key=lambda item: -round(item[5] * 20))
            cached = hits
            if not getattr(self, "_text_hit_budget", False):
                self.group_label_cache = {geom_key: cached}
        base_op = qp.opacity()
        cur_op = base_op
        for ci, pt_n, pt_s, nimg, simg, alpha, box in cached:
            if exclude and any(box.intersects(er) for er in exclude):
                continue
            arr = self._arrival(self.clouds[ci])
            op = base_op * alpha * arr
            if op <= 0.01:
                continue
            if frame_rects is not None:
                frame_rects.append(box)
            if abs(op - cur_op) > 0.02:
                qp.setOpacity(op)
                cur_op = op
            self._blit_glyph(qp, pt_n, nimg)
            if simg is not None and pt_s is not None:
                self._blit_glyph(qp, pt_s, simg)
        if cur_op != base_op:
            qp.setOpacity(base_op)

    def _paint_file_labels(self, qp: QPainter, s: float, ox: float, oy: float, t: float, fade: float) -> None:
        """File names only inside the active group (under the mouse); they fade in and out.

        The name line commits when the circle grows past 22 px.  Opacity is a smooth
        ramp of the radius - 0 at 16 px, full at 22 px - for committed and uncommitted
        dots alike, so nothing pops at a threshold (F11); the commit state runs a 2 px
        hysteresis band (on above 22, off only once the ramp has faded the label out
        at 16 px) so a dot crossing the gate while the camera moves cannot flap its
        label on and off.  Every file label checks the shared frame rect list so it
        never overlaps folder labels, sibling file labels, or hover overlays."""
        font = self.font_small
        height = self._text_height(font, 1)
        # Mono look: the file name reads in mono_text (the colour label_name is a
        # slightly blue tint); the dust and gone lines are neutral grey either way.
        name_col = (theme.tint("mono_text", 230) if self.look == "mono"
                    else theme.tint("label_name", 230))
        dust_col, gone_col = theme.color("text"), theme.color("gone")
        base = qp.opacity()
        dpr = self._device_scale()
        w, h = self.width(), self.height()
        min_y = self.HEAD + 4.0
        max_y = float(h - self.FOOT - 4.0)
        frame_rects = self.__dict__.get("_frame_label_rects")
        exclude = self.__dict__.get("_frame_exclude_rects") or ()
        placed: list[QRectF] = frame_rects if frame_rects is not None else []
        cur_op = base
        for key, v in self.glow.items():
            if key[0] != "g" or key[1] >= len(self.clouds):
                continue
            _, ci, gi = key
            c = self.clouds[ci]
            order = self.label_order.get((ci, gi))
            if order is None or order[0] is not c.dots:
                idx = sorted((di for di, d in enumerate(c.dots) if d.g == gi), key=lambda di: -c.dots[di].r)
                order = self.label_order[(ci, gi)] = (c.dots, idx)
            for di in order[1]:
                d = c.dots[di]
                x, y, rr = self._dot_pos(c, d, s, ox, oy, t)
                if rr <= 14:
                    break      # dots are sorted by radius: nothing further can be visible
                if d.gone:
                    label = {"bin": "binned", "trash": "recycled", "moved": "moved"}.get(d.gone, "removed")
                    lines, color, a = ([label], gone_col, 1.0)
                elif x + rr < 0 or y + rr < 0 or x - rr > w or y - rr > h:
                    continue
                else:
                    on = self.__dict__.setdefault("_file_label_on", {})
                    if on.get(id(d), False):
                        a = min(1.0, max(0.0, (rr - 16.0) / 6.0))
                        if a == 0.0:
                            on.pop(id(d), None)
                    elif rr > 22:
                        on[id(d)] = True
                        a = 1.0
                    else:
                        a = min(1.0, max(0.0, (rr - 16.0) / 6.0))
                    if a == 0.0:
                        continue
                    lines = [self._elide(font, d.name, d.r * self._label_s(s) * 1.9), human(d.size)]
                    color = dust_col if d.dust else name_col
                top = y - height * len(lines) / 2.0
                max_lw = max((self._text_width(font, line, 1) for line in lines), default=0.0)
                box = QRectF(self._sn(x - max_lw / 2.0) - 2.0, self._sn(top) - 1.0,
                             max_lw + 4.0, height * len(lines) + 2.0)
                if (box.top() < min_y or box.bottom() > max_y
                        or any(box.intersects(other) for other in placed)
                        or any(box.intersects(er) for er in exclude)):
                    continue
                placed.append(box)
                op = base * fade * v * a * self._arrival(c)
                if abs(op - cur_op) > 0.02:
                    qp.setOpacity(op)
                    cur_op = op
                for i, line in enumerate(lines):
                    img = self._glyphs(line, font, color, 1)
                    lw = img.width() / dpr
                    self._blit_glyph(qp, QPointF(self._sn(x - lw / 2.0), self._sn(top + i * height)), img)
        if cur_op != base:
            qp.setOpacity(base)

    def _cloud_label_part(self, c: Cloud, s: float, ox: float, oy: float,
                          w: int, h: int, *, force: bool = False) -> tuple | None:
        """Cache-key part of one cloud's two label lines above its top rim.

        When zoomed in so a visible cloud's top rim rises above the header, its label
        sticks to the top edge of the view right below the header row.  Bubbles
        smaller than ``CLOUD_LABEL_MIN_R`` screen px skip their resting label
        unless ``force`` (hover / zoom focus) asks for it; between
        ``CLOUD_LABEL_MIN_R`` and ``CLOUD_LABEL_FULL_R`` the label alpha ramps
        linearly (part[9]) so it fades with the camera instead of popping."""
        rr = c.r * s
        if not force and rr < self.CLOUD_LABEL_MIN_R:
            return (c.r, c.bytes)
        cx, cy = ox + c.x * s, oy + c.y * s
        top = cy - rr
        width = max(160, int(c.r * self._label_s(s) * 2.2))
        left, xmid = cx - width / 2, cx
        scale = self._sc_font
        lh = self._text_height(self.font, scale)
        scale2 = self._sc_small
        lh2 = self._text_height(self.font_small, scale2)
        gap = 2.0
        st = top - lh2 - 8.0
        ntop = st - lh - gap
        min_y = self.HEAD + 5.0
        block_h = lh + gap + lh2
        sticky = (ntop < min_y and cy + rr > min_y + block_h + 4.0
                  and cx + rr > 0.0 and cx - rr < w)
        if sticky:
            ntop = min_y
            st = min_y + lh + gap
        elif force and ntop < min_y:
            # Tiny hovered bubble right under the header: place both lines just
            # below the bubble if that fits, otherwise clamp below the header.
            below = cy + rr + 6.0
            if below + block_h <= h - self.FOOT - 4.0:
                ntop = below
            else:
                ntop = min_y
            st = ntop + lh + gap

        def band(prev_on: bool, a0: float, a1: float, b0: float, b1: float) -> bool:
            if a1 < b0:
                return prev_on and a1 >= b0 - 20
            if a0 > b1:
                return prev_on and a0 <= b1 + 20
            return True

        state = self.__dict__.setdefault("_cloud_label_on", {})
        xon, non, soc = state.get(id(c), (False, False, False))
        xon = True if sticky else band(xon, left, left + width, -50.0, w + 50.0)
        non = band(non, ntop, ntop + lh, -50.0, h + 50.0)
        soc = band(soc, st, st + lh2, -50.0, h + 50.0)
        state[id(c)] = (xon, non, soc)
        nc = not (xon and non)
        sc = not (xon and soc)
        if nc and sc:
            return (c.r, c.bytes)
        name = xn = yn = None
        name_rgba = 0
        if not nc:
            name = self._elide(self.font, c.name, width)
            # Mono look: the cloud name reads in mono_text, never in its category
            # colour; the cache key carries the rgba, so a look flip re-resolves.
            col = (theme.color("mono_text") if self.look == "mono"
                   else self._folder_col(c.label_color))
            name_rgba = col.rgba()
            halo_pad = 2.0 * self._glyph_ratio(scale)
            xn = self._sn(xmid - (self._text_width(self.font, name, scale) + halo_pad) / 2.0)
            yn = self._sn(ntop)
        sub = xs = ys = None
        if not sc:
            sub = f"{human(c.bytes)} · {100 * c.bytes / max(self.total, 1):.1f} %"
            xs = self._sn(xmid - self._text_width(self.font_small, sub, scale2) / 2.0)
            ys = self._sn(st)
        if force or rr >= self.CLOUD_LABEL_FULL_R:
            alpha = 255
        else:
            # Linear ramp MIN_R -> FULL_R, quantised to steps of 16: the cache key
            # changes only when the visible alpha does, not on every sub-pixel
            # radius change.
            alpha = min(255, round((rr - self.CLOUD_LABEL_MIN_R)
                                   / (self.CLOUD_LABEL_FULL_R - self.CLOUD_LABEL_MIN_R)
                                   * 255 / 16) * 16)
            if alpha == 0:
                # An invisible label must not claim a collision rect from its neighbours.
                return (c.r, c.bytes)
        return (xn, yn, xs, ys, name, sub, c.r, c.bytes, name_rgba, alpha)

    def _resolve_cloud_labels(self, parts: list, s: float, ox: float, oy: float,
                              w: int, h: int, exclude: list[QRectF] | None = None) -> tuple[list, list[QRectF]]:
        """Resolve pairwise overlaps between cloud labels, keeping every label above
        its bubble's top rim (or sticky below the header when zoomed in) and never
        inside a bubble. Ranked by folder size descending; smaller colliding labels drop."""
        lh = self._text_height(self.font, self._sc_font)
        lh2 = self._text_height(self.font_small, self._sc_small)
        halo_pad = 2.0 * self._glyph_ratio(self._sc_font)
        min_y = self.HEAD + 4.0
        max_y = float(h - self.FOOT - 4.0)
        hover = self.hover_cloud
        order = sorted((ci for ci, p in enumerate(parts) if len(p) > 2),
                       key=lambda ci: -self.clouds[ci].bytes)
        if hover in order:
            order.remove(hover)
            order.insert(0, hover)
        placed: list[QRectF] = list(exclude) if exclude else []
        added_boxes: list[QRectF] = []
        resolved: list[tuple] = []

        def block_rect(xn, yn, nw, xs, ys, sw) -> QRectF:
            rects = []
            if xn is not None:
                rects.append(QRectF(xn - 3.0, yn - 1.0, nw + 6.0, lh + halo_pad + 2.0))
            if xs is not None:
                rects.append(QRectF(xs - 3.0, ys - 1.0, sw + 6.0, lh2 + 2.0))
            out = rects[0]
            for r in rects[1:]:
                out = out.united(r)
            return out

        for ci in order:
            part = parts[ci]
            xn, yn, xs, ys, name, sub, cr, cbytes, name_rgba, name_alpha = part
            if name is None and sub is None:
                continue
            c = self.clouds[ci]
            cx = ox + c.x * s
            rr = c.r * s
            top = oy + c.y * s - rr
            nw = self._text_width(self.font, name, self._sc_font) + halo_pad if name is not None else 0.0
            sw = self._text_width(self.font_small, sub, self._sc_small) if sub is not None else 0.0
            if xn is not None:
                xn = _clamp_x(self, xn, nw, w)
            if xs is not None:
                xs = _clamp_x(self, xs, sw, w)

            box = block_rect(xn, yn, nw, xs, ys, sw)
            if _fits_free(box, placed, min_y, max_y) or ci == hover:
                placed.append(box)
                added_boxes.append(box)
                resolved.append((ci, (xn, yn, xs, ys, name, sub, cr, cbytes, name_rgba, name_alpha)))
                continue

            # Compact 1-line fallback right above the top rim (never inside the bubble).
            if name is not None:
                one_y = self._sn(max(min_y + 1.0, top - lh - 8.0))
                one_text = f"{c.name}  {human(c.bytes)}"
                one = self._elide(self.font, one_text, max(120.0, w - 2.0 * self.MARGIN))
                onw = self._text_width(self.font, one, self._sc_font) + halo_pad
                oxn = _clamp_x(self, cx - onw / 2.0, onw, w)
                obox = block_rect(oxn, one_y, onw, None, None, 0.0)
                if _fits_free(obox, placed, min_y, max_y):
                    placed.append(obox)
                    added_boxes.append(obox)
                    resolved.append((ci, (oxn, one_y, None, None, one, None, cr, cbytes, name_rgba, name_alpha)))
        return resolved, added_boxes

    def _paint_cloud_labels(self, qp: QPainter, s: float, ox: float, oy: float) -> None:
        """Name and size share above each bubble, each line one whole-pixel glyph blit."""
        dim, txt = theme.color("text_dim"), theme.color("text")
        w, h = self.width(), self.height()
        frame_rects = self.__dict__.get("_frame_label_rects")
        exclude = self.__dict__.get("_frame_exclude_rects") or ()
        label_hits = self.__dict__.get("_label_hits")
        hover = self.hover_cloud
        parts = [self._cloud_label_part(c, s, ox, oy, w, h,
                                        force=(i == hover))
                 if (not getattr(c, "_coalescing", False) and getattr(c, "_body_alpha", 1.0) >= 0.18)
                 else (c.r, c.bytes)
                 for i, c in enumerate(self.clouds)]
        key = (s, ox, oy, w, h, id(self.clouds), self.total, hover, *parts)
        hits = self.cloud_label_cache.get(key)
        added_boxes = self.__dict__.get("_cloud_label_boxes_cache", {}).get(key)
        if hits is None or added_boxes is None:
            hits, added_boxes = self._resolve_cloud_labels(parts, s, ox, oy, w, h)
            if not getattr(self, "_text_hit_budget", False):
                self.cloud_label_cache = {key: hits}
                self._cloud_label_boxes_cache = {key: added_boxes}
        for (ci, part), box in zip(hits, added_boxes):
            if frame_rects is not None:
                frame_rects.append(box)
            if exclude and any(box.intersects(er) for er in exclude):
                continue
            if label_hits is not None:
                label_hits.append((box, False, ci))
            xn, yn, xs, ys, name, sub = part[:6]
            glow = self.glow.get(("c", ci), 0.0)
            # The ramp alpha (part[9]) dims BOTH lines: the name blit and the size
            # blit run under the same reduced painter opacity.
            name_alpha = part[9] if len(part) > 9 else 255
            faded = name_alpha < 255
            if faded:
                old = qp.opacity()
                qp.setOpacity(old * name_alpha / 255.0)
            if name is not None:
                self._blit_glyph(qp, QPointF(xn, yn),
                                 self._glyphs(name, self.font, self._label_ink(part[8]), self._sc_font, True))
            if sub is not None:
                # Mono look: the size line reads in text_dim; the colour look
                # eases it from text_dim toward text with the hover glow.
                if self.look == "mono":
                    col = dim
                else:
                    col = QColor(*(round(a + (b - a) * glow)
                                    for a, b in zip(dim.getRgb()[:3], txt.getRgb()[:3])))
                self._blit_glyph(qp, QPointF(xs, ys), self._glyphs(sub, self.font_small, col, self._sc_small))
            if faded:
                qp.setOpacity(old)
        self._paint_ring_labels(qp, s, ox, oy, w, h, frame_rects, exclude)

    def _paint_ring_labels(self, qp: QPainter, s: float, ox: float, oy: float,
                           w: int, h: int, frame_rects: list[QRectF] | None,
                           exclude) -> None:
        """Compact non-overlapping names for loose ring siblings (hovered first)."""
        rings = getattr(self, "_ring_clouds", ())
        if not rings:
            return
        scale = self._sc_small
        lh = self._text_height(self.font_small, scale)
        halo_pad = 2.0 * self._glyph_ratio(scale)
        min_y = self.HEAD + 4.0
        max_y = float(h - self.FOOT - 4.0)
        hover_ring = getattr(self, "hover_ring", -1)
        label_hits = self.__dict__.get("_label_hits")
        placed: list[QRectF] = list(frame_rects) if frame_rects is not None else []
        order = sorted(
            range(len(rings)),
            key=lambda ri: (0 if ri == hover_ring else 1, -rings[ri].r * s),
        )
        base_op = qp.opacity()
        for ri in order:
            rc = rings[ri]
            if getattr(rc, "_coalescing", False) or getattr(rc, "_body_alpha", 1.0) < 0.18:
                continue
            rr = rc.r * s
            is_hov = ri == hover_ring
            if not is_hov and (rc.kind != "dir" or rr < 18.0):
                continue
            cx, cy = ox + rc.x * s, oy + rc.y * s
            max_w = max(60.0, min(140.0, rr * 3.0))
            txt = self._elide(self.font_small, rc.name, max_w)
            tw = self._text_width(self.font_small, txt, scale) + halo_pad
            xn = _clamp_x(self, cx - tw / 2.0, tw, w)
            yn = self._sn(cy - rr - lh - 4.0)
            if yn < min_y:
                yn = self._sn(cy + rr + 4.0)
            box = QRectF(xn - 2.0, yn - 1.0, tw + 4.0, lh + halo_pad + 2.0)
            if not is_hov and not _fits_free(box, placed, min_y, max_y):
                continue
            if exclude and any(box.intersects(er) for er in exclude):
                continue
            placed.append(box)
            if frame_rects is not None:
                frame_rects.append(box)
            if label_hits is not None:
                label_hits.append((box, True, ri))
            col = (theme.color("mono_text") if self.look == "mono"
                   else self._folder_col(rc.label_color))
            op = base_op * getattr(rc, "_body_alpha", 1.0) * (1.0 if is_hov else 0.90)
            qp.setOpacity(op)
            self._blit_glyph(qp, QPointF(xn, yn),
                             self._glyphs(txt, self.font_small, col, scale, True))
        qp.setOpacity(base_op)

    def _paint_header(self, qp: QPainter) -> None:
        # Right top: duplicate count, kept cleanly left of the menu mark.
        right_edge = self._menu_rect().left() - 10.0
        bold_h = self._text_height(self.font_head)
        qp.setFont(self.font_head)
        if self.show_dupes:
            head = f"{self.dupe_groups} duplicate groups · {human(self.dupe_waste)} redundant"
            head_w = self._text_width(self.font_head, head)
            head_left = max(self.width() * 0.45, right_edge - head_w)
            head_rect = QRectF(head_left, 8.0, right_edge - head_left, bold_h)
            qp.setPen(theme.color("text_bright"))
            self._text(qp, head_rect, Qt.AlignRight | Qt.AlignTop, head)
            crumb_limit = head_left - 24.0
        else:
            crumb_limit = right_edge - 24.0

        # Clickable breadcrumb: every part jumps back to that folder.
        qp.setFont(self.font_head)
        k = self.TEXT_SCALE.get(self.font_head.pixelSize(), 1)
        head_line_h = self._text_height(self.font_head, k)
        x = float(self.MARGIN)
        self.crumb_rects = []
        for i, (cid, label) in enumerate(self.crumbs):
            last = i == len(self.crumbs) - 1
            avail_crumb = crumb_limit - x - (0.0 if last else 30.0)
            if avail_crumb < 24.0 and i > 0:
                break
            shown = self._elide(self.font_head, label, max(24.0, avail_crumb))
            w = self._text_width(self.font_head, shown, k)
            rect = QRectF(x, 8.0, w, head_line_h)
            hot = theme.color("mono_rim" if self.look == "mono" else "hot")
            txt, dim = theme.color("text"), theme.color("text_dim")
            qp.setPen(hot if i == self.hover_crumb and not last else (txt if last else dim))
            self._text(qp, rect, Qt.AlignLeft | Qt.AlignVCenter, shown)
            if not last:
                self.crumb_rects.append((rect, cid))
                qp.setPen(dim)
                self._text(qp, QRectF(x + w, 8.0, 30.0, head_line_h), Qt.AlignCenter, ">")
            x += w + 30.0

        # Row 2: left folder stats and right duplicate note, guaranteed non-overlapping.
        row2_y = max(44.0, 8.0 + bold_h + 4.0)
        row2_h = max(self._text_height(self.font), self._text_height(self.font_small))
        stats = (f"{human(self.total)}  ·  {self.total_files:,} files  ·  {self.total_folders:,} folders"
                 f"  ·  {sum(c.loaded for c in self.clouds)}/{len(self.clouds)} clouds loaded")
        note = ("same size and sampled content, >= 1 MB, shown files only; hard links count once"
                if self.show_dupes else "")
        avail_row2 = max(0.0, float(self.width() - 2 * self.MARGIN) - 24.0)
        stats_w = self._text_width(self.font, stats)
        note_w = self._text_width(self.font_small, note)
        if stats_w + note_w > avail_row2:
            note_budget = min(note_w, avail_row2 * 0.46)
            note = self._elide(self.font_small, note, note_budget)
            note_w = self._text_width(self.font_small, note)
            stats_budget = max(0.0, avail_row2 - note_w)
            stats = self._elide(self.font, stats, stats_budget)
        qp.setFont(self.font)
        qp.setPen(theme.color("text_dim"))
        if stats:
            self._text(qp, QRectF(float(self.MARGIN), row2_y, max(1.0, avail_row2 - note_w), row2_h),
                       Qt.AlignLeft | Qt.AlignVCenter, stats)
        qp.setFont(self.font_small)
        qp.setPen(theme.color("text_dim"))
        if note:
            self._text(qp, QRectF(self.width() - self.MARGIN - note_w - 4.0, row2_y, note_w + 4.0, row2_h),
                       Qt.AlignRight | Qt.AlignVCenter, note)

    def _extension_totals(self) -> tuple[list[tuple[str, int]], int]:
        """Return (sorted [(ext, bytes), ...], loaded_bytes) across loaded clouds (cached)."""
        ckey = (id(self.clouds), len(self.clouds),
                tuple((len(c.extension_bytes), len(c.dots), c.loaded) for c in self.clouds))
        hit = self.__dict__.get("_ext_totals_cache")
        if hit is not None and hit[0] == ckey:
            return hit[1]
        totals: dict[str, int] = {}
        has_exact = False
        for c in self.clouds:
            if c.extension_bytes:
                has_exact = True
                for ext, nbytes in c.extension_bytes.items():
                    if nbytes > 0:
                        totals[ext] = totals.get(ext, 0) + nbytes
        if not has_exact:
            for c in self.clouds:
                for d in c.dots:
                    if not d.dust and d.size > 0:
                        ext = theme.file_extension(d.name)
                        totals[ext] = totals.get(ext, 0) + d.size
        res = (sorted(totals.items(), key=lambda item: (-item[1], item[0])), sum(totals.values()))
        self._ext_totals_cache = (ckey, res)
        return res

    # Bottom type bar: how many segments and how wide, shared by the paint and
    # the hit-testing so the bar they see is the bar they click.
    TYPE_BAR_TOP = 14
    TYPE_BAR_H = 12.0

    def _type_bar_rect(self) -> tuple[float, float, float, float]:
        """(x, y, w, h) of the type bar: the full window width minus the normal margin."""
        x = float(self.MARGIN)
        return x, float(self.height() - self.FOOT + 16), float(max(self.width() - 2 * self.MARGIN, 0.0)), self.TYPE_BAR_H

    def _mono_bar_level(self, name: str) -> int:
        """The mono Bayer brightness level (1..8, or 0 for none) of one
        type-bar segment: the extension's category MONO_LEVEL for extension
        segments, 0 for "Other", "Loading", "No ext" and unknown extensions."""
        if not name.startswith("."):
            return 0
        cat = EXT_CAT.get(name[1:].lower())
        return MONO_LEVEL.get(CATEGORIES[cat][1], 0) if cat is not None else 0

    def _mono_bar_segment(self, qp: QPainter, x: float, y: float, w: float, h: float,
                          level: int) -> None:
        """One mono type-bar segment: a mono_fill block with the category's
        screen-space 8x8 Bayer mask (level 0: empty block) and a 1 px mono_memb
        frame, all on whole pixels."""
        x0, y0 = round(x), round(y)
        x1, y1 = round(x + w), round(y + h)
        if x1 <= x0 or y1 <= y0:
            return
        qp.save()
        qp.setRenderHint(QPainter.Antialiasing, False)
        qp.setPen(Qt.NoPen)
        qp.fillRect(x0, y0, x1 - x0, y1 - y0, theme.color("mono_fill"))
        lv = int(level)
        if lv > 0:
            qp.setBrushOrigin(0, 0)
            qp.fillRect(x0, y0, x1 - x0, y1 - y0, QBrush(gpu.mono_tile(lv)))
        memb = theme.color("mono_memb")
        qp.fillRect(x0, y0, x1 - x0, 1, memb)
        qp.fillRect(x0, y1 - 1, x1 - x0, 1, memb)
        qp.fillRect(x0, y0, 1, y1 - y0, memb)
        qp.fillRect(x1 - 1, y0, 1, y1 - y0, memb)
        qp.restore()

    def _mono_swatch(self, qp: QPainter, cx: float, cy: float, r: float, level: int) -> None:
        """A legend swatch as a mini mono cell: mono_fill body, screen-space
        8x8 Bayer dot mask (when level > 0) and the level's mono_rim contour
        style (dotted/dashed/full) so the legend explains the cells."""
        path = QPainterPath()
        path.addEllipse(QPointF(cx, cy), r, r)
        qp.save()
        qp.setRenderHint(QPainter.Antialiasing, True)
        qp.setPen(Qt.NoPen)
        qp.setBrush(theme.color("mono_fill"))
        qp.drawPath(path)
        lv = int(level)
        if lv > 0:
            qp.save()
            qp.setClipPath(path)
            qp.setRenderHint(QPainter.Antialiasing, False)
            qp.setBrushOrigin(0, 0)
            qp.fillRect(path.boundingRect().toAlignedRect(), QBrush(gpu.mono_tile(lv)))
            qp.restore()
        qp.setBrush(Qt.NoBrush)
        qp.setPen(gpu.mono_contour_pen(lv))
        qp.drawPath(path)
        qp.restore()

    def _type_bar_parts(self) -> list[tuple[str, QColor, int]]:
        """(name, colour, bytes) of every type-bar segment in byte order: the top
        extensions, the rest of them as "Other", the not-yet-loaded bytes as "Loading"."""
        ordered, loaded_bytes = self._extension_totals()
        total = max(self.total, 1)
        unknown = max(self.total - loaded_bytes, 0)
        parts: list[tuple[str, QColor, int]] = [
            (f".{ext}" if ext else "No ext", theme.extension_color(ext), nbytes)
            for ext, nbytes in ordered[:self.TYPE_BAR_TOP]
        ]
        other_bytes = sum(nbytes for _, nbytes in ordered[self.TYPE_BAR_TOP:])
        if other_bytes > 0:
            parts.append(("Other", theme.color("cat_other"), other_bytes))
        if unknown > 0:
            parts.append(("Loading", theme.color("share_loading"), unknown))
        return parts

    # The drawn bar eases: TYPE_BAR_TAU is the ease time constant - each tick step
    # moves every shown share 1 - exp(-dt / TAU) of the way to its target, so a
    # delivery reshapes the bar over ~0.35 s instead of one frame.  The exact
    # _type_bar_parts() above stay the truth; only the drawn shares ease.
    TYPE_BAR_TAU = 0.12

    def _ease_type_bar(self, now: float) -> bool:
        """Advance the shown type-bar shares toward the exact part shares once per
        tick (the tick calls this; paint only reads ``_bar_shown``).  A folder's
        first bar seeds exactly (no glide from the previous folder); new names
        start at 0, vanished names ease to 0 and drop below 1e-4.  Returns True
        while any shown share still differs from its target."""
        total = max(self.total, 1)
        targets = {name: (color, nbytes / total)
                   for name, color, nbytes in self._type_bar_parts() if nbytes > 0}
        shown = self._bar_shown
        if not shown:
            self._bar_shown = dict(targets)
            self._bar_t = now
            return False
        dt = min(now - self._bar_t, 0.1)
        self._bar_t = now
        k = 1.0 - math.exp(-dt / self.TYPE_BAR_TAU) if dt > 0.0 else 0.0
        moving = False
        eased: dict[str, tuple[QColor, float]] = {}
        for name, (color, share) in targets.items():
            cur = shown[name][1] if name in shown else 0.0
            if abs(cur - share) <= 1e-4:
                eased[name] = (color, share)                  # snap onto the target
            else:
                eased[name] = (color, cur + (share - cur) * k)
                moving = True
        for name, (color, share) in shown.items():
            if name in targets:
                continue
            if share > 1e-4:                                  # fading out: ease to 0
                eased[name] = (color, share * (1.0 - k))
                moving = True
        self._bar_shown = eased
        return moving

    def _type_bar_segments(self) -> list[tuple[str, QColor, int, float, float]]:
        """The drawn segments with their x spans inside the full-width bar: each
        segment's width follows its eased share (``_bar_shown``), normalised so the
        spans always fill the whole bar; parts keep their order, fading-out names
        sit at the end with their stored colour.  The bytes stay the exact ones,
        so hit tests and tooltips keep reading the truth."""
        bar_x, _y, bar_w, _bar_h = self._type_bar_rect()
        shown = getattr(self, "_bar_shown", None) or {}
        total = max(self.total, 1)
        entries: list[tuple[str, QColor, int, float]] = []
        part_names: set[str] = set()
        for name, color, nbytes in self._type_bar_parts():
            part_names.add(name)
            if nbytes <= 0:
                continue
            share = shown[name][1] if name in shown else nbytes / total
            entries.append((name, color, nbytes, share))
        for name, (color, share) in shown.items():
            if name not in part_names and share > 0.0:
                entries.append((name, color, 0, share))
        share_sum = sum(entry[3] for entry in entries)
        segments: list[tuple[str, QColor, int, float, float]] = []
        x = bar_x
        if share_sum > 0.0:
            for name, color, nbytes, share in entries:
                x1 = x + bar_w * share / share_sum
                segments.append((name, color, nbytes, x, x1))
                x = x1
        return segments

    def _paint_footer(self, qp: QPainter, s: float) -> None:
        if not self.show_type_bar:
            return
        mono = self.look == "mono"
        bar_x, y, bar_w, bar_h = self._type_bar_rect()
        right_edge = bar_x + bar_w
        segments = self._type_bar_segments()

        # The duplicate key and the scale reference: one row below the legend,
        # right-aligned in their own row, so the full-width bar and the legend
        # never overlap them at any window size or scale.
        dup_txt = "duplicate"
        dup_w = self._text_width(self.font_small, dup_txt)
        dup_h = self._text_height(self.font_small)
        key_y = y + bar_h + 10.0 + self._text_height(self.font_small) + 8.0
        dup_text_x = right_edge - dup_w
        dup_line_x0 = dup_text_x - 48.0
        dup_line_x1 = dup_text_x - 8.0
        # The duplicate key line carries the link colour; in mono the links are
        # grey, so the key line reads in mono_memb.
        qp.setPen(theme.tint("mono_memb" if mono else "link_rest", 120))
        qp.drawLine(QPointF(dup_line_x0, key_y + dup_h / 2.0), QPointF(dup_line_x1, key_y + dup_h / 2.0))
        qp.setPen(theme.color("text"))
        qp.setFont(self.font_small)
        self._text(qp, QRectF(dup_text_x, key_y, dup_w + 2.0, dup_h),
                   Qt.AlignLeft | Qt.AlignVCenter, dup_txt)
        ref = None
        for nbytes in (1 << 20, 10 << 20, 100 << 20, 1 << 30, 10 << 30, 100 << 30, 1 << 40):
            if world_radius(nbytes, self.total) * s <= 22:
                ref = nbytes
        if ref:
            rr = max(world_radius(ref, self.total) * s, 1.0)
            ref_txt = f"= {human(ref)}"
            ref_w = self._text_width(self.font, ref_txt)
            ref_h = self._text_height(self.font)
            ref_text_x = dup_line_x0 - 16.0 - ref_w
            cx = ref_text_x - rr - 10.0
            qp.setPen(QPen(theme.color("text"), 1))
            qp.setBrush(Qt.NoBrush)
            qp.drawEllipse(QPointF(cx, key_y + dup_h / 2.0), rr, rr)
            qp.setFont(self.font)
            qp.setPen(theme.color("text"))
            self._text(qp, QRectF(ref_text_x, key_y + dup_h / 2.0 - ref_h / 2.0, ref_w + 2.0, ref_h),
                       Qt.AlignLeft | Qt.AlignVCenter, ref_txt)

        # Type bar: full window width, the drawn segments follow the eased shares
        # (_bar_shown); the legend percentages read the same shares.  In mono each
        # segment is a mono_fill block with its category dot grid and a 1 px
        # mono_memb frame; the colour look fills it with the extension colour.
        shown = getattr(self, "_bar_shown", None) or {}
        total = max(self.total, 1)
        qp.setPen(Qt.NoPen)
        legend: list[tuple[str, QColor, float]] = []
        for name, color, nbytes, sx0, sx1 in segments:
            share = shown[name][1] if name in shown else max(nbytes, 0) / total
            w = sx1 - sx0
            if mono:
                self._mono_bar_segment(qp, sx0, y, w, bar_h, self._mono_bar_level(name))
            else:
                qp.setBrush(color)
                qp.drawRect(QRectF(sx0, y, w, bar_h))
            if getattr(self, "hover_bar", None) == name:
                qp.setPen(QPen(theme.color("text_bright"), 1))
                qp.setBrush(Qt.NoBrush)
                qp.drawRect(QRectF(sx0, y, w, bar_h))
            if share >= 0.005 or not legend:
                legend.append((name, color, share))

        # Legend row below the bar: elided so items never overlap each other or run past the edge.
        qp.setFont(self.font_small)
        leg_h = self._text_height(self.font_small)
        ly = y + bar_h + 10.0
        lx = bar_x
        max_x = right_edge
        ellipsis = "..."
        ellipsis_w = self._text_width(self.font_small, ellipsis)
        for i, (name, color, share) in enumerate(legend):
            pct = 100.0 * share
            pct_str = f" {pct:.0f} %" if pct >= 0.5 else " <1 %"
            label = f"{name}{pct_str}"
            lw = self._text_width(self.font_small, label)
            has_more = i < len(legend) - 1
            reserve = (ellipsis_w + 10.0) if has_more else 0.0
            if lx + 14.0 + lw + reserve > max_x:
                if i == 0:
                    avail = max_x - lx - 14.0 - self._text_width(self.font_small, pct_str)
                    short_name = self._elide(self.font_small, name, max(16.0, avail))
                    label = f"{short_name}{pct_str}"
                    lw = self._text_width(self.font_small, label)
                    if lx + 14.0 + lw > max_x:
                        break
                else:
                    if lx + ellipsis_w <= max_x:
                        qp.setPen(theme.color("text_dim"))
                        self._text(qp, QRectF(lx, ly, ellipsis_w + 2.0, leg_h),
                                   Qt.AlignLeft | Qt.AlignVCenter, ellipsis)
                    break
            if mono:
                self._mono_swatch(qp, lx + 5.5, ly + leg_h / 2.0, 5.5,
                                  self._mono_bar_level(name))
            else:
                qp.setPen(Qt.NoPen)
                qp.setBrush(color)
                qp.drawEllipse(QPointF(lx + 5.0, ly + leg_h / 2.0), 4.5, 4.5)
            qp.setPen(theme.color("text"))
            self._text(qp, QRectF(lx + 14.0, ly, lw + 2.0, leg_h),
                       Qt.AlignLeft | Qt.AlignVCenter, label)
            lx += 14.0 + lw + 18.0

    def _info_layout(self) -> tuple[QRectF, list[str]] | None:
        if self.panel is not None:
            return None
        lines = []
        if 0 <= self.hover_link < len(self.links) and self.hover_dot is None:
            ci, di, cj, dj, size = self.links[self.hover_link]
            a, b = self.clouds[ci].dots[di], self.clouds[cj].dots[dj]
            lines = [f"Duplicate candidate: {a.name} · {human(size)}",
                     a.path.replace("/", "\\"), b.path.replace("/", "\\"),
                     "click: the action menu"]
        elif self.hover_dot is not None:
            c = self.clouds[self.hover_dot[0]]
            d = c.dots[self.hover_dot[1]]
            if d.dust:
                lines = [d.name, f"{human(d.size)} together, in {c.name}"]
            else:
                lines = [d.name, f"{human(d.size)} · {CATEGORIES[d.cat][0]}", d.path.replace("/", "\\")]
                marks = getattr(self, "analysis_badges", None)
                if marks and d.path in marks:
                    lines.append(f"analysis: {', '.join(sorted(marks[d.path]))}")
        elif self.hover_cloud >= 0:
            c = self.clouds[self.hover_cloud]
            if (self.hover_group is not None and self.hover_group[0] == self.hover_cloud
                    and 0 <= self.hover_group[1] < len(c.groups)
                    and self.show_subfolders):
                # On a subfolder bubble: the bubble's own name and size; the prefix
                # of an unwrapped bubble names the skipped dominant parent.
                g = c.groups[self.hover_group[1]]
                lines = [f"{c.name}/{g.name}", f"{human(g.bytes)} · {g.files:,} files"]
                gmarks = self._folder_badges(g.path) if getattr(self, "analysis_badges", None) else set()
                if gmarks:
                    lines.append(f"analysis: {', '.join(sorted(gmarks))}")
            else:
                lines = [c.name, f"{human(c.bytes)} · {c.files:,} files · {c.folders:,} folders"]
                note = self._folder_note(c.label_cat, c.label_purity, c.files)
                if note:
                    lines.append(note)
                fmarks = (self._folder_badges(c.path)
                          if c.kind == "dir" and getattr(self, "analysis_badges", None) else set())
                if fmarks:
                    lines.append(f"analysis: {', '.join(sorted(fmarks))}")
                if c.kind == "dir":
                    lines.append("click to open")
        elif 0 <= getattr(self, "hover_ring", -1) < len(getattr(self, "_ring_clouds", ())):
            rc = self._ring_clouds[self.hover_ring]
            lines = [rc.name, f"{human(rc.bytes)} · {rc.files:,} files · {rc.folders:,} folders"]
            note = self._folder_note(rc.label_cat, rc.label_purity, rc.files)
            if note:
                lines.append(note)
            if rc.kind == "dir":
                lines.append("click to open")
        elif self.hover_bar is not None and self.show_type_bar:
            part = next(((n, b) for n, _c, b, _x0, _x1 in self._type_bar_segments() if n == self.hover_bar), None)
            if part is not None:
                name, nbytes = part
                pct = 100.0 * nbytes / max(self.total, 1)
                lines = [name, f"{human(nbytes)} · {pct:.0f} % of the current folder"]
                if name == "Loading":
                    lines.append("these bytes are still loading")
                else:
                    lines.append("click: folder with the most of this type, ctrl+click: Explorer")
        if not lines:
            return None
        max_w = max(120.0, self.width() - 2.0 * self.MARGIN - 24.0)
        lines = [self._elide(self.font, line, max_w) for line in lines]
        lh = max(18.0, self._text_height(self.font) + 2.0)
        w = max(self._text_width(self.font, line) for line in lines) + 24.0
        h = 10.0 + lh * len(lines)
        x, y = float(self.MARGIN), self.height() - self.FOOT - h - 6.0
        return QRectF(x, y, w, h), lines

    def _tip_layout(self, avoid: QRectF | None = None) -> tuple[QRectF, str, str] | None:
        """Box and text for the hover tooltip, clamped inside the view and away from `avoid`."""
        if not self.show_tooltips:
            return None
        if self.panel is not None or self.mouse is None:
            return None
        if 0 <= self.hover_link < len(self.links) and self.hover_dot is None:
            ci, di, _, _, size = self.links[self.hover_link]
            title, sub = self.clouds[ci].dots[di].name, f"2 x {human(size)} · click for actions"
        elif self.hover_dot is not None:
            c = self.clouds[self.hover_dot[0]]
            d = c.dots[self.hover_dot[1]]
            title = d.name
            sub = f"{human(d.size)} together" if d.dust else f"{human(d.size)} · {CATEGORIES[d.cat][0]}"
        elif self.hover_cloud >= 0:
            c = self.clouds[self.hover_cloud]
            if (self.hover_group is not None and self.hover_group[0] == self.hover_cloud
                    and 0 <= self.hover_group[1] < len(c.groups)
                    and self.show_subfolders):
                g = c.groups[self.hover_group[1]]
                title = f"{c.name}/{g.name}"
                sub = f"{human(g.bytes)} · {g.files:,} files"
            else:
                note = self._folder_note(c.label_cat, c.label_purity, c.files)
                sub = f"{human(c.bytes)} · {c.files:,} files" + (f" · {note}" if note else "")
                title = c.name
        elif 0 <= getattr(self, "hover_ring", -1) < len(getattr(self, "_ring_clouds", ())):
            rc = self._ring_clouds[self.hover_ring]
            note = self._folder_note(rc.label_cat, rc.label_purity, rc.files)
            sub = f"{human(rc.bytes)} · {rc.files:,} files" + (f" · {note}" if note else "")
            title = rc.name
        elif self.hover_bar is not None and self.show_type_bar:
            part = next(((n, b) for n, _c, b, _x0, _x1 in self._type_bar_segments() if n == self.hover_bar), None)
            if part is None:
                return None
            name, nbytes = part
            title = name
            if name == "Loading":
                sub = f"{human(nbytes)} still loading"
            else:
                pct = 100.0 * nbytes / max(self.total, 1)
                sub = f"{human(nbytes)} · {pct:.0f} % · click opens its biggest folder"
        else:
            return None
        title = self._elide(self.font_bold, title, 520.0)
        bh = self._text_height(self.font_bold)
        sh = self._text_height(self.font_small)
        w = max(self._text_width(self.font_bold, title), self._text_width(self.font_small, sub)) + 28.0
        h = bh + sh + 14.0
        min_y = self.HEAD + 4.0
        max_y = self.height() - self.FOOT - h - 4.0
        mx, my = self.mouse
        x = min(max(mx + 18.0, float(self.MARGIN)), max(float(self.MARGIN), self.width() - w - 8.0))
        y = my + 20.0
        if y > max_y:
            y = my - h - 12.0
        y = min(max(y, min_y), max(min_y, max_y))
        rect = QRectF(x, y, w, h)
        if avoid is not None and rect.intersects(avoid):
            alt_y = my - h - 12.0
            if alt_y >= min_y and not QRectF(x, alt_y, w, h).intersects(avoid):
                rect = QRectF(x, alt_y, w, h)
            else:
                alt_x = max(float(self.MARGIN), mx - w - 18.0)
                if not QRectF(alt_x, y, w, h).intersects(avoid):
                    rect = QRectF(alt_x, y, w, h)
                else:
                    rect = QRectF(x, max(min_y, avoid.top() - h - 6.0), w, h)
        return rect, title, sub

    def _overlay_exclude_rects(self) -> list[QRectF]:
        """Screen rects occupied by active hover boxes so scene labels never draw under them."""
        if self.panel is not None:
            return []
        out: list[QRectF] = []
        info = self._info_layout()
        info_rect = info[0] if info is not None else None
        if info_rect is not None:
            out.append(info_rect.adjusted(-2.0, -2.0, 2.0, 2.0))
        tip = self._tip_layout(avoid=info_rect)
        if tip is not None:
            out.append(tip[0].adjusted(-2.0, -2.0, 2.0, 2.0))
        return out

    def _paint_info(self, qp: QPainter) -> None:
        layout = self._info_layout()
        if layout is None:
            return
        rect, lines = layout
        lh = max(18.0, self._text_height(self.font) + 2.0)
        ascent = self._metrics(self.font)[1] * self._glyph_ratio(self._sc_font)
        old = qp.opacity()
        qp.setOpacity(old * getattr(self, "tip_alpha", 1.0))
        qp.setFont(self.font)
        qp.setPen(QPen(theme.color("text_dim"), 1))
        qp.setBrush(theme.tint("box_bg", 230))
        qp.drawRect(rect)
        qp.setPen(theme.color("text"))
        for i, line in enumerate(lines):
            self._text(qp, QPointF(rect.x() + 12.0, rect.y() + 6.0 + ascent + lh * i), line)
        qp.setOpacity(old)

    def _paint_tip(self, qp: QPainter) -> None:
        """Name and size right next to the mouse for whatever is under it."""
        info = self._info_layout()
        layout = self._tip_layout(avoid=info[0] if info is not None else None)
        if layout is None:
            return
        rect, title, sub = layout
        bh = self._text_height(self.font_bold)
        ba = self._metrics(self.font_bold)[1] * self._glyph_ratio(self.TEXT_SCALE.get(self.font_bold.pixelSize(), 1))
        sa = self._metrics(self.font_small)[1] * self._glyph_ratio(self._sc_small)
        old = qp.opacity()
        qp.setOpacity(old * getattr(self, "tip_alpha", 1.0))
        mono = self.look == "mono"
        qp.setPen(QPen(theme.tint("mono_memb" if mono else "link_rest", 150), 1.0))
        qp.setBrush(theme.tint("mono_fill" if mono else "hint_bg", 235))
        qp.drawRect(rect)
        qp.setFont(self.font_bold)
        qp.setPen(theme.color("white"))
        self._text(qp, QPointF(rect.x() + 14.0, rect.y() + 6.0 + ba), title)
        qp.setFont(self.font_small)
        qp.setPen(theme.color("text"))
        self._text(qp, QPointF(rect.x() + 14.0, rect.y() + 8.0 + bh + sa), sub)
        qp.setOpacity(old)

    # -- corner menu mark, help overlay, first-start hint ---------------------------

    def _home_visible(self) -> bool:
        """Whether a way back to the start screen exists: inside a scanned
        tree the app can return from.  False on a straight --db launch (no
        return hook).  Controls the corner menu's "Home" entry."""
        return self._on_return_to_drives is not None

    def _menu_rect(self) -> QRectF:
        """Bounds of the three-dot mark to the right of the header."""
        return QRectF(self.width() - self.MARGIN - 6, 8, 28, 28)

    def _menu_contains(self, p) -> bool:
        """Whether a widget-coordinate point is on the menu mark (with a small reach)."""
        return self._menu_rect().adjusted(-4, -4, 4, 4).contains(p)

    def _paint_menu(self, qp: QPainter) -> None:
        """The corner menu mark: three 2x2 px dots stacked vertically (3 px gap),
        dim at rest, lit on hover.  No "vertical ellipsis" glyph: Spleen lacks one."""
        rect = self._menu_rect()
        color = theme.color("text_bright") if self.hover_menu else theme.color("text_dim")
        x = int(rect.x() + (rect.width() - 2.0) / 2.0)
        y = int(rect.y() + (rect.height() - 12.0) / 2.0)
        for i in range(3):
            qp.fillRect(QRect(x, y + i * 5, 2, 2), color)

    def _help_box(self) -> QRectF:
        """The centred panel of the help overlay, sized from the binding table."""
        fm = QFontMetrics(self.font_small)
        rows = shortcuts.BINDINGS
        key_w = max(fm.horizontalAdvance(b.key) for b in rows)
        act_w = max(fm.horizontalAdvance(b.action) for b in rows)
        w = min(max(key_w + act_w + 76, 320.0), float(self.width() - 2 * self.MARGIN))
        h = min(66.0 + 22.0 * len(rows) + 12.0, float(self.height() - 2 * self.MARGIN))
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def _paint_help(self, qp: QPainter) -> None:
        """The help overlay: a calm dark panel in the centre listing every binding.

        The rows are generated from ``shortcuts.BINDINGS`` - the same table
        keyPressEvent dispatches on - so the list can never drift from the
        bindings the view actually handles.  The scene stays dimmed behind it.
        """
        if not self.help_open:
            return
        qp.fillRect(self.rect(), theme.tint("scrim", 205))
        fm = QFontMetrics(self.font_small)
        box = self._help_box()
        rows = shortcuts.BINDINGS
        key_w = max(fm.horizontalAdvance(b.key) for b in rows)
        act_w = max(fm.horizontalAdvance(b.action) for b in rows)
        x_key = box.left() + 24
        x_act = x_key + key_w + 28
        w_act = max(8.0, min(act_w, box.right() - 24 - x_act))
        qp.setPen(QPen(theme.color("line"), 1))
        qp.setBrush(theme.color("panel_bg"))
        qp.drawRect(box)
        qp.setFont(self.font_bold)
        qp.setPen(theme.color("text_bright"))
        self._text(qp, QPointF(x_key, box.top() + 22), "shortcuts")
        y = box.top() + 22 + QFontMetrics(self.font_bold).height() + 8
        qp.setPen(QPen(theme.color("line"), 1))
        qp.drawLine(QPointF(box.left() + 12, y), QPointF(box.right() - 12, y))
        y += 12
        qp.setFont(self.font_small)
        for b in rows:
            if y + 22 > box.bottom() - 8:
                break
            qp.setPen(theme.color("text_bright"))
            self._text(qp, QPointF(x_key, y), b.key)
            qp.setPen(theme.color("text"))
            self._text(qp, QPointF(x_act, y), self._elide(self.font_small, b.action, w_act))
            y += 22

    def _paint_hint(self, qp: QPainter) -> None:
        """The one-line first-start hint at the bottom of the view.

        Armed on the first real show (the view stores that fact in the
        settings store, see ``shortcuts.mark_hint_seen``), it fades out over
        six seconds and is gone for good afterwards.
        """
        if self._hint_t0 is None:
            return
        age = time.monotonic() - self._hint_t0
        if age >= shortcuts.HINT_FADE_S:
            self._hint_t0 = None
            return
        old = qp.opacity()
        qp.setOpacity(min(1.0, (shortcuts.HINT_FADE_S - age) / shortcuts.HINT_FADE_S))
        qp.setFont(self.font_small)
        qp.setPen(theme.color("text_dim"))
        self._text(qp, QRectF(0, self.height() - 32, self.width(), 22),
                   Qt.AlignHCenter | Qt.AlignBottom, shortcuts.HINT_TEXT)
        qp.setOpacity(old)
