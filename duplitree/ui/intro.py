"""Start screen: the DUPLITREE logo in the C64 font.

The logo stands at once; the screen offers one tile per mounted drive plus a
"Folder..." tile: a click on a drive tile (or typing its letter, or the first
letter of its name on macOS) starts exactly like choosing that drive's root
folder, a click on the folder tile opens the folder dialog, and the close
button or Escape closes the window. A selection fades the whole screen
linearly to black over `FADE` seconds and then `folder_chosen` fires once.
The C64 font (CC0) is drawn as whole screen pixels per font pixel, never
smoothed.

On Windows a small line under the tile block points to the Everything index
when it would speed the first scan up (it is missing, or not running, or the
drive volumes are not indexed).  A click on "Get Everything" only opens the
voidtools download page in the browser -- the app never downloads or installs
anything itself.  "Don't show again" is remembered in the settings store.
The detection probes run in a short-lived worker thread and never touch Qt
objects, so the paint thread is not blocked by them.
"""

from __future__ import annotations

import math
import os
import sys
import threading
import time
from dataclasses import dataclass
from importlib import resources

from PySide6.QtCore import (QPoint, QRect, QStorageInfo, QUrl, Qt, QTimer,
                            Signal)
from PySide6.QtGui import (QColor, QDesktopServices, QFont, QFontDatabase,
                           QFontMetrics, QImage, QPainter, QPen)
from PySide6.QtWidgets import QFileDialog, QWidget

from duplitree import everything
from duplitree.cli import human_size
from duplitree.ui import shortcuts, theme

LOGO = "DUPLITREE"
FADE = 1.5          # seconds the selection fade to black takes
TILE_W, TILE_H = 268, 168      # preferred tile size
TILE_GAP = 20                   # space between tiles and below the last row
_SIDE = 40                      # margin kept free around the tile block
_MIN_W, _MIN_H = 96, 64        # smallest tile size before tiles wrap
_CLOSE = 44                     # close button edge length
_family: str | None = None

# The Everything onboarding line under the tile block: the button labels and
# the vertical gap between the tile block and the line.
_EVL_BTN = {"get": "Get Everything", "dismiss": "Don't show again"}
_EVL_GAP = 12


def _open_in_browser(url: str) -> None:
    """Open ``url`` in the default browser.

    The only "action" the Everything hint performs: the app never downloads
    or installs anything itself (task 45, hard constraint 1).
    """
    QDesktopServices.openUrl(QUrl(url))


@dataclass
class Drive:
    """A mounted drive offered as a tile on the start screen."""

    root: str        # e.g. "C:/"
    label: str
    total: int       # bytes
    free: int        # bytes


def list_drives() -> list[Drive]:
    """Mounted, ready drives with a usable total size, sorted by root.

    On macOS the APFS system subvolumes below ``/System/Volumes`` (the
    data, recovery and VM volumes) are not offered as tiles: only the
    root ``/`` (the merged system + data volume) and the attached
    volumes under ``/Volumes``.
    """
    def offerable(root: str) -> bool:
        if sys.platform != "darwin":
            return True
        return root == "/" or (root.startswith("/Volumes/")
                               and root != "/Volumes")

    drives = [
        Drive(vol.rootPath(), vol.displayName() or vol.name(),
              vol.bytesTotal(), vol.bytesAvailable())
        for vol in QStorageInfo.mountedVolumes()
        if vol.isValid() and vol.isReady() and vol.bytesTotal() > 0
        and offerable(vol.rootPath())
    ]
    drives.sort(key=lambda d: d.root)
    return drives


def _c64_family() -> str:
    global _family
    if _family is None:
        data = (resources.files("duplitree") / "assets" / "fonts" / "c64.ttf").read_bytes()
        families = QFontDatabase.applicationFontFamilies(QFontDatabase.addApplicationFontFromData(data))
        if not families:
            raise RuntimeError("cannot load c64.ttf")
        _family = families[0]
    return _family


def text_pixels(text: str) -> tuple[list[tuple[int, int]], int, int]:
    """Lit pixels of `text` in the 8x8 C64 font, plus its width and height."""
    font = QFont(_c64_family())
    font.setPixelSize(8)
    font.setStyleStrategy(QFont.StyleStrategy.NoAntialias)
    # Draw with generous margins at the font's baseline, then crop to the lit
    # pixels: a tight 8 px canvas clips the top rows of the glyphs.
    w, h = 8 * len(text) + 16, 32
    img = QImage(w, h, QImage.Format.Format_RGB32)
    img.fill(Qt.GlobalColor.black)     # offscreen glyph mask, not a display colour
    p = QPainter(img)
    p.setFont(font)
    p.setPen(Qt.GlobalColor.white)
    p.drawText(QPoint(8, 8 + p.fontMetrics().ascent()), text)
    p.end()
    lit = [(x, y) for y in range(h) for x in range(w) if QColor(img.pixel(x, y)).red() > 127]
    if not lit:
        return [], 0, 0
    x_min = min(x for x, _ in lit)
    y_min = min(y for _, y in lit)
    pixels = [(x - x_min, y - y_min) for x, y in lit]
    return (pixels, max(x for x, _ in pixels) + 1, max(y for _, y in pixels) + 1)


class IntroScreen(QWidget):
    folder_chosen = Signal(str)

    def __init__(self, parent=None, drives: list[Drive] | None = None):
        super().__init__(parent)
        self.setMinimumSize(640, 400)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self._drives = list_drives() if drives is None else list(drives)
        self._logo, self._lw, self._lh = text_pixels(LOGO)
        self._hint, self._hw, self._hh = text_pixels("CHOOSE A DRIVE OR FOLDER")
        self._build_glyphs()
        self._dots, self._dw, self._dh = text_pixels("...")
        self._fade_t0: float | None = None
        self._chosen: str | None = None
        self._busy = False
        self._mouse = QPoint(-1, -1)
        # Everything onboarding hint (Windows only: the tool does not exist
        # elsewhere, so there is nothing to hint at).  The probes run on a
        # worker thread and only write these plain attributes; the 16 ms
        # timer repaints them on the next frame.
        self._ev_state: everything.Detection | None = None
        self._ev_missing: list[str] = []
        self._ev_hidden = bool(
            shortcuts.load_settings().get(shortcuts.EVERYTHING_HINT_KEY, False)
        )
        self._timer = QTimer(self, interval=16, timeout=self._tick)
        self._timer.start()
        if os.name == "nt" and not self._ev_hidden:
            threading.Thread(target=self._probe_everything, daemon=True,
                             name="Everything hint probe").start()

    def _build_glyphs(self) -> None:
        """Pre-render the tile glyphs like the logo: the drive letter on
        Windows, the first label letter on macOS."""
        if sys.platform == "darwin":
            self._glyphs = {
                d.root: text_pixels((d.label[:1] or "?").upper() + ":")
                for d in self._drives
            }
        else:
            self._glyphs = {d.root: text_pixels(d.root[:1] + ":") for d in self._drives}

    def _tick(self) -> None:
        if self._fade_t0 is not None and time.monotonic() - self._fade_t0 >= FADE:
            self._timer.stop()
            path, self._chosen = self._chosen, None
            self._fade_t0 = None
            self.folder_chosen.emit(path)
            return
        self.update()

    def _fade_progress(self) -> float | None:
        """0..1 through the selection fade, or None when nothing is fading."""
        if self._fade_t0 is None:
            return None
        return min(1.0, (time.monotonic() - self._fade_t0) / FADE)

    def reset(self) -> None:
        """Show a fresh start screen: re-read the drives, clear the fade."""
        self._drives = list_drives()
        self._build_glyphs()
        self._fade_t0 = None
        self._chosen = None
        if not self._timer.isActive():
            self._timer.start()
        self.update()

    # -- layout ----------------------------------------------------------------

    def close_rect(self) -> QRect:
        """The close button in the top right corner."""
        return QRect(self.width() - _CLOSE - 12, 12, _CLOSE, _CLOSE)

    def tile_rects(self) -> list[tuple[QRect, Drive | None]]:
        """Tile rectangles for the current size, in paint order.

        One entry per drive, then the folder tile whose drive is ``None``.
        Tiles fill one centred row and wrap into more centred rows if they do
        not fit the width.
        """
        W, H = self.width(), self.height()
        n = len(self._drives) + 1
        w = max(_MIN_W, min(TILE_W, (W - 2 * _SIDE - (n - 1) * TILE_GAP) // n))
        h = TILE_H if w == TILE_W else max(_MIN_H, int(TILE_H * w / TILE_W))
        per_row = max(1, (W - 2 * _SIDE + TILE_GAP) // (w + TILE_GAP))
        rows = math.ceil(n / per_row)
        _, _, _, hint_bottom = self._layout()
        top = hint_bottom + TILE_GAP
        need = rows * h + (rows - 1) * TILE_GAP
        avail = H - _SIDE - top
        if avail <= 0 or need > avail:
            # Too little room below the hint: shrink the tiles, then pin the
            # block so it still fits the window.
            h = max(48, int(h * max(avail, 0) / need)) if need else h
            need = rows * h + (rows - 1) * TILE_GAP
        y0 = max(_SIDE, min(top, H - _SIDE - need))
        rects: list[tuple[QRect, Drive | None]] = []
        for i, drive in enumerate(self._drives + [None]):
            row, col = divmod(i, per_row)
            in_row = min(per_row, n - row * per_row)
            row_w = in_row * w + (in_row - 1) * TILE_GAP
            x = (W - row_w) // 2 + col * (w + TILE_GAP)
            rects.append((QRect(x, y0 + row * (h + TILE_GAP), w, h), drive))
        return rects

    def _layout(self) -> tuple[int, int, int, int]:
        """Logo top, logo scale, hint top, hint bottom for the current size."""
        W, H = self.width(), self.height()
        big = max(3, int(W * 0.5 / self._lw))      # whole screen pixels per font pixel
        small = max(2, big // 3)
        y0 = int(H * 0.35) - self._lh * big // 2   # the logo stands at 35 % of the height
        htop = y0 + self._lh * big + 35 * small // 2
        return y0, big, htop, htop + self._hh * small

    def _pixel_glyph(self, qp: QPainter, x: int, y: int, s: int,
                     pixels: list[tuple[int, int]], colour: QColor) -> None:
        """Draw a C64 glyph from whole screen pixels, like the logo."""
        for px, py in pixels:
            qp.fillRect(x + px * s, y + py * s, s, s, colour)

    # -- input ----------------------------------------------------------------

    def mousePressEvent(self, event):
        pos = event.position().toPoint()
        if self.close_rect().contains(pos):
            self.window().close()
            return
        if self._busy or self._fade_t0 is not None:
            return
        for rect, drive in self.tile_rects():
            if rect.contains(pos):
                if drive is None:
                    self.choose()
                else:
                    self.select(drive.root)
                return
        for rect, action in self.ev_line_rects(QFontMetrics(self.font())):
            if action and rect.contains(pos):
                if action == "get":
                    _open_in_browser(everything.EVERYTHING_DOWNLOADS_URL)
                else:
                    self._dismiss_ev_hint()
                return

    def mouseMoveEvent(self, event):
        self._mouse = event.position().toPoint()
        self.update()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.window().close()
            return
        if self._busy or self._fade_t0 is not None:
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.choose()
            return
        if event.text() and event.text().isascii() and event.text().isalpha():
            wanted = event.text().casefold()
            for drive in self._drives:
                # the drive letter on Windows, the first label letter on macOS
                letter = (drive.label[:1] if sys.platform == "darwin"
                          else drive.root[:1]).casefold()
                if letter and letter == wanted:
                    self.select(drive.root)
                    return
        super().keyPressEvent(event)

    def choose(self) -> None:
        if self._busy or self._fade_t0 is not None:
            return
        self._busy = True
        try:
            path = QFileDialog.getExistingDirectory(self, "Choose folder")
        finally:
            self._busy = False
        if path:
            self.select(path)

    def select(self, path: str) -> None:
        """Fade the whole screen to black, then emit `folder_chosen(path)`."""
        if self._fade_t0 is not None:
            return
        self._chosen = path
        self._fade_t0 = time.monotonic()
        if not self._timer.isActive():
            self._timer.start()

    # -- Everything onboarding hint -------------------------------------------

    def _probe_everything(self) -> None:
        """Worker thread: ask Everything for its state and store it.

        Asks the service once (installed / running), and, when it answers,
        once per offered drive whether the drive's volume is indexed.  Only
        plain attributes are written -- never a Qt object -- so the paint
        thread is never blocked by the probes; the 16 ms timer picks the
        result up on the next frame.  No exception escapes.
        """
        try:
            det = everything.detect()
        except Exception:
            return
        if det.state == everything.STATE_READY:
            for drive in self._drives:
                try:
                    d = everything.detect(drive.root)
                except Exception:
                    continue
                if d.state == everything.STATE_NOT_INDEXED:
                    self._ev_missing.append(drive.root)
        self._ev_state = det

    def ev_line(self) -> tuple[str, tuple[str, ...]] | None:
        """The onboarding hint line (text, button actions), or None to hide it.

        Shown only on Windows and only after the probes finished; a dismissed
        hint stays dismissed (settings store), and a fully ready Everything
        (all offered volumes indexed) has nothing to say.
        """
        if os.name != "nt" or self._ev_hidden or self._ev_state is None:
            return None
        if self._ev_state.state in (everything.STATE_NOT_INSTALLED,
                                    everything.STATE_NOT_RUNNING):
            return ("Scans are much faster with Everything (free).",
                    ("get", "dismiss"))
        if self._ev_missing:
            drives = ", ".join(r.rstrip("/\\") for r in self._ev_missing)
            return (f"Everything runs, but {drives} is not indexed; the "
                    "normal scan is used.", ("dismiss",))
        return None

    def ev_line_rects(self, fm: QFontMetrics) -> list[tuple[QRect, str]]:
        """Hit rectangles of the hint line items, left to right.

        The first entry holds the message text (action ``""``), the rest are
        buttons named by action.  An empty list means the line is hidden
        (nothing to say, dismissed, or no room below the tile block).
        """
        line = self.ev_line()
        if line is None:
            return []
        text, actions = line
        widths = [fm.horizontalAdvance(text)]
        widths += [fm.horizontalAdvance(_EVL_BTN[a]) + 20 for a in actions]
        total = sum(widths) + _EVL_GAP * (len(widths) - 1)
        bottom = max(r.bottom() for r, _ in self.tile_rects())
        y = bottom + _EVL_GAP
        h = max(26, fm.height() + 10)
        if y + h > self.height() - 4:
            return []                                  # no room: hide the line
        x = (self.width() - total) // 2
        rects = [(QRect(x, y, widths[0], h), "")]
        x += widths[0] + _EVL_GAP
        for action, w in zip(actions, widths[1:]):
            rects.append((QRect(x, y, w, h), action))
            x += w + _EVL_GAP
        return rects

    def _dismiss_ev_hint(self) -> None:
        """Remember the dismissal in the settings store and hide the line."""
        data = shortcuts.load_settings()
        data[shortcuts.EVERYTHING_HINT_KEY] = True
        shortcuts.save_settings(None, data)
        self._ev_hidden = True
        self.update()

    # -- painting -------------------------------------------------------------

    def paintEvent(self, event):
        qp = QPainter(self)
        qp.fillRect(self.rect(), theme.color("bg"))
        W = self.width()
        y0, big, htop, _ = self._layout()
        x0 = (W - self._lw * big) // 2
        progress = self._fade_progress()
        if progress is not None:
            qp.setOpacity(1.0 - progress)      # the selection fade to black
        white = theme.color("white")
        for px, py in self._logo:
            qp.fillRect(x0 + px * big, y0 + py * big, big, big, white)
        small = max(2, big // 3)
        hx = (W - self._hw * small) // 2
        grey = (theme.color("text_dim") if int(time.monotonic() * 2) % 2
                else theme.color("text"))
        self._pixel_glyph(qp, hx, htop, small, self._hint, grey)
        self._paint_tiles(qp, W)
        self._paint_ev_line(qp)
        self._paint_close_button(qp)

    def _paint_close_button(self, qp: QPainter) -> None:
        r = self.close_rect()
        if r.contains(self._mouse):
            qp.fillRect(r, theme.color("action_close"))
        pen = QPen(theme.color("white"))
        pen.setWidth(3)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        qp.setPen(pen)
        m = r.width() // 4
        qp.drawLine(r.x() + m, r.y() + m, r.x() + r.width() - m, r.y() + r.height() - m)
        qp.drawLine(r.x() + r.width() - m, r.y() + m, r.x() + m, r.y() + r.height() - m)

    def _paint_tiles(self, qp: QPainter, W: int) -> None:
        fm = QFontMetrics(self.font())
        for rect, drive in self.tile_rects():
            border = theme.color("hot") if rect.contains(self._mouse) else theme.color("text_dim")
            qp.setPen(QPen(border, 2))
            qp.setBrush(theme.color("panel"))
            qp.drawRect(rect)
            if drive is None:
                self._tile_glyph(qp, rect, self._dots, self._dw, self._dh, theme.color("white"))
                self._tile_text(qp, fm, rect, "Folder...", theme.color("text"))
            else:
                pixels, gw, gh = self._glyphs[drive.root]
                self._tile_glyph(qp, rect, pixels, gw, gh, theme.color("white"))
                self._tile_text(qp, fm, rect, "" if drive.label in ("", drive.root) else drive.label, theme.color("text"))
                self._paint_usage_bar(qp, rect, drive)
                text = f"{human_size(drive.total - drive.free)} used / {human_size(drive.total)}"
                self._tile_text(qp, fm, rect, text, theme.color("text_dim"), below=True)

    def _paint_ev_line(self, qp: QPainter) -> None:
        """The Everything onboarding line under the tile block, if any."""
        line = self.ev_line()
        if line is None:
            return
        text, actions = line
        fm = QFontMetrics(self.font())
        for rect, action in self.ev_line_rects(fm):
            if not action:
                qp.setPen(theme.color("text"))
                qp.drawText(rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                            text)
                continue
            border = theme.color("hot") if rect.contains(self._mouse) else theme.color("text_dim")
            box = rect.adjusted(2, 1, -2, -1)
            qp.setPen(QPen(border, 2))
            qp.setBrush(theme.color("panel"))
            qp.drawRect(box)
            qp.setPen(theme.color("text"))
            qp.drawText(box, Qt.AlignmentFlag.AlignCenter, _EVL_BTN[action])

    def _tile_glyph(self, qp: QPainter, rect: QRect,
                    pixels: list[tuple[int, int]], gw: int, gh: int, colour: QColor) -> None:
        s = max(2, min((rect.width() - 16) // max(1, gw),
                       int(rect.height() * 0.41) // max(7, gh)))   # 7: a C64 letter height, so the dots match the letters
        x = rect.x() + (rect.width() - gw * s) // 2
        y = rect.y() + 12
        self._pixel_glyph(qp, x, y, s, pixels, colour)

    def _tile_text(self, qp: QPainter, fm: QFontMetrics, rect: QRect,
                   text: str, colour: QColor, below: bool = False) -> None:
        """Centre `text` in the tile; `below` places it under the glyph."""
        if below:
            area = QRect(rect.x() + 10, rect.y() + rect.height() - 34,
                         rect.width() - 20, 24)
        else:
            area = QRect(rect.x() + 10, rect.y() + rect.height() * 52 // 100,
                         rect.width() - 20, 24)
        shown = fm.elidedText(text, Qt.TextElideMode.ElideMiddle, area.width())
        qp.setPen(colour)
        qp.drawText(area, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter, shown)

    def _paint_usage_bar(self, qp: QPainter, rect: QRect, drive: Drive) -> None:
        x = rect.x() + 26
        y = rect.y() + rect.height() - 42
        w = rect.width() - 52
        if drive.total > 0:
            filled = max(0, min(1, (drive.total - drive.free) / drive.total))
            used = int(w * filled)
        else:
            used = 0
        qp.fillRect(QRect(x, y, w, 8), theme.color("text_dim"))
        qp.fillRect(QRect(x, y, used, 8), theme.color("hot"))
