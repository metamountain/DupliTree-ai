"""Instant search overlay: a one-line field top centre of the clouds and the
hits as semi-transparent text drawn over the scene - no window, no panel box.

* Ctrl+F, "/" or the first typed letter open the field; Esc clears and
  closes (before the help overlay and the pinned panel); Up/Down walk the
  hits, Enter or a click on a row picks one.
* Every keystroke is handed to a worker thread that runs the query on its
  own read-only connection to the snapshot database (case-insensitive LIKE
  on the name, newest term wins, older deliveries dropped).  The UI thread
  never runs search SQL - it only swaps in the delivered rows; consecutive
  keystrokes are coalesced by an 80 ms debounce window in the worker.
* At most 30 rows are shown, sorted by size descending (files by their own
  size, folders by their scanned size), then one dim line "+N more ·
  refine".  A folder hit is marked with a trailing "/".
* Picking a hit closes the search, navigates to the hit's parent folder
  with the existing navigation code, and once that scene is loaded the
  camera flies onto the file cell or the folder circle over ~350 ms
  (smootherstep) while the hit pulses twice with the hover glow.  The
  landing camera (the hit at the viewport centre) rests until the next
  navigation.
"""
from __future__ import annotations

import math
import queue
import time

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QFont, QPainter

from duplitree.ui import shortcuts, theme
from duplitree.ui.cloud_loader import human
from duplitree.ui.search_worker import SearchHit, _SearchWorker


class CloudSearch:
    """The search overlay of the cloud view: field and hit-list state, the
    input and selection handling, the delivery swap-in, and the camera
    fly-to with its two-pulse highlight (see the module docstring)."""

    SEARCH_MAX_CHARS = 120
    SEARCH_LIMIT_ROWS = 30    # the most rows the overlay shows
    REST_ALPHA = 170          # the semi-transparent text of the unselected rows
    FLY_S = 0.35              # the camera flight onto the hit (smootherstep)
    PICK_TIMEOUT_S = 3.0      # give up on the fly-to if the hit never lands in a scene

    # -- lifecycle ------------------------------------------------------------

    def _search_init(self, db: str | None) -> None:
        self.search_open = False
        self.search_text = ""
        self.search_rows: list[SearchHit] = []
        self.search_total = 0
        self.search_sel = 0
        self.search_gen = 0
        self._search_waiting = False
        self.search_rects: list[tuple[QRectF, int]] = []
        self.search_field_rect: QRectF | None = None
        self.search_pending = None      # (SearchHit, armed at) to fly to once the scene settled
        self.search_fly = None          # (start, duration, (wx, wy), (s0, ox0, oy0), s_end)
        self.search_cam = None          # (wx, wy, scale): the resting camera after the fly
        self.search_pulse = None        # (start, duration, glow key)
        self.search_out: "queue.Queue" = queue.Queue()
        self.search_worker = None
        if db is not None:
            self.search_rebind(db)

    def search_rebind(self, db: str) -> None:
        """The view took over another snapshot: the worker follows, the overlay resets."""
        if self.search_worker is None:
            self.search_worker = _SearchWorker(db, self.search_out)
            self.search_worker.start()
            if self.search_open and self.search_text:
                self._search_query()
            return
        self.search_worker.rebind(db)
        self.search_open = False
        self.search_text = ""
        self.search_rows, self.search_total, self.search_sel = [], 0, 0
        self.search_gen = 0
        self._search_waiting = False
        self.search_rects = []
        self.search_field_rect = None
        self.search_pending = self.search_fly = self.search_cam = self.search_pulse = None

    def search_stop(self) -> None:
        """End the worker thread (the view is going away)."""
        self.search_worker.stop()

    # -- field ------------------------------------------------------------------

    def _search_open(self, text: str | None = None) -> None:
        """Open the field; an explicit ``text`` replaces the content and its rows."""
        self.search_open = True
        self.search_sel = 0
        if text is not None:
            self.search_text = text
            self.search_rows, self.search_total = [], 0
        if self.search_text:
            self._search_query()

    def _search_close(self, clear: bool = False) -> None:
        self.search_open = False
        self._search_waiting = False
        if clear:
            self.search_text = ""
            self.search_rows, self.search_total = [], 0
            if self.search_worker is not None:
                self.search_gen = self.search_worker.request("")
        self.search_rects = []
        self.search_field_rect = None
        self.search_sel = 0

    def _search_query(self) -> None:
        """Hand the current term to the worker (an empty term clears the rows)."""
        self.search_rows, self.search_total, self.search_sel = [], 0, 0
        self.search_rects.clear()
        if self.search_worker is None:
            # No snapshot is bound yet (the live scan is still running): keep
            # the field open and typing-clean, the rows arrive once the
            # database attaches.
            self._search_waiting = False
            return
        self._search_waiting = bool(self.search_text)
        self.search_gen = self.search_worker.request(self.search_text)

    def _search_delivery(self, gen: int, term: str, rows, total: int) -> None:
        """A finished query arriving from the worker thread: the newest one wins."""
        if gen != self.search_gen or term != self.search_text:
            return                          # superseded by a newer keystroke
        self._search_waiting = False
        self.search_rows = rows
        self.search_total = total
        self.search_sel = min(self.search_sel, max(0, len(rows) - 1))

    def _search_key(self, event) -> bool:
        """Keys of the open field; True when the event was consumed."""
        action = shortcuts.action_for(event)
        if action == "escape":
            self._search_close(clear=True)
            return True
        if action == "search":
            self._search_close(clear=False)      # Ctrl+F: the field opens and closes
            return True
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            if self.search_rows:
                self._search_pick(self.search_sel)
            elif not self._search_waiting:
                self._search_close(clear=False)
            return True
        if event.key() == Qt.Key_Backspace:
            if self.search_text:
                self.search_text = self.search_text[:-1]
                self._search_query()
            return True
        if action in ("up", "down"):
            if self.search_rows:
                step = -1 if action == "up" else 1
                self.search_sel = max(0, min(len(self.search_rows) - 1,
                                             self.search_sel + step))
            return True
        text = event.text()
        if text and text.isprintable() and event.modifiers() in (Qt.NoModifier, Qt.ShiftModifier):
            remaining = self.SEARCH_MAX_CHARS - len(self.search_text)
            if remaining > 0:
                self.search_text += text[:remaining]
                self._search_query()
            return True
        return False

    def _search_hover(self, p) -> None:
        """A mouse move: a row under the pointer becomes the selected one."""
        if not self.search_open:
            return
        self.search_sel = next((i for r, i in self.search_rects if r.contains(p)),
                               self.search_sel)

    def _search_click(self, p) -> bool:
        """A press with the overlay up: a row picks, the field keeps itself open,
        anything else closes.  True when the event was consumed, so the scene
        beneath takes no press."""
        if not self.search_open:
            return False
        index = next((i for r, i in self.search_rects if r.contains(p)), None)
        if index is not None:
            self._search_pick(index)
        else:
            field = self.search_field_rect
            if field is None or not field.contains(p):
                self._search_close(clear=False)
        return True

    # -- the pick: navigate, then fly to the hit --------------------------------

    def _search_root_id(self) -> int:
        """The snapshot root's entry id (the view's own scene connection runs this;
        it is one row lookup on a pick, not a search query)."""
        return self.con.execute("SELECT id FROM entries WHERE path = ''").fetchone()[0]

    def _search_pick(self, index: int) -> None:
        """Enter or a click on a row: close the search, go to the hit's parent
        folder (the existing navigation), and fly to the hit once it is loaded.

        The fly-to is armed after the navigation, because a real navigation
        clears the search camera state (and the scene this pick is for is the
        one that navigation opens)."""
        if not (0 <= index < len(self.search_rows)):
            self._search_close(clear=False)
            return
        hit = self.search_rows[index]
        self._search_close(clear=False)
        # A landing camera of an earlier pick no longer belongs to this one.
        pulse = self.search_pulse
        self.search_fly = self.search_cam = self.search_pulse = None
        if pulse is not None:
            self.glow.pop(pulse[2], None)
        if hit.path == "":
            if self.folder_id != self._search_root_id():
                self.navigate(self._search_root_id())
        elif hit.parent_id is not None and hit.parent_id != self.folder_id:
            self.navigate(hit.parent_id)
        self.search_pending = (hit, time.monotonic())

    # -- the camera fly-to and the two-pulse highlight ---------------------------

    def _search_target_of(self, hit: SearchHit):
        """Where the hit sits in the current scene: (world x, y, radius, glow key).

        A file hit flies to its cell; a folder hit to its cloud or its
        subfolder bubble.  A file hidden below the file budget falls back to
        the centre of the cloud that holds it; a folder the scene does not
        show (deeper than one level below the view) has no target."""
        for ci, c in enumerate(self.clouds):
            if hit.is_dir:
                if c.kind == "dir" and c.id == hit.id:
                    return (c.x, c.y, c.r, ("c", ci))
                for gi, g in enumerate(c.groups):
                    if g.id == hit.id:
                        return (c.x + g.x, c.y + g.y, g.r, ("g", ci, gi))
            else:
                for di, d in enumerate(c.dots):
                    if d.path == hit.path and not d.dust and not d.gone:
                        # A delivered dot already carries its subfolder offset in
                        # d.x/d.y (the loader bakes it in), like the painter's
                        # dot position - so it is not added twice here.
                        return (c.x + d.x, c.y + d.y, d.r, ("d", ci, di))
        if not hit.is_dir and hit.path:
            for ci, c in enumerate(self.clouds):
                if c.path and hit.path.startswith(c.path + "/"):
                    return (c.x, c.y, c.r, ("c", ci))
        return None

    def _search_anim(self, now: float) -> None:
        """One tick of the search camera: start the fly-to once the navigated
        scene is at rest, run the two-pulse glow, and hand the landing camera
        to the rest state (``search_cam``)."""
        if self.search_pulse is not None:
            t0, dur, key = self.search_pulse
            t = now - t0
            if t >= dur:
                self.search_pulse = None
                self.glow.pop(key, None)
            else:
                # Two full pulses over the window (one per 0.35 s), resting at 0.
                self.glow[key] = 0.5 - 0.5 * math.cos(2.0 * math.pi * 2.0 * t / dur)
        if self.search_fly is not None:
            t0, dur, target, _start, s_end = self.search_fly
            if now - t0 >= dur:
                wx, wy = target
                self.search_cam = (wx, wy, s_end)     # the landing camera rests here
                self.search_fly = None
                return
        if (self.search_pending is not None and self.zoom is None
                and getattr(self, "_pending_nav", None) is None and self.morph is None):
            hit, armed = self.search_pending
            if now - armed > self.PICK_TIMEOUT_S:
                self.search_pending = None          # the hit never landed in a scene (e.g. the root)
                return
            target = self._search_target_of(hit)
            if target is None:
                return                              # the scene is still loading; retry next tick
            self.search_pending = None
            wx, wy, wr, key = target
            s_fit, _ox, _oy = self._fit_all()
            w, h = self.width(), self.height()
            # The same end magnification the zoom-in uses: the hit reaches about
            # 42 % of the short viewport side, however big it is at the fit scale.
            k = 1.0 + (min(w, h) * 0.42 / max(wr * s_fit, 1.0) - 1.0)
            # The flight starts where the camera rests now - the scene's fit, or the
            # landing camera of an earlier pick - so a second pick in the same
            # folder blends instead of jumping.
            self.search_fly = (now, self.FLY_S, (wx, wy), self._fit(), s_fit * k)
            self.search_pulse = (now, 2.0 * self.FLY_S, key)

    def _search_fly_tf(self, fly: tuple) -> tuple[float, float, float]:
        """The camera transform of a running fly-to: smootherstep between the
        camera the scene rests in and the one that lands the hit on the
        viewport centre (scale linear, the hit's screen position straight)."""
        _t0, dur, (wx, wy), (s0, ox0, oy0), s_end = fly
        x = min(1.0, max(0.0, (time.monotonic() - fly[0]) / dur))
        e = x * x * x * (x * (x * 6.0 - 15.0) + 10.0)
        ss = s0 + (s_end - s0) * e
        px0, py0 = ox0 + wx * s0, oy0 + wy * s0
        sx = px0 + (self.width() / 2.0 - px0) * e
        sy = py0 + (self.height() / 2.0 - py0) * e
        return ss, sx - wx * ss, sy - wy * ss

    # -- painting: the field line and the hit list over the clouds ----------------

    def _paint_search(self, qp: QPainter) -> None:
        """The overlay: one field line top centre (Spleen 16, blinking cursor) and
        the hits as plain text over the scene - dim at rest, full and hot for the
        selected row.  No box, no window: the clouds keep moving behind it."""
        if not self.search_open:
            self.search_rects = []
            self.search_field_rect = None
            return
        font = self.font
        scale = self._sc_font
        height, ascent, cw = self._metrics(font)
        t = self._now()
        w = self.width()
        prefix = "search:  "
        text = self.search_text
        # One whole-pixel grid: the field is as wide as its line, no wider.
        shown = self._elide(font, text, max(w - 2 * self.MARGIN - 3 * cw * scale, 40) / scale) \
            if text else ""
        line_w = (len(prefix) + len(shown) + 1) * cw * scale
        x = self._sn(max((w - line_w) / 2.0, self.MARGIN))
        top = 10.0
        base = top + ascent * scale
        field_w = line_w + cw * scale
        self.search_field_rect = QRectF(x, top - 2.0, line_w + cw * scale, height * scale + 4.0)
        qp.setFont(font)
        qp.setPen(theme.color("text_dim"))
        self._text(qp, QPointF(x, base), prefix)
        if shown:
            qp.setPen(theme.color("text_bright"))
            self._text(qp, QPointF(x + len(prefix) * cw * scale, base), shown)
        # The cursor blinks twice a second after the last keystroke.
        if int(t * 2.0) % 2 == 0:
            cursor = x + len(prefix) * cw * scale + len(shown) * cw * scale
            qp.setPen(Qt.NoPen)
            qp.setBrush(theme.color("hot"))
            qp.drawRect(QRectF(self._sn(cursor), top, cw * scale, height * scale))
        # The hit list under the field, left-aligned with it: at most 30 rows,
        # size descending, one dim line for the overflow.  The list must not
        # run into the footer of the view.
        rows = self.search_rows[:self.SEARCH_LIMIT_ROWS]
        row_h = height * scale + 4.0
        row_top = top + height * scale + 8.0
        room = (self.height() - self.FOOT - 8.0) - row_top
        n_rows = max(0, min(len(rows), int(room // row_h)))
        x0 = x
        w_row = min(field_w + 3 * cw * scale, w - self.MARGIN - x0)
        rects: list[tuple[QRectF, int]] = []
        for i in range(n_rows):
            hit = rows[i]
            name = hit.name + "/" if hit.is_dir else hit.name
            sel = i == self.search_sel
            old = qp.opacity()
            qp.setOpacity(1.0 if sel else self.REST_ALPHA / 255.0)
            yb = row_top + i * row_h + ascent * scale
            qp.setPen(theme.color("hot") if sel else theme.color("text_bright"))
            self._text(qp, QPointF(x0, yb), self._elide(font, name, w_row * 0.45 / scale))
            rest = f"  {hit.path.rsplit('/', 1)[0] if hit.path else ''}  {human(hit.size)}"
            qp.setPen(theme.color("text_dim"))
            self._text(qp, QPointF(x0 + self._name_w(font, name, w_row * 0.45), yb),
                       self._elide(font, rest, w_row * 0.55 / scale))
            qp.setOpacity(old)
            rects.append((QRectF(x0, row_top + i * row_h, w_row, row_h), i))
        if self.search_total > n_rows:
            qp.setOpacity(self.REST_ALPHA / 255.0)
            qp.setPen(theme.color("text_dim"))
            self._text(qp, QPointF(x0, row_top + n_rows * row_h + ascent * scale),
                       f"+{self.search_total - n_rows} more · refine")
            qp.setOpacity(1.0)
        self.search_rects = rects

    def _name_w(self, font: QFont, name: str, width: float) -> float:
        """How far the (elided) name line of one row reaches, for the rest's x."""
        shown = self._elide(font, name, width / self._metrics(font)[2])
        return len(shown) * self._metrics(font)[2] * self._sc_font
