"""Folder clouds: the main view of DupliTree.

Every subfolder of the current folder is a cloud whose area is true to scale
(bytes). Inside, its largest files are circles, also true to scale; all smaller
files form one dotted "dust" circle with their total size. Duplicate candidates
(same size, >= 1 MB, names may differ) among the shown files are joined by
slowly wobbling plasma strands; hard links of one file count as a single copy.

Keys:  click a cloud = zoom in, right click / Backspace = zoom out (stops at the
       opened root), mouse back/forward
       or Alt+Left/Right = history, click the breadcrumb = jump, W = motion on/off,
       Ctrl+F / / or the first typed letter = instant search (Up/Down, Enter, Esc),
       click a duplicate link = its action menu (the camera never moves),
       "Delete…" in the right-click menu = move a file or folder to the Duplitree bin
       on its volume (the settings can send it to the OS trash instead),
       Ctrl+Z = undo the last removal,
       F1 / ? = shortcut overlay, F11 = fullscreen, Esc = zoom out. The three-dot
       menu in the top-right corner offers "Open folder…", "Home", "Settings…" and
       "Exit"; the Home key goes back to the start screen, Ctrl+Q quits.
"""
from __future__ import annotations

import logging
import os
import queue
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QSurfaceFormat
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox, QWidget

from duplitree.snapshot import _volume_root, ro_uri
from duplitree.ui import gpu, shortcuts, theme
from duplitree.ui.cloud_dupes import CloudDupes, _under_abs
from duplitree.ui.cloud_input import CloudInput
from duplitree.ui.cloud_search import CloudSearch
from duplitree.ui.cloud_labels import CloudLabels
from duplitree.ui.cloud_loader import (
    Cloud, FolderScene, Loader,
    folder_label, folder_tint, human,
)
from duplitree.ui.cloud_motion import CloudMotion
from duplitree.ui.cloud_paint import CloudPaint
from duplitree.ui.cloud_startup import CloudStartup
from duplitree.ui.style import font as spleen  # the app's terminal font

# SettingsDialog updates these values at runtime.
MAX_CLOUDS = 250         # more subfolders than this are merged into one "more" cloud
FILE_BUDGET = 1600       # shown file circles per level, split by cloud size
MIN_DUPE = 1 << 20       # duplicate candidates start at 1 MB
DENSITY = 0.75           # all folder membranes: area = size / DENSITY (same for every folder)
MAX_DELIVERIES_PER_TICK = 2   # stream clouds progressively so _tick never stalls the UI
MAX_EMPTY_DELIVERIES_PER_TICK = 32   # label-only satellite bubbles (k=0, no dots) drain fast

_cells_log = logging.getLogger("duplitree.ui.app.cells")
_log = logging.getLogger("duplitree.ui.clouds")


class _CloudView(CloudStartup, CloudInput, CloudMotion, CloudDupes, CloudSearch, CloudLabels, CloudPaint):
    # Display feature toggles at class level = the code defaults, so a view that
    # never ran __init__ (bare test doubles) behaves like a fresh start; __init__
    # replaces them with the values from the settings store.
    show_dupes = True
    show_type_bar = True
    show_subfolders = True
    show_tooltips = True
    display_quality = "high"
    # The scene look: "colour" (the default, byte-identical to every frame
    # before mono existed) or "mono" (black and white, category dot densities).
    look = "colour"
    # The header/footer rows switch to the new folder's text on every install;
    # they cross-fade in over HUD_FADE_S instead of popping (CloudPaint multiplies
    # their opacity by _hud_fade, and the tick keeps frames alive for the window).
    HUD_FADE_S = 0.3

    def _bind_db(self, db: str, root_label: str | None = None) -> None:
        """Point the view's read-only connection and its loader thread at ``db``."""
        self.con = sqlite3.connect(ro_uri(db), uri=True)
        if root_label is None:
            meta = dict(self.con.execute("SELECT key, value FROM meta").fetchall())
            root_label = meta.get("root", db)
        self.root_label = root_label
        self.root_dir = self.root_label
        self.results: queue.Queue = queue.Queue()
        self.loader = Loader(db, self.results, unwrap_subfolders=shortcuts.unwrap_subfolders())
        # The scene look is a setting the loader's row builds read per job: hand
        # it over before the worker starts, so the first scene is already built
        # with the active look (preserving an instance look set before __init__).
        self.loader.look = self.look if "look" in self.__dict__ else shortcuts.look()
        self.loader.start()

    def __init__(self, db: str | None = None, prepared: tuple[str, FolderScene] | None = None, parent=None):
        self.load_marks: dict[str, float] = {}    # perf_counter stamps of the first-scene path
        super().__init__(parent)
        self.load_marks["init_start"] = time.perf_counter()
        theme.load()      # the user's theme.json if any; a broken file falls back to the defaults
        self.load_marks["theme_done"] = time.perf_counter()
        self._startup_init()
        self.gpu: gpu.CircleRenderer | None = None      # None: QPainter fallback (no OpenGL 3.3)
        self.gpu_static: dict[int, tuple] = {}    # cloud index -> (dots, rows, x, y, row -> dot)
        self.gpu_slot_dots: dict[tuple, object] = {}   # slot key -> dots object its rows were uploaded from
        self.gpu_hot: set[int] = set()            # clouds whose rows changed last frame
        self.label_order: dict[tuple, tuple] = {}
        self.hover_group: tuple | None = None     # (cloud, group or -1): the only place with file names
        self.metrics_cache: dict[int, tuple] = {}
        self.elide_cache: dict[tuple, str] = {}
        self.rgb_cache: dict[tuple, tuple] = {}
        self.setWindowTitle("DupliTree")
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.con: sqlite3.Connection | None = None
        self.loader: Loader | None = None
        self.results: queue.Queue = queue.Queue()
        self.root_label = ""
        self.root_dir = ""
        self.folder_id = None
        self.folder_name = ""
        self.folder_path = ""
        self.parent_id = None
        self.total = self.total_files = self.total_folders = 0
        if db is not None:
            self._bind_db(db, prepared[0] if prepared else None)
        self._search_init(db)
        self.load_marks["db_open"] = time.perf_counter()
        self.clouds: list[Cloud] = []
        self.links: list[tuple[int, int, int, int, int]] = []
        self.dupe_groups = 0
        self.dupe_waste = 0
        # Quick fingerprints (first, middle, last MB) split same-size files that differ,
        # whatever their names.
        self.prints: dict[str, bytes] = {}
        self.print_seen: set[str] = set()
        # File identity (st_dev, st_ino) of the fingerprinted candidates: hard links
        # share one identity and must count as a single copy.  Filled on demand by
        # _file_identity, never in the scanner.
        self.ident: dict[str, tuple] = {}
        self.print_q: queue.PriorityQueue = queue.PriorityQueue()
        self.prints_new = False
        # The fingerprint worker holds this view for its whole life; closeEvent
        # joins it so the thread never outlives the C++ widget it references
        # (a leftover daemon GC'ing the wrapper off-main corrupts the heap).
        self._print_thread = threading.Thread(target=self._print_worker, daemon=True,
                                              name="DupliTree print")
        self._print_thread.start()
        self.motion = True
        # The display feature toggles (settings dialog "Features" group and the
        # view's own keys D / T): read once at start-up, then flipped live.
        self.show_dupes = shortcuts.show_dupes()
        self.show_type_bar = shortcuts.show_type_bar()
        self.show_subfolders = shortcuts.show_subfolders()
        self.show_tooltips = shortcuts.show_tooltips()
        self.display_quality = shortcuts.display_quality()
        # The scene look: the persisted setting at start-up.  A caller that set
        # ``look`` on the instance before __init__ (the frame recorder's probe)
        # keeps its own value.
        if "look" not in self.__dict__:
            self.look = shortcuts.look()
        # Removals (duplicate actions and the right-click "Delete…") go through the
        # plan executor (journal + undo); their runs are remembered for Ctrl+Z.
        # removed_dupes maps a file's relative path to what replaced it, so a redelivered
        # snapshot row can mark the dot gone again.
        self.removed_dupes: dict[str, str] = {}
        self.removal_undo: list[tuple[str, dict[str, tuple[str, str]]]] = []
        self._file_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="DupliTree files")
        self._file_job = None
        # The bin-size check runs on its own executor: a slow walk must
        # never delay a Ctrl+Z or a new deletion on the file executor
        # (the old slot-steal of the measure job made undo race the
        # toast).
        self._measure_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="DupliTree bin-size")
        self._measure_job = None
        # Background folder analysis and its per-path badges (cleared on folder change).
        self.analysis_badges: dict[str, set[str]] = {}
        self._analysis_folder_badges: dict[str, set[str]] = {}
        self._analysis_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="DupliTree analysis")
        self._analysis_job = None
        self._analysis_status: str = ""
        self.help_open = False           # F1 / ? : the shortcut overlay
        self.hover_menu = False          # the three-dot menu mark in the top-right corner is under the mouse
        # The first-start hint (shortcuts.HINT_TEXT): the settings store remembers it was
        # shown; the countdown only starts when the view is actually shown, so the
        # off-screen warm-up view of the start-up hand-off cannot spend it.
        self._hint_pending = not shortcuts.load_settings().get(shortcuts.HINT_KEY, False)
        self._hint_t0 = None
        self.t0 = time.monotonic()
        self.fade_t0 = self.t0
        self.hover_cloud = -1
        self.hover_dot: tuple[int, int] | None = None
        self.hover_bar: str | None = None      # the type-bar segment name under the pointer
        self.hover_link = -1
        # The bottom type bar: a click on a segment flies to the folder with the most
        # bytes of that type (in the current view, else the whole snapshot) and pulses
        # its files of the type; the snapshot lookup runs on this executor, the UI
        # thread only swaps in the result.
        self.type_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="DupliTree typebar")
        self.type_lookup: tuple | None = None   # (future, type key, ctrl, at): the in-flight lookup
        self.bar_pending = None                 # (type key, target folder id, armed): pulse once the scene is at rest
        self.bar_pulse = None                   # (start, duration, type key): the running type pulse
        self._bar_keep = False                  # the bar's own navigation keeps bar_pending across its install
        self.panel: dict | None = None      # pinned duplicate pair with its actions
        self.toast: tuple[str, float, QPointF] | None = None
        self.mouse: tuple[float, float] | None = None
        self._mouse_dirty = False
        self._hit_grids: dict[int, tuple] = {}
        self.tip_alpha = 0.0
        # (start, cloud index, +1 in / -1 out, transform inside or None, target folder, focus circle x, y, r)
        self.zoom: tuple | None = None
        # The one smooth retarget of an in-flight zoom-in, armed when its child
        # scene lands mid-flight: (u_retarget, goal_the_flight_used, goal_in_parent,
        # width, height) or None.  The goal glides between the two with a zero-slope
        # weight, so the camera velocity never kinks.
        self._zoom_target: tuple | None = None
        # Navigation destinations are built by the loader thread (SQL + pack off
        # the UI thread, F6): _scene_seq is the number of the latest scene
        # request, _scene_in the built scene ready to install, _pending_nav the
        # navigation that must finish once its scene lands.
        self._scene_seq = 0
        self._scene_in: FolderScene | None = None
        self._pending_nav: tuple | None = None
        # The loader worker exited terminally: navigate() rejects new navigations
        self._loader_dead = False
        # Picture of the folder we left, on top: (created, pixmap, its transform in today's world,
        # cloud index to wait for before it fades, MORPH_WAIT_FIRST for "the child scene's first
        # delivery is installed", or -1 for "no wait", fade start or None)
        self.morph: tuple | None = None
        # Membrane tint crossfade state (paint side, see CloudPaint._tint_blend):
        # paths painted while their tint was still None, and the paths whose tint
        # arrived with the onset time of their grey -> tint fade.  Cleared on install.
        self._tint_grey: set[str] = set()
        self._tint_onset: dict[str, float] = {}
        # Onset of the header/footer HUD fade (0.0 = no fade, fully in): set on
        # every folder install, read by the paint side and the tick keep-alive.
        self._hud_onset: float = 0.0
        # Type-bar ease state: the drawn share per segment (name -> (colour, share
        # 0..1)) and the last ease time.  The tick eases them toward the exact
        # _type_bar_parts() shares once per frame (CloudLabels._ease_type_bar);
        # a folder install clears them so the first bar draws at its exact shares.
        self._bar_shown: dict[str, tuple[QColor, float]] = {}
        self._bar_t: float = 0.0
        # Resting camera ease: (s, ox, oy, w, h, clouds_id, t_last, target) or None.
        # The tick advances it toward the current fit once per frame on rest frames;
        # any navigation drops it, so the first rest frame re-seeds at _fit_all().
        self._rest_cam: tuple | None = None
        self.scene_only = False            # paint without header and overlays (for the morph picture)
        # Hover highlight 0..1 per cloud ("c", ci) or file ("d", ci, di): eases in and out, never snaps.
        self.glow: dict[tuple, float] = {}
        self.glow_t = time.monotonic()
        self.back_stack: list[int] = []
        self.last_child: dict[int, int] = {}   # folder -> the child we were in last
        self.fwd_stack: list[int] = []
        self.crumbs: list[tuple[int, str]] = []
        self.crumb_rects: list[tuple[QRectF, int]] = []
        self.hover_crumb = -1
        self.layer: QImage | None = None
        # Spleen bitmap sizes, all drawn 1:1 and pixel-exact (see _text): 16 for
        # labels and the breadcrumb, 24 for the header count - two whole sizes,
        # no upscaled face in between (F10).
        self.font_small = spleen(16)
        self.font = spleen(16)
        self.font_bold = spleen(24)
        self.font_head = spleen(16)
        self.load_marks["fonts_done"] = time.perf_counter()
        self._sc_font = self.TEXT_SCALE.get(self.font.pixelSize(), 1)       # upscale factors, fixed for the view's life
        self._sc_small = self.TEXT_SCALE.get(self.font_small.pixelSize(), 1)
        self.glyph_cache: dict[tuple, QImage] = {}
        self.label_inks: dict[int, QColor] = {}       # folder label rgba -> ink (see _label_ink)
        self._dpr = 0                                 # device pixel ratio, 0 = not measured yet
        self.sprites: dict = {}
        self.speck_cache: dict = {}
        # Label blit positions (cloud and group labels), one entry each, rebuilt only
        # when the camera or any cloud/group moves enough to shift a blit pixel; idle
        # frames reuse them (see _cloud_label_part / _group_label_part).
        self.cloud_label_cache: dict[tuple, list] = {}
        self.group_label_cache: dict[tuple, list] = {}
        # Label stability (F10/F11): the elision width of every label is derived from
        # the scale the running navigation started from (see _label_s), so a label's
        # text does not re-write itself frame by frame; the per-label flags give the
        # file-label size gate and the cloud-label cull band hysteresis instead of
        # hard on/off toggles.
        self._file_label_on: dict[int, bool] = {}
        self._cloud_label_on: dict[int, tuple[bool, bool, bool]] = {}
        self._group_label_on: dict[int, bool] = {}
        self.focus: tuple[int, int] | None = None     # cell that swims to the middle of its cloud
        self.focus_anchor = (0.0, 0.0)
        self.sim: set[int] = set()                    # clouds whose cells are still moving
        self.press: dict[int, float] = {}
        self.sim_t = time.monotonic()
        self.sprite_bytes = 0
        self.sprite_family: dict[tuple, set[int]] = {}   # sizes drawn so far, per sprite family
        self.sprite_deadline = 0.0
        self.text_deadline = 0.0                          # per-frame budget for new text lines
        self._glyph_blank = QImage(1, 1, QImage.Format_ARGB32_Premultiplied)
        self._glyph_blank.fill(0)
        self.settle_frames = 0                            # SETTLE_FRAMES after a scene load
        self.scene_frame_ready = False
        self.startup_frozen = False
        self._text_hit_budget = False
        self._cells_t0: float | None = None
        self._cells_logged = False
        self._closed = False
        self.frame_times: list[float] = []
        self.paint_ms = 0.0
        if db is not None:
            self._open_root(prepared)
            self.settle_frames = self.SETTLE_FRAMES
        else:
            self.settle_frames = 0
        # Tick at the monitor's refresh rate: 16 ms on a 60 Hz panel, 8 ms on
        # panels of 120 Hz or more (the old 62 fps cap).  The previous formula
        # (1000 / max(hz, 120)) ticked at 8 ms / 125 Hz on every display below
        # 120 Hz, i.e. ~2 physics+paint cycles per displayed frame (F1).
        screen = QApplication.primaryScreen()
        hz = screen.refreshRate() if screen is not None else 60.0
        if hz <= 0:      # offscreen or unknown refresh rate: assume 60 Hz
            hz = 60.0
        self._frame_timer = QTimer(self, interval=max(1, int(1000 / min(hz, 120.0))),
                                   timerType=Qt.PreciseTimer, timeout=self._tick)
        self._frame_timer.start()
        self.load_marks["init_done"] = time.perf_counter()

    def _open_root(self, prepared):
        if prepared:
            self._install_folder(prepared[1])
        else:
            root = self.con.execute("SELECT id FROM entries WHERE path = ''").fetchone()
            self.open_folder(root[0])

    def showEvent(self, event) -> None:
        super().showEvent(event)
        # The first-start hint must not be spent by the live-scan window: it
        # arms only once the interactive view is fully attached.
        if (not self.startup_frozen and self.startup_phase is None
                and not getattr(self, "live_scan", False)):
            self._show_hint()

    def _show_hint(self) -> None:
        if self._hint_pending and self._hint_t0 is None:
            # The first real show arms the one-line hint and remembers it in the
            # settings store; the warm-up view is never shown, so it never spends it.
            self._hint_pending = False
            self._hint_t0 = time.monotonic()
            shortcuts.mark_hint_seen()
            self.update()

    def closeEvent(self, event) -> None:
        if hasattr(self, "_file_executor") and not self._closed:
            self._closed = True
            self._frame_timer.stop()
            self._file_executor.shutdown(wait=False)
            self._measure_executor.shutdown(wait=False)
            if getattr(self, "_analysis_job", None) is not None:
                self._analysis_job[1].set()
                self._analysis_job = None
            if hasattr(self, "_analysis_executor"):
                self._analysis_executor.shutdown(wait=False)
            self.type_executor.shutdown(wait=False)
            self._close_panel()
            if getattr(self, "search_worker", None) is not None:
                self.search_stop()
            if self.loader is not None:
                self.loader.stop()
            self.print_q.put((float("-inf"), None))
            self._print_thread.join(timeout=5.0)
            if self.con is not None:
                self.con.close()
        super().closeEvent(event)

    # -- startup-phase input guards (keep CloudInput untouched) ----------------

    def mouseMoveEvent(self, event) -> None:
        if self.startup_phase is not None:
            p = event.position()
            self.mouse = (p.x(), p.y())
            return
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        if self.startup_phase is not None:
            self.mouse = None
            return
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if self.startup_phase is not None:
            return
        if getattr(self, "live_scan", False) and event.button() == Qt.LeftButton:
            # During the live scan every cloud has no database id yet, so a
            # click cannot navigate: acknowledge it with a quiet toast.
            p = event.position()
            self.mouse = (p.x(), p.y())
            self._update_hover()
            if (not self.hover_menu and 0 <= self.hover_cloud < len(self.clouds)
                    and self.clouds[self.hover_cloud].id is None):
                self.toast = ("Scanning in progress — folder opens as soon as ready",
                              time.monotonic(), QPointF(p.x(), p.y()))
                self.update()
                return
        super().mousePressEvent(event)

    def wheelEvent(self, event) -> None:
        if self.startup_phase is not None:
            return
        super().wheelEvent(event)

    def keyPressEvent(self, event) -> None:
        if self.startup_phase is not None:
            action = shortcuts.action_for(event)
            if action in ("escape", "quit"):
                self.window().close()
            elif action == "fullscreen":
                win = self.window()
                win.showNormal() if win.isFullScreen() else win.showFullScreen()
            return
        if (not self.search_open
                and event.key() == Qt.Key.Key_O
                and (event.modifiers() & (Qt.KeyboardModifier.ControlModifier
                                          | Qt.KeyboardModifier.ShiftModifier
                                          | Qt.KeyboardModifier.AltModifier)) == Qt.KeyboardModifier.ControlModifier
                and self._on_open_folder is not None):
            # Ctrl+O: any folder the scanned tree does not show yet (the
            # start screen has its own "Folder..." tile).
            self._open_folder_picker()
            return
        super().keyPressEvent(event)

    def go_up(self) -> None:
        """Esc, Backspace/Up, right-click on empty space and wheel-out all
        leave through here: at the root of a scanned tree (parent_id is None,
        live scan included) nothing is above - the opened root is the top, and
        only the corner menu's "Home" entry (or the Home key) leaves to the
        start screen; otherwise the usual zoom-out."""
        if self.parent_id is None:
            return
        self.navigate(self.parent_id)

    def _return_home(self) -> None:
        """The corner menu's "Home" entry and the Home key: back to the start
        screen, whatever folder we are in.  The entry is hidden without the
        app's hook (a straight --db launch has none)."""
        if self._on_return_to_drives is None:
            return
        self._on_return_to_drives()

    def _open_folder_picker(self) -> None:
        """Open the directory chosen from the corner menu or with Ctrl+O."""
        chosen = QFileDialog.getExistingDirectory(self, "Open folder")
        if chosen and self._on_open_folder is not None:
            self._on_open_folder(chosen)

    def apply_theme(self, t: theme.Theme) -> None:
        """Make ``t`` the active theme and drop every cache that baked the old one in.

        ``theme.set`` clears the theme module's own QColor cache; the view drops
        the per-colour lookups, the glyph and sprite images painted with the old
        colours, and the GPU rows, then repaints.
        """
        theme.set(t)
        self.rgb_cache.clear()
        self.glyph_cache.clear()
        if hasattr(self, "_glyph_pix"):
            self._glyph_pix.clear()
        self.sprites.clear()
        self.sprite_family.clear()
        self.sprite_bytes = 0
        self.gpu_static.clear()
        if hasattr(self, "gpu_slot_dots"):
            self.gpu_slot_dots.clear()
        self.gpu_hot.clear()
        if self.gpu is not None:
            self.gpu._bg_key = None
        for c in self.clouds:
            c.tint = folder_tint(c.label_ext, c.label_purity)
            c.label_color = folder_label(c.label_ext if c.label_ext is not None else c.label_cat,
                                         c.label_purity, c.bytes, self.total)
            for g in c.groups:
                g.tint = folder_tint(g.label_ext, g.label_purity)
                g.label_color = folder_label(g.label_ext if g.label_ext is not None else g.label_cat,
                                             g.label_purity, g.bytes, c.bytes)
        self.update()

    def _apply_features(self, *, show_dupes: bool, show_type_bar: bool,
                        show_subfolders: bool, show_tooltips: bool,
                        unwrap_subfolders: bool,
                        display_quality: str,
                        look: str | None = None) -> None:
        """The "Features" rows of the settings window, applied live: the
        duplicate toggle rebuilds its links (off clears them and stops the
        fingerprinting, on starts it again), and a changed unwrap flag
        re-opens the current folder (the loader thread reads the flag per
        job).  ``look`` (the scene look, None: leave it alone) applies like a
        display-quality change - see :meth:`_set_look`."""
        if display_quality not in shortcuts.DISPLAY_QUALITIES:
            display_quality = shortcuts.DISPLAY_QUALITY_DEFAULT
        if look is not None:
            self._set_look(look)
        changed_dupes = bool(show_dupes) != self.show_dupes
        self.show_dupes = bool(show_dupes)
        self.show_type_bar = bool(show_type_bar)
        self.show_subfolders = bool(show_subfolders)
        self.show_tooltips = bool(show_tooltips)
        if not self.show_dupes:
            self.hover_link = -1              # the links are gone: the hover is stale
        if not self.show_subfolders:
            self.hover_group = None           # hidden subfolders stay non-interactive
        if not self.show_type_bar:
            self.hover_bar = None             # the bar is gone: its tooltip is stale
        if display_quality != self.display_quality:
            # The GPU row buffers and the painted speck points baked the old
            # quality in: drop them so the next frames rebuild (budgeted).
            self.gpu_static.clear()
            if hasattr(self, "gpu_slot_dots"):
                self.gpu_slot_dots.clear()
            self.speck_cache.clear()
        self.display_quality = display_quality
        if changed_dupes:
            self._rebuild_dupes()
        if self.loader is not None and self.loader.unwrap_subfolders != bool(unwrap_subfolders):
            self.loader.unwrap_subfolders = bool(unwrap_subfolders)
            if self.folder_id is not None:
                self.open_folder(self.folder_id)
        self.update()

    def _set_look(self, look: str) -> None:
        """The scene look ("colour" / "mono"), applied live: the loader reads it
        per job, and everything that baked the old look in - the GPU row
        buffers, the speck cache and the sprite caches - is dropped exactly
        like on a display-quality change.  No reload, no relayout."""
        if look not in shortcuts.LOOKS:
            look = shortcuts.LOOK_DEFAULT
        if look == self.look:
            return
        self.look = look
        if self.loader is not None:
            self.loader.look = look
        self.gpu_static.clear()
        if hasattr(self, "gpu_slot_dots"):
            self.gpu_slot_dots.clear()
        self.gpu_hot.clear()
        self.speck_cache.clear()
        self.sprites.clear()
        self.sprite_family.clear()
        self.sprite_bytes = 0
        self.update()

    # -- data -------------------------------------------------------------------

    def open_folder(self, folder_id: int, seed_from: Cloud | None = None, first_path: str | None = None) -> None:
        """Open the folder ``folder_id``: the loader thread reads its scene and
        lays it out off the UI thread (F6); the tick installs the handoff (and
        finishes the navigation that waited for it, if any)."""
        if "open_folder_start" not in self.load_marks:
            self.load_marks["open_folder_start"] = time.perf_counter()
        if self.loader is None or self._loader_dead:
            return      # embryonic view: the scene arrives with the snapshot attach
        self._request_scene(folder_id, seed_from=seed_from, first_path=first_path)

    def _request_scene(self, folder_id: int, seed_from: Cloud | None = None,
                       first_path: str | None = None) -> None:
        """Ask the loader thread to build the scene of ``folder_id`` (SQL + pack,
        off the UI thread, F6); the handoff arrives on ``scene_out`` and is taken
        on the next ticks by ``_take_scene_handoff``."""
        if self.loader is None or self._loader_dead:
            return
        self._scene_seq += 1
        view = self.size() if self.isVisible() else self.screen().availableGeometry().size()
        self.loader.request_scene(self._scene_seq, self.loader.gen, folder_id, self.root_label,
                                  seed_from, view.width(), view.height(), first_path)

    def _finish_pending_nav(self, scene: FolderScene) -> None:
        """Install ``scene`` and run the navigation that was waiting for it.

        When a different scene was built than the one the navigation awaited (a
        newer open superseded it), the delivered scene is installed plainly and
        the navigation is dropped, so the view rests on a consistent scene
        instead of waiting for a scene that will never come.
        """
        nav = self._pending_nav
        self._pending_nav = None
        kind = nav[0]
        if kind == "arrive":
            _, c, target, focus, cam0, pic = nav
            if scene.row[0] != target:
                self._install_folder(scene)
                self.zoom = None
                self._zoom_target = None
                return
            self._install_folder(scene)
            self._arrive_settle(c, target, focus, cam0, pic)
        else:      # "zoomout"
            _, target, pic, old_path, kids, view = nav
            if scene.row[0] != target:
                self._install_folder(scene, old_path)
                self.zoom = None
                self._zoom_target = None
                return
            self._install_folder(scene, old_path)
            self._zoomout_after(pic, old_path, kids, view)

    def _install_folder(self, scene: FolderScene, first_path: str | None = None) -> None:
        # A new scene voids the in-flight expectations of any other one.
        self._live_handover_ease.clear()
        self._scene_seq = 0
        self._scene_in = None
        self._pending_nav = None
        self.folder_id, self.folder_name, self.folder_path, self.parent_id, total, files, folders = scene.row
        folder_id = self.folder_id
        self.total, self.total_files, self.total_folders = total, files, folders
        self.crumbs = scene.crumbs
        clouds = self.clouds = scene.clouds
        self.links, self.dupe_groups, self.dupe_waste = [], 0, 0
        self.analysis_badges = {}
        self._analysis_folder_badges = {}
        self.hover_cloud, self.hover_dot, self.hover_link = -1, None, -1
        self.hover_bar = None
        self.focus, self.sim, self.press = None, set(), {}
        # A new scene: the search camera state belonged to the scene
        # that is leaving (the pending pick survives - it is what this very navigation
        # was for).
        self.search_fly = self.search_cam = self.search_pulse = None
        # A navigation started by a type-bar click keeps its pending pulse across the
        # install it triggers; any other install cancels the type-bar actions (the
        # user navigated away).
        if self._bar_keep:
            self._bar_keep = False
        else:
            self.type_lookup = None
            self.bar_pending = None
            self.bar_pulse = None
        self.search_rects = []
        self._close_panel()
        self.morph = None
        self._zoom_target = None
        self._rest_cam = None
        # A new scene brings new clouds: their tint fades are tracked from scratch.
        self._tint_grey.clear()
        self._tint_onset.clear()
        # The new folder's first type bar draws at its exact shares: no glide from
        # the previous folder's bar.  (Shares are fractions, so a resize needs
        # nothing here.)
        self._bar_shown = {}
        self._bar_t = 0.0
        # The header/footer rows switch to this folder's text in this tick: start
        # their cross-fade over HUD_FADE_S (CloudPaint._hud_fade) instead of
        # swapping the text in a single frame.
        self._hud_onset = time.monotonic()
        # The per-label visibility flags belong to the scene that is leaving (F11):
        # its clouds and dots are replaced by this one.
        self._file_label_on.clear()
        self._cloud_label_on.clear()
        self._group_label_on.clear()
        self._hit_grids.clear()
        self.glow.clear()
        self.loader.gen += 1
        self.loader.first = True
        self.loader.scene = clouds       # the worker settles grown scenes' homes (F3)
        self._cells_t0 = time.perf_counter()
        self._cells_logged = not clouds
        order = sorted(range(len(clouds)), key=lambda i: not (first_path and clouds[i].id is not None and (
            first_path == clouds[i].path or first_path.startswith(clouds[i].path + "/"))))
        # Crowded folders (many subfolders): satellite bubbles whose on-screen
        # radius is below 16 px cannot show readable file dots - request the
        # lightweight colour-only delivery (k=0) for them instead of a file
        # fetch, so 200+ bubbles color in within a few ticks.  The scale is the
        # scene's resting fit: this method also runs mid zoom-in (the handoff
        # installs before the zoom state is dropped), where the zoomed camera
        # would read the stale cloud index off the scene we just swapped in.
        if len(clouds) > 32 and self.width() > 0 and self.height() > 0:
            s = self._fit_all()[0]
            crowded = True
        else:
            s, crowded = 0.0, False
        for i in order:
            c = clouds[i]
            if crowded and c.kind == "dir" and c.r * s < 16.0:
                k = 0
            else:
                k = max(4, min(220, int(FILE_BUDGET * c.bytes / max(total, 1)) + 4))
            self.loader.jobs.put((self.loader.gen, i, c, k, total, folder_id))
        self.fade_t0 = time.monotonic()
        if self.parent_id is not None:
            self.last_child[self.parent_id] = folder_id
        if "open_folder_done" not in self.load_marks:
            self.load_marks["open_folder_done"] = time.perf_counter()

    def _take_scene_handoff(self) -> None:
        """Drain the loader's scene channel (``_tick`` and the tests).

        The destination scene (SQL + pack) was built on the loader thread (F6);
        here, on the UI thread, it is only installed.  A navigation that was
        waiting for it (``_pending_nav``) finishes now; a plain open installs it
        on the spot.  Handoffs from superseded requests are dropped in the
        same tick (the queue is FIFO, so every stale entry sits before the
        matching one); the drain stops at the first match.  A failure entry is
        an exception in the scene slot: it unwinds only the matching navigation
        (``_scene_failed``) and keeps the loader worker alive.
        """
        if self.loader is None or self._loader_dead:
            return
        while True:
            try:
                seq, scene = self.loader.scene_out.get_nowait()
            except queue.Empty:
                return
            if seq != self._scene_seq:
                continue
            self._scene_seq = 0
            if isinstance(scene, BaseException):
                self._scene_failed(scene)
                break
            self._nav_hist_saved = None
            self._scene_in = scene
            if self._pending_nav is not None:
                self._finish_pending_nav(scene)
            elif self.zoom is None:
                self._install_folder(scene)
            elif self.zoom is not None and self.zoom[2] > 0:
                self._retarget_zoom(scene)
            break
        # A navigation is in flight: it consumes the held scene at its end
        # (_arrive_in), so the camera never sees a mid-zoom scene swap
        # (its cloud index would go stale).

    def _scene_failed(self, exc: BaseException) -> None:
        """The loader thread failed to build a destination scene (a request
        error, not a worker death): unwind only the navigation that was
        waiting for it - the pending handoff plus the in-flight zoom it
        would have finished - and keep the loader working for the next
        request (the fatal channel, ``_loader_failed``, stays reserved for the
        worker exiting)."""
        _log.error("Scene build failed: %s", exc)
        self.toast = (f"scene load error: {exc}", time.monotonic(),
                      QPointF(self.width() / 2, self.HEAD))
        self._pending_nav = None
        self._scene_in = None
        self.zoom = None
        self._zoom_target = None
        self._bar_keep = False
        self.bar_pending = None
        saved = getattr(self, "_nav_hist_saved", None)
        if saved is not None:
            self.back_stack, self.fwd_stack = saved
            self._nav_hist_saved = None
        if self.loader is not None:
            self.loader.quiet.set()

    def _loader_failed(self, exc: BaseException) -> None:
        """The loader thread died (e.g. the snapshot became unreadable).

        Interactive: a recoverable message, the view keeps its current scene and
        the loader stops (no navigation can build scenes anymore).  Startup: the
        transition can never finish without the loader's cells, so take the same
        error exit a failed scan takes - never wait forever.
        """
        _log.error("Snapshot loader failed: %s", exc)
        self._loader_dead = True
        self.toast = (f"snapshot read error: {exc}", time.monotonic(),
                      QPointF(self.width() / 2, self.HEAD))
        self._scene_seq = 0
        self._scene_in = None
        self._pending_nav = None
        self.zoom = None
        self._zoom_target = None
        self._bar_keep = False
        self.bar_pending = None
        saved = getattr(self, "_nav_hist_saved", None)
        if saved is not None:
            self.back_stack, self.fwd_stack = saved
            self._nav_hist_saved = None
        self.loader.stop()
        if self.startup_phase is not None:
            app = QApplication.instance()
            if app is not None:
                app.exit(2)

    def _tick(self) -> None:
        if getattr(self, "startup_frozen", False):
            return
        self._poll_file_job()
        self._poll_measure_job()
        self._poll_analysis_job()
        changed = False
        heavy = empty = 0
        # A waiting landing picture must not jump when the first delivery grows
        # the scene bounds: remember the camera it still rests on (the gate
        # re-anchors the picture to it when the fade starts).
        cam0 = self._fit() if (self.morph is not None and self.morph[3] == self.MORPH_WAIT_FIRST) else None
        if self.loader is not None:
            # Dots-bearing deliveries stay capped at MAX_DELIVERIES_PER_TICK;
            # label-only satellite deliveries (k=0, no dots) are cheap, so they
            # drain up to MAX_EMPTY_DELIVERIES_PER_TICK per tick.
            while (heavy < MAX_DELIVERIES_PER_TICK
                   and empty < MAX_EMPTY_DELIVERIES_PER_TICK):
                try:
                    gen, idx, dots, hull, groups = self.results.get_nowait()
                except queue.Empty:
                    break
                if isinstance(dots, BaseException):
                    # The loader thread died: the deliveries it owes never come,
                    # so take the error instead of waiting for them (idx is -1,
                    # which is a valid negative index and must not be applied to
                    # self.clouds).
                    self._loader_failed(dots)
                    break
                rowdata = self.loader.take_rows(gen, idx, look=self.look)
                homes = self.loader.take_homes(gen, idx)
                if gen == self.loader.gen and 0 <= idx < len(self.clouds):
                    c = self.clouds[idx]
                    layout = self.loader.scene or self.clouds
                    source = layout[idx]
                    if c is not source:
                        # The live preview keeps its visible objects. The loader
                        # calculated the colours on their final-layout counterparts.
                        for attr in ("label_ext", "label_cat", "label_purity", "label_color",
                                     "tint", "tint_cat", "extension_bytes"):
                            setattr(c, attr, getattr(source, attr))
                    for d in dots:
                        if d.path in self.removed_dupes:
                            d.gone = self.removed_dupes[d.path]
                            rowdata = None
                    c.dots, c.groups, c.loaded, c.loaded_t = dots, groups, True, time.monotonic()
                    self._hit_grids.pop(idx, None)
                    # Keep prebuilt GPU rows even before initializeGL runs so the first
                    # paint never rebuilds dot_rows synchronously on the UI thread.
                    # The loader built them with every speck; thin them to the display
                    # quality here, the same way _cloud_rows does for on-demand builds
                    # (no dot_rows rebuild on this thread).
                    if rowdata is not None:
                        self.gpu_static[idx] = (dots, *self._filter_quality_rows(*rowdata))
                        self.gpu_hot.add(idx)
                    if dots:
                        grew = hull > source.pack
                        source.pack = max(source.pack, hull)
                        if c is not source or self._live_handover_ease:
                            source.r = max(source.r, hull)
                        if not self._live_handover_ease:
                            c.pack = source.pack
                            target_r = max(source.r if c is not source else getattr(c, "_target_r", c.r), hull)
                            if self.startup_phase is not None:
                                c.r = max(c.r, target_r)
                            elif target_r > c.r:
                                c._target_r = target_r
                        if grew and homes and len(homes) == len(self.clouds):
                            for o, dest, (hx, hy) in zip(self.clouds, layout, homes):
                                if o is not dest:
                                    dest.hx, dest.hy = hx, hy
                                    if self._live_handover_ease:
                                        continue
                                o.hx, o.hy = hx, hy
                    changed = True
                    if dots:
                        heavy += 1
                    else:
                        empty += 1
            # The destination scene the loader thread built (F6): install it, or
            # finish the navigation that was waiting for it.
            self._take_scene_handoff()
        if changed and not getattr(self, "_cells_logged", True) and all(c.loaded for c in self.clouds):
            self._cells_logged = True
            t0 = getattr(self, "_cells_t0", None)
            if t0 is not None:
                _cells_log.info("File cells loaded in %.2f s", time.perf_counter() - t0)
        if self.prints_new:
            self.prints_new = False
            changed = True
        if changed:
            self._rebuild_dupes()
        # The search worker's deliveries: newest query wins, older generations are dropped.
        while True:
            try:
                gen, term, rows, total = self.search_out.get_nowait()
            except queue.Empty:
                break
            self._search_delivery(gen, term, rows, total)
        if self.startup_phase is not None:
            now = time.monotonic()
            dt = now - self._startup_last_tick if self._startup_last_tick > 0 else 1.0 / 60.0
            self._startup_last_tick = now
            self.step_startup(dt)
            self.update()
            return
        if getattr(self, "live_scan", False):
            # The live-scan window: the loader and database are not bound yet,
            # so never fall through to the interactive tail (it dereferences
            # self.loader).  Only the live step and a repaint run here; the
            # repaint also fires on hover, progress and toast changes.
            now = time.monotonic()
            dt = now - self._startup_last_tick if self._startup_last_tick > 0 else 1.0 / 60.0
            self._startup_last_tick = now
            pointer_moved = self._mouse_dirty
            if pointer_moved:
                self._update_hover()
            moved = self._tick_live_scan(dt)
            glow_moving = self._ease_glow(now)
            status = self.startup_status_text()
            if (moved or pointer_moved or glow_moving
                    or status != self._live_status or self.toast is not None
                    or now - dt < self.fade_t0 + 0.35 or getattr(self, "_text_hit_budget", False)):
                self.update()
            self._live_status = status
            return
        if self.loader is None:
            # Released by leave_folder (start screen): the interactive tail
            # below dereferences self.loader.
            return
        if getattr(self, "_live_handover_pending", False):
            # The live-scan handover installed the final scene: the intro
            # closes on this same window once every bubble is filled (an
            # empty scene or a dead loader completes at once).  The matched
            # clouds' glide onto the final layout runs regardless - it must
            # not freeze if the cells arrive before the glide has finished.
            self._complete_live_handover()
        if self._step_live_handover():
            self.update()
        if self.zoom is not None and time.monotonic() - self.zoom[0] >= self.ZOOM_S:
            _, ci, direction, _, target, focus = self.zoom
            if direction > 0:
                if (self.folder_id != target or self._pending_nav is not None
                        or self._scene_in is not None):
                    if self._arrive_in(self.clouds[ci], target, focus):
                        self.zoom = None
                        self._zoom_target = None
                else:
                    self.zoom = None
                    self._zoom_target = None
            elif self._pending_nav is None:
                self.zoom = None
                self._zoom_target = None
        now = time.monotonic()
        if self.zoom is None:
            self.loader.quiet.set()
        else:
            self.loader.quiet.clear()
        # Resting camera: at rest, ease the camera toward the current
        # fit once per frame before any _fit() reader (hover, morph re-anchor,
        # group physics, search fly) runs - otherwise _fit()'s out-of-band
        # target check drops _rest_cam and snaps the camera in one frame.
        if self._at_rest_cam():
            rest_target = self._fit_all()
            rest_moving = self._rest_ease(rest_target, now) != rest_target
        else:
            self._rest_cam = None
            rest_moving = False
        if getattr(self, "_mouse_dirty", False):
            self._update_hover()
            changed = True
        glow_moving = self._ease_glow(now)
        if self.morph is not None:
            created, pic, tf, wait, fade = self.morph
            if fade is None:
                if wait == self.MORPH_WAIT_FIRST:
                    # The landing's picture stays fully opaque until the child
                    # scene's first delivery is installed - never fading over
                    # the empty child scene - and at the latest MORPH_WAIT_MAX_S
                    # after the flight has ended (safety cap for a lost delivery).
                    ready = (any(c.loaded for c in self.clouds)
                             or now - created >= self.MORPH_WAIT_MAX_S)
                    if ready and cam0 is not None:
                        # The delivery that released the picture grew the scene
                        # bounds, so the fit scale changed: re-anchor the picture
                        # to the camera it rested on, or the whole picture
                        # rescales in one frame (the old install pop).
                        s1, ox1, oy1 = self._fit()
                        r0 = cam0[0] / tf[0]
                        ax, ay = cam0[1] - tf[1] * r0, cam0[2] - tf[2] * r0
                        tf = (s1 / r0, (ox1 - ax) / r0, (oy1 - ay) / r0)
                else:
                    ready = (wait < 0 or wait >= len(self.clouds) or self.clouds[wait].loaded
                             or now - created > 1.5)
                if ready:
                    self.morph = (created, pic, tf, wait, now)      # what replaces it is there: let it go
            elif fade is not None and now - fade >= self.MORPH_S:
                self.morph = None
        phys_moving = self._physics()
        # The search camera: start the fly-to once the navigated scene is at rest, run
        # the two-pulse glow of the picked hit, and hand the landing camera to the
        # rest state (F13: the field, the fly and the pulse keep the frame alive).
        self._search_anim(now)
        # The type bar: the in-flight snapshot lookup, the pending pulse, and the
        # pulse itself keep the frame alive until they are done (F13).
        self._type_anim(now)
        # The drawn type-bar shares ease toward the current parts once per frame
        # (paint only reads _bar_shown, never advances it); while the ease still
        # moves, the frames below must stay alive.
        bar_easing = self._ease_type_bar(now)
        if not self._at_rest_cam():
            self._rest_cam = None
            rest_moving = False
        if (changed or glow_moving or phys_moving or self.motion or self._rows_pending()
                or self.zoom is not None or self.morph is not None
                or self.toast is not None or self.panel is not None
                or self._hint_t0 is not None or self.help_open or self.search_open
                or self.search_fly is not None or self.search_pulse is not None
                or self.type_lookup is not None or self.bar_pending is not None
                or self.bar_pulse is not None or self.hover_bar is not None
                or getattr(self, "_analysis_job", None) is not None
                or self.hover_cloud >= 0 or self.hover_link >= 0 or self.focus is not None
                or any(now - t < self.TINT_FADE_S for t in self._tint_onset.values())
                or now - self._hud_onset < self.HUD_FADE_S
                or bar_easing
                or rest_moving):
            self.update()

    # -- removals: the plan executor (journal + undo) and Ctrl+Z -------------------

    def _bin_root(self) -> str:
        """The Duplitree bin folder on the scanned folder's volume.

        A volume root (``D:\\``, ``C:/``, ``\\\\server\\share`` on
        Windows, ``/`` and ``/Volumes/<name>`` on macOS) has no parent
        folder on its volume, so its bin lives inside the root as the
        top-level ``.duplitree-bin`` folder: the scanners never list it
        (SKIP_DIRS) and the executor accepts exactly that folder as an
        in-tree bin.  Any other root keeps the out-of-tree bin next to
        it.
        """
        root = Path(self.root_dir)
        if _volume_root(self.root_dir) is not None:
            return str(root / ".duplitree-bin")
        return str(root.parent / ".duplitree-bin")

    def _start_file_job(self, work, finished) -> bool:
        if self._file_job is not None:
            return False
        self._file_job = (self._file_executor.submit(work), finished)
        return True

    def _poll_file_job(self) -> None:
        if self._file_job is None or not self._file_job[0].done():
            return
        future, finished = self._file_job
        self._file_job = None
        try:
            result = future.result()
        except Exception as exc:
            result = exc
        finished(result)

    def _poll_measure_job(self) -> None:
        if self._measure_job is None or not self._measure_job[0].done():
            return
        future, finished = self._measure_job
        self._measure_job = None
        try:
            result = future.result()
        except Exception:
            return
        finished(result)

    def _file_job_blocked(self, at: QPointF, verb: str) -> bool:
        """The two guards every file job shares: no snapshot behind the scene
        (the sizes are provisional and the job would touch real files the
        scanner is still reading) or the single file-job slot already taken."""
        if getattr(self, "live_scan", False) or getattr(self, "loader", None) is None:
            self.toast = (f"wait for scan to finish before {verb}", time.monotonic(), at)
            return True
        if self._file_job is not None:
            self.toast = ("a file job is already running", time.monotonic(), at)
            return True
        return False

    def _run_plan_op(self, op, kind: str, rel: str, gone_tag: str,
                     done_message: str, at: QPointF, after=None):
        """One plan operation through the plan executor (journal + undo):
        build the one-op plan, run it on the file-job slot and toast the
        outcome.  ``gone_tag`` marks the removed item in ``removed_dupes``,
        ``done_message`` the success toast, ``after`` an extra action on
        success (the bin size check after a delete)."""
        from duplitree.execute import execute
        from duplitree.plan import Plan

        verb = "delete" if op.kind == "remove" else op.kind
        plan = Plan()
        plan.add(op)
        root = self.root_dir
        bin_root = self._bin_root()

        def finish(result):
            if isinstance(result, Exception):
                message = f"{verb} failed: {result}"
            elif op.id in result.done:
                self.removal_undo.append((result.journal_path, {op.id: (rel, kind)}))
                if kind == "folder":
                    # The item left its old place on disk: reload the scene it was shown in.
                    self.open_folder(self.folder_id)
                else:
                    self.removed_dupes[rel] = gone_tag
                    self._refresh_removed_dots({rel})
                message = done_message
                if result.skipped:
                    message += f" · skipped: {result.skipped[0][1]}"
                if after is not None:
                    after()
            else:
                message = f"{verb} skipped: {result.skipped[0][1] if result.skipped else 'nothing to do'}"
            # every outcome (error included) reaches the user as a toast
            self.toast = (message, time.monotonic(), at)
            self.update()

        return self._start_file_job(lambda: execute(root, plan, bin_root=bin_root,
                                                     dry_run=False), finish)

    def _start_delete(self, kind: str, rel_path: str, size: int, n_items: int,
                      at: QPointF) -> None:
        """Right-click "Delete…": after the size confirmation the item (a file or
        a whole folder) is moved, never hard-deleted.  With the Duplitree bin
        on (the default) one plan executor run moves it into the bin on its
        volume (journal + undo; Ctrl+Z undoes the run) and the bin size is
        then checked on a background thread for the warning toast; with it
        off the item goes to the OS trash (Recycle Bin / Trash), restorable
        there (the Duplitree-level undo of such a removal is given up)."""
        if self._file_job_blocked(at, "deleting"):
            return
        use_bin = shortcuts.bin_use()
        volume = os.path.splitdrive(self._bin_root())[0] or "/"
        if use_bin:
            text = (f"Moves {n_items} item{'s' if n_items != 1 else ''} ({human(size)}) to the "
                    f"Duplitree bin on {volume}. You can undo this.")
        else:
            from duplitree.trash import trash_name
            text = (f"Moves {n_items} item{'s' if n_items != 1 else ''} ({human(size)}) to the "
                    f"{trash_name()} on {volume}. Restore them from the {trash_name()}.")
        if QMessageBox.question(self, "Delete…", text,
                                QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
            return
        from duplitree.execute import ExecResult
        from duplitree.plan import Operation

        op = Operation("remove", rel_path, stage="manual", source="user", status="accepted")
        root = self.root_dir

        if use_bin:
            return self._run_plan_op(
                op, kind, rel_path, "bin", "moved to the Duplitree bin · Ctrl+Z undoes",
                at, after=lambda: self._check_bin_size(at))

        path = os.path.join(root, *rel_path.split("/"))  # plain path for the Recycle Bin shell API

        def trash_work():
            from duplitree import trash
            from duplitree.execute.migration import _is_redirect
            from duplitree.execute.paths import _invalid_rel_path
            result = ExecResult(journal_path=path)
            # Re-checked on the worker thread right before the move:
            # the plan path must still be well-formed, the scan root must
            # still be a plain folder (a root replaced by a link or
            # junction would resolve the target and the root into the
            # same external tree and any containment check would pass),
            # and the folder the path resolves into must still sit
            # inside the root - a subfolder renamed into a link or
            # junction would send the trash outside the scanned tree.
            # The containment keeps a volume-root scan working: a
            # volume root such as ``C:\\`` accepts its children.
            reason = _invalid_rel_path(rel_path)
            if reason is not None:
                result.skipped.append((op.id, reason))
                return result
            if _is_redirect(root):
                result.skipped.append(
                    (op.id, "the scan folder is a link or junction"))
                return result
            root_real = os.path.realpath(root)
            if not _under_abs(os.path.realpath(os.path.dirname(path)),
                              root_real):
                result.skipped.append(
                    (op.id, "the path no longer resolves inside the scan folder"))
                return result
            try:
                trash.send_to_trash([path])
            except trash.TrashError as exc:
                result.skipped.append((op.id, str(exc)))
                return result
            result.done.append(op.id)
            return result

        def finish(result):
            if isinstance(result, Exception):
                message = f"delete failed: {result}"
            elif op.id in result.done:
                if kind == "folder":
                    # The folder is gone from disk: reload the scene it was shown in.
                    self.open_folder(self.folder_id)
                else:
                    self.removed_dupes[rel_path] = "trash"
                    self._refresh_removed_dots({rel_path})
                from duplitree.trash import trash_name
                message = f"moved to the {trash_name()} · restore it from there"
            else:
                message = "delete skipped: %s" % (result.skipped[0][1] if result.skipped else "nothing to do")
            self.toast = (message, time.monotonic(), at)
            self.update()

        self._start_file_job(trash_work, finish)

    def _start_move(self, kind: str, rel_path: str, size: int,
                    at: QPointF) -> None:
        """Right-click "Move to folder …": the item moves into a folder the
        picker chose inside the scan root.  Like "Delete…" this is one plan
        operation through the plan executor (a ``move`` with journal + undo;
        Ctrl+Z undoes the run), never a direct file move."""
        if self._file_job_blocked(at, "moving"):
            return
        root = self.root_dir
        name = rel_path.rsplit("/", 1)[-1]
        root_name = os.path.basename(root.rstrip("\\/")) or root
        target = QFileDialog.getExistingDirectory(self, "Move to folder", root)
        if not target:
            return      # the picker was cancelled: nothing happens
        # Plan paths are root-relative: the target must lie inside the scan
        # root (the containment the executor enforces, checked here so the
        # refusal becomes an immediate toast).
        if not _under_abs(os.path.realpath(target), os.path.realpath(root)):
            self.toast = (f"target must be inside {root_name}", time.monotonic(), at)
            return
        from duplitree.execute.paths import abs_path, rel_to_root, target_taken
        src_abs = abs_path(root, rel_path)
        # A folder may not move into itself or its own subtree, and no item
        # may target its current parent: the move would go nowhere.
        if (kind == "folder"
                and _under_abs(os.path.realpath(target), os.path.realpath(src_abs))):
            self.toast = ("already in that folder", time.monotonic(), at)
            return
        parent_abs = os.path.realpath(os.path.dirname(src_abs))
        if os.path.normcase(os.path.realpath(target)) == os.path.normcase(parent_abs):
            self.toast = ("already in that folder", time.monotonic(), at)
            return
        target_rel = rel_to_root(target, root)
        if target_rel == ".":
            target_rel = ""      # the scan root itself
        dst_rel = f"{target_rel}/{name}" if target_rel else name
        if target_taken(os.path.join(target, name)):
            self.toast = (f"{name} already exists there", time.monotonic(), at)
            return
        where = target_rel or root_name
        text = f"Moves {name} ({human(size)}) to {where}. You can undo this."
        if QMessageBox.question(self, "Move to folder …", text,
                                QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
            return
        from duplitree.plan import Operation

        op = Operation("move", rel_path, dst=dst_rel, stage="manual", source="user", status="accepted")
        return self._run_plan_op(
            op, kind, rel_path, "moved", f"moved to {where} · Ctrl+Z undoes", at)

    def _check_bin_size(self, at: QPointF) -> None:
        """After a bin removal: the bin size on a background thread (the UI
        never waits for the walk); above the warning size - the setting in
        GB and 10 % of the volume, whichever is lower (either limit
        triggers) - a longer clickable toast offers the bin view (a left
        click on it opens the dialog)."""
        volume = os.path.splitdrive(self._bin_root())[0] or "/"
        bin_root = self._bin_root()

        def measure():
            from duplitree.execute.binview import bin_total_size, volume_totals
            warn = shortcuts.bin_warn_gb() * (1 << 30)
            totals = volume_totals(bin_root)
            if totals is not None and totals[0] > 0:
                warn = min(warn, int(totals[0] * 0.10))
            return bin_total_size(bin_root), warn

        def finish(outcome):
            if isinstance(outcome, Exception):
                # the walk failed (e.g. the bin folder vanished): no
                # warning, and the timer tick must not crash on it
                return
            size, warn = outcome
            if size > warn:
                self.toast = (f"Duplitree bin on {volume} holds {human(size)}. Open bin…",
                              time.monotonic(), at, 8.0, "open_bin")
            self.update()

        # on the dedicated measure executor: the walk (which can be
        # slow on a big bin) never delays a Ctrl+Z or a new deletion
        if self._measure_job is not None:
            return
        self._measure_job = (self._measure_executor.submit(measure), finish)

    def _open_bin_view(self) -> None:
        """The "Open Duplitree bin…" action (the clickable size-warning
        toast and the settings dialog): the bin view of the scanned
        folder's bin."""
        from duplitree.ui.bin_dialog import BinDialog
        bin_root = None if not self.root_dir else self._bin_root()
        BinDialog(bin_root=bin_root, parent=self).exec()

    def _undo_last_removal(self) -> None:
        """Reverse the latest journal, retaining failures so Ctrl+Z can retry."""
        if not self.removal_undo or self._file_job is not None:
            return
        journal, operations = self.removal_undo[-1]
        at = QPointF(*self.mouse) if self.mouse is not None else QPointF(self.width() / 2, self.HEAD)
        from duplitree.execute import undo

        def finish(result):
            if isinstance(result, Exception):
                self.toast = (f"undo failed: {result}", time.monotonic(), at)
                self.update()
                return
            skipped = {i for i, _ in result.skipped}
            restored_folders = set()
            restored_files = set()
            for i in set(result.done) & operations.keys() - skipped:
                rel, kind = operations.pop(i)
                if kind == "folder":
                    restored_folders.add(rel)
                else:
                    restored_files.add(rel)
                    self.removed_dupes.pop(rel, None)
            if not operations:
                self.removal_undo.pop()
            if restored_folders:
                self.open_folder(self.folder_id)
            if restored_files:
                self._refresh_removed_dots(restored_files)
            message = f"restored {len(restored_folders) + len(restored_files)} item(s)"
            if result.skipped:
                message += f" · undo skipped: {result.skipped[0][1]}"
            self.toast = (message, time.monotonic(), at)
            self.update()

        self._start_file_job(lambda: undo(journal), finish)

    # -- folder analysis, review dialog & proposal execution ------------------

    def _default_at(self) -> QPointF:
        if self.mouse is not None:
            return QPointF(*self.mouse)
        return QPointF(self.width() / 2, self.HEAD + 40)

    def _analysis_toast_pos(self) -> QPointF:
        return QPointF(float(self.MARGIN), max(float(self.HEAD + 40), float(self.height() - self.FOOT - 8)))

    def _make_proposal_dialog(self, title: str, ops, *, op_sizes=None, dupes=None,
                              notes=(), folder_info=None):
        from duplitree.ui.proposal_dialog import ProposalDialog
        db_path = self.loader.db if self.loader is not None else None
        return ProposalDialog(
            title, ops, db_path=db_path, op_sizes=op_sizes,
            dupes=dupes, notes=notes, folder_info=folder_info, parent=self,
        )

    def _start_analysis(self, rel_path: str | None = None,
                        at: QPointF | None = None) -> None:
        """Run :func:`duplitree.analysis.run_analysis` and :mod:`duplitree.stats`
        in a worker thread; show live toast progress (cancellable by click or Esc)."""
        at = at if at is not None else self._default_at()
        if (getattr(self, "live_scan", False)
                or getattr(self, "loader", None) is None):
            self.toast = ("wait for scan to finish before analysing", time.monotonic(), at)
            self.update()
            return
        if getattr(self, "_analysis_job", None) is not None:
            self.toast = ("analysis is already running", time.monotonic(), at)
            self.update()
            return
        scope_rel = self.folder_path if rel_path is None else rel_path
        db_path = self.loader.db
        stop_event = threading.Event()
        self._analysis_status = "Analysing: starting … · click or Esc to cancel"
        self.toast = (self._analysis_status, time.monotonic(),
                      self._analysis_toast_pos(), 60.0, "cancel_analysis")

        def on_progress(stage: str, done: int, total: int) -> None:
            if stop_event.is_set():
                return
            if total > 1:
                self._analysis_status = (
                    f"Analysing: {stage} ({done}/{total}) … · click or Esc to cancel"
                )
            else:
                self._analysis_status = (
                    f"Analysing: {stage} … · click or Esc to cancel"
                )

        def work():
            from duplitree import analysis, stats
            from duplitree.snapshot import Snapshot

            snap = Snapshot(db_path)
            try:
                result = analysis.run_analysis(
                    snap,
                    progress=on_progress,
                    stop=stop_event.is_set,
                )
                if result.cancelled or stop_event.is_set():
                    return {"cancelled": True}
                sets = result.proposal_sets()
                ops = [op for ps in sets for op in ps.ops]
                badge_map = analysis.badges(result)
                folder_badges: dict[str, set[str]] = {}
                for path, marks in badge_map.items():
                    while path:
                        folder_badges.setdefault(path, set()).update(marks)
                        path = path.rpartition("/")[0]
                dupes = result.results.get("dupes")
                op_sizes: dict[str, int] = {}
                for op in ops:
                    if op.kind == "remove":
                        entry = snap.by_path(op.src)
                        if entry is not None:
                            op_sizes[op.src] = entry.size
                folder_info = {
                    "path": scope_rel,
                    "folder_table": stats.folder_table(snap, scope_rel),
                    "age_histogram": stats.age_histogram(snap, scope_rel),
                    "top_files": stats.top_files(snap, scope_rel, n=100, by="size"),
                }
                return {
                    "cancelled": False,
                    "ops": ops,
                    "badges": badge_map,
                    "folder_badges": folder_badges,
                    "dupes": dupes,
                    "op_sizes": op_sizes,
                    "failures": dict(result.failures),
                    "folder_info": folder_info,
                }
            finally:
                snap.close()

        self._analysis_job = (
            self._analysis_executor.submit(work), stop_event, scope_rel, at, self.loader, self.folder_id,
        )
        self.update()

    def _cancel_analysis(self) -> None:
        job = getattr(self, "_analysis_job", None)
        if job is None:
            return
        job[1].set()
        self._analysis_status = "Cancelling analysis …"
        self.toast = (self._analysis_status, time.monotonic(),
                      self._analysis_toast_pos(), 60.0, "cancel_analysis")
        self.update()

    def _poll_analysis_job(self) -> None:
        job = getattr(self, "_analysis_job", None)
        if job is None:
            return
        future, stop_event, scope_rel, at, loader, folder_id = job
        if self.loader is not loader or self.folder_id != folder_id or self.live_scan:
            stop_event.set()
        if not future.done():
            if self._analysis_status:
                self.toast = (self._analysis_status, time.monotonic(),
                              self._analysis_toast_pos(), 60.0, "cancel_analysis")
            return
        self._analysis_job = None
        self._analysis_status = ""
        if self.toast is not None and len(self.toast) == 5 and self.toast[4] == "cancel_analysis":
            self.toast = None
        try:
            outcome = future.result()
        except Exception as exc:
            self.toast = (f"analysis failed: {exc}", time.monotonic(), at)
            self.update()
            return
        if stop_event.is_set() or outcome.get("cancelled"):
            self.toast = ("analysis cancelled", time.monotonic(), at)
            self.update()
            return
        self.analysis_badges = outcome["badges"]
        self._analysis_folder_badges = outcome["folder_badges"]
        self.update()
        notes = [f"{stage}: {err}" for stage, err in (outcome.get("failures") or {}).items()]
        title = "Snapshot analysis"
        self._show_proposal_review(
            title,
            list(outcome.get("ops") or ()),
            op_sizes=outcome.get("op_sizes"),
            dupes=outcome.get("dupes"),
            notes=notes,
            folder_info=outcome.get("folder_info"),
            at=at,
        )

    def _show_proposal_review(self, title: str, ops, *, op_sizes=None,
                              dupes=None, notes=(), folder_info=None,
                              at: QPointF | None = None) -> None:
        loader = self.loader
        dialog = self._make_proposal_dialog(
            title, ops, op_sizes=op_sizes, dupes=dupes,
            notes=notes, folder_info=folder_info,
        )
        if dialog.exec() == dialog.DialogCode.Accepted and dialog.applied and self.loader is loader:
            chosen = dialog.selected_ops()
            if chosen:
                self._apply_proposal_ops(chosen, dupes=dupes, at=at)
        dialog.deleteLater()

    def _apply_proposal_ops(self, ops, *, dupes=None,
                            at: QPointF | None = None) -> bool:
        """Execute user-confirmed proposal operations through the cloud view's
        single bin executor (journaled, byte-verified for dupes, undoable)."""
        at = at if at is not None else self._default_at()
        if not ops:
            return False
        if self._file_job_blocked(at, "applying"):
            self.update()
            return False

        import dataclasses
        from duplitree.execute import execute
        from duplitree.plan import Plan

        root = self.root_dir
        bin_root = self._bin_root()

        def work():
            plan = Plan()
            plan.add_many([dataclasses.replace(op, status="accepted") for op in ops])
            removed_set = {op.src for op in ops if op.kind == "remove"}
            group_keeper = {}
            for group in getattr(dupes, "groups", dupes) or ():
                keeper = next((p for p in group.paths if p not in removed_set), None)
                if keeper is not None:
                    group_keeper.update((p, keeper) for p in group.paths if p in removed_set)
            verify_dupes = {}
            for op in ops:
                if op.kind == "remove" and op.stage == "dupes":
                    keeper = group_keeper.get(op.src)
                    if keeper is None and op.reason.startswith("Duplicate of "):
                        keeper = op.reason.removeprefix("Duplicate of ")
                    if keeper and keeper not in removed_set:
                        verify_dupes[op.id] = keeper
            empty_folders = {op.id for op in ops if op.kind == "remove" and op.stage == "hygiene"}
            file_removes = {
                op.id for op in ops
                if op.kind == "remove"
                and not os.path.isdir(os.path.join(root, *op.src.split("/")))
            }
            res = execute(
                root, plan, bin_root=bin_root, dry_run=False,
                verify_dupes=verify_dupes or None,
                empty_folders=empty_folders or None,
            )
            return res, file_removes

        def finish(outcome):
            if isinstance(outcome, Exception):
                self.toast = (f"apply failed: {outcome}", time.monotonic(), at)
                self.update()
                return
            result, file_removes = outcome
            done_set = set(result.done)
            if done_set:
                undo_ops: dict[str, tuple[str, str]] = {}
                removed_files: set[str] = set()
                needs_reload = False
                for op in ops:
                    if op.id not in done_set:
                        continue
                    if op.id in file_removes:
                        undo_ops[op.id] = (op.src, "bin")
                        self.removed_dupes[op.src] = "bin"
                        removed_files.add(op.src)
                    else:
                        undo_ops[op.id] = (op.src, "folder")
                        needs_reload = True
                if undo_ops:
                    self.removal_undo.append((result.journal_path, undo_ops))
                if needs_reload and self.folder_id is not None:
                    self.open_folder(self.folder_id)
                elif removed_files:
                    self._refresh_removed_dots(removed_files)
                message = f"applied {len(done_set)} operation(s) · Ctrl+Z undoes"
                if result.skipped:
                    message += f" · skipped {len(result.skipped)}: {result.skipped[0][1]}"
                self._check_bin_size(at)
            else:
                reason = result.skipped[0][1] if result.skipped else "nothing to do"
                message = f"apply skipped: {reason}"
            self.toast = (message, time.monotonic(), at)
            self.update()

        return self._start_file_job(work, finish)


class CloudView(_CloudView, QOpenGLWidget):
    def __init__(self, db: str | None = None, prepared: tuple[str, FolderScene] | None = None, parent=None):
        super().__init__(db, prepared, parent)
        fmt = QSurfaceFormat()
        if sys.platform == "darwin":
            # macOS exposes at most OpenGL 4.1 Core Profile (the
            # compatibility profile is not offered), so ask for 4.1 core;
            # the shaders compile as 410 on darwin (gpu.CircleRenderer).
            fmt.setVersion(4, 1)
            fmt.setProfile(QSurfaceFormat.CoreProfile)
        else:
            fmt.setVersion(3, 3)
            fmt.setProfile(QSurfaceFormat.CompatibilityProfile)
        self.setFormat(fmt)


class RasterCloudView(_CloudView, QWidget):
    """Keep the scene usable on platforms where Qt cannot create a GL context."""

    def paintEvent(self, event) -> None:
        self.paintGL()
