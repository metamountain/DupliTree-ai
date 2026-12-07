"""Organic embryonic startup and transition inside the real CloudView.

During scanning and preparation, the top-level folders live as real :class:`Cloud`
instances in ``self.clouds``, concentrated in a calm centre cluster (never more
than 30 % of the window height), rendered with the exact same membrane shader
and QPainter path as the final cloud. Once the root layout is attached, those
same :class:`Cloud` objects expand to their final positions while the loader
streams file cells into them.
"""
from __future__ import annotations

import logging
import math
import os
import queue
import threading
import time
import zlib
from dataclasses import dataclass
from heapq import nlargest

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QPainter

from duplitree.ui import theme
from duplitree.ui.cloud_layout import relax, seed
from duplitree.ui.cloud_loader import Cloud, FolderScene, layout_clouds

_log = logging.getLogger("duplitree.ui.app")


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = min(1.0, max(0.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _quintic(x: float) -> float:
    t = min(1.0, max(0.0, x))
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


def _cloud_key(c: Cloud) -> tuple[str, str]:
    return c.kind, c.path if c.kind == "dir" else ""


def _seed_params(key: tuple[str, str]) -> tuple[float, ...]:
    """Deterministic per-cell organic motion parameters from the folder key."""
    raw = (key[0] + "\x00" + key[1]).encode("utf-8", "surrogatepass")
    s1 = zlib.crc32(raw, 0x51A7)
    s2 = zlib.crc32(raw, 0xC311)

    def f1(shift: int) -> float:
        return ((s1 >> shift) & 0xFF) / 255.0

    def f2(shift: int) -> float:
        return ((s2 >> shift) & 0xFF) / 255.0

    # Slightly incommensurate angular frequencies so individual elliptical orbits
    # never lock in phase or show visible short loops — slow and meditative, yet
    # visibly alive throughout the entire scan.
    omega_x = 0.24 + 0.20 * f1(0)
    ratio = 0.61803398875 + 0.24 * f1(8)
    omega_y = omega_x * ratio
    phase_x = math.tau * f1(16)
    phase_y = math.tau * f1(24)
    tilt = math.pi * f2(0)
    amp_frac = 0.016 + 0.016 * f2(8)
    omega_b = 0.55 + 0.42 * f2(16)
    phase_b = math.tau * f2(24)
    phase_d = math.tau * (((s1 ^ s2) & 0xFF) / 255.0)
    freq_d = math.tau * ((((s1 ^ (s2 >> 8)) & 0xFF)) / 255.0)
    return (omega_x, omega_y, phase_x, phase_y, tilt, amp_frac,
            omega_b, phase_b, phase_d, freq_d)


def prepare_shallow_scene(folder: str, width: int, height: int) -> tuple[str, FolderScene]:
    """Instant level-1 scene for a not-yet-scanned folder.

    One ``os.scandir`` pass (no recursion, runs on the scan thread) turns the
    direct subfolders into real zero-byte :class:`Cloud` instances plus one
    cloud for the loose files.  The layout is computed on proxy clouds that
    give every zero-byte folder a balanced placeholder weight (a share of the
    loose bytes), so no single loose-files cloud can shrink the folder bubbles
    below the 24 px label cutoff: every top-level folder name is visible on
    the very first frame, and the real ``c.bytes`` stay 0 for display until
    the scan streams in the true totals.
    """
    from duplitree.snapshot import SKIP_FILES, _is_junction, _skip_dir_name
    from duplitree.ui.clouds import MAX_CLOUDS, CloudView

    abs_folder = os.path.abspath(folder)
    root_display = os.path.basename(abs_folder) or abs_folder.rstrip("\\/") or abs_folder
    dir_names: list[str] = []
    loose_bytes = 0
    loose_files = 0
    try:
        it = os.scandir(abs_folder)
    except OSError:
        it = None
    if it is not None:
        with it:
            for entry in it:
                try:
                    # Links (symlinks and Windows junctions) are never listed:
                    # the scanner skips them too, so they must not appear here.
                    if entry.is_symlink():
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        if _skip_dir_name(entry.name.lower()) or _is_junction(entry):
                            continue
                        dir_names.append(entry.name)
                    elif entry.name.lower() not in SKIP_FILES:
                        loose_files += 1
                        try:
                            loose_bytes += entry.stat(follow_symlinks=False).st_size
                        except OSError:
                            pass
                except OSError:
                    continue
    dir_names.sort(key=str.casefold)
    clouds: list[Cloud] = []
    for name in dir_names[:MAX_CLOUDS]:
        clouds.append(Cloud(None, name, name, 0, 0, 0, "dir"))
    hidden = len(dir_names) - min(len(dir_names), MAX_CLOUDS)
    if hidden > 0:
        clouds.append(Cloud(None, f"+{hidden} more folders", "", 0, 0, 0, "more"))
    if loose_files > 0:
        clouds.append(Cloud(None, f"{root_display} (files)", "",
                            loose_bytes, loose_files, 0, "loose"))
    root_row = (None, root_display, abs_folder, None,
                loose_bytes, loose_files, len(dir_names))
    # Zero-byte folders would take the tiny minimum radius and vanish under
    # the 24 px label cutoff once a loose-files cloud holds any real bytes:
    # lay out balanced placeholders instead (each zero-byte cloud gets a share
    # of the loose bytes), then move the geometry back to the real clouds.
    placeholder = max(1, loose_bytes // max(1, sum(1 for c in clouds if c.bytes == 0)))
    proxy_of = {}
    for c in clouds:
        proxy_of[id(c)] = Cloud(None, c.name, c.path, c.bytes or placeholder,
                                c.files, c.folders, c.kind)
    proxies = list(proxy_of.values())
    layout_clouds(proxies,
                  sum(p.bytes for p in proxies) or 1,
                  width - 2 * CloudView.MARGIN,
                  height - CloudView.HEAD - CloudView.FOOT - CloudView.LABEL,
                  preview=True)
    # layout_clouds sorts its list in place (largest pack first), so the
    # geometry comes back by identity, never by list position.
    for c in clouds:
        p = proxy_of[id(c)]
        c.x = c.hx = p.x
        c.y = c.hy = p.y
        c.r = p.r
        c.pack = p.pack
    return abs_folder, FolderScene(root_row, [(None, root_display)], clouds)


@dataclass
class _Embryo:
    key: tuple[str, str]
    omega_x: float
    omega_y: float
    phase_x: float
    phase_y: float
    tilt: float
    amp_frac: float
    omega_b: float
    phase_b: float
    phase_d: float
    freq_d: float
    delay: float = 0.0
    tx: float = 0.0          # target offset from centre (logical px)
    ty: float = 0.0
    tr: float = 0.0          # target radius (logical px)
    x: float = 0.0           # smoothed base offset from centre (logical px)
    y: float = 0.0
    r: float = 0.0           # smoothed radius (logical px)
    emerge: float = 0.0      # 0 -> 1 emergence scale from centre
    mdx: float = 0.0         # smoothed mouse field displacement (logical px)
    mdy: float = 0.0
    mswell: float = 0.0      # smoothed mouse proximity swell (0..1)
    disp_x: float = 0.0      # last displayed screen offset from centre (px)
    disp_y: float = 0.0
    disp_r: float = 0.0      # last displayed screen radius (px)
    # Expansion snapshot in final world coordinates:
    start_wx: float = 0.0
    start_wy: float = 0.0
    start_wr: float = 0.0
    cur_wr: float = 0.0
    stagger: float = 0.0
    orbit_t0: float = 0.0
    tint_blend: float = 0.0
    deform: float = 0.0


class CloudStartup:
    """Mixin giving :class:`CloudView` its embryonic startup and expansion."""

    # Maximum cluster height as a fraction of window height (strictly <= 0.30).
    STARTUP_MAX_HEIGHT_FRAC = 0.295
    STARTUP_CLUSTER_TARGET_FRAC = 0.22
    STARTUP_EXPAND_S = 2.2
    STARTUP_DEFORM_AMP = 0.095
    STARTUP_BREATH_AMP = 0.105
    # Exponential smoothing time constants (seconds) — exact dt-independent decay.
    STARTUP_POS_TAU = 0.45
    STARTUP_RAD_TAU = 0.40
    STARTUP_EMERGE_TAU = 0.42
    STARTUP_MOUSE_IN_TAU = 0.16
    STARTUP_MOUSE_OUT_TAU = 0.58
    STARTUP_WAKE_TAU = 0.35

    def _startup_init(self) -> None:
        self.startup_phase: str | None = None      # None | "scanning" | "expanding"
        self.startup_folder: str = ""
        # The app's hooks: open a chosen folder (Ctrl+O / corner menu) and go
        # back to the start screen (Home).  Both are None when the view was
        # launched straight from a snapshot database.
        self._on_open_folder = None
        self._on_return_to_drives = None
        self.startup_live_queue: queue.SimpleQueue = queue.SimpleQueue()
        self._startup_lock = threading.Lock()
        self._startup_pending_state: dict | None = None
        self._startup_seed_names: list[str] | None = None
        self._startup_phase_name: str = "walk"
        self._startup_phase_frac: float = 0.0
        self._startup_scanner: str = ""
        self._startup_scan_phases: dict[str, float] | None = None
        self._startup_entries: int = 0
        self._startup_bytes: int = 0
        self._startup_data_attached: bool = False
        self._startup_t0: float = 0.0
        self._startup_sim_t: float = 0.0
        self._startup_last_tick: float = 0.0
        self._startup_trans_t: float = 0.0
        self._startup_layout_t: float = -1e9
        self._startup_layout_size: tuple[int, int] = (0, 0)
        self._startup_last_sizes: dict[tuple[str, str], int] = {}
        self._startup_first_frame_logged: bool = False
        self._startup_first_frame_s: float | None = None
        self._startup_transition_start_s: float | None = None
        self._startup_transition_end_s: float | None = None
        self._startup_scan_frame_ms: list[float] = []
        # Live-scan mode (Task 75a): the shallow level-1 scene is the real
        # main window while the scan runs; the top-level clouds grow in place
        # from the streamed byte totals until attach_live_snapshot hands the
        # view over to the finished snapshot.
        self.live_scan = False
        self._live_scan_layout_t: float = -1e9
        self._live_repack_job = None
        self._live_targets: dict[int, tuple[float, float, float, float]] = {}
        self._live_repack_dirty = False
        self._live_handover_pending = False
        # Live handover: matched clouds glide from their visible live-scan
        # geometry onto the final layout (cloud, start x, y, r, pack, target).
        self._live_handover_ease: list[tuple] = []
        self._live_handover_t0: float = 0.0
        self._embryos: dict[int, _Embryo] = {}
        self._startup_by_key: dict[tuple[str, str], Cloud] = {}
        self._startup_prev_mouse: tuple[float, float] | None = None
        self._startup_mouse_vel: tuple[float, float] = (0.0, 0.0)
        self._on_startup_transition_start = None
        self._on_startup_transition_done = None

    def _reset_startup_channel(self) -> None:
        """Swap in a fresh live-progress queue and reset pending scan counters."""
        self._cells_t0 = None
        self.startup_live_queue = queue.SimpleQueue()
        with self._startup_lock:
            self._startup_pending_state = None
            self._startup_seed_names = None
            self._startup_entries = 0
            self._startup_bytes = 0
            self._startup_scanner = ""
            self._startup_phase_name = "walk"
            self._startup_phase_frac = 0.0
            self._startup_scan_phases = None

    def begin_startup_scan(self, folder: str) -> None:
        """Enter embryonic startup mode on this real CloudView (pure black start)."""
        now = time.monotonic()
        self.startup_phase = "scanning"
        self.startup_folder = folder
        self._startup_t0 = now
        self._startup_sim_t = 0.0
        self._startup_last_tick = now
        self._startup_trans_t = 0.0
        self._startup_layout_t = -1e9
        self._startup_layout_size = (0, 0)
        self._startup_last_sizes = {}
        self._startup_data_attached = False
        self._reset_startup_channel()
        self._startup_first_frame_logged = False
        self._startup_first_frame_s = None
        self._startup_transition_start_s = None
        self._startup_transition_end_s = None
        self._startup_scan_frame_ms.clear()
        self.clouds = []
        self._embryos.clear()
        self._startup_by_key.clear()
        self._startup_prev_mouse = None
        self._startup_mouse_vel = (0.0, 0.0)
        self.live_scan = False
        self._live_scan_layout_t = -1e9
        self._live_repack_job = None
        self._live_targets = {}
        self._live_repack_dirty = False
        self._live_handover_pending = False
        self._live_handover_ease = []
        self._live_handover_t0 = 0.0
        self.fade_t0 = 0.0
        self.settle_frames = 0
        self.update()

    def enter_live_scan_view(self, folder: str, prepared: tuple[str, FolderScene]) -> None:
        """Leave the black preloader for the instant live-scan main window.

        Installs the shallow level-1 scene directly into the real window
        (no black screen in between): the user sees the top-level folders
        immediately, and the clouds grow in place as :meth:`_tick_live_scan`
        applies the byte totals the background scan streams in.
        """
        root_label, scene = prepared
        self.startup_phase = None
        self.live_scan = True
        self._live_first_paint = True
        self._live_status = ""
        self.startup_folder = folder
        self._startup_data_attached = False
        self._live_handover_pending = False
        self._embryos.clear()
        self._live_scan_layout_t = -1e9
        self._live_repack_job = None
        self._live_targets = {}
        self._live_repack_dirty = False
        self._live_handover_ease = []
        self._live_handover_t0 = 0.0

        self.root_label = root_label
        self.root_dir = root_label
        self.folder_id = None
        self.folder_name = scene.row[1] or root_label
        self.folder_path = ""
        self.parent_id = None
        self.total, self.total_files, self.total_folders = (
            max(scene.row[4], 1), scene.row[5], scene.row[6])
        self.crumbs = scene.crumbs
        self.clouds = list(scene.clouds)
        for c in self.clouds:
            c.loaded = True
            c.loaded_t = 0.0
            c.x, c.y = c.hx, c.hy
            self._live_targets[id(c)] = (c.hx, c.hy, c.r, c.pack)
        self._startup_by_key = {_cloud_key(c): c for c in self.clouds}
        self.links, self.dupe_groups, self.dupe_waste = [], 0, 0
        self.gpu_static.clear()
        self.gpu_slot_dots.clear()
        self.hover_cloud = -1
        self.fade_t0 = 0.0
        self.update()

    def leave_folder(self) -> None:
        """Release the open folder: stop its loader, DB connection, search and live scan."""
        self.startup_phase = None
        self.live_scan = False
        self._startup_data_attached = False
        self._embryos.clear()
        self._startup_by_key.clear()
        # A superseded scan thread may still hold the old live queue: swap in a
        # fresh one and reset every pending scan counter under the lock.
        self._reset_startup_channel()
        self._live_handover_pending = False
        self._live_handover_ease = []
        self._live_targets = {}
        self._live_repack_job = None
        self._live_repack_dirty = False
        self._live_scan_layout_t = -1e9
        if getattr(self, "search_worker", None) is not None:
            self.search_worker.stop()
            self.search_worker = None
        if hasattr(self, "_search_close"):
            self._search_close(clear=True)
        self.search_pending = self.search_fly = self.search_cam = self.search_pulse = None
        self.search_out = queue.Queue()
        if hasattr(self, "_close_panel"):
            self._close_panel()
        self.__dict__["link_fly"] = self.__dict__["link_cam"] = self.__dict__["link_pulse"] = None
        self.type_lookup = self.bar_pending = self.bar_pulse = None
        self._bar_keep = False
        self._scene_seq = 0
        self._scene_in = None
        self._pending_nav = None
        if self.con is not None:
            self.con.close()
            self.con = None
        if self.loader is not None:
            self.loader.stop()
            self.loader = None
        self.results = queue.Queue()
        self._loader_dead = False

    # -- thread-safe inputs from the scan thread ------------------------------

    def seed_startup_folders(self, names: list[str]) -> None:
        """Seed the real top-level folder names right at scan start (thread-safe)."""
        cleaned = [n for n in names if n]
        if not cleaned:
            return
        with self._startup_lock:
            self._startup_seed_names = cleaned

    def push_startup_state(self, state: dict) -> None:
        """Receive a live scan progress dict from the scan thread (thread-safe)."""
        newest = state
        while True:
            try:
                queued = self.startup_live_queue.get_nowait()
            except queue.Empty:
                break
            if queued.get("entries", 0) >= newest.get("entries", 0) or queued.get("scan_done"):
                newest = queued
        # Copy the small top-level map so the scan thread's in-place updates never race.
        snap = {
            "entries": int(newest.get("entries", 0)),
            "bytes": int(newest.get("bytes", 0)),
            "files": int(newest.get("files", 0)),
            "top": dict(newest.get("top") or {}),
            "top_complete": bool(newest.get("top_complete", False)),
            "scan_done": bool(newest.get("scan_done", False)),
        }
        with self._startup_lock:
            prev = self._startup_pending_state
            if prev is None or snap["entries"] >= prev["entries"] or snap["scan_done"]:
                self._startup_pending_state = snap

    def push_startup_phase(self, phase: str, fraction: float, detail: dict | None = None) -> None:
        """Receive save-phase progress (insert/stats/index/commit/done) from the scan thread."""
        with self._startup_lock:
            self._startup_phase_name = phase
            self._startup_phase_frac = max(self._startup_phase_frac, min(1.0, float(fraction)))
            if detail and "phases" in detail:
                self._startup_scan_phases = dict(detail["phases"])

    def set_scanner(self, name: str) -> None:
        """Remember which scanner feeds this startup (thread-safe).

        The scan thread calls this right before the scan starts; the status
        line at the bottom of the window shows it while scanning and saving.
        """
        with self._startup_lock:
            self._startup_scanner = name

    def clear_startup_progress(self) -> None:
        """Discard the live progress of a failed scanner (thread-safe).

        Called when the Everything import fails and the file walk is
        restarted: the queued live states and the pending state are
        dropped and the entry/byte counters and phase are reset, so the
        walk's progress starts clean (``push_startup_state`` would
        otherwise keep the failed run's counters as the newer state).
        """
        while True:
            try:
                self.startup_live_queue.get_nowait()
            except queue.Empty:
                break
        with self._startup_lock:
            self._startup_pending_state = None
            self._startup_entries = 0
            self._startup_bytes = 0
            self._startup_phase_name = "walk"
            self._startup_phase_frac = 0.0

    # -- status text ----------------------------------------------------------

    def startup_status_text(self) -> str:
        return self._startup_status()[0]

    def _has_cell_status(self) -> bool:
        return self._cells_t0 is not None and not self._loader_dead

    def _startup_status(self) -> tuple[str, float | None]:
        """Bottom line and its progress fraction, when the phase has one."""
        if self._has_cell_status():
            total = len(self.clouds)
            fraction = sum(c.loaded for c in self.clouds) / total if total else 1.0
            return f"Loading file cells … {int(100 * fraction)} %", fraction
        if self.startup_phase != "scanning" and not self.live_scan:
            return "", None
        folder = self.startup_folder or ""
        extra = f"  ·  Scanner: {self._startup_scanner}" if self._startup_scanner else ""
        if self._startup_phase_name in ("insert", "stats", "index", "commit", "done"):
            fraction = self._startup_phase_frac
            return f"Saving index … {round(fraction * 100)} %{extra}", fraction
        if self._startup_entries > 0:
            return f"Scanning {folder}  ·  {self._startup_entries:,} entries{extra}", None
        return (f"Scanning {folder} …" if folder else "Scanning …") + extra, None

    # -- embryonic cell reconciliation and cluster layout ---------------------

    def _make_embryo(self, key: tuple[str, str], index: int) -> _Embryo:
        params = _seed_params(key)
        delay = min(0.95, index * 0.045)
        return _Embryo(key, *params, delay=delay)

    def _drain_startup_state(self) -> tuple[list[str] | None, dict | None]:
        """Drain the scan thread's inputs on the UI thread (non-blocking).

        Returns ``(seed_names, state)``: the latest queued top-level folder
        names and the newest live progress state (merged across
        ``_startup_pending_state`` and ``startup_live_queue``), or ``None``
        for each.  Shared by :meth:`_consume_startup_updates` (black-screen
        startup) and :meth:`_tick_live_scan` (live main window).
        """
        seed_names = None
        state = None
        with self._startup_lock:
            if self._startup_seed_names is not None:
                seed_names = self._startup_seed_names
                self._startup_seed_names = None
            if self._startup_pending_state is not None:
                state = self._startup_pending_state
                self._startup_pending_state = None
        # Also drain any states published directly to startup_live_queue.
        while True:
            try:
                queued = self.startup_live_queue.get_nowait()
            except queue.Empty:
                break
            if state is None or queued.get("entries", 0) >= state.get("entries", 0) or queued.get("scan_done"):
                state = {
                    "entries": int(queued.get("entries", 0)),
                    "bytes": int(queued.get("bytes", 0)),
                    "files": int(queued.get("files", 0)),
                    "top": dict(queued.get("top") or {}),
                    "top_complete": bool(queued.get("top_complete", False)),
                    "scan_done": bool(queued.get("scan_done", False)),
                }
        return seed_names, state

    def _consume_startup_updates(self) -> None:
        """Drain scan-thread state updates on the UI thread (non-blocking)."""
        seed_names, state = self._drain_startup_state()

        if state is not None:
            self._startup_entries = max(self._startup_entries, state["entries"])
            self._startup_bytes = max(self._startup_bytes, state["bytes"])

        if self._startup_data_attached:
            return

        from duplitree.ui import clouds as clouds_mod

        sizes: dict[tuple[str, str], int] | None = None
        if state is not None and state["top"]:
            top = state["top"]
            total = state["bytes"]
            chosen = nlargest(
                clouds_mod.MAX_CLOUDS,
                top.items(),
                key=lambda item: (item[1], item[0].casefold()),
            )
            sizes = {("dir", name): nbytes for name, nbytes in chosen}
            folder_bytes = sum(top.values())
            hidden = folder_bytes - sum(sizes.values())
            if hidden > 0:
                sizes[("more", "")] = hidden
            if total > folder_bytes:
                sizes[("loose", "")] = total - folder_bytes
        elif seed_names and not self._startup_by_key:
            sizes = {("dir", name): 0 for name in sorted(seed_names, key=str.casefold)[:clouds_mod.MAX_CLOUDS]}

        if sizes is not None:
            self._sync_embryonic_clouds(sizes)

        w, h = self.width(), self.height()
        size_changed = (w, h) != self._startup_layout_size
        if self.clouds and (size_changed or (sizes is not None and self._startup_sim_t - self._startup_layout_t >= 0.16)):
            self._recompute_cluster_targets(self._startup_last_sizes, w, h)
            self._startup_layout_t = self._startup_sim_t
            self._startup_layout_size = (w, h)

    def _sync_embryonic_clouds(self, sizes: dict[tuple[str, str], int]) -> None:
        """Create or update real Cloud objects in ``self.clouds`` for active keys."""
        self._startup_last_sizes = dict(sizes)
        for key, nbytes in sizes.items():
            c = self._startup_by_key.get(key)
            if c is None:
                kind, name = key
                label = name if kind == "dir" else ("more folders" if kind == "more" else "files")
                c = Cloud(None, label, name if kind == "dir" else "", nbytes, 0, 0, kind)
                self.clouds.append(c)
                self._startup_by_key[key] = c
                self._embryos[id(c)] = self._make_embryo(key, len(self._embryos))
            else:
                c.bytes = nbytes
        # Folders that fell out of top MAX_CLOUDS gently shrink to 0 (no popping).
        for key, c in self._startup_by_key.items():
            if key not in sizes:
                emb = self._embryos.get(id(c))
                if emb is not None:
                    emb.tr = 0.0
                    emb.tx = 0.0
                    emb.ty = 0.0

    def _recompute_cluster_targets(self, sizes: dict[tuple[str, str], int],
                                   width: int, height: int) -> None:
        """Pack active embryonic cells into a compact centred cluster <= 30 % height."""
        w = max(width, 300)
        h = max(height, 200)
        active = [(c, sizes.get(_cloud_key(c), c.bytes))
                  for c in self.clouds
                  if _cloud_key(c) in sizes or not sizes]
        if not active:
            return
        cluster_diam = min(w * 0.24, h * self.STARTUP_CLUSTER_TARGET_FRAC)
        min_r = max(5.0, cluster_diam * 0.036)
        max_r = max(min_r * 2.2, min(cluster_diam * 0.21, h * 0.048))
        total = sum(max(b, 0) for _, b in active)
        proxies: list[Cloud] = []
        clouds_order: list[Cloud] = []
        if total > 0:
            weights = [math.sqrt(max(b, 0) / total) for _, b in active]
            max_w = max(weights) or 1.0
            for (c, _), wt in zip(active, weights):
                r = min_r + (max_r - min_r) * (wt / max_w)
                proxies.append(Cloud(None, "", "", 0, 0, 0, "", r=r))
                clouds_order.append(c)
        else:
            for c, _ in active:
                emb = self._embryos.get(id(c))
                # Gentle natural size variation while folders are still at 0 bytes.
                v = ((emb.phase_x / math.tau) if emb is not None else 0.5)
                r = min_r * (1.0 + 0.65 * v)
                proxies.append(Cloud(None, "", "", 0, 0, 0, "", r=r))
                clouds_order.append(c)

        # Deterministic largest-first order for clean concentric sunflower packing.
        order = sorted(range(len(proxies)),
                       key=lambda i: (-proxies[i].r, _cloud_key(clouds_order[i])))
        ordered_proxies = [proxies[i] for i in order]
        ordered_clouds = [clouds_order[i] for i in order]
        seed(ordered_proxies, aspect=1.08)
        gap = max(2.5, cluster_diam * 0.014)
        # Kept low (relaxed 32 -> 8): this repack runs on the frame tick while
        # the scan streams in (the loader does not exist yet), so a full-quality
        # 32-iteration relax froze the UI for tens of ms per pass; the embryonic
        # cluster only needs to be roughly packed - it is re-laid out for real
        # once the snapshot attaches (F6).
        relax(ordered_proxies, gap=gap, iters=8, pull=0.055, aspect=1.08)

        # Re-centre and enforce the strict <= 30 % window-height envelope (with
        # headroom for orbit amplitude, breathing and mouse displacement).
        x0 = min(p.x - p.r for p in ordered_proxies)
        x1 = max(p.x + p.r for p in ordered_proxies)
        y0 = min(p.y - p.r for p in ordered_proxies)
        y1 = max(p.y + p.r for p in ordered_proxies)
        mx = 0.5 * (x0 + x1)
        my = 0.5 * (y0 + y1)
        span_x = max(x1 - x0, 1.0)
        span_y = max(y1 - y0, 1.0)
        max_pack_h = h * 0.23
        max_pack_w = min(w * 0.26, h * 0.28)
        scale = min(1.0, max_pack_h / span_y, max_pack_w / span_x)
        for c, p in zip(ordered_clouds, ordered_proxies):
            emb = self._embryos.get(id(c))
            if emb is None:
                continue
            emb.tx = (p.x - mx) * scale
            emb.ty = (p.y - my) * scale
            emb.tr = max(3.5, p.r * scale)

    # -- attaching the finished snapshot (same Cloud objects!) ----------------

    def attach_startup_snapshot(self, db: str, prepared: tuple[str, FolderScene]) -> None:
        """Bind the real snapshot DB and reconcile ``self.clouds`` IN PLACE.

        Existing embryonic :class:`Cloud` objects are mutated in place with the
        final scene's data and layout so object identity is preserved across the
        entire startup -> interactive transition, with no second geometry build
        and no second data load.
        """
        root_label, scene = prepared
        if self.con is not None:
            self.con.close()
        if self.loader is not None:
            self.loader.stop()
        self._bind_db(db, root_label)
        self.search_rebind(db)

        by_key = {_cloud_key(c): c for c in self.clouds}
        reconciled: list[Cloud] = []
        keep_ids: set[int] = set()
        for target in scene.clouds:
            key = _cloud_key(target)
            c = by_key.pop(key, None)
            if c is not None:
                c.id = target.id
                c.name = target.name
                c.path = target.path
                c.bytes = target.bytes
                c.files = target.files
                c.folders = target.folders
                c.kind = target.kind
                c.members = target.members
                c.root_cloud = target.root_cloud
                c.hx = target.hx
                c.hy = target.hy
                c.x = target.hx
                c.y = target.hy
                c.r = target.r
                c.pack = target.pack
                c.vx = 0.0
                c.vy = 0.0
                c.loaded = False
                c.loaded_t = 0.0
                c.dots = []
                c.groups = []
                reconciled.append(c)
                keep_ids.add(id(c))
                if id(c) not in self._embryos:
                    self._embryos[id(c)] = self._make_embryo(key, len(self._embryos))
            else:
                reconciled.append(target)
                keep_ids.add(id(target))
                emb = self._make_embryo(key, len(self._embryos))
                emb.delay = 0.0
                self._embryos[id(target)] = emb

        # Drop embryos for any transient keys that did not make the final scene.
        for cid in list(self._embryos):
            if cid not in keep_ids:
                del self._embryos[cid]
        self._startup_by_key = {_cloud_key(c): c for c in reconciled}

        scene.clouds = reconciled
        self._install_folder(scene)
        # Keep the embryonic cluster targets up to date while Loader fills cells.
        final_sizes = {_cloud_key(c): c.bytes for c in reconciled}
        self._recompute_cluster_targets(final_sizes, self.width(), self.height())
        self._startup_data_attached = True
        self._startup_layout_size = (self.width(), self.height())
        _log.info("Startup snapshot attached (%d clouds). Waiting for cells and GPU init",
                  len(reconciled))

    def attach_live_snapshot(self, db: str, prepared: tuple[str, FolderScene]) -> None:
        """Hand the live-scan main window over to the finished snapshot.

        Binds the real database and search, reconciles the streaming
        :class:`Cloud` objects in place with the final scene (matched by
        folder key, so the bubbles the user already watched grow keep their
        identity and their visible geometry), and installs it: the loader
        streams file cells straight into the already-visible window - no
        black flash, no full-scene blackout (only newly arriving file dots
        fade in), and the matched bubbles glide onto their final homes and
        radii instead of snapping.
        """
        root_label, scene = prepared
        self.live_scan = False
        self._live_targets = {}
        self._live_repack_job = None
        self._live_repack_dirty = False
        if self.con is not None:
            self.con.close()
        if self.loader is not None:
            self.loader.stop()
        self._bind_db(db, root_label)
        self.search_rebind(db)

        by_key = {_cloud_key(c): c for c in self.clouds}
        reconciled: list[Cloud] = []
        glide = []
        for target in scene.clouds:
            c = by_key.pop(_cloud_key(target), None)
            if c is not None:
                c.id = target.id
                c.name = target.name
                c.path = target.path
                c.bytes = target.bytes
                c.files = target.files
                c.folders = target.folders
                c.kind = target.kind
                c.members = target.members
                c.root_cloud = target.root_cloud
                c.vx = 0.0
                c.vy = 0.0
                c.loaded = False
                c.loaded_t = 0.0
                c.dots = []
                c.groups = []
                # The user is watching this bubble: keep its visible x, y,
                # r and pack, and glide it onto the final home and radius.
                glide.append((c, c.x, c.y, c.r, c.pack, target))
                reconciled.append(c)
            else:
                reconciled.append(target)
        # The streaming bookkeeping is done with: drop the key map so
        # navigating away never retains the root clouds and their dots.
        self._startup_by_key.clear()
        self._live_handover_t0 = time.monotonic()
        fade_t0 = self.fade_t0      # _install_folder would restart the 350 ms fade
        self._install_folder(scene)
        # Cell selection and the loader's hull/settling calculations use the
        # final layout. Only the displayed clouds interpolate from the preview.
        self.clouds = reconciled
        self._live_handover_ease = glide
        self.fade_t0 = fade_t0      # ...and the live handover must not darken the scene
        self._show_hint()
        _log.info("Live scan snapshot attached (%d clouds)", len(reconciled))
        # The window is the real main window from the first frame on; the
        # intro closes as soon as the loader has streamed the file cells
        # into the visible bubbles (the black-screen flow closed it at the
        # end of the expansion, which started only after the cells arrived).
        self._live_handover_pending = True

    # The handover glide: matched clouds move from their live-scan geometry
    # onto the final layout over this many seconds (quintic ease).
    LIVE_HANDOVER_S = 0.6

    def _step_live_handover(self) -> bool:
        """One tick of the handover glide: matched clouds ease from their
        live-scan geometry onto the final homes, radii and packing radii;
        True when the displayed geometry was updated."""
        if not self._live_handover_ease:
            return False
        t = (time.monotonic() - self._live_handover_t0) / self.LIVE_HANDOVER_S
        e = _quintic(min(1.0, max(0.0, t)))
        for c, x0, y0, r0, p0, target in self._live_handover_ease:
            hx, hy, r1, p1 = target.hx, target.hy, target.r, target.pack
            if t >= 1.0:
                c.x, c.y, c.r, c.pack, c.hx, c.hy = hx, hy, r1, p1, hx, hy
                # At rest on the final home: clear every physics state the
                # mid-glide overlaps left behind (velocities and the carried
                # separation offsets), or the spring would pull the cloud off
                # its home and keep pushing it.
                c.vx = c.vy = c.sx = c.sy = 0.0
                continue
            c.x = x0 + (hx - x0) * e
            c.y = y0 + (hy - y0) * e
            c.r = r0 + (r1 - r0) * e
            c.pack = p0 + (p1 - p0) * e
            c.hx, c.hy = c.x, c.y      # the physics rests where the glide is
        if t >= 1.0:
            self._live_handover_ease.clear()
        return True

    def _complete_live_handover(self) -> None:
        """Close the intro once every bubble holds its final file cells.

        An empty final scene (an empty root, or only empty folders without
        entries) completes at once, and a loader that died before the last
        delivery arrives cannot hold the handover open forever.  The pending
        flag is consumed before the callback runs, so the intro close fires
        exactly once."""
        if not self._live_handover_pending:
            return
        if self.clouds and not all(c.loaded for c in self.clouds) \
                and not self._loader_dead:
            return
        self._live_handover_pending = False
        cb = self._on_startup_transition_done
        if cb is not None:
            cb()

    def _begin_startup_expansion(self) -> None:
        """Start the organic expansion from the exact live embryonic positions."""
        s_fin, ox_fin, oy_fin = self._fit_all()
        w, h = self.width(), self.height()
        cx0, cy0 = w * 0.5, h * 0.5
        inv_s = 1.0 / max(s_fin, 1e-9)
        for c in self.clouds:
            emb = self._embryos.get(id(c))
            if emb is None:
                emb = self._embryos[id(c)] = self._make_embryo(_cloud_key(c), len(self._embryos))
            sx = cx0 + emb.disp_x
            sy = cy0 + emb.disp_y
            sr = emb.disp_r
            emb.start_wx = (sx - ox_fin) * inv_s
            emb.start_wy = (sy - oy_fin) * inv_s
            emb.start_wr = sr * inv_s
            emb.cur_wr = emb.start_wr
            emb.orbit_t0 = self._startup_sim_t
            # Slight organic stagger: inner/larger cells lead gently, outer cells trail.
            emb.stagger = 0.14 * ((emb.phase_d / math.tau) * 0.7)
            emb.tint_blend = 0.0
            c.x = emb.start_wx
            c.y = emb.start_wy
            c.vx = c.vy = 0.0

        self.startup_phase = "expanding"
        self._startup_trans_t = 0.0
        self.fade_t0 = 0.0
        elapsed = time.monotonic() - self._startup_t0 if self._startup_t0 else 0.0
        self._startup_transition_start_s = elapsed
        _log.info("Startup transition started at %.3f s", elapsed)
        cb = self._on_startup_transition_start
        if cb is not None:
            cb()

    # -- live-scan simulation step ---------------------------------------------

    def _repack_live_targets(self) -> None:
        """Re-lay out the live clouds (preview quality) and remember each cloud's
        target position, radius and packing radius in ``_live_targets``.

        The layout runs on lightweight proxy copies (identical bytes/radii,
        cloud identity untouched); the tick then eases the real clouds toward
        the stored targets, so a growing folder drifts and swells smoothly
        instead of jumping to its new home.  Folders hidden beyond
        MAX_CLOUDS carry no cloud of their own: their bytes are attributed to
        the "more" proxy so that bubble's size tracks them too.
        """
        clouds = self.clouds
        if not clouds:
            return
        proxies = {id(c): Cloud(None, c.name, c.path, c.bytes, c.files, c.folders, c.kind)
                   for c in clouds}
        total = self.total
        width = max(self.width(), 300) - 2 * self.MARGIN
        height = max(self.height(), 200) - self.HEAD - self.FOOT - self.LABEL

        def pack_targets():
            layout_clouds(list(proxies.values()), total, width, height, preview=True)
            return {key: (p.x, p.y, p.r, p.pack) for key, p in proxies.items()}

        self._live_repack_job = self.type_executor.submit(pack_targets)

    def _tick_live_scan(self, dt: float) -> bool:
        """Advance the live-scan view by ``dt`` (dt-independent).

        Applies the scan thread's streamed byte totals to the clouds,
        re-packs at most every 0.5 s when new totals arrived, and eases every
        cloud toward its target (exponential smoothing, tau 0.35 s).  Returns
        ``True`` while anything moved, grew, or changed, so the tick keeps the
        frame alive until the handover to the final snapshot.
        """
        dt = max(0.0, min(float(dt), 0.1))
        _seed_names, state = self._drain_startup_state()
        changed = state is not None
        now = time.monotonic()
        if state is not None:
            self._startup_entries = max(self._startup_entries, state["entries"])
            self._startup_bytes = max(self._startup_bytes, state["bytes"])
            top = state["top"]
            if top:
                folder_bytes = sum(top.values())
                hidden = folder_bytes
                for c in self.clouds:
                    if c.kind == "dir":
                        size = top.get(c.name, 0)
                        hidden -= size
                    elif c.kind == "loose":
                        size = max(0, state["bytes"] - folder_bytes)
                    else:
                        continue
                    self._live_repack_dirty |= c.bytes != size
                    c.bytes = size
                more = self._startup_by_key.get(("more", ""))
                if more is not None:
                    self._live_repack_dirty |= more.bytes != hidden
                    more.bytes = hidden
            self.total = max(self._startup_bytes, sum(c.bytes for c in self.clouds), 1)
        if self._live_repack_job is not None and self._live_repack_job.done():
            job, self._live_repack_job = self._live_repack_job, None
            try:
                self._live_targets = job.result()
            except Exception:
                _log.exception("Could not lay out the live scan preview")
        if (self._live_repack_dirty and self._live_repack_job is None
                and now - self._live_scan_layout_t >= 0.5):
            self._live_repack_dirty = False
            self._live_scan_layout_t = now
            self._repack_live_targets()
            changed = True

        settled = True
        for c in self.clouds:
            target = self._live_targets.get(id(c))
            if (target is not None
                    and (abs(target[0] - c.x) > 0.05 or abs(target[1] - c.y) > 0.05
                         or abs(target[2] - c.r) > 0.05
                         or abs(target[3] - c.pack) > 0.05)):
                settled = False
                break
        if not settled:
            k = 1.0 - math.exp(-dt / 0.35) if dt > 0 else 0.0
            for c in self.clouds:
                target = self._live_targets.get(id(c))
                if target is None:
                    continue
                tx, ty, tr, tp = target
                c.x += (tx - c.x) * k
                c.y += (ty - c.y) * k
                c.r += (tr - c.r) * k
                c.pack += (tp - c.pack) * k
                c.hx, c.hy = c.x, c.y
        return changed or not settled

    # -- dt-independent simulation step ---------------------------------------

    def _orbit_offset(self, emb: _Embryo, sim_t: float, h: float) -> tuple[float, float]:
        """Slow two-harmonic floating orbit (logical px) at ``sim_t``.

        Blends a primary elliptical drift with a slower secondary meander so
        bubbles keep drifting organically through the cluster without locking
        into visible short loops."""
        ax = emb.amp_frac * h
        ay = ax * 0.72
        lx = (ax * math.sin(sim_t * emb.omega_x + emb.phase_x)
              + 0.42 * ax * math.sin(sim_t * emb.omega_x * 0.53 + emb.phase_d))
        ly = (ay * math.cos(sim_t * emb.omega_y + emb.phase_y)
              + 0.42 * ay * math.cos(sim_t * emb.omega_y * 0.61 + emb.phase_b))
        ct, st = math.cos(emb.tilt), math.sin(emb.tilt)
        return lx * ct - ly * st, lx * st + ly * ct

    def step_startup(self, dt: float) -> None:
        """Advance embryonic motion or expansion by ``dt`` seconds (dt-independent)."""
        if self.startup_phase is None:
            return
        dt = max(0.0, min(float(dt), 0.1))
        self._startup_sim_t += dt
        w, h = max(self.width(), 300), max(self.height(), 200)

        if self.startup_phase == "scanning":
            self._consume_startup_updates()
            if (self._startup_data_attached
                    and self._rows_pending()
                    and getattr(self, "gpu", None) is not None
                    and hasattr(self, "makeCurrent")
                    and self.isValid()):
                # Ensure GPU slot pre-uploads still advance even if the OS
                # suppresses WM_PAINT (minimised or off-screen window).
                try:
                    self.makeCurrent()
                    try:
                        self._preupload_gpu_dots()
                    finally:
                        self.doneCurrent()
                except Exception:
                    pass
            if self._startup_data_attached:
                # Expand into the interactive cloud view immediately once the
                # root layout is attached; file cells stream in smoothly during
                # and right after the 2.2 s expansion instead of stalling here.
                self._begin_startup_expansion()
                return

            k_pos = 1.0 - math.exp(-dt / self.STARTUP_POS_TAU) if dt > 0 else 0.0
            k_rad = 1.0 - math.exp(-dt / self.STARTUP_RAD_TAU) if dt > 0 else 0.0
            k_mouse_in = 1.0 - math.exp(-dt / self.STARTUP_MOUSE_IN_TAU) if dt > 0 else 0.0
            k_mouse_out = 1.0 - math.exp(-dt / self.STARTUP_MOUSE_OUT_TAU) if dt > 0 else 0.0
            k_wake = 1.0 - math.exp(-dt / self.STARTUP_WAKE_TAU) if dt > 0 else 0.0
            cx0, cy0 = w * 0.5, h * 0.5
            mouse = self.mouse
            mvx, mvy = self._startup_mouse_vel
            if mouse is not None and self._startup_prev_mouse is not None and dt > 1e-4:
                raw_vx = max(-900.0, min(900.0, (mouse[0] - self._startup_prev_mouse[0]) / dt))
                raw_vy = max(-900.0, min(900.0, (mouse[1] - self._startup_prev_mouse[1]) / dt))
                mvx += (raw_vx - mvx) * k_mouse_in
                mvy += (raw_vy - mvy) * k_mouse_in
            else:
                mvx *= (1.0 - k_wake)
                mvy *= (1.0 - k_wake)
            self._startup_prev_mouse = mouse
            self._startup_mouse_vel = (mvx, mvy)

            reach = max(260.0, h * 0.26)
            max_push = min(72.0, h * 0.068)
            max_half_h = 0.5 * h * self.STARTUP_MAX_HEIGHT_FRAC
            sim_t = self._startup_sim_t

            for c in self.clouds:
                emb = self._embryos.get(id(c))
                if emb is None:
                    continue
                if sim_t >= emb.delay:
                    # Exact dt-independent exponential approach to 1.0:
                    # split the first step that crosses emb.delay so step size
                    # never shifts the emergence curve.
                    eff_dt = min(dt, sim_t - emb.delay)
                    ke = 1.0 - math.exp(-eff_dt / self.STARTUP_EMERGE_TAU) if eff_dt > 0 else 0.0
                    emb.emerge += (1.0 - emb.emerge) * ke
                emb.x += (emb.tx - emb.x) * k_pos
                emb.y += (emb.ty - emb.y) * k_pos
                emb.r += (emb.tr - emb.r) * k_rad

                ox, oy = self._orbit_offset(emb, sim_t, h)
                # Fluid mouse displacement: radial parting, gentle swirl and soft
                # velocity wake, with quick responsive yield and slow meditative return.
                tmx = tmy = tswell = 0.0
                if mouse is not None:
                    dx = (cx0 + emb.x * emb.emerge + ox) - mouse[0]
                    dy = (cy0 + emb.y * emb.emerge + oy) - mouse[1]
                    dist = math.hypot(dx, dy)
                    if dist < reach:
                        falloff = (1.0 - dist / reach) ** 1.35
                        tswell = falloff
                        # Smooth radial parting with organic swirl; vanishes smoothly at dist=0.
                        mag = max_push * falloff * (dist / (dist + 10.0))
                        nx, ny = (dx / dist, dy / dist) if dist > 1e-6 else (0.0, 0.0)
                        tmx = (nx * 0.88 - ny * 0.36) * mag + mvx * 0.055 * falloff
                        tmy = (ny * 0.88 + nx * 0.36) * mag + mvy * 0.055 * falloff
                km = k_mouse_in if (tmx * tmx + tmy * tmy) > (emb.mdx * emb.mdx + emb.mdy * emb.mdy) else k_mouse_out
                emb.mdx += (tmx - emb.mdx) * km
                emb.mdy += (tmy - emb.mdy) * km
                ks = k_mouse_in if tswell > emb.mswell else k_mouse_out
                emb.mswell += (tswell - emb.mswell) * ks

                # Slow individual breathing + gentle outward ripple wave across the cluster.
                dist_c = math.hypot(emb.x, emb.y)
                ripple = 0.045 * math.sin(sim_t * 0.72 - dist_c * 0.024 + emb.phase_d)
                breath = (1.0 + self.STARTUP_BREATH_AMP * math.sin(sim_t * emb.omega_b + emb.phase_b)
                          + ripple + 0.18 * emb.mswell)
                eff_deform = (self.STARTUP_DEFORM_AMP + 0.055 * emb.mswell) * emb.emerge
                pr = max(0.0, emb.r * emb.emerge * breath)
                px = emb.x * emb.emerge + ox * emb.emerge + emb.mdx
                py = emb.y * emb.emerge + oy * emb.emerge + emb.mdy

                # Hard <= 30 % window-height envelope guarantee (including radius + deformation).
                pad_r = pr * (1.0 + eff_deform)
                lim_y = max(0.0, max_half_h - pad_r)
                if abs(py) > lim_y:
                    py = math.copysign(lim_y, py)

                emb.disp_x = px
                emb.disp_y = py
                emb.disp_r = pr
                emb.deform = eff_deform
                emb.tint_blend = 0.0
                c.x = px
                c.y = py
            return

        if self.startup_phase == "expanding":
            self._startup_trans_t += dt
            u = min(1.0, self._startup_trans_t / self.STARTUP_EXPAND_S)
            s_fin = max(self._fit_all()[0], 1e-9)
            sim_t = self._startup_sim_t
            for c in self.clouds:
                emb = self._embryos.get(id(c))
                if emb is None:
                    c.x, c.y = c.hx, c.hy
                    continue
                cu = min(1.0, max(0.0, (u - emb.stagger) / max(1.0 - emb.stagger, 1e-6)))
                e = _quintic(cu)
                decay = (1.0 - cu) * (1.0 - cu)
                # Zero-jump orbit continuation decaying smoothly to 0.
                ox1, oy1 = self._orbit_offset(emb, sim_t, h)
                ox0, oy0 = self._orbit_offset(emb, emb.orbit_t0, h)
                drift_wx = (ox1 - ox0) * decay / s_fin
                drift_wy = (oy1 - oy0) * decay / s_fin
                c.x = emb.start_wx + (c.hx - emb.start_wx) * e + drift_wx
                c.y = emb.start_wy + (c.hy - emb.start_wy) * e + drift_wy
                target_wr = c.r
                emb.cur_wr = emb.start_wr + (target_wr - emb.start_wr) * e
                emb.deform = self.STARTUP_DEFORM_AMP * decay
                emb.tint_blend = e

            if u >= 1.0:
                for c in self.clouds:
                    c.x, c.y = c.hx, c.hy
                    c.vx = c.vy = 0.0
                self.startup_phase = None
                self._embryos.clear()
                self._startup_by_key.clear()
                self.fade_t0 = 0.0
                elapsed = time.monotonic() - self._startup_t0 if self._startup_t0 else 0.0
                self._startup_transition_end_s = elapsed
                _log.info("Startup transition finished at %.3f s", elapsed)
                self._show_hint()
                cb = self._on_startup_transition_done
                if cb is not None:
                    cb()

    # -- rendering helpers queried by CloudPaint ------------------------------

    def _startup_layers(self) -> tuple[float, float, float, float, float]:
        """(status_alpha, inner_alpha, links_alpha, labels_alpha, chrome_alpha)."""
        status = float(self.live_scan or self.startup_phase == "scanning")
        if self._has_cell_status():
            status = 1.0
            age = (time.monotonic() - max(c.loaded_t for c in self.clouds)
                   if self.clouds else time.perf_counter() - self._cells_t0)
            if age < self.FILES_IN_S:
                # Keep the latest cells and status fading even with motion off.
                self.update()
            if self._cells_logged:
                status -= _smoothstep(0.0, self.FILES_IN_S, age)
                if status == 0.0:
                    self._cells_t0 = None
        if self.startup_phase is None:
            return status, 1.0, 1.0, 1.0, 1.0
        if self.startup_phase == "scanning":
            return 1.0, 0.0, 0.0, 0.0, 0.0
        u = min(1.0, self._startup_trans_t / self.STARTUP_EXPAND_S)
        return (
            status,
            _smoothstep(0.22, 0.72, u),
            _smoothstep(0.62, 0.96, u),
            _smoothstep(0.55, 0.96, u),
            _smoothstep(0.60, 1.00, u),
        )

    def _startup_cell_visual(self, c: Cloud, s: float) -> tuple[float, float, float, float, float, float]:
        """(screen_r, deform_amp, phase_d, freq_d, tint_blend, rad_scale)."""
        if self.startup_phase is None:
            rr = c.r * s
            return rr, 0.0, 0.0, 0.0, 1.0, 1.0
        emb = self._embryos.get(id(c))
        if self.startup_phase == "scanning":
            if emb is None:
                return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            return emb.disp_r, emb.deform, emb.phase_d, emb.freq_d, 0.0, 0.0
        # Expanding:
        if emb is None:
            rr = c.r * s
            return rr, 0.0, 0.0, 0.0, 1.0, 1.0
        rr = emb.cur_wr * s
        target_wr = c.r
        rad_scale = emb.cur_wr / max(target_wr, 1e-6) if target_wr > 1e-6 else 1.0
        return rr, emb.deform, emb.phase_d, emb.freq_d, emb.tint_blend, rad_scale

    def _paint_startup_status(self, qp: QPainter, alpha: float) -> None:
        text, fraction = self._startup_status()
        if not text:
            return
        old = qp.opacity()
        qp.setOpacity(old * alpha)
        qp.setFont(self.font_small)
        qp.setPen(theme.color("text"))
        lh = self._text_height(self.font_small)
        y = max(8, round(self.height() - lh - 6))
        width = max(0, self.width() - 2 * self.MARGIN)
        if fraction is not None:
            qp.fillRect(self.MARGIN, y - 5, width, 3, theme.color("share_loading"))
            qp.fillRect(self.MARGIN, y - 5, round(width * fraction), 3, theme.color("text"))
        self._text(qp, QRectF(self.MARGIN, y, width, lh + 4),
                   Qt.AlignHCenter | Qt.AlignVCenter, text)
        qp.setOpacity(old)

    def startup_cluster_bounds(self) -> tuple[float, float, float, float] | None:
        """(x0, y0, x1, y1) screen bounds of visible embryonic cells, or None if empty."""
        if self.startup_phase is None or not self.clouds:
            return None
        s, ox, oy = self._fit()
        xs0, ys0, xs1, ys1 = [], [], [], []
        for c in self.clouds:
            rr, deform, *_ = self._startup_cell_visual(c, s)
            if rr < 0.5:
                continue
            cx = ox + c.x * s
            cy = oy + c.y * s
            eff = rr * (1.0 + deform)
            xs0.append(cx - eff)
            xs1.append(cx + eff)
            ys0.append(cy - eff)
            ys1.append(cy + eff)
        if not xs0:
            return None
        return min(xs0), min(ys0), max(xs1), max(ys1)
