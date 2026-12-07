"""Start the desktop app: one window from the start screen through the folder clouds.

``run_gui`` with a snapshot database opens it directly; without one it opens
the start screen (one tile per mounted drive plus a "Folder..." tile, the
:class:`IntroScreen` of ``duplitree.ui.intro``) and switches to the live-scan
/ cached-snapshot cloud view inside the same window when a drive or folder is
chosen.  A second launch detects the running
instance via ``QLocalServer`` / ``QLocalSocket`` (``duplitree-<user>``), brings
the existing window to the front, and exits.  A database that cannot be opened
prints the error to stderr and returns 2.
"""

from __future__ import annotations

import faulthandler
import getpass
import logging
import os
import queue
import re
import sqlite3
import sys
import threading
import time
from importlib import resources
from logging.handlers import RotatingFileHandler
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QGuiApplication, QIcon, QPalette
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

from duplitree import everything, platform
from duplitree.execute.migration import migrate_volumes
from duplitree.snapshot import (
    ScanCancelled,
    _is_junction,
    _skip_dir_name,
    default_worker_count,
    remember_entries,
    ro_uri,
    scan,
)
from duplitree.ui import reuse, shortcuts, style, theme
from duplitree.ui.cloud_loader import FolderScene, prepare_root
from duplitree.ui.cloud_startup import prepare_shallow_scene
from duplitree.ui.clouds import CloudView, RasterCloudView
from duplitree.ui.intro import IntroScreen


_log = logging.getLogger(__name__)
_diagnostic_handler: "_DiagnosticLog | None" = None


class _DiagnosticLog(RotatingFileHandler):
    """Keep faulthandler pointed at the current file across rotation."""

    def __init__(self, path: Path) -> None:
        super().__init__(path, maxBytes=1024 * 1024, backupCount=3,
                         encoding="utf-8", errors="backslashreplace")
        faulthandler.enable(self.stream, all_threads=True)

    def doRollover(self) -> None:
        faulthandler.disable()
        try:
            super().doRollover()
        except PermissionError:
            # Another running instance can hold the file open on Windows.
            pass
        finally:
            if self.stream is None:
                self.stream = self._open()
            faulthandler.enable(self.stream, all_threads=True)

    def close(self) -> None:
        with self.lock:
            if self.stream is not None:
                faulthandler.disable()
            super().close()

    def dump_stall(self, elapsed: float) -> None:
        with self.lock:
            _log.warning("UI stall %.1fs", elapsed)
            faulthandler.dump_traceback(file=self.stream, all_threads=True)


def _configure_diagnostics() -> _DiagnosticLog | None:
    global _diagnostic_handler
    if _diagnostic_handler is not None:
        return _diagnostic_handler

    path = platform.log_dir() / "duplitree.log"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = _DiagnosticLog(path)
    except OSError as exc:
        if sys.stderr is not None:
            print(f"cannot open diagnostic log: {exc}", file=sys.stderr)
        return None

    handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)s [%(process)d] %(message)s"))
    _log.addHandler(handler)
    _log.setLevel(logging.INFO)
    _log.propagate = False
    previous_sys_hook = sys.excepthook
    previous_thread_hook = threading.excepthook

    def log_exception(exc_type, exc_value, exc_traceback):
        _log.error("Uncaught exception", exc_info=(exc_type, exc_value, exc_traceback))
        if sys.stderr is not None:
            previous_sys_hook(exc_type, exc_value, exc_traceback)

    def log_thread_exception(args):
        _log.error("Uncaught exception in thread %s", getattr(args.thread, "name", "unknown"),
                   exc_info=(args.exc_type, args.exc_value, args.exc_traceback))
        if sys.stderr is not None:
            previous_thread_hook(args)

    sys.excepthook = log_exception
    threading.excepthook = log_thread_exception
    _diagnostic_handler = handler
    return handler


class _HangWatchdog:
    def __init__(self, handler: _DiagnosticLog) -> None:
        self.handler = handler
        self.last_heartbeat = time.monotonic()
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._watch, name="UI watchdog", daemon=True)
        self.thread.start()

    def heartbeat(self) -> None:
        self.last_heartbeat = time.monotonic()

    def _watch(self) -> None:
        reported_heartbeat = None
        while not self.stopped.wait(1):
            heartbeat = self.last_heartbeat
            elapsed = time.monotonic() - heartbeat
            if elapsed > 5 and heartbeat != reported_heartbeat:
                self.handler.dump_stall(elapsed)
                reported_heartbeat = heartbeat

    def close(self) -> None:
        self.stopped.set()
        self.thread.join()


def _report_error(message: str) -> None:
    if _diagnostic_handler is not None:
        _log.error(message)
    if sys.stderr is not None:
        print(message, file=sys.stderr)


def single_instance_name(user: str | None = None) -> str:
    """Per-user local-socket name ``duplitree-<user>``."""
    raw = user if user is not None else (getpass.getuser() or "user")
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("_") or "user"
    return f"duplitree-{safe}"


def bring_window_to_front(window: QWidget) -> None:
    """Restore, raise and activate an existing top-level window."""
    if window is None:
        return
    if window.isMinimized():
        window.setWindowState(
            (window.windowState() & ~Qt.WindowState.WindowMinimized)
            | Qt.WindowState.WindowActive
        )
    window.show()
    window.raise_()
    window.activateWindow()


class SingleInstanceGuard:
    """Single-instance guard over ``QLocalServer`` / ``QLocalSocket``.

    The first process acquires the server name and listens for activation pings;
    any second launch connects, sends a raise ping, and exits cleanly.
    """

    def __init__(self, name: str | None = None, on_activate=None) -> None:
        self.name = name or single_instance_name()
        self._on_activate = on_activate
        self._server: QLocalServer | None = None

    def set_activate_callback(self, callback) -> None:
        self._on_activate = callback

    def acquire(self) -> bool:
        """Return True if this process owns the instance; False if another is live."""
        if self._ping_existing():
            return False
        QLocalServer.removeServer(self.name)
        server = QLocalServer()
        server.newConnection.connect(self._handle_connection)
        if not server.listen(self.name):
            # Another process may have won the race between probe and listen.
            server.close()
            if self._ping_existing():
                return False
            _log.warning("Could not listen on single-instance socket %s: %s",
                         self.name, server.errorString())
            return True
        self._server = server
        return True

    def _ping_existing(self) -> bool:
        sock = QLocalSocket()
        sock.connectToServer(self.name)
        if not sock.waitForConnected(200):
            return False
        sock.write(b"RAISE\n")
        sock.flush()
        sock.waitForBytesWritten(200)
        sock.disconnectFromServer()
        return True

    def _handle_connection(self) -> None:
        server = self._server
        if server is None:
            return
        while server.hasPendingConnections():
            client = server.nextPendingConnection()
            if client is not None:
                # Do not wait for the payload: waiting on the socket (or
                # reading it) would block the UI thread for the whole time a
                # peer is slow to connect.  Dropping the socket is enough -
                # deleteLater() closes it with it.
                client.deleteLater()
        if self._on_activate is not None:
            self._on_activate()

    def release(self) -> None:
        if self._server is not None:
            self._server.close()
            self._server.deleteLater()
            self._server = None
            QLocalServer.removeServer(self.name)


def _scan_workers() -> int:
    """The filesystem walk threads: the ``scan_workers`` setting (0 = auto,
    the code's :func:`duplitree.snapshot.default_worker_count`)."""
    stored = shortcuts.load_settings().get(shortcuts.SCAN_WORKERS_KEY,
                                           shortcuts.SCAN_WORKERS_DEFAULT)
    try:
        workers = int(stored)
    except (TypeError, ValueError):
        workers = 0
    if workers <= 0:
        return default_worker_count()
    return min(workers, 64)


def _seed_top_folders(folder: str, limit: int = 500) -> list[str]:
    """Quick single-level directory listing on the scan thread so real
    top-level cells can emerge immediately before the full walk finishes.

    Only the cached-snapshot (black-screen startup) flow uses it: a fresh
    scan already lists the root once in prepare_shallow_scene, and a second
    listing there would just slow the instant live-scan window down."""
    names: list[str] = []
    try:
        with os.scandir(folder) as it:
            for i, entry in enumerate(it):
                if i >= limit:
                    break
                try:
                    if entry.is_symlink() or _is_junction(entry):
                        continue
                    if not entry.is_dir(follow_symlinks=False):
                        continue
                except OSError:
                    continue
                if _skip_dir_name(entry.name.lower()):
                    continue
                names.append(entry.name)
    except OSError:
        pass
    return names


def open_view(db_path: str | None = None, prepared: tuple[str, FolderScene] | None = None, *,
              raster: bool = False, parent=None) -> CloudView | RasterCloudView | None:
    """The cloud view of a snapshot database (or embryonic view when ``db_path`` is None)."""
    try:
        return (RasterCloudView if raster else CloudView)(db_path, prepared, parent)
    except sqlite3.Error as exc:
        _report_error(f"database error: {exc}")
        return None


def _style_window_black(window: QWidget) -> None:
    pal = window.palette()
    pal.setColor(QPalette.ColorRole.Window, theme.color("bg"))
    window.setPalette(pal)
    window.setAutoFillBackground(True)


def run_gui(db_path: str | None = None, plan_path: str | None = None, *,
            folder_path: str | None = None,
            instance_name: str | None = None) -> int:
    handler = _configure_diagnostics()
    _log.info("Starting %s (%s)", "snapshot view" if db_path else "start screen",
              "frozen" if getattr(sys, "frozen", False) else "source")
    watchdog = _HangWatchdog(handler) if handler is not None else None
    try:
        return _run_gui(db_path, plan_path, folder_path, watchdog, instance_name)
    finally:
        if watchdog is not None:
            watchdog.close()


def _run_gui(db_path: str | None, plan_path: str | None, folder_path: str | None,
             watchdog: _HangWatchdog | None,
             instance_name: str | None = None) -> int:
    if plan_path is not None:
        _report_error("the plan editor was removed; apply a plan with `duplitree tree --plan`")
        return 2
    if QApplication.instance() is None:
        # Keep the true device-pixel ratio so widgets and the GL framebuffer
        # agree at fractional scaling (125 %, 150 %); Spleen glyphs scale by
        # whole physical pixels inside the label renderer.
        QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication.instance() or QApplication(sys.argv[:1])

    guard = SingleInstanceGuard(instance_name)
    if not guard.acquire():
        _log.info("Another DupliTree instance (%s) is already running; brought it to front",
                  guard.name)
        return 0

    heartbeat = QTimer()
    if watchdog is not None:
        heartbeat.timeout.connect(watchdog.heartbeat)
        heartbeat.start(250)
    theme.load()
    style.apply(app)
    app.setWindowIcon(QIcon(str(resources.files("duplitree") / "assets" / "logo.png")))

    # Migrate the pre-rename .duplitree-quarantine folder of each volume to
    # .duplitree-bin in the background (never blocks the UI); every action
    # is logged.  execute() and undo() re-check their volume as well.
    threading.Thread(target=migrate_volumes, daemon=True,
                     name="DupliTree bin migration").start()

    window: QWidget | None = None
    view: CloudView | RasterCloudView | None = None
    scan_poll: QTimer | None = None
    stop_scan = threading.Event()
    try:
        if db_path is None:
            # Exactly ONE top-level window for the entire app lifecycle:
            # start screen -> instant live-scan view -> cloud view.
            window = QWidget()
            window.setWindowTitle("DupliTree")
            _style_window_black(window)
            guard.set_activate_callback(lambda: bring_window_to_front(window))
            stack = QVBoxLayout(window)
            stack.setContentsMargins(0, 0, 0, 0)
            raster_only = app.platformName() == "offscreen"
            view = open_view(None, parent=window, raster=raster_only)
            if view is None:
                return 2
            stack.addWidget(view)
            # The start screen stands up empty: its drive list is filled by
            # reset() every time it is shown (and never when a folder argument
            # launches straight into the scan).
            intro = IntroScreen(parent=window, drives=[])
            stack.addWidget(intro)

            prepared: queue.SimpleQueue = queue.SimpleQueue()
            scan_poll = QTimer(window, interval=16, timerType=Qt.TimerType.PreciseTimer)

            def window_size() -> tuple[int, int]:
                size = window.size()
                w = size.width() if size.width() > 100 else window.screen().size().width()
                h = size.height() if size.height() > 100 else window.screen().size().height()
                return w, h

            def prepare_snapshot(folder: str, width: int, height: int,
                                 target_view: CloudView | RasterCloudView,
                                 stop_event: threading.Event,
                                 scan_queue: queue.SimpleQueue,
                                 live_queue: queue.SimpleQueue) -> None:
                # The scan's own event and queues: a superseded scan (folder
                # switch or return to the start screen) sets its event, and every
                # publish and progress push is dropped so late updates from a
                # dying thread can never poison the scan that replaced it.
                def publish(kind: str, first=None, second=None) -> None:
                    if stop_event.is_set():
                        return
                    scan_queue.put((kind, first, second))

                def on_state(state: dict) -> None:
                    if not stop_event.is_set():
                        target_view.push_startup_state(state)

                try:
                    path, needs_scan = reuse.snapshot_for(folder)
                    if stop_event.is_set():
                        return
                    if not needs_scan:
                        # A cached snapshot takes the black-screen embryonic
                        # startup, which needs the top-level names up front:
                        # seed them.  A fresh scan must not pay for a second
                        # level-1 scandir here: prepare_shallow_scene lists
                        # the root itself for the live-scan window.
                        seed_names = _seed_top_folders(folder)
                        if seed_names and not stop_event.is_set():
                            target_view.seed_startup_folders(seed_names)
                    t0 = time.perf_counter()
                    phases_holder: dict[str, float] = {}

                    def on_phase(phase: str, frac: float, detail: dict | None = None) -> None:
                        if stop_event.is_set():
                            return
                        target_view.push_startup_phase(phase, frac, detail)
                        if detail and "phases" in detail:
                            phases_holder.update(detail["phases"])

                    if needs_scan:
                        # Instant main window: the real top-level folders are
                        # on screen (still zero-byte) before any scanner is
                        # even selected; they grow live as the scan streams
                        # its byte totals in.
                        t_shallow = time.perf_counter()
                        shallow = prepare_shallow_scene(folder, width, height)
                        if stop_event.is_set():
                            return
                        _log.info("Shallow scene ready in %.1f ms",
                                  (time.perf_counter() - t_shallow) * 1000)
                        publish("shallow", folder, shallow)
                        scanner, reason = everything.select_scanner(folder)
                        if stop_event.is_set():
                            return
                        _log.info("Scanning %s with %s: %s", folder, scanner, reason)
                        target_view.set_scanner("Everything"
                                               if scanner == "everything"
                                               else "file walk")
                        os.makedirs(os.path.dirname(path), exist_ok=True)

                        def run_scanner(name: str):
                            common = dict(
                                tree_progress=on_state,
                                progress_queue=live_queue,
                                stop=stop_event,
                                phase_progress=on_phase,
                            )
                            if name == "everything":
                                try:
                                    return everything.scan_with_everything(
                                        folder, path, **common)
                                except everything.EverythingError as exc:
                                    # The import failed (no export, wrong
                                    # volume, broken CSV): no snapshot was
                                    # written, so the walk can reuse the
                                    # path.  ScanCancelled still propagates.
                                    _log.warning(
                                        "Everything import failed (%s); "
                                        "falling back to the file walk",
                                        exc)
                                    if not stop_event.is_set():
                                        target_view.clear_startup_progress()
                                        target_view.set_scanner("file walk")
                            # RAM-first: the compact in-memory result is
                            # returned as soon as the walk finished; the
                            # database write then runs in a background
                            # thread (Snapshot.write_done).
                            return scan(
                                folder, path, workers=_scan_workers(),
                                background_write=True, **common)

                        snap = run_scanner(scanner)
                        if snap.write_done is not None:
                            if not snap.write_done.wait(timeout=300):
                                raise RuntimeError(
                                    "the snapshot database write "
                                    "did not finish")
                            if snap.write_error is not None:
                                raise snap.write_error
                        snap.close()
                        try:
                            with sqlite3.connect(ro_uri(path), uri=True) as con:
                                remember_entries(folder, con.execute(
                                    "SELECT COUNT(*) FROM entries").fetchone()[0])
                        except sqlite3.Error:
                            _log.debug("Could not count the snapshot entries", exc_info=True)
                    if phases_holder:
                        _log.info(
                            "Scan phases for %s: walk %.3f s, insert %.3f s, stats %.3f s, "
                            "index %.3f s, commit %.3f s",
                            folder,
                            phases_holder.get("walk", 0.0),
                            phases_holder.get("insert", 0.0),
                            phases_holder.get("stats", 0.0),
                            phases_holder.get("index", 0.0),
                            phases_holder.get("commit", 0.0),
                        )
                    _log.info("Snapshot ready: %s (%s %.3f s)", path,
                              "scan" if needs_scan else "reuse", time.perf_counter() - t0)
                    if stop_event.is_set():
                        return
                    t0 = time.perf_counter()
                    scene = prepare_root(path, width, height)
                    _log.info("Startup root layout prepared in %.1f ms",
                              (time.perf_counter() - t0) * 1000)
                    publish("final", path, scene)
                except ScanCancelled:
                    return
                except Exception as exc:
                    _log.exception("Could not prepare startup snapshot")
                    _report_error(f"scan error: {exc}")
                    publish("error")

            def poll_startup() -> None:
                if window is None or not window.isVisible():
                    scan_poll.stop()
                    app.quit()
                    return
                try:
                    kind, first, second = prepared.get_nowait()
                except queue.Empty:
                    return
                if kind == "shallow":
                    # The real window now shows the live-scan view; the scan
                    # keeps running, so the poll keeps running too.
                    view.enter_live_scan_view(first, second)
                    return
                scan_poll.stop()
                if kind == "error" or first is None:
                    app.exit(2)
                    return
                try:
                    if view.live_scan:
                        view.attach_live_snapshot(first, second)
                    else:
                        view.attach_startup_snapshot(first, second)
                except sqlite3.Error:
                    _log.exception("Could not attach the startup snapshot")
                    app.exit(2)
                    return

            def start_folder(folder: str) -> None:
                nonlocal stop_scan, prepared
                # Cancel any scan still running (a previous drive, or a folder
                # we drilled into): signal its own stop event, then give this
                # scan a fresh event and a fresh queue so the old thread's late
                # messages can never leak into the new scan's poll.
                stop_scan.set()
                stop_scan = threading.Event()
                prepared = queue.SimpleQueue()
                view.begin_startup_scan(folder)
                live_queue = view.startup_live_queue
                view.setFocus()
                w, h = window_size()
                threading.Thread(
                    target=prepare_snapshot,
                    args=(folder, w, h, view, stop_scan, prepared, live_queue),
                    name="Snapshot scan", daemon=True,
                ).start()
                scan_poll.start()

            def open_chosen(folder: str) -> None:
                # The start screen faded out: hand the window over to the view.
                intro.hide()
                view.show()
                start_folder(folder)

            def show_drives() -> None:
                nonlocal stop_scan, prepared
                # The Home hook: cancel the running scan the same way, release
                # the view's folder handles and rest on the start screen.
                stop_scan.set()
                stop_scan = threading.Event()
                prepared = queue.SimpleQueue()
                scan_poll.stop()
                view.leave_folder()
                view.hide()
                intro.reset()
                intro.show()
                intro.setFocus()

            view._on_open_folder = start_folder
            view._on_return_to_drives = show_drives
            intro.folder_chosen.connect(open_chosen)

            scan_poll.timeout.connect(poll_startup)
            # The layout has no size hint: a 0x0 window never maximizes on Windows.
            window.resize(window.screen().availableGeometry().size() * 0.8)
            if folder_path is not None:
                # Straight into the scan: the intro never stands up.
                intro.hide()
                window.showMaximized()
                start_folder(folder_path)
            else:
                # The start screen is live before the event loop runs: the
                # drive tiles stand at once, no animation in between.
                view.hide()
                intro.reset()
                window.showMaximized()
                intro.setFocus()
        else:
            view = open_view(db_path)
            if view is None:
                return 2
            window = view
            guard.set_activate_callback(lambda: bring_window_to_front(window))
            window.showFullScreen()

        _log.info("Entering the Qt event loop")
        return app.exec()
    finally:
        stop_scan.set()
        if scan_poll is not None:
            scan_poll.stop()
        heartbeat.stop()
        # Close the embedded view before the window: its loader, timers and
        # snapshot handle must be released before the instance guard goes
        # (an embedded view that is never closed left its loader running).
        if view is not None:
            view.close()
        if window is not None:
            window.close()
        guard.release()
