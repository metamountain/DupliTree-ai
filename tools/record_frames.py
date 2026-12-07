"""Record the cloud view frame by frame, headless, on software OpenGL (CPU, never the GPU).

The real CloudView renders into an offscreen framebuffer through Qt's bundled Mesa llvmpipe
(`opengl32sw.dll`); the view's clock is simulated at a fixed frame rate.  Runs are
repeatable: the loader's random phases and dust specks come from a seeded RNG, the view's
own timer is stopped so only the recorder calls `_tick()`, and the still phase starts only
after every folder has loaded, its files have finished fading in and no loader or
fingerprint result is pending.  A script of steps drives it: settle, still frames, zoom
into the biggest folder, zoom back out.  Each run writes into a fresh directory and never
deletes files of earlier runs:

  <out>/run-YYYYmmdd-HHMMSS/frames/NNNN.png   every recorded frame (or every n-th)
  frames.csv           frame, step, changed pixels, mean absolute RGB diff to the previous frame
  flicker.png          still phase (motion off): how often each pixel changed (bright = often);
                       written even for a clean run (then all black)
  summary.txt          renderer and GPU path, worst frame-to-frame jumps per step,
                       flicker pixel count

The run aborts with exit 1 if a settle phase hits its 30 s deadline (printed and reported
as "INCOMPLETE") or if GL_RENDERER is not the Mesa llvmpipe software driver.  The FPS
overlay is suppressed while recording, so a static scene is judged on scene pixels only;
render times stay in frames.csv.

Usage:
  .venv/Scripts/python.exe tools/record_frames.py --db tmp/bench_scan_D.sqlite --out tmp/frames
Options: --size 1280x800  --fps 60  --still 60  --only-still  --png-every 1  --seed 1

--size also fixes the folder packing: the view reports that size as its own visible size,
so the root and every later navigation pack against the recording size instead of the
host monitor.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import random
import sys
import time as _time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PySide6.QtCore import QCoreApplication, QSize, Qt, QTimer  # noqa: E402
from PySide6.QtGui import QImage, QOpenGLContext  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402


class SimClock:
    """Simulated monotonic clock for the recorded view and its mixins."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


def to_array(img: QImage) -> np.ndarray:
    if img.isNull():
        raise RuntimeError("offscreen OpenGL framebuffer unavailable")
    img = img.convertToFormat(QImage.Format_RGB32)
    w, h = img.width(), img.height()
    buf = np.frombuffer(img.constBits(), dtype=np.uint8, count=img.sizeInBytes())
    return buf.reshape(h, img.bytesPerLine())[:, : w * 4].reshape(h, w, 4)[:, :, :3].copy()


def fresh_run_dir(parent: Path) -> Path:
    stamp = _time.strftime("run-%Y%m%d-%H%M%S")
    suffix = 0
    while True:
        candidate = parent / (f"{stamp}-{suffix}" if suffix else stamp)
        try:
            candidate.mkdir(parents=True)
        except FileExistsError:
            suffix += 1
        else:
            return candidate


def gl_strings(view) -> tuple[str, str]:
    ctx = view.context()
    if ctx is None or not ctx.isValid():
        return "(no context)", ""
    view.makeCurrent()
    if QOpenGLContext.currentContext() != ctx:
        return "(no current context)", ""
    try:
        gl = ctx.extraFunctions()
        renderer, version = gl.glGetString(0x1F01), gl.glGetString(0x1F02)
        renderer = renderer if isinstance(renderer, str) else (renderer.decode() if renderer else "")
        version = version if isinstance(version, str) else (version.decode() if version else "")
        return renderer, version
    finally:
        view.doneCurrent()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", default="tmp/frames")
    ap.add_argument("--size", default="1280x800")
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--still", type=int, default=60, help="frames of the still (flicker) phase")
    ap.add_argument("--only-still", action="store_true", help="skip the zoom steps")
    ap.add_argument("--png-every", type=int, default=1, help="write every n-th frame as PNG (0 = none)")
    ap.add_argument("--seed", type=int, default=1, help="RNG seed for cloud phases and dust specks")
    ap.add_argument("--look", default="colour", choices=("colour", "mono"),
                    help="scene look to record (mono: black and white cells with "
                         "Bayer ordered-dither levels)")
    ap.add_argument("--mono-dirt", type=float, default=None,
                    help="override theme.mono_dirt (mono membrane greyscale dirt scale)")
    args = ap.parse_args()

    QCoreApplication.setAttribute(Qt.AA_UseSoftwareOpenGL)
    app = QApplication([])
    from duplitree.ui import clouds, theme

    class SizedView(clouds.CloudView):
        """A CloudView whose packing sees the requested recording size.

        CloudView.__init__ opens the root folder while the widget is still hidden, when
        open_folder() would measure the host monitor instead.  Reporting the requested
        size as the widget's visible size keeps the root and every later navigation
        packed for the recording size.

        ``look`` is set before __init__ runs so _bind_db hands it to the loader
        before the worker starts: no loader job can race the flag."""

        def __init__(self, db: str, size: QSize, look: str = "colour"):
            self.rec_size = size
            self.look = look
            super().__init__(db)

        def isVisible(self) -> bool:
            return True

        def size(self) -> QSize:
            return self.rec_size

    random.seed(args.seed)          # clouds.Loader draws its phases and specks from the module RNG
    clock = SimClock()
    clouds.time.monotonic = clock.monotonic
    w, h = (int(v) for v in args.size.split("x"))
    view = SizedView(args.db, QSize(w, h), look=args.look)
    if args.mono_dirt is not None:
        view.apply_theme(dataclasses.replace(theme.current(), mono_dirt=args.mono_dirt))
    view.resize(w, h)
    for timer in view.findChildren(QTimer):      # the recorder drives _tick() itself
        timer.stop()
    view._paint_fps = lambda qp: None            # the FPS/ms overlay would count as flicker
    dt = 1.0 / args.fps
    out = fresh_run_dir(Path(args.out))
    (out / "frames").mkdir()

    rows: list[tuple] = []
    state = {"n": 0, "prev": None}
    problems: list[str] = []
    still_line = ""
    gl_renderer = gl_version = "(no frames recorded)"

    def frame(step: str) -> np.ndarray:
        clock.now += dt
        app.processEvents()
        view._tick()
        t0 = _time.perf_counter()
        img = view.grabFramebuffer()
        render_ms = (_time.perf_counter() - t0) * 1000
        a = to_array(img)
        prev = state["prev"]
        if prev is not None and prev.shape == a.shape:
            diff = np.abs(a.astype(np.int16) - prev.astype(np.int16))
            # changed pixels: any channel moved by more than 8;
            # mean_diff: mean absolute difference over all RGB channels
            changed, mean = int((diff.max(axis=2) > 8).sum()), float(diff.mean())
        else:
            changed, mean = -1, 0.0
        n = state["n"]
        rows.append((n, step, changed, mean, render_ms))
        if args.png_every and n % args.png_every == 0:
            img.save(str(out / "frames" / f"{n:04d}.png"))
        state["n"], state["prev"] = n + 1, a
        return a

    def busy() -> bool:
        return (view.zoom is not None or view.morph is not None
                or view._pending_nav is not None)

    def settled() -> bool:
        """Everything is loaded and at rest: the fades are over and no loader or
        fingerprint result is pending (a late one would start a new fade or links)."""
        if busy() or not all(c.loaded for c in view.clouds):
            return False
        if not view.results.empty() or view.loader.jobs.qsize():
            return False
        if view.print_q.unfinished_tasks or view.prints_new:
            return False
        return all(clock.now - c.loaded_t > view.FILES_IN_S for c in view.clouds)

    def settle(step: str, limit_s: float = 30.0) -> bool:
        """Frames until `settled()`; one grace round afterwards so a loader job that
        finished between the checks cannot land during the still phase.  False if the
        deadline passes first."""
        end = _time.perf_counter() + limit_s
        while _time.perf_counter() < end:
            try:
                frame(step)
            except RuntimeError as exc:
                problems.append(str(exc))
                return False
            if settled():
                _time.sleep(0.1)
                frame(step)
                if settled():
                    return True
        print(f"INCOMPLETE: settle deadline ({limit_s:.0f} s) reached in step {step!r}")
        problems.append(f"settle deadline in step {step!r}")
        return False

    def finish(code: int) -> int:
        with open(out / "frames.csv", "w", encoding="utf-8") as f:
            f.write("frame,step,changed_px,mean_diff,render_ms\n")
            for r in rows:
                f.write(f"{r[0]},{r[1]},{r[2]},{r[3]:.3f},{r[4]:.1f}\n")
        lines = [f"frames: {len(rows)}  size: {w}x{h}  gpu path: {view.gpu is not None}"]
        if problems:
            lines.append("INCOMPLETE: " + "; ".join(problems))
        if still_line:
            lines.append(still_line)
        lines.append(f"GL_RENDERER: {gl_renderer}")
        lines.append(f"GL_VERSION: {gl_version}")
        for step in dict.fromkeys(r[1] for r in rows):
            sr = [r for r in rows if r[1] == step and r[2] >= 0]
            if not sr:
                continue
            worst = sorted(sr, key=lambda r: -r[3])[:3]
            lines.append(f"{step:8s} n={len(sr):4d}  mean diff avg {np.mean([r[3] for r in sr]):.2f}  "
                         f"worst: " + ", ".join(f"#{r[0]} {r[3]:.2f}" for r in worst))
        (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
        view.close()
        return code

    if not settle("load"):
        gl_renderer, gl_version = gl_strings(view)
        return finish(1)
    gl_renderer, gl_version = gl_strings(view)
    if not ("llvmpipe" in gl_renderer.lower() or "software" in gl_renderer.lower()):
        print(f"INCOMPLETE: software renderer missing, GL_RENDERER is {gl_renderer!r}")
        problems.append(f"GL_RENDERER is {gl_renderer!r}, not llvmpipe")
        return finish(1)

    # Still phase without motion: anything that changes from the fresh baseline is flicker.
    motion = view.motion
    view.motion = False
    base = frame("still")
    flick = np.zeros(base.shape[:2], np.int32)
    for _ in range(args.still):
        a = frame("still")
        flick += (np.abs(a.astype(np.int16) - base.astype(np.int16)).max(axis=2) > 8)
    view.motion = motion
    still_line = (f"still phase ({args.still} frames, motion off): "
                  f"{int((flick > 0).sum())} pixels changed at least once")
    # Always written: a clean run leaves a black heatmap, never the previous run's.
    m = (255 * flick / max(int(flick.max()), 1)).astype(np.uint8)
    rgb = np.ascontiguousarray(np.stack([m, m // 2, np.zeros_like(m)], axis=2))
    QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).save(str(out / "flicker.png"))

    if not args.only_still:
        target = max((c for c in view.clouds if c.id is not None), key=lambda c: c.r, default=None)
        if target is not None:
            parent = view.folder_id
            view.navigate(target.id)
            if not settle("zoom-in"):
                return finish(1)
            for _ in range(30):
                frame("inside")
            view.navigate(parent)
            if not settle("zoom-out"):
                return finish(1)
            for _ in range(30):
                frame("back")

    return finish(0)


if __name__ == "__main__":
    os.environ.setdefault("QT_OPENGL", "software")
    sys.exit(main())
