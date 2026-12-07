# Pitfalls

Growing list of technical findings. Append only; one entry per finding, with evidence (file:line, log line or a
reproduced error). Header per entry: `**Author:** <agent> (<model-id>), YYYY-MM-DD · verified|unverified`
(worker entries stay `unverified` until reviewed). Rules that must hold for every task belong in `AGENTS.md`.

## Qt / UI

### Folder actions must preserve the clicked path

`QAction.triggered` carries a boolean. A callback such as `lambda path=folder_path: open_folder(path)`
can receive the checked flag in place of its default argument. Capture the path in a zero-argument
closure. Exercise the action with `trigger()` and assert the receiving method got the selected folder.

### Stylesheet beats `setFont`
**Author:** claude (claude-opus-5-5), 2026-12-02 · verified
The app stylesheet sets `* { font-family: Spleen 6x12; font-size: 12px }`, so `widget.setFont(...)` is silently
ignored (the context menu stayed 12 px). Use `style.use_font(widget, px)`, which sets the `spleen` property matched
by `*[spleen="16"]`. Evidence: `duplitree/ui/cloud_input.py` context menu (`use_font(menu, 16)`), headless check
"Spleen 6x12 12 px" -> "Spleen 8x16 16 px".

### Blocking work on the Qt main thread -> "not responding" (AppHangB1)
**Author:** claude (claude-opus-5-5), 2026-12-02 · verified
`folder_chosen` ran `scan()` inline on the main thread; Windows logged AppHangB1 for Duplitree.exe after 5 s.
Scans, DB queries and layout belong in worker threads; the main thread only swaps prepared data.
Evidence: `tmp/night/22-report.md` (watchdog stack `snapshot.py:199 _walk` <- `app.py:187 start`).

### Label/glyph caches are keyed per frame
**Author:** claude (claude-opus-5-5), 2026-12-02 · verified
`cloud_labels.py` caches label blit positions and glyph images (`cloud_label_cache`, `group_label_cache`, `_glyphs`).
A new per-label colour or text must be part of the cache key, or stale glyphs are drawn.
Evidence: `duplitree/ui/cloud_labels.py` `_paint_group_labels` and `_cloud_label_part`.

### Cloud view settings and the simulated clock are shared

`SettingsDialog` updates `MAX_CLOUDS`, `FILE_BUDGET`, `DENSITY`, and `MIN_DUPE` in
`clouds.py` at runtime. Loader and duplicate methods read those live settings.
Frame tools patch `clouds.time.monotonic` so they reach all the mixins through the shared
`time` module.

### PySide6 `QColor` HSL and hashing quirks
**Author:** oc (qwen3.8-27b-mtp3), 2026-12-02 · unverified
The binding has no `hslLightness()` (AttributeError, task 25 `cloud_loader.label_color`).
`getHslF()` returns h in 0..1, but `QColor.fromHslF(h, s, l)` also takes 0..1 — feeding it
degrees/0..255 values silently yields black (`fromHslF(200.0, 128.0, 184.0).name() == '#000000'`);
`QColor.fromHsl(deg, 0..255, 0..255)` is the degrees/8-bit form. `QColor` is **unhashable**
(`set.add(QColor(...))` raises TypeError), so cache keys must carry `color.rgba()` (int) and
the painter resolves the ink from it. `QColor(int_rgba, alpha)` does not exist either — build
the alpha variant as `QColor(c.red(), c.green(), c.blue(), 200)`. Evidence: reproduced in a
headless probe during task 25; fix in `duplitree/ui/cloud_loader.py` (`label_color`) and
`duplitree/ui/cloud_labels.py` (`_label_ink`, `_glyphs` halo).

### Delivered dot positions already include the subfolder offset
**Author:** oc (qwen3.8-27b-mtp3), 2026-12-02 · unverified
The loader bakes each dot's group offset into `d.x`/`d.y` at delivery
(`cloud_loader.py` `run()`: `d.x += g.x; d.y += g.y`, then `g.dots = []`), so a
dot's world position is `c.x + d.x + d.px` (see `cloud_motion.py::_dot_pos`)
and the group offset must **not** be added a second time — `d.g` is only the
membrane-constraint index. Evidence: task 29's search fly-to target
(`cloud_search.py::_search_target_of`) double-counted the bubble offset on the
first implementation, shifting a group's cells by the whole bubble; reproduced
as the ±px camera-centre error before the fix.

### `__new__`-built Qt widgets: `rect()` is refused and a `QMenu` needs a real parent
**Author:** oc (qwen3.8-27b-mtp3), 2026-12-02 · unverified
A view built with `CloudView.__new__(CloudView)` (no Qt parent, no platform
show) cannot be asked for `QWidget.rect()`: shiboken raises `AttributeError`
for the C++-only method. Tests must shadow it with `view.rect = lambda: QRect(0, 0, w, h)`
before any paint runs. A `QMenu` constructed **with** such a view as its parent
crashes or mis-parents; create it parentless and `exec` it manually. A fake
`QPainter` for paint assertions also must accept `QBrush`, `QColor` and bare
`Qt.NoBrush` in `setBrush`/`setPen` — `theme.tint(name, alpha)` returns a
`QColor`, and the app paints with both brushes and raw colours. Evidence:
task 30's panel tests reproduced all three failures before the fix
(`tests/test_ui_nav_polish.py`).

### The `key` local of `Loader._run` spans the whole job body - never shadow it
**Author:** oc (qwen4-35b-a3b), 2026-12-06 · unverified
The loader job's delivery-cache key tuple lives in a local named `key`
(`cloud_loader.py`: set at the top of the job, written ~250 lines later at
`self._cache[key] = ...`). A loop variable with the same name inside the job
body silently redirects the cache write: 120c's version-series pass assigned
`key = _version_key(...)`, so deliveries cached under the key `None`, every
later job missed the cache and re-rolled the RNG phases. Evidence: 4 failures
of `tests/test_loader_cache.py` (cache key printed as `None`), fixed by
renaming the loop variable to `vkey`. Any new temporary in `Loader._run`
needs a distinct name.

## GPU / OpenGL

### No GL window on the real GPU or iGPU in automated runs
**Author:** claude (claude-opus-5-5), 2026-12-02 · verified
Unattended GL launches hung or crashed the session. Tests: `QT_QPA_PLATFORM=offscreen`. Real launches (app, exe
smoke test): `QT_OPENGL=software` (Mesa `opengl32sw.dll`, bundled by the PyInstaller build).
Evidence: `tmp/night/22-report.md` (software GL verification table).

### Offscreen + software GL creates no context at all here
**Author:** oc (qwen3.8-27b-mtp3), 2026-12-02 · unverified
On this machine `QT_QPA_PLATFORM=offscreen` + `QT_OPENGL=software` fails to create any GL
context: `QOffscreenSurface` + `QOpenGLContext.create()` fails for 3.3/3.2/3.0/2.1, and a
plain `QOpenGLWidget` never runs `initializeGL` (its `paintGL` fallback code runs instead,
`view.gpu` stays `None`). Consequence: offscreen frame captures (task 21/25 compare frames)
exercise the **QPainter fallback only** — a GLSL change is never compiled in an automated
run, so syntax is only checked by `py_compile`-level care plus the fallback mirror.
Evidence: `tmp/night/25-probe-path.py` prints `view.gpu is None: True`.
**Real GL without a window:** drop `QT_QPA_PLATFORM=offscreen` and keep only
`QT_OPENGL=software`: a `QOffscreenSurface` + 3.3 compatibility `QOpenGLContext` + FBO then
compiles and runs the real shaders on llvmpipe (`tools/record_frames.py` does exactly this).
Any `gpu.py` change must pass such a run, because `initializeGL` catches every exception and
silently drops to QPainter: task 90 shipped `prog.enableTextureUnits()`, `QOpenGLTexture()`
without an image and `setMinFilter()`, none of which exist in PySide6 (use
`QOpenGLTexture(QImage, DontGenerateMipMaps)`, `setMinMagFilters()`), and all tests stayed
green. A texture used by the shader must be bound in `CircleRenderer.begin()` every pass:
QPainter reuses texture unit 0 between native-painting blocks.

### Warming a hidden GL child before creating its native parent can leave the window black

On Windows with Qt software OpenGL, a hidden `QOpenGLWidget` warmed before its top-level
widget has a native window can return a valid framebuffer and still composite as solid
black. A minimal widget that paints green reproduced the mismatch. Create the top-level
native window before warming the child. Keep the preloader over that same window until
the opaque scene has painted and the top-level composition has returned. Verify the
visible desktop as well as `grabFramebuffer()`. Evidence: `tmp/night/36-report.md`.

### Snap label positions using actual DPR

Round glyph magnification to whole physical pixels, but use the actual framebuffer DPR
for image metadata and anchor snapping. Pass a `QPointF` to `drawImage` so fractional
logical positions reach QPainter. At DPR 1.5 the rounded-DPR implementation had 3,435
different pixels in a 448 × 32 label. The corrected image matched the raster reference,
including an odd-width row. Evidence: `tmp/night/36-probe.py`.

### Point circles and preview progress

Zero and sub-epsilon radii are points. Keep them out of the front-chain ring so a
zero-radius edge cannot divide by zero. Consume progress counters independently of the
preview pack so a geometry failure cannot lose the next update or the handoff.

### Theme colors are cached QColor objects

Use `theme.tint(name, alpha)` for a translucent derivative. Mutating the object from
`theme.color(name)` can change other callers' colors. The startup progress fill shares
its color with the bubble rim, so the transparent gradient stop made the bar invisible.
The regression samples the painted progress pixels.

### The backdrop FBO key must hold every shader input baked into it

`bg_key` in `cloud_paint.py` decides when the cached backdrop is re-rendered. Anything the
shaders read during the bake (uniforms like `motion`, not only row data) belongs in it. With
`motion` missing, toggling motion kept the old bake until an unrelated key change, then the
whole scene's speckle field snapped in one frame (~90K px; `tmp/night/101-report.md`).

## Filesystem (Windows)

### Publishing a first SQLite snapshot

Two writers can both observe a missing destination before either commits.
Stage each first scan in its own exclusively created file, close SQLite,
flush the main file and publish with a no-replace rename. An error handler
that unlinks the destination can erase the winning scan. A filename prefix
also cannot establish ownership of a neighbouring file. Existing SQLite
files need an in-place transaction even when their only schema object is a
view. The competing-publication, view-only and process-exit tests in
`tests/test_rust_snapshot.py` cover these cases.

### SQLite connection lifetime and Windows file signatures

A SQLite connection used as a context manager commits or rolls back a transaction. The loader
uses `contextlib.closing` so its worker explicitly releases the file when it exits. Windows
`os.fstat` and `os.stat` can report different `st_ctime_ns` for the same open file. Duplicate
verification compares device, inode, size and `st_mtime_ns` across both calls.

### `os.DirEntry.stat()` has no file identity on Windows
**Author:** claude (claude-opus-5-5), 2026-12-02 · verified
`DirEntry.stat()` comes from the directory listing: `st_ino` and `st_nlink` are 0. Hard-link detection needs
`os.stat(path)`, which opens the file: do it only for candidates, never per file in the scanner.

### Hard links are not duplicates
**Author:** claude (claude-opus-5-5), 2026-12-02 · verified
NTFS hard links share `(st_dev, st_ino)`; they use the space once. The duplicate view reported "5 groups, 8.5 GB
redundant" in `D:\ComfyUI_windows_portable`, all hard links (0 B real). Matching by name also missed renamed
identical copies (`sam_vit_h.pth` = `sam_vit_h_4b8939.pth`). Evidence: `fsutil hardlink list`; fix in
`tmp/night/24-hardlinks.md`.

## Tests

### Timing test flakes under parallel CPU load
**Author:** claude (claude-opus-5-5), 2026-12-02 · verified
`tests/test_ai_schemes.py::test_five_schemes_on_10k_files_under_one_second` fails while another job (Codex,
a scan) loads the CPU and passes alone. Re-run it alone before treating a failure as real.

### pytest summary line disappears when piped/redirected on Windows
**Author:** oc (qwen3.8-27b-mtp3), 2026-12-02 · unverified
With `python -m pytest -q tests 2>&1 | ...` (PowerShell) or `> log 2>&1`, the final
`862 passed in ...` line can be missing from the captured output — the log ends at the
`[100%]` progress line. The run itself is fine; trust the **exit code** (0 = all passed,
1 = failures), e.g. `pytest.main([...])` returns `ExitCode`. Evidence: task 25 full-suite
runs, `tmp/night/run25-full.log` (ends at 100 %, exit 0).

### `sqlite3.Connection` has no `closed` and refuses monkeypatched attributes
**Author:** oc (qwen3.8-27b-mtp3), 2026-12-02 · unverified
A `sqlite3.Connection` is a C-extension type: it has no `.closed` attribute
(`AttributeError`, `Did you mean: 'close'?`) and instance attributes are
read-only, so `view.con.execute = spy` fails with `AttributeError: read-only`.
Track liveness with your own flag; to spy on the view's scene connection in a
test, wrap the connection object itself (a proxy with `execute` plus
`__getattr__` forwarding to the real one) and assign it to `view.con`.
Evidence: task 29's `_SearchWorker` crashed on `con.closed` at runtime; the
"typing runs no SQL on the main thread" test needed the proxy
(`tests/test_ui_search.py::test_typing_runs_no_sql_on_the_main_thread`).

### pytest 9.2: `-q` omits the final summary line even to a plain file redirect; use `-v`
**Author:** oc (qwen3.8-27b-mtp3), 2026-12-02 · unverified
Beyond the pipe case above: with pytest 9.2.0, `python -m pytest -q tests 1> out.txt`
ends `out.txt` at the `[100%]` progress line with **no** `N passed in ...` line at all
(it is not a PowerShell artefact), while the same run with `-v` prints the header,
per-test lines and the summary even when redirected. If a run must yield a count
line (reports, runners), run `-v` and read the last line; otherwise trust the exit
code. Evidence: task 30 — `tmp/night/30-suite.out` (`-q`, no summary, exit 0) vs
`tmp/night/30-suite-v.out` (`-v`, summary present).

## Orchestration (runner scripts)

### `ps -ef | grep` matches the full script path
**Author:** claude (claude-opus-5-5), 2026-12-02 · verified
Runners wait with `grep -q "[r]un[678].sh"`; the pattern matches anywhere in the path, so a script named
`tmp/night/exe/run8.sh` also blocks them. Name scripts deliberately and check the waits.

### Write runner scripts with the Write tool, not `sed` templates
**Author:** claude (claude-opus-5-5), 2026-12-02 · verified
A `sed` with `#` as delimiter turned the pattern line of a runner into a pipeline (`[r]24/run10.sh|[r]23/run10.sh|...`);
bash executed it and started duplicate runners. Write each runner in full and list runners
(`ps -ef | grep "[r]un"`) after every start.

### Worker run ends silently after a malformed tool call
**Author:** claude (claude-opus-5-5), 2026-12-02 · verified
OpenCode/Qwen sometimes prints a tool call as plain text (`<tool_call><function=shell>...`) instead of calling the
tool; the session then ends with no report, and the runner starts the next package. Check every package for its
`NN-report.md` before trusting the chain. Evidence: `tmp/night/run10.log` (package 20, 12:26).

## Task 38 findings

### Whole-pixel Spleen scaling at fractional DPR inflates logical text dimensions
**Author:** agy (gemini-4-neon-high), 2026-12-02 · unverified
At DPR 1.5, rounding Spleen glyph scale to `k = round(1.5) = 2` physical pixels keeps strokes even, but makes every
rendered `QImage` `k / dpr = 4/3` (1.333x) wider and taller in logical pixels than raw `QFontMetrics` reports.
Elision, line spacing, header columns, legend advance, and cloud label collision checks must all multiply by
`_glyph_ratio()` (`round(dpr) / dpr`), or header, legend, and neighbour labels overlap at 150 % scaling.
Evidence: `tmp/night/36-accept-150-cloud.png` vs `tmp/night/38-150-4.png`, fixed in `duplitree/ui/cloud_labels.py`.

### Half-open SQLite path intervals must sort by `group.path + "/"`
**Author:** agy (gemini-4-neon-high), 2026-12-02 · unverified
ASCII `'-'` (45) and `'.'` (46) sort before `'/'` (47). Sorting subfolder groups by `group.path` puts `Top/a` before
`Top/a-2` and `Top/a.b`, even though `Top/a.b/` sorts before `Top/a/`. Walking gap intervals `[low, group.path + "/")`
then scans `Top/a-2` and `Top/a.b` twice (once in the loose bucket, once in their own group). Sort by `group.path + "/"`
so the half-open intervals `(g + "/", g + "0")` are strictly ordered and disjoint.
Evidence: `duplitree/ui/cloud_loader.py` `_extension_counts`, regression test in `tests/test_ui_colors_preloader.py`.

### SQLite Python UDFs hold the GIL on every row; handle simple names in pure SQL
**Author:** agy (gemini-4-neon-high), 2026-12-02 · unverified
Calling a registered Python `file_extension` UDF across 500K+ rows acquires the GIL on every row inside SQLite.
Extracting extensions for 0-dot and 1-dot filenames with SQLite `instr`/`substr`/`lower` and falling back to the Python
UDF only for multi-dot or leading-dot names keeps the GIL released for >99 % of rows.
Evidence: `duplitree/ui/cloud_loader.py` `_EXT_SQL`.

### Software GL native/QPainter handoff stall and `grabFramebuffer()` readback cost
**Author:** agy (gemini-4-neon-high), 2026-12-02 · unverified
Under Mesa llvmpipe (`QT_OPENGL=software`) at 2560x1440, resuming `QOpenGL2PaintEngineEx` (`QPainter.drawImage`) after
instanced native GL draws without `glFinish()` triggered a ~170 ms deferred tile stall on the first frame, and calling
`grabFramebuffer()` on every intermediate warm-up slice added ~35–50 ms of 14.7 MB `glReadPixels` overhead. Calling
`glFinish()` at `CircleRenderer.end()` on software renderers, warming shaders during `warm_view`, budgeting cold glyph
uploads (`MAX_NEW_GLYPHS`), and stepping intermediate startup frames with `makeCurrent()/paintGL()/doneCurrent()`
dropped max `paintGL` from 484.7 ms to 64–76 ms and max UI timer gap from 491.7 ms to 67–74 ms.
Evidence: `tmp/night/38-before.log` vs `tmp/night/38-report.md`, `duplitree/ui/gpu.py`, `duplitree/ui/app.py`.

### Parallel walk: caller's `batch_queue.get(timeout)` crashes on slow directory enumeration
**Author:** oc (qwen3.8-27b), 2026-12-03 · unverified
`_walk_parallel`'s caller loop used `batch_queue.get(timeout=0.2)` without handling `queue.Empty`: a single directory
whose scandir takes longer than 200 ms (e.g. a root with hundreds of thousands of loose entries) crashed the whole
parallel scan. Separately, a worker thread that died from an unexpected exception was never detected, so the caller
could hang forever waiting for its missing batch. Fixed in this run: the caller retries on `Empty` and fails fast only
on a flagged abort/stop; each worker now sets `abort` (and logs) on any exception.
Evidence: `queue.Empty` traceback from `tmp/night/41b-smoke-ui.py` (120k loose files at the root), fixed in
`duplitree/snapshot.py` `_walk_parallel`, regression tests `test_parallel_walk_survives_slow_directory_enumeration`
and `test_parallel_walk_flags_a_worker_failure` in `tests/test_snapshot.py`.

### ScanView tests: wall-clock `PREVIEW_INTERVAL` vs. the synthetic `_now` clock
**Author:** oc (qwen3.8-27b), 2026-12-03 · unverified
`ScanView.push()` rate-limits layout rebuilds with **wall-clock** time (`time.monotonic() >= self._next_preview`),
while test pumps advance the physics clock via `v._tick(v._now + 0.016)` without any real time passing. Two pushes
made within 0.18 s of real time therefore only rebuild the layout once, and the second state is silently dropped —
bubbles keep the stale layout and assertions on `v._bubbles`/geometry fail in ways that look like product bugs.
Monkeypatch `scanview.PREVIEW_INTERVAL` to 0 (or reset `v._next_preview`) before pumping several states.
Evidence: reproduced in `tests/test_ui_scanview.py::test_push_drains_the_live_queue_and_keeps_the_newest_state`
(stale `("dir","b")` bubble, missing `("dir","c")`), `duplitree/ui/scanview.py` `push()`.

### `push()` preview throttle dropped the final `scan_done` state
**Author:** oc (qwen3.8-27b), 2026-12-03 · unverified
`ScanView.push()` rate-limits layout rebuilds with a wall-clock preview throttle (0.18 s). When the final
`scan_done` state arrived within the same throttle window as an earlier push, the last state was silently
dropped and the intro kept the stale overview (bubbles never settled, `set_final` saw missing progress).
Fixed: `push()` resets `self._next_preview = 0.0` when `scan_done` is set, so the final state always
re-queues layout and progress.
Evidence: `duplitree/ui/scanview.py` `push()` (throttle bypass on `scan_done`),
`tests/test_ui_scanview.py::test_scan_done_sets_every_folder_to_full` (second push inside the throttle
window, layout still rebuilt).

### PySide6 6.12 `QWheelEvent` constructor: no `QEvent.Source` / `QInputEvent.Device`
**Author:** oc (qwen3.8-27b), 2026-12-03 · unverified
Synthesizing a wheel event in tests fails with the pre-6.7 signatures: the 6.12 constructor is
`QWheelEvent(pos, globalPos, pixelDelta, angleDelta, buttons, modifiers, phase, inverted, source)` with
`QPoint` deltas and a `Qt.MouseEventSource` `source` (the *synthesized-mouse* enum) — `Qt.InputEventSource`
and `QEvent.Source`/`QInputEvent.Device` do not exist, so the wheel test was built from the 6.12 binding
signature instead of guessing.
Evidence: `tests/test_ui_scanview.py` wheel-zoom test, `duplitree/ui/scanview.py` `wheelEvent()`.

### `ScanView.screen_circles()` output is time-dependent; tests must snapshot at identical times
**Author:** oc (qwen3.8-27b), 2026-12-03 · unverified
`screen_circles()` adds per-bubble orbit jitter evaluated at `self._now`, so two calls at different times
return different positions even with identical layout state. Comparing a zoomed and an unzoomed snapshot taken
at different `_now` values produced spurious mismatches that looked like a zoom bug. Pin `v._now` to the
same value before each snapshot.
Evidence: `duplitree/ui/scanview.py` `screen_circles()` (orbit jitter at `self._now`), wheel-zoom test in
`tests/test_ui_scanview.py`.

### "No black frame" pixel checks need off-background coverage, not luminance
**Author:** oc (qwen3.8-27b), 2026-12-03 · unverified
The theme background (`theme.color("bg")`) is pure black, so a luminance-based "black frame" check flags
every healthy frame of the (dark-themed) intro. The 41c acceptance harness instead measures the fraction of
sampled pixels that differ from the background colour: an unpainted buffer is 0.0, any painted frame
(bubbles, chrome, clouds) is clearly above it.
Evidence: `tmp/night/41c-accept.py` `frame_coverage()`; first quick run reported `black 0.826` on a
healthy 25-43 %-coverage frame.

### Parallel walk published no progress states during a level wave
**Author:** oc (qwen3.8-27b), 2026-12-03 · unverified
The `_walk_parallel` writer folded the progress counters only when a level wave completed
(`replay` after `done[wave] == known[wave]`), so `tree_progress` and the ~10 Hz `LiveProgress` queue
stayed silent for the whole duration of the wave in flight. On a tree where one level wave runs for
10–30 s (a `D:\` level wave of hundreds of thousands of directories), every live signal — entry
counts, per-folder sizes, the intro's approach and dust fill — froze in place. Fix: the writer folds
each arriving directory batch live (`_ProgressCounters.feed` → per-entry `_fold_entry`), so the
`PROGRESS_INTERVAL` marks and the queue states stream through the wave; the fold is commutative (sums,
`setdefault` registrations, max-depth updates), so batch arrival order cannot change the counters, and
`replay` only advances the done flags and fixes the next wave's enumeration set.
Evidence: `duplitree/snapshot.py` `_walk_parallel` / `_ProgressCounters`; `tmp/night/41c-accept2.log`
(fog_avg 0.95 / fill_avg 0.05 constant from 2 s to 99.7 s, entries flat at 996,000 from 12 s to 30 s);
`tests/test_snapshot.py::test_walk_parallel_streams_states_while_a_level_is_listed`.

### Pre-seeded `False` done flags made the mid-scan done flip a no-op
**Author:** oc (qwen3.8-27b), 2026-12-03 · unverified
Both walks registered a folder in `top_done` / `sub_done` with `False` as soon as it was listed, and
`note_done` only marks a folder done when `name not in done_map` — so a registered folder could never
flip to `True`: every `top_done` / `sub_done` value stayed `False` for the whole scan (only the forced
end-of-scan pass set them all to `True`). The UI's done-driven signals (fill on completion, the "more"
bubble, click-on-done) were therefore dead until `scan_done`. Fix: do not pre-seed `False` at
registration; an absent entry means "not done yet", and the guard now works as documented (a folder
flips done once the frontier passes its span; file-only folders right after their level-2 pass).
Evidence: `duplitree/snapshot.py` `_fold_entry` / serial `_walk` registration branches vs `_note_done`;
`tmp/night/41c-accept.log` (19 of 20 top bubbles stuck in the back for the full 99.7 s scan).

### Frontier-ratio progress: flat inside a level wave, and 1.0 for unlisted folders
**Author:** oc (qwen3.8-27b), 2026-12-03 · unverified
Two traps in `_folder_progress`'s frontier ratio (`(level − 2 + wave-share) / top_depth`,
`duplitree/ui/scanview.py`): (1) with only the level/depth ratio the value is constant while one level
wave runs, so two acceptance frames landing inside the same wave show zero movement — fixed by
interpolating the in-wave share from the state's `top_wave` map (per top folder, the fraction of its
directories of the level in flight that have reported); (2) a folder whose own listing has not arrived
yet has `top_depth == 0`, and `(level − 1) / max(1, depth)` evaluates to 1.0 for it — unscanned
folders appeared fully done (fill 0.95 already at 2 s); the ratio now applies only once the span is
known (`depth >= 2`), otherwise the sub-done fallback reports 0.
Evidence: `tmp/night/41c-accept2.log` (2 s: fog min/avg 0.00/0.05, fill_avg 0.95);
`tests/test_ui_scanview.py::test_folder_progress_interpolates_the_wave_in_flight`.

### Frontier span-ratio saturated at the frontier; a target ratchet froze the bubbles
**Author:** oc (qwen3.8-27b), 2026-12-03 · unverified
Two coupled design traps in `_folder_progress` (`duplitree/ui/scanview.py`): (1) reporting a top
folder's progress as a ratio of its *revealed* span -- `(level - 2 + in-wave share) / top_depth` --
saturates the bubble of every folder that still grows: on a tree with deep top folders the revealed
`top_depth` advances in lockstep with the frontier (12 s into a `D:\` scan: level 8 / top_depth 8,
ratio ~0.75-1.0 although the folder may stretch to depth 2000), so all ~20 top bubbles looked nearly
complete by 12 s (fog_avg 0.07) and the far-back-swirling acceptance check failed. A folder whose
span is still unknown (`top_depth == level`) must not get a completion ratio: its bubble stays in a
far-back band (`GROWTH_BAND`) moved only by the frontier depth and the global in-wave share
(`wave_frac`, added to the progress state for this), and only once the span is known
(`top_depth < level`) does the honest last-wave ratio `(depth - 1 + in-wave share) / depth` take
over -- it starts above the band, so the growing-into-approach transition is an advance, never a
retreat. (2) The naive fix for such target discontinuities -- ratcheting the per-tick target to its
own maximum -- freezes the bubble: the band target exceeds its own previous wave's end value by only
~0.4 % per wave, so once ratcheted the eased progress never moves again and the check "fill grows
between 12 s and 30 s" cannot pass. Monotonicity must be a property of the progress function itself,
not a clamp on the target.
Evidence: `tmp/night/41c-accept3.log` (12 s: fog_avg 0.07 / fill_avg 0.93, "far-back swirling
early" FAIL, against the expected ~0.4 / ~0.6); `tmp/night/41c-depth-probe.py` (D:\ level-8 wave at
12 s and 30 s; Coding 4.4M entries / max depth 2007);
`tests/test_ui_scanview.py::test_folder_progress_back_band_and_last_wave`;
`tests/test_snapshot.py::test_progress_counters_report_live_states_and_wave_shares` (wave_frac).

## Task 45 findings

### Global theme state leaks between UI tests under load (full-suite flake)
**Author:** oc (qwen3.8-27b), 2026-12-03 · unverified
The full suite occasionally fails in `tests/test_ui_theme.py::test_changed_field_is_applied_by_color`
or `tests/test_ui_folder_colors.py::test_bytes_beat_file_count_for_the_dominant_category` (the
failure value is a WCAG label colour computed at runtime, e.g. `#54b674`; both tests pass in
isolation and on immediate re-run, so it is load/timing-dependent, not deterministic). The theme
state is process-global: `CloudView.__init__` calls `theme.load()` (`duplitree/ui/clouds.py:130`)
and `apply_theme` calls `theme.set(t)` (`duplitree/ui/clouds.py:416`); the per-file
`restore_theme` / `restore_state` fixtures (`tests/test_ui_theme.py:48`,
`tests/test_ui_folder_colors.py:41`, `tests/test_ui_clouds_logic.py:96`) snapshot
`theme.current()` at setup time, so pollution that arrives *after* setup is never restored, and
`tests/test_ui_folder_colors.py:188` installs a custom theme mid-test. Under extra CPU load (a
heavy UI test file running alongside in the same pytest process) Qt event cleanup is delayed and
a test's theme change can bleed into the next file. Task 45 did not touch theme code; the fix
belongs in the fixtures (e.g. an autouse per-test theme reset) rather than in the victim tests.
Evidence: task 45 runs — 1 failed full run out of 4 completed ones
(`tmp/night/45-full-suite.log` green; the failed run's victims listed above); bisection showed the
failures disappear when the co-running UI test files or `tests/test_everything.py` are excluded
(`tmp/night/45-flake-run1.log` green).


## Task 50 findings

### Off-screen or minimised Windows `QOpenGLWidget` suppresses `WM_PAINT`, stalling `paintGL`-only GPU pre-uploads
**Author:** agy (gemini-4-neon-high), 2026-12-03 · unverified
On Windows, moving a `QOpenGLWidget` completely off-screen (`x = -10000` in automated software-GL captures) or minimising its top-level window suppresses `WM_PAINT`, so `self.update()` stops invoking `paintGL()`. Gating the startup expansion solely on `_rows_pending() == False` while pre-uploading GPU dot slots only inside `paintGL()` deadlocked the transition at `"Preparing view … 100 %"` once the last `grabFramebuffer()` returned. Stepping `_preupload_gpu_dots()` inside `makeCurrent() / doneCurrent()` from `CloudStartup.step_startup()` whenever `_startup_data_attached and _rows_pending() and gpu is not None and isValid()` guarantees GPU slot uploads complete even when `WM_PAINT` is suppressed.
Evidence: first run of `tmp/night/50-accept.py` (`Preparing view … 100 %` stalled for >150 s after `File cells loaded in 6.99 s`), fixed in `duplitree/ui/cloud_startup.py:553-568`.

### Creating `entries_parent_id` after bulk insert cuts `D:\` SQLite save time and unlocks a separate `index` phase
**Author:** agy (gemini-4-neon-high), 2026-12-03 · unverified
Splitting `_SCHEMA_STATEMENTS` into `_SCHEMA_TABLES` and `_SCHEMA_INDEXES` (`_SCHEMA_STATEMENTS = _SCHEMA_TABLES + _SCHEMA_INDEXES` for backwards compatibility) and executing `CREATE INDEX entries_parent_id ON entries (parent_id)` after `_flush_entries` and `_store_stats` inside the same single atomic transaction kept the database schema identical while completing the 5.13 M-entry `D:\` save in 27.8 s (`insert 16.016 s, stats 3.411 s, index 2.493 s, commit 5.885 s`) with continuous progress reporting (`3 % .. 100 %`) via `phase_progress` and `conn.set_progress_handler`.
Evidence: `duplitree/snapshot.py:208-246,1549-1653`, `duplitree/everything.py:1084-1122`, `tmp/night/50-accept.log`.

### `_flush_entries(conn, entries)` must preserve its 2-arg call path for monkeypatched rollback tests
**Author:** agy (gemini-4-neon-high), 2026-12-03 · unverified
`tests/test_snapshot.py:333` monkeypatches `snapshot._flush_entries` with a 2-argument `flaky_flush(conn, entries)` stub to simulate a mid-write operational error. Calling `_flush_entries(conn, entries)` with only 2 positional arguments whenever `phase_progress is None and stop is None` keeps the rollback test passing while allowing optional `on_progress` and `stop` parameters for live scans.
Evidence: `duplitree/snapshot.py:1572-1583`, `tests/test_snapshot.py:329-353`.

## Task 51 findings

### Scene glyph budget (`MAX_NEW_GLYPHS`) starves hover tooltip and info-box text on cold hover frames
**Author:** agy (gemini-4-neon-high), 2026-12-03 · unverified
`paintGL` armed `self.text_deadline = self.TEXT_BUDGET` (`MAX_NEW_GLYPHS = 12`) across the whole frame. On the first frame after hovering into a zoomed subfolder with many large files, `_paint_file_labels` spent all 12 cold glyph slots before `_paint_info` and `_paint_tip` ran, so `_glyphs()` returned `_glyph_blank` and painted empty dark boxes for both the tooltip and bottom-left info panel. Clearing `self.text_deadline = 0.0` before the chrome overlay stage guarantees interactive tooltips and headers always render on frame 1.
Evidence: first capture of `tmp/night/51-05-hovered-zoom.png` (empty boxes) vs fixed capture (`122 text rects, 0 overlaps`), fixed in `duplitree/ui/cloud_paint.py` `paintGL`.

### Software GL (`QT_OPENGL=software`) zoomed hover latency: FBO static-layer cache and `QPixmap` glyph blits
**Author:** agy (gemini-4-neon-high), 2026-12-03 · unverified
At 2560x1440 under Mesa llvmpipe, re-rasterizing 154 membranes + 16 visible clouds (~11.5K instances) + ~100 `QImage` glyph blits took 86.96 ms/frame median (88.33 ms p95) on zoomed hover. Caching backdrop + non-hovered clouds + static dust/specks into an offscreen `QOpenGLFramebufferObject` (`glBlitFramebuffer`: 0.55 ms), moving `lighter()` HSV math from `_FRAG` to `_VERT` with `d2` early discard and `DUST` rim `atan` guard, and blitting cached glyphs via `QPixmap` (~3x faster than `QImage` in `QOpenGL2PaintEngineEx`: 1.48 ms vs 4.44 ms per 100 blits) cut `paintGL` to 15.39 ms median / 16.67 ms p95.
Evidence: `tmp/night/51-bench-hover.py`, `tmp/night/51-capture.py`, `duplitree/ui/gpu.py`, `duplitree/ui/cloud_paint.py`, `duplitree/ui/cloud_labels.py`.

## Task 55 findings

### The Everything export has no mtime better than whole-second local time
**Author:** oc (qwen3.8-27b), 2026-12-03 · unverified
`es.exe` exports dates with `-date-format 1` as locale-independent local ISO-8601
(`2026-01-02T03:04:05`) — the most precise and unambiguous form the client
offers: there is no epoch, no UTC/offset output, and no sub-second resolution.
Consequences: (1) a filesystem mtime with a fractional second is truncated,
so an Everything-imported entry's mtime can differ from the disk
`st_mtime` (and from the filesystem walk's full-precision mtime) by up to
one second — comparisons between the two scanners must use a ~1 s tolerance
(the parity test compares `pytest.approx(w_mtime, abs=1.0)`); (2) the local
time carries no offset, so a wall time repeated at a DST transition is
ambiguous; (3) years outside the platform's convertible range (e.g. `0001`
raises `OSError` from `datetime.timestamp()` on Windows) degrade to the
unknown mtime 0.0 in `_parse_mtime` instead of failing the import.
Evidence: `duplitree/everything.py` module notes (lines 36–42) and
`_parse_mtime` (lines 777–800); `tests/test_everything.py::test_scan_rows_equal_the_walk_on_a_generated_tree`
(1 s mtime tolerance), `::test_scan_bad_mtime_values_do_not_fail_the_import`.

## Task 65 findings

### A `DisconnectNamedPipe` in the server `finally` poisons the client's remaining reads on a byte pipe
**Author:** oc (qwen3.8-27b), 2026-12-04 · unverified
Calling `DisconnectNamedPipe` on the instance handle right after writing the response severs the client's side before it has drained the buffered response: the client's pending `ReadFile` then returns `ERROR_NO_DATA` (233) with an *empty* buffer (0 bytes read) instead of the data, so the frame arrives all-zero and the client rejects it as a "malformed response". Closing only the instance handle (`CloseHandle`) keeps the already-written bytes available on the client side, and every read succeeds — the server loop must never disconnect after writing. On this host (Win11 24H2 build 26300, Python 3.14, pywin32 312) an exact-size `ReadFile` on a well-formed byte pipe returns the data normally; a 233/empty buffer means the connection is gone. A client reader must treat 233-with-data as "take the bytes, continue" and 233-empty as connection loss (short read).
Evidence: `tmp/night/probe65i.py` (A/B: disconnect = 6/6 broken round trips vs close-only = 0/6), `duplitree/mft/service.py:1107-1115` (close-only `finally` of the accept loop), `duplitree/mft/client.py:315-345` (frame reader).

### pywin32 312 `ConnectNamedPipe` returns plain values (0 / 535 / 997) and raises for other codes
**Author:** oc (qwen3.8-27b), 2026-12-04 · unverified
`win32pipe.ConnectNamedPipe(h, None)` (312's `MyConnectNamedPipe`) returns plain `0` (ERROR_SUCCESS) when a real client connects, plain `535` (ERROR_PIPE_CONNECTED) or `997` (ERROR_IO_PENDING) in other normal cases, and raises `pywintypes.error` only for other codes (e.g. 536). A `_connect` that treats `0`/`535` from the returned value *or* from a raised `exc.winerror` as success is correct; `if not hr: continue` alone is not. Note: the 65b server no longer uses `win32pipe.ConnectNamedPipe` — it drives an overlapped `ConnectNamedPipe` through kernel32/ctypes and waits on the operation's event in short slices, polling the `threading.Event` stop flag, so no dummy-connect wake is needed: a `stop()` is seen within one 50 ms slice and the pending connect is cancelled with `CancelIoEx`.
Evidence: probe v4 S1–S3 (no client = blocks; real RW client = 0 at ~1.0 s; dummy 7-arg `CreateFile` = 0 at ~1.0 s), `duplitree/mft/service.py:815-828` (`_overlapped_connect`).

### Windows normalizes specific pipe/file access rights through the generic mapping — a specific-rights ACE cannot admit the client
**Author:** oc (qwen3.8-27b), 2026-12-04 · unverified
A pipe open with specific rights (`FILE_READ_DATA | FILE_WRITE_DATA | SYNCHRONIZE` = 0x100003) is denied (win32 5 at `CreateFileW`) when the DACL ACE grants exactly 0x100003, but succeeds when the ACE is `FILE_GENERIC_READ | FILE_GENERIC_WRITE` (0x12019F): the access check expands the requested specific rights to the implied generic set and maps it back, so a writable pipe client effectively requires the full 0x12019F. Consequence: no DACL can grant a principal pipe write access without also setting the `0x4` (FILE_APPEND_DATA) bit in the ACE — harmless on a pipe, no privilege implied (it is *not* WRITE_DAC, which is 0x40000). The production SDDL is `D:(A;;GA;;;SY)(A;;BA)` (SYSTEM + local Administrators only, `service.py:129`): standard users are denied by design and the scanner then falls back to the Everything / filesys walk, and remote sessions are barred because no ACE matches a remote SID while the client additionally verifies the pipe's owner SID (`client.py:223-235`) — the `PIPE_REJECT_REMOTE_CLIENTS` creation flag is deliberately not used (this build rejects it, see below). A SDDL test should assert exactly those two ACEs, not the absence of individual bits (`tests/test_mft.py:1048-1060`).
Evidence: `tmp/night/probe65n.py` (4-case ACE/req table: specific ACE + specific open = DENIED, generic ACE + specific open = OK), `duplitree/mft/service.py:775-813` (`_create_pipe` security-attribute build), `tests/test_mft.py:1048-1060`.

### `CreateNamedPipeW` on this build rejects nonzero `dwPipeAccess` and `PIPE_REJECT_REMOTE_CLIENTS` (win32 87)
**Author:** oc (qwen3.8-27b), 2026-12-04 · unverified
On Win11 24H2 (build 26300; Python 3.12 and 3.14 alike, pywin32 and ctypes alike — a kernel-level quirk, not a marshalling artifact), `CreateNamedPipeW` fails with error 87 whenever `dwPipeAccess` is nonzero (the access type goes in `dwPipeMode`, `dwPipeAccess=0`), and fails with 87 whenever `dwPipeMode` contains `PIPE_REJECT_REMOTE_CLIENTS` (0x800) regardless of the other bits. Bisected empirically: `dwPipeMode=PIPE_ACCESS_DUPLEX` with `dwPipeAccess` 0/1/6 works, 2/3 → 87; every `dwPipeMode` containing 0x800 → 87; buffer sizes never mattered. The service therefore creates the pipe with `dwPipeMode = PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED` (+ `FILE_FLAG_FIRST_PIPE_INSTANCE` on the first instance, which works) and `dwPipeAccess=0`, and the remote-session bar rests on the production SDDL (no ACE matches a remote SID) plus the client's owner-SID check. `FILE_FLAG_FIRST_PIPE_INSTANCE` on the anchor instance is the anti-squat claim: if another process owns the name, creation fails and the server serves nothing.
Evidence: `tmp/night/t65b_pipe_probe9.py` / `t65b_pipe_probe10.py` (mode/access bisection table), `duplitree/mft/service.py:775-813`.

### `WaitForMultipleObjects` from ctypes is rejected with win32 87 on this machine
**Author:** oc (qwen3.8-27b), 2026-12-04 · unverified
On this host, `WaitForMultipleObjects` called through ctypes fails with error 87 for *every* prototype shape (no argtypes, `c_uint32`/`c_int` `bWaitAll`, `POINTER(c_void_p)` array, `c_long` array) and even through a raw `GetProcAddress` + `WINFUNCTYPE` pointer — while `WaitForSingleObject` through the same ctypes callables works, and CPython's own C module (`_winapi.WaitForMultipleObjects`) works. Identical behaviour on Python 3.12 and 3.14, so it is a machine-level quirk (something on this box rejects `WaitForMultipleObjects` invocations from Python code, letting C-extension calls through), not a Python bug. The pipe server therefore waits on each overlapped operation's event in 50 ms `WaitForSingleObject` slices and checks the `threading.Event` stop flag between slices (`service.py:_PipeOp._wait`); a stop is seen within one slice and the pending I/O is cancelled with `CancelIoEx`. The client side already used single-handle waits only, so it was unaffected. Do not "fix" this back to `WaitForMultipleObjects`: it breaks the real-pipe tests on this box.
Evidence: `tmp/night/t65b_pipe_probe14.py`…`t65b_pipe_probe19.py` (prototype matrix + `_winapi` control), `duplitree/mft/service.py:706-760`.

### A `continue` inside a `try` with a `finally` skips the code after the `try` in the same iteration
**Author:** oc (qwen3.8-27b), 2026-12-04 · unverified
The 65b pipe accept loop had its per-conversation logic in a `while True` body where every early exit (`stalled read`, `oversized request`, `invalid request`) used `continue` inside a `try` whose `finally` closed the pipe instance — the instance-rotation line *after* the `try` was then skipped, so the next conversation called `ConnectNamedPipe` on the already-closed instance handle, got an error, and the loop exited silently: the pipe name vanished for good while the process lived on, and clients retried win32 2 until timeout. A trace (`tmp/night/t65b_pipe_probe21.py`) showed `connect(<closed handle>) -> False` with no `create(first=False)` in between. The conversation logic now lives in `PipeServer._conversation()`, which returns rotate/wind-down, so no path can skip the rotation. General rule: after a `try/finally` that mutates state, never rely on `continue` to reach the next loop step's setup code.
Evidence: `tmp/night/t65b_pipe_probe21.py` (traced create/connect/close sequence), `duplitree/mft/service.py:1045-1104` (`_conversation`), `:1105-1136` (`run`).

### The pipe wire protocol is a 4-byte little-endian length prefix + JSON in both directions
**Author:** oc (qwen3.8-27b), 2026-12-04 · unverified
The client's `read_frame` reads a 4-byte little-endian length and that many bytes (`client.py:315-330`); the server must prefix *every* frame it writes with the same header — including the `{"error": "invalid request"}` reply. Writing raw JSON makes the client parse the first four JSON bytes as a length (e.g. 1886331515) and reject the frame. Request and response share the same framing; the server's per-page response cap (`MAX_RESPONSE_PAGE_BYTES`) bounds the *encoded row/event pieces* only, the small constant frame heads ride along — a guard that raises when the base frame exceeds a tiny cap (tests monkeypatch it to 5 bytes) breaks the server thread on the first `changes` request.
Evidence: `duplitree/mft/service.py:1045-1082` (framed writes in `_conversation`), `:886-931` (`_rows_page`/`_events_page`), `duplitree/mft/client.py:315-345`.

### USN / MFT layout ground truth on this machine (SDK 10.0.26100.0)
**Author:** oc (qwen3.8-27b), 2026-12-04 · unverified
`FILE_ID_BOTH_DIR_INFO` is a **WinBase.h** struct (SDK 10.0.26100.0, ~line 9175) — the WDK `wm/ntddfs.h` is *not* installed here: `EndOfFile`@40, `AllocationSize`@48, `FileAttributes`@56, `FileId`@96, `FileName`@104, 8-byte aligned, minimum header 104 bytes. `READ_USN_JOURNAL_DATA_V0` is exactly 40 bytes: start USN i64@0, `ReasonMask` u32@8, `ReturnOnlyOnClose` u32@12, `Timeout` LARGE_INTEGER@16, `BytesToWaitFor` LARGE_INTEGER@24, `JournalId` u64@32, no trailing padding. A 96-byte NT4 volume buffer reads at @40/@44/@48/@52. And NTFS file references pack as `(sequence << 48) | FRN` (low 48 bits = FRN, high 16 = slot sequence): the kernel *echoes the exact 64-bit reference you requested*, so a fabricated reference (e.g. the old `(frn << 16) | 1` in `_read_sizes`, or test fixtures packing `(frn << 16) | seq`) can never match and `file_record` silently returns `None`. Build `refs` from the journal records' own `rec.ref` (last per FRN wins).
Evidence: `C:\Program Files (x86)\Windows Kits\10\Include\10.0.26100.0\um\WinBase.h:9175-9191`, `duplitree/mft/usn.py:280-310` (record parse), `:780-828` (`file_record`), `duplitree/mft/service.py:251` (`_META_FRN_LIMIT` - FRN < 16 are metafiles, skipped from the index and from `add_events`).

## Task 118 findings

### Never restart a camera blend from the current camera (velocity kink); blend the goal with a zero-slope weight instead
**Author:** oc (qwen4-35b-a3b), 2026-12-06 · unverified
A retarget that re-blends from the camera's current position keeps position continuous but not velocity: the implied speed jumps on the first frame after the retarget, a visible kink. Keep blending the original start and glide the *goal* instead, with a weight that has zero slope where the retarget arms (and at the flight's end), so the camera velocity stays continuous. Evidence: `tmp/night/118-report.md` section 2.3 (the old wholesale `_zoom_target` replacement kinked the camera at every delivery), fixed by task 118a in `duplitree/ui/cloud_motion.py` (`_retarget_zoom` arms once per flight at the landing's eased progress; `_fit` glides `goal0 -> goal1` with `_smooth((u - u_r) / (1 - u_r))`, zero slope at `u_r` and at `u = 1`); `tests/test_ui_zoom_final.py::test_retarget_flight_has_no_worse_camera_jump_than_plain` samples the frame-to-frame jumps, and the task 118c bench puts the flight's per-frame maxima mid-flight, never at a phase boundary (`tmp/night/118c-run-a.log`).

## Task 129 findings

### Root-stage wall cushion/clamp must respect target clearance on `height - FOOT`
**Author:** agy (gemini-4-neon-high), 2026-12-07 · unverified
At root (`has_ring=False`), `fit_clouds` packs the bottom-most cloud tangent to `y = height - FOOT` (0 px clearance above the footer bound). Applying fixed `WALL_PAD = 12 px` / `WALL_HARD_MIN = 4 px` inside `height - FOOT` fights that cloud's spring target, holding it ~5.7 px above home so `_is_sim_settled()` never triggers. Cap each wall margin by the body's own target clearance (`_effective_wall_margins`) so ring siblings (`RING_EDGE_PAD = 14 px`) keep the full 12/4 px cushion while root clouds still clamp strictly inside `height - FOOT` and settle to `0.000000 px`.
Evidence: `tests/test_ui_zoom_final.py::test_go_out_reverses_to_exact_parent_layout_and_depth2_restores_ring` (`5.67 px` error before fix -> `0.000000 px` after), `duplitree/ui/cloud_motion.py`.

### Mutating live `Cloud.r` on the UI thread races `Loader`'s `content_radius` cache key and concurrent hull growth can overlap active homes
**Author:** agy (gemini-4-neon-high), 2026-12-07 · unverified
Two coupled hazards when animating `Cloud` radii during navigation on a real snapshot (`tmp/bench_scan_D.sqlite`): (1) `_sync_bodies_to_clouds()` writes the animated radius into `c.r`, which the background `Loader` reads for `content_radius = cloud.r if cloud.root_cloud else None` (`cloud_loader.py:920`), causing cache misses and 61.9 px root-return drift; handing `self.loader.scene` / `jobs` pristine `dataclasses.replace(c, r=c._base_r, x=c.hx, y=c.hy)` copies in `_install_folder(..., keep_bodies=True)` restores 100 % cache hits and `0.000000 px` exact return; (2) when multiple clouds grow their `hull` in one folder (`D:\ -> Coding`: `LLAMA Bench` 544 -> 1126, `Krita` 197 -> 260), a later loader delivery's `homes` computed before the earlier growth can place homes inside a grown neighbour so pairwise repulsion locks the simulation at static equilibrium (`74.7 px` off target); calling `separate_cloud_homes()` on `grew` guarantees >= 2.2 px active clearance (`> REPEL_PAD = 1.0 px`) so every body settles cleanly in ~1.4 s. Also clear `self.links` immediately in `_start_zoom_in` / `_start_ring_switch` before replacing `self.clouds` or `_paint_links` raises `IndexError` on snapshots with duplicates.
Evidence: `tmp/night/129-capture.py` on `tmp/bench_scan_D.sqlite`, `duplitree/ui/clouds.py`, `duplitree/ui/cloud_layout.py`, `duplitree/ui/cloud_motion.py`, `tests/test_ui_zoom_final.py`.

## Task 132 findings
- The loader prefetches the current scene's subfolders into its delivery cache when idle (`_next_job`):
  a prefetch job (`idx == PREFETCH`) must deliver nothing (no `out`, rows or homes), uses the same
  `k`/`total` formula as `open_folder` so the keys match, and is interrupted by a SQLite progress
  handler the moment real work (new gen, queued job, scene request) arrives.
- Ring-sibling cells live only in the cached backdrop: the backdrop key carries each ring cloud's
  `dots` identity, and a probe that never repaints shows them empty (paint at least twice).
