# Duplitree AI: agent rules

Shared by every agent working in this repo (Claude Code via `CLAUDE.md`, OpenCode, Codex). Keep it short; details
live in `README.md`, `docs/architecture.md` and `packaging/BUILD.md`.

## What it is
Desktop cleanup tool (PySide6, Python >= 3.12) that shows a folder archive as clouds of folders and file cells,
finds duplicate candidates and turns actions into an undoable plan. Everything reads a read-only SQLite
**snapshot** (`duplitree/snapshot.py`); only plan execution (`duplitree/execute/`) touches the disk, with journal,
quarantine and byte-verified undo.

## Layout
- `duplitree/` core: `snapshot.py` (scanner), `everything.py` (voidtools es.exe scanner), `dupes.py`, `analysis.py`,
  `folderdupes.py`, `similar.py`, `hygiene.py`, `proposals.py`, `stats.py`, `report.py`, `plan.py`, `execute/`
  (including `binview.py`), `cli.py` (entry `duplitree`).
- `duplitree/ui/`: `app.py` (startup, scan thread), `intro.py` (folder choice), `gpu.py` (GL renderer),
  `theme.py` (all colours), `style.py` (Spleen bitmap font), `reuse.py` (snapshot reuse),
  `proposal_dialog.py` (review dialog + Folder info tab), `bin_dialog.py`.
- `clouds.py` — `CloudView`, scene setup, and timer tick.
- `cloud_loader.py` — scene data and background snapshot loading.
- `cloud_layout.py` — circle sizing and packing.
- `cloud_motion.py` — navigation, camera transitions, and physics.
- `cloud_paint.py` — frame rendering, sprites, and GPU row uploads.
- `cloud_labels.py` — glyph caches, labels, and overlays.
- `cloud_dupes.py` — fingerprinting, duplicate links and actions.
- `cloud_input.py` — mouse, keyboard, and context menu.
- `tests/` pytest; `tools/` benches and debug probes; `packaging/` PyInstaller exe build.

## Commands
- Tests: `.venv/Scripts/python.exe -m pytest -q -n auto --dist loadfile tests -m "not slow and not service" 2>&1 | tail -15` (during feature work run only the relevant `tests/test_*.py` files with `-n auto --dist loadfile`; save the full suite for the final check).
- Exe: `packaging/build_exe.ps1` (see `packaging/BUILD.md`); output `dist/Duplitree/Duplitree.exe`.
- App log: `%LOCALAPPDATA%\Duplitree\logs\duplitree.log` (watchdog dumps all threads on UI stalls > 5 s).

## Hard rules
- **No GL window on the real GPU in automated runs.** Tests and probes run headless (`QT_QPA_PLATFORM=offscreen`);
  any real launch (app, exe smoke test) uses `QT_OPENGL=software`.
- **One way, no junk:** no fallbacks, alternative backends, env switches, compatibility shims or "legacy" paths.
  When code is replaced, delete the old code and its tests in the same package. A missing dependency is a hard
  error, never a silent fallback.
- **Speed, responsiveness, short code:** the smallest change that works; no new layers, managers or abstractions;
  no code blow-ups. Delete code where you can.
- **UI thread never blocks:** scans, DB queries and layout run in worker/loader threads; the main thread only
  paints and swaps prepared data (a blocking scan caused the "not responding" hang).
- **Colours only via `theme.color(...)`**, fonts only via `style.use_font(widget, px)`: the app stylesheet
  (`* { font: Spleen 6x12 }`) overrides a plain `setFont`. Keep Spleen; draw text at whole pixels.
- **Snapshot schema and scan results stay stable** unless the task says otherwise.
- Code, UI, comments and docs in English. No commit unless the user asks.

## Pitfalls
Technical findings live in `PITFALLS.md` (grep it for the area you touch). Add new findings there, not here;
this file stays short.

## Workflow (orchestrated builds)
- Task specs: `tmp/night/NN-<topic>.md`, reports `tmp/night/NN-report.md`, runner scripts and logs in `tmp/night/`.
- Chain plan / timesheet: `timesheet.md` (repo root).
- Builders: local OpenCode worker, Codex, agy; reviews by Codex/agy, final check by the orchestrator.
