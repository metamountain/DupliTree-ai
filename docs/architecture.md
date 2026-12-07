# Duplitree AI — Architecture

Duplitree AI works on grown document archives in two layers that share one
read-only **snapshot**:

- the **core** (Qt-free) derives a **plan** of file operations from
  rules, previews the resulting
  **new tree** next to the old one, and only then **executes** — with
  bin, journal, and byte-verified undo. This is what the CLI
  (`scan`, `validate`, `tree`) and the tests use;
- the **cloud view** (the desktop app) shows the archive as folder
  clouds: one cloud per subfolder, true to scale; its largest files as
  cells; duplicate candidates joined by links. Per-pair actions and
  empty-folder removals run journaled plans on the file worker.

## Data flow

```
scan ──> snapshot (SQLite) ──> analysis ──> plan (JSON) ──> vtree ──> execute
   │            │                   │               │           │          │
   │      everything          dupes, similar,    ops with      old + new  bin,
   │      / walk              folderdupes,        status +     trees +    journal, undo
   └                         hygiene,             source;      mapping    (dry run by
                             proposals,            undo/redo;   +          default);
                                                 save/load    conflicts  byte-verified
                                                (validate,   (report)   duplicate check
                                                 tree, CLI)

snapshot (SQLite) ──> cloud view (UI): one cloud per subfolder, file
                cells, duplicate links, journaled plans for removals
```

1. **Scan.** Two interchangeable backends answer the same question; the app
   tries them in preference order (Everything → walk, and falls back the
   same way when the chosen one fails): `everything.scan_with_everything(
   root, db_path)` answers from the Everything index via the bundled
   `es.exe` — the fast path whenever Everything runs; `snapshot.scan(root,
   db_path)` runs the native Win32 breadth-first walk and records per-folder
   size/file counts and scan errors. Both produce the same SQLite schema (`entries`, `errors`,
   `stats`, `meta` tables) and the same semantics: a rescan atomically
   replaces the previous state in one transaction; junctions and symlinks
   are recorded as `skipped link` errors and never followed; well-known
   junk (`SKIP_DIRS`, `SKIP_FILES`) is skipped.
2. **Analysis** — all read-only over a `Snapshot`:
   `dupes.find_duplicates` (size → 64 KiB blake2b prefix → whole-file
   hashing, with an optional hash cache), `similar` (near-identical folder
   and file names via `difflib`, English reason strings), `folderdupes`
   (folder duplicates and child matching), `proposals` (dupe-removal
   operations with a keeper choice) and `hygiene` (copy-suffix renames,
   copy-folder merges, empty-folder removal) produce rule-based
   `Operation` objects (`stage="dupes"`/`"hygiene"`, `source="rule"`);
   `analysis.run_analysis` runs the four stages in canonical order
   and packages their results for a worker thread;
   `stats` computes view data (age histogram).
3. **Plan.** `plan.Plan` holds the ordered operations, validates them
   (kinds, statuses, sources, normalized paths), supports undo/redo (capped
   at `UNDO_LIMIT = 500`), subscribes callbacks for UI refresh, and
   saves/loads the JSON plan file atomically (`.tmp` + `os.replace`).
4. **VTree.** `vtree.build(snapshot, plan)` clones the snapshot into the
   *old* tree, re-clones it as the *new* tree, and applies every accepted
   (and optionally proposed) operation to it. It records conflicts, merge
   targets, per-node marks, and the bidirectional mapping
   (`mapping(old_path)`, `origin(new_path)`). It never raises on plan
   content — bad operations end up as recorded conflicts.
5. **UI.** The desktop app (PySide6, English user-facing strings) starts in
   `app.run_gui`: without a snapshot it shows the fullscreen
   `IntroScreen` (logo fly-in, drive tiles); after a folder is chosen it
   reuses an existing snapshot of that folder or scans it, and opens the
   `CloudView` fullscreen. With `--db` the view opens directly; a `--plan`
   argument is rejected (the plan editor was removed — `duplitree tree
   --plan` still renders the new tree headlessly). The cloud view draws
   the current folder as clouds (see the module map below); a background
   `Loader` thread fills them with files on its own read-only connection.
   Zooming in and out navigates the folder tree (with back/forward
   history); duplicate candidates among the shown files are joined by
   links, and clicking a link opens a per-pair action panel that verifies
   the two files byte by byte and can then bin one copy
   through the journaled executor (`execute`). Right-clicking
   a folder or folder background (or pressing `Ctrl+Shift+A`)
   runs `analysis.run_analysis`
   in a worker thread (cancellable via progress toast or `Esc`), paints
   `analysis.badges` highlight rings until the next folder change, and
   presents every proposal set in `ProposalDialog` (checkbox confirmation,
   `proposals.summary`, `report.write_report`, and a read-only `stats`
   **Folder info** tab for analysis runs). Applying checked operations runs
   through the cloud view's same journaled bin executor so `Ctrl+Z` undoes
   them.
6. **Execute.** The `execute` package applies *accepted* operations of a
   plan to a real folder tree, in batches, dry-run by default. `remove`
   bins instead of deleting; each run gets
   `<bin_root>/<run id>/` with a `journal.jsonl` and the binned
   items. `verify_dupes` byte-compares a duplicate against its keeper before
   the copy is binned. `execute.undo(journal_path)` reverses a run
   from the journal. `execute.binview` lists binned items, bin sizes, and
   volume capacity for `BinDialog` and the bin-size warning toast.

The core is Qt-free: everything up to and including `report` runs
without a display, which is what the CLI (`scan`, `validate`, `tree`) and
the tests use.

## Module map — core (`duplitree/`)

### `snapshot.py`
The scanning engine and the read-only data source everything else uses. A
`scan(root, db_path)` walk collects `Entry` rows (relative `path`,
`parent_id`, `name`, `is_dir`, `size`, `mtime`), per-folder `stats` (file
count, subfolder count, byte sum), scan `errors` (including `skipped link`
for junctions/symlinks), and `meta`; a rescan atomically rebuilds the whole
snapshot tables in a single transaction. A first scan builds a private
database beside the destination, flushes it, and publishes it atomically.
With `background_write=True` (RAM-first,
the app's startup mode) the function returns as soon as the walk is done:
the returned `Snapshot` carries the result as `EntryArrays` — one typed
buffer per column plus the relative paths, a few hundred bytes per entry —
which the UI reads while a daemon thread writes the database;
`Snapshot.write_done` / `write_error` signal the commit (a failure keeps
the previous database). `Snapshot` reopens the database and serves
queries. Public API: `scan(root, db_path, progress=None, stop=None,
background_write=False) ->
Snapshot`; `Snapshot(db_path)` with `root`, `root_id`, `get(entry_id)`,
`by_path(rel_path)`, `children(entry_id)`, `iter_entries()`,
`stats(entry_id) -> FolderStats`, `errors()`, `close()`, context-manager
support; on a `background_write` scan additionally `arrays` (the
`EntryArrays` result, readable while the write is in flight),
`write_done` and `write_error`; `Entry`, `EntryArrays`
(`iter_rows()`, `stats_map()`, `errors()`, `memory_bytes()`),
`FolderStats`, `ScanCancelled`; constants `SKIP_DIRS`, `SKIP_FILES`,
`PROGRESS_INTERVAL = 200`.

### `everything.py`
Fast scan backend built on the Everything search engine. It locates `es.exe`
(`tools/es.exe` next to the project, then in the package, then on `PATH`),
runs queries with a timeout, and parses the results from CSV export files
(`tmp/es/`) because `es.exe` stdout is not reliably UTF-8; root scoping is
re-checked client-side. With Everything >= 1.5 it can also fetch duplicate
candidates straight from the index (`dupe:size`). Public API: `find_es() ->
str | None`, `available(es=None) -> bool`, `search(query, *, root=None,
limit=None, es=None, runner=None) -> list[Hit]`, `scan_with_everything(root,
db_path, progress=None, es=None, runner=None) -> Snapshot` (same schema and
semantics as `snapshot.scan`), `dupe_candidates(root=None, *, es=None,
runner=None) -> list[list[Hit]]`, `EverythingError`, `Hit`.

### `dupes.py`
Exact-duplicate detection in three stages: group by size, confirm with a
64 KiB blake2b prefix hash, then hash whole files (read in 1 MiB chunks) to
get a digest. An optional `hashes` cache table in the snapshot database
re-uses digests whose size and mtime have not changed. Cancellable via a
`stop` event, reports progress, and collects per-file hashing errors.
Public API: `find_duplicates(snapshot, *, min_size=1, progress=None,
stop=None, cache=True) -> DupResult`; `DupResult` with `groups:
list[DupGroup]` (`size`, `digest`, `paths`), `errors`, `files_hashed`,
`bytes_read`, `wasted_bytes`; `DupGroup`; `DupesCancelled`; `PARTIAL_SIZE =
64 KiB`.

### `similar.py`
Near-name detection for folders and files using `difflib.SequenceMatcher`
over normalized names (casefold, umlaut/digraph collapse, copy-suffix and
date stamp stripping), bucketed to keep it fast (buckets that are too large
are skipped, never all-pairs). Scores below the threshold are discarded; the
`reason` string is in English. Public API: `normalize_name(name) -> str`,
`find_similar_folders(snapshot, *, threshold=0.85) -> list[SimilarPair]`,
`find_similar_files(snapshot, *, threshold=0.9) -> list[SimilarPair]`,
`SimilarPair` (`a`, `b`, `score`, `reason`).

### `folderdupes.py`
Detects folders that are duplicates of each other by comparing the token
multiset of their contained files (restricted to duplicate groups from
`dupes` so only truly identical content is counted), with an ancestor
exclusion so a folder is never matched against its own subtree. Public API:
`find_folder_duplicates(snapshot, dupes, *, min_similarity=0.8, min_files=2)
-> list[FolderMatch]`, `match_children(snapshot, dupes, a, b) -> list[
tuple[str | None, str | None, str]]` (paired child files between two
folders), `FolderMatch`.

### `proposals.py`
Turns duplicate groups into concrete `remove` operations (stage `dupes`,
source `rule`): for each group it picks a keeper (prefer a path outside a
copy-style folder, then shallowest, then oldest mtime, then casefold order)
and proposes removal of the rest, with confidence 0.95 when all copies share
a name and 0.8 otherwise. Public API: `propose_dupe_removals(snapshot,
dupes, *, min_size=1) -> list[Operation]`, `choose_keeper(paths, snapshot) ->
str`, `in_copy_folder(path) -> bool` (uses `COPY_FOLDERS`),
`summary(ops, snapshot) -> dict`, `apply_to_plan(plan, ops)`.

### `hygiene.py`
Rule-based clean-up of naming clutter: strips copy suffixes (`- Kopie`,
`Kopie von`, ` (1)`, `_alt`, `_old`, ` - Copy`) via `clean_name` and
proposes `rename` operations (confidence 0.9), proposes `merge_folder` for
copy folders whose content is covered by a sibling (confidence 0.7), and
`remove` for the folders left empty (confidence 0.95). Operations are
emitted in the order renames → merges → removes so each step sees the
effect of the previous ones. Public API: `propose_hygiene(snapshot) ->
list[Operation]`, `clean_name(name) -> str`, `find_copy_names(snapshot) ->
list[str]`.

### `analysis.py`
The background analysis orchestrator: it runs the stages —
`dupes`, `folderdupes`, `hygiene`, `similar` (the canonical order in
`STAGES`) — in sequence and packages their results for the UI, which runs
:func:`run_analysis` in a worker thread. It has no Qt dependency and does
no threading of its own. A stage that raises is recorded in the result's
`failures` and the remaining stages still run; when the `stop` predicate
returns true, the run is cancelled (the `dupes` pass stops through it and
no later stage starts). Public API: `run_analysis(snapshot, *, stages=None,
progress=None, stop=None, on_stage_done=None) -> AnalysisResult`,
`badges(result) -> dict[str, set[str]]`, `AnalysisResult`, `ProposalSet`,
`SimilarResult`, `STAGES`.

### `plan.py`
The plan model: `Operation` is a validated dataclass (`kind` in `KINDS =
("mkdir", "move", "rename", "merge_folder", "remove", "copy")`, `src` a
normalized relative path, `dst` the full new path — a bare name for
`rename`, none for `mkdir`/`remove` — plus `stage`, `source` in `SOURCES =
("rule", "user")`, `reason`, `confidence` in
[0, 1], `status` in `STATUSES`, and a uuid `id`). `Plan` is an ordered
collection with full undo/redo (`UNDO_LIMIT = 500`), change callbacks, and
atomic JSON persistence (`{"version": 1, "ops": [...]}`). Public API:
`Operation` (`to_dict()`, `from_dict()`), `norm_path(path)`, `Plan` with
`get(op_id)`, `len(plan)`, iteration, `in`, `ops(status=...) ->
list[Operation]`, `add(op)`, `add_many(ops)`, `remove(op_id)`,
`set_status(op_id, status)`, `set_status_many(op_ids, status)`,
`can_undo()`, `can_redo()`, `undo()`, `redo()`, `subscribe(callback)`,
`unsubscribe(callback)`, `save(path)`, `Plan.load(path)`.

### `vtree.py`
Materializes the effect of a plan as two in-memory trees. `build(snapshot,
plan, include_proposed=True)` constructs the old tree (a copy of the
snapshot) and the new tree (a copy with every accepted, and optionally
proposed, operation applied), recording per-node marks — old tree:
`moved_out`, `removed`, `renamed`, `merged_away`, `conflict`; new tree:
`ghost`, `moved_in`, `renamed`, `merged`, `copied`, `conflict` — plus
`conflicts` (with messages) and `merges`. It never raises on plan content.
Public API: `build(snapshot, plan, include_proposed=True) -> VTree`;
`VTree` with `old`/`new` (`Node` roots), `conflicts: list[Conflict]`,
`merges: list[tuple[str, Node]]`, `find_old(path)`, `find_new(path)`,
`mapping(old_path) -> str | None`, `origin(new_path) -> str | None`; `Node`
(`name`, `is_dir`, `id`, `size`, `path()`, `sorted_children()`,
`child(name)`, `attach(node)`, `detach()`, `walk()`, `is_inside(other)`,
`origin`), `Conflict` (`op_id`, `path`, `message`), `find(root, path)`,
`OLD_MARKS`, `NEW_MARKS`.

### `execute/` (package)
The only part of the core that touches the filesystem. `execute(root, plan,
*, bin_root, batch=50, dry_run=True, verify_dupes=None, progress=None,
stop=None) -> ExecResult` performs *accepted* operations in plan order in
batches of up to 50, dry-run by default (preconditions are checked
read-only and nothing is written). `remove` never deletes: items are moved
to `<bin_root>/<run id>/`. Safety rules: the bin root must be
outside the scanned tree and on the same volume (a run with any other
configuration is refused before anything is created); plan paths that are
rooted, drive-qualified, or contain `..` or NUL are rejected, and the
resolved source/target paths are verified to stay inside the resolved root
(a junction or symlink that points outside the root redirects the operation
and is therefore skipped); before every operation the preconditions are
re-checked on disk. Every performed step is appended to the run's
`journal.jsonl` (a `before` line with the item's identity — size,
`mtime_ns`, and `st_ino` when non-zero — is flushed, then a result line
`done`/`skipped`); `verify_dupes` maps an op id to the relative path of
the kept duplicate and the copy's bytes are compared before bining.
`undo(journal_path, *, dry_run=False) -> ExecResult` reverses the
successful step records in exact reverse order; it never deletes and never
overwrites (a reversed `copy` is moved into `<run id>/undo/` with a unique
name), it refuses steps whose paths now resolve outside the scanned root,
and it is re-runnable (appends to `undo.jsonl`). A truncated last journal
line is tolerated. Windows `\\?\` prefixes are used above 260 characters.
The package is split by responsibility: `paths` (path construction,
containment, validation), `journal` (lenient journal writing/reading),
`steps`/`revert` (filesystem step primitives, apply/reverse side), `verify`
(byte comparison and keeper checks), `ops` (per-operation precondition
planning), `run` (the `execute` orchestration), `undo` (the `undo`
orchestration), and `binview` (listing binned items, total bin size, and
volume capacity for `BinDialog` and size warnings). Public API:
`execute(...)`, `undo(...)`, `ExecResult` (`done`, `skipped`, `journal_path`).

### `stats.py`
Size-tree aggregates over a snapshot, computed in a single pass over
`iter_entries` filtered by a relative sub-path (the exact path is tried
first, then a unique casefolded match, so folders that only differ by letter
case still match while `Straße` and `Strasse` are never merged). Public
API: `age_histogram(snapshot, path="", *, now=None) -> list[tuple[str,
int, int]]` (seven English buckets, `<1 month` … `>=10 years`),
`type_breakdown(snapshot, path="", top=20) -> list[tuple[str, int, int]]`
(files without an extension under `"(none)"`, everything beyond the top
types grouped as `"Others"`), `top_files(snapshot, path="", n=100,
by="size"|"oldest"|"newest") -> list[Entry]`, `folder_table(snapshot,
path="") -> list[FolderRow]`.

### `report.py`
Renders a self-contained HTML report (inline CSS, no JavaScript,
black/monospace style, English labels, percent-encoded `file:///` links into
the archive): summary (sizes, counts, conflicts, bytes freed by removals),
the full operation list with stage/source/confidence, conflicts, and the
top `TOP_GROUPS = 200` duplicate groups by wasted bytes. The write is
atomic (unique temp file + `os.replace`). Public API: `write_report(path,
snapshot, plan, *, dupes=None, title="Duplitree report") -> str` (returns
the written path).

### `cli.py`
Argument-parsing entry point wiring the modules to console commands:
`scan ROOT [--db PATH]` (default db `tmp/<basename>.sqlite`; prints root,
db, files, folders, bytes, errors, seconds and up to 20 error lines),
`validate PLAN --db PATH [--accepted-only]` (exit `0` no conflicts, `1`
conflicts, `2` input problem), `tree --db PATH [--depth N] [--plan PLAN]`
(old tree, or the new tree from the plan), `view [--db PATH]` (alias
`gui`; handled by `ui.app.run_gui` — a plan file is no longer accepted
there: the plan editor was removed, and `run_gui` prints that and returns
`2`), `--version`. Public API: `main(argv=None) -> int`, `human_size(nbytes)`,
`default_db_path(root)`.

### `__main__.py` / `__init__.py`
`__main__.py` makes `python -m duplitree` delegate to `cli.main`;
`__init__.py` defines `__version__` (currently `0.0.1`, the source of truth
for the package version in `pyproject.toml`).

## Module map — UI (`duplitree/ui/`)

The UI is PySide6. All user-facing strings are in English (no German text).
The window is the `CloudView` (fullscreen): the current folder drawn as a
field of clouds — one cloud per subfolder (plus a "files directly in this
folder" cloud and, when there are more than `MAX_CLOUDS = 24` subfolders,
one "more" cloud), with the folder's largest files as cells inside.

### `app.py`
Application bootstrap: creates the `QApplication` (DPI rounding `Round`,
since Spleen is a pixel font), installs the style and the logo window icon,
and opens either the `IntroScreen` (no snapshot db: fullscreen; once the
user picks a folder, `reuse.snapshot_for` decides whether to scan or reuse
the folder's snapshot, and the resulting `CloudView` opens fullscreen) or
the `CloudView` of the given snapshot database directly. A `plan_path` is
rejected with a note on stderr (the plan editor was removed) and exit code
2; a database that cannot be opened prints the error to stderr and returns
2. Public API: `run_gui(db_path=None, plan_path=None) -> int`,
`open_view(db_path) -> CloudView | None`.

### `style.py`
The visual style: a minimal black theme plus the Spleen bitmap font. Every
widget takes its colours from `COLORS` — a live view over the central theme
(`duplitree.ui.theme`, including one colour per vtree mark) — and its fonts
from `font()`, so the look lives in one place. Spleen is drawn at its
native pixel sizes (12, 16, 24) without antialiasing to stay crisp. Public
API: `COLORS`, `SIZES`, `load_fonts()`, `font(px=12) -> QFont`,
`use_font(widget, px)`, `mark_color(mark) -> QColor`, `stylesheet() -> str`,
`apply(app)`.

### `theme.py`
The central theme: one `Theme` dataclass field per colour role (background,
text levels, folder cloud, subfolder bubbles, the 14 file-category anchor
colours, dust, duplicate links and their status/action colours, UI chrome
such as menus, toasts, hints and plan marks). Values are `#rrggbb` /
`#aarrggbb` strings; `DEFAULT` is the built-in look. `load`/`save` persist
a theme as JSON to `theme.json` in the Qt per-app config location (the view
calls `theme.load()` at start-up): unknown keys are ignored, missing keys
fall back to the default, and a missing or broken file never raises.
`color(name)`/`tint(name, alpha)` resolve a field of the active theme
(cached); `set(theme)` swaps the active theme in code (tests). Public API:
`Theme`, `DEFAULT`, `current()`, `set(theme)`, `color(name) -> QColor`,
`tint(name, alpha) -> QColor`, `default_path()`, `load(path=None) ->
Theme`, `save(path=None, theme=None) -> Path`.

### `intro.py`
The start screen shown when no snapshot db is given: the `DUPLITREE` logo
in the C64 font (CC0, drawn as whole screen pixels per font pixel, never
smoothed) flies in pixel by pixel, then the screen offers one tile per
mounted drive plus a "Folder…" tile. Clicking a drive tile (or typing its
letter) starts from that drive's root folder, clicking the folder tile
opens a folder dialog, the close button or Escape closes the window. Once a
folder is chosen the logo explodes and the `folder_chosen` signal fires.
Public API: `IntroScreen(QWidget)` (signal `folder_chosen(str)`),
`text_pixels(text) -> (pixels, w, h)`.

### `reuse.py`
Snapshot reuse: open an existing scan database instead of rescanning. When
a folder is opened in the app, its snapshot database lives at the default
path (`tmp/<folder name>.sqlite`, see `cli.default_db_path`).
`snapshot_for(folder) -> (db_path, needs_scan)` decides whether that
database can be reused: it must be readable, carry a `root` entry, and the
stored root must match the chosen folder (compared after
`os.path.normcase(os.path.abspath(...))`); otherwise — missing, unreadable,
or a different folder — the same path has to be (re)scanned. Public API:
`snapshot_for(folder) -> tuple[str, bool]`, `stored_root(db_path) -> str |
None`, `scan_date(db_path) -> str` (the scan time from `meta`, `""` if
unknown).

### `clouds.py`
The main view, `CloudView(QOpenGLWidget)`, composes the mixins below. The
constructor, snapshot binding, folder setup, and timer tick live in
`clouds.py`, which also re-exports the scene types and helpers used by
callers and tools.

| Module | Responsibility |
|---|---|
| `cloud_loader.py` | Scene data, file categories and colours, background SQLite loading, delivery cache, and GPU row preparation. |
| `cloud_layout.py` | Area-to-radius conversion, seed positions, circle relaxation, and front-chain packing. |
| `cloud_motion.py` | Navigation and history, camera transforms, flight transitions (zoom-in and reverse zoom-out), and physics and glow easing. |
| `cloud_paint.py` | Frame composition, GPU row uploads, QPainter scene fallback, and cached sprites. |
| `cloud_labels.py` | Spleen glyph and label caches, pixel snapping, and header, footer, and hover overlays. |
| `cloud_dupes.py` | Fingerprinting and grouping, link painting, and the duplicate actions panel. |
| `cloud_input.py` | Mouse and keyboard events, hit testing, and context menu. |

* **Data model.** `Dot` (a file circle; `dust > 0` marks the aggregate
  "N smaller files" circle; `gone` is `"trash"` / `"bin"` /
  `"moved"` after a removal), `Group` (a subfolder bubble on
  the second level) and `Cloud` (kind `"dir"` / `"loose"` / `"more"`; the
  layout home position `hx, hy` plus physics offsets). Sizes are area-true:
  every cloud's membrane has `area = size / DENSITY (0.60)`, and a
  subfolder bubble that holds at least 80 % of its parent's bytes is opened
  up (its children take its place) so one giant subfolder does not swallow
  the picture. Files fall into 15 `CATEGORIES` (Images … Other) by
  extension — extensionless blobs in `huggingface/`, `xet/`, or `blobs/`
  paths count as Models — and each file's colour is the category anchor
  shifted per extension and per file name, so a folder full of one type
  still reads as many cells.
* **Loader thread.** A daemon `Loader` thread fills the clouds on its own
  read-only SQLite connection (`file:...?mode=ro`): per cloud it pulls the
  largest `k` files (k between 4 and 220, proportional to the cloud's share
  of the `FILE_BUDGET = 1600` circles per level), builds the dots and the
  subfolder `Group`s (at most `MAX_GROUPS = 30`), appends the dust dot for
  everything smaller, packs the circles (sunflower seed positions, then
  `pack`, a front-chain / `d3.packSiblings`-style layout, scaled to the
  screen aspect), and ships the result through a `queue.Queue`. While a
  zoom animation runs its `quiet` event is cleared, so this pure-Python
  background work yields the GIL and every animation frame gets the whole
  interpreter.
* **Navigation.** Every folder transition is one camera flight (≈ 1.1 s,
  smootherstep: soft start and soft stop); `_align` / `_into_circle` map
  the world so arrangements and sizes stay continuous through it. Zoom-in:
  `navigate(target)` flies the clicked cloud (or its subfolder bubble) to
  fill the view while the loader builds the destination; when that scene
  lands mid-flight the flight retargets once — the goal glides onto the
  child's resting camera with a zero-slope weight, so the camera velocity
  never kinks — and the flight ends at rest on it. The picture of the
  folder left then dissolves at rest (≈ 0.45 s; held opaque until the
  child's first delivery, capped at ≈ 1.15 s), while every child cloud sits
  at its home from the first frame and nothing moves afterwards. Zoom-out:
  the picture rests while the parent scene loads, then one reverse flight
  runs from the camera that maps the child fit into the parent back onto
  the parent fit, the dissolve riding it. `go_up()` / `go_down()` move to
  the parent / into the child we came from (or the hovered or biggest
  subfolder), and back/forward stacks give the history. Physics (active
  with the `motion` flag): springs pull cells to their packed home, a
  focused cell repels its neighbours, hash-grid collisions keep circles
  apart inside the membrane; hover glows ease in and out and never snap.
* **Duplicates.** Candidates are files among the shown ones with equal size
  (≥ `MIN_DUPE = 1 MiB`; names may differ, so renamed copies are found); a
  background `_print_worker` thread fingerprints each candidate with
  `dupe_actions.sample_print` (hash of the first, middle and last MB — a
  `MISSING` sentinel marks a file that went away), which splits same-size
  impostors; files whose name is a content hash get a note that the copies
  are identical. `_dupe_sets` groups the survivors and collapses members
  that share one file identity (`os.stat` `(st_dev, st_ino)`, checked only
  for these candidates, never per file in a scan): hard links of one file
  count as a single copy, and a group left with a single identity is not a
  duplicate. The redundant total is `(distinct identities − 1) × size`; the
  biggest groups are joined by links (at most `MAX_LINKS = 300`), drawn as
  slowly swaying cubic Béziers with a synapse bubble in the middle; the
  header shows "N duplicate groups · X redundant". Clicking a link opens the
  duplicate-pair panel: `dupe_actions.same_content` (full byte comparison,
  4 MiB chunks, cancellable) runs in a thread with a status line (verify /
  same / differ / error / done), and a menu hub at the synapse offers three
  buttons — move left / move right / close
  (two-click confirm). Both actions verify bytes again and park the original
  into the bin (or the OS trash with the bin off in the settings). The flow particles on the
  link preview what will happen (both ways = identical copies stay, red
  pulse = bin).
* **Rendering.** A 3.3 compatibility `QSurfaceFormat` is requested and
  `gpu.CircleRenderer` is created on first use when the context allows it;
  without it the view falls back to full QPainter painting of everything.
  In the GPU path the backdrop and every dot go through the shader
  pipeline (`begin`/`upload`/`draw` inside `beginNativePainting`), while
  links, labels and overlays are still drawn with QPainter. On the CPU
  path each look is drawn from small pre-rendered sprites (cell =
  membrane + gloss + nucleus, disc, dust with its specks, synapse,
  particle): sprite caches are size-bucketed (32 buckets per doubling),
  drawn within a 4 ms-per-frame budget, and dropped as a whole above
  384 MB. Text is pixel-exact: a glyph cache renders Spleen at its native
  size and integer-scales it (`TEXT_SCALE = {12: 3}`; the other sizes are
  1:1), and middle-elided labels are cached per string and width.
* **Chrome and helpers.** A header (clickable breadcrumb in 12 px Spleen,
  folder statistics line, duplicate count), a footer (category share bar
  with legend, a scale-reference circle, the duplicate-line legend), a
  hover info box with the file's details, and a mouse-following tooltip.
  Right-click opens a context menu (see input below).
  `hash_note()` flags files named after a content hash. Public API: `CloudView(db)`
  (methods `open_folder`, `navigate`, `go_up`, `go_down`, `go_back`,
  `go_forward`), `Loader`, `Dot`, `Group`, `Cloud`, `world_radius`, `seed`,
  `relax`, `pack`, `categorize(name, path) -> int`, `CATEGORIES`,
  `file_color(cat, name) -> QColor`, `human(n) -> str`, `hash_note(name)`.

### `gpu.py`
Instanced GPU drawing of every circle in the folder clouds. Each folder
cloud is uploaded once as a buffer of circles in its own local world units
(the pre-rendered scene); a frame only sets the camera (screen offset and
scale), the time and the opacity per cloud and issues one draw call per
cloud. Wobble, nucleus drift and the dust swirl run in the vertex shader;
the fragment shader draws the membrane, cell, nucleus, disc and dust looks
per pixel, so every zoom level is sharp. Instance layout: 12 float32 per
circle (`x, y, r, kind` / `red, green, blue, a` / `glow, phase, u, ang`).
Kinds: `MEMBRANE`, `FILE` (picks pixel, disc or cell by screen radius),
`NUCLEUS` (belongs to the `FILE` row before it, cells only), `DISC`,
`DUST`, `GONE`, `SPECK` (one pixel of the dust swirl). The buffers are
`numpy` arrays. Public API: `CircleRenderer` with `upload(key,
data)`, `begin(width, height, t, motion)`, `draw(key, ox, oy, scale,
alpha)`.

### `dupe_actions.py`
Read-only fingerprinting and byte comparison of duplicate candidates.
Public API: `sample_print(path) -> bytes` (quick fingerprint: hash of
the first, middle and last MB; equal prints make a strong candidate, only
`same_content` proves it), `same_content(a, b, progress=None, cancel=None)
-> bool` (byte-by-byte, stops at the first difference).

### `proposal_dialog.py`
The confirmation dialog of `Analyse folder …`.
Lists proposed operations with checkboxes (only operations with
`confidence >= 0.9` are checked by default), displays live counts and
bytes freed through `proposals.summary` without touching SQLite on the UI
thread, exports an HTML report via `report.write_report` in a worker
thread, and (for analysis runs) includes a read-only **Folder info** tab
displaying `stats.folder_table`, `stats.age_histogram`, and
`stats.top_files`. Clicking **Apply** returns the checked operations to
`CloudView`, which executes them through the single journaled bin executor
(`execute`, with `verify_dupes` and `Ctrl+Z` undo). Public API:
`ProposalDialog(QDialog)`, `AUTO_CHECK_CONFIDENCE`.

## Test layout

`pytest.ini` sets `testpaths = tests` and `addopts = -q` (markers: `slow`,
`service`); `tests/conftest.py` sets `QT_QPA_PLATFORM=offscreen` and
provides a session-scoped `qapp` fixture. There are 42 `test_*.py` files
(the list below names the core modules; the UI ones follow the
`test_ui_*.py` pattern):

- **Core:** `test_snapshot.py` (walk, rescan atomicity, skips, links,
  RAM-first `background_write` parity), `test_everything.py`
  (query scoping, CSV parsing, `es.exe` discovery with
  an injected runner — no real Everything needed), `test_dupes.py`
  (staged hashing, cache, cancellation), `test_similar.py`,
  `test_folderdupes.py`, `test_proposals.py` (keeper rules),
  `test_hygiene.py`, `test_plan.py` (validation, undo/redo, save/load),
  `test_vtree.py` (marks, mapping, conflicts), `test_execute.py`
  (dry run, bin, journal, undo, byte verification),
  `test_bin.py`, `test_stats.py`, `test_report.py`,
  `test_analysis.py` (stage
  orchestration, failures, cancellation), `test_cli.py` (command wiring and
  exit codes) and
  `test_smoke.py` (import-level smoke test).
- **UI:** `test_ui_clouds_logic.py` (non-visual view logic, duplicate
  grouping, folder-analysis host wiring, badges, `ProposalDialog`, bin
  apply + undo), `test_ui_intro.py`,
  `test_ui_reuse.py` (snapshot reuse decisions), `test_ui_theme.py` (theme
  load/save behaviour).

All tests build their trees in pytest `tmp_path` directories; nothing
outside the project is ever touched, and the `everything` tests
inject their external dependencies, so the suite runs hermetically.

## Packaging

`packaging/build_exe.ps1` builds a windowed PyInstaller application
(`dist\Duplitree\Duplitree.exe`, one-folder layout) from
`packaging/duplitree_gui.py` with the bundled icon and the `assets`
directory included; heavy Qt modules the app does not use are excluded.
It requires the `build` extra (`pip install -e .[build]`: PyInstaller +
Pillow). The `dev` extra adds `pytest`.

## Planned (not yet implemented)

- **Time machine:** restore points, timeline, partial restore (`execute/binview.py`
  and `BinDialog` cover bin inspection, single-item restore, and trash
  emptying — no timeline yet).
- **Text-based classification** using `pypdf` / `python-docx` / `openpyxl`.
- **OCR** for scanned documents.
