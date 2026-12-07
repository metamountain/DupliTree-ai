# Duplitree

![Duplitree](docs/img/overview.png)

Duplitree gives you an overview of a folder archive that has grown over
years. It shows the archive as clouds of folders and file cells, each true
to scale and coloured by content, so you see at a glance where the space
goes, what kind of files fill a folder, and how the tree is built. Finding
duplicates is one tool on top of that overview, not its centre. Everything
runs on a read-only **snapshot** of the archive (a SQLite database created
by the scan); only executing a reviewed, undoable plan touches the disk.

## What it does

- **Overview at a glance.** The current folder is a field of clouds: one
  cloud per subfolder, sized by its bytes, its membrane tinted by its
  dominant file type. The largest files are cells inside, coloured by type;
  the many small ones gather as a fine dust that fills the rest of the
  bubble. A file-type bar and folder labels with size and share complete
  the picture.
- **Explore the tree.** Click a cloud or its name to go in: its contents
  pour out while the siblings move aside into a loose ring, still clickable.
  Back, forward, zoom out and instant search walk the tree.
- **Always responsive.** Scanning, database queries and layout run in
  background threads. Visible clouds load first, cheapest first; when the
  view is complete, the subfolders load softly in the background, so the
  next click is usually instant and the frame rate stays smooth.
- **Cleanup when you want it.** Duplicate candidates are fingerprinted in
  the background and joined by links; a folder analysis proposes cleanups
  for review. Every action (keep one copy, move, delete) is a journaled,
  byte-verified plan operation that `Ctrl+Z` undoes.
- **Read-only snapshot.** A scan writes only the snapshot database
  (`tmp/<folder name>.sqlite`); all analysis reads it and never modifies
  the folder.

![Photo folder zoomed in](docs/img/folder.png)
*A photo folder zoomed in: every file is a cell, coloured by file type.*

![Duplicate links](docs/img/duplicates.png)
*Duplicate links join byte-identical files; the hovered pair is highlighted.*

## Safety model

Duplitree is a planner: **nothing on the archive changes before execution**.

- Scans and analysis never modify the disk; the only files they write are
  the snapshot database and, if you save it, the plan file.
- Only plan execution touches the folder, and it protects every step:
  - `remove` never deletes: items go to the same-volume **Duplitree bin**
    (`.duplitree-bin/<run id>/`), or to the OS trash when the settings
    say so;
  - every executed run writes a `journal.jsonl` recording each step;
  - `execute.undo(journal_path)` replays a finished run in reverse (moves
    undone, merges un-merged, binned items returned to their original
    places);
  - before a duplicate copy is binned, its bytes are compared with the kept
    file (byte-verified removal); any difference skips the removal.
- Nothing is deleted permanently: binned items are restored from the bin,
  OS-trash items from the Recycle Bin.
- Conflicts (clashing targets, unknown sources) are computed while planning,
  shown in the UI, and can be checked headlessly with `duplitree validate`.

## Install

### Windows executable

`packaging/build_exe.ps1` builds `dist\Duplitree\Duplitree.exe` (one-folder,
windowed) with PyInstaller and smoke-tests the built binary; see
[packaging/BUILD.md](packaging/BUILD.md) for the exact build chain.

### From source

The filesystem scanner and duplicate hashing require Windows, Python 3.12 or
newer, and a Rust toolchain with the MSVC linker.

```console
python -m venv .venv
.venv\Scripts\activate
pip install -e .              # add [dev] for pytest, [build] for PyInstaller + Pillow
pip install maturin
maturin develop --release --locked -m native/scanner/Cargo.toml
duplitree view                # or: python -m duplitree view
```

### Fast scans: Everything (Windows)

Install the [Everything](https://www.voidtools.com/) search engine plus its
`es.exe` command-line client for much faster scans. The app looks for the
client in this order: `tools/es.exe` next to the project root (or the
installed package), then `es` / `es.exe` on `PATH`. At scan start it probes
the service and answers from the index only when the service runs and the
folder's volume is indexed. For other folders it uses the native Win32 walk.

## Usage

### Startup and folder choice

```console
duplitree view [--db PATH | --open FOLDER]        (alias: duplitree gui)
```

- **No argument:** the intro screen lists the mounted drives plus a
  *Folder…* tile. Picking a drive or a folder scans it — or reuses the
  snapshot of that folder from an earlier run — and opens the cloud view.
- **`--db PATH`:** open a snapshot database directly.
- **`--open FOLDER`:** start straight on that folder.

![Start screen](docs/img/start.png)
*The start screen: the mounted drives plus a folder tile.*

### Navigation in the cloud view

The bindings mirror `duplitree/ui/shortcuts.py`, the one table behind the
F1 help overlay:

- **Mouse:** click a cloud to zoom in, or click a duplicate link to open
  its action panel; right-click a file, link or folder for the context menu
  (on empty space: zoom out); wheel in dives into the folder under the
  cursor, wheel out zooms out — both stop at the opened root, where only
  the home mark goes back to the drives view; the mouse back/forward
  buttons walk the history.
- **Keys:** Up/Backspace zooms out (stops at the opened root), Down zooms
  in (the folder you came from, else the biggest one); Left/Alt+Left back,
  Right/Alt+Right forward; Home goes back to the drives view;
  Ctrl+F or `/` instant search (Up/Down walk the hits, Enter opens one);
  Esc closes the overlay or action panel, cancels a running analysis, then
  zooms out (stops at the opened root); W pauses the motion; `D` toggles
  duplicate links; `T` toggles
  the file-type bar; `B` opens the Duplitree bin;
  `Ctrl+Shift+A` runs the folder analysis; Ctrl+Z undoes the last
  removal or applied proposal run; F2 settings (feature toggles, linear vs.
  giant-subfolder unwrap, display quality `High`/`Medium`/`Low`, and a
  read-only shortcuts overview); F11 fullscreen; F1 or `?` help overlay;
  the home mark in the top-right corner (or the Home key) goes back to the
  drives view; the x mark (or Ctrl+Q) quits the app.

### Right-click menu

On a file, a duplicate link, a folder, or a folder background:

- **open file / open folder** — in the associated program / file manager;
- **copy name**, **copy path** (files additionally: copy folder path);
- for files that have copies: **copy paths of all copies**;
- **show in / open in** the file manager (Explorer, Finder, …);
- on folders and folder backgrounds:
  - **Analyse folder …** — runs the read-only snapshot analysis
    (`dupes`, `folderdupes`, `hygiene`, `similar`) in the background
    (cancellable via the progress toast or `Esc`), marks affected items
    with badges until the next folder change, and opens the review dialog
    with a read-only **Folder info** tab;

    ![Review dialog](docs/img/review.png)
    *The review dialog: local proposals with checked rows and freed bytes.*
- **Move to folder …** — moves the item into a folder chosen inside the scan
  root (one journaled plan operation, `Ctrl+Z` undoes it);
- **Delete…** — moves the item to the volume's Duplitree bin (journal +
  undo, never a hard delete) or to the OS trash when the settings say so;
  `Ctrl+Z` undoes the last removal;
- **Settings…** — the settings window.

### Command line

```console
duplitree scan ROOT [--db PATH]                  # snapshot the tree (default db: tmp/<name>.sqlite)
duplitree validate PLAN --db PATH [--accepted-only]   # report plan conflicts
duplitree tree --db PATH [--depth N] [--plan PLAN]    # print the old tree, or the new one from PLAN
duplitree export-dupes --db PATH [--out FILE] [--format csv|json] [--min-size BYTES]
duplitree --version
```

## Development

```console
pip install -e .[dev]
pytest
```

Tests run headless: `tests/conftest.py` sets `QT_QPA_PLATFORM=offscreen`
and provides a session-wide `QApplication`; the suite builds its trees in
pytest `tmp_path` directories, never touching anything outside the project.

The code in a nutshell (module map in
[docs/architecture.md](docs/architecture.md)): `snapshot` / `everything`
scan a folder into a SQLite snapshot; read-only analysis (`dupes`, `similar`,
`folderdupes`, `hygiene`) turns it into a `plan`;
`vtree` previews the new tree; `execute` applies the accepted operations
with bin, journal and byte-verified undo; `duplitree/ui` is the PySide6
cloud view.

Contributors: read [AGENTS.md](AGENTS.md) (rules and commands) and
[PITFALLS.md](PITFALLS.md) (known pitfalls per area).

## Licence

Duplitree is [MIT licensed](LICENSE). Bundled assets: the **Spleen** pixel
font (BSD-2-Clause, `duplitree/assets/fonts/LICENSE-spleen.txt`) and the
**C64 font** (CC0 1.0, used only for the intro-screen logo,
`duplitree/assets/fonts/LICENSE-c64font.md`).
