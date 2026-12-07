# Building and running Duplitree on macOS

**Build status.** The current application requires the Win32
`_duplitree_scan` extension for scanning and duplicate hashing.
The macOS packaging procedure below predates that dependency and cannot
produce a working build of the current application.

This guide is for someone building `Duplitree.app` on their own Mac. It
covers the prerequisites, the one-command build, running the result,
running from source, and what to send back when something fails.

Duplitree is a desktop cleanup tool: it shows a folder archive as clouds of
folders and file cells, finds duplicate candidates and turns actions into an
undoable plan. The macOS build is **ad-hoc signed** (no Apple Developer
account needed); it runs on the machine that built it, and on other Macs
after the quarantine flag is removed (step 3 below).

## 1. Prerequisites

| What | How to get it | Check |
| --- | --- | --- |
| Xcode command line tools | `xcode-select --install` (a dialog appears, accept it) | `xcode-select -p` prints a path |
| Python **3.12 or newer** | python.org installer (recommended) or Homebrew: `brew install python@3.12` | `python3 --version` shows `Python 3.12.x` or newer |
| git | comes with the command line tools | `git --version` |
| Homebrew `create-dmg` *(optional, only for the `.dmg`)* | `brew install create-dmg` | `create-dmg --help` |

Notes:

- The Python that ships with the Xcode command line tools is too old; use
  the python.org installer (it adds `python3` to `/usr/local/bin`) or
  Homebrew's `python3`.
- Apple Silicon (M-series) and Intel Macs are both supported; see the
  architecture note in section 6.

## 2. Clone and build

```sh
git clone <repository-url> Duplitree
cd Duplitree
sh packaging/build_mac.sh
```

The script:

1. creates `.venv` (or reuses it) and installs the app with
   `pip install -e ".[dev,build]"` (PySide6, numpy, PyInstaller, ...);
2. builds `packaging/duplitree.icns` from `duplitree/assets/logo.png` with
   `sips` + `iconutil`;
3. runs PyInstaller (windowed, one-folder) to produce **`dist/Duplitree.app`**;
4. ad-hoc signs it: `codesign --force --deep --sign - dist/Duplitree.app`;
5. smoke-tests the built binary headlessly (a `scan` + `export-dupes` of the
   source tree through the packaged CLI) and checks that the bundled fonts,
   logo and prompt templates are inside the app.

Success ends with a line starting with `BUILD OK:`. Optionally build a
double-clickable disk image too:

```sh
DMG=1 sh packaging/build_mac.sh     # additionally writes Duplitree.dmg
```

## 3. Run the built app

```sh
open dist/Duplitree.app
```

or double-click `dist/Duplitree.app` in Finder.

**First launch / Gatekeeper.** macOS blocks apps it cannot verify. If
Finder says *"Duplitree.app can't be opened because the developer cannot be
verified"* or the app was downloaded (AirDrop, a web link, a chat app) and
you get *"Duplitree.app is damaged and can't be opened"*:

```sh
cd <folder that contains Duplitree.app>
xattr -dr com.apple.quarantine Duplitree.app
```

then try again. (Equally valid: right-click the app in Finder → **Open** →
**Open** in the dialog.) An app that was built on the same Mac does not
carry the quarantine attribute, so step 3 is only needed for apps that
travelled to another Mac or another user account.

## 4. Running from source (no build)

```sh
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m duplitree view --open ~/Documents    # start on a folder
.venv/bin/python -m duplitree view --db tmp/<name>.sqlite  # open a snapshot
```

`view` without any argument opens the start screen, which lists the mounted
volumes (the system volume plus the attached disks under `/Volumes`) and a
*Folder...* tile.

## 5. Full Disk Access (scanning outside your home folder)

macOS TCC protects folders that are not yours: other users' home folders,
`/`, `/Volumes/...` with a TCC-protected volume, and the like. A scan of
your own home folder needs no extra permission. To let Duplitree see
everything:

1. open **System Settings → Privacy & Security → Full Disk Access**;
2. click **＋** and add the app (`dist/Duplitree.app`, or the `python3`
   binary of your venv when running from source — drag
   `.venv/bin/python3` into the list);
3. switch it on and **quit and relaunch** the app (TCC is read at start).

Without it, the scan still runs: protected paths are recorded in the
snapshot's `errors` table instead of being listed, so the cloud simply lacks
that subtree.

## 6. Apple Silicon vs. Intel

PyInstaller builds for the architecture of the machine that runs it:

- built on an **Apple Silicon** Mac → the `.app` runs on Apple Silicon;
- built on an **Intel** Mac → the `.app` runs on Intel (and on Apple Silicon
  through Rosetta 2, if it is installed).

There is no universal2 wheel for PySide6, so a single universal bundle is
**not** a supported build target: build the app on the machine (or with the
architecture) it is meant to run on. For a friend with an M-series Mac, the
`.dmg`/`.app` must have been built on Apple Silicon (or run through Rosetta
2, which works but is slower).

## 7. When something fails: what to send back

The app logs to

```
~/Library/Logs/Duplitree/duplitree.log
```

(plus the usual `~/Library/Application Support/Duplitree/` for settings).
Send back:

1. the **last ~50 lines** of that log — in particular lines around the
   failure, and any of: `Scanner selection:` (which scanner ran),
   `Snapshot ready:` (scan time), `Circle renderer unavailable` (the app
   fell back to software rendering), `UI stall` (a watchdog dump of all
   threads);
2. a screenshot of the screen or error message;
3. **macOS version** (About This Mac) and the chip (Apple M… or Intel);
4. how it was launched: built `.app` or from source, and the exact command.

Useful while debugging: `QT_OPENGL=software .venv/bin/python -m duplitree
view` forces software rendering when the GPU context misbehaves.
