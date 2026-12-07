#!/bin/sh
# Builds dist/Duplitree.app (one-folder bundle, windowed) with PyInstaller,
# generates the .icns from duplitree/assets/logo.png with sips/iconutil,
# ad-hoc signs the bundle and smoke-tests the built binary headlessly
# (scan + export-dupes through the packaged CLI; no window, no GL).
#
# Prerequisites (see packaging/BUILD-macOS.md):
#   * macOS with the Xcode command line tools (xcode-select --install)
#   * Python 3.12+ (python.org installer or Homebrew python@3.12)
#
# Usage, from the project root:
#   sh packaging/build_mac.sh            # build + sign + smoke test
#   DMG=1 sh packaging/build_mac.sh      # additionally create Duplitree.dmg
#
# Exit code 0 = built, signed and smoke test passed. The app must not be
# running (dist is replaced).

set -eu

cd "$(dirname "$0")/.."
ROOT="$PWD"

# --- platform gates ----------------------------------------------------------
if [ "$(uname -s)" != "Darwin" ]; then
    echo "build_mac.sh only runs on macOS (uname: $(uname -s))" >&2
    exit 1
fi
if ! command -v python3 >/dev/null 2>&1; then
    echo "python3 not found: install Python 3.12+ (python.org or Homebrew)" >&2
    exit 1
fi
if ! xcode-select -p >/dev/null 2>&1; then
    echo "Xcode command line tools missing: run 'xcode-select --install'" >&2
    exit 1
fi
PYMIN="$(python3 -c 'import sys; print("%d%d" % sys.version_info[:2])')"
if [ "$PYMIN" -lt 312 ]; then
    echo "Python 3.12+ required (found: $(python3 --version 2>&1))" >&2
    exit 1
fi

# --- venv ---------------------------------------------------------------------
if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv
fi
.venv/bin/python -m pip install --upgrade pip >/dev/null
.venv/bin/pip install -q -e ".[dev,build]"

# --- icon: duplitree/assets/logo.png -> packaging/duplitree.icns ---------------
ICONSET="tmp/icon.iconset"
rm -rf "$ICONSET" && mkdir -p "$ICONSET"
sips -z 16   16   duplitree/assets/logo.png --out "$ICONSET/icon_16x16.png"     >/dev/null
sips -z 32   32   duplitree/assets/logo.png --out "$ICONSET/icon_16x16@2x.png"  >/dev/null
sips -z 32   32   duplitree/assets/logo.png --out "$ICONSET/icon_32x32.png"     >/dev/null
sips -z 64   64   duplitree/assets/logo.png --out "$ICONSET/icon_32x32@2x.png"  >/dev/null
sips -z 128  128  duplitree/assets/logo.png --out "$ICONSET/icon_128x128.png"   >/dev/null
sips -z 256  256  duplitree/assets/logo.png --out "$ICONSET/icon_128x128@2x.png" >/dev/null
sips -z 256  256  duplitree/assets/logo.png --out "$ICONSET/icon_256x256.png"   >/dev/null
sips -z 512  512  duplitree/assets/logo.png --out "$ICONSET/icon_256x256@2x.png" >/dev/null
sips -z 512  512  duplitree/assets/logo.png --out "$ICONSET/icon_512x512.png"   >/dev/null
sips -z 1024 1024 duplitree/assets/logo.png --out "$ICONSET/icon_512x512@2x.png" >/dev/null
iconutil -c icns "$ICONSET" -o packaging/duplitree.icns

# --- PyInstaller: dist/Duplitree.app ------------------------------------------
# Note: PyInstaller builds for the host architecture only. On Apple Silicon
# the result is an arm64 app, on Intel an x86_64 app (there is no universal2
# PySide6 wheel, so a universal bundle is not a supported build target).
mkdir -p tmp dist
.venv/bin/python -m PyInstaller \
    --noconfirm --clean --windowed --onedir \
    --name Duplitree \
    --icon "$ROOT/packaging/duplitree.icns" \
    --add-data "$ROOT/duplitree/assets:duplitree/assets" \
    --paths "$ROOT" --collect-submodules duplitree \
    --distpath dist --workpath tmp/pyinstaller --specpath tmp/pyinstaller \
    --exclude-module PySide6.QtWebEngineCore \
    --exclude-module PySide6.QtWebEngineWidgets \
    --exclude-module PySide6.QtWebChannel \
    --exclude-module PySide6.QtWebSockets \
    --exclude-module PySide6.Qt3DCore \
    --exclude-module PySide6.QtQuick \
    --exclude-module PySide6.QtQml \
    --exclude-module PySide6.QtMultimedia \
    --exclude-module PySide6.QtPdf \
    --exclude-module PySide6.QtCharts \
    --exclude-module pytest \
    "$ROOT/packaging/duplitree_gui.py"

# --- ad-hoc signature (lets the app run on the build machine; a friend who
# receives the .app still removes the quarantine flag, see BUILD-macOS.md) ----
codesign --force --deep --sign - dist/Duplitree.app

# --- smoke test: the binary's CLI mode (no window, no GL) ----------------------
BIN="dist/Duplitree.app/Contents/MacOS/Duplitree"
SMOKE="tmp/exe-smoke"
rm -rf "$SMOKE" && mkdir -p "$SMOKE"
"$BIN" scan "$ROOT/duplitree" --db "$SMOKE/smoke.sqlite"
[ -f "$SMOKE/smoke.sqlite" ] || { echo "smoke: scan wrote no database" >&2; exit 1; }
"$BIN" export-dupes --db "$SMOKE/smoke.sqlite" --out "$SMOKE/dupes.csv"
[ -f "$SMOKE/dupes.csv" ] || { echo "smoke: export-dupes wrote no csv" >&2; exit 1; }
RES="dist/Duplitree.app/Contents/Resources"
for f in \
    "$RES/duplitree/assets/logo.png" \
    "$RES/duplitree/assets/fonts/spleen-6x12.otf" \
    "$RES/duplitree/assets/fonts/c64.ttf"
do
    [ -e "$ROOT/$f" ] || { echo "smoke: missing dist file: $f" >&2; exit 1; }
done

# --- optional .dmg (DMG=1) -----------------------------------------------------
if [ "${DMG:-0}" = "1" ]; then
    if command -v create-dmg >/dev/null 2>&1; then
        create-dmg --volname Duplitree --window-size 540 380 \
            --icon-size 100 --icon Duplitree.app 110 200 \
            --no-drop-zone -o Duplitree.dmg dist/Duplitree.app
    else
        hdiutil create -srcfolder dist -volname Duplitree \
            -ov -format UDZO Duplitree.dmg
    fi
fi

SIZE=$(du -sh dist/Duplitree.app | cut -f1)
echo "BUILD OK: dist/Duplitree.app ($SIZE, ad-hoc signed, smoke test passed)"
