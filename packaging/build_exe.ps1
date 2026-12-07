# Builds dist\Duplitree\Duplitree.exe (one-folder, windowed) with PyInstaller, then smoke-tests
# the built exe headlessly (scan + export-dupes through the packaged CLI; no window, no GL).
# Requires: .venv with PySide6, numpy, pyinstaller, pillow (pip install -e .[build]).
# Exit code 0 = built and smoke test passed. The app must not be running (dist is replaced).
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)

if (Get-Process -Name Duplitree -ErrorAction SilentlyContinue) {
    throw "Duplitree.exe is running; close it first (dist\Duplitree is replaced)"
}

$pyArgs = @(
    '-m', 'PyInstaller', '--noconfirm', '--clean', '--windowed', '--onedir',
    '--name', 'Duplitree',
    # absolute paths: PyInstaller resolves relative ones against --specpath
    '--icon', "$PWD\packaging\duplitree.ico",
    '--add-data', "$PWD\duplitree\assets;duplitree\assets",
    # settings_dialog.field_groups() reads the "# -- group" comments of theme.py via inspect.getsource
    '--add-data', "$PWD\duplitree\ui\theme.py;duplitree\ui",
    '--paths', "$PWD", '--collect-submodules', 'duplitree',
    '--distpath', 'dist', '--workpath', 'tmp\pyinstaller', '--specpath', 'tmp\pyinstaller',
    # heavy Qt parts and unused win32 GUI wrappers the app does not use
    '--exclude-module', 'PySide6.QtWebEngineCore', '--exclude-module', 'PySide6.QtWebEngineWidgets',
    '--exclude-module', 'PySide6.QtWebChannel', '--exclude-module', 'PySide6.QtWebSockets',
    '--exclude-module', 'PySide6.Qt3DCore', '--exclude-module', 'PySide6.QtQuick',
    '--exclude-module', 'PySide6.QtQml', '--exclude-module', 'PySide6.QtQmlModels',
    '--exclude-module', 'PySide6.QtQmlMeta', '--exclude-module', 'PySide6.QtQmlWorkerScript',
    '--exclude-module', 'PySide6.QtMultimedia',
    '--exclude-module', 'PySide6.QtPdf', '--exclude-module', 'PySide6.QtCharts',
    '--exclude-module', 'pythonwin', '--exclude-module', 'pywin', '--exclude-module', 'win32ui',
    '--exclude-module', 'pytest',
    "$PWD\packaging\duplitree_gui.py"
)
# Bundle the native scanner (its .pyd lands in
# dist\Duplitree\_internal\_duplitree_scan\): the filesystem scan has no
# Python fallback, so a missing module would break the packaged app.
& .venv\Scripts\python.exe -I -c "import _duplitree_scan" 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) {
    throw 'build: _duplitree_scan is not installed in the venv (build it with maturin develop --release -m native/scanner/Cargo.toml)'
}
$pyArgs += @('--hidden-import', '_duplitree_scan', '--collect-all', '_duplitree_scan')
& .venv\Scripts\python.exe -I @pyArgs
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed ($LASTEXITCODE)" }

# Bundle the MIT-licensed voidtools es.exe CLI (151 KB) so Everything fast scans
# work out of the box when the user has Everything running.
$esExpectedSha = '30147FEADAE528D4BBFB3BCB4597A4C7D9F52A0F9F708EA6577B6028BD8DD268'
$esUrl = 'https://www.voidtools.com/ES-1.1.0.30.x64.zip'
$esCacheDir = "$PWD\tmp\es-build"
$esZip = "$esCacheDir\ES-1.1.0.30.x64.zip"
if (-not (Test-Path tools\es.exe)) {
    New-Item -ItemType Directory -Force $esCacheDir | Out-Null
    if (-not (Test-Path $esZip)) {
        Invoke-WebRequest -Uri $esUrl -OutFile $esZip -UseBasicParsing
    }
    $actualSha = (Get-FileHash $esZip -Algorithm SHA256).Hash
    if ($actualSha -ne $esExpectedSha) {
        throw "es.exe zip SHA256 mismatch: got $actualSha, expected $esExpectedSha"
    }
    Expand-Archive -Path $esZip -DestinationPath "$esCacheDir\unpacked" -Force
    New-Item -ItemType Directory -Force tools | Out-Null
    Copy-Item "$esCacheDir\unpacked\es.exe" tools\es.exe -Force
}
if (Test-Path tools\es.exe) {
    New-Item -ItemType Directory -Force dist\Duplitree\tools | Out-Null
    Copy-Item tools\es.exe dist\Duplitree\tools\ -Force
}

# Smoke test: the windowed exe does not block the shell, so wait on the process explicitly.
$exe = "$PWD\dist\Duplitree\Duplitree.exe"
$smoke = "$PWD\tmp\exe-smoke"
if (Test-Path $smoke) { Remove-Item -Recurse -Force $smoke }
New-Item -ItemType Directory -Force $smoke | Out-Null
function Invoke-Exe([string[]]$exeArgs) {
    $p = Start-Process -FilePath $exe -ArgumentList $exeArgs -Wait -PassThru -WindowStyle Hidden
    if ($p.ExitCode -ne 0) { throw "smoke: Duplitree.exe $($exeArgs -join ' ') exited $($p.ExitCode)" }
}
Invoke-Exe @('scan', "`"$PWD\duplitree`"", '--db', "`"$smoke\smoke.sqlite`"")
if (-not (Test-Path "$smoke\smoke.sqlite")) { throw "smoke: scan wrote no database" }
Invoke-Exe @('export-dupes', '--db', "`"$smoke\smoke.sqlite`"", '--out', "`"$smoke\dupes.csv`"")
if (-not (Test-Path "$smoke\dupes.csv")) { throw "smoke: export-dupes wrote no csv" }
# The native module must be bundled under
# dist\Duplitree\_internal\_duplitree_scan\ (the .pyd lands there): the
# filesystem scan has no Python fallback, so the module must ship.
$rustModuleDir = 'dist\Duplitree\_internal\_duplitree_scan'
if (-not (Test-Path $rustModuleDir)) {
    throw "smoke: the native _duplitree_scan module is not bundled"
}
if (-not (Get-ChildItem $rustModuleDir -File | Where-Object { $_.Name -like '*.pyd' })) {
    throw "smoke: no _duplitree_scan .pyd under $rustModuleDir"
}
foreach ($f in @('_internal\duplitree\assets\logo.png', '_internal\duplitree\assets\dirt_atlas.png', '_internal\duplitree\ui\theme.py', '_internal\PySide6\Qt6Core.dll', 'tools\es.exe')) {
    if (-not (Test-Path "dist\Duplitree\$f")) { throw "smoke: missing dist\Duplitree\$f" }
}
if (Test-Path dist\Duplitree\_internal\PySide6\Qt6WebEngineCore.dll) {
    throw "smoke: QtWebEngine was bundled although the app no longer uses it"
}

# GUI smoke test: the window must appear at a real size and close cleanly (software GL, never the real GPU).
if (Get-Process Duplitree -ErrorAction SilentlyContinue) { throw "smoke: close the running Duplitree first" }
Add-Type -Namespace Smoke -Name Win -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("user32.dll")]
public static extern bool GetWindowRect(System.IntPtr h, out RECT r);
public struct RECT { public int Left, Top, Right, Bottom; }
'@
$env:QT_OPENGL = 'software'
$gui = Start-Process -FilePath $exe -PassThru
Remove-Item Env:QT_OPENGL
$size = $null
for ($i = 0; $i -lt 40 -and -not $gui.HasExited; $i++) {
    Start-Sleep -Milliseconds 500
    $gui.Refresh()
    if ($gui.MainWindowHandle -ne [IntPtr]::Zero) {
        $r = New-Object Smoke.Win+RECT
        [void][Smoke.Win]::GetWindowRect($gui.MainWindowHandle, [ref]$r)
        $size = "$($r.Right - $r.Left)x$($r.Bottom - $r.Top)"
        if (($r.Right - $r.Left) -ge 400 -and ($r.Bottom - $r.Top) -ge 300) { break }
    }
}
if ($gui.HasExited) { throw "smoke: GUI exited early with $($gui.ExitCode)" }
if (-not $size -or $i -ge 40) {
    Stop-Process -Id $gui.Id -Force
    throw "smoke: GUI window never reached a usable size (last: $size)"
}
[void]$gui.CloseMainWindow()
if (-not $gui.WaitForExit(10000)) {
    Stop-Process -Id $gui.Id -Force
    throw "smoke: GUI did not exit within 10 s after close"
}
Write-Host "GUI smoke OK: window $size"

# Top-level shortcut so the app starts from the project folder.
$lnk = (New-Object -ComObject WScript.Shell).CreateShortcut("$PWD\Duplitree.lnk")
$lnk.TargetPath = $exe
$lnk.WorkingDirectory = "$PWD\dist\Duplitree"
$lnk.IconLocation = "$exe,0"
$lnk.Save()
$mb = [math]::Round((Get-ChildItem -Recurse dist\Duplitree | Measure-Object Length -Sum).Sum / 1MB)
Write-Host "BUILD OK: dist\Duplitree\Duplitree.exe ($mb MB, smoke test passed; shortcut: Duplitree.lnk)"
