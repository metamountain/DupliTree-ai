# Building Duplitree.exe (exact chain, also for the local worker)

Run these steps in order from the project root `D:\Coding\DupliTree-ai`. Stop at the first failure
and report it with its last 20 lines of output. Do not change any file to make a step pass.

Build the required scanner and hash extension in the activated project venv
with `maturin develop --release --locked -m native/scanner/Cargo.toml`.
This requires maturin and the Windows Rust/MSVC toolchain.

1. The app must not be running:
   `tasklist /FI "IMAGENAME eq Duplitree.exe"` must list no process. If one is running, stop and
   report; never kill it.
2. Tests (headless, no window):
   `.venv\Scripts\python.exe -m pytest -q tests` must pass.
3. Build plus smoke test (one command):
   `powershell.exe -NoProfile -File packaging\build_exe.ps1`
   Success means exit code 0 and a last line that starts with `BUILD OK:`.
   The script:
   - builds `dist\Duplitree\` (one folder, windowed);
   - runs the built exe headlessly: `scan` of `duplitree\` into `tmp\exe-smoke\smoke.sqlite`, then
     `export-dupes` into `tmp\exe-smoke\dupes.csv`;
   - checks bundled assets and Qt DLLs and that QtWebEngine is not bundled;
   - writes the shortcut `Duplitree.lnk`.
4. Report: the `BUILD OK` line (size in MB) and the file sizes in `tmp\exe-smoke\`.

Rules: never start the GUI to test it (no window, no GL on this machine's iGPU). Do not commit.
Build output lives in `dist\` and `tmp\pyinstaller\`; both are disposable.

## Installer (MSI + Burn bundle)

Builds `dist\installer\Duplitree.msi` (per-machine) and
`dist\installer\DuplitreeSetup.exe` (Burn bootstrapper that can also install
Everything on demand). Compile + static validation only — the script never
runs the installer, the bundle, or Everything.

One command from the project root:

    powershell.exe -NoProfile -File packaging\build_msi.ps1

Success means exit code 0 and a last line that starts with `INSTALLER OK:`.

Prerequisites:
- `dist\Duplitree\` built by `packaging\build_exe.ps1` (same chain as above).
- The venv (the script reads `duplitree.__version__` from it for the package
  version).
- .NET SDK (the bootstrapper application targets net48/win-x64 WinForms) plus
  the net48 targeting pack — provided by Visual Studio BuildTools on this
  machine. A machine without VS can add the NuGet package
  `Microsoft.NETFramework.Reference.Assemblies` instead (already referenced
  in `packaging\msi\BA\DuplitreeBA.csproj`, commented out).
- The script installs the WiX Toolset 6.0.2 dotnet global tool and the
  `WixToolset.UI.wixext` + `WixToolset.BootstrapperApplications.wixext`
  extension packages itself (user cache `%USERPROFILE%\.wix\extensions`).
- Network access to voidtools.com on first run: the script downloads
  `Everything-1.4.1.1032.x64.zip` (which provides `Everything.exe` and its
  service; the separate `es.exe` CLI client used by Duplitree is placed in
  `tools/es.exe` or on `PATH`), verifies its sha256 (pinned in the
  script, cf. <https://www.voidtools.com/Everything-1.4.1.1032.sha256>) and
  its Authenticode publisher (`voidtools PTY LTD`), and caches the zip in
  `tmp\msi-build\`.

What the installer does:
- `Duplitree.msi`: per-machine install into `Program Files\Duplitree`,
  Start menu shortcut, stable UpgradeCode with MajorUpgrade (no
  downgrades), license agreement dialog (MIT, `packaging\msi\license.rtf`).
- `DuplitreeSetup.exe`: runs the MSI silently and shows an options page with
  a checkbox "Also install Everything (recommended, free, by voidtools)".
  It is pre-checked only when Everything is not already installed (detected
  by the bootstrapper application: `HKLM\SOFTWARE\voidtools\Everything`
  (64-bit view), with a `Program Files\Everything\Everything.exe` file
  fallback). The opt-in payload is the official *portable* Everything.exe
  (zip above) installed silently with `-install <dir> -install-service`
  (voidtools documents these switches at
  <https://www.voidtools.com/support/everything/command_line_options/#installation>;
  admin rights required), uninstalled with `-uninstall <dir>`. The Everything
  licence (MIT-style, redistribution allowed) is shown on the options page
  with a link to <https://www.voidtools.com/License.txt>. Pre-existing
  Everything installs are never touched: the bundle only manages the payload
  it installed itself (Burn tracks the state of exes it executed).
- Silent: `DuplitreeSetup.exe /quiet` (or `/quiet /log=file.log`);
  `INSTALL_EVERYTHING=1|0` on the command line forces the checkbox (any
  non-empty value other than `0` is treated as checked; default = checked
  only if Everything is absent).
WiX v6 gotchas the sources pin (see also `tmp/night/46-report.md`):
- The license RTF must be passed as the `WixUILicenseRtf` *bind variable*
  (`-bv "WixUILicenseRtf=..."`), not a plain `-define` (otherwise the UI
  linker XML-parses the RTF as source and fails with WIX0104).
- `-ext WixToolset.UI.wixext` (MSI) / `-ext WixToolset.BootstrapperApplications.wixext`
  (bundle) and `-b <packaging\msi>` are required by the dotnet tool build;
  the `bal:` namespace comes from the `WixToolset.BootstrapperApplications`
  package (the `WixToolset.Bal.wixext` NuGet package is a shim whose DLL
  name does not match its cache folder and is reported "damaged").
- `-arch x64` (v6 spelling of `--platform`); version via
  `-define DuplitreeVersion=...`.
- v6 bundles have no registry/file search elements: the Everything
  `ExePackage` uses `DetectCondition="0"` and the custom BA performs the
  real detection.
- The two per-user-profile components (LocalAppData marker folder, Start
  menu shortcut) key on HKCU registry values (ICE38/ICE43) and each
  user-profile directory carries a `RemoveFolder` row (ICE64); validation
  then passes with only ICE60 (versionless harvested files) and ICE91
  (intentional per-user marker file in a per-machine package) warnings.

Limitations:
- The EULA is not re-shown by the bundle (the MSI license dialog is skipped
  in the silent chain); the MIT licence text is on the options page.
- The shortcut's working directory is `%LOCALAPPDATA%\Duplitree` because the
  app writes its snapshot databases to a CWD-relative `tmp\` folder
  (`duplitree/cli.py`); the marker component creates that folder for the
  installing user. Other local users can run the exe but should launch it
  from a writable working directory of their own.
