#Requires -Version 5.1
<#
Builds the Duplitree Windows installer (per-machine MSI + bundle).
See packaging\BUILD.md, section "Installer", for prerequisites and switches.

Steps:
  1. Ensure the WiX Toolset v6 dotnet global tool is installed (user tool dir).
  2. Read the app version from the venv package and require dist\Duplitree
     (built by packaging\build_exe.ps1).
  3. Download and verify the Everything portable release (sha256 + Authenticode
     publisher) into tmp\msi-build; the zip is cached there on first download.
  4. Publish the custom bootstrapper application (packaging\msi\BA).
  5. wix build: Duplitree.msi, then DuplitreeSetup.exe (bundle), into
     dist\installer; wix msi validate on the MSI.

This script only compiles and validates. It never runs the built installer,
the bundle, or the Everything binary.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$root = Split-Path -Parent $PSScriptRoot                 # repo root (script lives in packaging\)
$msiDir = Join-Path $PSScriptRoot 'msi'
$dist = Join-Path $root 'dist'
$distApp = Join-Path $dist 'Duplitree'
$distInstaller = Join-Path $dist 'installer'
$scratch = Join-Path $root 'tmp\msi-build'
$everyDir = Join-Path $scratch 'everything'
$venvPython = Join-Path $root '.venv\Scripts\python.exe'
$wixToolDir = Join-Path $env:USERPROFILE '.dotnet\tools'
$wixExe = Join-Path $wixToolDir 'wix.exe'

$everythingVersion = '1.4.1.1032'
$everythingZipName = "Everything-$everythingVersion.x64.zip"
$everythingZipUrl = "https://www.voidtools.com/$everythingZipName"
$everythingZipSha256 = '698df475ec44e638f66f1b6a32d28fea613cec78d3b6310e6abe53431eeb940c'

function Write-Step([string]$text) { Write-Host "`n== $text" -ForegroundColor Cyan }

# --- 1. WiX Toolset v6 dotnet global tool -------------------------------------
Write-Step 'WiX Toolset v6 tool'
$env:Path = "$wixToolDir;$env:Path"
if (-not (Test-Path $wixExe)) {
    Write-Host "Installing WiX Toolset 6.0.2 into $wixToolDir ..."
    & dotnet tool install --global wix --version 6.0.2
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $wixExe)) {
        throw "Failed to install the WiX Toolset 6.0.2 dotnet tool."
    }
}
& $wixExe --version
Write-Host ("WiX tool: {0}" -f $wixExe)

# The MSI uses the standard UI (ui:WixUI) and the bundle uses the bal: schema
# (Overridable, CommandLineVariables); both extensions must be in the tool's
# extension cache for the dotnet tool build to see them. The bal namespace is
# served by the WixToolset.BootstrapperApplications extension package (the
# WixToolset.Bal.wixext package is a backward-compat shim whose DLL name does
# not match its cache folder).
foreach ($ext in @('WixToolset.UI.wixext', 'WixToolset.BootstrapperApplications.wixext')) {
    & $wixExe extension add "${ext}/6.0.2" -g
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to add ${ext} to the WiX extension cache."
    }
}

# --- 2. Inputs: version, PyInstaller output ------------------------------------
Write-Step 'Build inputs'
if (-not (Test-Path $venvPython)) {
    throw "Missing venv interpreter: $venvPython (create it and install the package first)."
}
$version = (& $venvPython -c "import duplitree; print(duplitree.__version__)") 2>&1 | Out-String
$version = $version.Trim()
if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrEmpty($version)) {
    throw "Could not read duplitree.__version__ from the venv package."
}
Write-Host ("Duplitree version: {0}" -f $version)

if (-not (Test-Path (Join-Path $distApp 'Duplitree.exe'))) {
    throw "dist\Duplitree\Duplitree.exe not found. Run packaging\build_exe.ps1 first."
}
$icon = Join-Path $PSScriptRoot 'duplitree.ico'
if (-not (Test-Path $icon)) {
    throw "Missing bundle icon: $icon"
}
New-Item -ItemType Directory -Force -Path $distInstaller | Out-Null
New-Item -ItemType Directory -Force -Path $everyDir | Out-Null

# --- 3. Everything portable release: download, verify, extract ------------------
Write-Step "Everything $everythingVersion (voidtools)"
$zipPath = Join-Path $scratch $everythingZipName
if (-not (Test-Path $zipPath)) {
    Write-Host "Downloading $everythingZipUrl ..."
    # Invoke-WebRequest is a cmdlet (no $LASTEXITCODE); a failed download
    # either throws ($ErrorActionPreference = 'Stop') or leaves no file.
    Invoke-WebRequest -Uri $everythingZipUrl -OutFile $zipPath
    if (-not (Test-Path $zipPath)) {
        throw "Download of the Everything release zip failed."
    }
}
$actualSha256 = (Get-FileHash -Algorithm SHA256 $zipPath).Hash.ToLowerInvariant()
if ($actualSha256 -ne $everythingZipSha256) {
    throw "SHA256 mismatch for ${everythingZipName}: expected ${everythingZipSha256}, got ${actualSha256}."
}
Write-Host ("Verified SHA256: {0}" -f $actualSha256)

$everythingExe = Join-Path $everyDir 'Everything.exe'
Expand-Archive -Path $zipPath -DestinationPath $everyDir -Force
if (-not (Test-Path $everythingExe)) {
    throw "Everything.exe not found after extracting $zipPath."
}
$sig = Get-AuthenticodeSignature $everythingExe
$subject = if ($sig.SignerCertificate) { $sig.SignerCertificate.Subject } else { '<unsigned>' }
if ($sig.SignatureType -ne 'Authenticode' -or $sig.Status -ne 'Valid' -or
    $subject -notmatch 'voidtools') {
    throw "Unexpected Authenticode signature on ${everythingExe} (type: $($sig.SignatureType), status: $($sig.Status), subject: $subject)."
}
Write-Host ("Verified publisher: {0}" -f $subject)
Write-Host ("Using: {0}" -f $everythingExe)

# --- 4. Custom bootstrapper application -----------------------------------------
Write-Step 'Bootstrapper application'
$baProject = Join-Path $msiDir 'BA\DuplitreeBA.csproj'
& dotnet publish $baProject -c Release --nologo
if ($LASTEXITCODE -ne 0) {
    throw "dotnet publish of the bootstrapper application failed."
}
$baPublish = Join-Path $msiDir 'BA\bin\Release\net48\win-x64\publish'
$baExe = Join-Path $baPublish 'DuplitreeBA.exe'
$baApi = Join-Path $baPublish 'WixToolset.BootstrapperApplicationApi.dll'
$baNative = Join-Path $baPublish 'mbanative.dll'
foreach ($file in @($baExe, $baApi, $baNative)) {
    if (-not (Test-Path $file)) {
        throw "Missing bootstrapper application artifact: $file"
    }
}
Write-Host ("BA: {0}" -f $baExe)

# --- 5. WiX builds: MSI, bundle, validation --------------------------------------
Write-Step 'WiX: Duplitree.msi'
$duplitreeMsi = Join-Path $distInstaller 'Duplitree.msi'
# The license RTF must be passed as the WixUILicenseRtf *bind variable* (-bv):
# with a plain -define the UI linker treats the Text/@SourceFile path as a wxs
# source file and fails (WIX0104, XML parse of the RTF).
& $wixExe build (Join-Path $msiDir 'Duplitree.wxs') -ext WixToolset.UI.wixext -arch x64 `
    -b $msiDir `
    -define DuplitreeVersion=$version `
    -define DistRoot=$dist `
    -bv "WixUILicenseRtf=$(Join-Path $msiDir 'license.rtf')" `
    -o $duplitreeMsi
if ($LASTEXITCODE -ne 0) {
    throw "wix build of Duplitree.wxs failed."
}

Write-Step 'WiX: DuplitreeSetup.exe'
$setupExe = Join-Path $distInstaller 'DuplitreeSetup.exe'
& $wixExe build (Join-Path $msiDir 'Bundle.wxs') -ext WixToolset.BootstrapperApplications.wixext -arch x64 `
    -b $msiDir `
    -define DuplitreeVersion=$version `
    -define DuplitreeMsi=$duplitreeMsi `
    -define EverythingExe=$everythingExe `
    -define BAExe=$baExe `
    -define BAApi=$baApi `
    -define BANative=$baNative `
    -o $setupExe
if ($LASTEXITCODE -ne 0) {
    throw "wix build of Bundle.wxs failed."
}

Write-Step 'Validate'
& $wixExe msi validate $duplitreeMsi
if ($LASTEXITCODE -ne 0) {
    throw "wix msi validate failed."
}

# --- Summary ---------------------------------------------------------------------
Write-Step 'Done'
foreach ($file in @($duplitreeMsi, $setupExe)) {
    $item = Get-Item $file
    Write-Host ("{0}  ({1:N1} MB)" -f $item.FullName, ($item.Length / 1MB))
}
Write-Host "INSTALLER OK: $distInstaller"
