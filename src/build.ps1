# Windows build for snipocr (and snipocr-live). Needs MSVC (Visual Studio 2022 or later, any
# edition, or the free Build Tools for Visual Studio with "Desktop development with C++") and an
# active Python environment with requirements.txt installed (OpenVINO, CMake, Ninja, ...), for
# example: uv venv; uv pip install -r requirements.txt; .venv\Scripts\Activate.ps1
#   pwsh -File src\build.ps1            build src\build\snipocr.exe, then verify
#                                       (--self-test-merge + live_model_test)
#   pwsh -File src\build.ps1 -NoTest    build only
param([switch]$NoTest)
$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Root = Split-Path -Parent $Here

function Invoke-Native {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "failed (exit $LASTEXITCODE): $Exe $($Arguments -join ' ')" }
}

# OpenVINO, CMake and Ninja come from the active Python environment (requirements.txt).
$EnvHint = "activate a Python environment with requirements.txt installed, e.g. uv venv && uv pip install -r requirements.txt"
$OvDir = $null
if (Get-Command python -ErrorAction SilentlyContinue) {
    # try/catch: Windows PowerShell 5.1 turns redirected stderr of a failing native command into
    # a terminating error under ErrorActionPreference Stop.
    try {
        # All output first, no `| Select-Object -First 1`: stopping the pipeline early can leave
        # $LASTEXITCODE unset ($null in a fresh process), which a `-ne 0` check reads as a failure.
        $out = @(& python -c "import openvino, pathlib; print(pathlib.Path(openvino.__file__).parent / 'cmake')" 2>$null)
        if ($LASTEXITCODE -eq 0 -and $out.Count -gt 0) { $OvDir = $out[0] }
    } catch { $OvDir = $null }
}
if (-not $OvDir -or -not (Get-Command cmake -ErrorAction SilentlyContinue) -or -not (Get-Command ninja -ErrorAction SilentlyContinue)) {
    throw $EnvHint
}

# Formula detector: SNIPOCR_MFD_ONNX, else models\formula-det\mfd-yolo26s-v9e\mfd.onnx, else fail.
$MfdLocal = Join-Path $Root "models\formula-det\mfd-yolo26s-v9e\mfd.onnx"
if ($env:SNIPOCR_MFD_ONNX) { $Mfd = $env:SNIPOCR_MFD_ONNX }
elseif (Test-Path $MfdLocal) { $Mfd = $MfdLocal }
else { throw "formula detector not found: set SNIPOCR_MFD_ONNX or put mfd.onnx at $MfdLocal" }

# Build dir: SNIPOCR_BUILD_DIR (use a local disk such as C:\build\snipocr when the repo is on a
# network or UNC path), else src\build.
if ($env:SNIPOCR_BUILD_DIR) { $Build = $env:SNIPOCR_BUILD_DIR }
else { $Build = Join-Path $Here "build" }

Write-Output "source:    $Here"
Write-Output "build dir: $Build"
Write-Output "openvino:  $OvDir"
Write-Output "mfd model: $Mfd"
if (-not (Test-Path (Join-Path $OvDir "OpenVINOConfig.cmake"))) {
    throw "OpenVINOConfig.cmake not found in $OvDir"
}
if (-not (Test-Path $Mfd)) { throw "mfd model not found: $Mfd (set SNIPOCR_MFD_ONNX)" }
# A build dir configured by another generator (such as Visual Studio) cannot be reused with Ninja.
$Cache = Join-Path $Build "CMakeCache.txt"
if ((Test-Path $Cache) -and -not (Select-String -Path $Cache -Pattern '^CMAKE_GENERATOR:INTERNAL=Ninja$' -Quiet)) {
    throw "$Build was configured with another CMake generator: move it away (for example to the Recycle Bin) or set SNIPOCR_BUILD_DIR to a new folder"
}

# MSVC: find any Visual Studio 2022+ / Build Tools install with the C++ tools and import the
# environment of its vcvars64.bat into this session (Ninja needs cl.exe, link.exe, INCLUDE, LIB).
$VsWhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
$VsPath = $null
if (Test-Path $VsWhere) {
    $VsPath = (& $VsWhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1)
}
$VcVars = $null
if ($VsPath) { $VcVars = Join-Path $VsPath "VC\Auxiliary\Build\vcvars64.bat" }
if (-not $VcVars -or -not (Test-Path $VcVars)) {
    throw "MSVC not found. Install 'Build Tools for Visual Studio' (free) with the 'Desktop development with C++' workload, or Visual Studio 2022 or later with that workload."
}
Write-Output "msvc:      $VsPath"
# cmd.exe cannot use a UNC path as its working directory, so everything runs from %TEMP%.
$bat = Join-Path $env:TEMP "snipocr_vcvars.bat"
@"
@echo off
call "$VcVars" >nul
if errorlevel 1 exit /b 1
set
"@ | Set-Content -Path $bat -Encoding ASCII
Push-Location $env:TEMP
try {
    $vars = cmd /c $bat
    if ($LASTEXITCODE -ne 0) { throw "vcvars64.bat failed: $VcVars" }
} finally { Pop-Location }
foreach ($line in $vars) {
    if ($line -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], "Process") }
}
foreach ($tool in "cmake", "ninja", "cl") {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { throw "$tool not found on PATH" }
}

# Configure with the "windows" preset (src\CMakePresets.json: Ninja, Release); optional
# pass-through of the other CMake cache variables.
$Cfg = @("-S", $Here, "-B", $Build, "--preset", "windows", "-DOpenVINO_DIR=$OvDir", "-DSNIPOCR_MFD_ONNX=$Mfd")
foreach ($v in "SNIPOCR_DET_ONNX", "SNIPOCR_REC_ONNX", "SNIPOCR_IR_DIR", "SNIPOCR_IR_INT8_DIR", "SNIPOCR_KEYS_FILE", "SNIPOCR_VOCAB_FILE", "SNIPOCR_CONFIG_DIR") {
    $val = [Environment]::GetEnvironmentVariable($v)
    if ($val) { $Cfg += "-D$v=$val"; Write-Output "${v}: $val" }
}

Push-Location $env:TEMP
try {
    Invoke-Native "cmake" $Cfg
    Invoke-Native "cmake" @("--build", $Build)
    Write-Output (Join-Path $Build "snipocr.exe")

    if (-not $NoTest) {
        Write-Output "verify: snipocr --self-test-merge"
        Invoke-Native (Join-Path $Build "snipocr.exe") @("--self-test-merge")
        Write-Output "verify: live_model_test"
        Invoke-Native "cmake" @("--build", $Build, "--target", "live_model_test")
        Invoke-Native (Join-Path $Build "live_model_test.exe") @()
        Write-Output "verify: ok"
    }
} finally { Pop-Location }
