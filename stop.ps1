# Stop the Qwen4-8G-JitRL stack and its text overlay.
param(
    [string]$StackRoot = (Split-Path -Parent $PSScriptRoot),
    [string]$StateDir = (Join-Path $StackRoot 'strata-data\jitrl')
)

$ErrorActionPreference = 'SilentlyContinue'
$RepoRoot = $PSScriptRoot
$env:LOCALAPPDATA = Join-Path $StackRoot 'localappdata'
$env:STRATA_COMPONENTS_DIR = Join-Path $StackRoot 'runtime\strata\components'
$env:STRATA_DATA_DIR = Join-Path $StackRoot 'strata-data'

$overlayPidFile = Join-Path $StateDir 'overlay.pid'
if (Test-Path -LiteralPath $overlayPidFile) {
    $overlayPid = [int](Get-Content -LiteralPath $overlayPidFile -Raw)
    $p = Get-Process -Id $overlayPid -ErrorAction SilentlyContinue
    if ($p) { Stop-Process -Id $overlayPid -Force; Write-Host "overlay stopped: pid=$overlayPid" }
    Remove-Item -LiteralPath $overlayPidFile -Force -ErrorAction SilentlyContinue
}

$apiPidFile = Join-Path $StateDir 'api.pid'
if (Test-Path -LiteralPath $apiPidFile) {
    $apiPid = [int](Get-Content -LiteralPath $apiPidFile -Raw)
    $p = Get-Process -Id $apiPid -ErrorAction SilentlyContinue
    if ($p) { Stop-Process -Id $apiPid -Force; Write-Host "JitRL API stopped: pid=$apiPid" }
    Remove-Item -LiteralPath $apiPidFile -Force -ErrorAction SilentlyContinue
}

# Stop only the Strata processes that belong to this portable folder.
$targets = Get-CimInstance Win32_Process | Where-Object {
    $_.CommandLine -and
    $_.Name -in @('strata.exe','strata-vision.exe','python.exe') -and
    $_.CommandLine -like "*$StackRoot*"
}
foreach ($t in $targets) {
    try { Stop-Process -Id $t.ProcessId -Force; Write-Host "Qwen4 process stopped: pid=$($t.ProcessId)" } catch { }
}

Start-Sleep -Seconds 2
Write-Host "Stopped."
