# Build the full data cube unattended (e.g. from a Windows scheduled task).
#
# Runs bora-build-cube up to $Passes times: the pipeline is resumable, so each extra pass only
# retries the slots that failed (network hiccups, Data Store timeouts). Output goes to a
# timestamped log in outputs/logs/.
#
# Usage (PowerShell):  powershell -ExecutionPolicy Bypass -File scripts\build_cube.ps1
param(
    [int]$Passes = 3,
    [int]$Workers = 0,         # 0 = use download.workers from configs/data.yaml
    [string]$Extra = ""        # extra CLI arguments, e.g. "--dry-run"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $root ".venv\Scripts\bora-build-cube.exe"
$logDir = Join-Path $root "outputs\logs"
New-Item -ItemType Directory -Force $logDir | Out-Null
$log = Join-Path $logDir ("build_full_{0}.log" -f (Get-Date -Format "yyyyMMdd_HHmm"))
$env:PYTHONIOENCODING = "utf-8"

Set-Location $root
$cliArgs = @()
if ($Workers -gt 0) { $cliArgs += @("--workers", $Workers) }
if ($Extra) { $cliArgs += $Extra }

for ($pass = 1; $pass -le $Passes; $pass++) {
    "=== pass $pass/$Passes started $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 $log
    # cmd redirection keeps Python's stderr as plain text in the log
    cmd /c "`"$exe`" $($cliArgs -join ' ') >> `"$log`" 2>&1"
    $code = $LASTEXITCODE
    "=== pass $pass finished $(Get-Date -Format s) exit=$code" | Out-File -Append -Encoding utf8 $log
    if ($code -eq 0) { break }
    Start-Sleep -Seconds 300   # give the network / Data Store a moment before retrying
}
exit $code
