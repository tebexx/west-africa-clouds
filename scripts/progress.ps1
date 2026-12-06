# Progress bar for the unattended cube build (reads the latest outputs/logs/build_full_*.log).
#
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\progress.ps1          # once
#         powershell -ExecutionPolicy Bypass -File scripts\progress.ps1 -Watch   # refresh every 30 s (Ctrl+C to quit)
param([switch]$Watch, [int]$Seconds = 30)

$root = Split-Path -Parent $PSScriptRoot

function Show-Progress {
    $log = Get-ChildItem (Join-Path $root "outputs\logs\build_full_*.log") -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime | Select-Object -Last 1
    if (-not $log) { Write-Host "No build log yet."; return }
    $lines = Get-Content $log.FullName
    $last = $lines | Select-String -Pattern '\[(\d+)/(\d+)\] (\S+ \S+) (.*) \| ETA (.+)$' | Select-Object -Last 1
    # case-sensitive: retry warnings ("attempt 1/5 failed") are not failed slots
    $failed = @($lines | Select-String -CaseSensitive -Pattern '\] \S+ \S+ FAILED: ').Count
    $end = $lines | Select-String -Pattern '=== pass \d+ finished' | Select-Object -Last 1
    Write-Host ("Log: {0}   (updated {1:HH:mm:ss})" -f $log.Name, $log.LastWriteTime)
    if (-not $last) { Write-Host "Searching the catalogue / starting workers..."; return }
    $done, $total = [int]$last.Matches[0].Groups[1].Value, [int]$last.Matches[0].Groups[2].Value
    $pct = 100.0 * $done / $total
    $width = 40
    $fill = [int]([math]::Floor($width * $done / $total))
    $bar = ("#" * $fill) + ("-" * ($width - $fill))
    Write-Host ("[{0}] {1,5:N1}%  {2}/{3} slots   ETA {4}" -f $bar, $pct, $done, $total, $last.Matches[0].Groups[5].Value)
    Write-Host ("Last slot: {0}  {1}   |  failed so far: {2}" -f $last.Matches[0].Groups[3].Value, $last.Matches[0].Groups[4].Value, $failed)
    if ($end) { Write-Host $end.Line }
}

if ($Watch) {
    while ($true) { Clear-Host; Show-Progress; Start-Sleep -Seconds $Seconds }
} else {
    Show-Progress
}
