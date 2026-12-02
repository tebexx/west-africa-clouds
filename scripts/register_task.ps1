# Register (and optionally start) the "Bora build cube" scheduled task.
#
# Run ONCE from an *administrator* PowerShell (S4U tasks need elevation to be created):
#     powershell -ExecutionPolicy Bypass -File scripts\register_task.ps1 -Start
#
# S4U logon = runs whether you are connected or not, without storing your password
# (it has no access to network shares, which the pipeline does not need).
param([switch]$Start)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$name = "Bora build cube"

$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$root\scripts\build_cube.ps1`"" `
    -WorkingDirectory $root
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" `
    -LogonType S4U -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Days 3) `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
    -MultipleInstances IgnoreNew

Register-ScheduledTask -TaskName $name -Force -Action $action -Principal $principal `
    -Settings $settings `
    -Description "Bora: download, crop and write the full SEVIRI/CLM data cube (resumable)." |
    Out-Null
Write-Host "Registered task '$name'."

if ($Start) {
    Start-ScheduledTask -TaskName $name
    Write-Host "Started. Progress: outputs\logs\build_full_*.log  |  bora-cube-summary"
}
