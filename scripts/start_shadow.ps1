<#
.SYNOPSIS
    Starts the Phase 3 read-only M5 IFVG Shadow Logger silently in the background.
    Survives closing PowerShell and Antigravity. Logs to logs/shadow_m5_ifvg.log.
    NEVER touches the live EA-LearningX bot (python.src.main).
#>
$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PythonWExe  = Join-Path $ProjectRoot ".venv\Scripts\pythonw.exe"
$PythonExe   = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$RunnerExe   = if (Test-Path $PythonWExe) { $PythonWExe } else { $PythonExe }
$StopScript  = Join-Path $PSScriptRoot "stop_shadow.ps1"
$LogFile     = Join-Path $ProjectRoot "logs\shadow_m5_ifvg.log"
$ScriptPath  = Join-Path $ProjectRoot "scripts\shadow_m5_ifvg.py"

if (-not (Test-Path $RunnerExe)) {
    throw "Virtual environment Python not found at $RunnerExe."
}

if (Test-Path $StopScript) {
    & $StopScript
    Start-Sleep -Seconds 1
}

$null = Start-Process -FilePath $RunnerExe -ArgumentList $ScriptPath, "--run" -WorkingDirectory $ProjectRoot -WindowStyle Hidden -PassThru
Start-Sleep -Seconds 3

$alive = Get-CimInstance Win32_Process | Where-Object {
    $_.Name -match "python" -and $_.CommandLine -match "shadow_m5_ifvg\.py"
}

if (-not $alive) {
    throw "M5 IFVG Shadow Logger exited immediately after startup. Check $LogFile for details."
}

$pids = ($alive | ForEach-Object { $_.ProcessId }) -join ", "
Write-Host "Started M5 IFVG Shadow Logger silently in background (PID: $pids)." -ForegroundColor Green
Write-Host "Logs   : Get-Content `"$LogFile`" -Tail 20 -Wait"
Write-Host "Report : .\.venv\Scripts\python.exe scripts\shadow_m5_ifvg.py --report"
Write-Host "Stop   : .\scripts\stop_shadow.ps1"
