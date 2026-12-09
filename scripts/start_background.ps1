<#
.SYNOPSIS
    Starts the EA-LearningX Python service silently in the background (detached via pythonw.exe).
    Survives closing PowerShell and Antigravity. Logs to logs/bot.log.
#>
$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PythonWExe  = Join-Path $ProjectRoot ".venv\Scripts\pythonw.exe"
$PythonExe   = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$RunnerExe   = if (Test-Path $PythonWExe) { $PythonWExe } else { $PythonExe }
$StopScript  = Join-Path $PSScriptRoot "stop_bot.ps1"
$LogFile     = Join-Path $ProjectRoot "logs\bot.log"

if (-not (Test-Path $RunnerExe)) {
    throw "Virtual environment Python not found at $RunnerExe. Run .\scripts\run_bot.ps1 once first."
}

if (Test-Path $StopScript) {
    & $StopScript
    Start-Sleep -Seconds 2
}

$proc = Start-Process -FilePath $RunnerExe -ArgumentList "-m", "python.src.main" -WorkingDirectory $ProjectRoot -WindowStyle Hidden -PassThru
Start-Sleep -Seconds 3

$alive = Get-CimInstance Win32_Process | Where-Object {
    $_.Name -match "python" -and $_.CommandLine -match "python\.src\.main"
}

if (-not $alive) {
    throw "EA-LearningX exited immediately after startup. Check $LogFile for details."
}

$pids = ($alive | ForEach-Object { $_.ProcessId }) -join ", "
Write-Host "Started EA-LearningX silently in background (PID: $pids)." -ForegroundColor Green
Write-Host "Safe to close PowerShell and Antigravity." -ForegroundColor Cyan
Write-Host "Logs : Get-Content `"$LogFile`" -Tail 20 -Wait"
Write-Host "Stop : .\scripts\stop_bot.ps1"
