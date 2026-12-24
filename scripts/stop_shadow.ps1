<#
.SYNOPSIS
    Stops any running Phase 3 M5 IFVG Shadow Logger on this Windows PC.
    NEVER touches the live EA-LearningX bot (python.src.main).
#>
$ErrorActionPreference = "SilentlyContinue"

$procs = Get-CimInstance Win32_Process | Where-Object {
    $_.Name -match "python" -and $_.CommandLine -match "shadow_m5_ifvg\.py"
}

if (-not $procs) {
    Write-Host "No running M5 IFVG Shadow Logger found." -ForegroundColor Yellow
    exit 0
}

foreach ($p in $procs) {
    Stop-Process -Id $p.ProcessId -Force
    Write-Host "Stopped M5 IFVG Shadow Logger (PID $($p.ProcessId))." -ForegroundColor Green
}
