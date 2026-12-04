@echo off
setlocal
pushd "%~dp0"

set "PID_FILE=%~dp0data\logs\dms_pids.txt"
if not exist "%PID_FILE%" (
    echo [INFO] No active DMS PID tracking file found at "%PID_FILE%".
    echo        Nothing stopped ^(unrelated Python/Node processes are untouched^).
    popd
    exit /b 0
)

echo [STOP] Stopping processes launched by DMS...
powershell -NoProfile -Command ^
  "$pids = Get-Content '%PID_FILE%' | Where-Object { $_ -match '^\d+$' }; " ^
  "foreach ($procId in $pids) { " ^
  "  $children = Get-CimInstance Win32_Process | Where-Object { $_.ParentProcessId -eq [int]$procId }; " ^
  "  foreach ($c in $children) { Stop-Process -Id $c.ProcessId -Force -ErrorAction SilentlyContinue }; " ^
  "  Stop-Process -Id ([int]$procId) -Force -ErrorAction SilentlyContinue; " ^
  "}"

del /q "%PID_FILE%" >nul 2>&1
echo [OK] DMS application processes stopped cleanly.
popd
exit /b 0
