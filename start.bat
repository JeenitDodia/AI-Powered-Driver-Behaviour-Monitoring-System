@echo off
setlocal
pushd "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found. Please run setup.bat first.
    popd
    exit /b 1
)
if not exist "frontend\node_modules" (
    echo [ERROR] Frontend node_modules not found. Please run setup.bat first.
    popd
    exit /b 1
)

if not exist "data\logs" mkdir "data\logs"
set "PID_FILE=%~dp0data\logs\dms_pids.txt"
if exist "%PID_FILE%" del /q "%PID_FILE%"

echo [START] Launching FastAPI Backend on http://127.0.0.1:8000 ...
powershell -NoProfile -Command "$p = Start-Process -FilePath '%~dp0venv\Scripts\python.exe' -ArgumentList '-m','uvicorn','backend.app.main:app','--host','127.0.0.1','--port','8000' -WorkingDirectory '%~dp0' -PassThru -WindowStyle Minimized; Add-Content -Path '%PID_FILE%' -Value $p.Id"

echo [WAIT] Waiting for backend /api/health readiness...
set /a TRIES=0
:wait_backend
set /a TRIES+=1
powershell -NoProfile -Command "try { $r = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/api/health' -TimeoutSec 2; if ($r.status -eq 'ok') { exit 0 } else { exit 1 } } catch { exit 1 }"
if %errorlevel%==0 goto backend_ready
if %TRIES% GEQ 25 (
    echo [WARN] Backend did not report ready within timeout; check logs under data\logs\dms.log.
    goto start_frontend
)
timeout /t 1 /nobreak >nul
goto wait_backend

:backend_ready
echo [OK] Backend is healthy.

:start_frontend
echo [START] Launching React Vite Frontend on http://localhost:5173 ...
powershell -NoProfile -Command "$p = Start-Process -FilePath 'cmd.exe' -ArgumentList '/c','npm','run','dev' -WorkingDirectory '%~dp0frontend' -PassThru -WindowStyle Minimized; Add-Content -Path '%PID_FILE%' -Value $p.Id"

timeout /t 2 /nobreak >nul
echo.
echo ============================================================================
echo  AI-Powered Driver Behaviour Monitoring System Running
echo  Frontend Dashboard : http://localhost:5173
echo  Backend API        : http://127.0.0.1:8000
echo  Swagger API Docs   : http://127.0.0.1:8000/docs
echo  To stop services cleanly, run: stop.bat
echo ============================================================================
start "" "http://localhost:5173"

popd
exit /b 0
