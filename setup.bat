@echo off
setlocal enabledelayedexpansion
pushd "%~dp0"

echo ============================================================================
echo  AI-Powered Driver Behaviour Monitoring System - Environment Setup
echo ============================================================================

REM 1. Locate compatible Python (prefer 3.12 or 3.11; fallback to default python)
set "PYTHON_CMD="
where py >nul 2>&1
if %errorlevel%==0 (
    py -3.12 --version >nul 2>&1 && set "PYTHON_CMD=py -3.12"
    if not defined PYTHON_CMD (
        py -3.11 --version >nul 2>&1 && set "PYTHON_CMD=py -3.11"
    )
)
if not defined PYTHON_CMD (
    where python >nul 2>&1
    if %errorlevel%==0 (
        set "PYTHON_CMD=python"
    ) else (
        echo [ERROR] Python 3.11 or 3.12 was not found on PATH. Install Python 3.11/3.12 first.
        popd
        exit /b 1
    )
)
echo [INFO] Using Python command: %PYTHON_CMD%
%PYTHON_CMD% --version

REM 2. Verify Node.js & npm
where node >nul 2>&1
if not %errorlevel%==0 (
    echo [ERROR] Node.js was not found on PATH. Install Node.js 18+ first.
    popd
    exit /b 1
)
where npm >nul 2>&1
if not %errorlevel%==0 (
    echo [ERROR] npm was not found on PATH.
    popd
    exit /b 1
)
node --version
call npm --version

REM 3. Create virtual environment if missing
if not exist "venv\Scripts\python.exe" (
    echo [STEP] Creating Python virtual environment in "%~dp0venv"...
    %PYTHON_CMD% -m venv "venv"
    if not %errorlevel%==0 (
        echo [ERROR] Failed creating virtual environment.
        popd
        exit /b 1
    )
)

set "VENV_PY=%~dp0venv\Scripts\python.exe"
"%VENV_PY%" -m pip install --upgrade pip setuptools wheel
if not %errorlevel%==0 (
    echo [ERROR] Failed upgrading pip inside venv.
    popd
    exit /b 1
)

REM 4. Check NVIDIA GPU availability before installing PyTorch
set "HAS_CUDA=0"
where nvidia-smi >nul 2>&1
if %errorlevel%==0 (
    nvidia-smi >nul 2>&1 && set "HAS_CUDA=1"
)

"%VENV_PY%" -c "import torch" >nul 2>&1
if not %errorlevel%==0 (
    if "!HAS_CUDA!"=="1" (
        echo [INFO] NVIDIA GPU detected. Installing PyTorch with CUDA 12.6...
        "%VENV_PY%" -m pip install torch==2.14.1+cu126 torchvision==0.29.1+cu126 --index-url https://download.pytorch.org/whl/cu126
        if not !errorlevel!==0 (
            echo [WARN] CUDA PyTorch install failed. Falling back to CPU PyTorch...
            echo        Manual CUDA instructions: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
            "%VENV_PY%" -m pip install torch torchvision
        )
    ) else (
        echo [INFO] No NVIDIA GPU detected. Installing CPU PyTorch...
        "%VENV_PY%" -m pip install torch torchvision
    )
) else (
    echo [OK] PyTorch already installed in venv.
)

REM 5. Install backend requirements
echo [STEP] Installing backend dependencies...
"%VENV_PY%" -m pip install -r "backend\requirements.txt"
if not %errorlevel%==0 (
    echo [ERROR] Failed installing backend\requirements.txt
    popd
    exit /b 1
)

REM 6. Install frontend dependencies
echo [STEP] Installing frontend npm dependencies...
pushd "frontend"
call npm install
if not %errorlevel%==0 (
    echo [ERROR] npm install failed inside frontend\
    popd
    popd
    exit /b 1
)
popd

REM 7. Initialize directories, SQLite DB, audio chimes, and pretrained models
echo [STEP] Initializing SQLite database and audio alerts...
"%VENV_PY%" "scripts\initialise_database.py"
if not %errorlevel%==0 (
    echo [ERROR] Database initialization failed.
    popd
    exit /b 1
)

echo [STEP] Downloading official pretrained CV models...
"%VENV_PY%" "scripts\download_models.py"
if not %errorlevel%==0 (
    echo [WARN] One or more model downloads failed. Check internet connection and re-run scripts\download_models.py.
)

echo [STEP] Environment Verification Report:
"%VENV_PY%" "scripts\check_environment.py"

echo.
echo [SUCCESS] Setup complete! Run start.bat to launch the application.
popd
exit /b 0
