@echo off
setlocal
pushd "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found. Run setup.bat first.
    popd
    exit /b 1
)

echo [TEST 1/3] Running Backend Pytest Suite...
"%~dp0venv\Scripts\python.exe" -m pytest "backend\tests" -v
if not %errorlevel%==0 (
    echo [FAIL] Backend pytest suite failed.
    popd
    exit /b 1
)

echo [TEST 2/3] Running Frontend ESLint...
pushd "frontend"
call npm run lint
if not %errorlevel%==0 (
    echo [FAIL] Frontend lint failed.
    popd
    popd
    exit /b 1
)

echo [TEST 3/3] Building Frontend Production Bundle...
call npm run build
if not %errorlevel%==0 (
    echo [FAIL] Frontend production build failed.
    popd
    popd
    exit /b 1
)
popd

echo.
echo [PASS] All automated backend and frontend checks passed!
popd
exit /b 0
