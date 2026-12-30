@echo off
setlocal
cd /d "%~dp0"
rem The Python environment lives outside OneDrive so it is not synced.
set "VENV=%USERPROFILE%\.cvd-risk-app\venv"

if not exist "%VENV%\ready.txt" (
  echo First run: installing Python packages. This happens once.
  python -m venv "%VENV%" || goto :failed
  "%VENV%\Scripts\python.exe" -m pip install -q --disable-pip-version-check -r backend\requirements.txt || goto :failed
  echo ok> "%VENV%\ready.txt"
)
if not exist "frontend\dist\index.html" (
  echo Building the interface...
  pushd frontend
  call npm ci --no-audit --no-fund || goto :failed
  call npm run build || goto :failed
  popd
)
if not exist "backend\.env" copy "backend\.env.example" "backend\.env" >nul
if "%~1"=="--setup-only" exit /b 0

cd backend
if not "%~1"=="--no-browser" start "" cmd /c "timeout /t 6 >nul & start http://localhost:8000"
echo.
echo CVD Risk is running at http://localhost:8000   Press Ctrl+C to stop.
"%VENV%\Scripts\python.exe" -m uvicorn app.main:app --port 8000
exit /b %errorlevel%

:failed
echo.
echo Setup failed. Check that Python 3.12 or newer and an internet connection are available.
pause
exit /b 1
