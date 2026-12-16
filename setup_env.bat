@echo off
REM ---------------------------------------------------------------------------
REM  setup_env.bat
REM  Creates a local Python environment (.venv) for FIBE in this folder and
REM  installs FIBE with its requirements. Run once; re-run to update packages.
REM  Needs Python 3.9 or newer (python.org installer, or Anaconda/Miniconda).
REM ---------------------------------------------------------------------------
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    echo [INFO] Existing environment found: %~dp0.venv
    goto install
)

set "PYEXE="
py -3 --version >nul 2>nul && set "PYEXE=py -3"
if not defined PYEXE ( python --version >nul 2>nul && set "PYEXE=python" )
if not defined PYEXE (
    echo [ERROR] Python was not found on PATH.
    echo         Install Python 3.9+ from https://www.python.org/downloads/ and tick "Add python.exe to PATH",
    echo         or run this script from an "Anaconda Prompt".
    exit /b 1
)
%PYEXE% -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)"
if errorlevel 1 ( echo [ERROR] Python 3.9 or newer is required. & exit /b 1 )
echo [INFO] Creating environment with: %PYEXE%
%PYEXE% -m venv .venv
if errorlevel 1 ( echo [ERROR] Could not create .venv. Delete the .venv folder and run setup_env.bat again. & exit /b 1 )

:install
".venv\Scripts\python.exe" -m pip --version >nul 2>nul
if errorlevel 1 ( ".venv\Scripts\python.exe" -m ensurepip --upgrade )
echo [INFO] Installing FIBE and its requirements...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
".venv\Scripts\python.exe" -m pip install -e .
if errorlevel 1 ( echo [ERROR] Package installation failed & exit /b 1 )
echo.
echo [INFO] Setup complete. Try:   fibe -h
endlocal
