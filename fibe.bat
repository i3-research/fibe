@echo off
REM ---------------------------------------------------------------------------
REM  fibe.bat
REM  Runs the FIBE command line with the local .venv, from any working folder.
REM  Usage:  fibe <command> [options]      e.g.  fibe run -d data.csv -t outcome -o results
REM ---------------------------------------------------------------------------
setlocal
set "PYTHONUTF8=1"
if not exist "%~dp0.venv\Scripts\python.exe" (
    echo [ERROR] Environment not found. Run setup_env.bat first.
    exit /b 1
)
set "PYTHONPATH=%~dp0;%PYTHONPATH%"
"%~dp0.venv\Scripts\python.exe" -m fibe %*
endlocal
