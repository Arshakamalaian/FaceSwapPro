@echo off
cd /d "%~dp0"
if not exist "cache\tmp" mkdir "cache\tmp"
if not exist "cache\cuda" mkdir "cache\cuda"
if not exist "logs" mkdir "logs"
set "TEMP=%~dp0cache\tmp"
set "TMP=%~dp0cache\tmp"
set "CUDA_CACHE_PATH=%~dp0cache\cuda"
set "TORCH_HOME=%~dp0cache\torch"

set "PY_EXE=F:\Rope\venv\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "PY_EXE=.venv\Scripts\python.exe"
if not exist "%PY_EXE%" (
    echo Python runtime not found. Check run.bat.
    pause
    exit /b 1
)
"%PY_EXE%" main.py
pause
