@echo off
setlocal
cd /d "%~dp0"
if not exist "cache\tmp" mkdir "cache\tmp"
if not exist "cache\cuda" mkdir "cache\cuda"
if not exist "logs" mkdir "logs"
set "TEMP=%~dp0cache\tmp"
set "TMP=%~dp0cache\tmp"
set "CUDA_CACHE_PATH=%~dp0cache\cuda"
set "TORCH_HOME=%~dp0cache\torch"

set "PY_EXE="
if exist ".venv\Scripts\python.exe" set "PY_EXE=.venv\Scripts\python.exe"
if not defined PY_EXE if defined FACESWAPPRO_PYTHON if exist "%FACESWAPPRO_PYTHON%" set "PY_EXE=%FACESWAPPRO_PYTHON%"
if not defined PY_EXE (
    where python >nul 2>nul
    if not errorlevel 1 set "PY_EXE=python"
)

if not defined PY_EXE (
    echo [ERROR] Python runtime not found.
    echo Run install.bat first, or set FACESWAPPRO_PYTHON to your python.exe path.
    pause
    exit /b 1
)

"%PY_EXE%" main.py
pause
