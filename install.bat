@echo off
setlocal
cd /d "%~dp0"

echo ============================================
echo   FaceSwapPro - Windows Environment Setup
echo ============================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python 3.10-3.12 was not found on PATH.
    echo Install Python 3.12 from https://www.python.org/downloads/ and check "Add Python to PATH".
    pause
    exit /b 1
)

if not exist "models" mkdir "models"
if not exist "cache\tmp" mkdir "cache\tmp"
if not exist "cache\cuda" mkdir "cache\cuda"
if not exist "cache\media" mkdir "cache\media"
if not exist "logs" mkdir "logs"
if not exist "output" mkdir "output"

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment in .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv.
        pause
        exit /b 1
    )
) else (
    echo [1/3] Reusing existing .venv ...
)

set "PIP_EXE=.venv\Scripts\pip.exe"
set "PY_EXE=.venv\Scripts\python.exe"

echo [2/3] Installing PyTorch (CUDA 12.8) ...
"%PY_EXE%" -m pip install --upgrade pip
"%PIP_EXE%" install torch --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 (
    echo [WARN] CUDA 12.8 wheel install failed; continuing with default requirements.txt.
)

echo [3/3] Installing dependencies from requirements.txt ...
"%PIP_EXE%" install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Dependency installation failed. Check the messages above.
    pause
    exit /b 1
)

echo.
echo ============================================
echo   Setup complete!
echo ============================================
echo Next step: place the required ONNX model files inside the "models\" folder
echo (see README.md -> "Model Setup" for the exact file list).
echo Then double-click run.bat to launch FaceSwapPro!
echo.
pause
