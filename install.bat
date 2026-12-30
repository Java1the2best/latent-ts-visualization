@echo off
chcp 65001 >nul
title Install LSTM-VAE System
setlocal enabledelayedexpansion

echo ============================================================
echo    Latent Space Visualization - Installer
echo ============================================================
echo.

cd /d "%~dp0"
set PROJECT_ROOT=%cd%
echo [INFO] Project: %PROJECT_ROOT%
echo.

REM ---- Check Python ----
echo [INFO] Checking Python...
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found!
    echo         Install Python 3.10 (recommended) or 3.9-3.12
    echo         Download: https://www.python.org/downloads/
    echo         IMPORTANT: Check "Add Python to PATH" during install!
    pause
    exit /b 1
)

for /f "tokens=2" %%i in ('python --version 2^>^&1') do set PY_VER=%%i
echo [INFO] Python %PY_VER%

echo.
echo Installation mode:
echo   [1] venv (recommended, lightweight)
echo   [2] conda (requires Anaconda/Miniconda)
echo   [3] System pip (not recommended, may conflict)
echo.
set /p CHOICE="Enter 1/2/3: "

if "%CHOICE%"=="2" goto :conda
if "%CHOICE%"=="3" goto :pip
goto :venv

REM ============================================================
:venv
echo.
echo [INFO] Creating virtual environment (venv)...

if exist "backend\venv\Scripts\python.exe" (
    echo [INFO] Existing venv found, skipping creation
) else (
    python -m venv "backend\venv"
    if errorlevel 1 (
        echo [ERROR] Failed to create venv!
        pause
        exit /b 1
    )
    echo [INFO] Venv created
)

echo [INFO] Activating venv...
call "backend\venv\Scripts\activate.bat"

echo [INFO] Upgrading pip...
python -m pip install --upgrade pip -q

echo [INFO] Installing dependencies (10-30 min)...
echo [INFO] Installing tensorflow==2.15.0...
pip install tensorflow==2.15.0

echo [INFO] Installing other dependencies...
pip install flask==2.3.3 flask-cors==4.0.0 numpy==1.24.3 pandas==2.0.3 scikit-learn==1.3.2 umap-learn==0.5.6 werkzeug==2.3.7 python-dotenv==1.0.1

goto :verify

REM ============================================================
:conda
echo.
conda --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Conda not found!
    echo         Install Anaconda or Miniconda first
    echo         https://docs.conda.io/en/latest/miniconda.html
    pause
    exit /b 1
)

echo [INFO] Creating conda environment: latent_ts_viz
conda env list | findstr "latent_ts_viz" >nul 2>&1
if errorlevel 1 (
    conda create -n latent_ts_viz python=3.10 -y
    if errorlevel 1 (
        echo [ERROR] Failed to create conda environment!
        pause
        exit /b 1
    )
    echo [INFO] Conda env created
) else (
    echo [INFO] Conda env already exists
)

echo [INFO] Activating and installing...
call conda activate latent_ts_viz
pip install tensorflow==2.15.0
pip install flask==2.3.3 flask-cors==4.0.0 numpy==1.24.3 pandas==2.0.3 scikit-learn==1.3.2 umap-learn==0.5.6 werkzeug==2.3.7 python-dotenv==1.0.1

goto :verify

REM ============================================================
:pip
echo.
echo [WARNING] Installing to system Python - may cause conflicts
echo           Options 1 or 2 are recommended instead
echo.
echo [INFO] Installing dependencies (10-30 min)...

pip install tensorflow==2.15.0
pip install flask==2.3.3 flask-cors==4.0.0 numpy==1.24.3 pandas==2.0.3 scikit-learn==1.3.2 umap-learn==0.5.6 werkzeug==2.3.7 python-dotenv==1.0.1

goto :verify

REM ============================================================
:verify
echo.
echo [INFO] Verifying installation...
python -c "import flask; import numpy; import pandas; import tensorflow as tf; import sklearn; print('OK')" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Installation incomplete! Check error messages above
    pause
    exit /b 1
)

echo [INFO] All dependencies installed successfully!

echo.
echo ============================================================
echo   Installation complete!
echo   Double-click run.bat to start the system
echo ============================================================
echo.

pause
exit /b 0