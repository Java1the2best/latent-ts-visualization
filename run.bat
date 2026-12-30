@echo off
chcp 65001 >nul 2>&1
title LSTM-VAE System
setlocal enabledelayedexpansion

cd /d "%~dp0"
set PROJECT_ROOT=%cd%

cls
echo.
echo   ========================================
echo     LSTM-VAE  Latent Space Visualization
echo   ========================================
echo.
echo   Starting system...
echo.

REM ---- Check Python ----
python --version >nul 2>&1 || (echo [ERR] Python not found & pause & exit /b 1)

REM ---- Kill old ----
for %%p in (5000 5001) do for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":%%p " 2^>nul') do if not "%%a"=="" if not "%%a"=="0" taskkill /f /pid %%a >nul 2>&1

REM ---- Activate venv ----
if exist "backend\venv\Scripts\python.exe" call "backend\venv\Scripts\activate.bat" >nul 2>&1

REM ---- Deps ----
python -c "import flask,numpy,pandas,sklearn" >nul 2>&1 || (echo [ERR] Missing deps & pause & exit /b 1)

REM ---- Port ----
set PORT=5000
for /l %%p in (5000,1,5010) do (netstat -ano | findstr ":%%p " >nul 2>&1 && (set PORT=%%p & goto :found))
:found

REM ---- Launch (pythonw = no console) ----
if exist "backend\venv\Scripts\pythonw.exe" (set PY=backend\venv\Scripts\pythonw.exe) else (set PY=pythonw)
set LATENT_VIZ_PORT=%PORT%
start "" "%PY%" "backend\app.py" --port %PORT%
echo   Port: %PORT%

REM ---- Poll health endpoint FAST (1s intervals, max 15s) ----
echo   Starting server, please wait...
set /a N=0
:wait
timeout /t 1 /nobreak >nul
set /a N+=1
python -c "import urllib.request;r=urllib.request.urlopen('http://127.0.0.1:%PORT%/api/health',timeout=2);r.read()" >nul 2>&1
if errorlevel 1 (
    if %N% LSS 15 (echo   . & goto :wait)
    echo   [WARN] Timeout, opening anyway...
)
echo   Ready.

REM ---- Open browser (server is now running) ----
start http://127.0.0.1:%PORT%/splash
echo   Browser opened

echo.
echo   ========================================
echo     http://127.0.0.1:%PORT%
echo     Press any key to stop
echo   ========================================
pause >nul

taskkill /f /im pythonw.exe >nul 2>&1
echo Stopped.
exit /b 0