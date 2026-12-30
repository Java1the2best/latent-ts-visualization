@echo off
chcp 65001 >nul 2>&1
title Test Suite — LSTM-VAE System
setlocal

cd /d "%~dp0"
set "VENV_PY=backend\venv\Scripts\python.exe"

if not exist "%VENV_PY%" (
    echo [ERR] Virtualenv not found at %VENV_PY%
    echo        Run install.bat first
    pause & exit /b 1
)

echo.
echo   ============================================
echo     LSTM-VAE  Automated Test Suite
echo   ============================================
echo.

set "TOTAL_PASS=0"
set "TOTAL_FAIL=0"

REM ── Test 1: Quick Smoke ──
echo   [1/3] Smoke Test (test_train.py)
echo   --------------------------------------------
"%VENV_PY%" test_train.py
if %ERRORLEVEL% EQU 0 (
    echo   *** SMOKE: PASSED ***
) else (
    echo   *** SMOKE: FAILED ***
)
echo.

REM ── Test 2: Robustness ──
echo   [2/3] Robustness Test (backend\test_robustness.py)
echo   --------------------------------------------
pushd backend
"%VENV_PY%" test_robustness.py
if %ERRORLEVEL% EQU 0 (
    echo   *** ROBUSTNESS: PASSED ***
) else (
    echo   *** ROBUSTNESS: FAILED ***
)
popd
echo.

REM ── Test 3: Integration + API ──
echo   [3/3] Integration & API Test (backend\test_integration.py)
echo   --------------------------------------------
pushd backend
"%VENV_PY%" test_integration.py
if %ERRORLEVEL% EQU 0 (
    echo   *** INTEGRATION: PASSED ***
) else (
    echo   *** INTEGRATION: FAILED ***
)
popd
echo.

echo   ============================================
echo     All test suites completed.
echo   ============================================
echo.
pause
