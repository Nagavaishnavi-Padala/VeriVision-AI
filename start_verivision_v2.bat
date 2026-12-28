
@echo off
title VeriVision AI v2.0.0

cd /d "%~dp0"

echo ==========================================
echo       VERIVISION AI - VERSION 2.0.0
echo       Academic Research Prototype
echo ==========================================

if not exist "venv\Scripts\python.exe" (
    echo ERROR: Virtual environment not found.
    pause
    exit /b 1
)

if not exist "artifacts\anomaly\isolation_forest.joblib" (
    echo ERROR: Baseline model not found.
    pause
    exit /b 1
)

if not exist "artifacts\fusion\fusion_pipeline.joblib" (
    echo ERROR: Fusion pipeline not found.
    pause
    exit /b 1
)

set "HF_HOME=D:\VeriVision-Storage\model_cache\huggingface"

set "TEMP=D:\VeriVision-Storage\artifacts\backend_tmp"
set "TMP=%TEMP%"

if not exist "%TEMP%" mkdir "%TEMP%"

echo.
echo Starting VeriVision AI...
echo Website: http://127.0.0.1:8001/app/
echo API Docs: http://127.0.0.1:8001/docs
echo.
echo Press Ctrl+C to stop the application.
echo.

"venv\Scripts\python.exe" -m uvicorn backend.app:app --host 127.0.0.1 --port 8001

pause
