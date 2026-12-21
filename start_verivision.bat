@echo off
setlocal

title VeriVision AI - Image Authentication

cd /d "%~dp0"

echo ==================================================
echo                 VERIVISION AI
echo                Beyond the Visible
echo ==================================================
echo.

if not exist "venv\Scripts\python.exe" (
    echo [ERROR] Python virtual environment not found.
    echo Please complete the environment setup.
    pause
    exit /b 1
)

if not exist "artifacts\anomaly\isolation_forest.joblib" (
    echo [ERROR] Trained Isolation Forest model not found.
    pause
    exit /b 1
)

if not exist "artifacts\fusion\fusion_pipeline.joblib" (
    echo [ERROR] Feature fusion pipeline not found.
    pause
    exit /b 1
)

set "HF_HOME=D:\VeriVision-Storage\model_cache\huggingface"
set "TEMP=D:\VeriVision-Storage\artifacts\backend_tmp"
set "TMP=D:\VeriVision-Storage\artifacts\backend_tmp"

if not exist "%TEMP%" mkdir "%TEMP%"

echo Starting VeriVision AI...
echo.
echo Website:
echo http://127.0.0.1:8000/app/
echo.
echo API Documentation:
echo http://127.0.0.1:8000/docs
echo.
echo Wait until application startup is complete.
echo Press CTRL+C to stop the application.
echo.

"venv\Scripts\python.exe" -m uvicorn backend.app:app --host 127.0.0.1 --port 8000

echo.
echo VeriVision AI has stopped.

pause
endlocal