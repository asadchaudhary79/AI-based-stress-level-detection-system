@echo off
echo ========================================
echo STRESS LEVEL DETECTION SYSTEM
echo ========================================
echo.

echo [1/2] Starting API Server...
start "Stress Detection API" cmd /k "cd /d %~dp0 && uvicorn api.main:app --reload --host 0.0.0.0 --port 8000"
timeout /t 3 /nobreak >nul

echo [2/2] Starting Dashboard...
start "Stress Detection Dashboard" cmd /k "cd /d %~dp0 && streamlit run frontend/dashboard.py"

echo.
echo ========================================
echo SYSTEM STARTED!
echo ========================================
echo.
echo API: http://localhost:8000
echo API Docs: http://localhost:8000/docs
echo Dashboard: http://localhost:8501
echo.
echo Press any key to exit this window...
pause >nul

