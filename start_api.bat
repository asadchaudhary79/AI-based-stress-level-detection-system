@echo off
cd /d %~dp0
echo Starting Stress Detection API...
echo Loading configuration from .env file...
echo API will be available at: http://localhost:8000
echo API Docs: http://localhost:8000/docs
echo.
python -m uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

