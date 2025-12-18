@echo off
cd /d %~dp0
echo Starting Stress Detection Dashboard...
echo Dashboard will open in your browser at: http://localhost:8501
echo.
streamlit run frontend/dashboard.py

