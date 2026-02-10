@echo off
title Research Demo - Backend Server
cd /d "%~dp0"

echo ========================================
echo   AI Model Comparison - Backend Server
echo ========================================
echo.

REM Check if virtual environment exists
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
)

REM Activate virtual environment
call venv\Scripts\activate.bat

REM Install dependencies
echo Installing dependencies...
pip install -r requirements.txt

echo.
echo Starting FastAPI server on http://localhost:8000
echo.
echo API Documentation: http://localhost:8000/docs
echo.

REM Run the server
uvicorn main:app --host 0.0.0.0 --port 8000 --reload

pause
