@echo off
REM Start Highway Simulation with LLM Intention Sharing
echo.
echo ============================================================
echo   HIGHWAY SIMULATION - LLM Intention Sharing
echo ============================================================
echo.

REM Check for Python
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found! Please install Python 3.9+
    pause
    exit /b 1
)

REM Navigate to script directory
cd /d "%~dp0"

REM Check if requirements are installed
pip show highway-env >nul 2>&1
if errorlevel 1 (
    echo Installing dependencies...
    pip install -r requirements.txt
)

echo.
echo Starting simulation with Gemini 30 Flash Preview...
echo Press Ctrl+C to stop
echo.

python run_simulation.py --model gemini-3-flash-preview --scenario highway-merge --num-cavs 4

pause
