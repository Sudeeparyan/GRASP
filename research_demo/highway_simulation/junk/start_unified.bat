@echo off
echo ====================================================================
echo   Unified Multi-Model Simulation - Quick Start
echo   Combines ISDT, MAPPO, Q-FAIR-MIX, and LLM for Collision Avoidance
echo ====================================================================
echo.

cd /d "%~dp0"

echo Checking Python environment...
python --version
if errorlevel 1 (
    echo ERROR: Python not found!
    pause
    exit /b 1
)

echo.
echo Installing/updating dependencies...
pip install -q gymnasium highway-env numpy google-generativeai python-dotenv

echo.
echo Checking for API key...
if not exist "..\backend\.env" (
    echo WARNING: No .env file found!
    echo Creating template...
    echo GOOGLE_API_KEY=your_api_key_here > ..\backend\.env
    echo.
    echo Please edit research_demo\backend\.env and add your Google API key
    echo Then run this script again.
    pause
    exit /b 1
)

echo.
echo ====================================================================
echo   Starting Unified Multi-Model Simulation
echo ====================================================================
echo.
echo Features:
echo  - Multi-model decision fusion (ISDT + MAPPO + Q-FAIR-MIX + LLM)
echo  - Enhanced V2V intention sharing
echo  - AI-driven collision avoidance  
echo  - Real-time safety monitoring
echo  - Emergency brake system
echo.
echo Watch the pygame window for visualization!
echo Press Ctrl+C to stop
echo.

python run_unified_simulation.py

echo.
echo ====================================================================
echo   Simulation Complete
echo ====================================================================
pause
