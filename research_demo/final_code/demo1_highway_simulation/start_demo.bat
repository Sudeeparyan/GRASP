@echo off
echo ============================================
echo   Demo 1: Highway Simulation
echo   AI Collision Avoidance Demo
echo ============================================
echo.

cd /d "%~dp0"

echo Choose demo type:
echo   1. Visual Demo (Pygame window)
echo   2. Terminal Demo (Text output)
echo.
set /p choice="Enter choice (1 or 2): "

if "%choice%"=="1" (
    echo.
    echo Starting Visual Demo...
    echo   - Press ESC to skip scenario
    echo   - Close window to exit
    echo.
    python visual_demo.py highway
) else (
    echo.
    echo Starting Terminal Demo...
    python run_demo.py
)

pause
