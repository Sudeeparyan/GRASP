@echo off
echo ===============================================
echo    RESEARCH DEMO - EMERGENCY MODE
echo    Guaranteed to work for presentations!
echo ===============================================
echo.

cd /d "%~dp0"

REM Try to run normal demo with emergency fallback
echo Attempting normal demo (with automatic fallback)...
python run_demo.py --emergency --no-render

echo.
echo ===============================================
echo Demo complete!
echo ===============================================
pause
