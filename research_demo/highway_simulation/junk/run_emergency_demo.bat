@echo off
echo ===============================================
echo    EMERGENCY FALLBACK DEMO
echo    Pre-scripted data for reliable presentations
echo ===============================================
echo.

cd /d "%~dp0"

echo Running emergency fallback demo...
echo This uses pre-scripted data and will NOT fail!
echo.

python emergency_demo.py --comparison --render

echo.
echo ===============================================
echo Demo complete!
echo ===============================================
pause
