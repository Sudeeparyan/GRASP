@echo off
echo ================================================================
echo    AI vs Non-AI Collision Avoidance Comparison Demo
echo ================================================================
echo.
echo This demonstration shows:
echo   - AI-controlled vehicles AVOID collisions
echo   - Non-AI (rule-based) vehicles have MORE collisions
echo.
echo Press any key to start the comparison...
pause > nul

cd /d "%~dp0"

echo.
echo Starting comparison simulation...
echo.

python run_ai_comparison.py --scenario highway-merge --model gemini-2.0-flash --num-runs 1 --max-steps 150

echo.
echo ================================================================
echo Comparison complete! Check the outputs folder for detailed results.
echo ================================================================
pause
