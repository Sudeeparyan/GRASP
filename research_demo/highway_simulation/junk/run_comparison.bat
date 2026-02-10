@echo off
REM Run Model Comparison
echo.
echo ============================================================
echo   MODEL COMPARISON - Intention Sharing Performance
echo ============================================================
echo.

cd /d "%~dp0"

echo Running comparison across models and scenarios...
echo This may take several minutes.
echo.

python run_comparison.py --mode compare --models gemini-2.0-flash --scenarios highway-merge intersection --episodes 2

echo.
echo Comparison complete! Check ./comparison_results/ for detailed results.
pause
