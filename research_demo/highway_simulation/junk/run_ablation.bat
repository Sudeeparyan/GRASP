@echo off
REM Run Ablation Study on Intention Sharing
echo.
echo ============================================================
echo   ABLATION STUDY - Intention Sharing Impact
echo ============================================================
echo.

cd /d "%~dp0"

echo Running ablation study...
echo Comparing: With/Without Intention Sharing + Packet Loss scenarios
echo.

python run_comparison.py --mode ablation --episodes 3

echo.
echo Ablation study complete! Check ./ablation_results/ for results.
pause
