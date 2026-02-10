@echo off
echo ============================================
echo   Demo 2: Web Application
echo   Visual AI Collision Avoidance
echo ============================================
echo.

cd /d "%~dp0frontend"

echo Installing dependencies (if needed)...
call npm install

echo.
echo Starting development server...
echo.
echo Open browser at: http://localhost:5173
echo.

call npm run dev
