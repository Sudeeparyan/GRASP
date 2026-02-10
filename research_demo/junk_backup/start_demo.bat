@echo off
title Research Demo Launcher
cd /d "%~dp0"

echo ============================================
echo   AI Model Comparison - Research Demo
echo   ISDT + MAPPO + LLM Integration
echo ============================================
echo.
echo This will start both the backend and frontend servers.
echo.
echo Backend: http://localhost:8000 (FastAPI)
echo Frontend: http://localhost:3000 (Vite + React)
echo.
echo Press any key to continue...
pause > nul

REM Start Backend in new window
echo Starting Backend Server...
start "Backend - FastAPI" cmd /k "cd /d %~dp0backend && start_backend.bat"

REM Wait a few seconds for backend to initialize
echo Waiting for backend to initialize...
timeout /t 5 /nobreak > nul

REM Start Frontend in new window
echo Starting Frontend Server...
start "Frontend - Vite" cmd /k "cd /d %~dp0frontend && start_frontend.bat"

echo.
echo ============================================
echo   Servers are starting...
echo ============================================
echo.
echo Backend API Docs: http://localhost:8000/docs
echo Frontend App: http://localhost:3000
echo.
echo Close this window or press Ctrl+C to stop all servers.
echo.

REM Wait for user input
pause
