@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
  py -3 llama_autopilot.py %*
) else (
  python llama_autopilot.py %*
)
if errorlevel 1 pause
