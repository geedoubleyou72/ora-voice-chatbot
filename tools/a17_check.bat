@echo off
setlocal
cd /d "%~dp0.."
title ORA A17 check
set "VPY=%LOCALAPPDATA%\ora-chatterbox\venv\Scripts\python.exe"
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
echo.
echo  A17 check: Smart Turn model, Turbo tags, classic baseline, Smart Turn shadow.
echo  CLOSE ORA FIRST. First run downloads the Smart Turn model (about 8 MB). About 1 minute.
echo  Result: logs\a17_check.txt
echo.
"%VPY%" tools\a17_check.py %*
echo.
pause
