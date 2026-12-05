@echo off
setlocal
cd /d "%~dp0.."
title ORA recall check
set "VPY=%LOCALAPPDATA%\ora-chatterbox\venv\Scripts\python.exe"
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
echo.
echo  A10 recall check: 10 questions from your own conversations + 5 never-talked probes.
echo  Needs LM Studio running. ORA can stay open. Result also goes to logs\recall_check.txt
echo.
"%VPY%" tools\recall_check.py --answer %*
echo.
pause
