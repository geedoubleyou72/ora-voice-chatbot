@echo off
setlocal
cd /d "%~dp0.."
title ORA voiceprint report
set "VPY=%LOCALAPPDATA%\ora-chatterbox\venv\Scripts\python.exe"
set PYTHONUTF8=1
echo.
echo  A13 voiceprint report: accept rate, replay against your current print, bar suggestion.
echo  ORA can stay open. Result also goes to logs\speaker_report.txt
echo.
"%VPY%" tools\speaker_report.py %*
echo.
pause
