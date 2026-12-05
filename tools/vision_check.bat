@echo off
setlocal
cd /d "%~dp0.."
title ORA vision check (A12 V0)
set "VPY=%LOCALAPPDATA%\ora-chatterbox\venv\Scripts\python.exe"
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
echo.
echo  A12 V0: sends a screen grab (monitor under the mouse) and a ComfyUI picture
echo  to the model loaded in LM Studio. Keep ORA running. Takes about a minute.
echo  Result also goes to logs\vision_check.txt
echo.
"%VPY%" tools\vision_check.py %*
echo.
pause
