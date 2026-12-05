@echo off
setlocal
cd /d "%~dp0.."
title ORA Ollama check (A18 R0)
set "VPY=%LOCALAPPDATA%\ora-chatterbox\venv\Scripts\python.exe"
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
echo.
echo  A18 R0: the same 9B brain on LM Studio and on Ollama, side by side.
echo  CLOSE ORA FIRST. LM Studio may stay open. Ollama is started if it isn't running.
echo  About 3-4 minutes (longer the first time the 35B work model loads from disk).
echo  Result: logs\ollama_check.txt
echo.
"%VPY%" tools\ollama_check.py %*
echo.
pause
