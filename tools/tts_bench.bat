@echo off
setlocal
cd /d "%~dp0.."
title ORA voice bench (A15)
set "VPY=%LOCALAPPDATA%\ora-chatterbox\venv\Scripts\python.exe"
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
echo.
echo  A15 voice bench: classic vs Turbo vs Nano on your voice, 8 lines each.
echo  CLOSE ORA FIRST (it needs the GPU). Eject the model in LM Studio for fair numbers.
echo  First run downloads Nano (about 1 GB). Takes about 5 minutes.
echo  Result: logs\tts_bench.txt   Samples: logs\tts_bench\
echo.
"%VPY%" tools\tts_bench.py %*
echo.
pause
