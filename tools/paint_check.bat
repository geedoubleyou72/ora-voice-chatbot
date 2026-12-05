@echo off
setlocal
cd /d "%~dp0.."
title ORA paint check
set "VPY=%LOCALAPPDATA%\ora-chatterbox\venv\Scripts\python.exe"
netstat -ano | findstr ":8008" | findstr "LISTENING" >nul && (
    echo  ORA is running - close it first, this check needs the GPU to itself.
    pause
    exit /b 1
)
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
echo.
echo  A8 paint check: rewrite, hand-off, ComfyUI, one image.
echo  Usage: paint_check.bat make an image of a lighthouse at dusk
echo.
"%VPY%" -m ora --paint %*
echo.
pause
