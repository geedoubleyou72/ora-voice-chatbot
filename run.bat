@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title ORA Chatterbox v2

set "VENV=%LOCALAPPDATA%\ora-chatterbox\venv"
set "VPY=%VENV%\Scripts\python.exe"
if not exist "%VPY%" (
    echo No environment yet - run setup.bat first.
    pause & exit /b 1
)
if not exist "logs\runs" mkdir "logs\runs"

REM A running ORA is asked to close cleanly first (saves state, stops the voice engine);
REM forced only if it hasn't let go of port 8008 after 12 s.
set "OLDPID="
for /f "tokens=5" %%p in ('netstat -ano ^| findstr /c:":8008 " ^| findstr "LISTENING"') do set "OLDPID=%%p"
if not defined OLDPID goto portfree
echo   closing the running ORA ^(pid %OLDPID%^)...
curl -s -m 3 -X POST -H "X-ORA-Quit: 1" http://127.0.0.1:8008/api/shutdown >nul 2>&1
set /a WAITED=0
:waitfree
netstat -ano | findstr /c:":8008 " | findstr "LISTENING" >nul
if errorlevel 1 goto portfree
if %WAITED% GEQ 12 goto forcekill
timeout /t 1 /nobreak >nul
set /a WAITED+=1
goto waitfree
:forcekill
echo   it did not close in 12 s - forcing it
taskkill /F /T /PID %OLDPID% >nul 2>&1
:portfree

echo.
echo  ORA Chatterbox v2
"%VPY%" -m ora --check
if errorlevel 1 ( pause & exit /b 1 )
echo.
echo  starting... the browser opens by itself when everything is ready.
echo  Ctrl+C here, or closing this window, stops it cleanly.
echo.

set PYTHONUNBUFFERED=1
set PYTHONUTF8=1
"%VPY%" -m ora
set RC=%ERRORLEVEL%
if not "%RC%"=="0" (
    echo.
    echo  ORA exited with code %RC%. The last run log is in logs\runs\.
    pause
)
exit /b %RC%
