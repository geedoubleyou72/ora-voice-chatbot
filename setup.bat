@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title ORA Chatterbox v2 - setup

REM ------------------------------------------------------------------------
REM  One-time environment build. Safe to re-run.
REM  venv lives OUTSIDE the project folder (no sync-folder interference):
REM    %LOCALAPPDATA%\ora-chatterbox\venv
REM  Everything runs through the venv's python.exe by full path - the bare
REM  word "python" once resolved to a different interpreter on this machine.
REM ------------------------------------------------------------------------

set "VENV=%LOCALAPPDATA%\ora-chatterbox\venv"
set "VPY=%VENV%\Scripts\python.exe"
if not exist "logs\install" mkdir "logs\install"
for /f "usebackq delims=" %%i in (`powershell -NoProfile -Command "Get-Date -Format yyyyMMdd-HHmmss"`) do set STAMP=%%i
set "PIPLOG=logs\install\pip-%STAMP%.log"

echo.
echo  ORA Chatterbox v2 setup
echo  venv: %VENV%
echo  pip log: %PIPLOG%
echo.

REM [1/6] venv --------------------------------------------------------------
if exist "%VPY%" (
    echo [1/6] reusing venv
) else (
    echo [1/6] creating venv...
    if not exist "%LOCALAPPDATA%\ora-chatterbox" mkdir "%LOCALAPPDATA%\ora-chatterbox"
    py -3.11 -m venv "%VENV%" 2>nul || python -m venv "%VENV%"
    if not exist "%VPY%" (
        echo *** venv creation failed - %VPY% does not exist.
        echo *** Install Python 3.11 from python.org and re-run.
        pause & exit /b 1
    )
)
"%VPY%" -m pip install --upgrade pip wheel "setuptools<81" --log "%PIPLOG%" >nul

REM [2/6] remove v1 TTS packages ------------------------------------------
echo [2/6] removing the v1 TTS fork if present...
"%VPY%" -m pip uninstall -y chatterbox-streaming chatterbox-tts >nul 2>&1

REM [3/6] torch cu128 ---------------------------------------------------------
echo [3/6] checking torch for this GPU...
"%VPY%" -c "import torch,sys;ok=(torch.version.cuda is not None) and (not torch.cuda.is_available() or 'sm_{}{}'.format(*torch.cuda.get_device_capability()) in torch.cuda.get_arch_list());sys.exit(0 if ok else 1)" 2>nul
if errorlevel 1 (
    echo       installing torch/torchaudio cu128 ^(large download^)...
    "%VPY%" -m pip uninstall -y torch torchaudio >nul 2>&1
    "%VPY%" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128 --log "%PIPLOG%"
    if errorlevel 1 ( echo *** torch install failed - see %PIPLOG% & pause & exit /b 1 )
) else (
    echo       existing torch already supports this GPU - keeping it
)

REM [4/6] requirements ---------------------------------------------------------
echo [4/6] installing requirements...
"%VPY%" -m pip install -r requirements.txt --log "%PIPLOG%"
if errorlevel 1 ( echo *** requirements failed - see %PIPLOG% & pause & exit /b 1 )
"%VPY%" -m pip install nvidia-cublas-cu12 nvidia-cudnn-cu12 --log "%PIPLOG%" >nul 2>&1
"%VPY%" -m pip install hf_xet --log "%PIPLOG%" >nul 2>&1

REM [5/6] chatterbox-tts WITHOUT its pins --------------------------------------
echo [5/6] installing chatterbox-tts ^(--no-deps, keeps the CUDA torch^)...
"%VPY%" -m pip install --no-deps "chatterbox-tts>=0.1.7" --log "%PIPLOG%"
if errorlevel 1 ( echo *** chatterbox-tts install failed - see %PIPLOG% & pause & exit /b 1 )

REM speaker verification (A3): speechbrain WITHOUT its pins, same torch reason
echo       installing speechbrain ^(voice matching, --no-deps^)...
"%VPY%" -m pip install --no-deps "speechbrain>=1.0,<2" --log "%PIPLOG%"
if errorlevel 1 ( echo *** speechbrain install failed - see %PIPLOG% & pause & exit /b 1 )
"%VPY%" -m pip install hyperpyyaml joblib sentencepiece tqdm --log "%PIPLOG%" >nul 2>&1

REM torch must still be the CUDA build after all that
"%VPY%" -c "import torch,sys;sys.exit(0 if torch.version.cuda else 1)" 2>nul
if errorlevel 1 (
    echo *** torch was replaced by the CPU wheel during install. Re-run setup.bat once.
    pause & exit /b 1
)

REM fonts (self-hosted UI fonts; non-fatal) ------------------------------------
echo       fetching UI fonts...
"%VPY%" -m ora --fonts

REM [6/6] preflight ----------------------------------------------------------
echo [6/6] preflight ^(downloads model weights on the first run^)...
"%VPY%" -u -m ora --preflight
if errorlevel 1 (
    echo.
    echo *** Setup did not pass preflight. The failing check is listed above.
    pause & exit /b 1
)

echo.
echo  Setup complete. Start LM Studio's server, then run.bat.
pause
exit /b 0
