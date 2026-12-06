@echo off
rem OncoScope 3D portable demo: one-time setup on this computer.
rem   1. finds Python 3.12 (64-bit)
rem   2. checks this folder's path length and the Microsoft Visual C++ runtime
rem   3. creates a fresh virtual environment in .venv-demo
rem   4. installs the pinned packages from wheelhouse\ without internet, or
rem      from the internet when this folder has no wheelhouse\
rem   5. checks the installation, the AdaMM checkpoints and the bundle files
rem Set ONCOSCOPE_NO_PAUSE=1 to skip the final "press any key".
setlocal EnableExtensions
cd /d "%~dp0"
title OncoScope 3D demo setup
set "RC=1"
set "IS_PY312=import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) and sys.maxsize > 2**32 else 1)"

set "PYTHON="
py -3.12 -c "%IS_PY312%" >nul 2>&1 && set "PYTHON=py -3.12"
if not defined PYTHON python -c "%IS_PY312%" >nul 2>&1 && set "PYTHON=python"
if not defined PYTHON goto no_python
echo Python 3.12 (64-bit): %PYTHON%

rem The deepest file the packages install is 130 characters below
rem .venv-demo\Lib\site-packages\, and Windows refuses paths over 259.
%PYTHON% -c "import sys; sys.exit(0 if len(sys.argv[1].rstrip('\\')) + 1 <= 90 else 1)" "%CD%"
if errorlevel 1 goto path_too_long

if not exist "%SystemRoot%\System32\msvcp140.dll" goto no_vcredist
if not exist "%SystemRoot%\System32\vcruntime140_1.dll" goto no_vcredist

if not exist ".venv-demo\" goto create_venv
echo Removing the previous .venv-demo ...
rmdir /s /q ".venv-demo"
if exist ".venv-demo\" goto venv_locked
:create_venv
echo Creating a fresh virtual environment in .venv-demo ...
%PYTHON% -m venv .venv-demo
if errorlevel 1 goto failed

if exist "wheelhouse\" goto install_offline
echo No wheelhouse folder here: installing from the internet (PyPI and the PyTorch CPU index) ...
".venv-demo\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements-runtime.txt --extra-index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto failed
goto verify
:install_offline
echo Installing the pinned packages from wheelhouse\ (no internet needed) ...
".venv-demo\Scripts\python.exe" -m pip install --disable-pip-version-check --no-index --find-links wheelhouse -r requirements-runtime.txt
if errorlevel 1 goto failed

:verify
echo Checking the installation, the AdaMM checkpoints and the bundle ...
".venv-demo\Scripts\python.exe" scripts\demo\democtl.py verify --full
if errorlevel 1 goto failed
echo.
echo Setup finished. Start the demo with START_DEMO.bat
set "RC=0"
goto end

:no_python
echo Python 3.12 (64-bit) was not found.
echo Install it from https://www.python.org/downloads/windows/ (any 3.12.x "Windows installer (64-bit)";
echo tick "Add python.exe to PATH" or keep the "py launcher" option), then run SETUP.bat again.
goto end
:path_too_long
echo This folder's path is too long for the Python packages (Windows limits paths to 259 characters).
echo Move the folder somewhere shorter, for example C:\OncoScope3D_Demo, and run SETUP.bat again.
goto end
:no_vcredist
echo The Microsoft Visual C++ 2015-2022 runtime (x64), which PyTorch needs, is not installed.
echo Install vc_redist.x64.exe from https://aka.ms/vs/17/release/vc_redist.x64.exe and run SETUP.bat again.
goto end
:venv_locked
echo The old .venv-demo folder could not be removed: the demo may still be running.
echo Run STOP_DEMO.bat, then SETUP.bat again.
goto end
:failed
echo.
echo Setup did not finish; see the messages above.
:end
if not defined ONCOSCOPE_NO_PAUSE pause
exit /b %RC%
