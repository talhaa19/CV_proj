@echo off
rem OncoScope 3D portable demo: stop. Runs scripts\demo\democtl.py stop, which
rem stops only this folder's backend: a process whose command line runs
rem oncoscope.api.main:app with this folder as --app-dir on the demo's port
rem (and the interpreter that process started). Any other Python, server or
rem program is left alone.
setlocal EnableExtensions
cd /d "%~dp0"
title OncoScope 3D demo
set "RC=1"
if not exist ".venv-demo\Scripts\python.exe" goto not_set_up
".venv-demo\Scripts\python.exe" scripts\demo\democtl.py stop %*
set "RC=%ERRORLEVEL%"
goto end
:not_set_up
echo This folder is not set up (no .venv-demo), so no demo backend from it can be running.
set "RC=0"
:end
if not defined ONCOSCOPE_NO_PAUSE pause
exit /b %RC%
