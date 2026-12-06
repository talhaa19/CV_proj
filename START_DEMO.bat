@echo off
rem OncoScope 3D portable demo: start. Runs scripts\demo\democtl.py start with
rem this folder's own Python, which:
rem   - points the backend at demo_data\ next to this file: its own SQLite
rem     database and upload storage (no other database is ever opened)
rem   - checks the AdaMM checkpoints against their recorded SHA-256
rem   - creates the database tables and starts the backend on 127.0.0.1:8765
rem   - waits for /api/v1/system/health and the model readiness check
rem   - registers the genuine research results (repeated starts skip them)
rem   - opens http://127.0.0.1:8765/ in the default browser
rem Options: --port N for another port, --no-browser.
rem The backend keeps running after this window closes; stop it with STOP_DEMO.bat.
setlocal EnableExtensions
cd /d "%~dp0"
title OncoScope 3D demo
set "RC=1"
if not exist ".venv-demo\Scripts\python.exe" goto not_set_up
".venv-demo\Scripts\python.exe" scripts\demo\democtl.py start %*
set "RC=%ERRORLEVEL%"
goto end
:not_set_up
echo This folder is not set up yet: run SETUP.bat first.
:end
if not defined ONCOSCOPE_NO_PAUSE pause
exit /b %RC%
