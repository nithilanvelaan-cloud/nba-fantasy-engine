@echo off
rem Double-click this file on Windows to set up and start the NBA Co-Manager server.
rem It only installs into the .venv folder next to this file.
title NBA Fantasy Co-Manager
cd /d "%~dp0"

echo NBA Fantasy Co-Manager (read-only)
echo.

if not exist ".venv\Scripts\python.exe" goto setup
".venv\Scripts\python.exe" -c "" >nul 2>&1
if errorlevel 1 goto setup
goto install

:setup
rem Use the newest Python we can find. 3.9 is the oldest that works.
set "PYTHON="
for %%V in (3.13 3.12 3.11 3.10 3.9) do if not defined PYTHON py -%%V -c "" >nul 2>&1 && set "PYTHON=py -%%V"
if not defined PYTHON python -c "import sys; sys.exit(sys.version_info < (3, 9))" >nul 2>&1 && set "PYTHON=python"
if not defined PYTHON goto nopython
echo First-time setup (this can take a few minutes)...
%PYTHON% -m venv --clear .venv
if errorlevel 1 goto venvfailed

:install
call ".venv\Scripts\activate.bat"
echo Checking the required packages...
python -m pip install --quiet --disable-pip-version-check --upgrade pip
python -m pip install --quiet --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto installfailed

echo.
echo ============================================================
echo   LEAVE THIS WINDOW OPEN while you use the Chrome extension.
echo   To stop the server, close this window.
echo ============================================================
echo.
rem Hide library version warnings that look alarming but are harmless.
set "PYTHONWARNINGS=ignore::UserWarning"
python -m api.server
echo.
echo The server stopped. If it said the address is already in use, it is
echo already running in another window.
goto end

:nopython
echo Python isn't installed. Get Python 3.12 from https://www.python.org/downloads/
echo Tick "Add python.exe to PATH" during install, then run start.bat again.
goto end

:venvfailed
echo Couldn't create the .venv folder. Install Python 3.12 from python.org and try again.
goto end

:installfailed
echo Installing failed. Check your internet connection, then run start.bat again.

:end
echo.
pause
