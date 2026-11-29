@echo off
rem Windows: double-click to set up (first start) and open the tool.
rem Everything else happens in elkg\launcher.py; this only finds a Python.
rem Each candidate must actually run and be 3.10 or newer: "python" may be the
rem Microsoft Store placeholder, and "py -3" picks the newest version, for which
rem the pinned packages are not checked, so 3.12 comes first.
cd /d "%~dp0"

set "CHECK=import sys; sys.exit(sys.version_info < (3, 10))"
set "PYTHON="
py -3.12 -c "%CHECK%" >nul 2>nul && set "PYTHON=py -3.12"
if not defined PYTHON py -3 -c "%CHECK%" >nul 2>nul && set "PYTHON=py -3"
if not defined PYTHON python -c "%CHECK%" >nul 2>nul && set "PYTHON=python"
if not defined PYTHON (
    echo Python 3.10 or newer is missing. Please install Python 3.12: https://www.python.org/downloads/
    echo When installing, tick "Add python.exe to PATH".
    pause
    exit /b 1
)

%PYTHON% -m elkg.launcher %*
if errorlevel 1 pause
