@echo off
rem Glidecut for Kdenlive / Shotcut (Windows). First run makes a private Python
rem environment next to this file and installs numpy into it (needs internet once).
rem Usage: glidecut-kdenlive.cmd [project.kdenlive|project.mlt] [options]   (no args = window)
setlocal
set "HERE=%~dp0"
set "VENV=%HERE%.venv"
if not exist "%VENV%\Scripts\python.exe" (
  echo Setting up Glidecut ^(one time^)...
  where py >nul 2>nul && (py -3 -m venv "%VENV%") || (python -m venv "%VENV%")
  if not exist "%VENV%\Scripts\python.exe" ( echo Python 3.9+ is needed: https://www.python.org/downloads/ & exit /b 1 )
  "%VENV%\Scripts\python.exe" -m pip install --quiet --upgrade pip numpy
  if "%GLIDECUT_EXTRAS%" NEQ "" "%VENV%\Scripts\python.exe" -m pip install --quiet %GLIDECUT_EXTRAS%
)
"%VENV%\Scripts\python.exe" "%HERE%glidecut_mlt.py" %*
