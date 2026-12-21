@echo off
rem Glidecut for Shotcut (Windows): opens the Glidecut window that sits next to Shotcut.
rem First run: makes a private Python environment next to this file, installs numpy and
rem onnxruntime (the AI) into it (needs internet once), and adds "Glidecut for Shotcut"
rem to the Start menu.  Needs Python 3.10+ from python.org (it includes the window toolkit).
setlocal
set "HERE=%~dp0"
set "VENV=%HERE%.venv"
if exist "%VENV%\Scripts\pythonw.exe" goto deps

echo Setting up Glidecut (one time)...
set "PY="
py -3 -c "import tkinter" >nul 2>nul && set "PY=py -3"
if not defined PY python -c "import tkinter" >nul 2>nul && set "PY=python"
if not defined PY goto nopython
%PY% -m venv "%VENV%"
if not exist "%VENV%\Scripts\pythonw.exe" goto nopython

:deps
"%VENV%\Scripts\python.exe" -c "import numpy, onnxruntime" >nul 2>nul && goto shortcut
echo Installing numpy and onnxruntime (one time, needs internet)...
"%VENV%\Scripts\python.exe" -m pip install --quiet --upgrade pip numpy onnxruntime
if errorlevel 1 (
  echo onnxruntime could not be installed: Glidecut will use its non-AI engine.
  "%VENV%\Scripts\python.exe" -m pip install --quiet numpy
)

:shortcut
set "LNK=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Glidecut for Shotcut.lnk"
if not exist "%LNK%" powershell -NoProfile -Command ^
  "$s=(New-Object -ComObject WScript.Shell).CreateShortcut($env:LNK);" ^
  "$s.TargetPath=$env:VENV+'\Scripts\pythonw.exe';" ^
  "$q=[char]34; $s.Arguments=$q+$env:HERE+'glidecut_shotcut.py'+$q;" ^
  "$s.WorkingDirectory=$env:HERE; $s.Description='Glidecut for Shotcut'; $s.Save()" ^
  && echo Added "Glidecut for Shotcut" to the Start menu.

start "" "%VENV%\Scripts\pythonw.exe" "%HERE%glidecut_shotcut.py" %*
exit /b 0

:nopython
echo.
echo Glidecut needs Python 3.10 or newer, which was not found.
echo Install it from https://www.python.org/downloads/ (keep "tcl/tk" ticked),
echo or run:  winget install Python.Python.3.13
echo then run this file again.
pause
exit /b 1
