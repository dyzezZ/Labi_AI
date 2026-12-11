@echo off
setlocal
cd /d "%~dp0"
echo === AI Lab 01: installation ===
if exist ".venv\Scripts\python.exe" goto dependencies

where py >nul 2>nul
if errorlevel 1 goto fallback
py -3.12 -c "import sys; assert sys.version_info[:2] == (3,12)" >nul 2>nul
if errorlevel 1 goto fallback
py -3.12 -m venv ".venv"
if errorlevel 1 goto failed
goto dependencies

:fallback
python -c "import sys; assert (3,11) <= sys.version_info[:2] <= (3,13)" >nul 2>nul
if errorlevel 1 goto no_python
python -m venv ".venv"
if errorlevel 1 goto failed

:dependencies
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -c "import cv2, numpy, tkinter; assert cv2.__version__.startswith('4.'); assert not cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml').empty(); assert not cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml').empty()"
if errorlevel 1 goto failed
echo Installation completed.
exit /b 0

:no_python
echo Python 3.11-3.13 is required. Install Python 3.12 from python.org.
echo Enable "Add Python to PATH" during installation.
exit /b 1

:failed
echo Installation failed. See the messages above.
exit /b 1
