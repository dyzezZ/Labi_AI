@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto install
".venv\Scripts\python.exe" -c "import cv2, numpy, tkinter; assert cv2.__version__.startswith('4.'); assert not cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml').empty(); assert not cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml').empty()" >nul 2>nul
if errorlevel 1 goto install
goto launch

:install
call "%~dp0install.bat"
if errorlevel 1 goto failed

:launch
".venv\Scripts\python.exe" "%~dp0lab1.py"
if errorlevel 1 goto failed
exit /b 0

:failed
echo The application could not start or complete.
pause
exit /b 1
