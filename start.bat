@echo off
REM Starts watching the camera. Extra words are passed on, e.g.:  start.bat check
cd /d "%~dp0"
call venv\Scripts\activate.bat
if "%~1"=="" (python main.py run) else (python main.py %*)
pause
