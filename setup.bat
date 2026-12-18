@echo off
REM One-time setup: virtual environment, packages, models, config file.
cd /d "%~dp0"
where py >nul 2>nul && (py -3 -m venv venv) || (python -m venv venv)
if errorlevel 1 (echo Python 3.11 or newer is needed: https://www.python.org/downloads/ & pause & exit /b 1)
call venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
python download_models.py
if not exist config.toml copy config.example.toml config.toml
echo.
echo Setup done. Edit config.toml with your camera's RTSP address, then run start.bat
pause
