@echo off
cd /d "%~dp0"
if not exist venv py -3.11 -m venv venv
call venv\Scripts\activate
pip install -r requirements.txt || (pause & exit /b 1)
python run.py
pause
