@echo off
cd /d "%~dp0app"
"%~dp0venv\Scripts\python.exe" web_app.py
pause
