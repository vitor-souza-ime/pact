@echo off
cd /d "%~dp0"
python run_experiments.py
exit /b %errorlevel%
