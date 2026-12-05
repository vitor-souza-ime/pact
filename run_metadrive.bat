@echo off
cd /d "%~dp0"
python run_experiments.py --smoke
exit /b %errorlevel%
