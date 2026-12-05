@echo off
cd /d "%~dp0"
python run_experiments.py --preflight-only
exit /b %errorlevel%
