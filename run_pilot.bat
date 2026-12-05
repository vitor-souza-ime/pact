@echo off
cd /d "%~dp0"
python -m unittest discover -s tests -v
if errorlevel 1 exit /b 1
python pilot.py --stress --seeds 10 --seed 1600 --out results/local/stress
if errorlevel 1 exit /b 1
python analyze.py --out results/local/stress
