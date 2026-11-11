@echo off
setlocal
cd /d "%~dp0"
python -X utf8 verify_package.py
if errorlevel 1 exit /b 1
python -X utf8 check_inputs.py
if errorlevel 1 exit /b 1
python -X utf8 check_gpu.py
if errorlevel 1 exit /b 1
python -X utf8 run_gpu.py pilot
if errorlevel 1 exit /b 1
python -X utf8 run_gpu.py full
if errorlevel 1 exit /b 1
python -X utf8 aggregate.py
if errorlevel 1 exit /b 1
echo COMPLETE: See scores.csv, paired_intervals.csv and FINAL_VERIFICATION.json.
