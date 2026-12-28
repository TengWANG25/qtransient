@echo off
rem Builds and runs the motor benchmark in PSCAD.
rem It only creates new files in this folder and changes no PSCAD settings.
cd /d "%~dp0"
"C:\Program Files\Python311\python.exe" -X utf8 run_motor_benchmark.py > motor_benchmark_console.log 2>&1
