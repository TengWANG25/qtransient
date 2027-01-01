@echo off
rem Runs the published data center model DC-EMT in PSCAD.
rem It only creates new files in this folder and changes no PSCAD settings.
cd /d "%~dp0"
"C:\Program Files\Python311\python.exe" -X utf8 run_data_center_benchmark.py > data_center_benchmark_console.log 2>&1
