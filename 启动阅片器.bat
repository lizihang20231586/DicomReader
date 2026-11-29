@echo off
rem ASCII-only launcher: %~dp0 keeps it working under any codepage
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0app\main.py"
