@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%~dp0src;%PYTHONPATH%"
python "%~dp0apps\node-agent\main.py" --config "%~dp0node.example.json"
if errorlevel 1 pause
endlocal
