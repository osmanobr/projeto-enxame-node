@echo off
setlocal
cd /d "%~dp0"
python "%~dp0scripts\uninstall_node.py" %*
if errorlevel 1 pause
endlocal
