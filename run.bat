@echo off
set "PY311=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if exist "%PY311%" (
    "%PY311%" "%~dp0app.py"
) else (
    py -3.11 "%~dp0app.py"
)
