@echo off
setlocal
cd /d "%~dp0.."
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m app.mcp_server %*
    exit /b %errorlevel%
)

python -m app.mcp_server %*
exit /b %errorlevel%
