@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist "%~dp0.venv\Scripts\pythonw.exe" (
    start "" "%~dp0.venv\Scripts\pythonw.exe" -m app.main
) else (
    echo 未检测到 .venv 虚拟环境，请先双击运行 setup_dev.bat 完成一键环境初始化！
    pause
)
