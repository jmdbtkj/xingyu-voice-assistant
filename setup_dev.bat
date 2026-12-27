@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ==================================================
echo   星语离线语音助手 · 源码开发环境一键初始化
echo ==================================================
echo.

set "UV_CACHE_DIR=%~dp0.cache\uv"
set "UV_PYTHON_INSTALL_DIR=%~dp0.cache\python"

where uv >nul 2>&1
if %errorlevel%==0 (
    echo [1/2] 检测到系统已安装 uv，正在创建 Python 3.11 虚拟环境并安装依赖（清华镜像）...
    uv sync --python 3.11
    goto :DONE
)

if exist "%~dp0tools\uv\uv.exe" (
    echo [1/2] 使用本地 tools\uv\uv.exe 创建环境并安装依赖...
    "%~dp0tools\uv\uv.exe" sync --python 3.11
    goto :DONE
)

where python >nul 2>&1
if %errorlevel%==0 (
    echo [1/2] 未检测到 uv，使用系统 Python 创建 .venv 并从清华源安装依赖...
    python -m venv .venv
    "%~dp0.venv\Scripts\python.exe" -m pip install -U pip -i https://pypi.tuna.tsinghua.edu.cn/simple
    "%~dp0.venv\Scripts\python.exe" -m pip install PySide6 sherpa-onnx sounddevice numpy pypinyin httpx psutil pycaw comtypes pyinstaller -i https://pypi.tuna.tsinghua.edu.cn/simple
    goto :DONE
)

echo [错误] 本机未安装 Python 3.11/3.12 或 uv！
echo 推荐安装方式（任选其一）：
echo   1. 打开 PowerShell 执行: winget install --id=astral-sh.uv -e
echo   2. 或前往 https://www.python.org/downloads/ 安装 Python 3.11（勾选 Add to PATH）
echo 安装完成后重新双击本脚本即可。
pause
exit /b 1

:DONE
echo.
echo [2/2] 环境初始化完成！
echo.
echo 【重要提示 - 省去重新下载 5GB 模型】
echo 如果你电脑里已经有之前装好的「星语语音助手」文件夹，
echo 直接把里面的 bin\ 和 models\ 两个文件夹复制到本源码根目录，就能直接双击 run.bat 运行！
echo 如果没有，也可以执行: .venv\Scripts\python.exe scripts\download_assets.py 自动下载。
echo.
pause
