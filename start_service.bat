@echo off
chcp 65001 >nul
title 溺水检测系统 - 服务启动

echo ========================================
echo    溺水检测系统 Windows服务启动器
echo ========================================
echo.

echo 检查Python环境...
python --version
if errorlevel 1 (
    echo Python未安装或未在PATH中
    pause
    exit /b 1
)

echo.
echo 检查依赖包...
python -c "import flask, cv2, numpy, mindspore" 2>nul
if errorlevel 1 (
    echo 缺少必要的依赖包
    echo 正在安装依赖包...
    pip install flask flask-cors opencv-python numpy mindspore
)

echo.
echo 启动溺水检测API服务...

REM 检查app目录下是否存在app.py
if not exist "app\app.py" (
    echo 错误：在app目录下找不到app.py文件
    echo 请确保app\app.py文件存在
    pause
    exit /b 1
)

echo 找到app\app.py文件，启动服务...

REM 确保uploads目录存在（在app目录下）
if not exist "app\uploads" mkdir "app\uploads"

echo.
echo 系统信息:
echo    - 服务地址: http://localhost:5000
echo    - 测试页面: app\index.html
echo    - 上传目录: app\uploads
echo.

REM 进入app目录并启动服务
cd app
python app.py

echo.
echo 服务已停止
pause