#!/bin/bash
# 香橙派端侧溺水检测系统一键部署脚本

set -e  # 出错时终止脚本

# 1. 检查依赖
check_dependency() {
  if ! command -v python3 &> /dev/null; then
    echo "错误：未安装python3，请先执行：sudo apt install python3 python3-pip"
    exit 1
  fi
  if ! command -v cv2 &> /dev/null; then
    echo "安装OpenCV依赖..."
    pip3 install opencv-python numpy --break-system-packages
  fi
}

# 2. 配置环境
setup_env() {
  echo "配置运行环境..."
  chmod +x $(dirname $0)/../libs/env_setup.sh
  source $(dirname $0)/../libs/env_setup.sh
}

# 3. 拷贝模型与配置文件
copy_files() {
  echo "拷贝模型与配置文件..."
  sudo mkdir -p /opt/drowning_detection
  sudo cp -r $(dirname $0)/../models /opt/drowning_detection/
  sudo cp -r $(dirname $0)/../config /opt/drowning_detection/
  sudo cp -r $(dirname $0)/../samples /opt/drowning_detection/
  sudo chmod -R 777 /opt/drowning_detection
}

# 4. 安装端侧推理脚本
install_script() {
  echo "安装推理脚本..."
  sudo cp $(dirname $0)/../deploy_edge.py /opt/drowning_detection/
  sudo chmod +x /opt/drowning_detection/deploy_edge.py
}

# 主流程
echo "===== 开始部署端侧溺水检测系统 ====="
check_dependency
setup_env
copy_files
install_script
echo "===== 部署完成！系统已安装至 /opt/drowning_detection ====="
echo "启动命令：cd /opt/drowning_detection && ./start_inference.sh"