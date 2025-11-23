#!/bin/bash
# 香橙派端侧环境变量配置（适配ARM架构与CANN）

# 1. MindSpore Lite 依赖
export MSLITE_HOME=$(cd $(dirname $0)/../ && pwd)/libs
export LD_LIBRARY_PATH=$MSLITE_HOME:$LD_LIBRARY_PATH

# 2. CANN 依赖（若使用昇腾NPU加速）
if [ -d "/usr/local/Ascend" ]; then
  export ASCEND_HOME=/usr/local/Ascend
  export LD_LIBRARY_PATH=$ASCEND_HOME/ascend-toolkit/latest/lib64:$LD_LIBRARY_PATH
  export PATH=$ASCEND_HOME/ascend-toolkit/latest/bin:$PATH
fi

# 3. 摄像头设备权限配置
sudo chmod 777 /dev/video*  # 允许程序访问摄像头

echo "环境变量配置完成（MindSpore Lite + CANN）"