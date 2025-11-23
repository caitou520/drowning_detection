#!/bin/bash
# 启动端侧实时推理服务（摄像头/视频流检测）

# 加载环境变量
source $(dirname $0)/../libs/env_setup.sh

# 读取配置文件（摄像头ID、报警阈值等）
CONFIG_PATH=$(dirname $0)/../config/device_config.json
CAMERA_ID=$(cat $CONFIG_PATH | grep "camera_id" | awk -F: '{print $2}' | sed 's/,//' | tr -d ' ')
ALERT_THRESHOLD=$(cat $CONFIG_PATH | grep "alert_threshold" | awk -F: '{print $2}' | sed 's/,//' | tr -d ' ')

# 启动推理脚本（使用MindSpore Lite模型）
echo "启动实时溺水检测服务（摄像头ID: $CAMERA_ID，报警阈值: $ALERT_THRESHOLD）..."
python3 $(dirname $0)/../deploy_edge.py \
  --model_path $(dirname $0)/../models/drowning_model_lite.ms \
  --camera_id $CAMERA_ID \
  --alert_threshold $ALERT_THRESHOLD