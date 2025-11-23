#!/bin/bash
# 将云侧MindIR模型转换为端侧MindSpore Lite格式（需在x86环境执行，再拷贝到香橙派）

set -e

# 检查转换工具
if ! command -v mindspore-lite-converter &> /dev/null; then
  echo "错误：未安装mindspore-lite-converter，请执行：pip install mindspore-lite"
  exit 1
fi

# 转换参数（输入MindIR路径需替换为实际云侧模型路径）
INPUT_MODEL_PATH="drowning_model.mindir"  # 云侧导出的MindIR模型
OUTPUT_MODEL_NAME="drowning_model_lite"
OUTPUT_DIR=$(dirname $0)/../models

# 执行转换（适配ARM CPU）
echo "开始转换模型为端侧格式..."
mindspore-lite-converter \
  --fmk=MINDIR \
  --modelFile=$INPUT_MODEL_PATH \
  --outputFile=$OUTPUT_DIR/$OUTPUT_MODEL_NAME \
  --device=arm \
  --quantType=WeightQuant  # 权重量化（减小模型大小）

echo "模型转换完成，输出路径：$OUTPUT_DIR/$OUTPUT_MODEL_NAME.ms"
echo "请将转换后的模型拷贝到香橙派的 edge_deploy/models/ 目录"