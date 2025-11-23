import os
import argparse
import cv2
import numpy as np
from mindspore_lite import Model, Context  # 端侧轻量化推理库
from test_model import preprocess_image  # 复用预处理函数

# 配置参数
parser = argparse.ArgumentParser(description='香橙派端侧溺水检测部署')
parser.add_argument('--model_path', type=str, default='models/lite/drowning_model_lite.ms', 
                    help='MindSpore Lite模型路径')
parser.add_argument('--camera_id', type=int, default=0, help='摄像头ID（默认0为本地摄像头）')
parser.add_argument('--alert_threshold', type=float, default=0.7, 
                    help='高风险报警阈值（置信度高于此值触发报警）')
args = parser.parse_args()

class EdgeDrowningDetector:
    def __init__(self):
        # 初始化MindSpore Lite上下文（适配香橙派ARM架构）
        self.context = Context()
        self.context.target = ["ascend"] if "ASCEND_RUN_MODE" in os.environ else ["cpu"]
        self.context.cpu.device_id = 0
        
        # 加载轻量化模型
        self.model = Model()
        self.model.build_from_file(
            model_file=args.model_path,
            model_type="MindIR",
            context=self.context
        )
        print(f"端侧模型加载成功: {args.model_path}")
        
        # 类别映射
        self.classes = ["正常", "预警", "高风险"]
        self.alert_triggered = False

    def predict(self, frame):
        """单帧图像推理"""
        # 预处理（与训练时一致）
        input_data = preprocess_image(frame)  # 来自test_model.py的预处理函数
        input_data = np.expand_dims(input_data, axis=0)  # 增加batch维度
        
        # 执行推理
        outputs = self.model.predict([input_data])
        pred_probs = outputs[0][0]  # 取第一个输出的概率分布
        pred_class = np.argmax(pred_probs)
        confidence = float(pred_probs[pred_class])
        
        return {
            "class": self.classes[pred_class],
            "confidence": confidence,
            "is_high_risk": (pred_class == 2) and (confidence >= args.alert_threshold)
        }

    def trigger_alert(self):
        """触发报警（可扩展为声光报警、联动摄像头等）"""
        if not self.alert_triggered:
            print("\033[1;31m🚨 高风险溺水行为！触发报警！🚨\033[0m")
            # 示例：保存报警帧
            cv2.imwrite(f"alert_{int(time.time())}.jpg", self.last_frame)
            self.alert_triggered = True

    def run(self):
        """启动摄像头实时检测"""
        cap = cv2.VideoCapture(args.camera_id)
        if not cap.isOpened():
            raise IOError("无法打开摄像头")
        
        print("开始实时检测（按'q'退出）...")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            self.last_frame = frame  # 缓存当前帧用于报警
            result = self.predict(frame)
            
            # 显示结果
            cv2.putText(frame, f"状态: {result['class']} ({result['confidence']:.2f})", 
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # 高风险报警
            if result["is_high_risk"]:
                self.trigger_alert()
                cv2.rectangle(frame, (5, 5), (frame.shape[1]-5, frame.shape[0]-5), (0, 0, 255), 3)
            
            cv2.imshow("溺水检测（端侧实时）", frame)
            
            # 按q退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    detector = EdgeDrowningDetector()
    detector.run()