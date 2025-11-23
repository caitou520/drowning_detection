import os
import argparse
import numpy as np
import mindspore as ms
from mindspore import Dataset, GeneratorDataset, load_checkpoint, load_param_into_net
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import cv2
from model import DrowningDetector  # 导入模型定义

# 配置参数
parser = argparse.ArgumentParser(description='溺水检测模型测试')
parser.add_argument('--model_path', type=str, default='models/best/drowning_detection_best.ckpt', 
                    help='模型 checkpoint 路径')
parser.add_argument('--test_data_path', type=str, default='data/processed/test', 
                    help='测试数据集路径（按类别分文件夹）')
parser.add_argument('--device', type=str, default='CPU', choices=['CPU', 'GPU', 'Ascend'], 
                    help='测试设备')
parser.add_argument('--output_report', type=str, default='data/metadata/test_report.txt', 
                    help='测试报告输出路径')
args = parser.parse_args()

# 类别映射（与数据收集时一致）
CLASS_MAP = {"normal": 0, "warning": 1, "high_risk": 2}
CLASS_NAMES = ["正常", "预警", "高风险"]

def preprocess_image(image):
    """图像预处理（与训练时一致）"""
    #  resize到128x128
    resized = cv2.resize(image, (128, 128))
    # 转为灰度图（简化处理，可根据实际模型调整）
    if len(resized.shape) == 3:
        resized = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    # 归一化到[0,1]
    normalized = resized / 255.0
    # 调整维度为(128, 128)（适配模型输入）
    return normalized.astype(np.float32)

class TestDataset:
    """测试数据集生成器"""
    def __init__(self, data_path):
        self.data_path = data_path
        self.samples = []
        # 遍历类别文件夹
        for class_name, class_id in CLASS_MAP.items():
            class_dir = os.path.join(data_path, class_name)
            if not os.path.isdir(class_dir):
                continue
            # 收集所有图像路径
            for img_name in os.listdir(class_dir):
                if img_name.endswith(('.jpg', '.png')):
                    self.samples.append((os.path.join(class_dir, img_name), class_id))
        print(f"测试集加载完成，共{len(self.samples)}个样本")

    def __getitem__(self, index):
        img_path, label = self.samples[index]
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"无法读取图像: {img_path}")
        processed = preprocess_image(image)
        return processed, label

    def __len__(self):
        return len(self.samples)

def test_model():
    """模型测试主函数"""
    # 初始化设备
    ms.set_context(device_target=args.device)
    
    # 加载测试数据
    test_dataset = TestDataset(args.test_data_path)
    dataset = GeneratorDataset(test_dataset, column_names=["image", "label"], shuffle=False)
    dataset = dataset.batch(batch_size=16)  # 批量测试
    
    # 加载模型
    net = DrowningDetector(input_size=128, hidden_size=64, num_classes=3)  # 与model.py一致
    param_dict = load_checkpoint(args.model_path)
    load_param_into_net(net, param_dict)
    net.set_train(False)  # 推理模式
    
    # 推理并收集结果
    all_preds = []
    all_labels = []
    for data in dataset.create_dict_iterator():
        images = data["image"]
        labels = data["label"]
        outputs = net(images)  # 模型输出
        preds = ms.ops.argmax(outputs, axis=1)  # 取最大概率类别
        all_preds.extend(preds.asnumpy().tolist())
        all_labels.extend(labels.asnumpy().tolist())
    
    # 计算评估指标
    accuracy = accuracy_score(all_labels, all_preds)
    conf_matrix = confusion_matrix(all_labels, all_preds)
    class_report = classification_report(
        all_labels, all_preds, target_names=CLASS_NAMES, digits=4
    )
    
    # 输出报告
    report = f"""
    模型测试报告
    ================
    测试设备: {args.device}
    测试样本数: {len(all_labels)}
    准确率: {accuracy:.4f}
    混淆矩阵:
    {conf_matrix}
    分类详情:
    {class_report}
    """
    print(report)
    
    # 保存报告到文件
    with open(args.output_report, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"测试报告已保存至: {args.output_report}")

if __name__ == "__main__":
    test_model()