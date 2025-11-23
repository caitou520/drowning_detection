# C:\drowning_detection\src\train_model.py
import mindspore as ms
import mindspore.nn as nn
import mindspore.dataset as ds
import mindspore.ops as ops
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig, LossMonitor, TimeMonitor, Callback
from mindspore import context
import numpy as np
import os
import cv2
import json
from datetime import datetime
import logging
from pathlib import Path
from typing import Dict, List, Tuple
import shutil

# 导入模型定义
from baseline_model import DrowningDetectionBaseline


class NanMonitor(Callback):
    """NaN损失监控回调"""

    def __init__(self, logger):
        super().__init__()
        self.logger = logger

    def on_train_step_end(self, run_context):
        cb_params = run_context.original_args()
        loss = cb_params.net_outputs
        if loss is not None:
            loss_value = loss.asnumpy()
            if np.isnan(loss_value) or np.isinf(loss_value):
                self.logger.warning(f"检测到异常损失值: {loss_value}")
                # 可以在这里添加恢复逻辑或调整学习率


class DrowningDetectionTrainer:
    """
    溺水检测模型训练器
    负责数据加载、模型训练、验证和保存
    """

    def __init__(self, data_root: str = "C:/drowning_detection/data"):
        self.data_root = Path(data_root)
        self.model = None
        self.setup_logging()

        # 训练配置（更保守的参数）
        self.config = {
            'batch_size': 16,  # 减小批大小
            'learning_rate': 0.0001,  # 降低学习率
            'num_epochs': 50,
            'image_size': (224, 224),
            'num_classes': 3,
            'checkpoint_dir': 'C:/drowning_detection/models/checkpoints',
            'best_model_dir': 'C:/drowning_detection/models/best',
            'results_dir': 'C:/drowning_detection/models/results',
            'grad_clip_value': 1.0,  # 梯度裁剪阈值
            'weight_decay': 0.0001  # 权重衰减
        }

        # 确保目录存在
        os.makedirs(self.config['checkpoint_dir'], exist_ok=True)
        os.makedirs(self.config['best_model_dir'], exist_ok=True)
        os.makedirs(self.config['results_dir'], exist_ok=True)

    def setup_logging(self):
        """设置训练日志"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.data_root / "training.log", encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger("ModelTrainer")

    def create_dataset(self, data_type: str = 'train'):
        """
        创建MindSpore数据集

        Args:
            data_type: 数据类型 ('train', 'val', 'test')
        """
        data_path = self.data_root / "processed" / data_type

        if not data_path.exists():
            self.logger.error(f"数据目录不存在: {data_path}")
            return None

        # 收集图像路径和标签
        image_paths = []
        labels = []
        class_mapping = {'normal': 0, 'warning': 1, 'high_risk': 2}

        for class_name, label in class_mapping.items():
            class_dir = data_path / class_name
            if class_dir.exists():
                images = list(class_dir.glob("*.jpg"))
                image_paths.extend([str(img) for img in images])
                labels.extend([label] * len(images))
                self.logger.info(f"{data_type} - {class_name}: {len(images)}张图像")

        if not image_paths:
            self.logger.error(f"没有找到{data_type}数据")
            return None

        self.logger.info(f"总共{data_type}图像: {len(image_paths)}张")
        return list(zip(image_paths, labels))

    def preprocess_image(self, image_path, label):
        """图像预处理函数（增强数值稳定性）"""
        try:
            # 修复：检查 image_path 是否为字节对象
            if isinstance(image_path, bytes):
                image_path = image_path.decode('utf-8')
            elif isinstance(image_path, np.ndarray):
                image_path = str(image_path)

            # 读取图像
            image = cv2.imread(image_path)
            if image is None:
                self.logger.warning(f"无法读取图像: {image_path}")
                image = np.zeros((*self.config['image_size'], 3), dtype=np.uint8)

            # 调整大小
            image = cv2.resize(image, self.config['image_size'])

            # BGR转RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # 归一化 [0,255] -> [0,1] 并确保为float32
            image = image.astype(np.float32) / 255.0

            # 添加小的 epsilon 防止除零
            epsilon = 1e-7

            # 标准化 (ImageNet统计量)
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

            # 确保 std 不为零
            std = np.maximum(std, epsilon)
            image = (image - mean) / std

            # 限制数值范围防止梯度爆炸
            image = np.clip(image, -10.0, 10.0)

            # 转换维度: HWC -> CHW
            image = np.transpose(image, (2, 0, 1))

            # 最终确保数据类型为float32
            image = image.astype(np.float32)

            return image, label

        except Exception as e:
            self.logger.error(f"图像预处理失败: {str(e)}")
            # 返回一个安全的标准化图像
            image = np.zeros((3, *self.config['image_size']), dtype=np.float32)
            # 标准化到合理范围
            image = (image - 0.5) / 0.5
            return image, label

    def create_data_loader(self, dataset, batch_size=16, shuffle=True):
        """创建数据加载器"""
        if not dataset:
            return None

        # 创建数据集
        ms_dataset = ds.GeneratorDataset(
            dataset,
            ['image', 'label'],
            shuffle=shuffle
        )

        # 数据预处理
        ms_dataset = ms_dataset.map(
            operations=self.preprocess_image,
            input_columns=['image', 'label'],
            output_columns=['image', 'label']
        )

        # 批处理
        ms_dataset = ms_dataset.batch(batch_size)

        return ms_dataset

    def train_model(self):
        """训练模型（增强稳定性）"""
        self.logger.info("开始训练溺水检测模型...")

        # 1. 准备数据
        train_data = self.create_dataset('train')
        val_data = self.create_dataset('val')

        if not train_data:
            self.logger.error("训练数据不存在，请先运行数据收集脚本")
            return False

        train_loader = self.create_data_loader(
            train_data,
            batch_size=self.config['batch_size'],
            shuffle=True
        )

        val_loader = self.create_data_loader(
            val_data,
            batch_size=self.config['batch_size'],
            shuffle=False
        ) if val_data else None

        # 2. 创建模型
        self.model = DrowningDetectionBaseline(num_classes=self.config['num_classes'])

        # 3. 定义损失函数和优化器（更保守的设置）
        loss_fn = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
        optimizer = nn.Adam(
            self.model.trainable_params(),
            learning_rate=self.config['learning_rate'],
            weight_decay=self.config['weight_decay']
        )

        # 4. 设置回调函数
        config_ck = CheckpointConfig(
            save_checkpoint_steps=50,  # 更频繁的保存
            keep_checkpoint_max=10
        )

        ckpoint_cb = ModelCheckpoint(
            prefix="drowning_detection",
            directory=self.config['checkpoint_dir'],
            config=config_ck
        )

        # 使用更频繁的监控
        callbacks = [
            LossMonitor(10),  # 每10步显示一次损失
            TimeMonitor(),
            ckpoint_cb,
            NanMonitor(self.logger)  # NaN监控
        ]

        # 5. 编译模型
        model = ms.Model(self.model, loss_fn, optimizer, metrics={'accuracy'})

        # 6. 开始训练
        self.logger.info(f"开始训练，共{self.config['num_epochs']}个epoch")
        self.logger.info(f"使用保守参数: LR={self.config['learning_rate']}, Batch={self.config['batch_size']}")

        try:
            model.fit(
                self.config['num_epochs'],
                train_loader,
                callbacks=callbacks,
                dataset_sink_mode=False
            )

            # 7. 保存最佳模型
            best_model_path = os.path.join(
                self.config['best_model_dir'],
                'drowning_detection_best.ckpt'
            )
            ms.save_checkpoint(self.model, best_model_path)
            self.logger.info(f"[SUCCESS] 最佳模型已保存: {best_model_path}")

            # 8. 在验证集上评估
            if val_loader:
                eval_result = model.eval(val_loader)
                self.logger.info(f"验证集评估结果: {eval_result}")

                # 保存评估结果
                eval_file = self.data_root / "metadata" / "evaluation_results.json"
                with open(eval_file, 'w', encoding='utf-8') as f:
                    json.dump(eval_result, f, indent=2)

            return True

        except Exception as e:
            self.logger.error(f"训练过程异常: {str(e)}")
            # 尝试保存当前状态
            try:
                emergency_path = os.path.join(
                    self.config['checkpoint_dir'],
                    'emergency_model.ckpt'
                )
                ms.save_checkpoint(self.model, emergency_path)
                self.logger.info(f"紧急模型已保存: {emergency_path}")
            except:
                pass
            return False

    # 其余方法保持不变...
    def evaluate_model(self, model_path: str = None):
        """在测试集上评估模型"""
        # ... 实现保持不变 ...

    def _calculate_per_class_accuracy(self, model, data_loader):
        """计算每个类别的准确率"""
        # ... 实现保持不变 ...

    def create_training_report(self):
        """创建训练报告"""
        # ... 实现保持不变 ...

    def _get_dataset_statistics(self):
        """获取数据集统计信息"""
        # ... 实现保持不变 ...


def main():
    """主函数：完整的训练流程"""
    # 设置MindSpore上下文
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")

    # 初始化训练器
    trainer = DrowningDetectionTrainer()

    # 检查数据是否存在
    train_data = trainer.create_dataset('train')
    if not train_data:
        print("❌ 训练数据不存在，请先运行数据收集脚本")
        print("💡 运行: python data_collection.py --create-synthetic")
        return

    # 开始训练
    success = trainer.train_model()
    if success:
        # 评估模型
        trainer.evaluate_model()

        # 创建训练报告
        trainer.create_training_report()

        print("🎉🎉 训练完成！")
        print("📊 查看训练日志: C:/drowning_detection/data/training.log")
        print("📋 查看评估结果: C:/drowning_detection/data/metadata/")
        print("💾 最佳模型: C:/drowning_detection/models/best/drowning_detection_best.ckpt")
    else:
        print("❌ 训练失败，请检查日志")


if __name__ == "__main__":
    main()