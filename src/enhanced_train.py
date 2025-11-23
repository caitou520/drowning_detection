# C:\drowning_detection\src\enhanced_train.py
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


class EnhancedDrowningDetectionTrainer:
    """增强版训练器，解决NaN/INF问题"""

    def __init__(self):
        self.data_root = Path("C:/drowning_detection/data")
        self.setup_logging()

        # 训练配置
        self.config = {
            'batch_size': 16,
            'learning_rate': 0.0001,
            'min_learning_rate': 1e-7,
            'num_epochs': 50,
            'image_size': (224, 224),
            'num_classes': 3,
            'weight_decay': 0.001,
            'grad_clip_value': 0.5,
            'label_smoothing': 0.1,
            'patience': 3,
            'min_delta': 1e-6,
            'checkpoint_dir': 'C:/drowning_detection/models/checkpoints',
            'best_model_dir': 'C:/drowning_detection/models/best'
        }

        # 确保目录存在
        os.makedirs(self.config['checkpoint_dir'], exist_ok=True)
        os.makedirs(self.config['best_model_dir'], exist_ok=True)

    def setup_logging(self):
        """设置日志"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.data_root / "enhanced_training.log", encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger("EnhancedTrainer")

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

    def create_data_loaders(self):
        """
        创建训练、验证和测试数据加载器
        返回: (train_loader, val_loader, test_loader)
        """
        # 类别映射
        class_mapping = {'normal': 0, 'warning': 1, 'high_risk': 2}

        # 创建数据集
        def create_dataset(data_type):
            """创建指定类型的数据集"""
            data_path = self.data_root / "processed" / data_type

            if not data_path.exists():
                self.logger.error(f"数据目录不存在: {data_path}")
                return None

            # 收集图像路径和标签
            image_paths = []
            labels = []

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

        # 创建各数据集
        train_data = create_dataset('train')
        val_data = create_dataset('val')
        test_data = create_dataset('test')

        if not train_data:
            raise ValueError("训练数据不存在，请先运行数据收集脚本")

        # 创建数据加载器
        def create_loader(dataset, batch_size, shuffle=True):
            """创建MindSpore数据加载器"""
            if not dataset:
                return None

            # 创建数据集
            ms_dataset = ds.GeneratorDataset(
                dataset,
                ['image_path', 'label'],
                shuffle=shuffle
            )

            # 数据预处理
            ms_dataset = ms_dataset.map(
                operations=self.preprocess_image,
                input_columns=['image_path', 'label'],
                output_columns=['image', 'label']
            )

            # 批处理
            ms_dataset = ms_dataset.batch(batch_size)

            return ms_dataset

        # 创建各数据加载器
        train_loader = create_loader(
            train_data,
            batch_size=self.config['batch_size'],
            shuffle=True
        )

        val_loader = create_loader(
            val_data,
            batch_size=self.config['batch_size'],
            shuffle=False
        )

        test_loader = create_loader(
            test_data,
            batch_size=self.config['batch_size'],
            shuffle=False
        )

        return train_loader, val_loader, test_loader

    def stable_loss_fn(self, logits, labels):
        """稳定的损失函数"""
        epsilon = 1e-7
        logits = ops.clip_by_value(logits, epsilon, 1.0 - epsilon)

        # 标签平滑
        one_hot_labels = ops.one_hot(labels, self.config['num_classes'])
        smoothed_labels = one_hot_labels * (1 - self.config['label_smoothing']) + \
                          self.config['label_smoothing'] / self.config['num_classes']

        loss = -ops.sum(smoothed_labels * ops.log(logits), axis=1)
        return ops.mean(loss)

    def create_optimizer(self, model):
        """创建带学习率调度的优化器"""
        from mindspore.nn import CosineDecayLR

        # 计算总步数（假设有1000个训练样本）
        total_steps = self.config['num_epochs'] * (1000 // self.config['batch_size'])

        # 余弦退火学习率
        lr_scheduler = CosineDecayLR(
            min_lr=self.config['min_learning_rate'],
            max_lr=self.config['learning_rate'],
            decay_steps=total_steps
        )

        # 参数组
        params = [{
            'params': model.trainable_params(),
            'lr': lr_scheduler,
            'weight_decay': self.config['weight_decay']
        }]

        return nn.Adam(params)

    def train_with_enhancements(self):
        """增强训练方法"""
        # 设置上下文
        context.set_context(mode=context.GRAPH_MODE, device_target="CPU")

        self.logger.info("开始增强训练...")

        try:
            # 1. 创建数据加载器
            train_loader, val_loader, test_loader = self.create_data_loaders()

            # 2. 创建模型
            model = DrowningDetectionBaseline(num_classes=self.config['num_classes'])

            # 3. 创建优化器
            optimizer = self.create_optimizer(model)

            # 4. 损失函数
            loss_fn = lambda logits, labels: self.stable_loss_fn(logits, labels)

            # 5. 编译模型
            train_net = ms.Model(model, loss_fn, optimizer, metrics={'accuracy'})

            # 6. 添加梯度裁剪（通过自定义训练步骤）
            class GradClipTrainOneStep(nn.TrainOneStepCell):
                def __init__(self, network, optimizer, grad_clip_value=0.5):
                    super().__init__(network, optimizer)
                    self.grad_clip = nn.ClipByGlobalNorm(grad_clip_value)

                def construct(self, *inputs):
                    loss = self.network(*inputs)
                    grads = self.grad(self.network, self.weights)(*inputs)
                    grads = self.grad_clip(grads)
                    loss = ops.depend(loss, self.optimizer(grads))
                    return loss

            # 使用自定义训练步骤
            train_net.train_network = GradClipTrainOneStep(
                train_net.train_network,
                optimizer,
                self.config['grad_clip_value']
            )

            # 7. 添加早停回调
            class EarlyStoppingCallback(Callback):
                def __init__(self, patience=3, min_delta=1e-6):
                    self.patience = patience
                    self.min_delta = min_delta
                    self.best_loss = float('inf')
                    self.counter = 0

                def on_epoch_end(self, run_context):
                    cb_params = run_context.original_args()
                    current_loss = cb_params.net_outputs
                    if current_loss is None:
                        return

                    if self.best_loss - current_loss > self.min_delta:
                        self.best_loss = current_loss
                        self.counter = 0
                    else:
                        self.counter += 1
                        if self.counter >= self.patience:
                            run_context.request_stop()
                            self.logger.info("早停触发：损失不再显著下降")

            # 8. 设置检查点回调
            config_ck = CheckpointConfig(
                save_checkpoint_steps=50,
                keep_checkpoint_max=5
            )

            ckpoint_cb = ModelCheckpoint(
                prefix="enhanced_drowning_detection",
                directory=self.config['checkpoint_dir'],
                config=config_ck
            )

            # 9. 开始训练
            self.logger.info(f"开始训练，共{self.config['num_epochs']}个epoch")

            train_net.fit(
                self.config['num_epochs'],
                train_loader,
                callbacks=[
                    LossMonitor(10),
                    TimeMonitor(),
                    EarlyStoppingCallback(
                        patience=self.config['patience'],
                        min_delta=self.config['min_delta']
                    ),
                    ckpoint_cb
                ],
                dataset_sink_mode=False
            )

            # 10. 保存最佳模型
            best_model_path = os.path.join(
                self.config['best_model_dir'],
                'drowning_detection_best.ckpt'
            )
            ms.save_checkpoint(model, best_model_path)
            self.logger.info(f"[SUCCESS] 最佳模型已保存: {best_model_path}")

            # 11. 在验证集上评估
            if val_loader:
                eval_result = train_net.eval(val_loader)
                self.logger.info(f"验证集评估结果: {eval_result}")

                # 保存评估结果
                eval_file = self.data_root / "metadata" / "enhanced_evaluation.json"
                with open(eval_file, 'w', encoding='utf-8') as f:
                    json.dump(eval_result, f, indent=2)

            # 12. 在测试集上评估
            if test_loader:
                test_result = train_net.eval(test_loader)
                self.logger.info(f"测试集评估结果: {test_result}")

                # 保存测试结果
                test_file = self.data_root / "metadata" / "enhanced_test_results.json"
                with open(test_file, 'w', encoding='utf-8') as f:
                    json.dump(test_result, f, indent=2)

            self.logger.info("[SUCCESS] 增强训练完成！")
            return True

        except Exception as e:
            self.logger.error(f"训练过程异常: {str(e)}")
            # 保存紧急模型
            try:
                emergency_path = os.path.join(
                    self.config['checkpoint_dir'],
                    'emergency_model.ckpt'
                )
                ms.save_checkpoint(model, emergency_path)
                self.logger.info(f"紧急模型已保存: {emergency_path}")
            except:
                pass
            return False


# 主函数
def main():
    """主函数：完整的增强训练流程"""
    print("🚀 开始增强版溺水检测模型训练...")
    print("📊 使用稳定化技术防止NaN/INF问题")

    # 初始化训练器
    trainer = EnhancedDrowningDetectionTrainer()

    # 开始训练
    success = trainer.train_with_enhancements()

    if success:
        print("🎉🎉 增强训练成功完成！")
        print("📊 查看训练日志: C:/drowning_detection/data/enhanced_training.log")
        print("📋 查看评估结果: C:/drowning_detection/data/metadata/")
        print("💾 最佳模型: C:/drowning_detection/models/best/drowning_detection_best.ckpt")
    else:
        print("❌ 训练失败，请检查日志")


if __name__ == "__main__":
    main()