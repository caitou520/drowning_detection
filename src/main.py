# C:\drowning_detection\src\main.py
import argparse
import sys
from data_collection import DataCollector
from train_model import DrowningDetectionTrainer


def main():
    """主执行脚本"""
    parser = argparse.ArgumentParser(description='溺水检测系统 - 数据收集和训练')
    parser.add_argument('--collect-data', action='store_true', help='收集数据')
    parser.add_argument('--create-synthetic', type=int, default=1000,
                        help='创建合成数据，指定数量')
    parser.add_argument('--train-model', action='store_true', help='训练模型')
    parser.add_argument('--evaluate', action='store_true', help='评估模型')
    parser.add_argument('--full-pipeline', action='store_true', help='完整流程')

    args = parser.parse_args()

    if not any(vars(args).values()):
        parser.print_help()
        return

    # 数据收集
    if args.collect_data or args.full_pipeline:
        print("📊 开始数据收集...")
        collector = DataCollector()

        # 创建合成数据（如果没有真实数据）
        if args.create_synthetic > 0:
            collector.create_synthetic_data(args.create_synthetic)

        # 组织数据集
        collector.organize_dataset()
        collector.create_dataset_info()

        print("✅ 数据收集完成")

    # 模型训练
    if args.train_model or args.full_pipeline:
        print("🧠 开始模型训练...")
        trainer = DrowningDetectionTrainer()
        trainer.train_model()
        print("✅ 模型训练完成")

    # 模型评估
    if args.evaluate or args.full_pipeline:
        print("📈 开始模型评估...")
        trainer = DrowningDetectionTrainer()
        trainer.evaluate_model()
        print("✅ 模型评估完成")


if __name__ == "__main__":
    main()