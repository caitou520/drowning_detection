# C:\drowning_detection\src\data_collection.py
import os
import cv2
import numpy as np
import json
import time
from datetime import datetime
import logging
from pathlib import Path
import shutil
from typing import List, Dict, Tuple
import sys


class DataCollector:
    """
    溺水检测数据收集工具
    支持从视频中提取帧、手动标注、数据整理等功能
    """

    def __init__(self, data_root: str = "C:/drowning_detection/data"):
        self.data_root = Path(data_root)
        self.setup_directories()
        self.setup_logging()

        # 类别定义
        self.classes = {
            0: "normal",  # 正常游泳
            1: "warning",  # 预警/异常行为
            2: "high_risk"  # 高风险/溺水行为
        }

        # 数据集统计
        self.stats = {cls: 0 for cls in self.classes.values()}

    def setup_directories(self):
        """创建数据目录结构"""
        directories = [
            "raw/videos",
            "raw/images/normal",
            "raw/images/warning",
            "raw/images/high_risk",
            "processed/train/normal",
            "processed/train/warning",
            "processed/train/high_risk",
            "processed/val/normal",
            "processed/val/warning",
            "processed/val/high_risk",
            "processed/test/normal",
            "processed/test/warning",
            "processed/test/high_risk",
            "annotations",
            "metadata"
        ]

        for dir_path in directories:
            (self.data_root / dir_path).mkdir(parents=True, exist_ok=True)

        print(f"[SUCCESS] 数据目录结构创建完成: {self.data_root}")

    def setup_logging(self):
        """设置日志"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.data_root / "data_collection.log", encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger("DataCollector")

    def extract_frames_from_video(self, video_path: str, output_dir: str,
                                  frames_per_second: int = 1) -> List[str]:
        """
        从视频中提取帧

        Args:
            video_path: 视频文件路径
            output_dir: 输出目录
            frames_per_second: 每秒提取的帧数

        Returns:
            提取的帧文件路径列表
        """
        if not os.path.exists(video_path):
            self.logger.error(f"视频文件不存在: {video_path}")
            return []

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            self.logger.error(f"无法打开视频文件: {video_path}")
            return []

        # 获取视频信息
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0

        self.logger.info(f"视频信息: {total_frames}帧, {fps:.1f}FPS, {duration:.1f}秒")

        # 计算帧间隔
        frame_interval = max(1, int(fps / frames_per_second))

        extracted_frames = []
        frame_count = 0

        for frame_idx in range(0, total_frames, frame_interval):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()

            if ret:
                # 生成文件名
                timestamp = frame_idx / fps if fps > 0 else frame_idx
                filename = f"frame_{frame_idx:06d}_{timestamp:.1f}s.jpg"
                output_path = os.path.join(output_dir, filename)

                # 保存帧
                cv2.imwrite(output_path, frame)
                extracted_frames.append(output_path)
                frame_count += 1

                if frame_count % 50 == 0:
                    self.logger.info(f"已提取 {frame_count} 帧...")

        cap.release()
        self.logger.info(f"[SUCCESS] 视频帧提取完成: {frame_count}帧 -> {output_dir}")
        return extracted_frames

    def collect_online_videos(self, search_terms: List[str], max_videos: int = 10):
        """
        收集在线溺水相关视频（需要手动下载）

        Args:
            search_terms: 搜索关键词列表
            max_videos: 最大视频数量
        """
        self.logger.info("开始收集在线视频资源...")

        search_queries = [
            "游泳安全视频",
            "溺水救援视频",
            "水上安全训练",
            "游泳教学视频",
            "溺水预防视频",
            "水上救生训练",
            "游泳危险行为",
            "游泳池安全监控"
        ]

        # 生成搜索建议
        suggestions_file = self.data_root / "metadata" / "video_search_suggestions.txt"
        with open(suggestions_file, 'w', encoding='utf-8') as f:
            f.write("溺水检测数据集 - 视频搜索建议\n")
            f.write("=" * 50 + "\n\n")

            for i, query in enumerate(search_queries, 1):
                f.write(f"{i}. {query}\n")

            f.write("\n推荐视频平台:\n")
            f.write("- YouTube\n- Bilibili\n- 专业安全培训网站\n- 公共监控视频库\n")

        self.logger.info(f"[SUCCESS] 搜索建议已保存: {suggestions_file}")

    def create_synthetic_data(self, num_images: int = 1000):
        """
        创建合成训练数据（用于初步模型训练）

        Args:
            num_images: 生成的图像数量
        """
        self.logger.info(f"开始生成 {num_images} 张合成训练图像...")

        image_size = (224, 224)
        images_per_class = num_images // len(self.classes)

        for class_id, class_name in self.classes.items():
            # 修改保存路径：从 synthetic 改为 raw/images
            class_dir = self.data_root / "raw" / "images" / class_name
            class_dir.mkdir(parents=True, exist_ok=True)

            self.logger.info(f"生成 {class_name} 类图像...")

            for i in range(images_per_class):
                # 根据类别生成不同类型的图像
                if class_name == "normal":
                    image = self._generate_normal_swimming_image(image_size)
                elif class_name == "warning":
                    image = self._generate_warning_image(image_size)
                else:  # high_risk
                    image = self._generate_high_risk_image(image_size)

                filename = f"synthetic_{class_name}_{i:06d}.jpg"
                output_path = class_dir / filename
                cv2.imwrite(str(output_path), image)

            self.logger.info(f"[SUCCESS] {class_name} 类生成完成: {images_per_class}张图像")

        self.logger.info(f"[SUCCESS] 所有合成数据生成完成，共{num_images}张图像")

    def _generate_normal_swimming_image(self, size: Tuple[int, int]) -> np.ndarray:
        """生成正常游泳图像"""
        image = np.ones((size[1], size[0], 3), dtype=np.uint8) * 150  # 浅蓝色背景

        # 添加规则波形
        for y in range(0, size[1], 10):
            amplitude = np.random.randint(5, 15)
            frequency = np.random.randint(5, 10)
            for x in range(size[0]):
                wave_y = y + int(amplitude * np.sin(x / frequency))
                if 0 <= wave_y < size[1]:
                    color = [200, 200, 255]  # 浅蓝色波浪
                    image[wave_y, x] = color

        # 添加游泳者轮廓（规则运动）
        swimmer_y = size[1] // 2
        swimmer_height = np.random.randint(30, 50)
        swimmer_width = np.random.randint(20, 40)

        cv2.ellipse(image,
                    (size[0] // 2, swimmer_y),
                    (swimmer_width, swimmer_height),
                    0, 0, 360,
                    [100, 100, 200], -1)

        return image

    def _generate_warning_image(self, size: Tuple[int, int]) -> np.ndarray:
        """生成预警图像"""
        image = np.ones((size[1], size[0], 3), dtype=np.uint8) * 100

        # 不规则波浪
        for y in range(0, size[1], 8):
            amplitude = np.random.randint(10, 25)
            frequency = np.random.randint(3, 8)
            for x in range(size[0]):
                wave_y = y + int(amplitude * np.sin(x / frequency + np.random.random()))
                if 0 <= wave_y < size[1]:
                    color = [150, 150, 255]  # 中等蓝色
                    image[wave_y, x] = color

        # 不规则形状的游泳者
        center_x, center_y = size[0] // 2, size[1] // 2
        points = []
        for angle in range(0, 360, 45):
            radius = np.random.randint(20, 35)
            x = center_x + int(radius * np.cos(np.radians(angle)))
            y = center_y + int(radius * np.sin(np.radians(angle)))
            points.append([x, y])

        cv2.fillPoly(image, [np.array(points)], [80, 80, 180])

        # 添加一些噪点表示不规则运动
        noise_mask = np.random.random(size) > 0.9
        image[noise_mask] = [200, 100, 100]  # 红色噪点

        return image

    def _generate_high_risk_image(self, size: Tuple[int, int]) -> np.ndarray:
        """生成高风险图像"""
        image = np.ones((size[1], size[0], 3), dtype=np.uint8) * 50  # 深色背景

        # 混乱的波浪模式
        for y in range(size[1]):
            for x in range(size[0]):
                if np.random.random() > 0.7:
                    intensity = np.random.randint(50, 150)
                    image[y, x] = [intensity, intensity, 255]  # 随机蓝色点

        # 多个不规则形状表示挣扎
        for i in range(np.random.randint(3, 6)):
            center_x = np.random.randint(50, size[0] - 50)
            center_y = np.random.randint(50, size[1] - 50)

            # 随机多边形
            points = []
            for j in range(np.random.randint(5, 8)):
                angle = j * 360 / np.random.randint(4, 7)
                radius = np.random.randint(15, 30)
                x = center_x + int(radius * np.cos(np.radians(angle)))
                y = center_y + int(radius * np.sin(np.radians(angle)))
                points.append([x, y])

            color = [np.random.randint(50, 100),
                     np.random.randint(50, 100),
                     np.random.randint(150, 200)]
            cv2.fillPoly(image, [np.array(points)], color)

        # 添加大量噪点表示剧烈运动
        noise_mask = np.random.random((size[1], size[0])) > 0.8
        image[noise_mask] = [255, 50, 50]  # 红色噪点

        return image

    def organize_dataset(self, train_ratio: float = 0.7, val_ratio: float = 0.2):
        """
        组织数据集为训练/验证/测试集

        Args:
            train_ratio: 训练集比例
            val_ratio: 验证集比例
        """
        test_ratio = 1.0 - train_ratio - val_ratio

        self.logger.info("开始组织数据集...")

        # 确保处理目录存在
        for split in ['train', 'val', 'test']:
            for class_name in self.classes.values():
                split_dir = self.data_root / "processed" / split / class_name
                split_dir.mkdir(parents=True, exist_ok=True)

        # 统计每个类别的图像数量
        class_counts = {}
        for class_name in self.classes.values():
            class_dir = self.data_root / "raw" / "images" / class_name
            if class_dir.exists():
                images = list(class_dir.glob("*.jpg"))
                class_counts[class_name] = len(images)
                self.logger.info(f"{class_name}: {len(images)}张图像")
            else:
                class_counts[class_name] = 0
                self.logger.warning(f"类别目录不存在: {class_dir}")

        # 组织数据集
        for class_name in self.classes.values():
            source_dir = self.data_root / "raw" / "images" / class_name
            if not source_dir.exists():
                continue

            images = list(source_dir.glob("*.jpg"))
            np.random.shuffle(images)

            # 计算分割点
            train_count = int(len(images) * train_ratio)
            val_count = int(len(images) * val_ratio)

            # 复制文件到相应目录
            splits = [
                ("train", images[:train_count]),
                ("val", images[train_count:train_count + val_count]),
                ("test", images[train_count + val_count:])
            ]

            for split_name, split_images in splits:
                for img_path in split_images:
                    dest_dir = self.data_root / "processed" / split_name / class_name
                    shutil.copy2(img_path, dest_dir)

            self.logger.info(f"[SUCCESS] {class_name} 类分割完成: "
                             f"训练集{train_count}张, 验证集{val_count}张, "
                             f"测试集{len(images) - train_count - val_count}张")

    def create_dataset_info(self):
        """创建数据集信息文件"""
        info = {
            "dataset_name": "DrowningDetectionDataset",
            "created_date": datetime.now().isoformat(),
            "classes": self.classes,
            "statistics": {},
            "splits": {
                "train": {"ratio": 0.7, "purpose": "模型训练"},
                "val": {"ratio": 0.2, "purpose": "超参数调优"},
                "test": {"ratio": 0.1, "purpose": "最终评估"}
            }
        }

        # 统计每个分割的图像数量
        for split in ["train", "val", "test"]:
            split_info = {}
            for class_name in self.classes.values():
                split_dir = self.data_root / "processed" / split / class_name
                if split_dir.exists():
                    image_count = len(list(split_dir.glob("*.jpg")))
                    split_info[class_name] = image_count
            info["statistics"][split] = split_info

        # 保存数据集信息
        info_file = self.data_root / "metadata" / "dataset_info.json"
        with open(info_file, 'w', encoding='utf-8') as f:
            json.dump(info, f, indent=2, ensure_ascii=False)

        self.logger.info(f"[SUCCESS] 数据集信息已保存: {info_file}")

    def get_dataset_statistics(self):
        """获取数据集统计信息"""
        stats = {}
        for split in ['train', 'val', 'test']:
            split_stats = {}
            for class_name in self.classes.values():
                class_dir = self.data_root / "processed" / split / class_name
                if class_dir.exists():
                    image_count = len(list(class_dir.glob("*.jpg")))
                    split_stats[class_name] = image_count
            stats[split] = split_stats

        return stats

    def run_full_pipeline(self, num_synthetic_images: int = 1000):
        """运行完整的数据收集流程"""
        self.logger.info("开始完整数据收集流程...")

        # 1. 创建合成数据
        self.create_synthetic_data(num_synthetic_images)

        # 2. 组织数据集
        self.organize_dataset()

        # 3. 创建数据集信息
        self.create_dataset_info()

        # 4. 打印统计信息
        stats = self.get_dataset_statistics()
        self.logger.info("数据集统计信息:")
        for split, split_stats in stats.items():
            total = sum(split_stats.values())
            self.logger.info(f"{split}: {total}张图像 ({split_stats})")

        self.logger.info("[SUCCESS] 完整数据收集流程完成")


def main():
    """数据收集工具主函数"""
    parser = argparse.ArgumentParser(description='溺水检测数据收集工具')
    parser.add_argument('--create-synthetic', type=int, default=0,
                        help='创建合成数据，指定数量')
    parser.add_argument('--organize', action='store_true',
                        help='组织数据集')
    parser.add_argument('--full-pipeline', action='store_true',
                        help='运行完整流程')

    args = parser.parse_args()

    collector = DataCollector()

    if args.create_synthetic > 0:
        collector.create_synthetic_data(args.create_synthetic)

    if args.organize:
        collector.organize_dataset()
        collector.create_dataset_info()

    if args.full_pipeline:
        collector.run_full_pipeline(args.create_synthetic if args.create_synthetic > 0 else 1000)


if __name__ == "__main__":
    import argparse

    main()