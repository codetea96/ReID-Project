# config_fixed.py
import os
from pathlib import Path


class FixedConfig:
    def __init__(self):
        # 硬件配置
        self.DEVICE = "cpu"

        # 模型配置
        self.MODEL_NAME = "osnet_x1_0"

        # 匹配参数
        self.SIMILARITY_THRESHOLD = 0.7

        # 路径配置
        self.PATHS = {
            'query_persons': "data/query_persons",
            'gallery_persons': "data/gallery_persons",
            'models': "data/models"
        }


        # 创建目录
        for name, path in self.PATHS.items():
            Path(path).mkdir(parents=True, exist_ok=True)
            print(f"✓ 创建目录: {path}")

        print(f"配置完成 - 设备: {self.DEVICE}, 阈值: {self.SIMILARITY_THRESHOLD}")


config = FixedConfig()