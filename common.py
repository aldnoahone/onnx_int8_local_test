"""
各步骤共用的工具函数。

最重要的一点：校准数据和评估数据必须使用完全相同的预处理。
这里统一从 timm 读取该模型的官方预处理配置（输入尺寸、缩放方式、裁剪比例、均值和方差），
避免手写时出错。
"""

from pathlib import Path

import timm
from timm.data import create_transform, resolve_data_config

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def get_data_config(model_name: str) -> dict:
    """读取模型的预处理配置。pretrained=False：不下载权重，只取配置。"""
    model = timm.create_model(model_name, pretrained=False)
    return resolve_data_config({}, model=model)


def get_eval_transform(model_name: str):
    """返回评估用的预处理流程（PIL 图片 → 归一化后的 CHW float32 张量）。"""
    return create_transform(**get_data_config(model_name), is_training=False)


def list_images(folder: Path) -> list[Path]:
    """递归列出文件夹里的所有图片，按路径排序以保证结果可复现。"""
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
