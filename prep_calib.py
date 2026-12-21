"""
第 2 步：从本地图片文件夹生成校准数据 calib.npy。

对应官方示例的 image_prep.py（官方从 Hugging Face 下载 tiny-imagenet；这里改为读取本地文件夹，
内网也能用）。预处理和 evaluate.py 完全相同，都来自 common.get_eval_transform()。

用法:
    uv run python prep_calib.py --model resnet50 --images D:\\datasets\\imagenet\\train --size 500 --out calib.npy

注意：
  - TensorRT 建议 CNN 和 ViT 模型至少使用 500 张校准图片。
  - 用过的图片会记录在 <out>.files.txt 中。如果校准和评估只能用同一个数据集
    （例如只有 ImageNetV2），评估时加 --exclude calib.files.txt，避免同一张图既校准又评估。
  - 换成你自己的模型时，要从现场图片中抽取，良品和各类缺陷品都要有。
"""

import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image

from common import check_dir, get_eval_transform, list_images, report_no_images


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="resnet50")
    parser.add_argument("--images", type=Path, required=True, help="图片文件夹（会递归查找）")
    parser.add_argument("--size", type=int, default=500, help="校准图片数量")
    parser.add_argument("--out", type=Path, default=Path("calib.npy"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    check_dir(args.images)
    files = list_images(args.images)
    if not files:
        report_no_images(args.images)
        raise SystemExit(1)
    if len(files) > args.size:
        files = random.Random(args.seed).sample(files, args.size)
    print(f"使用 {len(files)} 张图片生成校准数据")

    transform = get_eval_transform(args.model)
    batch = np.stack([
        transform(Image.open(f).convert("RGB")).numpy() for f in files
    ]).astype(np.float32)

    np.save(args.out, batch)
    print(f"已保存 {args.out}：shape={batch.shape}, dtype={batch.dtype}, "
          f"约 {batch.nbytes / 2**20:.0f} MB")

    # 记录用了哪些图片：校准和评估只能用同一个数据集时，评估时用 --exclude 跳过它们
    list_file = args.out.with_suffix(".files.txt")
    list_file.write_text("\n".join(str(f.resolve()) for f in files), encoding="utf-8")
    print(f"校准图片清单：{list_file}")


if __name__ == "__main__":
    main()
