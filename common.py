"""
各步骤共用的工具函数。

最重要的一点：校准数据和评估数据必须使用完全相同的预处理。
这里统一从 timm 读取该模型的官方预处理配置（输入尺寸、缩放方式、裁剪比例、均值和方差），
避免手写时出错。
"""

import re
from pathlib import Path

import timm
from PIL import Image
from timm.data import create_transform, resolve_data_config

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def get_data_config(model_name: str) -> dict:
    """读取模型的预处理配置。pretrained=False：不下载权重，只取配置。"""
    model = timm.create_model(model_name, pretrained=False)
    return resolve_data_config({}, model=model)


def get_eval_transform(model_name: str):
    """返回评估用的预处理流程（PIL 图片 → 归一化后的 CHW float32 张量）。"""
    return create_transform(**get_data_config(model_name), is_training=False)


def is_image(path: Path) -> bool:
    """判断文件是不是图片。

    扩展名是常见图片格式时直接认定；否则（例如没有扩展名的文件）读取文件头确认。
    有些数据集（如部分 ImageNetV2 发布版本）的图片文件没有扩展名。
    """
    if not path.is_file() or path.name.startswith("."):
        return False
    if path.suffix.lower() in IMAGE_EXTS:
        return True
    try:
        with Image.open(path) as img:  # 只读取文件头，不解码整张图，速度很快
            return img.format is not None
    except Exception:
        return False


def check_dir(folder: Path) -> None:
    """确认文件夹存在；在 WSL / Linux 中误用了 Windows 路径时给出提示。"""
    if folder.is_dir():
        return
    text = str(folder)
    print(f"找不到文件夹：{text}")
    if re.match(r"^[A-Za-z]:", text) or "\\" in text:
        drive = text[0].lower()
        rest = text[2:].replace("\\", "/").lstrip("/")
        print("这看起来是 Windows 格式的路径。在 WSL 中，Windows 的磁盘挂载在 /mnt/<盘符>/ 下，例如：")
        print(f"  /mnt/{drive}/{rest}")
        print("如果路径里的反斜杠已经被 bash 吃掉了，请给路径加上引号，或用 wslpath 转换：")
        print("  wslpath 'C:\\path\\to\\folder'")
    raise SystemExit(1)


def report_no_images(folder: Path) -> None:
    """找不到图片时，列出文件夹里实际有什么，方便排查。"""
    entries = sorted(folder.rglob("*"))[:10]
    print(f"{folder} 中没有找到图片。前几个条目是：")
    for e in entries:
        print(f"  {'[文件夹] ' if e.is_dir() else ''}{e.relative_to(folder)}")
    if not entries:
        print("  （文件夹是空的，请检查路径是否正确）")


def list_images(folder: Path) -> list[Path]:
    """递归列出文件夹里的所有图片，按路径排序以保证结果可复现。"""
    return sorted(p for p in folder.rglob("*") if is_image(p))


def load_labeled_images(root: Path, exclude: set[Path] | None = None) -> list[tuple[Path, int]]:
    """读取"每个类别一个子文件夹"格式的数据集，返回 (图片路径, 类别编号) 列表。

    支持两种文件夹命名：
      - ImageNetV2：文件夹名就是类别编号（0 ~ 999），直接按数字取编号。
        注意不能按名称排序，否则字符串顺序 0, 1, 10, 100... 会让编号全部错位。
      - ImageNet 官方验证集：文件夹名是 WordNet ID（n01440764 ...），
        按名称排序后的顺序就是类别编号。
    exclude 中的图片（例如已经用于校准的图片）会被跳过。
    """
    check_dir(root)
    class_dirs = [d for d in root.iterdir() if d.is_dir()]
    if not class_dirs:
        raise SystemExit(f"{root} 中没有类别子文件夹")

    if all(d.name.isdigit() for d in class_dirs):
        labels = {d: int(d.name) for d in class_dirs}
        print(f"检测到数字命名的类别文件夹（ImageNetV2 格式），共 {len(class_dirs)} 类")
    else:
        labels = {d: i for i, d in enumerate(sorted(class_dirs, key=lambda d: d.name))}
        print(f"按文件夹名称排序确定类别编号（ImageNet 格式），共 {len(class_dirs)} 类")
    if len(class_dirs) != 1000:
        print("[警告] 类别文件夹不是 1000 个，请确认数据集是否完整")

    exclude = {p.resolve() for p in (exclude or set())}
    samples = [
        (f, labels[d])
        for d in sorted(class_dirs, key=lambda d: labels[d])
        for f in sorted(d.iterdir())
        if is_image(f) and f.resolve() not in exclude
    ]
    if exclude:
        print(f"已排除 {len(exclude)} 张用于校准的图片")
    if not samples:
        report_no_images(root)
        raise SystemExit(1)
    return samples
