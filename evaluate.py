"""
第 4 步：把 ONNX 构建成 TensorRT 引擎，在 ImageNet 验证集上评估 top-1 / top-5 精度和推理延迟。

对应官方示例的 evaluate.py --engine_precision=stronglyTyped。
"强类型（strongly typed）"的意思是：每一层的精度完全按 ONNX 文件里写的执行
（FP16 层就用 FP16，Q/DQ 包围的层就用 INT8），TensorRT 不会自己改精度。
所以 FP16 基准要用 FP16 的 ONNX 文件，INT8 要用 ModelOpt 量化后的 ONNX 文件。

用法（分别评估 FP16 基准和 INT8 量化模型，对比结果）:
    uv run python evaluate.py --onnx models/resnet50.fp16.onnx --imagenet D:\\datasets\\imagenet\\val
    uv run python evaluate.py --onnx models/resnet50.int8.onnx --imagenet D:\\datasets\\imagenet\\val

支持两种数据集文件夹格式（详见 common.load_labeled_images）:
    ImageNetV2：  imagenetv2-matched-frequency-format-val/0/ ... /999/   文件夹名 = 类别编号
    ImageNet：    val/n01440764/ ... （1000 个 WordNet ID 文件夹，排序后的顺序 = 类别编号）

校准和评估只能用同一个数据集时，加 --exclude calib.files.txt 跳过已用于校准的图片。
"""

import argparse
import time
from pathlib import Path

import cupy as cp
import numpy as np
import tensorrt as trt
from PIL import Image

from common import get_eval_transform, load_labeled_images

LOGGER = trt.Logger(trt.Logger.WARNING)


def build_or_load_engine(onnx_path: Path, rebuild: bool) -> trt.ICudaEngine:
    """构建强类型的 TensorRT 引擎，并缓存到 <onnx>.engine。"""
    engine_path = onnx_path.with_suffix(".engine")
    runtime = trt.Runtime(LOGGER)

    if engine_path.exists() and not rebuild:
        print(f"读取已缓存的引擎：{engine_path}")
        return runtime.deserialize_cuda_engine(engine_path.read_bytes())

    print(f"正在构建 TensorRT 引擎（可能需要几分钟）：{onnx_path}")
    builder = trt.Builder(LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, LOGGER)
    if not parser.parse_from_file(str(onnx_path)):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"ONNX 解析失败：\n{errors}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)  # 4 GB 工作空间

    t0 = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("引擎构建失败，请查看上方的 TensorRT 日志")
    engine_path.write_bytes(bytes(serialized))
    print(f"构建完成，用时 {time.perf_counter() - t0:.0f} 秒，已缓存到 {engine_path}")
    return runtime.deserialize_cuda_engine(serialized)


class TrtRunner:
    """用 cupy 管理显存，执行 TensorRT 推理（假设模型只有一个输入、一个输出，形状固定）。"""

    def __init__(self, engine: trt.ICudaEngine):
        self.engine = engine
        self.context = engine.create_execution_context()
        names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
        self.in_name = next(n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.out_name = next(n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)

        self.in_shape = tuple(engine.get_tensor_shape(self.in_name))
        if any(d < 0 for d in self.in_shape):
            raise ValueError(f"本脚本只支持固定输入形状，当前为 {self.in_shape}")
        self.in_dtype = trt.nptype(engine.get_tensor_dtype(self.in_name))
        out_shape = tuple(self.context.get_tensor_shape(self.out_name))
        out_dtype = trt.nptype(engine.get_tensor_dtype(self.out_name))

        self.d_in = cp.empty(self.in_shape, dtype=self.in_dtype)
        self.d_out = cp.empty(out_shape, dtype=out_dtype)
        self.context.set_tensor_address(self.in_name, self.d_in.data.ptr)
        self.context.set_tensor_address(self.out_name, self.d_out.data.ptr)
        self.stream = cp.cuda.Stream(non_blocking=True)

        print(f"输入 {self.in_name}: {self.in_shape} {np.dtype(self.in_dtype).name}；"
              f"输出 {self.out_name}: {out_shape} {np.dtype(out_dtype).name}")

    @property
    def batch_size(self) -> int:
        return self.in_shape[0]

    def execute(self) -> None:
        self.context.execute_async_v3(self.stream.ptr)

    def infer(self, batch: np.ndarray) -> np.ndarray:
        self.d_in.set(batch.astype(self.in_dtype, copy=False), stream=self.stream)
        self.execute()
        out = self.d_out.get(stream=self.stream)
        self.stream.synchronize()
        return out.astype(np.float32)

    def measure_latency(self, warmup: int = 20, iters: int = 200) -> float:
        """只测 GPU 上的推理时间（不含读图和预处理），单位 ms / batch。"""
        for _ in range(warmup):
            self.execute()
        self.stream.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            self.execute()
        self.stream.synchronize()
        return (time.perf_counter() - t0) * 1000 / iters


def select_samples(root: Path, exclude_file: Path | None, max_images: int, seed: int):
    exclude = None
    if exclude_file:
        exclude = {Path(line) for line in exclude_file.read_text(encoding="utf-8").splitlines() if line}
    samples = load_labeled_images(root, exclude)
    if max_images and len(samples) > max_images:
        rng = np.random.default_rng(seed)
        samples = [samples[i] for i in sorted(rng.choice(len(samples), max_images, replace=False))]
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--imagenet", type=Path, required=True,
                        help="评估数据集文件夹（ImageNet 验证集或 ImageNetV2）")
    parser.add_argument("--exclude", type=Path, default=None,
                        help="要跳过的图片清单（prep_calib.py 生成的 calib.files.txt）")
    parser.add_argument("--model", default="resnet50", help="timm 模型名（用于取预处理配置）")
    parser.add_argument("--max_images", type=int, default=0, help="评估图片数量上限；0 表示全部")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rebuild", action="store_true", help="忽略缓存，重新构建引擎")
    args = parser.parse_args()

    runner = TrtRunner(build_or_load_engine(args.onnx, args.rebuild))
    print(f"\n推理延迟：{runner.measure_latency():.3f} ms / batch（batch={runner.batch_size}）\n")

    transform = get_eval_transform(args.model)
    samples = select_samples(args.imagenet, args.exclude, args.max_images, args.seed)
    print(f"评估 {len(samples)} 张图片...")

    top1 = top5 = 0
    bs = runner.batch_size
    for start in range(0, len(samples), bs):
        chunk = samples[start:start + bs]
        x = np.stack([transform(Image.open(f).convert("RGB")).numpy() for f, _ in chunk])
        if len(chunk) < bs:  # 最后一批不足时补零，结果只取有效部分
            x = np.concatenate([x, np.zeros((bs - len(chunk), *x.shape[1:]), x.dtype)])
        logits = runner.infer(x)[:len(chunk)]
        labels = np.array([label for _, label in chunk])
        pred5 = np.argsort(-logits, axis=1)[:, :5]
        top1 += int((pred5[:, 0] == labels).sum())
        top5 += int((pred5 == labels[:, None]).any(axis=1).sum())

    n = len(samples)
    print(f"\n模型：{args.onnx.name}")
    print(f"Top-1 精度：{top1 / n * 100:.2f}%")
    print(f"Top-5 精度：{top5 / n * 100:.2f}%")


if __name__ == "__main__":
    main()
