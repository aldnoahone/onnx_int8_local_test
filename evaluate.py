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

学习用的分析选项（可以组合使用）:
    --inspect / --inspect_all   引擎检查器：每层实际使用的精度（INT8 / FP16 ...）
    --profile                   逐层耗时：哪些层最慢、各精度的层各占多少时间
    --no_eval                   只做以上分析和测速，不评估精度
每次评估都会保存逐张预测结果 <onnx>.preds.npz，用 compare_preds.py 比较两个模型。
"""

import argparse
import time
from pathlib import Path

import cupy as cp
import numpy as np
import tensorrt as trt
from PIL import Image

from common import get_eval_transform, load_labeled_images
from trt_tools import inspect_engine, profile_layers

class FilteringLogger(trt.ILogger):
    """只显示 WARNING 及以上的 TensorRT 日志，并屏蔽已知无害的提示。

    ModelOpt 把 Q/DQ 的尺度（scale）存成 FP16，TensorRT 处理 INT8 卷积时会把它们转成 FP32，
    每个 Conv 打印两条 "converting conv ... scales to fp32"。FP16 → FP32 是无损转换，不影响精度。
    """

    HARMLESS = ("scales to fp32",)

    def __init__(self):
        trt.ILogger.__init__(self)
        self.suppressed = 0

    def log(self, severity, msg):
        if int(severity) > int(trt.ILogger.Severity.WARNING):   # 数值越大越不重要（INFO、VERBOSE）
            return
        if any(key in msg.lower() for key in self.HARMLESS):
            self.suppressed += 1
            return
        print(f"[TensorRT] {msg}")


LOGGER = FilteringLogger()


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
    # 在引擎中记录每层的详细信息（精度、融合了哪些节点等），--inspect / --profile 需要它
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    t0 = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("引擎构建失败，请查看上方的 TensorRT 日志")
    engine_path.write_bytes(bytes(serialized))
    print(f"构建完成，用时 {time.perf_counter() - t0:.0f} 秒，已缓存到 {engine_path}")
    if LOGGER.suppressed:
        print(f"（已隐藏 {LOGGER.suppressed} 条 Q/DQ 尺度 FP16→FP32 的转换提示，属于无损转换，不影响精度）")
    return runtime.deserialize_cuda_engine(serialized)


class TrtRunner:
    """用 cupy 管理显存，执行 TensorRT 推理（假设模型只有一个输入、一个输出，形状固定）。"""

    def __init__(self, engine: trt.ICudaEngine):
        self.engine = engine
        self.context = engine.create_execution_context()
        names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
        self.io_names = names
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

    @property
    def bindings(self) -> list[int]:
        """按张量编号顺序排列的显存地址，供同步执行接口 execute_v2 使用。"""
        ptr = {self.in_name: self.d_in.data.ptr, self.out_name: self.d_out.data.ptr}
        return [ptr[n] for n in self.io_names]

    def execute(self) -> None:
        self.context.execute_async_v3(self.stream.ptr)

    def infer(self, batch: np.ndarray) -> np.ndarray:
        self.d_in.set(batch.astype(self.in_dtype, copy=False), stream=self.stream)
        self.execute()
        out = self.d_out.get(stream=self.stream)
        self.stream.synchronize()
        return out.astype(np.float32)

    def measure_latency(self, warmup: int = 50, iters: int = 500) -> np.ndarray:
        """只测 GPU 计算时间（不含读图、预处理和数据拷贝）。返回每次推理的耗时（ms / batch）。"""
        for _ in range(warmup):
            self.execute()
        self.stream.synchronize()
        times = np.empty(iters)
        for i in range(iters):
            t0 = time.perf_counter()
            self.execute()
            self.stream.synchronize()
            times[i] = (time.perf_counter() - t0) * 1000
        return times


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
    parser.add_argument("--imagenet", type=Path, default=None,
                        help="评估数据集文件夹（ImageNet 验证集或 ImageNetV2）")
    parser.add_argument("--exclude", type=Path, default=None,
                        help="要跳过的图片清单（prep_calib.py 生成的 calib.files.txt）")
    parser.add_argument("--model", default="resnet50", help="timm 模型名（用于取预处理配置）")
    parser.add_argument("--max_images", type=int, default=500,
                        help="评估图片数量（固定随机种子抽取，FP16 和 INT8 用的是同一批图片）；0 表示全部")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rebuild", action="store_true", help="忽略缓存，重新构建引擎")
    parser.add_argument("--results", type=Path, default=Path("results.csv"),
                        help="把结果追加到这个 CSV 文件，方便对比多个模型")
    parser.add_argument("--inspect", action="store_true",
                        help="用引擎检查器显示每层实际使用的精度（INT8 / FP16 ...）")
    parser.add_argument("--inspect_all", action="store_true", help="同 --inspect，并列出逐层明细")
    parser.add_argument("--profile", action="store_true", help="测量每一层的耗时，显示最慢的层")
    parser.add_argument("--no_eval", action="store_true",
                        help="只做检查 / 测速，不评估精度（不需要 --imagenet）")
    args = parser.parse_args()
    if not args.no_eval and args.imagenet is None:
        parser.error("评估精度需要 --imagenet；只想检查引擎时加 --no_eval")

    engine = build_or_load_engine(args.onnx, args.rebuild)
    runner = TrtRunner(engine)
    bs = runner.batch_size

    layer_prec: dict[str, str] = {}
    if args.inspect or args.inspect_all or args.profile:
        try:
            layer_prec = inspect_engine(engine, runner.context, args.onnx.with_suffix(".layers.json"),
                                        show_all=args.inspect_all)
        except Exception as e:  # 检查失败不影响后面的评估
            print(f"[检查器] 出错：{e}")
    if args.profile:
        try:
            profile_layers(engine, runner.context, runner.bindings, layer_prec)
        except Exception as e:
            print(f"[逐层耗时] 出错：{e}")

    print("\n测量 GPU 推理延迟...")
    gpu_ms = runner.measure_latency()
    if args.no_eval:
        print(f"平均 {gpu_ms.mean():.3f} ms / batch，中位数 {np.median(gpu_ms):.3f} ms，"
              f"P99 {np.percentile(gpu_ms, 99):.3f} ms（batch={bs}）")
        return

    transform = get_eval_transform(args.model)
    samples = select_samples(args.imagenet, args.exclude, args.max_images, args.seed)
    print(f"评估 {len(samples)} 张图片...")

    top1 = top5 = 0
    prep_s = infer_s = 0.0
    all_logits = []
    t_start = time.perf_counter()
    for start in range(0, len(samples), bs):
        chunk = samples[start:start + bs]

        t0 = time.perf_counter()
        x = np.stack([transform(Image.open(f).convert("RGB")).numpy() for f, _ in chunk])
        if len(chunk) < bs:  # 最后一批不足时补零，结果只取有效部分
            x = np.concatenate([x, np.zeros((bs - len(chunk), *x.shape[1:]), x.dtype)])
        t1 = time.perf_counter()
        logits = runner.infer(x)[:len(chunk)]  # 含 CPU→GPU 拷贝、推理、GPU→CPU 拷贝
        t2 = time.perf_counter()
        prep_s += t1 - t0
        infer_s += t2 - t1

        all_logits.append(logits)
        labels = np.array([label for _, label in chunk])
        pred5 = np.argsort(-logits, axis=1)[:, :5]
        top1 += int((pred5[:, 0] == labels).sum())
        top5 += int((pred5 == labels[:, None]).any(axis=1).sum())
    total_s = time.perf_counter() - t_start

    n = len(samples)
    n_batches = -(-n // bs)
    gpu_mean = gpu_ms.mean()
    acc1, acc5 = top1 / n * 100, top5 / n * 100

    print("\n" + "=" * 56)
    print(f"模型：{args.onnx.name}（batch={bs}）")
    print(f"评估图片：{n} 张")
    print("-" * 56)
    print(f"Top-1 精度：{acc1:.2f}%")
    print(f"Top-5 精度：{acc5:.2f}%")
    print("-" * 56)
    print("GPU 推理延迟（纯计算，{} 次测量）".format(len(gpu_ms)))
    print(f"  平均 {gpu_mean:.3f} ms / batch = {gpu_mean / bs:.3f} ms / 张")
    print(f"  中位数 {np.median(gpu_ms):.3f} ms，P99 {np.percentile(gpu_ms, 99):.3f} ms")
    print(f"  吞吐量 {bs / gpu_mean * 1000:.0f} 张 / 秒")
    print("评估过程中的平均耗时")
    print(f"  推理（含显存拷贝）{infer_s / n_batches * 1000:.3f} ms / batch")
    print(f"  读图 + 预处理    {prep_s / n * 1000:.2f} ms / 张")
    print(f"  评估总用时       {total_s:.1f} 秒")
    print("=" * 56)

    new_file = not args.results.exists()
    with args.results.open("a", encoding="utf-8") as f:
        if new_file:
            f.write("model,batch,images,top1,top5,gpu_ms_mean,gpu_ms_median,gpu_ms_p99,"
                    "infer_ms_per_batch,prep_ms_per_image\n")
        f.write(f"{args.onnx.name},{bs},{n},{acc1:.2f},{acc5:.2f},{gpu_mean:.3f},"
                f"{np.median(gpu_ms):.3f},{np.percentile(gpu_ms, 99):.3f},"
                f"{infer_s / n_batches * 1000:.3f},{prep_s / n * 1000:.2f}\n")
    print(f"结果已追加到 {args.results}")

    # 保存每张图片的输出，用 compare_preds.py 逐张比较两个模型
    preds_path = args.onnx.with_suffix(".preds.npz")
    np.savez_compressed(
        preds_path,
        logits=np.concatenate(all_logits).astype(np.float32),
        labels=np.array([label for _, label in samples]),
        files=np.array([f"{f.parent.name}/{f.name}" for f, _ in samples]),
    )
    print(f"逐张预测结果已保存到 {preds_path}")


if __name__ == "__main__":
    main()
