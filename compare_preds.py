"""
逐张比较两个模型的预测结果（evaluate.py 保存的 .preds.npz）。

为什么需要它：只看总体精度，FP16 是 75.2%、INT8 是 74.8%，很难判断这 0.4% 是量化造成的
还是抽样波动。逐张比较可以看到：
  - 两个模型对多少张图给出了相同的 top-1 预测（一致率）
  - 有多少张是"FP16 对、INT8 错"，又有多少张是"FP16 错、INT8 对"
  - 用 McNemar 检验判断精度差异是否显著（p 值越小，越说明差异不是偶然）
  - 两个模型输出的 logits 有多接近（余弦相似度）

用法:
    uv run python compare_preds.py models/resnet50.fp16.preds.npz models/resnet50.int8.preds.npz
"""

import argparse
from math import comb
from pathlib import Path

import numpy as np


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def mcnemar_p(b: int, c: int) -> float:
    """McNemar 精确检验（双侧）。b、c 是两个模型"一对一错"的两类图片数。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("a", type=Path, help="基准模型的 .preds.npz（例如 FP16）")
    parser.add_argument("b", type=Path, help="对比模型的 .preds.npz（例如 INT8）")
    parser.add_argument("--show", type=int, default=10, help="列出前几张预测不一致的图片")
    args = parser.parse_args()

    A, B = np.load(args.a), np.load(args.b)
    if not np.array_equal(A["files"], B["files"]):
        raise SystemExit("两个文件评估的图片不同。请用相同的 --imagenet、--exclude、--max_images、--seed 重新评估。")

    labels = A["labels"]
    la, lb = A["logits"], B["logits"]
    pa, pb = la.argmax(1), lb.argmax(1)
    ca, cb = pa == labels, pb == labels
    n = len(labels)

    both_right = int((ca & cb).sum())
    a_only = int((ca & ~cb).sum())
    b_only = int((~ca & cb).sum())
    both_wrong = int((~ca & ~cb).sum())

    cos = (la * lb).sum(1) / (np.linalg.norm(la, axis=1) * np.linalg.norm(lb, axis=1))
    prob_a, prob_b = softmax(la), softmax(lb)
    conf_diff = np.abs(prob_a[np.arange(n), pa] - prob_b[np.arange(n), pa])

    name_a, name_b = args.a.name.replace(".preds.npz", ""), args.b.name.replace(".preds.npz", "")
    print("=" * 60)
    print(f"A = {name_a}\nB = {name_b}\n图片数：{n}")
    print("-" * 60)
    print(f"Top-1 精度         A {ca.mean() * 100:6.2f}%    B {cb.mean() * 100:6.2f}%    "
          f"差 {(cb.mean() - ca.mean()) * 100:+.2f}%")
    print(f"Top-1 预测一致率   {(pa == pb).mean() * 100:.2f}%（{int((pa != pb).sum())} 张不一致）")
    print("-" * 60)
    print("                  B 正确    B 错误")
    print(f"  A 正确      {both_right:8d}  {a_only:8d}")
    print(f"  A 错误      {b_only:8d}  {both_wrong:8d}")
    p = mcnemar_p(a_only, b_only)
    print(f"\nMcNemar 检验 p 值：{p:.3f}")
    if p >= 0.05:
        print("  → p ≥ 0.05：精度差异在统计上不显著，可以认为两者精度相当（差异可能只是偶然）。")
    else:
        print("  → p < 0.05：精度差异显著，量化很可能确实造成了精度变化。")
    print("-" * 60)
    print(f"logits 余弦相似度    平均 {cos.mean():.5f}，最低 {cos.min():.5f}")
    print(f"A 预测类别的置信度差  平均 {conf_diff.mean():.4f}，最大 {conf_diff.max():.4f}")

    diff = np.where(pa != pb)[0]
    if len(diff) and args.show:
        print(f"\n预测不一致的图片（前 {min(args.show, len(diff))} 张）：")
        print(f"  {'图片':<48} {'正确':>5} {'A':>5} {'B':>5}")
        for i in diff[: args.show]:
            print(f"  {A['files'][i]:<48} {labels[i]:>5} {pa[i]:>5} {pb[i]:>5}")
    print("=" * 60)


if __name__ == "__main__":
    main()
