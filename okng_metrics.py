"""
Metrics for OK/NG inspection models that output a score and decide by a threshold
(anomaly detection such as SuperSimpleNet, or a classifier's "NG probability").

Convention: label 1 = NG (defective), 0 = OK. By default a HIGHER score means "more likely NG"
(score >= threshold -> NG). Use lower_is_ng=True when a higher score means OK
(e.g. a "good" probability); then score <= threshold -> NG.

  escape   = NG predicted as OK  (missed defect - usually the most expensive error)
  overkill = OK predicted as NG  (good part rejected)
"""

import numpy as np


def auroc(scores: np.ndarray, labels: np.ndarray, lower_is_ng: bool = False) -> float:
    """Area under the ROC curve (threshold-independent). 1.0 = perfect separation, 0.5 = random.
    Rank-based (Mann-Whitney) computation, ties get the average rank."""
    s = -scores if lower_is_ng else scores
    pos, neg = labels == 1, labels == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.bincount(inverse, weights=ranks) / counts)[inverse]     # average rank for ties
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def confusion(scores: np.ndarray, labels: np.ndarray, threshold: float, lower_is_ng: bool = False) -> dict:
    pred_ng = scores <= threshold if lower_is_ng else scores >= threshold
    ng, ok = labels == 1, labels == 0
    tp, fn = int((pred_ng & ng).sum()), int((~pred_ng & ng).sum())
    fp, tn = int((pred_ng & ok).sum()), int((~pred_ng & ok).sum())
    n_ng, n_ok = tp + fn, fp + tn
    nan = float("nan")
    return {
        "threshold": float(threshold), "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "accuracy": (tp + tn) / max(n_ng + n_ok, 1),
        "ng_detection": tp / n_ng if n_ng else nan,       # share of NG parts that are caught
        "escape_rate": fn / n_ng if n_ng else nan,
        "overkill_rate": fp / n_ok if n_ok else nan,
        "balanced_accuracy": ((tp / n_ng if n_ng else 0) + (tn / n_ok if n_ok else 0)) / 2,
    }


def suggest_thresholds(scores: np.ndarray, labels: np.ndarray, lower_is_ng: bool = False) -> dict:
    """Two common choices: the best balanced accuracy, and the loosest threshold with zero escapes."""
    out = {"best_balanced": max((confusion(scores, labels, t, lower_is_ng) for t in np.unique(scores)),
                                key=lambda c: c["balanced_accuracy"])}
    ng_scores = scores[labels == 1]
    if len(ng_scores):
        t = ng_scores.max() if lower_is_ng else ng_scores.min()
        out["zero_escape"] = confusion(scores, labels, t, lower_is_ng)
    return out


def _show(title: str, c: dict) -> None:
    print(f"{title}: threshold {c['threshold']:.6g}")
    print(f"    accuracy {c['accuracy'] * 100:.2f}%   NG detection {c['ng_detection'] * 100:.2f}%   "
          f"escapes {c['fn']} ({c['escape_rate'] * 100:.2f}%)   overkill {c['fp']} ({c['overkill_rate'] * 100:.2f}%)")
    print("                   predicted OK   predicted NG")
    print(f"    actual OK     {c['tn']:12d}   {c['fp']:12d}")
    print(f"    actual NG     {c['fn']:12d}   {c['tp']:12d}")


def print_report(scores: np.ndarray, labels: np.ndarray, threshold: float | None,
                 lower_is_ng: bool = False) -> dict:
    """Print OK/NG metrics; returns {'accuracy': ..., 'auroc': ...} for the results file."""
    n_ng, n_ok = int((labels == 1).sum()), int((labels == 0).sum())
    auc = auroc(scores, labels, lower_is_ng)
    rule = "score <= threshold -> NG" if lower_is_ng else "score >= threshold -> NG"
    print(f"OK images: {n_ok}, NG images: {n_ng}   ({rule})")
    if n_ok:
        print(f"Score range OK: [{scores[labels == 0].min():.6g}, {scores[labels == 0].max():.6g}]")
    if n_ng:
        print(f"Score range NG: [{scores[labels == 1].min():.6g}, {scores[labels == 1].max():.6g}]")
    print(f"AUROC (threshold-independent): {auc:.4f}")
    if auc < 0.5:
        print("  Note: AUROC < 0.5 means NG images mostly get LOWER scores than OK images. If that is how your "
              "model works, add --lower_is_ng (or LOWER_IS_NG=1); otherwise check the preprocessing.")

    result = {"accuracy": float("nan"), "auroc": auc}
    if threshold is not None:
        c = confusion(scores, labels, threshold, lower_is_ng)
        _show("At the given threshold", c)
        result["accuracy"] = c["accuracy"]
    sugg = suggest_thresholds(scores, labels, lower_is_ng)
    print("Suggested thresholds for THIS model (they may shift after quantization - compare precisions):")
    _show("  best balanced accuracy", sugg["best_balanced"])
    if "zero_escape" in sugg:
        _show("  zero escapes (every NG detected)", sugg["zero_escape"])
    return result
