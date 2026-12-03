"""Statistics behind paper 2's verdicts (2ndPaper/PROTOCOL.md §3, frozen 2026-11-20).

macro-F1 is computed exactly as metrics.classification_metrics does (all classes, zero for a class that is neither
true nor predicted). Bootstraps resample windows within each class, jointly for the models compared. For the full
clean test set (H1) the resampling is done on the joint (before, after) prediction counts of each class, which is
the same as resampling that class's windows: a class's resampled pair counts follow a multinomial distribution.
"""
import numpy as np
from scipy import stats

TIERS = ("SUPPORTED (strong)", "SUPPORTED (preliminary)", "INCONCLUSIVE", "NOT SUPPORTED")


def confusion(y, pred, k):
    return np.bincount(np.asarray(y) * k + np.asarray(pred), minlength=k * k).reshape(k, k)


def batch_confusion(y_rows, pred_rows, k):
    """Confusion matrices of many resamples at once: rows of labels and predictions -> (B, k, k)."""
    b = len(y_rows)
    codes = (np.asarray(y_rows) * k + np.asarray(pred_rows)) + (np.arange(b) * k * k)[:, None]
    return np.bincount(codes.ravel(), minlength=b * k * k).reshape(b, k, k)


def macro_f1(cm):
    """Macro-F1 of one confusion matrix (k, k) or a batch (..., k, k); rows = true class."""
    cm = np.asarray(cm, dtype=float)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    denom = cm.sum(axis=-1) + cm.sum(axis=-2)                      # (tp + fn) + (tp + fp) = 2tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.where(denom > 0, denom, 1), 0.0).mean(axis=-1)


def stratified_indices(y, rng, n_boot):
    """(n_boot, n) window indices; each row resamples every class's windows with replacement, keeping counts."""
    y = np.asarray(y)
    parts = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        parts.append(idx[rng.integers(0, len(idx), size=(n_boot, len(idx)))])
    return np.concatenate(parts, axis=1)


def paired_cm_bootstrap(y, before, after, k, rng, n_boot):
    """Bootstrap confusion matrices (n_boot, k, k) before and after, from the same resampled windows."""
    cm_b = np.zeros((n_boot, k, k), dtype=np.int64)
    cm_a = np.zeros((n_boot, k, k), dtype=np.int64)
    y, before, after = np.asarray(y), np.asarray(before), np.asarray(after)
    for c in np.unique(y):
        m = y == c
        counts = np.bincount(before[m] * k + after[m], minlength=k * k)
        draws = rng.multinomial(int(m.sum()), counts / counts.sum(), size=n_boot).reshape(n_boot, k, k)
        cm_b[:, c, :] = draws.sum(axis=2)                          # draws[b, before, after]
        cm_a[:, c, :] = draws.sum(axis=1)
    return cm_b, cm_a


def auc_robustness(eps, f1s):
    """Trapezoidal area under macro-F1 over eps, divided by the eps range (so 0-1)."""
    eps = np.asarray(eps, dtype=float)
    return np.trapezoid(np.asarray(f1s, dtype=float), eps, axis=-1) / (eps[-1] - eps[0])


def tier(d, lo, hi, margin):
    """Four-tier verdict v1.1 for a quantity d (higher = better for the hypothesis) with 95% CI [lo, hi]."""
    if lo > margin:
        return TIERS[0]
    if d > margin:
        return TIERS[1]
    return TIERS[2] if hi > margin else TIERS[3]


def weakest(verdicts):
    return max(verdicts, key=TIERS.index)


def holm(pvalues):
    """Holm-adjusted p-values, same order as given."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def h4_tests(asr_trace, asr_baselines):
    """Per-class ASR (mean over seeds) of TRACE-MoE vs each baseline: Wilcoxon signed-rank, Holm.
    Returns {baseline: (holm p, mean difference TRACE-MoE - baseline)}."""
    names = list(asr_baselines)
    raw = [stats.wilcoxon(asr_trace, asr_baselines[n]).pvalue for n in names]
    return {n: (float(p), float(np.mean(np.asarray(asr_trace) - asr_baselines[n]))) for n, p in zip(names, holm(raw))}


def h4_verdict(tests, alpha=0.05):
    lower_sig = [p < alpha and d < 0 for p, d in tests.values()]
    if all(lower_sig):
        return TIERS[0]
    if any(p < alpha and d > 0 for p, d in tests.values()):
        return TIERS[3]
    return TIERS[1] if all(d < 0 for _, d in tests.values()) else TIERS[2]


def h8_verdict(rows):
    """rows: per seed (ASR TRACE-MoE, ASR best baseline, ASR dense expert), all fine-tuned, eps = 0.25."""
    gaps = [t - b for t, b, _ in rows]
    closed = [(t - d) / g if g > 0 else float("nan") for (t, _, d), g in zip(rows, gaps)]
    n_gap_le_0 = sum(g <= 0 for g in gaps)
    n_closed = sum(c >= 0.5 for c in closed if not np.isnan(c))
    verdict = "NOT APPLICABLE" if n_gap_le_0 >= 3 else ("SUPPORTED" if n_closed >= 3 else "NOT SUPPORTED")
    return {"gap": gaps, "closed": closed, "n_gap_le_0": n_gap_le_0, "n_closed_ge_half": n_closed, "verdict": verdict}
