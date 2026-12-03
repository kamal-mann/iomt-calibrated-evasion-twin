"""Attack budgets set per feature in raw units of benign traffic (paper 2, PROTOCOL.md A11; exploratory).

The threat model bounds each mutable feature by eps in units of the detector's robust scaler, which was fitted on
training traffic dominated by attacks; for the packet rate that allows changes several times the benign spread.
Here each mutable feature f may move by at most eps * min(1, IQR_benign(f) / scale(f)) in scaled units, i.e. by eps
times the smaller of its benign and its scaler interquartile range in raw units. A feature with no benign spread
(IQR 0) becomes immutable.

The attacks are reused unchanged through a change of variables: they run on u = x / r against a detector that
multiplies its input by r, so their usual eps-box in u is the per-feature box eps * r in x.
"""
import numpy as np
import torch

from .attacks import apgd_restarts
from .twin_attack import row_xlog


def benign_raw_iqr(wd, rows, max_windows, seed):
    """Interquartile range of each feature's raw value over benign training rows (a seeded sample of windows)."""
    st = wd.starts["train"]
    if len(st) > max_windows:
        st = np.sort(np.random.default_rng(seed).choice(st, max_windows, replace=False))
    needed, x64 = row_xlog(rows, wd.row_index, st, wd.T)
    raw = np.expm1(x64[wd.y["label2"][needed] == 0])
    q75, q25 = np.percentile(raw, [75, 25], axis=0)
    return q75 - q25


def budget_ratio(iqr_benign, scale, mask):
    """(r, mask): r_f = min(1, IQR_benign / scale) on mutable features with benign spread, 1 elsewhere; mutable
    features without benign spread are removed from the mask."""
    mask = np.asarray(mask, dtype=np.float32).copy()
    r = np.clip(np.asarray(iqr_benign, dtype=np.float64) / np.asarray(scale, dtype=np.float64), 0.0, 1.0)
    frozen = (mask > 0) & (r <= 0)
    mask[frozen] = 0.0
    r = np.where(mask > 0, r, 1.0)
    return r.astype(np.float32), mask


class ScaledInput(torch.nn.Module):
    """The detector seen from u = x / r: forward(u) = model(u * r)."""

    def __init__(self, model, r):
        super().__init__()
        self.model, self.heads = model, model.heads
        self.register_buffer("r", r)

    def forward(self, u, proto):
        return self.model(u * self.r, proto)


def raw_budget_apgd(r, steps, restarts, objective_fn=None):
    """An attack with the signature of make_eval_attack's, under the per-feature budget eps * r.
    objective_fn(u0) -> objective in u-space, for the twin-aware attack (None: the plain attack loss)."""
    def attack(model, x, p, y19, eps, mask, lower, upper):
        wrapped = ScaledInput(model, r).eval()
        u0 = x / r
        obj = objective_fn(u0) if objective_fn is not None else None
        u = apgd_restarts(wrapped, u0, p, y19, eps, steps, mask, lower / r, upper / r, restarts=restarts,
                          objective=obj)
        return u * r
    return attack
