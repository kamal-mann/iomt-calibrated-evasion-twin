"""Evasion against the per-device detector, and what the twin sees (paper 2, H5-H7; PROTOCOL.md §5, A3 and A4).

The attack moves the detector's (scaled) input; each row's raw features move by the same amount times the scaler's
scale (mutable features only, clipped at 0), and the twin's deviation ‖Δ‖ of the attacked window is recomputed
from those raw values against each row's profile: log1p, |x - μ| / (σ + ε), mean over the window's rows and over
features, as the twin does for clean windows. A row's profile stays the one chosen for the clean row.
"""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .attacks import _evaded, _loss_from_logits, _predict_batch, apgd_restarts
from .data.windows import class_balanced_sample
from .twin import EPSILON, feature_matrix
from .train import iterate


def twinned_test_starts(wd, twinned, max_windows, seed):
    """Class-balanced sample of test windows whose last row is on a twinned host (sorted)."""
    st = wd.starts["test"]
    host = np.asarray(wd.devices)[wd.device_id[st + wd.T - 1]]
    st = st[np.isin(host, list(twinned))]
    lab = wd.y["label19"][st + wd.T - 1]
    idx = class_balanced_sample(lab, max(1, max_windows // max(len(np.unique(lab)), 1)), seed)
    return st[np.sort(idx)]


def profile_arrays(wd, profiles):
    """(μ, σ) per profile key of wd.twin_keys, shape (K, F), on the twin's log scale."""
    mu = np.stack([profiles.profiles[k].mu for k in wd.twin_keys])
    sigma = np.stack([profiles.profiles[k].sigma for k in wd.twin_keys])
    return mu, sigma


def row_xlog(rows, row_index, starts, T):
    """Float64 rows on the twin's log scale for the rows of the given windows: (needed wd-row positions, values).
    wd.xlog is float32, which features with a near-zero profile σ amplify; the twin's own deviation used float64."""
    needed = np.unique((np.asarray(starts)[:, None] + np.arange(T)).ravel())
    frame = rows.reset_index(drop=True).iloc[np.asarray(row_index)[needed]]
    return needed, feature_matrix(frame)


def perturbed_xlog(xlog, delta_scaled, scale):
    """Rows on the twin's log scale after the attack: raw + delta * scale, clipped at 0, then log1p."""
    raw = np.expm1(xlog.astype(np.float64)) + delta_scaled.astype(np.float64) * scale
    return np.log1p(np.clip(raw, 0, None))


def window_delta_norm(xlog, key_id, mu, sigma):
    """‖Δ‖ per window from rows (B, T, F) and their profile keys (B, T)."""
    z = np.abs(xlog - mu[key_id]) / (sigma[key_id] + EPSILON)
    return z.mean(axis=1).mean(axis=1)


def evasion_point(model, wd, device, starts, eps, attack, consts, benign19, mu, sigma, xlog_rows):
    """Per window at one eps: labels, whether the attack evaded the binary head, ‖Δ‖ before and after the attack.
    Benign windows are not attacked. The attack is called as in attacks._curve_point. xlog_rows: row_xlog()."""
    needed, x64 = xlog_rows
    scale = np.asarray(wd.scaler.scale_, dtype=np.float64)
    mutable = np.flatnonzero(consts[0].cpu().numpy() > 0)
    out = {k: [] for k in ("y_label19", "y_label2", "evaded", "dn_clean", "dn_adv", "raw_change")}
    for i, (x, p, y, _) in zip(range(0, len(starts), 512), iterate(wd, starts, 512, device)):
        is_attack = torch.tensor([int(v) not in benign19 for v in y["label19"].tolist()], device=device)
        xa = x
        if eps > 0 and is_attack.any():
            xa = x.clone()
            xa[is_attack] = attack(model, x[is_attack], p[is_attack], y["label19"][is_attack], eps, *consts)
        p2 = _predict_batch(model, xa, p)["label2"].cpu().numpy()
        rows = starts[i:i + len(x)][:, None] + np.arange(wd.T)
        xlog, key = x64[np.searchsorted(needed, rows)], wd.key_id[rows]
        delta = (xa - x).detach().cpu().numpy()
        out["dn_clean"].append(window_delta_norm(xlog, key, mu, sigma))
        out["dn_adv"].append(window_delta_norm(perturbed_xlog(xlog, delta, scale), key, mu, sigma))
        out["raw_change"].append(np.abs(delta * scale).mean(axis=1)[:, mutable].astype(np.float32))   # ESA3
        att = is_attack.cpu().numpy()
        out["evaded"].append((p2.argmax(1) == 0) & att)
        out["y_label19"].append(y["label19"].cpu().numpy().astype(np.int16))
        out["y_label2"].append(y["label2"].cpu().numpy().astype(np.int16))
        if device.type == "mps":
            torch.mps.empty_cache()
    return {k: np.concatenate(v) for k, v in out.items()}


def h5_difference(y2, evaded, dn_clean, dn_adv):
    """d = AUROC(evaded windows after the attack vs benign) - AUROC(the same windows before it vs benign)."""
    benign, ev = y2 == 0, evaded.astype(bool)
    if ev.sum() == 0 or benign.sum() == 0:
        return {"n_evaded": int(ev.sum()), "n_benign": int(benign.sum()), "auroc_adv": float("nan"),
                "auroc_clean": float("nan"), "d": float("nan")}
    lab = np.r_[np.zeros(benign.sum()), np.ones(ev.sum())]
    a_adv = roc_auc_score(lab, np.r_[dn_clean[benign], dn_adv[ev]])
    a_clean = roc_auc_score(lab, np.r_[dn_clean[benign], dn_clean[ev]])
    return {"n_evaded": int(ev.sum()), "n_benign": int(benign.sum()), "auroc_adv": float(a_adv),
            "auroc_clean": float(a_clean), "d": float(a_adv - a_clean)}


def h5_bootstrap(y19, y2, evaded, dn_clean, dn_adv, rng, n_boot):
    """Class-stratified bootstrap of d over the sampled windows (benign and attack windows resampled together)."""
    from .verdicts import stratified_indices
    out = np.empty(n_boot)
    for s in range(0, n_boot, 200):
        for j, idx in enumerate(stratified_indices(y19, rng, min(200, n_boot - s))):
            out[s + j] = h5_difference(y2[idx], evaded[idx], dn_clean[idx], dn_adv[idx])["d"]
    return out


class TwinObjective:
    """H7 (A4): the twin-aware attacker's objective for one batch of attack windows. Loss = attack loss - λ·‖Δ‖
    (‖Δ‖ differentiable, as in window_delta_norm after perturbed_xlog); a start succeeds when the binary head says
    Benign and ‖Δ‖ <= the window's threshold τ."""

    def __init__(self, y19, x0, xlog, mu, sigma, scale, tau, lam):
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=x0.device)
        self.y19, self.x0, self.lam = y19, x0.detach(), float(lam)
        self.raw0, self.mu, self.sigma = torch.expm1(t(xlog)), t(mu), t(sigma)
        self.scale, self.tau = t(scale), t(tau)

    def delta_norm(self, z):
        raw = (self.raw0 + (z - self.x0) * self.scale).clamp(min=0.0)
        return (torch.abs(torch.log1p(raw) - self.mu) / (self.sigma + EPSILON)).mean(dim=(1, 2))

    def __call__(self, model, logits, z):
        dn = self.delta_norm(z)
        ok = _evaded(model, logits) & (dn.detach() <= self.tau)
        return ok, _loss_from_logits(logits, self.y19, "none") - self.lam * dn


def window_hosts(wd, starts):
    return np.asarray(wd.devices)[wd.device_id[np.asarray(starts) + wd.T - 1]]


def device_thresholds(dn_val, hosts_val, q=0.99, min_windows=100):
    """τ per device: the q-quantile of the clean ‖Δ‖ of its benign validation windows; devices with fewer than
    min_windows use the pooled quantile. Returns ({device: τ}, pooled τ, {device: n})."""
    pooled = float(np.quantile(dn_val, q))
    counts = {d: int((hosts_val == d).sum()) for d in np.unique(hosts_val)}
    tau = {d: float(np.quantile(dn_val[hosts_val == d], q)) if n >= min_windows else pooled for d, n in counts.items()}
    return tau, pooled, counts


def twin_aware_point(model, wd, device, starts, eps, consts, benign19, mu, sigma, xlog_rows, tau_win, lam, ea,
                     r=None):
    """H7 at one eps and λ: the twin-aware APGD (ea = {steps, restarts}) on the attack windows of each batch.
    Per window: labels, detector evasion, ‖Δ‖ before and after (float64, as in evasion_point), evasion of the
    twin-gated rule (detector says Benign and ‖Δ‖ <= τ), and the raw change per mutable feature (ESA3).
    r (A11): per-feature budget ratios (tensor); the attack then runs on x / r against the detector seen from there
    (raw_budget.ScaledInput), so each feature moves by at most eps * r. None: the A4 budget."""
    needed, x64 = xlog_rows
    scale = np.asarray(wd.scaler.scale_, dtype=np.float64)
    mask, lower, upper = consts
    if r is not None:
        from .raw_budget import ScaledInput
        att_model, r_np = ScaledInput(model, r).eval(), r.detach().cpu().numpy().astype(np.float64)
    else:
        att_model, r_np = model, None
    mutable = np.flatnonzero(mask.cpu().numpy() > 0)
    out = {k: [] for k in ("y_label19", "y_label2", "det_evaded", "dn_clean", "dn_adv", "evaded", "raw_change")}
    for i, (x, p, y, _) in zip(range(0, len(starts), 512), iterate(wd, starts, 512, device)):
        is_attack = torch.tensor([int(v) not in benign19 for v in y["label19"].tolist()], device=device)
        rows = starts[i:i + len(x)][:, None] + np.arange(wd.T)
        xlog, key, tau = x64[np.searchsorted(needed, rows)], wd.key_id[rows], tau_win[i:i + len(x)]
        xa = x.clone()
        att = is_attack.cpu().numpy()
        if att.any() and r is None:
            obj = TwinObjective(y["label19"][is_attack], x[is_attack], xlog[att], mu[key[att]], sigma[key[att]],
                                scale, tau[att], lam)
            xa[is_attack] = apgd_restarts(model, x[is_attack], p[is_attack], y["label19"][is_attack], eps, ea["steps"],
                                          mask, lower, upper, restarts=ea.get("restarts", 1), objective=obj)
        elif att.any():
            u0 = x[is_attack] / r
            obj = TwinObjective(y["label19"][is_attack], u0, xlog[att], mu[key[att]], sigma[key[att]],
                                scale * r_np, tau[att], lam)
            xa[is_attack] = r * apgd_restarts(att_model, u0, p[is_attack], y["label19"][is_attack], eps, ea["steps"],
                                              mask, lower / r, upper / r, restarts=ea.get("restarts", 1), objective=obj)
        p2 = _predict_batch(model, xa, p)["label2"].cpu().numpy()
        delta = (xa - x).detach().cpu().numpy()
        dn_adv = window_delta_norm(perturbed_xlog(xlog, delta, scale), key, mu, sigma)
        det = (p2.argmax(1) == 0) & att
        out["y_label19"].append(y["label19"].cpu().numpy().astype(np.int16))
        out["y_label2"].append(y["label2"].cpu().numpy().astype(np.int16))
        out["det_evaded"].append(det)
        out["dn_clean"].append(window_delta_norm(xlog, key, mu, sigma))
        out["dn_adv"].append(dn_adv)
        out["evaded"].append(det & (dn_adv <= tau))
        out["raw_change"].append(np.abs(delta * scale).mean(axis=1)[:, mutable].astype(np.float32))
        if device.type == "mps":
            torch.mps.empty_cache()
    return {k: np.concatenate(v) for k, v in out.items()}


def h6_detection(y2, det_clean, det_adv, dn_clean, dn_adv, tau):
    """H6 (A4): detection of the twin-gated rule (detector says Attack, or ‖Δ‖ > τ) on attack windows, clean and
    under attack, and the detector alone; false alarms of the rule on benign windows. det_*: detector says Attack."""
    att, ben = y2 == 1, y2 == 0
    gate_clean, gate_adv = det_clean | (dn_clean > tau), det_adv | (dn_adv > tau)
    rate = lambda a, m: float(a[m].mean()) if m.any() else float("nan")
    res = {"detection_clean": rate(gate_clean, att), "detection_attacked": rate(gate_adv, att),
           "detector_alone_clean": rate(det_clean, att), "detector_alone_attacked": rate(det_adv, att),
           "false_alarm_benign": rate(gate_clean, ben), "n_attack": int(att.sum()), "n_benign": int(ben.sum())}
    res["d"] = res["detection_attacked"] - res["detection_clean"]
    return res


def paired_rate_bootstrap(y19, a, b, mask_fn, rng, n_boot):
    """Bootstrap of mean(a[m]) - mean(b[m]) with m = mask_fn(indices), class-stratified (same windows for a, b)."""
    from .verdicts import stratified_indices
    out = np.empty(n_boot)
    for s in range(0, n_boot, 500):
        for j, idx in enumerate(stratified_indices(y19, rng, min(500, n_boot - s))):
            m = mask_fn(idx)
            out[s + j] = a[idx][m].mean() - b[idx][m].mean()
    return out


def esa3_summary(raw_change, y2, evaded, rows_raw_benign, feature_names):
    """Median and 95th percentile of the raw change per mutable feature over evaded attack windows, with the
    interquartile range of the benign windows' raw values."""
    m = (y2 == 1) & evaded.astype(bool)
    out = {}
    for j, f in enumerate(feature_names):
        q1, q3 = np.percentile(rows_raw_benign[:, j], [25, 75])
        out[f] = {"median": float(np.median(raw_change[m, j])) if m.any() else float("nan"),
                  "p95": float(np.percentile(raw_change[m, j], 95)) if m.any() else float("nan"),
                  "benign_iqr": float(q3 - q1)}
    return out

