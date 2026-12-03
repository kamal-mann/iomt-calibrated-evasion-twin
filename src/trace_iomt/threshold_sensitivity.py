"""How much the twin-gated results depend on the threshold rule (paper 2, review response; exploratory).

The frozen rule (A4) gives a device its own τ, the 99th percentile of the clean ‖Δ‖ of its benign validation windows,
only when it has at least 100 of them; other devices use the pooled τ. Here the H6 quantities are re-scored, from the
saved per-window results, under other minimum counts (more devices get their own τ, estimated from fewer windows)
and under a bootstrap of the benign validation windows (how stable each τ is). Only H6 can be re-scored: the
twin-aware attack of H7 optimised against the frozen τ.
"""
import numpy as np

from .twin_attack import device_thresholds, h6_detection, profile_arrays, row_xlog, window_delta_norm, window_hosts


def benign_val_deviation(wd, profiles, rows, twinned):
    """Clean ‖Δ‖ and host of every benign validation window on a twinned device, as step 23 computes them."""
    st = wd.starts["val"]
    st = st[np.isin(window_hosts(wd, st), list(twinned)) & (wd.y["label2"][st + wd.T - 1] == 0)]
    needed, x64 = row_xlog(rows, wd.row_index, st, wd.T)
    mu, sigma = profile_arrays(wd, profiles)
    r = st[:, None] + np.arange(wd.T)
    return window_delta_norm(x64[np.searchsorted(needed, r)], wd.key_id[r], mu, sigma), window_hosts(wd, st)


def rule_tau(dn_val, hosts_val, hosts_test, q, min_windows):
    """τ per test window under a rule (quantile q, own τ from min_windows benign validation windows), and how many
    devices got their own τ. min_windows=None: the pooled τ for every device."""
    tau, pooled, counts = device_thresholds(dn_val, hosts_val, q, min_windows if min_windows is not None else np.inf)
    n_own = sum(n >= min_windows for n in counts.values()) if min_windows is not None else 0
    return np.array([tau.get(h, pooled) for h in hosts_test]), n_own


def gated_rates(y2, det_clean, det_adv, dn_clean, dn_adv, tau, hosts):
    """H6 quantities for one τ per window, plus the twin's own false-alarm rate, overall and per host."""
    res = h6_detection(y2, det_clean, det_adv, dn_clean, dn_adv, tau)
    ben = y2 == 0
    twin = dn_clean > tau
    res["false_alarm_twin"] = float(twin[ben].mean()) if ben.any() else float("nan")
    res["false_alarm_twin_per_host"] = {str(h): float(twin[ben & (hosts == h)].mean())
                                        for h in np.unique(hosts[ben])}
    return res


def bootstrap_rates(dn_val, hosts_val, hosts_test, y2, det_clean, det_adv, dn_clean, dn_adv, q, min_windows, rng,
                    n_boot):
    """Resample each device's benign validation windows with replacement, recompute τ under the rule and re-score.
    Returns the 2.5th, 50th and 97.5th percentiles of the twin's false-alarm rate, of twin-gated detection under
    attack, and of each device's τ."""
    devs = np.unique(hosts_val)
    idx = {d: np.flatnonzero(hosts_val == d) for d in devs}
    fa, det, taus = np.empty(n_boot), np.empty(n_boot), {str(d): np.empty(n_boot) for d in devs}
    for b in range(n_boot):
        pick = np.concatenate([rng.choice(idx[d], size=len(idx[d]), replace=True) for d in devs])
        tau_test, _ = rule_tau(dn_val[pick], hosts_val[pick], hosts_test, q, min_windows)
        r = gated_rates(y2, det_clean, det_adv, dn_clean, dn_adv, tau_test, hosts_test)
        fa[b], det[b] = r["false_alarm_twin"], r["detection_attacked"]
        tau_dev, pooled, _ = device_thresholds(dn_val[pick], hosts_val[pick], q,
                                               min_windows if min_windows is not None else np.inf)
        for d in devs:
            taus[str(d)][b] = tau_dev.get(d, pooled)
    pct = lambda a: [float(v) for v in np.percentile(a, [2.5, 50, 97.5])]
    return {"false_alarm_twin": pct(fa), "detection_attacked": pct(det), "tau": {d: pct(v) for d, v in taus.items()}}
