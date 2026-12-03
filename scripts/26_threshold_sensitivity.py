"""Step 26 (paper 2, review response; exploratory). How much do the twin-gated results (H6) depend on the threshold
rule? The frozen rule (A4) gives a device its own τ only from at least 100 benign validation windows, which only one
device has; the other devices use the pooled τ.

Per seed: the clean ‖Δ‖ of the benign validation windows (recomputed as in step 23, checked against the saved τ),
then the saved H6 per-window results (h6.npz, eps<h7_eps>.npz) re-scored under every rule of twin.threshold_rules
(minimum benign validation windows for an own τ; null: pooled τ for every device), and a bootstrap of the benign
validation windows under the frozen rule. H7 is not re-scored: its attack optimised against the frozen τ.

  python scripts/26_threshold_sensitivity.py --config configs/paper2_h5.yaml
Results: results/twin_evasion/seed<k>/threshold_sensitivity.json, results/verdicts/threshold_sensitivity.json
"""
from pathlib import Path

import numpy as np

from _common import setup
from trace_iomt.threshold_sensitivity import benign_val_deviation, bootstrap_rates, gated_rates, rule_tau
from trace_iomt.twin_setup import SeedData
from trace_iomt.utils import load_json, save_json

TAG = "[THRESHOLD_SENS]"
KEYS = ("detection_clean", "detection_attacked", "false_alarm_benign", "false_alarm_twin", "d")


def add(p):
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--boot", type=int, default=1000)


def _rule_name(m):
    return "pooled" if m is None else f"min{m}"


def run_seed(seed, cfg, args, log):
    tc = cfg["twin"]
    out = Path(cfg["paths"]["results_dir"]) / "twin_evasion" / f"seed{seed}"
    path = out / "threshold_sensitivity.json"
    if path.exists():
        log.info(f"{TAG} seed {seed}: already done")
        return load_json(path)
    h6 = np.load(out / "h6.npz")
    z = np.load(out / f"eps{float(tc['h7_eps'])}.npz")
    hosts, y2 = h6["hosts"], h6["y_label2"]
    data = SeedData(cfg, seed, log)
    dn_val, hosts_val = benign_val_deviation(data.wd, data.profiles, data.rows, data.twinned)
    q, frozen = tc["h6_quantile"], tc["h6_min_val_windows"]
    tau_frozen, _ = rule_tau(dn_val, hosts_val, hosts, q, frozen)
    if not np.allclose(tau_frozen, h6["tau"], rtol=1e-9, atol=1e-12):
        raise SystemExit(f"{TAG} seed {seed}: τ recomputed under the frozen rule differs from the τ saved by step 23 "
                         f"(max difference {np.max(np.abs(tau_frozen - h6['tau'])):.3g}): the re-scored results would "
                         f"not be comparable. Fix: run step 26 with the same config and data as step 23.")
    args_rates = (y2, h6["det_clean"], h6["det_adv"], z["dn_clean"], z["dn_adv"])
    rules = {}
    for m in tc["threshold_rules"]:
        tau, n_own = rule_tau(dn_val, hosts_val, hosts, q, m)
        r = gated_rates(*args_rates, tau, hosts)
        rules[_rule_name(m)] = {"min_windows": m, "devices_with_own_tau": n_own, **r}
        log.info(f"{TAG} seed {seed} {_rule_name(m)}: {n_own} devices with own τ; twin false alarms "
                 f"{r['false_alarm_twin']:.4f}; detection clean {r['detection_clean']:.4f}, under attack "
                 f"{r['detection_attacked']:.4f}")
    boot = bootstrap_rates(dn_val, hosts_val, hosts, *args_rates, q, frozen, np.random.default_rng(seed * 1000 + 90),
                           args.boot)
    counts = {str(d): int((hosts_val == d).sum()) for d in np.unique(hosts_val)}
    res = {"seed": seed, "quantile": q, "frozen_min_windows": frozen, "n_val_windows": counts, "rules": rules,
           "bootstrap_frozen_rule": {"n_boot": args.boot, **boot}}
    save_json(res, path)
    log.info(f"{TAG} seed {seed} bootstrap (frozen rule): twin false alarms {boot['false_alarm_twin']}, "
             f"detection under attack {boot['detection_attacked']}")
    return res


def summarise(rows, cfg, log):
    rules = list(rows[0]["rules"])
    summary = {"seeds": [r["seed"] for r in rows], "rules": {
        n: {"devices_with_own_tau": [r["rules"][n]["devices_with_own_tau"] for r in rows],
            **{k: float(np.mean([r["rules"][n][k] for r in rows])) for k in KEYS}} for n in rules},
        "bootstrap_frozen_rule": {k: [float(np.mean([r["bootstrap_frozen_rule"][k][i] for r in rows])) for i in range(3)]
                                  for k in ("false_alarm_twin", "detection_attacked")}}
    out = Path(cfg["paths"]["results_dir"]) / "verdicts"
    out.mkdir(parents=True, exist_ok=True)
    save_json(summary, out / "threshold_sensitivity.json")
    for n, v in summary["rules"].items():
        log.info(f"{TAG} mean over seeds, {n}: twin false alarms {v['false_alarm_twin']:.4f}, detection under attack "
                 f"{v['detection_attacked']:.4f}, d {v['d']:+.4f}")


def main():
    args, cfg, log = setup("Threshold sensitivity", "26_threshold_sensitivity", add)
    rows = [run_seed(s, cfg, args, log) for s in args.seeds or cfg["evaluation"]["seeds"]]
    summarise(rows, cfg, log)


if __name__ == "__main__":
    main()
