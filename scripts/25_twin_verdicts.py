"""Step 25 (paper 2). Verdicts for H5-H7 (PROTOCOL.md A3, A4) and the tables of ESA1, ESA3 and ESA5 (A4, A5).

H5-H7 come from step 23's per-window results (results/twin_evasion/seed<k>/). For each seed the quantity d and a
class-stratified bootstrap of it (same windows for the two quantities compared) are computed; the statistic is the
mean over seeds, its 95% CI the 2.5th-97.5th percentile of the resampled means, and the verdict the four-tier scheme
of §3. H5: a seed with fewer than 100 evaded windows is left out (A3). ESA1 and ESA5 read N1 (results/robustness/),
ESA5 (results/robustness_esa5/) and ESA1 (results/transfer/); ESA6 (A8) reads the stress_* files of step 23
--stress-all. Parts whose results are missing are skipped.

  python scripts/25_twin_verdicts.py --config configs/paper2_h5.yaml
Results: results/verdicts/twin_verdicts.json
"""
import json
from pathlib import Path

import numpy as np

from _common import setup
from trace_iomt.experiment import latest_run_dir, run_name
from trace_iomt.twin_attack import h5_bootstrap, h5_difference, paired_rate_bootstrap
from trace_iomt.utils import load_json, save_json
from trace_iomt.verdicts import tier, weakest

TAG = "[TWIN_VERDICTS]"
MIN_EVADED = 100
MODELS = ("trace_moe", "bilstm_dnn", "transformer", "tfsage_lite")


def add(p):
    p.add_argument("--boot", type=int, default=10_000)
    p.add_argument("--boot-seed", type=int, default=20261127)


def _summary(points, boots, margin):
    d = float(np.mean(points))
    lo, hi = (float(v) for v in np.nanpercentile(np.mean(boots, axis=0), [2.5, 97.5]))
    return {"d": d, "ci": [lo, hi], "per_seed": [float(x) for x in points], "margin": margin,
            "verdict": tier(d, lo, hi, margin)}


def h5(root, seeds, eps_list, rng, n_boot):
    per_eps = {}
    for eps in eps_list:
        pts, bts, left_out = [], [], []
        for s in seeds:
            z = np.load(root / f"seed{s}" / f"eps{eps}.npz")
            r = h5_difference(z["y_label2"], z["evaded"], z["dn_clean"], z["dn_adv"])
            if r["n_evaded"] < MIN_EVADED:
                left_out.append(s)
                continue
            pts.append(r["d"])
            bts.append(h5_bootstrap(z["y_label19"], z["y_label2"], z["evaded"], z["dn_clean"], z["dn_adv"], rng, n_boot))
        per_eps[str(eps)] = {**_summary(pts, bts, -0.05), "left_out_too_few_evasions": left_out}
    return {"per_eps": per_eps, "verdict": weakest(v["verdict"] for v in per_eps.values())}


def h6(root, seeds, eps, rng, n_boot):
    pts, bts, rows = [], [], []
    for s in seeds:
        z, y = np.load(root / f"seed{s}" / "h6.npz"), np.load(root / f"seed{s}" / f"eps{eps}.npz")
        att = z["y_label2"] == 1
        a, b = z["gate_adv"].astype(float), z["gate_clean"].astype(float)
        pts.append(a[att].mean() - b[att].mean())
        bts.append(paired_rate_bootstrap(y["y_label19"], a, b, lambda idx: z["y_label2"][idx] == 1, rng, n_boot))
        rows.append(load_json(root / f"seed{s}" / "h6.json"))
    keys = ("detection_clean", "detection_attacked", "detector_alone_clean", "detector_alone_attacked",
            "false_alarm_benign", "false_alarm_detector", "false_alarm_twin")
    return {**_summary(pts, bts, -0.05), "mean": {k: float(np.mean([r[k] for r in rows])) for k in keys},
            "per_seed_rows": rows}


def h7(root, seeds, eps, rng, n_boot, tag="h7", plain_stem=None):
    pts, bts, best = [], [], []
    for s in seeds:
        j = load_json(root / f"seed{s}" / f"{tag}.json")
        plain = np.load(root / f"seed{s}" / f"{plain_stem or f'eps{eps}'}.npz")
        aware = np.load(root / f"seed{s}" / f"{tag}_lam{j['best_lambda']}.npz")
        att = plain["y_label2"] == 1
        a, b = plain["evaded"].astype(float), aware["evaded"].astype(float)
        pts.append(a[att].mean() - b[att].mean())
        bts.append(paired_rate_bootstrap(plain["y_label19"], a, b, lambda idx: plain["y_label2"][idx] == 1, rng, n_boot))
        best.append({"seed": s, "best_lambda": j["best_lambda"], "asr_plain_vs_detector": j["asr_twin_unaware_vs_detector"],
                     "asr_twin_aware_vs_gated": j["asr_twin_aware_vs_twin_gated"],
                     "asr_per_lambda": {l: v["asr_twin_gated"] for l, v in j["per_lambda"].items()}})
    return {**_summary(pts, bts, 0.0), "per_seed_rows": best}


def esa6(root, seeds, eps, rng, n_boot):
    """A8: the H7 quantity with every feature mutable; exploratory, with its own two-way rule (lower CI end > 0)."""
    if not all((root / f"seed{s}" / "stress.json").exists() for s in seeds):
        return None
    r = h7(root, seeds, eps, rng, n_boot, tag="stress", plain_stem="stress_plain")
    rows = [load_json(root / f"seed{s}" / "stress.json") for s in seeds]
    r["verdict"] = ("H7 direction holds with every feature mutable" if r["ci"][0] > 0
                    else "H7 result depends on the feature constraint")
    r["median_dn_attack"] = {k: float(np.mean([x[k] for x in rows]))
                             for k in ("median_dn_attack_clean", "median_dn_attack_after")}
    return r


def esa6x(root, seeds, a8_mean):
    """A9: best twin-aware ASR against twin-gated alerting over λ in A8's grid and A9's, mean over seeds, and the
    two-way rule (more than 2 points above the A8 mean or not)."""
    if not all((root / f"seed{s}" / "stressx.json").exists() for s in seeds):
        return None
    rows = []
    for s in seeds:
        a8, a9 = (load_json(root / f"seed{s}" / f"{t}.json") for t in ("stress", "stressx"))
        per = {**{l: v["asr_twin_gated"] for l, v in a8["per_lambda"].items()},
               **{l: v["asr_twin_gated"] for l, v in a9["per_lambda"].items()}}
        det = {l: v["asr_detector_only"] for l, v in {**a8["per_lambda"], **a9["per_lambda"]}.items()}
        rows.append({"seed": s, "asr_per_lambda": per, "detector_only_per_lambda": det, "best": max(per.values()),
                     "median_dn_attack_after_a9_best": a9["median_dn_attack_after"]})
    mean = float(np.mean([r["best"] for r in rows]))
    return {"union_best_mean": mean, "a8_mean": a8_mean, "per_seed_rows": rows,
            "verdict": ("success grows with λ (more than 2 points above A8)" if mean - a8_mean > 0.02
                        else "at most 2 points above A8: drop the still-rising caveat")}


def esa7(root, seeds, eps, rng, n_boot):
    """A11: attacks under per-feature budgets in raw benign units. The plain attack's ASR against the A4-budget
    one, twin-gated detection, H5's d, and the H7 quantity (plain vs twin-aware) with its two-way rule."""
    if not all((root / f"seed{s}" / "raw.json").exists() for s in seeds):
        return None
    r = h7(root, seeds, eps, rng, n_boot, tag="raw", plain_stem="raw_plain")
    rows = [load_json(root / f"seed{s}" / "raw_plain.json") for s in seeds]
    std = [load_json(root / f"seed{s}" / f"eps{eps}.json")["asr"] for s in seeds]
    mean = lambda xs: float(np.mean(xs))
    r.update({"asr_raw_plain": mean([x["asr"] for x in rows]), "asr_a4_plain": mean(std),
              "h5_d": mean([x["h5"]["d"] for x in rows]),
              "gated_detection_clean": mean([x["gated"]["detection_clean"] for x in rows]),
              "gated_detection_attacked": mean([x["gated"]["detection_attacked"] for x in rows]),
              "budget_ratio": rows[0]["budget_ratio"],
              "verdict": ("H7 direction holds under raw benign budgets" if r["ci"][0] > 0
                          else "H7 direction not shown under raw benign budgets")})
    r["plain_attack_weaker"] = r["asr_a4_plain"] - r["asr_raw_plain"] > 0.02
    return r


def esa3(root, seeds):
    out = {}
    for part in ("h5_attack", "twin_aware_attack"):
        rows = [load_json(root / f"seed{s}" / "esa3.json") for s in seeds]
        rows = [r for r in rows if part in r]
        if rows:
            out[part] = {"seeds": len(rows), "features": {
                f: {k: float(np.median([r[part][f][k] for r in rows])) for k in ("median", "p95", "benign_iqr")}
                for f in rows[0]["features"]}}
    return out


def _n1(cfg, exp, m, s):
    d = latest_run_dir(cfg, exp, run_name(m, "official", cfg["windows"]["length"], "", s))
    return load_json(d / "metrics.json") if d is not None else None


def esa1(cfg, seeds):
    tdir = Path(cfg["paths"]["results_dir"]) / "transfer"
    if not tdir.exists():
        return None
    out = {"asr": {}, "unattacked_miss": {}}
    for atk in ("apgd", "mifgsm"):
        out["asr"][atk] = {s_: {t: float(np.mean([load_json(tdir / f"seed{k}" / f"{s_}_{atk}.json")["asr"][t]
                                                  for k in seeds])) for t in list(MODELS) + ["rf"]} for s_ in MODELS}
    for m in MODELS:
        mets = [_n1(cfg, "robustness", m, k) for k in seeds]
        out["unattacked_miss"][m] = float(np.mean([1 - x["curves"]["adv_finetuned"]["0.0"]["attack_detection_rate"] for x in mets]))
    mets = [_n1(cfg, "robustness", MODELS[0], k) for k in seeds]
    out["unattacked_miss"]["rf"] = float(np.mean([1 - x["curves"]["adv_finetuned"]["0.0"]["transfer"]["rf"]["attack_detection_rate"]
                                                  for x in mets]))
    return out


def esa5(cfg):
    if not (Path(cfg["paths"]["results_dir"]) / "robustness_esa5").exists():
        return None
    out = {}
    for m in ("trace_moe", "transformer"):
        seeds = [k for k in range(42, 47) if _n1(cfg, "robustness_esa5", m, k) is not None]   # A5: 42-44; A6: 45-46
        out.setdefault(m, {})["seeds"] = seeds
        for name, exp in (("n1_pgd_finetuning", "robustness"), ("esa5_apgd_finetuning", "robustness_esa5")):
            mets = [_n1(cfg, exp, m, k) for k in seeds]
            f = lambda e: float(np.mean([x["curves"]["adv_finetuned"][e]["label19"]["macro_f1"] for x in mets]))
            a = lambda e: float(np.mean([1 - x["curves"]["adv_finetuned"][e]["attack_detection_rate"] for x in mets]))
            out.setdefault(m, {})[name] = {"clean_test_macro_f1": float(np.mean([x["test"]["label19"]["macro_f1"] for x in mets])),
                                          "macro_f1_0.25": f("0.25"), "macro_f1_0.5": f("0.5"),
                                          "asr_0.25": a("0.25"), "asr_0.5": a("0.5")}
    return out


def main():
    args, cfg, log = setup("Twin verdicts", "25_twin_verdicts", add)
    tc, seeds = cfg["twin"], list(cfg["evaluation"]["seeds"])
    root = Path(cfg["paths"]["results_dir"]) / "twin_evasion"
    rng = np.random.default_rng(args.boot_seed)
    res = {"settings": {"seeds": seeds, "boot": args.boot, "boot_seed": args.boot_seed},
           "H5": h5(root, seeds, [float(e) for e in tc["eps"]], rng, args.boot),
           "H6": h6(root, seeds, float(tc["h7_eps"]), rng, args.boot),
           "H7": h7(root, seeds, float(tc["h7_eps"]), rng, args.boot),
           "ESA3": esa3(root, seeds), "ESA1": esa1(cfg, seeds), "ESA5": esa5(cfg),
           "ESA6": esa6(root, seeds, float(tc["h7_eps"]), rng, args.boot)}
    res["ESA7"] = esa7(root, seeds, float(tc["h7_eps"]), rng, args.boot)
    if res["ESA6"]:
        a8 = float(np.mean([r["asr_twin_aware_vs_gated"] for r in res["ESA6"]["per_seed_rows"]]))
        res["ESA6x"] = esa6x(root, seeds, a8)
    out = Path(cfg["paths"]["results_dir"]) / "verdicts"
    out.mkdir(parents=True, exist_ok=True)
    save_json(res, out / "twin_verdicts.json")
    for h in ("H5", "H6", "H7"):
        extra = "" if h == "H5" else f": d = {res[h]['d']:+.4f} [{res[h]['ci'][0]:+.4f}, {res[h]['ci'][1]:+.4f}]"
        log.info(f"{TAG} {h}: {res[h]['verdict']}{extra}")
    if res["ESA6"]:
        e6 = res["ESA6"]
        log.info(f"{TAG} ESA6 (all features mutable): {e6['verdict']}: d = {e6['d']:+.4f} [{e6['ci'][0]:+.4f}, "
                 f"{e6['ci'][1]:+.4f}]")
    if res.get("ESA7"):
        e7 = res["ESA7"]
        log.info(f"{TAG} ESA7 (raw budgets): plain ASR {e7['asr_raw_plain']:.4f} vs A4 {e7['asr_a4_plain']:.4f}; "
                 f"{e7['verdict']}: d = {e7['d']:+.4f} [{e7['ci'][0]:+.4f}, {e7['ci'][1]:+.4f}]")
    if res.get("ESA6x"):
        x = res["ESA6x"]
        log.info(f"{TAG} ESA6x (A9): best twin-aware ASR over λ 0.1-1000 {x['union_best_mean']:.4f} vs A8 "
                 f"{x['a8_mean']:.4f}: {x['verdict']}")
    for e, v in res["H5"]["per_eps"].items():
        log.info(f"{TAG} H5 eps={e}: d = {v['d']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}] {v['verdict']}")


if __name__ == "__main__":
    main()
