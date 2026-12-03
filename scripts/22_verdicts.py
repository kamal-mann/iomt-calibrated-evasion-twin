"""Step 22 (paper 2). Verdicts for H1-H4 and H8, and ESA4, by the rules frozen in 2ndPaper/PROTOCOL.md §3.

Reads N1 (results/robustness/: fine-tuned curves and clean test predictions), the trained models' clean test
predictions (results/main/), and N5 (results/routing/). Bootstraps: 10,000 resamples of the windows within each class,
drawn jointly for the models compared and per seed; the statistic is the mean over seeds of the per-seed values, and
its 95% CI is the 2.5th-97.5th percentile of the resampled means.

Checks before any verdict: the same windows (labels) for every model and eps within a seed, the same clean test
windows before and after fine-tuning, and macro-F1 recomputed from the saved predictions against the stored metrics.

  python scripts/22_verdicts.py --config configs/paper2_n5.yaml
Results: results/verdicts/verdicts.json and summary.md
"""
from pathlib import Path

import numpy as np

from _common import setup
from trace_iomt.experiment import latest_run_dir, run_name
from trace_iomt.utils import load_json, save_json
from trace_iomt.verdicts import (auc_robustness, batch_confusion, confusion, h4_tests, h4_verdict, h8_verdict,
                                 macro_f1, paired_cm_bootstrap, stratified_indices, tier, weakest)

TAG = "[VERDICTS]"
MODELS = ("trace_moe", "bilstm_dnn", "transformer", "tfsage_lite")
BASELINES = MODELS[1:]
K = 19


def add(p):
    p.add_argument("--boot", type=int, default=10_000)
    p.add_argument("--boot-seed", type=int, default=20261125)
    p.add_argument("--chunk", type=int, default=250, help="resamples per batch (memory)")


def _run(cfg, experiment, model, seed):
    d = latest_run_dir(cfg, experiment, run_name(model, "official", cfg["windows"]["length"], "", seed))
    if d is None:
        raise SystemExit(f"{TAG} Missing results/{experiment}/ run for {model} seed {seed}: the verdicts need every "
                         f"model and seed. Fix: finish step 06 (N1) for it first.")
    return d


def load_seed(cfg, seed, eps, checks):
    """Fine-tuned curve predictions of every model on this seed's windows, with consistency checks."""
    y, preds, metrics = None, {}, {}
    for m in MODELS:
        d = _run(cfg, "robustness", m, seed)
        z, met = np.load(d / "curves.npz"), load_json(d / "metrics.json")
        metrics[m] = met
        preds[m] = []
        for e in eps:
            ye = z[f"adv_finetuned_{e}_y_label19"].astype(np.int64)
            if y is None:
                y = ye
            if not np.array_equal(ye, y):
                raise SystemExit(f"{TAG} {m} seed {seed} eps {e} was evaluated on different windows than "
                                 f"{MODELS[0]}: the paired comparisons are invalid. Fix: rerun step 06 for it.")
            pr = z[f"adv_finetuned_{e}_p_label19"].astype(np.float32).argmax(1)
            preds[m].append(pr)
            stored = met["curves"]["adv_finetuned"][e]["label19"]["macro_f1"]
            checks.append(abs(macro_f1(confusion(ye, pr, K)) - stored))
    return y, {m: np.stack(v) for m, v in preds.items()}, metrics


def curve_boot(y, preds, rng, n_boot, chunk):
    """{model: (n_boot, n_eps)} macro-F1 on jointly resampled windows."""
    out = {m: np.empty((n_boot, p.shape[0])) for m, p in preds.items()}
    for s in range(0, n_boot, chunk):
        idx = stratified_indices(y, rng, min(chunk, n_boot - s))
        for m, p in preds.items():
            for j in range(p.shape[0]):
                out[m][s:s + len(idx), j] = macro_f1(batch_confusion(y[idx], p[j][idx], K))
    return out


def ci(boot):
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(lo), float(hi)


def h2_h3(points, boots, eps_f):
    """points/boots: {model: list over seeds of (n_eps,) / (n_boot, n_eps)}."""
    res = {}
    for name, stat, margin in (("H2", lambda f: auc_robustness(eps_f, f), 0.02), ("H3", lambda f: f[..., -1], 0.03)):
        per = {}
        for b in BASELINES:
            d = float(np.mean([stat(points["trace_moe"][s]) - stat(points[b][s]) for s in range(len(points[b]))]))
            boot = np.mean([stat(boots["trace_moe"][s]) - stat(boots[b][s]) for s in range(len(boots[b]))], axis=0)
            lo, hi = ci(boot)
            per[b] = {"d": d, "ci": [lo, hi], "verdict": tier(d, lo, hi, margin)}
        res[name] = {"margin": margin, "per_baseline": per, "verdict": weakest(v["verdict"] for v in per.values())}
    return res


def h1(cfg, seeds, rng, n_boot):
    per = {}
    for m in MODELS:
        d_seeds, boots, before_f1 = [], [], []
        for seed in seeds:
            zb = np.load(_run(cfg, "main", m, seed) / "predictions.npz")
            za = np.load(_run(cfg, "robustness", m, seed) / "predictions.npz")
            y = zb["y_true_label19"].astype(np.int64)
            if not np.array_equal(y, za["y_true_label19"]):
                raise SystemExit(f"{TAG} {m} seed {seed}: the clean test windows differ before and after fine-tuning, "
                                 f"so H1 can't be paired. Fix: check that steps 04 and 06 used the same data and seed.")
            pb, pa = zb["y_pred_label19"].astype(np.int64), za["y_pred_label19"].astype(np.int64)
            f_b, f_a = macro_f1(confusion(y, pb, K)), macro_f1(confusion(y, pa, K))
            before_f1.append(f_b)
            d_seeds.append(f_a - f_b)
            cb, ca = paired_cm_bootstrap(y, pb, pa, K, rng, n_boot)
            boots.append(macro_f1(ca) - macro_f1(cb))
        d = float(np.mean(d_seeds))
        lo, hi = ci(np.mean(boots, axis=0))
        per[m] = {"d_after_minus_before": d, "ci": [lo, hi], "before_macro_f1": float(np.mean(before_f1)),
                  "per_seed": [float(x) for x in d_seeds], "verdict": tier(d, lo, hi, -0.01)}
    return {"margin": -0.01, "per_model": per, "verdict": weakest(v["verdict"] for v in per.values())}


def h4(metrics_by_seed):
    def per_class(m):
        rows = [ms[m]["curves"]["adv_finetuned"]["0.25"]["asr_per_class"] for ms in metrics_by_seed]
        classes = sorted(rows[0])
        return classes, np.array([[r[c] for c in classes] for r in rows]).mean(axis=0)
    classes, trace = per_class("trace_moe")
    base = {b: per_class(b)[1] for b in BASELINES}
    tests = h4_tests(trace, base)
    return {"classes": classes, "asr_trace_moe": trace.tolist(), "asr": {b: v.tolist() for b, v in base.items()},
            "holm_p_and_mean_diff": tests, "verdict": h4_verdict(tests)}


def _asr(met, e="0.25"):
    return 1 - met["curves"]["adv_finetuned"][e]["attack_detection_rate"]


def h8_esa4(cfg, seeds, metrics_by_seed):
    root = Path(cfg["paths"]["results_dir"]) / "routing"
    variant = cfg["robustness"]["routing"]["dense_variant"]
    rows, esa4 = [], []
    for seed, ms in zip(seeds, metrics_by_seed):
        dense = load_json(root / f"h8_{variant}_seed{seed}" / "metrics.json")["asr"]
        rows.append((_asr(ms["trace_moe"]), min(_asr(ms[b]) for b in BASELINES), dense))
        esa4.append(load_json(root / f"esa4_trace_moe_seed{seed}" / "summary.json"))
    res = h8_verdict(rows)
    res["asr_rows"] = [{"seed": s, "trace_moe": t, "best_baseline": b, "dense_expert": d}
                       for s, (t, b, d) in zip(seeds, rows)]
    return res, esa4


def descriptive(cfg, seeds, metrics_by_seed, eps):
    """Mean and SD over seeds: 19-class macro-F1 and ASR per curve and eps; clean test macro-F1 before/after."""
    out = {}
    for m in MODELS:
        row = {}
        for curve in ("clean", "adv_finetuned"):
            for e in eps:
                f1 = [ms[m]["curves"][curve][e]["label19"]["macro_f1"] for ms in metrics_by_seed]
                asr = [1 - ms[m]["curves"][curve][e]["attack_detection_rate"] for ms in metrics_by_seed]
                row[f"{curve}_{e}"] = {"macro_f1": [float(np.mean(f1)), float(np.std(f1))],
                                       "asr": [float(np.mean(asr)), float(np.std(asr))]}
        after = [ms[m]["test"]["label19"]["macro_f1"] for ms in metrics_by_seed]
        before = [load_json(_run(cfg, "main", m, s) / "metrics.json")["test"]["label19"]["macro_f1"] for s in seeds]
        row["test_macro_f1"] = {"before": float(np.mean(before)), "after": float(np.mean(after))}
        out[m] = row
    return out


def summary_md(res, eps):
    pct = lambda x: f"{100 * x:.2f}"
    lines = ["# Paper 2: verdicts for H1-H4 and H8 (PROTOCOL.md §3)", "",
             f"Seeds {res['settings']['seeds']}; bootstrap {res['settings']['boot']} resamples (seed "
             f"{res['settings']['boot_seed']}); macro-F1 recomputation check: max |diff| "
             f"{res['checks']['max_abs_diff_macro_f1']:.2e}.", "", "| Hypothesis | Verdict | Detail |", "|---|---|---|"]
    h1 = res["H1"]["per_model"]
    lines.append(f"| H1 adv-FT clean cost ≤ 1 pt | {res['H1']['verdict']} | " + "; ".join(
        f"{m} {pct(v['d_after_minus_before'])} pt [{pct(v['ci'][0])}, {pct(v['ci'][1])}]" for m, v in h1.items()) + " |")
    for h, label in (("H2", "AUC-robustness > +0.02"), ("H3", "worst-case macro-F1 > +0.03")):
        lines.append(f"| {h} {label} | {res[h]['verdict']} | " + "; ".join(
            f"vs {b} {v['d']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]" for b, v in res[h]["per_baseline"].items())
                     + " |")
    lines.append(f"| H4 lower ASR at ε = 0.25 | {res['H4']['verdict']} | " + "; ".join(
        f"vs {b} Holm p {p:.3g}, mean diff {pct(d)} pt" for b, (p, d) in res["H4"]["holm_p_and_mean_diff"].items())
                 + " |")
    h8 = res["H8"]
    lines.append(f"| H8 dense expert closes ≥ 50% of the gap | {h8['verdict']} | gap ≤ 0 on {h8['n_gap_le_0']}/5 "
                 f"seeds; closed ≥ 0.5 on {h8['n_closed_ge_half']}/5 |")
    lines += ["", "## Fine-tuned models: 19-class macro-F1 (%) and ASR (%) under APGD 200×10, mean over seeds", "",
              "| Model | " + " | ".join(f"F1 ε={e}" for e in eps) + " | ASR ε=0.25 | ASR ε=0.5 |",
              "|---" * (len(eps) + 3) + "|"]
    for m, row in res["descriptive"].items():
        lines.append(f"| {m} | " + " | ".join(pct(row[f'adv_finetuned_{e}']['macro_f1'][0]) for e in eps)
                     + f" | {pct(row['adv_finetuned_0.25']['asr'][0])} | {pct(row['adv_finetuned_0.5']['asr'][0])} |")
    lines += ["", "## ESA4: share of attack windows whose top expert changed under attack (TRACE-MoE, ε = 0.25)", "",
              "| Seed | Evaded | Not evaded | Agreement with N1 |", "|---|---|---|---|"]
    lines += [f"| {e['seed']} | {e['flip_rate_evaded']:.3f} | {e['flip_rate_not_evaded']:.3f} | "
              f"{e['agreement_with_n1']:.4f} |" for e in res["ESA4"]]
    return "\n".join(lines) + "\n"


def main():
    args, cfg, log = setup("Verdicts", "22_verdicts", add)
    seeds = list(cfg["evaluation"]["seeds"])
    eps = ["0.0"] + [str(e) for e in cfg["robustness"]["epsilons"]]
    eps_f = [float(e) for e in eps]
    rng = np.random.default_rng(args.boot_seed)
    checks, metrics_by_seed = [], []
    points, boots = {m: [] for m in MODELS}, {m: [] for m in MODELS}
    for seed in seeds:
        y, preds, mets = load_seed(cfg, seed, eps, checks)
        metrics_by_seed.append(mets)
        b = curve_boot(y, preds, rng, args.boot, args.chunk)
        for m in MODELS:
            points[m].append(np.array([macro_f1(confusion(y, p, K)) for p in preds[m]]))
            boots[m].append(b[m])
        log.info(f"{TAG} seed {seed}: {len(y):,} windows, curve bootstrap done")
    max_diff = float(max(checks))
    (log.info if max_diff < 1e-3 else log.warning)(
        f"{TAG} macro-F1 recomputed from saved predictions vs stored metrics: max |diff| {max_diff:.2e}"
        + ("" if max_diff < 1e-3 else " (above 1e-3: float16 ties in saved probabilities; check before trusting)"))
    h8, esa4 = h8_esa4(cfg, seeds, metrics_by_seed)
    res = {"settings": {"seeds": seeds, "eps": eps, "boot": args.boot, "boot_seed": args.boot_seed,
                        "eval_attack": cfg["robustness"]["eval_attack"]},
           "checks": {"max_abs_diff_macro_f1": max_diff},
           "H1": h1(cfg, seeds, rng, args.boot), **h2_h3(points, boots, eps_f), "H4": h4(metrics_by_seed),
           "H8": h8, "ESA4": esa4, "descriptive": descriptive(cfg, seeds, metrics_by_seed, eps)}
    out = Path(cfg["paths"]["results_dir"]) / "verdicts"
    out.mkdir(parents=True, exist_ok=True)
    save_json(res, out / "verdicts.json")
    (out / "summary.md").write_text(summary_md(res, eps))
    for h in ("H1", "H2", "H3", "H4", "H8"):
        log.info(f"{TAG} {h}: {res[h]['verdict']}")


if __name__ == "__main__":
    main()
