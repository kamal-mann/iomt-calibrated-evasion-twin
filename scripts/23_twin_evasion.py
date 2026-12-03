"""Step 23 (paper 2, H5-H7 and ESA3; PROTOCOL.md §5, A3 and A4). Does evasion that fools the detector still show in
the twin's deviation, does twin-gated alerting keep detection, and what does an attacker who also targets the twin
achieve?

Per seed: the per-device rows and twin (fitted from benign training rows), the per-device detector, a class-balanced
sample of test windows on twinned hosts, and for each eps in twin.eps the evaluation attack on the detector. For
every window: whether it evaded the detector, and the twin's ‖Δ‖ before and after the attack. H5's quantity d =
AUROC(evaded windows after the attack vs benign) - AUROC(the same windows before it vs benign), with a
class-stratified bootstrap CI. Gate (twin.gate_seed): pass if d >= twin.gate_margin at eps = twin.gate_eps.

Checks before the attack: the per-device features are in the twin's order, the detector reproduces its stored
clean test macro-F1 on the rebuilt windows (same data, scaler and windows), and the clean ‖Δ‖ recomputed from raw
features equals the twin's own window deviation.

  python scripts/23_twin_evasion.py --config configs/paper2_h5.yaml --set train.device=mps --seeds 42
H6 (A4): per-device thresholds τ from benign validation windows; detection of "detector says Attack or ‖Δ‖ > τ",
clean and under the H5 attack at twin.h7_eps. H7 (A4): the twin-aware attack for every λ in twin.h7_lambdas; the
λ with the highest ASR against that rule is compared with the H5 attack's ASR against the detector alone.

A11 (ESA7): --raw-budget runs the plain and the twin-aware attack (twin.raw_lambdas) with per-feature budgets in raw
benign units (raw_budget.py), into raw_plain.*, raw_lam<l>.* and raw.json; nothing else is touched.
A8 (ESA6): --stress-all runs the plain and the twin-aware attack (twin.stress_lambdas) with every feature mutable,
into stress_plain.*, stress_lam<l>.* and stress.json; nothing else is touched. A9: --stress-all --stress-explore
100 1000 runs only those λ, into stressx_lam<l>.* and stressx.json.

Results: results/twin_evasion/seed<k>/eps<e>.npz and .json (H5, per eps; a re-run skips finished parts), check.json,
         gate.json (gate seed), thresholds.json, h6.json, h7_lam<l>.npz and .json, h7.json, esa3.json.
"""
import time
from pathlib import Path

import numpy as np
import torch

from _common import setup
from trace_iomt.attacks import _benign19, _predict_batch, constraint_tensors, make_eval_attack
from trace_iomt.pcapfeat import FEATURES
from trace_iomt.raw_budget import benign_raw_iqr, budget_ratio, raw_budget_apgd
from trace_iomt.train import evaluate, iterate
from trace_iomt.twin_attack import (device_thresholds, esa3_summary, evasion_point, h5_bootstrap, h5_difference,
                                    h6_detection, paired_rate_bootstrap, profile_arrays, row_xlog, twin_aware_point,
                                    twinned_test_starts, window_delta_norm, window_hosts)
from trace_iomt.verdicts import tier
from trace_iomt.twin_setup import SeedData, load_detector
from trace_iomt.utils import load_json, resolve_device, save_json

TAG = "[H5_TWIN]"
NF = len(FEATURES)
MIN_EVADED = 100          # A3: fewer evaded windows -> "too few evasions"


def add(p):
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--boot", type=int, default=10_000)
    p.add_argument("--h5-only", action="store_true", help="stop after H5 (the A3 gate run)")
    p.add_argument("--redo-h6", action="store_true", help="recompute H6 even if h6.json exists (H5 and H7 are reused)")
    p.add_argument("--h7-explore", nargs="+", type=float, default=None,
                   help="A7: run only the twin-aware attack for these λ, into h7x_* files (frozen H7 untouched)")
    p.add_argument("--stress-all", action="store_true",
                   help="A8 (ESA6): plain and twin-aware attacks with every feature mutable, into stress_* files")
    p.add_argument("--raw-budget", action="store_true",
                   help="A11 (ESA7): plain and twin-aware attacks with per-feature budgets in raw benign units, "
                        "into raw_* files")
    p.add_argument("--stress-explore", nargs="+", type=float, default=None,
                   help="A9: with --stress-all, run only the twin-aware attack for these λ, into stressx_* files "
                        "(A8 results untouched; the A8 plain attack is reused)")


def _checks(model, wd, cfg, device, run_dir, log):
    """Feature order and the detector's clean test macro-F1 on the rebuilt windows; exits on a mismatch."""
    if list(wd.features) != list(FEATURES):
        raise SystemExit(f"{TAG} The per-device windows have features {list(wd.features)[:5]}..., not the twin's "
                         f"{FEATURES[:5]}...: ‖Δ‖ would be computed on the wrong columns. Fix: check data.drop_features "
                         f"is empty for the twin experiments.")
    t0 = time.time()
    f1 = evaluate(model, wd, "test", device, cfg)[0]["label19"]["macro_f1"]
    stored = load_json(run_dir / "metrics.json")["test"]["label19"]["macro_f1"]
    log.info(f"{TAG} detector clean test macro-F1 {f1:.4f} vs stored {stored:.4f} ({time.time() - t0:.0f} s)")
    if abs(f1 - stored) > 1e-3:
        raise SystemExit(f"{TAG} The detector scores {f1:.4f} on the rebuilt per-device test windows but {stored:.4f} "
                         f"when it was trained: the data, scaler or windows differ from its training run. Fix: use the "
                         f"same per-device extraction and windows settings as that run (its config.json).")
    return {"test_macro_f1": f1, "stored_test_macro_f1": stored}


def _reference_delta(wd, starts):
    rows = starts[:, None] + np.arange(wd.T)
    return wd.ctx[rows][..., :NF].mean(axis=1).mean(axis=1)


def run_eps(seed, i, eps, model, data, starts, device, cfg, args, out, log):
    rc = cfg["robustness"]
    path = out / f"eps{eps}.json"
    if path.exists():
        log.info(f"{TAG} seed {seed} eps={eps}: already done")
        return load_json(path)
    mu, sigma = profile_arrays(data.wd, data.profiles)
    consts = constraint_tensors(data.wd, rc["mutable_features"], device)
    t0 = time.time()
    torch.manual_seed(seed * 100 + i + 1)
    r = evasion_point(model, data.wd, device, starts, eps, make_eval_attack(rc), consts, _benign19(data.wd), mu, sigma,
                      row_xlog(data.rows, data.wd.row_index, starts, data.wd.T))
    ref = _reference_delta(data.wd, starts)
    rel = float(np.max(np.abs(r["dn_clean"] - ref) / np.maximum(1.0, np.abs(ref))))
    if rel > 1e-4:
        raise SystemExit(f"{TAG} The clean ‖Δ‖ recomputed from raw features differs from the twin's own window "
                         f"deviation (max relative difference {rel:.2e}): the attacked ‖Δ‖ would not be comparable. "
                         f"Fix: check that wd.xlog and the profiles come from the same fit.")
    res = h5_difference(r["y_label2"], r["evaded"], r["dn_clean"], r["dn_adv"])
    boot = h5_bootstrap(r["y_label19"], r["y_label2"], r["evaded"], r["dn_clean"], r["dn_adv"],
                        np.random.default_rng(seed * 1000 + i), args.boot)
    att = r["y_label2"] == 1
    res.update({"seed": seed, "eps": eps, "n_windows": int(len(starts)), "asr": float(r["evaded"][att].mean()),
                "ci": [float(x) for x in np.nanpercentile(boot, [2.5, 97.5])], "delta_check_rel": rel,
                "too_few_evasions": res["n_evaded"] < MIN_EVADED, "minutes": round((time.time() - t0) / 60, 1)})
    np.savez_compressed(out / f"eps{eps}.npz", **r)
    save_json(res, path)                                          # written last: marks the eps done
    log.info(f"{TAG} seed {seed} eps={eps}: evaded {res['n_evaded']} of {int(att.sum())} attack windows "
             f"(ASR {res['asr']:.4f}); AUROC of ‖Δ‖ vs benign: after attack {res['auroc_adv']:.4f}, before "
             f"{res['auroc_clean']:.4f}; d = {res['d']:+.4f} [{res['ci'][0]:+.4f}, {res['ci'][1]:+.4f}] "
             f"({res['minutes']} min)")
    return res


def _window_thresholds(data, starts, cfg, out, log):
    """τ per test window (A4): from the clean ‖Δ‖ of benign validation windows on each twinned device."""
    wd, tc = data.wd, cfg["twin"]
    st = wd.starts["val"]
    st = st[np.isin(window_hosts(wd, st), list(data.twinned)) & (wd.y["label2"][st + wd.T - 1] == 0)]
    needed, x64 = row_xlog(data.rows, wd.row_index, st, wd.T)
    mu, sigma = profile_arrays(wd, data.profiles)
    rows = st[:, None] + np.arange(wd.T)
    dn_val = window_delta_norm(x64[np.searchsorted(needed, rows)], wd.key_id[rows], mu, sigma)
    tau, pooled, counts = device_thresholds(dn_val, window_hosts(wd, st), tc["h6_quantile"], tc["h6_min_val_windows"])
    hosts = window_hosts(wd, starts)
    save_json({"quantile": tc["h6_quantile"], "pooled": pooled, "tau": tau, "n_val_windows": counts}, out / "thresholds.json")
    log.info(f"{TAG} thresholds from {len(st):,} benign validation windows: pooled τ {pooled:.3f}, "
             f"{sum(n >= tc['h6_min_val_windows'] for n in counts.values())} devices with their own τ")
    return np.array([tau.get(h, pooled) for h in hosts])


def _detector_clean(model, wd, starts, device):
    out = []
    for x, p, _, _ in iterate(wd, starts, 1024, device):
        out.append(_predict_batch(model, x, p)["label2"].cpu().numpy().argmax(1) == 1)
    return np.concatenate(out)


def run_h6(seed, model, data, starts, tau_win, device, cfg, args, out, log):
    path, eps = out / "h6.json", float(cfg["twin"]["h7_eps"])
    if path.exists() and not args.redo_h6:
        return load_json(path)
    z = np.load(out / f"eps{eps}.npz")
    y2, att = z["y_label2"], z["y_label2"] == 1
    det_clean = _detector_clean(model, data.wd, starts, device)
    det_adv = det_clean.copy()
    det_adv[att] = ~z["evaded"][att]
    res = h6_detection(y2, det_clean, det_adv, z["dn_clean"], z["dn_adv"], tau_win)
    gate_clean, gate_adv = det_clean | (z["dn_clean"] > tau_win), det_adv | (z["dn_adv"] > tau_win)
    boot = paired_rate_bootstrap(z["y_label19"], gate_adv.astype(float), gate_clean.astype(float),
                                 lambda idx: y2[idx] == 1, np.random.default_rng(seed * 1000 + 60), args.boot)
    lo, hi = (float(v) for v in np.percentile(boot, [2.5, 97.5]))
    res.update({"seed": seed, "eps": eps, "ci": [lo, hi], "seed_verdict": tier(res["d"], lo, hi, -0.05)})
    res.update(_false_alarm_split(y2, det_clean, z["dn_clean"], tau_win, window_hosts(data.wd, starts)))
    np.savez_compressed(out / "h6.npz", hosts=window_hosts(data.wd, starts).astype(str), y_label2=y2,
                        det_clean=det_clean, det_adv=det_adv, tau=tau_win, gate_clean=gate_clean, gate_adv=gate_adv)
    save_json(res, path)
    log.info(f"{TAG} seed {seed} H6: detection clean {res['detection_clean']:.4f}, under attack "
             f"{res['detection_attacked']:.4f} (detector alone {res['detector_alone_clean']:.4f} -> "
             f"{res['detector_alone_attacked']:.4f}); d = {res['d']:+.4f} [{lo:+.4f}, {hi:+.4f}]; false alarms "
             f"{res['false_alarm_benign']:.4f} (detector {res['false_alarm_detector']:.4f}, twin {res['false_alarm_twin']:.4f})")
    return res


def _false_alarm_split(y2, det_clean, dn_clean, tau, hosts):
    """Benign test windows: share flagged by the detector, by the twin (‖Δ‖ > τ) and by either, overall and per host."""
    ben = y2 == 0
    twin = dn_clean > tau
    rate = lambda a, m: float(a[m].mean()) if m.any() else float("nan")
    per_host = {h: {"n_benign": int((ben & (hosts == h)).sum()), "detector": rate(det_clean, ben & (hosts == h)),
                    "twin": rate(twin, ben & (hosts == h)), "tau": float(tau[hosts == h][0])}
                for h in np.unique(hosts[ben])}
    return {"false_alarm_detector": rate(det_clean, ben), "false_alarm_twin": rate(twin, ben),
            "false_alarm_per_host": per_host}


def run_h7(seed, model, data, starts, tau_win, device, cfg, args, out, log, lambdas=None, tag="h7", consts=None,
           plain=None, r=None):
    """The twin-aware attack for every λ; tag "h7" is the frozen H7 grid, another tag (A7, A8) an exploratory grid
    written to <tag>_lam<λ>.* and <tag>.json, never touching the frozen files. consts: the constraint tensors
    (default: the threat model's mutable features); plain: stem of the plain attack's .npz to compare with."""
    tc, rc = cfg["twin"], cfg["robustness"]
    eps = float(tc["h7_eps"])
    mu, sigma = profile_arrays(data.wd, data.profiles)
    consts = consts if consts is not None else constraint_tensors(data.wd, rc["mutable_features"], device)
    xlog_rows = row_xlog(data.rows, data.wd.row_index, starts, data.wd.T)
    per = {}
    for j, lam in enumerate(lambdas or tc["h7_lambdas"]):
        path = out / f"{tag}_lam{lam}.json"
        if path.exists():
            per[lam] = load_json(path)
            continue
        t0 = time.time()
        torch.manual_seed(seed * 100 + 50 + j)
        z = twin_aware_point(model, data.wd, device, starts, eps, consts, _benign19(data.wd), mu, sigma, xlog_rows,
                             tau_win, lam, rc["eval_attack"], r=r)
        att = z["y_label2"] == 1
        per[lam] = {"lambda": lam, "asr_twin_gated": float(z["evaded"][att].mean()),
                    "asr_detector_only": float(z["det_evaded"][att].mean()), "minutes": round((time.time() - t0) / 60, 1)}
        np.savez_compressed(out / f"{tag}_lam{lam}.npz", **z)
        save_json(per[lam], path)
        log.info(f"{TAG} seed {seed} {tag} λ={lam}: evades detector and twin on {per[lam]['asr_twin_gated']:.4f} of "
                 f"attack windows (detector alone {per[lam]['asr_detector_only']:.4f}) ({per[lam]['minutes']} min)")
    return _h7_summary(seed, per, eps, args, out, log, tag, plain or f"eps{eps}")


def _h7_summary(seed, per, eps, args, out, log, tag="h7", plain=None):
    best = max(per, key=lambda l: per[l]["asr_twin_gated"])
    h5 = np.load(out / f"{plain or f'eps{eps}'}.npz")
    h7 = np.load(out / f"{tag}_lam{best}.npz")
    att = h5["y_label2"] == 1
    a, b = h5["evaded"].astype(float), h7["evaded"].astype(float)
    d = float(a[att].mean() - b[att].mean())
    boot = paired_rate_bootstrap(h5["y_label19"], a, b, lambda idx: h5["y_label2"][idx] == 1,
                                 np.random.default_rng(seed * 1000 + 70), args.boot)
    lo, hi = (float(v) for v in np.percentile(boot, [2.5, 97.5]))
    res = {"seed": seed, "eps": eps, "best_lambda": best, "asr_twin_unaware_vs_detector": float(a[att].mean()),
           "asr_twin_aware_vs_twin_gated": float(b[att].mean()), "d": d, "ci": [lo, hi],
           "seed_verdict": tier(d, lo, hi, 0.0), "per_lambda": per}
    save_json(res, out / f"{tag}.json")
    log.info(f"{TAG} seed {seed} {tag}: best λ {best}; plain attack evades the detector on {res['asr_twin_unaware_vs_detector']:.4f}, "
             f"twin-aware attack evades detector and twin on {res['asr_twin_aware_vs_twin_gated']:.4f}; "
             f"d = {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    return res


def run_esa3(data, starts, cfg, out):
    wd, rc = data.wd, cfg["robustness"]
    norm = lambda name: "".join(c for c in name.lower() if c.isalnum())
    wanted = {norm(n) for n in rc["mutable_features"]}
    mutable = [f for f in FEATURES if norm(f) in wanted]           # same order as raw_change (constraint mask)
    needed, x64 = row_xlog(data.rows, wd.row_index, starts, wd.T)
    y2 = wd.y["label2"][starts + wd.T - 1]
    rows = (starts[y2 == 0][:, None] + np.arange(wd.T)).ravel()
    raw_benign = np.expm1(x64[np.searchsorted(needed, rows)])[:, [FEATURES.index(f) for f in mutable]]
    res = {}
    h7 = load_json(out / "h7.json")
    for name, path in (("h5_attack", out / f"eps{float(cfg['twin']['h7_eps'])}.npz"),
                       ("twin_aware_attack", out / f"h7_lam{h7['best_lambda']}.npz")):
        z = np.load(path)
        if "raw_change" in z.files:
            res[name] = esa3_summary(z["raw_change"], z["y_label2"], z["evaded"], raw_benign, mutable)
    save_json({"features": mutable, **res}, out / "esa3.json")


def run_stress(seed, model, data, starts, tau_win, device, cfg, args, out, log):
    """A8 (ESA6): the plain evaluation attack and the twin-aware attack (twin.stress_lambdas) at twin.h7_eps with
    all features mutable, written to stress_plain.* and stress_lam<λ>.*, summarised in stress.json."""
    tc, rc = cfg["twin"], cfg["robustness"]
    eps = float(tc["h7_eps"])
    consts = constraint_tensors(data.wd, list(data.wd.features), device)
    if not (out / "stress_plain.json").exists():
        mu, sigma = profile_arrays(data.wd, data.profiles)
        t0 = time.time()
        torch.manual_seed(seed * 100 + 80)
        r = evasion_point(model, data.wd, device, starts, eps, make_eval_attack(rc), consts, _benign19(data.wd), mu,
                          sigma, row_xlog(data.rows, data.wd.row_index, starts, data.wd.T))
        att = r["y_label2"] == 1
        np.savez_compressed(out / "stress_plain.npz", **r)
        save_json({"seed": seed, "eps": eps, "n_mutable": int(consts[0].sum().item()),
                   "asr": float(r["evaded"][att].mean()), "minutes": round((time.time() - t0) / 60, 1)},
                  out / "stress_plain.json")
        log.info(f"{TAG} seed {seed} stress (all features mutable): plain attack evades the detector on "
                 f"{r['evaded'][att].mean():.4f} of attack windows")
    lambdas, tag = (args.stress_explore, "stressx") if args.stress_explore else (tc["stress_lambdas"], "stress")
    res = run_h7(seed, model, data, starts, tau_win, device, cfg, args, out, log, lambdas=lambdas,
                 tag=tag, consts=consts, plain="stress_plain")
    z = np.load(out / f"{tag}_lam{res['best_lambda']}.npz")
    att = z["y_label2"] == 1
    res.update({"n_mutable": int(consts[0].sum().item()), "median_dn_attack_clean": float(np.median(z["dn_clean"][att])),
                "median_dn_attack_after": float(np.median(z["dn_adv"][att]))})
    save_json(res, out / f"{tag}.json")
    return res


def run_raw(seed, model, data, starts, tau_win, device, cfg, args, out, log):
    """A11 (ESA7): each mutable feature moves by at most eps * min(1, benign IQR / scale) (raw_budget.py). The plain
    evaluation attack (raw_plain.*: ASR, H5's d, twin-gated detection with the A4 τ) and the twin-aware attack for
    twin.raw_lambdas (raw_lam<λ>.*), summarised in raw.json against the plain one."""
    tc, rc = cfg["twin"], cfg["robustness"]
    eps, ea = float(tc["h7_eps"]), rc["eval_attack"]
    mask, lower, upper = constraint_tensors(data.wd, rc["mutable_features"], device)
    iqr = benign_raw_iqr(data.wd, data.rows, tc["raw_iqr_windows"], seed)
    r_np, mask_np = budget_ratio(iqr, data.wd.scaler.scale_, mask.cpu().numpy())
    r, consts = torch.as_tensor(r_np, device=device), (torch.as_tensor(mask_np, device=device), lower, upper)
    ratios = {f: float(r_np[i]) for i, f in enumerate(data.wd.features) if mask.cpu().numpy()[i] > 0}
    if not (out / "raw_plain.json").exists():
        mu, sigma = profile_arrays(data.wd, data.profiles)
        t0 = time.time()
        torch.manual_seed(seed * 100 + 85)
        z = evasion_point(model, data.wd, device, starts, eps, raw_budget_apgd(r, ea["steps"], ea.get("restarts", 1)),
                          consts, _benign19(data.wd), mu, sigma, row_xlog(data.rows, data.wd.row_index, starts, data.wd.T))
        att = z["y_label2"] == 1
        h6 = np.load(out / "h6.npz")
        det_adv = h6["det_clean"].copy()
        det_adv[att] = ~z["evaded"][att]
        gated = h6_detection(z["y_label2"], h6["det_clean"], det_adv, z["dn_clean"], z["dn_adv"], h6["tau"])
        np.savez_compressed(out / "raw_plain.npz", **z)
        save_json({"seed": seed, "eps": eps, "budget_ratio": ratios, "n_mutable": int(mask_np.sum()),
                   "asr": float(z["evaded"][att].mean()),
                   "h5": h5_difference(z["y_label2"], z["evaded"], z["dn_clean"], z["dn_adv"]), "gated": gated,
                   "minutes": round((time.time() - t0) / 60, 1)}, out / "raw_plain.json")
        log.info(f"{TAG} seed {seed} raw budget: plain attack evades the detector on {z['evaded'][att].mean():.4f} "
                 f"of attack windows; twin-gated detection {gated['detection_clean']:.4f} -> {gated['detection_attacked']:.4f}")
    res = run_h7(seed, model, data, starts, tau_win, device, cfg, args, out, log, lambdas=tc["raw_lambdas"],
                 tag="raw", consts=consts, plain="raw_plain", r=r)
    res["budget_ratio"] = ratios
    save_json(res, out / "raw.json")
    return res


def run_seed(seed, cfg, device, args, log):
    tc = cfg["twin"]
    out = Path(cfg["paths"]["results_dir"]) / "twin_evasion" / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    data = SeedData(cfg, seed, log)
    model, run_dir = load_detector(cfg, seed, data.wd, device)
    if not (out / "check.json").exists():
        save_json(_checks(model, data.wd, data.cfg, device, run_dir, log), out / "check.json")
    starts = twinned_test_starts(data.wd, data.twinned, cfg["robustness"]["max_eval_windows"], seed)
    log.info(f"{TAG} seed {seed}: {len(starts):,} test windows on twinned hosts")
    results = {float(e): run_eps(seed, i, float(e), model, data, starts, device, cfg, args, out, log)
               for i, e in enumerate(tc["eps"])}
    if seed == tc["gate_seed"]:
        g = results[float(tc["gate_eps"])]
        passed = bool(not g["too_few_evasions"] and g["d"] >= tc["gate_margin"])
        save_json({"seed": seed, "eps": tc["gate_eps"], "margin": tc["gate_margin"], "d": g["d"], "ci": g["ci"],
                   "n_evaded": g["n_evaded"], "passed": passed}, out / "gate.json")
        log.info(f"{TAG} GATE {'PASSED' if passed else 'FAILED'}: d = {g['d']:+.4f} at eps={tc['gate_eps']} "
                 f"(rule: d >= {tc['gate_margin']}, at least {MIN_EVADED} evaded windows)")
    if args.h5_only:
        return
    tau_win = _window_thresholds(data, starts, cfg, out, log)
    if args.raw_budget:                                           # A11 (ESA7): raw benign budgets, own files
        run_raw(seed, model, data, starts, tau_win, device, cfg, args, out, log)
        return
    if args.stress_all:                                           # A8 (ESA6): every feature mutable, own files
        run_stress(seed, model, data, starts, tau_win, device, cfg, args, out, log)
        return
    if args.h7_explore:                                           # A7: exploratory λ only, frozen results untouched
        run_h7(seed, model, data, starts, tau_win, device, cfg, args, out, log, lambdas=args.h7_explore, tag="h7x")
        return
    run_h6(seed, model, data, starts, tau_win, device, cfg, args, out, log)
    run_h7(seed, model, data, starts, tau_win, device, cfg, args, out, log)
    run_esa3(data, starts, cfg, out)


def main():
    args, cfg, log = setup("Twin evasion (H5)", "23_twin_evasion", add)
    device = resolve_device(cfg["train"]["device"])
    for seed in args.seeds or cfg["evaluation"]["seeds"]:
        run_seed(seed, cfg, device, args, log)


if __name__ == "__main__":
    main()
