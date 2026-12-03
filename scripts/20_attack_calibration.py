"""Step 20 (paper 2, N0 and N0b). Attack calibration: how strong must the evaluation attack be?

The robustness curves of step 06 use one 20-step PGD start per window, so a stronger attack could lower
the reported robustness. This step attacks the same class-balanced test windows as step 06 with every
setting in robustness.calibration: PGD "<steps>x<restarts>" (pgd_settings) and APGD (apgd_settings, named
"apgd<steps>x<restarts>"), for the clean-trained models of step 04 and the fine-tuned models read from
results/<finetuned_experiment>/, at robustness.calibration.epsilons. Restarts keep, per window, an evading
start if there is one, else the highest-loss one.

The evaluation attack is chosen by attacks.select_attack (PROTOCOL.md §5, amendment A1): the cheapest setting
that, in every (model, variant, eps) case, reaches the reference ASR (the union attack of the run in
results/<reference_experiment>/, i.e. N0) minus `tolerance` and is within `tolerance` of the strongest
setting of this grid. ASR = share of attack windows the binary head calls Benign. Without a
reference_experiment, this grid's own union is the reference (the N0 rule).

  N0:  python scripts/20_attack_calibration.py --config configs/paper2.yaml      (commit 3900d7d)
  N0b: python scripts/20_attack_calibration.py --config configs/paper2_n0b.yaml

Results: results/<output_experiment>/seed<k>/calibration.json and calibration.csv (written after every
model and eps, so a stopped run keeps what it finished; a re-run skips finished rows), and selection.json.
"""
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from _common import setup
from trace_iomt.attacks import (_predict_batch, apgd_restarts, attack_eval_starts, attack_grid, constraint_tensors,
                                parse_setting, select_attack)
from trace_iomt.data.windows import build_windowed
from trace_iomt.experiment import audit_drop_features, latest_run_dir, load_or_train_deep, load_prepared, run_name
from trace_iomt.metrics import evaluate_levels
from trace_iomt.train import iterate
from trace_iomt.utils import load_json, resolve_device, save_json, set_seed

TAG = "[N0_CALIBRATION]"   # kept for N0b too: the log greps of N0 still work


def add(p):
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--variants", nargs="+", default=["clean", "adv_finetuned"], choices=["clean", "adv_finetuned"])


def setting_costs(cal):
    """Gradient steps per window for every setting name of the grid."""
    costs = {name: s * r for name, (s, r) in ((n, parse_setting(n)) for n in cal.get("pgd_settings") or [])}
    costs.update({f"apgd{n}": s * r for n, (s, r) in ((n, parse_setting(n)) for n in cal.get("apgd_settings") or [])})
    return costs


def _attack_batch(model, x, p, y, is_attack, eps, rc, cal, consts):
    """Predicted probabilities on the batch for every setting (benign windows stay clean)."""
    mask, lower, upper = consts
    xs, ps, ys = x[is_attack], p[is_attack], y["label19"][is_attack]
    pgd_settings = [parse_setting(n) for n in cal.get("pgd_settings") or []]
    grid = attack_grid(model, xs, ps, ys, eps, rc["pgd_step_frac"], mask, lower, upper, pgd_settings) \
        if pgd_settings else {}
    for n in cal.get("apgd_settings") or []:
        steps, restarts = parse_setting(n)
        grid[f"apgd{n}"] = apgd_restarts(model, xs, ps, ys, eps, steps, mask, lower, upper, restarts=restarts)
    out = {}
    for name, adv in grid.items():
        xa = x.clone()
        xa[is_attack] = adv
        out[name] = {k: v.cpu().numpy() for k, v in _predict_batch(model, xa, p).items()}
    return out


def calibrate_model(model, wd, cfg, device, starts, eps, benign19):
    """One model at one eps: ASR and 19-class macro-F1 for every setting, plus the union ASR."""
    rc = cfg["robustness"]
    cal = rc["calibration"]
    consts = constraint_tensors(wd, rc["mutable_features"], device)
    model.eval()
    probs, ys = {}, {k: [] for k in ("label2", "label6", "label19")}
    for x, p, y, _ in iterate(wd, starts, 512, device):
        is_attack = torch.tensor([int(v) not in benign19 for v in y["label19"].tolist()], device=device)
        if not is_attack.any():
            continue
        for name, pr in _attack_batch(model, x, p, y, is_attack, eps, rc, cal, consts).items():
            for k, v in pr.items():
                probs.setdefault(name, {}).setdefault(k, []).append(v)
        for k in ys:
            ys[k].append(y[k].cpu().numpy())
        if device.type == "mps":
            torch.mps.empty_cache()          # N0b stopped with 81 GiB held by the MPS backend (2026-11-20)
    ys = {k: np.concatenate(v) for k, v in ys.items()}
    att = ys["label2"] == 1
    row, evaded_any = {}, np.zeros(int(att.sum()), dtype=bool)
    for name, pr in probs.items():
        pr = {k: np.concatenate(v) for k, v in pr.items()}
        evaded = pr["label2"][att].argmax(1) == 0
        evaded_any |= evaded
        m = evaluate_levels(ys, pr, wd.hierarchy, cfg["evaluation"]["recall_at_fpr"])
        row[name] = {"asr": float(evaded.mean()), "macro_f1_19": float(m["label19"]["macro_f1"])}
    row["union"] = {"asr": float(evaded_any.mean())}
    row["n_attack_windows"] = int(att.sum())
    return row


def _load_variant(variant, model, cfg, name, seed, T, log):
    """The clean-trained model as loaded, or the step-06 fine-tuned weights (None if step 06 has not run)."""
    if variant == "clean":
        return model
    experiment = cfg["robustness"]["calibration"].get("finetuned_experiment", "robustness")
    d = latest_run_dir(cfg, experiment, run_name(name, "official", T, "", seed))
    path = d / "model.pt" if d is not None else None
    if path is None or not path.exists():
        log.warning(f"{TAG} No fine-tuned {name} for seed {seed} (looked for results/{experiment}/"
                    f"{run_name(name, 'official', T, '', seed)}/model.pt): step 06 has not run for it, so its "
                    f"adv_finetuned rows are skipped. Fix: run scripts/06_robustness.py --seeds {seed} first, "
                    f"or pass --variants clean.")
        return None
    tuned = copy.deepcopy(model)
    tuned.load_state_dict(torch.load(path, map_location="cpu"))
    log.info(f"{TAG} loaded fine-tuned model {path}")
    return tuned.to(next(model.parameters()).device)


def _write(out_dir, rows):
    save_json(rows, out_dir / "calibration.json")
    flat = [{"model": r["model"], "variant": r["variant"], "eps": r["eps"], "setting": s, **v}
            for r in rows for s, v in r["settings"].items()]
    pd.DataFrame(flat).to_csv(out_dir / "calibration.csv", index=False)


def _case(r):
    return (r["model"], r["variant"], float(r["eps"]))


def _reference(cfg, seed, rows, log):
    """Union ASR per case of the reference run (N0), or of this run when no reference is configured."""
    cal = cfg["robustness"]["calibration"]
    if not cal.get("reference_experiment"):
        return {_case(r): r["settings"]["union"]["asr"] for r in rows}
    path = Path(cfg["paths"]["results_dir"]) / cal["reference_experiment"] / f"seed{seed}" / "calibration.json"
    if not path.exists():
        log.error(f"{TAG} Reference calibration {path} not found: the selection rule compares against the N0 union, "
                  f"so no attack can be chosen. Fix: copy N0's calibration.json there (or run N0 with "
                  f"configs/paper2.yaml first).")
        raise SystemExit(1)
    ref = {_case(r): r["settings"]["union"]["asr"] for r in load_json(path)}
    missing = [c for c in map(_case, rows) if c not in ref]
    if missing:
        log.error(f"{TAG} Reference {path} has no row for {missing}: N0 and this run must cover the same models, "
                  f"variants and eps. Fix: align robustness.calibration.epsilons and --models with N0.")
        raise SystemExit(1)
    return ref


def _select(out_dir, rows, cfg, seed, log):
    cal = cfg["robustness"]["calibration"]
    costs = setting_costs(cal)
    table = {_case(r): {s: v["asr"] for s, v in r["settings"].items() if s in costs} for r in rows}
    chosen = select_attack(table, costs, _reference(cfg, seed, rows, log), cal["tolerance"])
    save_json({**chosen, "tolerance": cal["tolerance"], "reference_experiment": cal.get("reference_experiment"),
               "n_rows": len(rows)}, out_dir / "selection.json")
    level = log.info if chosen["converged"] else log.warning
    level(f"{TAG} evaluation attack for paper 2: {chosen['attack']} ({chosen['cost_steps']} steps per window), "
          f"largest shortfall {chosen['max_shortfall']:.4f}"
          + ("" if chosen["converged"] else f" exceeds the tolerance {cal['tolerance']}: no setting reaches the "
             "reference and the plateau, so the closest is reported. Fix: decide with the co-authors and record an "
             "amendment in PROTOCOL.md before the main runs."))


def run_seed(seed, cfg, df, models, variants, device, log):
    rc, T = cfg["robustness"], cfg["windows"]["length"]
    cal = rc["calibration"]
    set_seed(seed)
    cs = {**cfg, "train": {**cfg["train"], "seed": seed}}
    out_dir = Path(cfg["paths"]["results_dir"]) / cal.get("output_experiment", "attack_calibration") / f"seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_json(out_dir / "calibration.json") if (out_dir / "calibration.json").exists() else []
    done = {_case(r) for r in rows}
    wd = build_windowed(df, cs, regime="official", T=T, seed=seed, logger=log, drop_features=audit_drop_features(cfg))
    benign19 = {i for i, c in enumerate(wd.hierarchy.classes["label19"])
                if wd.hierarchy.parent6[wd.hierarchy.parent19[i]] == 0}
    starts = attack_eval_starts(wd, rc["max_eval_windows"], seed, wd.hierarchy.index("label19")["Benign"])
    for name in models:
        base = load_or_train_deep(df, cs, name, "official", seed, "main", log, T=T, wd=wd)[0]
        for variant in variants:
            model = _load_variant(variant, base, cfg, name, seed, T, log)
            for eps in cal["epsilons"]:
                if model is None or (name, variant, float(eps)) in done:
                    continue
                t0 = time.time()
                settings = calibrate_model(model, wd, cs, device, starts, eps, benign19)
                n_att = settings.pop("n_attack_windows")
                rows.append({"model": name, "variant": variant, "eps": eps, "seed": seed,
                             "n_eval_windows": int(len(starts)), "n_attack_windows": n_att, "settings": settings})
                _write(out_dir, rows)
                log.info(f"{TAG} {name} {variant} eps={eps} seed {seed}: " + ", ".join(
                    f"{s} ASR {v['asr']:.4f}" for s, v in settings.items()) + f" ({time.time() - t0:.0f} s"
                    + (f", MPS driver memory {torch.mps.driver_allocated_memory() / 2**30:.1f} GiB" if device.type == "mps" else "")
                    + ")")
    _select(out_dir, rows, cfg, seed, log)


def main():
    args, cfg, log = setup("Attack calibration", "20_attack_calibration", add)
    rc = cfg["robustness"]
    device = resolve_device(cfg["train"]["device"])
    df = load_prepared(cfg)
    for seed in args.seeds or rc["calibration"]["seeds"]:
        run_seed(seed, cfg, df, args.models or rc["models"], args.variants, device, log)


if __name__ == "__main__":
    main()
