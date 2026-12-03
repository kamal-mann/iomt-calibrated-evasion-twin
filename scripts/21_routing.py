"""Step 21 (paper 2, N5). Routing under attack: the dense expert (H8) and router flips (ESA4).

H8: the dense-expert variant of TRACE-MoE (ablation.variants[<dense_variant>]: one network of the same size, no
routing) is loaded from results/ablation/ (trained there by step 05, or here if missing), fine-tuned exactly as in
step 06, and attacked with the evaluation attack at robustness.routing.eps on the same windows as N1.
  -> results/routing/h8_<variant>_seed<k>/  metrics.json, curves.npz, model.pt

ESA4: the fine-tuned TRACE-MoE of step 06 is attacked again at robustness.routing.eps with step 06's RNG seed for
that eps, which reproduces N1's adversarial windows (the agreement with N1's predictions is recorded); for every
window the router's top expert on the clean and on the attacked window is kept.
  -> results/routing/esa4_trace_moe_seed<k>/  routes.npz, summary.json

  Paper 2, N5: python scripts/21_routing.py --config configs/paper2_n5.yaml --set train.device=mps
"""
import copy
import time
from pathlib import Path

import numpy as np
import torch

from _common import setup
from trace_iomt.attacks import (_benign19, adversarial_finetune, attack_eval_starts, constraint_tensors,
                                make_eval_attack, robustness_curve, route_flip_summary, routing_point)
from trace_iomt.config import apply_overrides
from trace_iomt.data.windows import build_windowed
from trace_iomt.experiment import (audit_drop_features, latest_run_dir, load_or_train_deep, load_prepared,
                                   run_name)
from trace_iomt.models.factory import build_model
from trace_iomt.utils import now_iso, resolve_device, save_json, set_seed

TAG = "[N5_ROUTING]"


def add(p):
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--parts", nargs="+", choices=["h8", "esa4"], default=["h8", "esa4"])


def _out(cfg, name):
    return Path(cfg["paths"]["results_dir"]) / "routing" / name


def run_h8(seed, cs, df, wd, starts, device, log):
    rt = cs["robustness"]["routing"]
    variant, eps, T = rt["dense_variant"], float(rt["eps"]), cs["windows"]["length"]
    out = _out(cs, f"h8_{variant}_seed{seed}")
    if (out / "metrics.json").exists():
        log.info(f"{TAG} h8 seed {seed}: already done ({out})")
        return
    ab = cs["ablation"]
    cv = apply_overrides(copy.deepcopy({**cs, "model": {**cs["model"], "name": ab["model"]}}), ab["variants"][variant])
    model = load_or_train_deep(df, cv, cv["model"]["name"], "official", seed, "ablation", log, T=T, tag=variant,
                               wd=wd)[0].to(device)
    t0, started_at = time.time(), now_iso()
    set_seed(seed + 7)                                   # as step 06 does before fine-tuning
    tuned = adversarial_finetune(copy.deepcopy(model), wd, cv, device, log)
    c_eps = {**cv, "robustness": {**cv["robustness"], "epsilons": [eps]}}
    curve, arrays = robustness_curve(tuned, wd, c_eps, device, starts, log, seed=seed * 10 + 1)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "curves.npz", **{f"adv_finetuned_{e}_{k}": v for e, a in arrays.items()
                                               for k, v in a.items()})
    torch.save(tuned.state_dict(), out / "model.pt")
    asr = 1 - curve[str(eps)]["attack_detection_rate"]
    save_json({"variant": variant, "overrides": ab["variants"][variant], "seed": seed, "eps": eps,
               "started_at": started_at, "device": str(device), "n_eval_windows": int(len(starts)),
               "eval_attack": cs["robustness"]["eval_attack"], "asr": asr,
               "curves": {"adv_finetuned": curve}}, out / "metrics.json")    # written last: marks the seed done
    log.info(f"{TAG} h8 seed {seed}: fine-tuned {variant} ASR at eps={eps} {asr:.4f} "
             f"({(time.time() - t0) / 60:.0f} min) -> {out}")


def _n1_trace_moe(cs, seed, wd, device, log):
    """Step 06's fine-tuned TRACE-MoE and its curves for this seed, or exit with what to run first."""
    T = cs["windows"]["length"]
    d = latest_run_dir(cs, "robustness", run_name("trace_moe", "official", T, "", seed))
    if d is None or not (d / "model.pt").exists() or not (d / "curves.npz").exists():
        log.error(f"{TAG} No N1 result for trace_moe seed {seed} in results/robustness/: ESA4 re-attacks N1's "
                  f"fine-tuned model and compares with its predictions. Fix: run step 06 with configs/paper2_n1.yaml "
                  f"for this seed first, or pass --parts h8.")
        raise SystemExit(1)
    model = build_model("trace_moe", len(wd.features), wd.hierarchy, cs["model"])
    model.load_state_dict(torch.load(d / "model.pt", map_location="cpu"))
    return model.to(device).eval(), np.load(d / "curves.npz")


def run_esa4(seed, cs, wd, starts, device, log):
    rc = cs["robustness"]
    eps = float(rc["routing"]["eps"])
    out = _out(cs, f"esa4_trace_moe_seed{seed}")
    if (out / "summary.json").exists():
        log.info(f"{TAG} esa4 seed {seed}: already done ({out})")
        return
    grid = [0.0] + [float(e) for e in rc["epsilons"]]
    if eps not in grid:
        log.error(f"{TAG} robustness.routing.eps={eps} is not one of N1's eps {grid[1:]}, so N1's adversarial "
                  f"windows can't be reproduced. Fix: set robustness.routing.eps to one of them.")
        raise SystemExit(1)
    model, n1 = _n1_trace_moe(cs, seed, wd, device, log)
    t0 = time.time()
    torch.manual_seed((seed * 10 + 1) * 100 + grid.index(eps))          # step 06's seed for this eps
    r = routing_point(model, wd, device, starts, eps, make_eval_attack(rc),
                      constraint_tensors(wd, rc["mutable_features"], device), _benign19(wd))
    n1_p2 = n1[f"adv_finetuned_{rc['epsilons'][grid.index(eps) - 1]}_p_label2"]
    is_attack = r["y_label2"] == 1
    summary = {"seed": seed, "eps": eps, "device": str(device), "n_eval_windows": int(len(starts)),
               "agreement_with_n1": float((r["p_label2"].argmax(1) == n1_p2.argmax(1)).mean()),
               "asr": float(r["evaded"][is_attack].mean()), "asr_n1": float((n1_p2[is_attack].argmax(1) == 0).mean()),
               **route_flip_summary(r["evaded"], r["route_clean"] != r["route_adv"], is_attack)}
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "routes.npz", **r)
    save_json(summary, out / "summary.json")                            # written last: marks the seed done
    log.info(f"{TAG} esa4 seed {seed}: top expert changed in {summary['flip_rate_evaded']:.3f} of evaded and "
             f"{summary['flip_rate_not_evaded']:.3f} of not-evaded attack windows; agreement with N1 "
             f"{summary['agreement_with_n1']:.4f} ({(time.time() - t0) / 60:.0f} min) -> {out}")


def main():
    args, cfg, log = setup("Routing under attack", "21_routing", add)
    device = resolve_device(cfg["train"]["device"])
    df = load_prepared(cfg)
    T = cfg["windows"]["length"]
    for seed in args.seeds or cfg["evaluation"]["seeds"]:
        set_seed(seed)
        cs = {**cfg, "train": {**cfg["train"], "seed": seed}}
        wd = build_windowed(df, cs, regime="official", T=T, seed=seed, logger=log,
                            drop_features=audit_drop_features(cfg))
        starts = attack_eval_starts(wd, cfg["robustness"]["max_eval_windows"], seed,
                                    wd.hierarchy.index("label19")["Benign"])
        if "h8" in args.parts:
            run_h8(seed, cs, df, wd, starts, device, log)
        if "esa4" in args.parts:
            run_esa4(seed, cs, wd, starts, device, log)


if __name__ == "__main__":
    main()
