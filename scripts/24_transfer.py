"""Step 24 (paper 2, ESA1; PROTOCOL.md §5, A5). Do adversarial windows crafted on one model fool the others?

Per seed, on N1's windows at robustness.transfer_epsilon: every neural model fine-tuned in N1 (results/robustness/)
is a surrogate; the evaluation attack is seeded as in N1 (so its white-box windows are N1's, recorded as a check) and
MI-FGSM (20 steps, step 0.1 eps, momentum 1) is the second attack. Each surrogate's adversarial windows go to every
neural model and to the random forest (fitted as in step 06). ASR = share of attack windows the target calls Benign.
Models in robustness.cpu_models run on the CPU; windows are moved to each target's device.

  python scripts/24_transfer.py --config configs/paper2_n1.yaml --set train.device=mps
Results: results/transfer/seed<k>/<surrogate>_<attack>.json (one per surrogate and attack; a re-run skips them)
"""
from pathlib import Path

import numpy as np
import torch

from _common import setup
from trace_iomt.attacks import (_benign19, _predict_batch, attack_eval_starts, constraint_tensors, make_eval_attack,
                                pgd)
from trace_iomt.data.windows import build_windowed
from trace_iomt.experiment import (audit_drop_features, classical_proba, fine_to_coarse, fit_classical,
                                   latest_run_dir, load_prepared, run_name)
from trace_iomt.models.factory import build_model
from trace_iomt.train import iterate
from trace_iomt.utils import load_json, resolve_device, save_json, set_seed

TAG = "[ESA1_TRANSFER]"
ATTACKS = ("apgd", "mifgsm")


def add(p):
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--surrogates", nargs="+", default=None, help="default: robustness.models")
    p.add_argument("--attacks", nargs="+", choices=ATTACKS, default=list(ATTACKS))


def _n1_model(cfg, name, seed, wd, dev):
    d = latest_run_dir(cfg, "robustness", run_name(name, "official", cfg["windows"]["length"], "", seed))
    if d is None or not (d / "model.pt").exists():
        raise SystemExit(f"{TAG} No N1 fine-tuned {name} for seed {seed} in results/robustness/: ESA1 transfers "
                         f"between N1's fine-tuned models. Fix: finish N1 (step 06, configs/paper2_n1.yaml) first.")
    model = build_model(name, len(wd.features), wd.hierarchy, cfg["model"])
    model.load_state_dict(torch.load(d / "model.pt", map_location="cpu"))
    return model.to(dev).eval(), load_json(d / "metrics.json")


def _forest(wd, cfg, seed):
    clf, _, _ = fit_classical("rf", wd, cfg, seed)
    return lambda X: classical_proba(clf, X, wd.hierarchy.n("label19"))


def _attack_fn(name, rc):
    if name == "apgd":
        return make_eval_attack(rc)
    return lambda model, x, p, y19, eps, mask, lower, upper: pgd(model, x, p, y19, eps, 20, 0.1, mask, lower, upper,
                                                                 momentum=1.0)


def transfer_point(surrogate, targets, forest, wd, starts, eps, attack, rc, benign19):
    """{target: detected attack windows} and the number of attack windows, for one surrogate and attack."""
    dev_s = next(surrogate.parameters()).device
    consts = constraint_tensors(wd, rc["mutable_features"], dev_s)
    flagged, n_att = {t: 0 for t in list(targets) + ["rf"]}, 0
    for x, p, y, _ in iterate(wd, starts, 512, dev_s):
        is_attack = torch.tensor([int(v) not in benign19 for v in y["label19"].tolist()], device=dev_s)
        if not is_attack.any():
            continue
        xa = attack(surrogate, x[is_attack], p[is_attack], y["label19"][is_attack], eps, *consts)
        pa = p[is_attack]
        n_att += int(is_attack.sum())
        for name, model in targets.items():
            dev_t = next(model.parameters()).device
            pr = _predict_batch(model, xa.to(dev_t), pa.to(dev_t))
            flagged[name] += int((pr["label2"].argmax(1) == 1).sum())
        p2 = fine_to_coarse(forest(xa[:, -1].cpu().numpy()), wd.hierarchy)["label2"]
        flagged["rf"] += int((p2.argmax(1) == 1).sum())
        if dev_s.type == "mps":
            torch.mps.empty_cache()
    return flagged, n_att


def run_seed(seed, cfg, df, surrogates, attacks, device, log):
    rc, T = cfg["robustness"], cfg["windows"]["length"]
    eps = float(rc["transfer_epsilon"])
    out = Path(cfg["paths"]["results_dir"]) / "transfer" / f"seed{seed}"
    todo = [(s, a) for s in surrogates for a in attacks if not (out / f"{s}_{a}.json").exists()]
    if not todo:
        log.info(f"{TAG} seed {seed}: already done")
        return
    set_seed(seed)
    cs = {**cfg, "train": {**cfg["train"], "seed": seed}}
    wd = build_windowed(df, cs, regime="official", T=T, seed=seed, logger=log, drop_features=audit_drop_features(cfg))
    starts = attack_eval_starts(wd, rc["max_eval_windows"], seed, wd.hierarchy.index("label19")["Benign"])
    devs = {m: torch.device("cpu") if m in (rc.get("cpu_models") or []) else device for m in rc["models"]}
    loaded = {m: _n1_model(cs, m, seed, wd, devs[m]) for m in rc["models"]}
    targets = {m: v[0] for m, v in loaded.items()}
    forest, b19 = _forest(wd, cs, seed), _benign19(wd)
    grid = [0.0] + [float(e) for e in rc["epsilons"]]
    out.mkdir(parents=True, exist_ok=True)
    for s, a in todo:
        # apgd: N1's RNG seed for this eps on the fine-tuned curve, so the white-box windows are N1's
        torch.manual_seed((seed * 10 + 1) * 100 + grid.index(eps) if a == "apgd" else seed * 100 + 77)
        flagged, n_att = transfer_point(targets[s], targets, forest, wd, starts, eps, _attack_fn(a, rc), rc, b19)
        asr = {t: 1 - k / max(n_att, 1) for t, k in flagged.items()}
        n1 = 1 - loaded[s][1]["curves"]["adv_finetuned"][str(eps)]["attack_detection_rate"]
        save_json({"seed": seed, "surrogate": s, "attack": a, "eps": eps, "n_attack_windows": n_att, "asr": asr,
                   "white_box": asr[s], "n1_white_box": n1 if a == "apgd" else None}, out / f"{s}_{a}.json")
        log.info(f"{TAG} seed {seed} {s} {a}: white-box ASR {asr[s]:.4f}"
                 + (f" (N1 {n1:.4f})" if a == "apgd" else "") + "; transfer: "
                 + ", ".join(f"{t} {v:.4f}" for t, v in asr.items() if t != s))


def main():
    args, cfg, log = setup("Transfer attacks (ESA1)", "24_transfer", add)
    device = resolve_device(cfg["train"]["device"])
    df = load_prepared(cfg)
    for seed in args.seeds or cfg["evaluation"]["seeds"]:
        run_seed(seed, cfg, df, args.surrogates or cfg["robustness"]["models"], args.attacks, device, log)


if __name__ == "__main__":
    main()
