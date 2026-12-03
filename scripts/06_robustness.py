"""Step 6. Robustness: feature-constrained evasion attacks, black-box transfer, adversarial fine-tuning.

For every seed, the neural models trained by step 04 are reloaded (or trained if missing) and a random forest
is fitted on the last flows of the same windows, as a transfer target. On a class-balanced sample of test
windows (robustness.max_eval_windows):
  1. transfer matrix: attack windows crafted on each surrogate are given to every model, incl. the forest;
  2. robustness curve of each clean model over robustness.epsilons with the evaluation attack
     (robustness.eval_attack; the forest is scored on the same adversarial windows);
  3. adversarial fine-tuning, then the curve again;
  4. the fine-tuned model is scored on the full clean test set.

Long runs are checkpointed: every finished eps of each curve and the fine-tuned model are written to
results/robustness_partial/<run>/, and a re-run resumes from there (each eps has its own RNG seed, so a resumed
curve equals an uninterrupted one). Models in robustness.cpu_models always run on the CPU.

Results: results/robustness/<model>_official_T<T>_seed<k>/  metrics.json ("test" = fine-tuned model, clean),
         curves.npz (per-window labels and probabilities, per curve and eps), predictions.npz (full clean test
         set after fine-tuning), model.pt (fine-tuned weights)
         results/robustness/transfer_matrix_seed<k>/transfer_matrix.json

  Paper 2, N1: python scripts/06_robustness.py --config configs/paper2_n1.yaml --set train.device=mps
"""
import copy
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from _common import setup
from trace_iomt.attacks import adversarial_finetune, attack_eval_starts, robustness_curve, transfer_matrix
from trace_iomt.data.windows import build_windowed
from trace_iomt.experiment import (audit_drop_features, classical_proba, fit_classical, load_or_train_deep,
                                   load_prepared, run_dir, run_done, run_name, save_run)
from trace_iomt.train import evaluate
from trace_iomt.utils import now_iso, resolve_device, save_json, set_seed

TAG = "[N1_ROBUSTNESS]"
CURVES = ("clean", "adv_finetuned")


def add(p):
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--skip-transfer", action="store_true")
    p.add_argument("--stop-after", choices=["clean"], default=None,
                   help="stop each model after its clean curve (checkpoints kept); used to test resuming")


def _tree_predictors(wd, cfg, seed, names):
    n19 = wd.hierarchy.n("label19")
    out = {}
    for name in names:
        clf, _, _ = fit_classical(name, wd, cfg, seed)
        out[name] = (lambda c: (lambda X: classical_proba(c, X, n19)))(clf)
    return out


class Checkpoint:
    """Finished eps of each curve and the fine-tuned weights of one run, under results/<experiment>_partial/<run>/."""

    def __init__(self, cfg, run):
        self.dir = Path(cfg["paths"]["results_dir"]) / f"{_experiment(cfg)}_partial" / run
        self.dir.mkdir(parents=True, exist_ok=True)

    def done(self, curve, log):
        out = {}
        for meta in sorted(self.dir.glob(f"{curve}_*.json")):
            eps = meta.stem[len(curve) + 1:]
            out[eps] = (json.loads(meta.read_text()), dict(np.load(meta.with_suffix(".npz"))))
            log.info(f"{TAG} resumed {curve} eps={eps} from {meta.parent.name}")
        return out

    def saver(self, curve):
        def save(eps, metrics, arrays):
            np.savez_compressed(self.dir / f"{curve}_{eps}.npz", **arrays)
            (self.dir / f"{curve}_{eps}.json").write_text(json.dumps(metrics))   # written last: marks eps done
        return save

    @property
    def tuned(self):
        return self.dir / "tuned_model.pt"

    def remove(self):
        shutil.rmtree(self.dir)


def _experiment(cfg):
    """results/<this>/: robustness.experiment, default "robustness" (paper 2's ESA5 writes robustness_esa5)."""
    return cfg["robustness"].get("experiment", "robustness")


def _model_device(name, rc, device, log):
    if name in (rc.get("cpu_models") or []):
        log.info(f"{TAG} {name} on cpu (robustness.cpu_models)")
        return torch.device("cpu")
    return device


def _finetuned(model, wd, cs, dev, ck, seed, log):
    """The fine-tuned model: from the checkpoint if it exists, else fine-tuned now and checkpointed."""
    tuned = copy.deepcopy(model)
    if ck.tuned.exists():
        tuned.load_state_dict(torch.load(ck.tuned, map_location="cpu"))
        log.info(f"{TAG} resumed fine-tuned model from {ck.tuned}")
        return tuned.to(dev)
    set_seed(seed + 7)
    tuned = adversarial_finetune(tuned, wd, cs, dev, log)
    torch.save(tuned.state_dict(), ck.tuned)
    return tuned


def run_model(name, model, wd, cs, device, starts, trees, seed, args, log):
    """Both curves, the fine-tuned model's clean test metrics, and the run folder for one model and seed."""
    rc, T = cs["robustness"], cs["windows"]["length"]
    run = run_name(name, "official", T, "", seed)
    dev = _model_device(name, rc, device, log)
    model = model.to(dev)
    ck, started_at, t0 = Checkpoint(cs, run), now_iso(), time.time()
    log.info(f"{TAG} [{name} seed {seed}] {len(starts):,} test windows, attack {rc.get('eval_attack') or 'pgd'}")
    curves, arrays = {}, {}
    if "clean" in rc.get("curves", CURVES):
        curves["clean"], arrays["clean"] = robustness_curve(model, wd, cs, dev, starts, log, extra=trees,
                                                            done=ck.done("clean", log), on_point=ck.saver("clean"),
                                                            seed=seed * 10)
    if args.stop_after == "clean":
        log.info(f"{TAG} [{name} seed {seed}] stopped after the clean curve (--stop-after); checkpoints in {ck.dir}")
        return
    tuned = _finetuned(model, wd, cs, dev, ck, seed, log)
    log.info(f"{TAG} [{name} seed {seed}] after adversarial fine-tuning")
    curves["adv_finetuned"], arrays["adv_finetuned"] = robustness_curve(
        tuned, wd, cs, dev, starts, log, extra=trees, done=ck.done("adv_finetuned", log),
        on_point=ck.saver("adv_finetuned"), seed=seed * 10 + 1)
    test_m, pred, y_true = evaluate(tuned, wd, "test", dev, cs)
    meta = dict(experiment=_experiment(cs), run=run, adv_ft_attack=rc.get("adv_ft_attack") or {"method": "pgd"}, model=name, family="deep", regime="official", seed=seed, T=T,
                tag="", started_at=started_at, n_eval_windows=int(len(starts)), device=str(dev),
                eval_attack=rc.get("eval_attack") or {"method": "pgd"}, main_epsilon=rc["main_epsilon"],
                curves=curves, hierarchy=wd.hierarchy.to_dict(), data_report=wd.report)
    d = run_dir(cs, _experiment(cs), run)
    save_run(d, cs, meta, test_m, y_true=y_true, proba=pred["proba"])
    np.savez_compressed(d / "curves.npz", **{f"{c}_{e}_{k}": v for c in arrays for e, a in arrays[c].items()
                                             for k, v in a.items()})
    torch.save(tuned.state_dict(), d / "model.pt")
    ck.remove()
    log.info(f"{TAG} [{name} seed {seed}] clean test macro-F1 after fine-tuning "
             f"19:{test_m['label19']['macro_f1']:.4f} -> {d} ({(time.time() - t0) / 3600:.1f} h)")


def run_seed(seed, cfg, df, models, device, args, log):
    rc, T = cfg["robustness"], cfg["windows"]["length"]
    set_seed(seed)
    cs = {**cfg, "train": {**cfg["train"], "seed": seed}}
    tm_path = Path(cfg["paths"]["results_dir"]) / "robustness" / f"transfer_matrix_seed{seed}" / "transfer_matrix.json"
    todo = [m for m in models if not run_done(cfg, _experiment(cfg), run_name(m, "official", T, "", seed))]
    need_transfer = rc.get("transfer_matrix", True) and not args.skip_transfer and not tm_path.exists()
    if not todo and not need_transfer:
        log.info(f"skip seed {seed}: robustness already done")
        return
    wd = build_windowed(df, cs, regime="official", T=T, seed=seed, logger=log, drop_features=audit_drop_features(cfg))
    nets = {m: load_or_train_deep(df, cs, m, "official", seed, "main", log, T=T, wd=wd)[0] for m in models}
    trees = _tree_predictors(wd, cs, seed, rc.get("tree_models") or [])
    starts = attack_eval_starts(wd, rc["max_eval_windows"], seed, wd.hierarchy.index("label19")["Benign"])
    if need_transfer:
        if any(m in (rc.get("cpu_models") or []) for m in models):
            log.error(f"{TAG} The transfer matrix needs every model on one device, but robustness.cpu_models pins "
                      f"some to the CPU. Fix: run it separately with --set robustness.cpu_models=[] (ESA1), "
                      f"or pass --skip-transfer.")
            raise SystemExit(1)
        rows = transfer_matrix(nets, trees, wd, cs, device, starts, log)
        tm_path.parent.mkdir(parents=True, exist_ok=True)
        save_json(rows, tm_path)
    for name in todo:
        run_model(name, nets[name], wd, cs, device, starts, trees, seed, args, log)


def main():
    args, cfg, log = setup("Robustness", "06_robustness", add)
    device = resolve_device(cfg["train"]["device"])
    df = load_prepared(cfg)
    for seed in args.seeds or cfg["evaluation"]["seeds"]:
        run_seed(seed, cfg, df, args.models or cfg["robustness"]["models"], device, args, log)


if __name__ == "__main__":
    main()
