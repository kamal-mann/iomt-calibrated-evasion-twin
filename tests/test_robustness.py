"""Robustness curves for paper 2, step N1: evaluation attack, per-window outputs, resume and device pinning.
python -m pytest -q tests/test_robustness.py"""
import logging
import subprocess
import sys

import numpy as np
import pytest
import torch

from trace_iomt.attacks import apgd_restarts, attack_eval_starts, constraint_tensors, make_eval_attack, pgd, robustness_curve
from trace_iomt.config import load_config
from trace_iomt.data.windows import build_windowed
from trace_iomt.models.factory import build_model

from test_smoke import ROOT, _toy_frame

LOG = logging.getLogger("test_robustness")


@pytest.fixture(scope="module")
def setup():
    cfg = load_config(ROOT / "configs" / "smoke.yaml")
    cfg["robustness"]["epsilons"] = [0.1, 0.5]
    wd = build_windowed(_toy_frame(), cfg, regime="official", T=8)
    torch.manual_seed(0)
    model = build_model("trace_moe", len(wd.features), wd.hierarchy, cfg["model"]).eval()
    starts = attack_eval_starts(wd, 200, 42, wd.hierarchy.index("label19")["Benign"])
    return cfg, wd, model, starts


def _with_attack(cfg, **eval_attack):
    return {**cfg, "robustness": {**cfg["robustness"], "eval_attack": eval_attack}}


def test_eval_attack_dispatch(setup):
    cfg, wd, model, starts = setup
    x, p, y = (torch.from_numpy(a) if not isinstance(a, dict) else a for a in wd.gather(starts[:16]))
    y19 = torch.from_numpy(np.asarray(y["label19"])).long()
    mask, lo, up = constraint_tensors(wd, cfg["robustness"]["mutable_features"], torch.device("cpu"))
    rc = cfg["robustness"]
    torch.manual_seed(1)
    a = make_eval_attack(rc)(model, x, p, y19, 0.5, mask, lo, up)
    torch.manual_seed(1)
    b = pgd(model, x, p, y19, 0.5, rc["pgd_steps"], rc["pgd_step_frac"], mask, lo, up)
    assert torch.equal(a, b)                                       # default stays the pilot's PGD
    rc2 = {**rc, "eval_attack": {"method": "apgd", "steps": 4, "restarts": 2}}
    torch.manual_seed(1)
    c = make_eval_attack(rc2)(model, x, p, y19, 0.5, mask, lo, up)
    torch.manual_seed(1)
    d = apgd_restarts(model, x, p, y19, 0.5, 4, mask, lo, up, restarts=2)
    assert torch.equal(c, d)
    with pytest.raises(ValueError):
        make_eval_attack({**rc, "eval_attack": {"method": "fgsm"}})


def test_curve_returns_per_window_outputs_and_leaves_benign_windows_alone(setup):
    cfg, wd, model, starts = setup
    out, arrays = robustness_curve(model, wd, _with_attack(cfg, method="apgd", steps=4, restarts=1),
                                   torch.device("cpu"), starts, LOG, seed=7)
    assert set(out) == set(arrays) == {"0.0", "0.1", "0.5"}
    n = len(starts)
    for a in arrays.values():
        assert a["p_label19"].shape == (n, wd.hierarchy.n("label19")) and a["y_label2"].shape == (n,)
    benign = arrays["0.0"]["y_label2"] == 0
    assert benign.any()
    for e in ("0.1", "0.5"):                                       # benign windows are never perturbed
        assert np.array_equal(arrays[e]["p_label19"][benign], arrays["0.0"]["p_label19"][benign])


def test_resumed_curve_equals_uninterrupted_curve(setup):
    cfg, wd, model, starts = setup
    c = _with_attack(cfg, method="apgd", steps=4, restarts=2)
    full, full_arr = robustness_curve(model, wd, c, torch.device("cpu"), starts, LOG, seed=7)
    torch.manual_seed(999)                                         # a resumed process starts from another RNG state
    done = {"0.0": (full["0.0"], full_arr["0.0"]), "0.1": (full["0.1"], full_arr["0.1"])}
    seen = []
    part, part_arr = robustness_curve(model, wd, c, torch.device("cpu"), starts, LOG, seed=7, done=done,
                                      on_point=lambda e, m, a: seen.append(e))
    assert seen == ["0.5"]                                         # only the missing eps is attacked
    assert np.array_equal(part_arr["0.5"]["p_label19"], full_arr["0.5"]["p_label19"])


def _run(args):
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, cwd=ROOT)


@pytest.fixture(scope="module")
def smoke_pipeline(tmp_path_factory):
    """Synthetic data, two trained models and a step-06 run with APGD and BiLSTM-DNN pinned to CPU."""
    tmp = tmp_path_factory.mktemp("n1")
    cfg_path = tmp / "n1_smoke.yaml"
    cfg_path.write_text(f"""base: {ROOT / 'configs' / 'smoke.yaml'}
paths:
  ciciomt_csv_dir: {tmp / 'synthetic' / 'CICIoMT2024' / 'WiFi_and_MQTT' / 'attacks' / 'CSV'}
  processed_dir: {tmp / 'processed'}
  results_dir: {tmp / 'results'}
  logs_dir: {tmp / 'logs'}
evaluation:
  seeds: [42]
robustness:
  epsilons: [0.5]
  eval_attack: {{method: apgd, steps: 4, restarts: 2}}
  cpu_models: [bilstm_dnn]
  transfer_matrix: false
""")
    c = ["--config", str(cfg_path)]
    # synthetic data in the temp folder: data/ in the repository may be a link to real data
    for step in (["scripts/00_make_synthetic.py", "--out", str(tmp / "synthetic")], ["scripts/01_prepare.py", *c],
                 ["scripts/04_train_deep.py", *c, "--models", "trace_moe", "bilstm_dnn", "--regimes", "official"]):
        r = _run(step)
        assert r.returncode == 0, r.stderr[-2000:]
    return tmp, c


def test_step06_writes_curves_predictions_and_cleans_up(smoke_pipeline):
    tmp, c = smoke_pipeline
    r = _run(["scripts/06_robustness.py", *c, "--models", "trace_moe", "bilstm_dnn"])
    assert r.returncode == 0, r.stderr[-2000:]
    for name in ("trace_moe", "bilstm_dnn"):
        d = tmp / "results" / "robustness" / f"{name}_official_T8_seed42"
        z = np.load(d / "curves.npz")
        assert {"clean_0.5_p_label19", "adv_finetuned_0.5_y_label2"} <= set(z.files)
        assert "proba_label19" in np.load(d / "predictions.npz").files     # full clean test set after fine-tuning
    assert not (tmp / "results" / "robustness_partial").exists() or not any((tmp / "results" / "robustness_partial").iterdir())
    assert "bilstm_dnn on cpu" in r.stderr + r.stdout


def test_step06_resumes_from_checkpoints(smoke_pipeline):
    tmp, c = smoke_pipeline
    first = _run(["scripts/06_robustness.py", *c, "--models", "trace_moe", "--seeds", "43",
                  "--stop-after", "clean"])                             # simulates a stop after the clean curve
    assert first.returncode == 0, first.stderr[-2000:]
    part = tmp / "results" / "robustness_partial" / "trace_moe_official_T8_seed43"
    assert (part / "clean_0.5.npz").exists() and not (tmp / "results" / "robustness" / "trace_moe_official_T8_seed43").exists()
    second = _run(["scripts/06_robustness.py", *c, "--models", "trace_moe", "--seeds", "43"])
    assert second.returncode == 0, second.stderr[-2000:]
    assert "resumed clean eps=0.5" in second.stderr + second.stdout
    assert (tmp / "results" / "robustness" / "trace_moe_official_T8_seed43" / "curves.npz").exists()
