"""Routing analyses for paper 2, step N5: dense expert under attack (H8) and router flips (ESA4).
python -m pytest -q tests/test_routing.py"""
import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from trace_iomt.attacks import (_benign19, _curve_point, attack_eval_starts, constraint_tensors, make_eval_attack,
                                route_flip_summary, routing_point)
from trace_iomt.config import load_config
from trace_iomt.data.windows import build_windowed
from trace_iomt.models.factory import build_model

from test_smoke import ROOT, _toy_frame


@pytest.fixture(scope="module")
def setup():
    cfg = load_config(ROOT / "configs" / "smoke.yaml")
    cfg["robustness"]["eval_attack"] = {"method": "apgd", "steps": 4, "restarts": 2}
    wd = build_windowed(_toy_frame(), cfg, regime="official", T=8)
    torch.manual_seed(0)
    model = build_model("trace_moe", len(wd.features), wd.hierarchy, cfg["model"]).eval()
    starts = attack_eval_starts(wd, 200, 42, wd.hierarchy.index("label19")["Benign"])
    consts = constraint_tensors(wd, cfg["robustness"]["mutable_features"], torch.device("cpu"))
    return cfg, wd, model, starts, consts


def test_routing_point_reproduces_the_curve_attack_with_the_same_seed(setup):
    cfg, wd, model, starts, consts = setup
    attack, b19, cpu = make_eval_attack(cfg["robustness"]), _benign19(wd), torch.device("cpu")
    torch.manual_seed(4211)
    _, curve = _curve_point(model, wd, cfg, cpu, starts, 0.5, attack, consts, b19, None)
    torch.manual_seed(4211)
    routes = routing_point(model, wd, cpu, starts, 0.5, attack, consts, b19)
    assert np.array_equal(routes["p_label2"], curve["p_label2"])         # the same adversarial windows as N1


def test_benign_windows_keep_their_route_and_evaded_means_called_benign(setup):
    cfg, wd, model, starts, consts = setup
    torch.manual_seed(1)
    r = routing_point(model, wd, torch.device("cpu"), starts, 0.5, make_eval_attack(cfg["robustness"]), consts,
                      _benign19(wd))
    benign = r["y_label2"] == 0
    assert np.array_equal(r["route_clean"][benign], r["route_adv"][benign])
    assert not r["evaded"][benign].any()
    attack = ~benign
    assert np.array_equal(r["evaded"][attack], r["p_label2"][attack].argmax(1) == 0)


def test_route_flip_summary():
    evaded = np.array([1, 1, 1, 0, 0, 0, 0, 0], bool)
    flipped = np.array([1, 1, 0, 1, 0, 0, 0, 0], bool)
    is_attack = np.array([1, 1, 1, 1, 1, 1, 0, 0], bool)
    s = route_flip_summary(evaded, flipped, is_attack)
    assert s["n_evaded"] == 3 and s["n_not_evaded"] == 3                # benign windows are left out
    assert s["flip_rate_evaded"] == pytest.approx(2 / 3)
    assert s["flip_rate_not_evaded"] == pytest.approx(1 / 3)
    assert s["difference"] == pytest.approx(1 / 3)


def _run(args):
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, cwd=ROOT)


def test_step21_end_to_end(tmp_path):
    cfg_path = tmp_path / "n5_smoke.yaml"
    cfg_path.write_text(f"""base: {ROOT / 'configs' / 'smoke.yaml'}
paths:
  ciciomt_csv_dir: {tmp_path / 'synthetic' / 'CICIoMT2024' / 'WiFi_and_MQTT' / 'attacks' / 'CSV'}
  processed_dir: {tmp_path / 'processed'}
  results_dir: {tmp_path / 'results'}
  logs_dir: {tmp_path / 'logs'}
evaluation:
  seeds: [42]
robustness:
  epsilons: [0.25, 0.5]
  eval_attack: {{method: apgd, steps: 4, restarts: 2}}
  transfer_matrix: false
  routing: {{eps: 0.25, dense_variant: dense_expert}}
""")
    c = ["--config", str(cfg_path)]
    for step in (["scripts/00_make_synthetic.py", "--out", str(tmp_path / "synthetic")], ["scripts/01_prepare.py", *c],
                 ["scripts/04_train_deep.py", *c, "--models", "trace_moe", "--regimes", "official"],
                 ["scripts/06_robustness.py", *c, "--models", "trace_moe"],
                 ["scripts/21_routing.py", *c]):
        r = _run(step)
        assert r.returncode == 0, (step[0], r.stderr[-2000:])
    out = tmp_path / "results" / "routing"
    h8 = json.loads((out / "h8_dense_expert_seed42" / "metrics.json").read_text())
    assert set(h8["curves"]["adv_finetuned"]) == {"0.0", "0.25"} and h8["eps"] == 0.25
    esa4 = json.loads((out / "esa4_trace_moe_seed42" / "summary.json").read_text())
    assert esa4["agreement_with_n1"] == pytest.approx(1.0)              # CPU: the re-attack equals N1 exactly
    assert {"flip_rate_evaded", "flip_rate_not_evaded"} <= set(esa4)
    again = _run(["scripts/21_routing.py", *c])
    assert again.returncode == 0 and "already done" in again.stderr + again.stdout
