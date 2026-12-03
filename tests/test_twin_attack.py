"""H5 on the per-device data (paper 2, PROTOCOL.md A3): twin deviation of attacked windows, the H5 quantity, step 23.
python -m pytest -q tests/test_twin_attack.py"""
import json
import logging
import subprocess
import sys

import numpy as np
import pytest
import torch

from trace_iomt.attacks import _benign19, apgd, constraint_tensors, default_objective, make_eval_attack
from trace_iomt.config import load_config
from trace_iomt.experiment import run_deep
from trace_iomt.models.factory import build_model
from trace_iomt.pcapfeat import FEATURES
from trace_iomt.twin_attack import (TwinObjective, device_thresholds, evasion_point, h5_bootstrap, h5_difference,
                                    h6_detection, perturbed_xlog, profile_arrays, row_xlog, twin_aware_point,
                                    twinned_test_starts, window_delta_norm)
from trace_iomt.twin_setup import SeedData, detector_cfg

from test_smoke import ROOT
from test_twin_data import device_rows, write

LOG = logging.getLogger("test_twin_attack")
NF = len(FEATURES)


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("twin") / "device"
    write(root, "train", "Benign_train", [device_rows(160, "cam", 5, "train", "Benign"),
                                           device_rows(80, "mac:20:7b", 20, "train", "Benign", seed=1)])
    write(root, "train", "TCP_IP-DDoS-ICMP1_train", [device_rows(120, "cam", 40, "train", "TCP_IP-DDoS-ICMP", seed=2)])
    write(root, "test", "Benign_test", [device_rows(80, "cam", 5, "test", "Benign", seed=5),
                                         device_rows(40, "mac:20:7b", 20, "test", "Benign", seed=6)])
    write(root, "test", "TCP_IP-DDoS-ICMP1_test", [device_rows(80, "cam", 40, "test", "TCP_IP-DDoS-ICMP", seed=3)])
    prof = device_rows(300, "cam", 5, "profiling", "Benign", seed=4)
    prof["state"] = "Idle"
    write(root, "profiling", "Idle", [prof])
    (root.parent / "devices.json").write_text(json.dumps({"devices": ["cam"]}))
    return root


def _cfg_yaml(tree, results):
    return f"""base: {ROOT / 'configs' / 'default.yaml'}
paths: {{results_dir: {results}, logs_dir: {results.parent / 'logs'}}}
windows: {{length: 4, stride_train: 2, stride_val: 4, stride_eval: 1, max_windows_per_class_train: 400}}
data: {{drop_exact_duplicates: false}}
model: {{d_model: 32, ff_dim: 64, n_heads: 2, n_layers: 1}}
train: {{epochs: 2, patience: 1, batch_size: 64, device: cpu}}
evaluation: {{seeds: [42]}}
robustness:
  eval_attack: {{method: apgd, steps: 4, restarts: 1}}
  max_eval_windows: 400
twin: {{rows_dir: {tree}, devices: {tree.parent / 'devices.json'}, labels: file, cap: 1000, min_support: 50,
        shrinkage: 0, mlp_hidden: 8, eps: [0.25], gate_seed: 42, gate_eps: 0.25, gate_margin: -0.05,
        h6_quantile: 0.99, h6_min_val_windows: 100, h7_lambdas: [0.01, 1], h7_eps: 0.25, stress_lambdas: [1], threshold_rules: [100, 5, null], raw_lambdas: [1], raw_iqr_windows: 500}}
"""


@pytest.fixture(scope="module")
def data(tree, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cfg")
    (tmp / "c.yaml").write_text(_cfg_yaml(tree, tmp / "results"))
    cfg = load_config(tmp / "c.yaml")
    return cfg, SeedData(cfg, 42, LOG)


def test_unperturbed_delta_equals_the_twins_own_window_deviation(data):
    _, d = data
    wd = d.wd
    st = wd.starts["test"]
    rows = st[:, None] + np.arange(wd.T)
    mu, sigma = profile_arrays(wd, d.profiles)
    needed, x64 = row_xlog(d.rows, wd.row_index, st, wd.T)
    xlog = x64[np.searchsorted(needed, rows)]
    assert np.allclose(xlog, wd.xlog[rows], atol=1e-5)             # the float64 rows are the stored rows
    ours = window_delta_norm(perturbed_xlog(xlog, np.zeros(xlog.shape), np.ones(NF)), wd.key_id[rows], mu, sigma)
    ref = wd.ctx[rows][..., :NF].mean(axis=1).mean(axis=1)
    assert np.allclose(ours, ref, rtol=1e-4, atol=1e-4)


def test_perturbed_xlog_moves_raw_values_and_keeps_them_non_negative():
    xlog = np.log1p(np.array([[[4.0, 9.0]]]))
    out = perturbed_xlog(xlog, np.array([[[0.5, -10.0]]]), np.array([2.0, 1.0]))
    assert np.allclose(np.expm1(out), [[[5.0, 0.0]]])               # 4 + 0.5*2; 9 - 10 clipped at 0


def test_twinned_sampler_keeps_only_twinned_hosts(data):
    _, d = data
    wd = d.wd
    st = twinned_test_starts(wd, d.twinned, 400, 42)
    hosts = set(np.asarray(wd.devices)[wd.device_id[st + wd.T - 1]])
    assert hosts == {"cam"} and len(st) > 0


def test_evasion_point_leaves_benign_windows_and_eps0_alone(data):
    cfg, d = data
    wd = d.wd
    torch.manual_seed(0)
    model = build_model("trace_moe", len(wd.features), wd.hierarchy, detector_cfg(cfg)["model"]).eval()
    st = twinned_test_starts(wd, d.twinned, 400, 42)
    mu, sigma = profile_arrays(wd, d.profiles)
    cpu = torch.device("cpu")
    args = (make_eval_attack(cfg["robustness"]), constraint_tensors(wd, cfg["robustness"]["mutable_features"], cpu),
            _benign19(wd), mu, sigma, row_xlog(d.rows, wd.row_index, st, wd.T))
    r0 = evasion_point(model, wd, cpu, st, 0.0, *args)
    assert np.allclose(r0["dn_adv"], r0["dn_clean"])
    r = evasion_point(model, wd, cpu, st, 0.5, *args)
    benign = r["y_label2"] == 0
    assert benign.any() and np.allclose(r["dn_adv"][benign], r["dn_clean"][benign])
    assert not r["evaded"][benign].any()
    assert not np.allclose(r["dn_adv"][~benign], r["dn_clean"][~benign])    # the attack moved attack windows


def _setup_attack(cfg, d):
    wd = d.wd
    torch.manual_seed(0)
    model = build_model("trace_moe", len(wd.features), wd.hierarchy, detector_cfg(cfg)["model"]).eval()
    st = twinned_test_starts(wd, d.twinned, 400, 42)
    mu, sigma = profile_arrays(wd, d.profiles)
    consts = constraint_tensors(wd, cfg["robustness"]["mutable_features"], torch.device("cpu"))
    return model, st, mu, sigma, consts, row_xlog(d.rows, wd.row_index, st, wd.T)


def test_default_objective_changes_nothing(data):
    cfg, d = data
    model, st, mu, sigma, (mask, lo, up), _ = _setup_attack(cfg, d)
    x, p, y = (torch.from_numpy(a) if not isinstance(a, dict) else a for a in d.wd.gather(st[:32]))
    y19 = torch.from_numpy(np.asarray(y["label19"])).long()
    torch.manual_seed(5)
    a = apgd(model, x, p, y19, 0.5, 6, mask, lo, up)
    torch.manual_seed(5)
    b = apgd(model, x, p, y19, 0.5, 6, mask, lo, up, objective=default_objective(y19))
    assert torch.equal(a, b)


def test_twin_objective_delta_matches_numpy_and_large_lambda_hides(data):
    cfg, d = data
    wd = d.wd
    model, st, mu, sigma, consts, xr = _setup_attack(cfg, d)
    needed, x64 = xr
    att = wd.y["label2"][st + wd.T - 1] == 1
    s_att = st[att][:16]
    rows = s_att[:, None] + np.arange(wd.T)
    xlog, key = x64[np.searchsorted(needed, rows)], wd.key_id[rows]
    x0 = torch.from_numpy(wd.gather(s_att)[0])
    obj = TwinObjective(None, x0, xlog, mu[key], sigma[key], wd.scaler.scale_, np.full(len(s_att), 1e9), 1.0)
    ref = window_delta_norm(xlog, key, mu, sigma)
    assert np.allclose(obj.delta_norm(x0).numpy(), ref, rtol=1e-4, atol=1e-3)   # float32 vs float64
    tau = np.full(len(st), 1e9)
    args = (torch.device("cpu"), st, 0.5, consts, _benign19(wd), mu, sigma, xr, tau)
    ea = {"steps": 8, "restarts": 1}
    torch.manual_seed(2)
    weak = twin_aware_point(model, wd, *args, 0.0, ea)
    torch.manual_seed(2)
    strong = twin_aware_point(model, wd, *args, 100.0, ea)
    a = weak["y_label2"] == 1
    assert strong["dn_adv"][a].mean() < weak["dn_adv"][a].mean()       # a large λ keeps ‖Δ‖ lower


def test_device_thresholds_fall_back_to_pooled():
    dn = np.r_[np.arange(200.0), np.arange(10.0)]
    hosts = np.array(["a"] * 200 + ["b"] * 10)
    tau, pooled, n = device_thresholds(dn, hosts, q=0.99, min_windows=100)
    assert n == {"a": 200, "b": 10} and tau["b"] == pooled
    assert tau["a"] == pytest.approx(np.quantile(np.arange(200.0), 0.99))


def test_h6_detection():
    y2 = np.array([1, 1, 1, 1, 0, 0])
    det_clean = np.array([1, 1, 0, 0, 0, 0], bool)
    det_adv = np.array([0, 1, 0, 0, 0, 0], bool)
    dn_clean = np.array([0.1, 0.1, 5.0, 0.1, 0.1, 9.0])
    dn_adv = np.array([5.0, 0.1, 5.0, 0.1, 0.1, 9.0])
    r = h6_detection(y2, det_clean, det_adv, dn_clean, dn_adv, np.full(6, 1.0))
    assert r["detection_clean"] == 0.75 and r["detection_attacked"] == 0.75 and r["d"] == 0.0
    assert r["detector_alone_clean"] == 0.5 and r["detector_alone_attacked"] == 0.25
    assert r["false_alarm_benign"] == 0.5


def test_h5_difference_and_bootstrap():
    rng = np.random.default_rng(0)
    y2 = np.r_[np.zeros(300), np.ones(300)].astype(int)
    y19 = y2.copy()
    clean = np.r_[rng.normal(1, 0.3, 300), rng.normal(3, 0.5, 300)]
    evaded = np.r_[np.zeros(300, bool), rng.random(300) < 0.5]
    same = h5_difference(y2, evaded, clean, clean)
    assert same["d"] == pytest.approx(0.0)
    hidden = clean.copy()
    hidden[evaded] = rng.normal(1, 0.3, evaded.sum())              # the attack hides evaded windows from the twin
    res = h5_difference(y2, evaded, clean, hidden)
    assert res["d"] < -0.3
    boot = h5_bootstrap(y19, y2, evaded, clean, hidden, np.random.default_rng(1), 300)
    assert np.percentile(boot, 97.5) < -0.2


def test_step23_end_to_end(tree, tmp_path):
    results = tmp_path / "results"
    (tmp_path / "c.yaml").write_text(_cfg_yaml(tree, results))
    cfg = load_config(tmp_path / "c.yaml")
    d = SeedData(cfg, 42, LOG)
    run_deep(None, detector_cfg(d.cfg), "trace_moe", "official", 42, "twin", LOG, T=4, tag="device", wd=d.wd)
    r = subprocess.run([sys.executable, "scripts/23_twin_evasion.py", "--config", str(tmp_path / "c.yaml"),
                        "--boot", "100"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    out = results / "twin_evasion" / "seed42"
    check = json.loads((out / "check.json").read_text())
    assert check["test_macro_f1"] == pytest.approx(check["stored_test_macro_f1"], abs=1e-3)
    res = json.loads((out / "eps0.25.json").read_text())
    assert res["delta_check_rel"] < 1e-4 and {"d", "ci", "asr", "n_evaded"} <= set(res)
    gate = json.loads((out / "gate.json").read_text())
    assert set(gate) >= {"passed", "d", "n_evaded"}
    assert "GATE" in r.stderr + r.stdout
    h6 = json.loads((out / "h6.json").read_text())
    assert {"detection_clean", "detection_attacked", "d", "ci", "false_alarm_benign"} <= set(h6)
    h7 = json.loads((out / "h7.json").read_text())
    assert h7["best_lambda"] in (0.01, 1) and {"d", "ci", "asr_twin_aware_vs_twin_gated"} <= set(h7)
    esa3 = json.loads((out / "esa3.json").read_text())
    assert set(esa3["features"]) <= set(FEATURES) and "twin_aware_attack" in esa3
    assert {"false_alarm_detector", "false_alarm_twin", "false_alarm_per_host"} <= set(h6)
    z = __import__("numpy").load(out / "h6.npz")
    ben = z["y_label2"] == 0
    assert abs(z["gate_clean"][ben].mean() - h6["false_alarm_benign"]) < 1e-9    # split adds up to the combined rate
    again = subprocess.run([sys.executable, "scripts/23_twin_evasion.py", "--config", str(tmp_path / "c.yaml"),
                            "--boot", "100", "--redo-h6"], capture_output=True, text=True, cwd=ROOT)
    assert again.returncode == 0 and "already done" in again.stderr + again.stdout
    assert json.loads((out / "h6.json").read_text())["d"] == h6["d"]             # recomputed H6 is identical
    frozen = (out / "h7.json").read_text()
    x = subprocess.run([sys.executable, "scripts/23_twin_evasion.py", "--config", str(tmp_path / "c.yaml"),
                        "--boot", "50", "--h7-explore", "3"], capture_output=True, text=True, cwd=ROOT)
    assert x.returncode == 0, x.stderr[-2000:]
    assert (out / "h7x_lam3.0.npz").exists() and json.loads((out / "h7x.json").read_text())["best_lambda"] == 3.0
    assert (out / "h7.json").read_text() == frozen                                # A7 never touches frozen H7
    v = subprocess.run([sys.executable, "scripts/25_twin_verdicts.py", "--config", str(tmp_path / "c.yaml"),
                        "--boot", "50"], capture_output=True, text=True, cwd=ROOT)
    assert v.returncode == 0, v.stderr[-2000:]
    tv = json.loads((results / "verdicts" / "twin_verdicts.json").read_text())
    assert tv["H6"]["d"] == pytest.approx(h6["d"]) and tv["H6"]["verdict"]          # one seed: the mean is that seed
    assert tv["H7"]["d"] == pytest.approx(h7["d"]) and tv["ESA1"] is None and tv["ESA5"] is None and tv["ESA6"] is None
    h6_before = (out / "h6.json").read_text()
    st = subprocess.run([sys.executable, "scripts/23_twin_evasion.py", "--config", str(tmp_path / "c.yaml"),
                         "--boot", "50", "--stress-all"], capture_output=True, text=True, cwd=ROOT)
    assert st.returncode == 0, st.stderr[-2000:]
    plain = json.loads((out / "stress_plain.json").read_text())
    assert plain["n_mutable"] == len(FEATURES)                                    # A8: every feature mutable
    stress = json.loads((out / "stress.json").read_text())
    assert stress["best_lambda"] == 1 and {"d", "ci", "median_dn_attack_after"} <= set(stress)
    assert (out / "h7.json").read_text() == frozen and (out / "h6.json").read_text() == h6_before
    zs = __import__("numpy").load(out / "stress_plain.npz")
    assert zs["raw_change"].shape[1] == len(FEATURES)
    v2 = subprocess.run([sys.executable, "scripts/25_twin_verdicts.py", "--config", str(tmp_path / "c.yaml"),
                         "--boot", "50"], capture_output=True, text=True, cwd=ROOT)
    assert v2.returncode == 0, v2.stderr[-2000:]
    tv2 = json.loads((results / "verdicts" / "twin_verdicts.json").read_text())
    assert tv2["ESA6"]["d"] == pytest.approx(stress["d"]) and tv2["H7"]["d"] == pytest.approx(h7["d"])
    a8_frozen = (out / "stress.json").read_text()
    sx = subprocess.run([sys.executable, "scripts/23_twin_evasion.py", "--config", str(tmp_path / "c.yaml"),
                         "--boot", "50", "--stress-all", "--stress-explore", "100"], capture_output=True, text=True, cwd=ROOT)
    assert sx.returncode == 0, sx.stderr[-2000:]
    assert (out / "stressx_lam100.0.npz").exists() and json.loads((out / "stressx.json").read_text())["best_lambda"] == 100.0
    assert (out / "stress.json").read_text() == a8_frozen                        # A9 never touches A8
    v3 = subprocess.run([sys.executable, "scripts/25_twin_verdicts.py", "--config", str(tmp_path / "c.yaml"),
                         "--boot", "50"], capture_output=True, text=True, cwd=ROOT)
    assert v3.returncode == 0, v3.stderr[-2000:]
    x = json.loads((results / "verdicts" / "twin_verdicts.json").read_text())["ESA6x"]
    assert set(x["per_seed_rows"][0]["asr_per_lambda"]) == {"1", "100.0"} and "verdict" in x
    ts = subprocess.run([sys.executable, "scripts/26_threshold_sensitivity.py", "--config", str(tmp_path / "c.yaml"),
                         "--boot", "20"], capture_output=True, text=True, cwd=ROOT)
    assert ts.returncode == 0, ts.stderr[-2000:]                                  # includes the frozen-τ check
    sens = json.loads((out / "threshold_sensitivity.json").read_text())
    assert sens["rules"]["min100"]["detection_attacked"] == pytest.approx(h6["detection_attacked"])
    assert sens["rules"]["pooled"]["devices_with_own_tau"] == 0 and len(sens["bootstrap_frozen_rule"]["detection_attacked"]) == 3
    assert (results / "verdicts" / "threshold_sensitivity.json").exists()
    lt = subprocess.run([sys.executable, "scripts/27_latency.py", "--config", str(tmp_path / "c.yaml"),
                         "--windows", "20", "--warmup", "2"], capture_output=True, text=True, cwd=ROOT)
    assert lt.returncode == 0, lt.stderr[-2000:]
    lat = json.loads((results / "latency" / "latency.json").read_text())
    assert lat["detector"][0]["threads"] == 1 and lat["detector"][0]["batch1"]["median_ms"] > 0
    assert lat["twin"]["delta_per_window"]["n"] > 0 and lat["detector_parameters"] > 0
    assert set(lat["twin"]["state_batched"]) == {"64", "256", "1024"}
    before = lat["detector"]
    lb = subprocess.run([sys.executable, "scripts/27_latency.py", "--config", str(tmp_path / "c.yaml"),
                         "--windows", "20", "--warmup", "2", "--state-batch-only"], capture_output=True, text=True, cwd=ROOT)
    assert lb.returncode == 0, lb.stderr[-2000:]
    lat2 = json.loads((results / "latency" / "latency.json").read_text())
    assert lat2["detector"] == before and lat2["twin"]["state_batched"]["256"]["per_record_ms"] > 0   # other timings kept
    rb = subprocess.run([sys.executable, "scripts/23_twin_evasion.py", "--config", str(tmp_path / "c.yaml"),
                         "--boot", "50", "--raw-budget"], capture_output=True, text=True, cwd=ROOT)
    assert rb.returncode == 0, rb.stderr[-2000:]
    rp = json.loads((out / "raw_plain.json").read_text())
    assert all(0 <= v <= 1 for v in rp["budget_ratio"].values()) and {"asr", "gated", "h5"} <= set(rp)
    assert (out / "h7.json").read_text() == frozen and (out / "stress.json").read_text() == a8_frozen
    assert json.loads((out / "raw.json").read_text())["best_lambda"] == 1
    v4 = subprocess.run([sys.executable, "scripts/25_twin_verdicts.py", "--config", str(tmp_path / "c.yaml"),
                         "--boot", "50"], capture_output=True, text=True, cwd=ROOT)
    assert v4.returncode == 0, v4.stderr[-2000:]
    e7 = json.loads((results / "verdicts" / "twin_verdicts.json").read_text())["ESA7"]
    assert "verdict" in e7 and "asr_raw_plain" in e7


def test_threshold_rules_and_bootstrap():
    from trace_iomt.threshold_sensitivity import bootstrap_rates, gated_rates, rule_tau
    import numpy as np
    rng = np.random.default_rng(0)
    hosts_val = np.array(["a"] * 120 + ["b"] * 30)
    dn_val = np.concatenate([rng.normal(1, 0.1, 120), rng.normal(3, 0.1, 30)])
    hosts = np.array(["a", "a", "b", "b"])
    t100, n100 = rule_tau(dn_val, hosts_val, hosts, 0.99, 100)
    t20, n20 = rule_tau(dn_val, hosts_val, hosts, 0.99, 20)
    tp, npool = rule_tau(dn_val, hosts_val, hosts, 0.99, None)
    assert (n100, n20, npool) == (1, 2, 0)
    assert t100[0] < 1.5 and t100[2] == tp[2]                 # b falls back to pooled under the frozen rule
    assert t20[2] > 2.5 and len(set(tp)) == 1                  # b gets its own τ at 20; pooled is one value
    y2 = np.array([0, 1, 0, 1])
    det = np.array([False, False, False, True])
    r = gated_rates(y2, det, det, np.array([2.0, 5.0, 2.0, 0.5]), np.array([2.0, 5.0, 2.0, 0.5]), t20, hosts)
    assert r["false_alarm_twin_per_host"] == {"a": 1.0, "b": 0.0} and r["detection_attacked"] == 1.0
    b = bootstrap_rates(dn_val, hosts_val, hosts, y2, det, det, np.array([2.0, 5.0, 2.0, 0.5]),
                        np.array([2.0, 5.0, 2.0, 0.5]), 0.99, 100, np.random.default_rng(1), 50)
    assert b["tau"]["a"][0] <= b["tau"]["a"][1] <= b["tau"]["a"][2] and len(b["false_alarm_twin"]) == 3


def test_raw_budget_ratio_and_change_of_variables(data):
    """r = min(1, benign IQR / scale); features without benign spread leave the mask; the attack in u = x / r
    moves each feature by at most eps * r, and r = 1 reproduces the plain attack exactly."""
    import numpy as np
    import torch
    from trace_iomt.attacks import apgd_restarts, constraint_tensors
    from trace_iomt.raw_budget import budget_ratio, raw_budget_apgd
    r, m = budget_ratio(np.array([0.0, 1.0, 4.0, 2.0]), np.array([1.0, 2.0, 2.0, 1.0]), np.array([1, 1, 1, 0]))
    assert list(m) == [0, 1, 1, 0] and np.allclose(r, [1.0, 0.5, 1.0, 1.0])
    cfg, d = data
    model, st, _, _, (mask, lower, upper), _ = _setup_attack(cfg, d)
    x, p, yd = (torch.from_numpy(a) if not isinstance(a, dict) else a for a in d.wd.gather(st[:32]))
    y = torch.from_numpy(np.asarray(yd["label19"])).long()
    rr = torch.full((x.shape[-1],), 0.3)
    torch.manual_seed(0)
    xa = raw_budget_apgd(rr, 5, 1)(model, x, p, y, 0.25, mask, lower, upper)
    assert float(((xa - x).abs() - 0.25 * 0.3).max()) <= 1e-5
    torch.manual_seed(0)
    a = raw_budget_apgd(torch.ones(x.shape[-1]), 5, 1)(model, x, p, y, 0.25, mask, lower, upper)
    torch.manual_seed(0)
    b = apgd_restarts(model, x, p, y, 0.25, 5, mask, lower, upper)
    assert torch.allclose(a, b, atol=1e-6)
