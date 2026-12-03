"""Verdict statistics for paper 2 (PROTOCOL.md §3): macro-F1, bootstraps, four-tier scheme, H4 and H8 rules.
python -m pytest -q tests/test_verdicts.py"""
import numpy as np
import pytest
from sklearn.metrics import f1_score

from trace_iomt.verdicts import (auc_robustness, confusion, h4_verdict, h8_verdict, macro_f1, paired_cm_bootstrap,
                                 stratified_indices, tier)


def test_macro_f1_matches_sklearn_incl_absent_classes():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, 400)                 # classes 5 and 6 never occur in y
    p = rng.integers(0, 6, 400)                 # class 6 never predicted either
    ref = f1_score(y, p, labels=np.arange(7), average="macro", zero_division=0)
    assert macro_f1(confusion(y, p, 7)) == pytest.approx(ref)


def test_macro_f1_on_a_batch_of_confusion_matrices():
    rng = np.random.default_rng(1)
    cms = np.stack([confusion(rng.integers(0, 4, 100), rng.integers(0, 4, 100), 4) for _ in range(3)])
    assert np.allclose(macro_f1(cms), [macro_f1(c) for c in cms])


@pytest.mark.parametrize("d,lo,hi,expected", [(0.05, 0.03, 0.07, "SUPPORTED (strong)"),
                                               (0.03, 0.01, 0.05, "SUPPORTED (preliminary)"),
                                               (0.01, -0.01, 0.03, "INCONCLUSIVE"),
                                               (-0.02, -0.04, 0.019, "NOT SUPPORTED")])
def test_four_tier_scheme(d, lo, hi, expected):
    assert tier(d, lo, hi, margin=0.02) == expected


def test_auc_robustness_is_normalised_trapezoid():
    eps = [0.0, 0.05, 0.1, 0.25, 0.5]
    assert auc_robustness(eps, [0.8] * 5) == pytest.approx(0.8)
    assert auc_robustness(eps, [1.0, 1.0, 1.0, 1.0, 0.0]) == pytest.approx((0.25 + 0.125) / 0.5)


def test_stratified_indices_keep_class_counts():
    y = np.array([0] * 7 + [1] * 3 + [2] * 5)
    idx = stratified_indices(y, np.random.default_rng(2), 4)
    assert idx.shape == (4, len(y))
    for row in idx:
        assert np.array_equal(np.bincount(y[row], minlength=3), np.bincount(y, minlength=3))


def test_paired_bootstrap_point_and_spread_match_window_resampling():
    rng = np.random.default_rng(3)
    n, k = 3000, 4
    y = rng.integers(0, k, n)
    before = np.where(rng.random(n) < 0.8, y, rng.integers(0, k, n))
    after = np.where(rng.random(n) < 0.75, y, rng.integers(0, k, n))
    cb, ca = paired_cm_bootstrap(y, before, after, k, np.random.default_rng(4), 4000)
    diff_multi = macro_f1(ca) - macro_f1(cb)
    idx = stratified_indices(y, np.random.default_rng(5), 4000)
    diff_win = np.array([macro_f1(confusion(y[i], after[i], k)) - macro_f1(confusion(y[i], before[i], k)) for i in idx])
    assert diff_multi.mean() == pytest.approx(diff_win.mean(), abs=0.002)
    assert diff_multi.std() == pytest.approx(diff_win.std(), rel=0.1)
    assert np.array_equal(cb.sum(axis=(1, 2)), np.full(4000, n))       # every resample keeps n windows


def test_h4_rule():
    lower = {"a": (0.01, -0.03), "b": (0.02, -0.02), "c": (0.04, -0.01)}         # (Holm p, mean difference)
    assert h4_verdict(lower) == "SUPPORTED (strong)"
    assert h4_verdict({**lower, "c": (0.30, -0.01)}) == "SUPPORTED (preliminary)"
    assert h4_verdict({**lower, "c": (0.01, 0.02)}) == "NOT SUPPORTED"
    assert h4_verdict({**lower, "c": (0.40, 0.01)}) == "INCONCLUSIVE"


def test_h8_rule():
    # per seed: (ASR TRACE-MoE, ASR best baseline, ASR dense expert)
    assert h8_verdict([(0.10, 0.08, 0.08)] * 3 + [(0.10, 0.08, 0.10)] * 2)["verdict"] == "SUPPORTED"
    assert h8_verdict([(0.10, 0.08, 0.095)] * 5)["verdict"] == "NOT SUPPORTED"
    na = h8_verdict([(0.08, 0.09, 0.07)] * 3 + [(0.10, 0.08, 0.08)] * 2)
    assert na["verdict"] == "NOT APPLICABLE" and na["n_gap_le_0"] == 3


def test_step22_end_to_end(tmp_path):
    import json
    import subprocess
    import sys
    from test_smoke import ROOT
    cfg_path = tmp_path / "v.yaml"
    cfg_path.write_text(f"""base: {ROOT / 'configs' / 'smoke.yaml'}
paths:
  ciciomt_csv_dir: {tmp_path / 'synthetic' / 'CICIoMT2024' / 'WiFi_and_MQTT' / 'attacks' / 'CSV'}
  processed_dir: {tmp_path / 'processed'}
  results_dir: {tmp_path / 'results'}
  logs_dir: {tmp_path / 'logs'}
evaluation:
  seeds: [42]
robustness:
  epsilons: [0.05, 0.1, 0.25, 0.5]
  eval_attack: {{method: apgd, steps: 3, restarts: 1}}
  transfer_matrix: false
  routing: {{eps: 0.25, dense_variant: dense_expert}}
""")
    c = ["--config", str(cfg_path)]
    for step in (["scripts/00_make_synthetic.py", "--out", str(tmp_path / "synthetic")], ["scripts/01_prepare.py", *c],
                 ["scripts/04_train_deep.py", *c, "--regimes", "official"], ["scripts/06_robustness.py", *c],
                 ["scripts/21_routing.py", *c], ["scripts/22_verdicts.py", *c, "--boot", "60", "--chunk", "30"]):
        r = subprocess.run([sys.executable, *step], capture_output=True, text=True, cwd=ROOT)
        assert r.returncode == 0, (step[0], r.stderr[-2000:])
    res = json.loads((tmp_path / "results" / "verdicts" / "verdicts.json").read_text())
    # saved probabilities are float16, so near-ties can flip a prediction; small synthetic models have many
    assert res["checks"]["max_abs_diff_macro_f1"] < 5e-3
    for h in ("H1", "H2", "H3", "H4", "H8"):
        assert res[h]["verdict"]
    assert (tmp_path / "results" / "verdicts" / "summary.md").read_text().startswith("# Paper 2: verdicts")
