"""ESA1 (step 24, transfer) and ESA5 (step 06 with APGD inside fine-tuning) end to end on synthetic data.
python -m pytest -q tests/test_esa.py"""
import json
import subprocess
import sys

import pytest

from test_smoke import ROOT


def _run(args):
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, cwd=ROOT)


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("esa")
    base = f"""base: {ROOT / 'configs' / 'smoke.yaml'}
paths:
  ciciomt_csv_dir: {tmp / 'synthetic' / 'CICIoMT2024' / 'WiFi_and_MQTT' / 'attacks' / 'CSV'}
  processed_dir: {tmp / 'processed'}
  results_dir: {tmp / 'results'}
  logs_dir: {tmp / 'logs'}
evaluation: {{seeds: [42]}}
robustness:
  models: [trace_moe, bilstm_dnn]
  epsilons: [0.25, 0.5]
  transfer_epsilon: 0.25
  eval_attack: {{method: apgd, steps: 3, restarts: 1}}
  cpu_models: [bilstm_dnn]
  transfer_matrix: false
"""
    (tmp / "n1.yaml").write_text(base)
    (tmp / "esa5.yaml").write_text(f"""base: {tmp / 'n1.yaml'}
robustness:
  experiment: robustness_esa5
  models: [trace_moe]
  curves: [adv_finetuned]
  adv_ft_attack: {{method: apgd, steps: 3}}
""")
    c = ["--config", str(tmp / "n1.yaml")]
    for step in (["scripts/00_make_synthetic.py", "--out", str(tmp / "synthetic")], ["scripts/01_prepare.py", *c],
                 ["scripts/04_train_deep.py", *c, "--models", "trace_moe", "bilstm_dnn", "--regimes", "official"],
                 ["scripts/06_robustness.py", *c]):
        r = _run(step)
        assert r.returncode == 0, (step[0], r.stderr[-2000:])
    return tmp


def test_step24_transfer_reproduces_n1_white_box(pipeline):
    r = _run(["scripts/24_transfer.py", "--config", str(pipeline / "n1.yaml")])
    assert r.returncode == 0, r.stderr[-2000:]
    out = pipeline / "results" / "transfer" / "seed42"
    for s in ("trace_moe", "bilstm_dnn"):
        a = json.loads((out / f"{s}_apgd.json").read_text())
        assert a["white_box"] == pytest.approx(a["n1_white_box"])        # N1's windows, reproduced on CPU
        assert set(a["asr"]) == {"trace_moe", "bilstm_dnn", "rf"}
        assert json.loads((out / f"{s}_mifgsm.json").read_text())["n1_white_box"] is None
    again = _run(["scripts/24_transfer.py", "--config", str(pipeline / "n1.yaml")])
    assert again.returncode == 0 and "already done" in again.stderr + again.stdout


def test_esa5_fine_tunes_with_apgd_into_its_own_folder(pipeline):
    r = _run(["scripts/06_robustness.py", "--config", str(pipeline / "esa5.yaml")])
    assert r.returncode == 0, r.stderr[-2000:]
    d = pipeline / "results" / "robustness_esa5" / "trace_moe_official_T8_seed42"
    m = json.loads((d / "metrics.json").read_text())
    assert m["adv_ft_attack"] == {"method": "apgd", "steps": 3} and m["experiment"] == "robustness_esa5"
    assert set(m["curves"]) == {"adv_finetuned"} and set(m["curves"]["adv_finetuned"]) == {"0.0", "0.25", "0.5"}
    n1 = json.loads((pipeline / "results" / "robustness" / "trace_moe_official_T8_seed42" / "metrics.json").read_text())
    assert n1["adv_ft_attack"] == {"method": "pgd"}                     # N1's run is untouched
