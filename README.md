# iomt-calibrated-evasion-twin

Code, pre-registered protocol and result files for the paper

> K. Mann, S. K. Sharma and S. Vasishth, "Calibrated Evasion of IoMT Gateway Intrusion Detectors: A Per-Device
> Digital Twin Makes Evasion Harder," 2026 (under review).

The study attacks compact intrusion detectors at Internet of Medical Things (IoMT) gateways with feature-constrained
evasion, calibrates the evaluation attack by a rule fixed in advance (APGD, 200 steps, 10 restarts), and measures what
a per-device Digital Twin of nominal traffic still detects, including against an attacker who also targets the twin.

## What is here

| Path | Contents |
|---|---|
| `PROTOCOL.md` | Hypotheses H1–H8, exploratory analyses ESA1–ESA7, decision rules and the dated amendments A1–A11, each written before the runs it governs |
| `src/trace_iomt/` | Data loading and windowing, models (TRACE-MoE and baselines), attacks, the per-device twin, statistics |
| `scripts/` | One script per step (below); every script writes its results under `results/` and a log under `logs/` |
| `configs/` | `paper2*.yaml`: the settings of every run reported in the paper; `smoke.yaml`: a quick run on synthetic data |
| `results/` | Metrics, verdicts and summaries (JSON, CSV) of every reported run: every number in the paper's tables and text is in one of these files |
| `paper_tools/` | The scripts that build the paper's tables and figures from `results/` |
| `tests/` | Unit and end-to-end tests (`python -m pytest -q tests`) |

Per-window outputs (`*.npz`) and trained model weights are too large for this repository; they are archived
separately on Zenodo (the record is linked here once published). Three of the paper tools (Figures 3 and 4, and the
stress-test panel of Table 5) read those per-window files.

## Data

CICIoMT2024 (Canadian Institute for Cybersecurity): public, but not redistributed here. Download it from
https://www.unb.ca/cic/datasets/iomt-dataset-2024.html under the dataset's own terms and place it under `data/`.

## Setup

Python 3.12, then `pip install torch==2.15.0` and `pip install -r requirements-tested.txt`.
Tests take about 2.5 minutes on a CPU.

## Steps and where their results are

Run a step with `python scripts/<script> --config configs/<config>`; add `--set train.device=mps` on Apple silicon.

| Step | Script | Config | Protocol | Results |
|---|---|---|---|---|
| Data | `01_prepare.py` | see the script's docstring | §2 | `data/processed/` |
| Per-device records and twin | `12_pcap_scan.py` … `15_twin_build.py` | see the scripts' docstrings | A3 | `data/processed/twin/` |
| Attack calibration | `20_attack_calibration.py` | `paper2.yaml`, `paper2_n0b.yaml`, `paper2_n0c.yaml` | §2, A1, A2 | `results/attack_calibration*/` |
| Hardening (H1–H4) | `06_robustness.py` | `paper2_n1.yaml` | §3, §4 | `results/robustness/` |
| Routing (H8, ESA4) | `21_routing.py` | `paper2_n5.yaml` | §3 | `results/routing/` |
| Verdicts H1–H4, H8 | `22_verdicts.py` | `paper2_n1.yaml` | §3 | `results/verdicts/verdicts.json` |
| Twin under evasion (H5–H7, ESA3, ESA6, ESA7) | `23_twin_evasion.py` (`--stress-all`, `--stress-explore`, `--h7-explore`, `--raw-budget`) | `paper2_h5.yaml` | A3, A4, A7–A9, A11 | `results/twin_evasion/` |
| Transfer (ESA1) | `24_transfer.py` | `paper2_n1.yaml` | A5 | `results/transfer/` |
| Fine-tuning against APGD (ESA5) | `06_robustness.py` | `paper2_esa5.yaml` | A5, A6 | `results/robustness_esa5/` |
| Verdicts H5–H7, ESA tables | `25_twin_verdicts.py` | `paper2_h5.yaml` | A3, A4, A8, A9, A11 | `results/verdicts/twin_verdicts.json` |
| Threshold sensitivity | `26_threshold_sensitivity.py` | `paper2_h5.yaml` | A10 | `results/verdicts/threshold_sensitivity.json` |
| Inference cost | `27_latency.py` | `paper2_h5.yaml` | A10 | `results/latency/latency.json` |

The detectors attacked in these steps are trained with `04_train_deep.py` (and `05_ablation.py` for the dense
expert); `scripts/import_inputs.sh` copies a set of trained detectors into `results/` and records their SHA-256 in
`results/INPUTS_SHA256.txt`.

## Licence and citation

MIT licence with a citation requirement, see `LICENSE`.
