"""Per-device data, fitted twin and detector for the twin experiments of paper 2 (H5-H7).

One seed's data: the per-device rows of scripts/14_pcap_extract.py, at most twin.cap consecutive rows per
(capture, device) (a seed-dependent block), the twin fitted from benign training rows only, and the windows with
the twin's per-row deviation attached (mode device_state). The detector is TRACE-MoE trained on these windows
without twin input; its runs live in results/twin/ under the tag "device". Paths in the twin block of the config
are relative to the repository root.
"""
from pathlib import Path

import torch

from . import twin_data
from .experiment import latest_run_dir, run_name
from .models import build_model
from .utils import set_seed

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = "twin"
DETECTOR_TAG = "device"
TAG = "[TWIN_SETUP]"


def project_path(p):
    return Path(p) if Path(p).is_absolute() else ROOT / p


def detector_cfg(cfg):
    """Model config of the per-device detector: the twin block is present but takes no input (as trained)."""
    tw = {"inputs": None, "n_inputs": twin_data.TWIN_INPUT_DIM, "hidden": cfg["twin"]["mlp_hidden"]}
    return {**cfg, "model": {**cfg["model"], "name": "trace_moe", "twin": tw}}


class SeedData:
    """Per-device rows, fitted twin and windows of one seed."""

    def __init__(self, cfg, seed, log):
        tc = cfg["twin"]
        self.cfg = {**cfg, "train": {**cfg["train"], "seed": seed}}
        rows_dir, devices = project_path(tc["rows_dir"]), project_path(tc["devices"])
        set_seed(seed)
        self.rows = twin_data.apply_labels(twin_data.load_attack_rows(rows_dir, tc["cap"], seed, log), tc["labels"])
        profiling = twin_data.load_profiling_rows(rows_dir)
        val_tail = float(cfg["data"].get("val_tail_fraction", 0.15))
        self.twinned = twin_data.twinned_devices(devices)
        self.profiles, self.estimator, self.fit_report = twin_data.fit_twin(
            profiling, self.rows, self.twinned, val_tail, tc["min_support"], tc["shrinkage"], seed, log)
        self.wd = twin_data.build_twin_windowed(self.cfg, self.rows, self.profiles, self.estimator,
                                                "device_state", seed, log)
        self.wd.report["twin"]["fit"] = self.fit_report


def detector_run_dir(cfg, seed):
    return latest_run_dir(cfg, EXPERIMENT, run_name("trace_moe", "official", cfg["windows"]["length"], DETECTOR_TAG, seed))


def load_detector(cfg, seed, wd, device):
    d = detector_run_dir(cfg, seed)
    if d is None or not (d / "model.pt").exists():
        raise SystemExit(f"{TAG} No per-device detector for seed {seed} in results/{EXPERIMENT}/ (looked for "
                         f"{run_name('trace_moe', 'official', cfg['windows']['length'], DETECTOR_TAG, seed)}/model.pt): "
                         f"the twin experiments attack it. Fix: run scripts/import_inputs.sh, which imports it.")
    model = build_model("trace_moe", len(wd.features), wd.hierarchy, detector_cfg(cfg)["model"])
    model.load_state_dict(torch.load(d / "model.pt", map_location="cpu"))
    return model.to(device).eval(), d
