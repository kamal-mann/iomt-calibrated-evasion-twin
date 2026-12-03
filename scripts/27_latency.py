"""Step 27 (paper 2, review response). Inference cost of the detector and the twin, for the edge-gateway claim.

On one seed's per-device data: the detector's latency per window (batch 1) and throughput (batch 256) on the CPU,
with one thread and with the default thread count; the twin's cost per window, split into the state estimate of
each record (gradient-boosted trees on the device's last 16 records) and ‖Δ‖ against the window's profiles; and
the memory each needs (detector weights, twin profiles, state estimator). The state estimate is also timed batched
(one call for many records, e.g. one per device at each tick), per record, for batch sizes 64, 256 and 1024;
--state-batch-only adds that part to an existing latency.json and keeps its other timings.

  python scripts/27_latency.py --config configs/paper2_h5.yaml
Results: results/latency/latency.json
"""
import pickle
import platform
import time
from pathlib import Path

import numpy as np
import torch

from _common import setup
from trace_iomt.models.factory import count_parameters
from trace_iomt.twin import summary_features
from trace_iomt.train import iterate
from trace_iomt.twin_attack import profile_arrays, row_xlog, twinned_test_starts, window_delta_norm
from trace_iomt.twin_setup import SeedData, load_detector
from trace_iomt.utils import load_json, save_json

TAG = "[LATENCY]"


def add(p):
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--windows", type=int, default=1000, help="windows timed at batch size 1")
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--state-batch-only", action="store_true",
                   help="time only the batched state estimate and add it to the existing latency.json")


def _stats_ms(seconds):
    ms = np.asarray(seconds) * 1e3
    return {"median_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95)), "n": int(len(ms))}


@torch.inference_mode()
def detector_latency(model, wd, starts, threads, warmup):
    torch.set_num_threads(threads)
    cpu = torch.device("cpu")
    times = []
    for i, (x, p, _, _) in enumerate(iterate(wd, starts, 1, cpu)):
        t0 = time.perf_counter()
        model(x, p)
        if i >= warmup:
            times.append(time.perf_counter() - t0)
    batch = next(iterate(wd, starts[:256], 256, cpu))
    model(batch[0], batch[1])
    t0 = time.perf_counter()
    reps = 5
    for _ in range(reps):
        model(batch[0], batch[1])
    per_s = reps * len(batch[0]) / (time.perf_counter() - t0)
    return {"threads": threads, "batch1": _stats_ms(times), "batch256_windows_per_s": float(per_s)}


def twin_latency(data, starts, warmup):
    """Per window: T state estimates (one per record, from its last 16 records) and ‖Δ‖ of the window."""
    wd, est = data.wd, data.estimator
    mu, sigma = profile_arrays(wd, data.profiles)
    needed, x64 = row_xlog(data.rows, wd.row_index, starts, wd.T)
    t_state, t_delta = [], []
    for i, s in enumerate(starts):
        rows = s + np.arange(wd.T)
        xlog = x64[np.searchsorted(needed, rows)]
        t0 = time.perf_counter()
        est.predict_rows(xlog)                       # one record's state: what the twin adds per arriving record
        t1 = time.perf_counter()
        window_delta_norm(xlog[None], wd.key_id[rows][None], mu, sigma)
        t2 = time.perf_counter()
        if i >= warmup:
            t_state.append(t1 - t0)
            t_delta.append(t2 - t1)
    return {"state_per_record": _stats_ms(t_state), "delta_per_window": _stats_ms(t_delta)}


def state_batch_latency(data, starts, sizes=(64, 256, 1024), reps=5):
    """Per-record cost of the state estimate when one call scores many records (same summary features as
    predict_rows: mean and std of each record's last w rows), median over reps, and the per-record call as reference."""
    wd, est = data.wd, data.estimator
    needed, x64 = row_xlog(data.rows, wd.row_index, starts, wd.T)
    feats = np.stack([summary_features(x64[np.searchsorted(needed, s + np.arange(wd.T))][-est.w:]) for s in starts])
    single = est.model.predict(feats[:1])
    if single[0] != est.predict_rows(x64[np.searchsorted(needed, starts[0] + np.arange(wd.T))]):
        raise SystemExit(f"{TAG} The batched state estimate differs from predict_rows on the same record: the "
                         f"timings would not describe the same computation. Fix: check summary_features and est.w.")
    out = {}
    for n in sizes:
        x = np.resize(feats, (n, feats.shape[1]))
        est.model.predict(x)
        t = []
        for _ in range(reps):
            t0 = time.perf_counter()
            est.model.predict(x)
            t.append(time.perf_counter() - t0)
        out[str(n)] = {"per_record_ms": float(np.median(t) * 1e3 / n), "per_call_ms": float(np.median(t) * 1e3)}
    return out


def main():
    args, cfg, log = setup("Latency", "27_latency", add)
    data = SeedData(cfg, args.seed, log)
    out = Path(cfg["paths"]["results_dir"]) / "latency"
    if args.state_batch_only:
        res = load_json(out / "latency.json")
        starts = twinned_test_starts(data.wd, data.twinned, args.windows + args.warmup, args.seed)
        res["twin"]["state_batched"] = state_batch_latency(data, starts)
        save_json(res, out / "latency.json")
        for n, v in res["twin"]["state_batched"].items():
            log.info(f"{TAG} twin state estimate, {n} records per call: {v['per_record_ms']:.4f} ms per record")
        return
    model, _ = load_detector(cfg, args.seed, data.wd, torch.device("cpu"))
    starts = twinned_test_starts(data.wd, data.twinned, args.windows + args.warmup, args.seed)
    det = [detector_latency(model, data.wd, starts, t, args.warmup) for t in (1, torch.get_num_threads())]
    tw = twin_latency(data, starts, args.warmup)
    n_params = count_parameters(model)
    res = {"seed": args.seed, "machine": platform.platform(), "processor": platform.processor() or platform.machine(),
           "torch": torch.__version__, "detector": det,
           "detector_parameters": int(n_params), "detector_weights_mb": float(n_params * 4 / 2**20),
           "twin": tw, "twin_profiles": len(data.profiles.profiles),
           "twin_profiles_kb": float(sum(p.mu.nbytes + p.sigma.nbytes for p in data.profiles.profiles.values()) / 2**10),
           "state_estimator_kb": float(len(pickle.dumps(data.estimator)) / 2**10)}
    res["twin"]["state_batched"] = state_batch_latency(data, starts)
    out.mkdir(parents=True, exist_ok=True)
    save_json(res, out / "latency.json")
    for d in det:
        log.info(f"{TAG} detector, {d['threads']} CPU thread(s): {d['batch1']['median_ms']:.2f} ms per window "
                 f"(p95 {d['batch1']['p95_ms']:.2f}); {d['batch256_windows_per_s']:.0f} windows/s at batch 256")
    log.info(f"{TAG} twin: state {tw['state_per_record']['median_ms']:.3f} ms per record, ‖Δ‖ "
             f"{tw['delta_per_window']['median_ms']:.3f} ms per window; detector {res['detector_weights_mb']:.2f} MB, "
             f"profiles {res['twin_profiles_kb']:.1f} KB, estimator {res['state_estimator_kb']:.0f} KB")


if __name__ == "__main__":
    main()
