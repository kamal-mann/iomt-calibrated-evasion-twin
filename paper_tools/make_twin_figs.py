"""Fig. 3 (twin deviation of benign and attack windows, before and after the attacks) and Fig. 4 (twin-aware attack
success vs lambda), from step 23's per-window results and step 25's verdicts. Every value comes from those files.
python -I tools/make_twin_figs.py <results dir> <figures dir>
Palette: reference categorical slots 1-3 plus neutral grey for the benign reference (validated with the dataviz
skill; slot 3 is below 3:1 contrast, so every series also has its own line style and a legend)."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#6b6b6b"
INK, MUTED, GRIDC = "#2b2b2b", "#6b6b6b", "#e4e4e0"
SEEDS = range(42, 47)


def _style(ax):
    ax.grid(color=GRIDC, linewidth=0.5, zorder=0)
    ax.tick_params(length=0, colors=MUTED, labelsize=6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED); ax.spines[side].set_linewidth(0.6)


def fig3(root, out):
    pooled = {k: [] for k in ("benign", "before", "plain", "aware")}
    tau = []
    for s in SEEDS:
        d = root / f"seed{s}"
        h5, aw = np.load(d / "eps0.25.npz"), np.load(d / f"h7_lam{json.load(open(d / 'h7.json'))['best_lambda']}.npz")
        att, ben = h5["y_label2"] == 1, h5["y_label2"] == 0
        pooled["benign"].append(h5["dn_clean"][ben]); pooled["before"].append(h5["dn_clean"][att])
        pooled["plain"].append(h5["dn_adv"][att]); pooled["aware"].append(aw["dn_adv"][aw["y_label2"] == 1])
        tau.append(json.load(open(d / "thresholds.json"))["pooled"])
    series = [("benign windows", "benign", GREY, "-"), ("attack windows, unattacked", "before", BLUE, "-"),
              ("after the plain attack", "plain", ORANGE, "--"), ("after the twin-aware attack", "aware", AQUA, ":")]
    fig, ax = plt.subplots(figsize=(3.45, 2.1))
    for label, key, color, ls in series:
        x = np.sort(np.concatenate(pooled[key]))
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=color, linestyle=ls, linewidth=1.4, label=label, zorder=3)
    ax.axvline(np.mean(tau), color=INK, linewidth=0.7, linestyle=(0, (1, 2)), zorder=2,
               label=f"pooled threshold $\\tau$ = {np.mean(tau):.2f}")
    ax.set_xscale("log")
    ax.set_xlabel("twin deviation $\\|\\Delta\\|$ of the window (log scale)", fontsize=6.5, color=INK)
    ax.set_ylabel("share of windows $\\leq$ value", fontsize=6.5, color=INK)
    _style(ax)
    ax.legend(fontsize=5.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig3_twin_deviation.pdf", bbox_inches="tight")


def fig4(root, verdicts, out):
    v = json.load(open(verdicts))["H7"]["per_seed_rows"]
    lams = sorted(float(l) for l in v[0]["asr_per_lambda"])
    aware = np.array([[r["asr_per_lambda"][str(l) if str(l) in r["asr_per_lambda"] else str(int(l))] for l in lams] for r in v]) * 100
    plain = np.array([r["asr_plain_vs_detector"] for r in v]) * 100
    fig, ax = plt.subplots(figsize=(3.45, 1.9))
    ax.fill_between(lams, aware.min(0), aware.max(0), color=AQUA, alpha=0.18, linewidth=0, zorder=2)
    ax.plot(lams, aware.mean(0), color=AQUA, linewidth=1.4, marker="o", markersize=3,
            label="twin-aware attack vs. detector or twin", zorder=3)
    ax.axhspan(plain.min(), plain.max(), color=ORANGE, alpha=0.15, linewidth=0, zorder=1)
    ax.axhline(plain.mean(), color=ORANGE, linewidth=1.4, linestyle="--", label="plain attack vs. detector alone", zorder=3)
    x7 = root / "seed42" / "h7x.json"
    if x7.exists():                                                   # A7, exploratory (seed 42 only)
        per = json.load(open(x7))["per_lambda"]
        xs = sorted(float(l) for l in per)
        ax.plot(xs, [100 * per[next(k for k in per if float(k) == x)]["asr_twin_gated"] for x in xs], color=BLUE,
                linewidth=1.2, linestyle=":", marker="s", markersize=3, label="larger $\\lambda$, seed 42 (exploratory)", zorder=3)
    ax.set_xscale("log")
    ax.set_ylim(0, 60)
    ax.set_xlabel("weight $\\lambda$ of the twin's deviation in the attack loss", fontsize=6.5, color=INK)
    ax.set_ylabel("ASR at $\\epsilon = 0.25$ (%)", fontsize=6.5, color=INK)
    _style(ax)
    ax.legend(fontsize=5.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig4_twin_aware.pdf", bbox_inches="tight")


if __name__ == "__main__":
    res, figs = Path(sys.argv[1]), Path(sys.argv[2])
    fig3(res / "twin_evasion", figs)
    fig4(res / "twin_evasion", res / "verdicts" / "twin_verdicts.json", figs)
