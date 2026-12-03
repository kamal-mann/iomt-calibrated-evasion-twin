"""Fig. 2 (attack calibration, seed 42): fine-tuned 19-class macro-F1 under the earlier single-start PGD and under
the calibrated APGD, same windows and seed. Every value comes from the calibration CSVs given.
python -I tools/make_fig2.py <pgd_csv> <pgd_setting> <apgd_csv> <apgd_setting> <out.pdf>
Palette (reference categorical slots 1-2) validated with the dataviz skill's validate_palette.js (all checks pass)."""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

MODELS = [("trace_moe", "TRACE-MoE"), ("transformer", "Transformer"), ("tfsage_lite", "TF-SAGE-lite"),
          ("bilstm_dnn", "BiLSTM-DNN")]
COLORS = ("#2a78d6", "#eb6834")
INK, MUTED, GRID = "#2b2b2b", "#6b6b6b", "#e4e4e0"


def values(path, setting):
    d = pd.read_csv(path)
    d = d[(d.setting == setting) & (d.variant == "adv_finetuned")]
    return {(r.model, float(r.eps)): 100 * r.macro_f1_19 for r in d.itertuples()}


def main(pgd_csv, pgd_setting, apgd_csv, apgd_setting, out):
    series = [(f"single-start PGD, 20 steps", values(pgd_csv, pgd_setting)),
              (f"APGD, 200 steps, 10 starts", values(apgd_csv, apgd_setting))]
    plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.edgecolor": MUTED, "axes.linewidth": 0.6})
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.9), sharey=True)
    w, x = 0.38, range(len(MODELS))
    for ax, eps in zip(axes, (0.25, 0.5)):
        for k, (label, v) in enumerate(series):
            ys = [v[(m, eps)] for m, _ in MODELS]
            bars = ax.bar([i + (k - 0.5) * (w + 0.02) for i in x], ys, w, color=COLORS[k], label=label,
                          linewidth=0, zorder=3)
            for b, yv in zip(bars, ys):
                ax.text(b.get_x() + b.get_width() / 2, yv + 1.2, f"{yv:.0f}", ha="center", va="bottom",
                        fontsize=5.5, color=INK)
        ax.set_title(f"$\\epsilon = {eps}$", fontsize=7, color=INK, pad=3)
        ax.set_xticks(list(x), [n for _, n in MODELS], rotation=30, ha="right", fontsize=6, color=INK)
        ax.set_ylim(0, 85)
        ax.grid(axis="y", color=GRID, linewidth=0.5, zorder=0)
        ax.tick_params(axis="both", length=0, colors=MUTED)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("macro-F1 under attack (%)", color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=6,
               bbox_to_anchor=(0.55, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.6)
    fig.savefig(out, bbox_inches="tight")


if __name__ == "__main__":
    main(*sys.argv[1:6])
