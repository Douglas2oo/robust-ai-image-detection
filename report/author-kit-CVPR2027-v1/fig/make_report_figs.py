"""Print-size vector figures for the CVPR-style report.

Same data as the slide figures fig3 and fig4b, redrawn at the size they are
printed so that text stays legible: full text width (6.875 in) for the JPEG
figure and one column (3.25 in) for the direction figure. Labels use the
report's system names. PNG at 600 dpi, because the report's .gitignore
excludes PDF files other than main.pdf.

Inputs come from the server export: clip_results/final_with_ext/summary.csv
and clip_runs/clip_noaug_dsp/dsp_analysis.json.

usage: python make_report_figs.py <export dir> <report fig dir>
"""
import json
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

EXPORT, OUT = Path(sys.argv[1]), Path(sys.argv[2])

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
COL = {"clip_noaug": "#2a78d6", "clip_aug": "#eb6834", "clip_noaug_dsp-jpeg": "#1baf7a",
       "random": "#b5b3ac", "real": "#7a7974", "light": "#9ec5f4"}
NAME = {"clip_noaug": "C0", "clip_aug": "C1", "clip_noaug_dsp-jpeg": "DSP-JPEG"}

plt.rcParams.update({
    "font.family": ["Liberation Sans"], "font.size": 7, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.titlesize": 7, "axes.titlelocation": "left", "axes.titlepad": 3,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.axisbelow": True, "legend.frameon": False,
    "pdf.fonttype": 42, "axes.unicode_minus": False,
})


def r1(x):
    return str(Decimal(f"{float(x):.8f}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


S = pd.read_csv(EXPORT / "clip_results/final_with_ext/summary.csv")
S["real_acc_mean"] = 2 * S.bal_acc_mean - S.recall_mean
D = json.load(open(EXPORT / "clip_runs/clip_noaug_dsp/dsp_analysis.json"))


def v(cfg, test, pert="clean", m="bal_acc_mean"):
    return 100 * float(S[(S.config == cfg) & (S.test == test) & (S.perturb == pert)][m].iloc[0])


def spread(ys, gap):
    """Shift end labels apart vertically so that none overlap."""
    order = np.argsort(ys)
    pos = np.array(ys, float)[order]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    out = np.empty_like(pos)
    out[order] = pos - (pos.mean() - np.mean(ys)) * 0  # keep lowest label in place
    return out


# ---- JPEG failure and recovery: full text width ----
cfgs = ["clip_noaug", "clip_aug", "clip_noaug_dsp-jpeg"]
q = ["clean", "jpeg90", "jpeg70", "jpeg50"]
fig, axes = plt.subplots(1, 3, figsize=(6.875, 1.62), gridspec_kw={"width_ratios": [1, 1, 0.78]})
for ax, t, ttl in zip(axes[:2], ["sd14", "unseen_macro"], ["SD1.4 (seen)", "Mean of four unseen generators"]):
    ends = []
    for c in cfgs:
        ys = [v(c, t, p) for p in q]
        ax.plot(range(4), ys, color=COL[c], lw=1.3, marker="o", ms=3.2, mec="white", mew=0.6, zorder=3)
        ends.append(ys[-1])
    for c, y, yl in zip(cfgs, ends, spread(ends, 4.2)):
        ax.text(3.13, yl, r1(y), color=INK2, va="center", fontsize=6.2)
    ax.set_xticks(range(4)); ax.set_xticklabels(["Clean", "90", "70", "50"])
    ax.set_xlim(-0.2, 3.62); ax.set_ylim(55, 100); ax.set_yticks(range(60, 101, 10))
    ax.set_xlabel("JPEG quality", labelpad=1.5)
    ax.set_title(ttl)
axes[0].set_ylabel("BA (%)", labelpad=1.5)
h = [Line2D([], [], color=COL[c], lw=1.3, marker="o", ms=3.2, mec="white", mew=0.6) for c in cfgs]
axes[0].legend(h, [NAME[c] for c in cfgs], loc="lower left", ncol=1, handlelength=1.6,
               borderaxespad=0.2, labelspacing=0.3)
ax = axes[2]
x = np.arange(2)
ra = [v("clip_noaug", "sd14", p, "real_acc_mean") for p in ("clean", "jpeg50")]
rc = [v("clip_noaug", "sd14", p, "recall_mean") for p in ("clean", "jpeg50")]
for off, vals, col in ((-0.18, ra, COL["real"]), (0.18, rc, COL["clip_noaug"])):
    ax.bar(x + off, vals, 0.34, color=col, edgecolor="white", lw=0.6, zorder=3)
    for xx, val in zip(x + off, vals):
        ax.text(xx, val + 1.5, r1(val), ha="center", va="bottom", fontsize=6, color=INK2)
ax.set_xticks(x); ax.set_xticklabels(["Clean", "JPEG50"]); ax.tick_params(axis="x", length=0)
ax.set_ylim(0, 125); ax.set_yticks(range(0, 101, 25)); ax.set_ylabel("%", labelpad=1.5)
ax.set_title("C0 on SD1.4")
hb = [plt.Rectangle((0, 0), 1, 1, color=COL["real"]), plt.Rectangle((0, 0), 1, 1, color=COL["clip_noaug"])]
ax.legend(hb, ["Real accuracy", "Generated recall"], loc="upper center", ncol=2, handlelength=1.0,
          handleheight=0.8, columnspacing=0.8, borderaxespad=0.1)
fig.tight_layout(pad=0.25, w_pad=1.2)
fig.savefig(OUT / "jpeg_robustness.png", dpi=600)
plt.close(fig)

# ---- direction diagnostics: one column ----
fig, axes = plt.subplots(1, 2, figsize=(3.25, 1.55), gridspec_kw={"width_ratios": [1.1, 1]})
ax = axes[0]
au = [100 * a for a in D["label_auroc_along_direction"][:8]]
ax.bar(range(1, 9), au, 0.62, color=[COL["clip_noaug"]] * 3 + [COL["light"]] * 5, edgecolor="white", lw=0.5, zorder=3)
for i, a in enumerate(au[:3]):
    ax.text(i + 1, a - 1.2, r1(a), ha="center", va="top", rotation=90, fontsize=5.8, color="white")
ax.axhline(50, color=MUTED, ls="--", lw=0.6)
ax.set_ylim(40, 85); ax.set_xticks(range(1, 9)); ax.tick_params(axis="x", length=0)
ax.set_xlabel("Direction rank", labelpad=1.5); ax.set_ylabel("Label AUROC (%)", labelpad=1.5)
ax = axes[1]
he, rr = D["head_weight_energy_in_subspace"], D["random_subspace_reference"]
series = [("C0", COL["clip_noaug"], [100 * he["clip_noaug"][k] for k in ("2", "8")]),
          ("C1", COL["clip_aug"], [100 * he["clip_aug"][k] for k in ("2", "8")]),
          ("Random", COL["random"], [100 * rr[k] for k in ("2", "8")])]
x = np.arange(2)
w = 0.26
for i, (lab, col, vals) in enumerate(series):
    xs = x + (i - 1) * w
    ax.bar(xs, vals, w, color=col, edgecolor="white", lw=0.5, zorder=3, label=lab)
    for xx, val in zip(xs, vals):
        ax.text(xx, val + 0.2, f"{val:.2f}" if val < 1 else r1(val), ha="center", va="bottom",
                fontsize=5.2, color=INK2)
ax.set_xticks(x); ax.set_xticklabels(["k = 2", "k = 8"]); ax.tick_params(axis="x", length=0)
ax.set_ylim(0, 13); ax.set_ylabel("Weight energy (%)", labelpad=1.5)
ax.legend(loc="upper left", handlelength=0.9, handleheight=0.7, borderaxespad=0.1, labelspacing=0.25)
fig.tight_layout(pad=0.2, w_pad=0.8)
fig.savefig(OUT / "direction_evidence.png", dpi=600)
plt.close(fig)
print("wrote", OUT / "jpeg_robustness.png", OUT / "direction_evidence.png")
