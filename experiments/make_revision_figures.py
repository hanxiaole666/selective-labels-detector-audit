#!/usr/bin/env python3
"""Generate the four figures required by the IP&M revision."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
RES = ROOT / "results"

plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.25})

# Figure 1: beta scan with MC band.
df = pd.read_csv(RES / "robustness_cost.csv")
d = df[(df.budget == 0.15) & (df.model == "logistic") & (df.rule == "single")]
g = d.groupby("beta").agg(blind=("recall_blind", "mean"), blind_sd=("recall_blind", "std"),
                           overall=("recall_overall", "mean"), overall_sd=("recall_overall", "std")).reset_index()
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.plot(g.beta, g.blind, "o-", color="#B22222", label="Blind recall (model-defined)")
ax.fill_between(g.beta, g.blind - g.blind_sd, g.blind + g.blind_sd, color="#B22222", alpha=0.15)
ax.plot(g.beta, g.overall, "s-", color="#1F4E79", label="Overall recall")
ax.fill_between(g.beta, g.overall - g.overall_sd, g.overall + g.overall_sd, color="#1F4E79", alpha=0.15)
ax.set_xlabel("Fusion weight beta")
ax.set_ylabel("Recall")
ax.set_title("Budget reallocation across the fusion sweep (15% budget, 20 seeds)")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "fig1_beta_scan.png", dpi=200)
plt.close(fig)

# Figure 2: geometric Regions: rule hit, score high, blind.
fig, ax = plt.subplots(figsize=(6.0, 4.4))
ax.add_patch(Rectangle((0, 0), 10, 10, facecolor="white", edgecolor="black"))
ax.add_patch(Rectangle((6.5, 6.5), 3.5, 3.5, color="#F4B183", alpha=0.65, label="Rule hit + score high"))
ax.add_patch(Rectangle((0.5, 0.5), 4.0, 4.0, color="#C00000", alpha=0.35, label="Blind region (r=0, low s)"))
ax.add_patch(Rectangle((6.5, 0.5), 3.5, 5.0, color="#4472C4", alpha=0.35, label="Rule hit, low score"))
ax.axhline(6.5, color="black", lw=1, ls="--")
ax.axvline(6.5, color="black", lw=1, ls="--")
ax.text(8.25, 8.25, "r=1\npriority", ha="center", va="center")
ax.text(2.5, 2.5, "blind", ha="center", va="center", color="white", weight="bold")
ax.text(8.25, 3.0, "r=1, low s", ha="center", va="center")
ax.set_xlim(0, 10); ax.set_ylim(0, 10)
ax.set_xlabel("Model score s (increasing)")
ax.set_ylabel("Rule evidence (schematic)")
ax.set_title("Within-group order is fixed; cross-group boundary moves")
ax.legend(loc="upper left", frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "fig2_geometry.png", dpi=200)
plt.close(fig)

# Figure 3: decision flow.
fig, ax = plt.subplots(figsize=(8.0, 3.2))
ax.axis("off")
boxes = [(0.02, 0.35, 0.18, 0.30, "Own-feature\nstale score"),
         (0.25, 0.35, 0.18, 0.30, "Rule hit\nr(x)"),
         (0.48, 0.35, 0.18, 0.30, "Fusion\npi=s+beta r(1-s)"),
         (0.71, 0.35, 0.18, 0.30, "Budget cutoff\nfrom calibration")]
for x, y, w, h, txt in boxes:
    ax.add_patch(Rectangle((x, y), w, h, facecolor="#D9E2F3", edgecolor="#1F4E79"))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=10)
for i in [0.20, 0.43, 0.66]:
    ax.annotate("", xy=(i + 0.05, 0.5), xytext=(i, 0.5),
                arrowprops=dict(arrowstyle="->", color="black"))
ax.text(0.5, 0.85, "Decision flow: threshold and budget are fixed before test scoring", ha="center", fontsize=12)
fig.tight_layout()
fig.savefig(FIG / "fig3_decision_flow.png", dpi=200)
plt.close(fig)

# Figure 4: expected cost curve.
cost = pd.read_csv(RES / "cost_curve.csv")
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for ratio, d in cost.groupby("cFN_cFP"):
    ax.plot(d.beta, d.cost, marker="o", ms=3, label=f"cFN/cFP={ratio}")
ax.set_xlabel("Fusion weight beta")
ax.set_ylabel("Expected cost per applicant (normalised)")
ax.set_title("Expected cost has a shallow optimum at beta=0.05")
ax.legend(frameon=False, fontsize=8, ncol=2)
fig.tight_layout()
fig.savefig(FIG / "fig4_cost_curve.png", dpi=200)
plt.close(fig)
print("wrote 4 figures")
