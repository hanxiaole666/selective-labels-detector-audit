#!/usr/bin/env python3
"""B6: sign-agreement map with always-positive baseline and cell-level lift."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"


def main():
    d = pd.read_csv(OUT / "out_of_sample_calibration_summary.csv")
    d["sign_agree"] = (np.sign(d.predicted) == np.sign(d.observed)).astype(float)
    d["baseline"] = (d.observed > 0).astype(float)
    g = d.groupby(["coverage", "budget"]).agg(
        sign_agree=("sign_agree", "mean"), baseline=("baseline", "mean"),
        mean_obs=("observed", "mean"), n=("sign_agree", "size")).reset_index()
    g["lift"] = g.sign_agree - g.baseline
    g.to_csv(OUT / "signal_map.csv", index=False)

    for val, name in [("sign_agree", "agreement"), ("lift", "lift")]:
        piv = g.pivot(index="coverage", columns="budget", values=val)
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        im = ax.imshow(piv.to_numpy(), cmap="RdYlGn", vmin=0 if val == "sign_agree" else -0.5,
                       vmax=1 if val == "sign_agree" else 0.5, aspect="auto")
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels([f"{x:.0%}" for x in piv.columns])
        ax.set_xlabel("Budget")
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels([f"{x:.0%}" for x in piv.index])
        ax.set_ylabel("Rule coverage")
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                ax.text(j, i, f"{piv.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
        fig.colorbar(im, ax=ax, label=name)
        ax.set_title(f"Out-of-sample {name}")
        fig.tight_layout()
        fig.savefig(OUT.parent / "figures" / f"fig18_signal_{name}.png", dpi=200)
        plt.close(fig)
    print(g.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
