#!/usr/bin/env python3
"""X3: paired seed bootstrap CIs for cost components and beta*."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
B = 5000
SEED = 42


def main():
    cost = pd.read_csv(OUT / "cost_nested_selection.csv")
    comps = ["volume_abstention_loss", "calibration_loss", "threshold_loss",
             "priority_weight_loss", "total_loss"]
    rows = []
    rng = np.random.default_rng(SEED)
    for ratio, d in cost.groupby("ratio"):
        rec = {"ratio": ratio}
        idx = np.arange(len(d))
        for c in comps:
            vals = d[c].to_numpy(float)
            boots = np.array([vals[rng.choice(idx, len(idx), replace=True)].mean()
                              for _ in range(B)])
            rec[c] = float(vals.mean())
            rec[c + "_lo"] = float(np.quantile(boots, .025))
            rec[c + "_hi"] = float(np.quantile(boots, .975))
        rows.append(rec)
    cdf = pd.DataFrame(rows)
    cdf.to_csv(OUT / "cost_components_ci.csv", index=False)

    beta = pd.read_csv(OUT / "beta_star_profile.csv")
    grid = np.sort(beta.beta.unique())
    seeds = np.sort(beta.seed.unique())
    draws = []
    for _ in range(B):
        s = rng.choice(seeds, len(seeds), replace=True)
        means = beta[beta["seed"].isin(s)].groupby("beta").predicted_delta_tp.mean().reindex(grid)
        draws.append(float(grid[np.nanargmax(means.to_numpy())]))
    arr = np.asarray(draws)
    payload = {
        "definition": "argmax of mean predicted Delta TP over paired seed bootstrap",
        "point": float(beta.groupby("beta").predicted_delta_tp.mean().idxmax()),
        "ci95": [float(np.quantile(arr, .025)), float(np.quantile(arr, .975))],
        "mode": float(pd.Series(arr).mode().iloc[0]),
        "fraction_at_zero": float((arr == 0).mean()),
    }
    (OUT / "beta_star_ci.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(cdf[["ratio", "priority_weight_loss", "priority_weight_loss_lo", "priority_weight_loss_hi"]].round(4).to_string(index=False))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
