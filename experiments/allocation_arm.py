#!/usr/bin/env python3
"""B3: does the 1.72:1 allocation actually minimise the worst endpoint error?

Proposition 8 says the boundary band should receive p_top(1-p_top)/[p_B(1-p_B)]
times the top-band label count. The paper's allocation table reports
proportional, top-first and boundary-first strategies, none of which is 1.72.
This script supplies the missing arm: hold the total budget fixed, vary the
split, and report the minimax relative standard error of the two endpoints.

Two evaluations:
  * analytic grid over splits, using the measured precisions, which shows the
    optimum and how flat it is;
  * a real-data arm on the E2 band, where the available band rows cap the split,
    comparing 1:1 with the 1.72:1 allocation at the same total budget.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PARENT = ROOT.parent
sys.path.insert(0, str(PARENT / "experiments"))
from run_realdata_validation import (  # noqa: E402
    build_features, fit_logistic, load_split, predict_logistic,
)

OUT = ROOT / "results"
CFG = {"standardize": True, "iterations": 8, "l2": 1e-4}
SEED = 42
B_BOOT = 400
RATIOS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.72, 2.0, 3.0, 5.0, 8.0]


def rel_se(p, n):
    return float(np.sqrt(1 / (n * p * (1 - p)))) if n > 0 else np.nan


def endpoint(p):
    return 1 / p - 1 if 0 < p < 1 else np.nan


def main():
    opt = json.loads((OUT / "optimal_allocation.json").read_text(encoding="utf-8"))
    p_t, p_b = float(opt["p_top"]), float(opt["p_B"])
    target = p_t * (1 - p_t) / (p_b * (1 - p_b))

    rows = []
    for budget in [300, 1000, 2000, 3907]:
        for r in RATIOS:
            n_b = budget * r / (1 + r)
            n_t = budget / (1 + r)
            se_b = rel_se(p_b, n_b)
            se_t = rel_se(p_t, n_t)
            rows.append({"budget": budget, "ratio": r, "n_B": n_b, "n_top": n_t,
                         "rel_se_band": se_b, "rel_se_top": se_t,
                         "max_rel_se": max(se_b, se_t),
                         "minimax_over_optimum": max(se_b, se_t) /
                         min(rel_se(p_b, budget * target / (1 + target)),
                             rel_se(p_t, budget / (1 + target)))})
    grid = pd.DataFrame(rows)
    grid.to_csv(OUT / "allocation_arm_grid.csv", index=False)

    best = {}
    for b in [300, 1000, 2000, 3907]:
        sub = grid[grid.budget == b]
        i = int(sub.max_rel_se.idxmin())
        best[b] = {"argmin_ratio": float(sub.loc[i, "ratio"]),
                   "max_rel_se": float(sub.loc[i, "max_rel_se"])}

    # Real-data arm: E2, total budget 300, band rows capped at 190.
    tr = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    te = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(tr)
    Xte, _, _ = build_features(te, feature_cols=cols, fill_values=fill)
    y = te.y_true.to_numpy(int)
    app_tr = tr.approved.to_numpy(bool)
    sm = fit_logistic(Xtr[app_tr], tr.y_true.to_numpy(int)[app_tr], CFG)
    score = np.asarray(predict_logistic(sm, Xte))
    n = len(y); order = np.argsort(-score)
    top_idx = order[:int(.15 * n)]
    band_idx = order[int(.29 * n):int(.31 * n)]
    rng = np.random.default_rng(SEED)
    boot = [rng.integers(0, n, n) for _ in range(B_BOOT)]

    real_rows = []
    for label, n_b_lab, n_t_lab in [("1:1", 150, 150), ("1.72:1", 190, 110)]:
        ses_b, ses_t = [], []
        for _ in range(60):
            pick_b = rng.choice(band_idx, size=min(n_b_lab, len(band_idx)), replace=False)
            pick_t = rng.choice(top_idx, size=min(n_t_lab, len(top_idx)), replace=False)
            pbt = y[pick_b].mean(); ptt = y[pick_t].mean()
            ses_b.append(rel_se(pbt, len(pick_b)))
            ses_t.append(rel_se(ptt, len(pick_t)))
        real_rows.append({"allocation": label, "n_B": len(pick_b), "n_top": len(pick_t),
                          "rel_se_band": float(np.mean(ses_b)),
                          "rel_se_top": float(np.mean(ses_t)),
                          "max_rel_se": float(max(np.mean(ses_b), np.mean(ses_t)))})

    real = pd.DataFrame(real_rows)
    real.to_csv(OUT / "allocation_arm_real.csv", index=False)
    (OUT / "allocation_arm.json").write_text(json.dumps({
        "p_top": p_t, "p_B": p_b, "prop8_target_ratio": target,
        "argmin_by_budget": best, "real_e2": real.to_dict(orient="records"),
        "boot_replicates": B_BOOT, "real_resamples": 60}, indent=2), encoding="utf-8")
    print(grid.pivot(index="ratio", columns="budget", values="max_rel_se").round(3).to_string())
    print("\nargmin by budget:", json.dumps(best, indent=2))
    print("\nreal E2 at budget 300:\n", real.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
