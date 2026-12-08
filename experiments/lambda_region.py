#!/usr/bin/env python3
"""X1: effective-domain map of the cost ratio on E2.

For each lambda we choose the threshold that minimises cost using test labels
and no volume constraint. This is deliberately an oracle descriptive device:
it shows where a pure cost model points, including infeasible volumes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from math import ceil
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PARENT = ROOT.parent
sys.path.insert(0, str(PARENT / "experiments"))
from run_realdata_validation import (  # noqa: E402
    build_features, fit_logistic, load_split, predict_logistic,
)

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
FEASIBLE_VOLUME = 0.30
BOUNDS = [0.20, 0.30, 0.40]


def main():
    train = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    test = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(train)
    Xte, _, _ = build_features(test, feature_cols=cols, fill_values=fill)
    ytr, yte = train.y_true.to_numpy(int), test.y_true.to_numpy(int)
    app = train.approved.to_numpy(bool)
    model = fit_logistic(Xtr[app], ytr[app], {"standardize": True, "iterations": 8, "l2": 1e-4})
    score = np.asarray(predict_logistic(model, Xte))
    thresholds = np.unique(np.quantile(score, np.linspace(0.0, 1.0, 501)))

    rows = []
    for lam in list(range(1, 201)):
        best_cost, best_thr, best_dec = np.inf, np.nan, None
        for thr in thresholds:
            dec = score >= thr
            c = lam * np.mean(yte & ~dec) + np.mean((1 - yte) & dec)
            if c < best_cost:
                best_cost, best_thr, best_dec = c, thr, dec
        tp = int(np.sum(yte & best_dec))
        dec_n = int(best_dec.sum())
        rows.append({"lambda": lam, "cost": float(best_cost),
                     "decline_rate": float(best_dec.mean()), "decline_n": dec_n,
                     "precision": tp / dec_n if dec_n else np.nan,
                     "threshold": float(best_thr)})

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "lambda_region.csv", index=False)

    # Closed-form feasibility bound: lambda_feas = (1-p_B)/p_B = 1/p_B - 1,
    # where p_B is the precision of the marginal slot at the capacity bound.
    brows = []
    order = np.argsort(-score)
    for bound in BOUNDS:
        lo = int(max(0, (bound - 0.01) * len(yte)))
        hi = int(min(len(yte), (bound + 0.01) * len(yte)))
        p_B = float(yte[order[lo:hi]].mean()) if hi > lo else np.nan
        lam_closed = 1 / p_B - 1
        scan = df[df.decline_rate > bound]
        lam_scan = float(scan["lambda"].min()) if len(scan) else np.nan
        brows.append({"volume_bound": bound, "p_B": p_B,
                      "lambda_feas_closed": lam_closed,
                      "lambda_feas_integer": int(ceil(lam_closed)),
                      "lambda_first_volume_crossing": lam_scan,
                      "lambda_feas_interval": [int(min(ceil(lam_closed), lam_scan)), int(max(ceil(lam_closed), lam_scan))]})
    bdf = pd.DataFrame(brows)
    bdf.to_csv(OUT / "lambda_feasibility_sensitivity.csv", index=False)

    nonabstain = df[df.decline_rate > 1e-6]
    lam_first = float(nonabstain["lambda"].min()) if len(nonabstain) else None
    p_top = float(yte[score >= np.quantile(score, 0.85)].mean())
    lam_star_topB = 1 / p_top - 1
    infeasible = df[df.decline_rate > FEASIBLE_VOLUME]
    lam_feas = float(infeasible["lambda"].min()) if len(infeasible) else None
    payload = {
        "feasible_volume_bound": FEASIBLE_VOLUME,
        "p_top_15": p_top,
        "lambda_star_topB": lam_star_topB,
        "lambda_first_positive_volume": lam_first,
        "lambda_feas": lam_feas,
        "lambda_at_100_decline": float(df[df["lambda"] == 100].decline_rate.iloc[0]),
        "lambda_at_100_cost": float(df[df["lambda"] == 100].cost.iloc[0]),
        "boundary_sensitivity": bdf.to_dict(orient="records"),
        "d_star_table": df[df["lambda"].isin([1, 2, 3, 4, 5, 10, 20, 50, 100, 200])]
                          [["lambda", "decline_rate", "cost", "precision"]].to_dict(orient="records"),
        "interpretation": "Beyond lambda_feas the cost optimum declines more than the feasible bound.",
    }
    (OUT / "lambda_region.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
