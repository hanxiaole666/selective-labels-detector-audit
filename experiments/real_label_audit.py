#!/usr/bin/env python3
"""B2/X2: rerun the audit using only labels actually observed under logging."""
from __future__ import annotations

import json
import sys
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PARENT = ROOT.parent
sys.path.insert(0, str(PARENT / "experiments"))
from run_realdata_validation import build_features, fit_logistic, load_split, predict_logistic  # noqa: E402

OUT = ROOT / "results"
BUDGET = 0.15
CFG = {"standardize": True, "iterations": 8, "l2": 1e-4}


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main():
    tr = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    te = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(tr)
    Xte, _, _ = build_features(te, feature_cols=cols, fill_values=fill)
    app_tr = tr.approved.to_numpy(bool)
    ytr, yte = tr.y_true.to_numpy(int), te.y_true.to_numpy(int)
    app_te = te.approved.to_numpy(bool)
    rule = te.worst_dpd_6m.to_numpy(float) >= 2
    model = fit_logistic(Xtr[app_tr], ytr[app_tr], CFG)
    score = np.asarray(predict_logistic(model, Xte))
    cut = float(np.quantile(score, 1 - BUDGET))
    funded = score >= cut
    order = np.argsort(-score)
    band = np.zeros(len(score), dtype=bool)
    band[order[int(0.29 * len(score)):int(0.31 * len(score))]] = True

    sets = {
        "p_R": rule & app_te,
        "p_top": funded & app_te,
        "p_B": band & app_te,
    }
    rows = []
    vals = {}
    for name, mask in sets.items():
        k, n = int(yte[mask].sum()), int(mask.sum())
        lo, hi = wilson(k, n)
        vals[name] = (k / n, lo, hi, n)
        rows.append({"quantity": name, "observed_labels": n, "positives": k,
                     "point": k / n, "ci_lo": lo, "ci_hi": hi})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "real_label_audit.csv", index=False)

    pR, pRlo, pRhi, nR = vals["p_R"]
    ptop, ptoplo, ptophi, ntop = vals["p_top"]
    pB, pBlo, pBhi, nB = vals["p_B"]
    pdisp, _, _, ndisp = vals["p_B"]
    gap = pR - pdisp
    gap_lo, gap_hi = pRlo - pBhi, pRhi - pBlo
    lam_star = 1 / ptop - 1
    lam_star_lo, lam_star_hi = 1 / ptophi - 1, 1 / ptoplo - 1
    lam_feas = 1 / pB - 1
    lam_feas_lo, lam_feas_hi = 1 / pBhi - 1, 1 / pBlo - 1

    summary = pd.DataFrame([
        {"output": "lambda_star", "point": lam_star, "lo": lam_star_lo, "hi": lam_star_hi,
         "survives_real_labels": bool(lam_star_hi > 0)},
        {"output": "lambda_feas", "point": lam_feas, "lo": lam_feas_lo, "hi": lam_feas_hi,
         "survives_real_labels": bool(lam_feas_lo > lam_star_hi)},
        {"output": "lambda_window", "point": lam_feas - lam_star, "lo": lam_feas_lo - lam_star_hi,
         "hi": lam_feas_hi - lam_star_lo,
         "survives_real_labels": bool(lam_feas_lo > lam_star_hi)},
        {"output": "Cor_B_gap", "point": gap, "lo": gap_lo, "hi": gap_hi,
         "survives_real_labels": bool(gap_lo > 0)},
        {"output": "Cor_C_bound_sign", "point": gap, "lo": gap_lo, "hi": gap_hi,
         "survives_real_labels": bool(gap_lo > 0)},
    ])
    summary.to_csv(OUT / "real_label_audit_summary.csv", index=False)
    payload = {"p_R_n_observed": nR, "p_top_n_observed": ntop, "p_B_n_observed": nB,
               "p_R_interval": [pRlo, pRhi], "gap_interval": [gap_lo, gap_hi],
               "window": [lam_star, lam_feas],
               "note": "Window uses p_top with many observed labels. Cor B/C rely on p_R with few observed labels."}
    (OUT / "real_label_audit.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(df.round(4).to_string(index=False))
    print(summary.round(4).to_string(index=False))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
