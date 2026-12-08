#!/usr/bin/env python3
"""B3: verifiable evidence that the bias correction is actually recomputed.

Two outputs:
  * one-decimal (in fact three-decimal) raw/debiased CI bounds and coverage for
    the E2 IPS clip-5% cell, showing both intervals lie above the truth;
  * a graded label-availability sweep on E2 approved labels, where the Jensen
    correction changes endpoint coverage.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parent.parent
PARENT = ROOT.parent
sys.path.insert(0, str(PARENT / "experiments"))
from run_realdata_validation import build_features, fit_logistic, load_split, predict_logistic  # noqa: E402

OUT = ROOT / "results"
CFG = {"standardize": True, "iterations": 8, "l2": 1e-4}
B = 500
RNG = np.random.default_rng(42)


def endpoint(p):
    return 1 / p - 1 if 0 < p < 1 else np.nan


def jensen(p, n):
    if not np.isfinite(p) or p <= 0 or p >= 1 or n < 2:
        return np.nan
    return float(1 / p - (p * (1 - p) / n) / p ** 3 - 1)


def main():
    # (1) exact IPS clip-5% numbers already produced by endpoint_coverage_debiased.py
    deb = pd.read_csv(OUT / "endpoint_coverage_debiased.csv").set_index("estimator")
    raw = pd.read_csv(OUT / "endpoint_coverage.csv").set_index("estimator")
    # Truths come from the coverage run itself, never transcribed by hand.
    truth = json.loads((OUT / "endpoint_coverage_debiased.json").read_text(encoding="utf-8"))
    eps = {
        "ips_clip5_raw_star_ci": [float(raw.loc["ips_full_clip5", "lambda_star_lo"]),
                                  float(raw.loc["ips_full_clip5", "lambda_star_hi"])],
        "ips_clip5_debiased_star_ci": [float(deb.loc["ips_full_clip5", "debiased_star_ci_lo"]),
                                       float(deb.loc["ips_full_clip5", "debiased_star_ci_hi"])],
        "ips_clip5_raw_feas_ci": [float(raw.loc["ips_full_clip5", "lambda_feas_lo"]),
                                  float(raw.loc["ips_full_clip5", "lambda_feas_hi"])],
        "ips_clip5_debiased_feas_ci": [float(deb.loc["ips_full_clip5", "debiased_feas_ci_lo"]),
                                       float(deb.loc["ips_full_clip5", "debiased_feas_ci_hi"])],
        "truth_star": float(truth["truth_lambda_star"]),
        "truth_feas": float(truth["truth_lambda_feas"]),
        "raw_cover_star": float(raw.loc["ips_full_clip5", "cover_lambda_star"]),
        "debiased_cover_star": float(deb.loc["ips_full_clip5", "debiased_cover_lambda_star"]),
        "raw_cover_feas": float(raw.loc["ips_full_clip5", "cover_lambda_feas"]),
        "debiased_cover_feas": float(deb.loc["ips_full_clip5", "debiased_cover_lambda_feas"]),
    }
    (OUT / "debias_ips_clip5_detail.json").write_text(json.dumps(eps, indent=2), encoding="utf-8")
    print("IPS clip-5% detail:")
    print(json.dumps(eps, indent=2))

    # (2) graded availability sweep: same score, same bootstrap indices, different
    # label-keeping probability on the approved subset.
    tr = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    te = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(tr)
    Xte, _, _ = build_features(te, feature_cols=cols, fill_values=fill)
    ytr, yte = tr.y_true.to_numpy(int), te.y_true.to_numpy(int)
    app_tr, app_te = tr.approved.to_numpy(bool), te.approved.to_numpy(bool)
    n = len(yte)
    sm = fit_logistic(Xtr[app_tr], ytr[app_tr], CFG)
    score = np.asarray(predict_logistic(sm, Xte))
    order = np.argsort(-score)
    top = np.zeros(n, bool); top[order[:int(.15 * n)]] = True
    band = np.zeros(n, bool); band[order[int(.29 * n):int(.31 * n)]] = True
    truth_t, truth_b = endpoint(yte[top].mean()), endpoint(yte[band].mean())
    pi = np.clip(LogisticRegression(max_iter=1000).fit(
        np.asarray(predict_logistic(sm, Xtr)).reshape(-1, 1), app_tr)
        .predict_proba(score.reshape(-1, 1))[:, 1], .01, .99)
    u = np.random.default_rng(42).random(n)
    boot = [RNG.integers(0, n, n) for _ in range(B)]
    rows = []
    for q in [0.30, 0.45, 0.60, 0.75, 0.90]:
        lab = app_te & (u < q)
        rt, rb = [], []
        for idx in boot:
            ys, ls, ts, bs = yte[idx], lab[idx], top[idx], band[idx]
            pt = ys[ts & ls].mean() if (ts & ls).any() else np.nan
            pb = ys[bs & ls].mean() if (bs & ls).any() else np.nan
            rt.append(endpoint(pt))
            nt = int((ts & ls).sum()); nb = int((bs & ls).sum())
            wt = np.clip(1 / pi[idx], 1 / .99, 1 / .01)
            take_t = ts & ls; take_b = bs & ls
            pt_h = np.sum(ys[take_t] * wt[take_t]) / np.sum(wt[take_t]) if take_t.any() else np.nan
            pb_h = np.sum(ys[take_b] * wt[take_b]) / np.sum(wt[take_b]) if take_b.any() else np.nan
            rb.append(jensen(pt_h, nt) if np.isfinite(pt_h) else np.nan)
        rt = np.asarray(rt, float); rt = rt[np.isfinite(rt)]
        rb = np.asarray(rb, float); rb = rb[np.isfinite(rb)]
        tlo, thi = np.quantile(rt, [.025, .975])
        blo, bhi = np.quantile(rb, [.025, .975])
        rows.append({"keep_prob": q, "n_B": int((band & lab).sum()),
                     "raw_cover_star": float(np.mean((tlo <= truth_t) & (truth_t <= thi))),
                     "debiased_cover_star": float(np.mean((blo <= truth_t) & (truth_t <= bhi))),
                     "raw_ci_lo": float(tlo), "raw_ci_hi": float(thi),
                     "debiased_ci_lo": float(blo), "debiased_ci_hi": float(bhi)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "debias_evidence.csv", index=False)
    print(df.round(3).to_string(index=False))
    changed = df[df.raw_cover_star != df.debiased_cover_star]
    print("CHANGED CELLS:", int(len(changed)))


if __name__ == "__main__":
    main()
