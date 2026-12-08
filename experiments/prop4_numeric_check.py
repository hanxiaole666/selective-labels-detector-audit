#!/usr/bin/env python3
"""B3: numeric check of the first-order IPW misspecification bias."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parent.parent
PARENT = ROOT.parent
sys.path.insert(0, str(PARENT / "experiments"))
from run_realdata_validation import (  # noqa: E402
    build_features, fit_logistic, load_split, predict_logistic,
)

OUT = ROOT / "results"
CFG = {"standardize": True, "iterations": 8, "l2": 1e-4}


def main():
    tr = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    te = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(tr)
    Xte, _, _ = build_features(te, feature_cols=cols, fill_values=fill)
    ytr, yte = tr.y_true.to_numpy(int), te.y_true.to_numpy(int)
    app = tr.approved.to_numpy(bool)
    sm = fit_logistic(Xtr[app], ytr[app], CFG)
    s_tr = np.asarray(predict_logistic(sm, Xtr)).reshape(-1, 1)
    s_te = np.asarray(predict_logistic(sm, Xte)).reshape(-1, 1)

    # Score-only propensity is the misspecified working model.
    pi_score = np.clip(LogisticRegression(max_iter=1000).fit(s_tr, app).predict_proba(s_te)[:, 1], .01, .99)
    # Cross-fitted full-feature propensity is used as the better propensity proxy.
    pi_full = np.zeros(len(yte))
    for it, iv in KFold(5, shuffle=True, random_state=42).split(Xtr):
        m = LogisticRegression(max_iter=1000).fit(Xtr[it], app[it])
        pi_full += m.predict_proba(Xte)[:, 1] / 5
    pi_full = np.clip(pi_full, .01, .99)

    first_order = float(np.mean((pi_score - pi_full) * (yte == 1) / pi_full))
    top = np.argsort(-s_te.ravel())[:int(.15 * len(yte))]
    mask = np.zeros(len(yte), bool); mask[top] = True
    take = mask & te.approved.to_numpy(bool)
    w = 1 / pi_score[take]
    ips_score = float(np.sum(yte[take] * w) / np.sum(w))
    full = float(yte[mask].mean())
    observed_bias = ips_score - full

    out = {"first_order_bias_estimate": first_order,
           "observed_ips_score_bias_ptop": observed_bias,
           "ratio_abs": abs(first_order / observed_bias) if abs(observed_bias) > 1e-9 else None,
           "note": "pi_full_cv is used as a proxy for pi_L; first-order term is E[(hat pi - pi) 1{Y=1}/pi]."}
    (OUT / "prop4_numeric_check.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
