#!/usr/bin/env python3
"""Unified label-mask audit: one slot definition, one script, all estimators."""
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
from run_realdata_validation import (  # noqa: E402
    build_features, fit_logistic, load_split, predict_logistic,
)

OUT = ROOT / "results"
CFG = {"standardize": True, "iterations": 8, "l2": 1e-4}
N_BOOT = 500
RNG = np.random.default_rng(42)


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def snips(y, label_mask, e, idx):
    take = idx & label_mask
    if not take.any():
        return np.nan, 0, np.nan
    w = 1 / e[take]
    est = float(np.sum(y[take] * w) / np.sum(w))
    ess = float(np.sum(w) ** 2 / np.sum(w ** 2))
    return est, int(take.sum()), ess


def boot_snips(y, label_mask, e, idx, n, n_boot=N_BOOT):
    vals = []
    for _ in range(n_boot):
        s = RNG.integers(0, n, n)
        est, _, _ = snips(y[s], label_mask[s], e[s], idx[s])
        vals.append(est)
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    return (float(np.quantile(vals, .025)), float(np.quantile(vals, .975))) if len(vals) else (np.nan, np.nan)


def main():
    tr = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    te = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(tr)
    Xte, _, _ = build_features(te, feature_cols=cols, fill_values=fill)
    ytr, yte = tr.y_true.to_numpy(int), te.y_true.to_numpy(int)
    app_tr, app_te = tr.approved.to_numpy(bool), te.approved.to_numpy(bool)
    obs_te = te.observable.to_numpy(bool)

    score_model = fit_logistic(Xtr[app_tr], ytr[app_tr], CFG)
    score = np.asarray(predict_logistic(score_model, Xte))
    n = len(yte)
    order = np.argsort(-score)
    top = np.zeros(n, dtype=bool)
    top[order[:int(0.15 * n)]] = True
    lo, hi = int(.29 * n), int(.31 * n)
    band = np.zeros(n, dtype=bool); band[order[lo:hi]] = True

    # Score-only propensity, matching the earlier diagnostic.
    s_tr = np.asarray(predict_logistic(score_model, Xtr)).reshape(-1, 1)
    s_te = score.reshape(-1, 1)
    pi_score = LogisticRegression(max_iter=1000).fit(s_tr, app_tr).predict_proba(s_te)[:, 1]

    # Cross-fitted full-feature propensity.
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    pi_full = np.zeros(n, dtype=float)
    for it, iv in kf.split(Xtr):
        m = LogisticRegression(max_iter=1000).fit(Xtr[it], app_tr[it])
        pi_full += m.predict_proba(Xte)[:, 1] / 5
    pi_full = np.clip(pi_full, 1e-3, 1 - 1e-3)

    def clipped(e, q):
        lo_e, hi_e = np.quantile(e, [q, 1 - q])
        return np.clip(e, lo_e, hi_e)

    estimators = {
        "full_label": None,
        "approved_mask": None,
        "observable_mask": None,
        "ips_score_pi": pi_score,
        "ips_full_cv_clip5": clipped(pi_full, .05),
        "ips_full_cv_clip10": clipped(pi_full, .10),
    }

    rows = []
    for quantity, idx in [("p_top", top), ("p_B", band)]:
        for name, e in estimators.items():
            if name == "full_label":
                est = float(yte[idx].mean()); n_lab = int(idx.sum()); ess = float(n_lab)
                lo_ci, hi_ci = wilson(int(yte[idx].sum()), n_lab)
            elif name == "approved_mask":
                est = float(yte[idx & app_te].mean()) if (idx & app_te).any() else np.nan
                n_lab = int((idx & app_te).sum()); ess = float(n_lab)
                lo_ci, hi_ci = wilson(int(yte[idx & app_te].sum()), n_lab)
            elif name == "observable_mask":
                est = float(yte[idx & obs_te].mean()) if (idx & obs_te).any() else np.nan
                n_lab = int((idx & obs_te).sum()); ess = float(n_lab)
                lo_ci, hi_ci = wilson(int(yte[idx & obs_te].sum()), n_lab)
            else:
                est, n_lab, ess = snips(yte, app_te, e, idx)
                lo_ci, hi_ci = boot_snips(yte, app_te, e, idx, n)
            rows.append({"quantity": quantity, "estimator": name, "estimate": est,
                         "ci_lo": lo_ci, "ci_hi": hi_ci, "n_labeled": n_lab, "ESS": ess})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "unified_label_mask_audit.csv", index=False)

    piv = df.pivot(index="estimator", columns="quantity", values="estimate")
    piv["contrast"] = piv.p_top - piv.p_B
    piv.to_csv(OUT / "unified_label_mask_summary.csv")
    payload = {
        "mask_definition": {
            "approved_mask": "operational label acquisition, n approximately 712 in top-15 percent",
            "observable_mask": "benchmark outcome field, n approximately 1343 in top-15 percent",
            "full_label": "counterfactual y_true for all test rows",
        },
        "pi_full_min": float(pi_full.min()),
        "pi_score_min": float(pi_score.min()),
        "summary": piv.to_dict(orient="index"),
    }
    (OUT / "unified_label_mask_audit.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(df.round(4).to_string(index=False))
    print(piv.round(4).to_string())


if __name__ == "__main__":
    main()
