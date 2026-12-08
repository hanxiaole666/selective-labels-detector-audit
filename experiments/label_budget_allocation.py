#!/usr/bin/env python3
"""X1/X2/X3: fixed label-budget allocation and rate-threshold curves."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
PARENT = ROOT.parent
sys.path.insert(0, str(PARENT / "experiments"))
from run_realdata_validation import (  # noqa: E402
    build_features, fit_logistic, load_split, predict_logistic,
)

OUT = ROOT / "results"
CFG = {"standardize": True, "iterations": 8, "l2": 1e-4}
BUDGETS = [500, 1000, 2000]


def window(p_top, p_b):
    if not (0 < p_top < 1 and 0 < p_b < 1):
        return np.nan, np.nan
    ls, lf = 1 / p_top - 1, 1 / p_b - 1
    return lf - ls, lf


def run_domain(name, y, score, budgets=BUDGETS, seeds=50):
    n = len(y)
    order = np.argsort(-score)
    top = np.zeros(n, bool); top[order[:int(.15 * n)]] = True
    band = np.zeros(n, bool); band[order[int(.29 * n):int(.31 * n)]] = True
    full_top = float(y[top].mean()); full_band = float(y[band].mean())
    full_width, _ = window(full_top, full_band)
    rows = []
    for budget in budgets:
        for strategy in ["proportional", "top_first", "boundary_first"]:
            widths, errs = [], []
            for s in range(seeds):
                rng = np.random.default_rng(s + 1000)
                if strategy == "proportional":
                    lab = rng.random(n) < budget / n
                elif strategy == "top_first":
                    n_top = min(int(0.8 * budget), top.sum())
                    lab = np.zeros(n, bool)
                    lab[rng.choice(np.where(top)[0], n_top, replace=False)] = True
                    n_band = min(budget - n_top, band.sum())
                    if n_band:
                        lab[rng.choice(np.where(band)[0], n_band, replace=False)] = True
                else:
                    n_band = min(int(0.8 * budget), band.sum())
                    lab = np.zeros(n, bool)
                    lab[rng.choice(np.where(band)[0], n_band, replace=False)] = True
                    n_top = min(budget - n_band, top.sum())
                    if n_top:
                        lab[rng.choice(np.where(top)[0], n_top, replace=False)] = True
                pt = y[top & lab].mean() if (top & lab).any() else np.nan
                pb = y[band & lab].mean() if (band & lab).any() else np.nan
                w, _ = window(pt, pb)
                widths.append(w); errs.append((w - full_width) / full_width if np.isfinite(w) else np.nan)
            rows.append({"domain": name, "budget": budget, "strategy": strategy,
                         "window_width": float(np.nanmean(widths)),
                         "relative_error": float(np.nanmean(errs)),
                         "n_top_labels": int(top.sum()), "n_band_labels": int(band.sum())})
    return pd.DataFrame(rows), full_width


def main():
    tr = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    te = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(tr)
    Xte, _, _ = build_features(te, feature_cols=cols, fill_values=fill)
    app = tr.approved.to_numpy(bool); ytr, yte = tr.y_true.to_numpy(int), te.y_true.to_numpy(int)
    m = fit_logistic(Xtr[app], ytr[app], CFG)
    s_e2 = np.asarray(predict_logistic(m, Xte))
    e2, full_e2 = run_domain("E2", yte, s_e2)

    uci = pd.read_csv(ROOT / "data" / "uci_credit.csv")
    ycol = "default payment next month"
    y = uci[ycol].to_numpy(int)
    X = uci.drop(columns=[ycol, "ID"]).to_numpy(float)
    Xtr2, Xte2, ytr2, yte2 = train_test_split(X, y, test_size=.4, random_state=42, stratify=y)
    m2 = LogisticRegression(max_iter=1000).fit(Xtr2, ytr2)
    s_uci = m2.predict_proba(Xte2)[:, 1]
    u, full_uci = run_domain("UCI", yte2, s_uci)
    out = pd.concat([e2, u], ignore_index=True)
    out.to_csv(OUT / "label_budget_allocation.csv", index=False)

    # Closed-form availability-rate threshold for 10% window error.
    # Relative error of p_B is approximately sqrt((1-p)/(n*p)); require <= 0.10.
    p = 0.15
    n_req = (1 - p) / (p * 0.10 ** 2)
    thr = pd.DataFrame([
        {"domain": "E2", "n_band": int(((s_e2 >= np.quantile(s_e2, .29)) & (s_e2 < np.quantile(s_e2, .31))).sum()),
         "required_n_eff_for_10pct": n_req, "required_rate": min(1, n_req / 190)},
        {"domain": "UCI", "n_band": int(((s_uci >= np.quantile(s_uci, .29)) & (s_uci < np.quantile(s_uci, .31))).sum()),
         "required_n_eff_for_10pct": n_req, "required_rate": min(1, n_req / 600)},
    ])
    thr.to_csv(OUT / "label_rate_threshold.csv", index=False)
    print(out.round(3).to_string(index=False))
    print(thr.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
