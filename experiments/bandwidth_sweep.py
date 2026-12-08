#!/usr/bin/env python3
"""B1/X1: band-width sensitivity and the decision tier.

Two questions.

1. The band width w is a free parameter: available labels grow linearly in w
   while the required count depends on w only through p_B(w). This script
   reports (available, required, shortfall) over a grid of w, together with
   p_B(w) and lambda_feas(w), so that a reader can see both the scaling and the
   fact that a wider band estimates a different policy.

2. The 5% reporting target is a statistical convention, not a decision
   requirement. If the decision is "is the priority regime worth deploying",
   what is needed is that the two endpoint intervals separate:
       z (SE_feas + SE_top) < lambda_feas - lambda_top,
   which defines a decision-tier target eps_dec = SE_feas,max / lambda_feas.
   This script computes eps_dec, the implied budget, and the power of the
   separation test at the labels actually available.
"""
from __future__ import annotations

import json
import sys
from math import ceil, erf, sqrt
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
SEED = 42
Z = 1.96
Z_POWER = 2.80
WIDTHS = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]
REPORT_EPS = [0.05, 0.10]


def endpoint(p):
    return 1 / p - 1 if 0 < p < 1 else np.nan


def n_required(p, eps):
    return int(ceil(1 / (eps ** 2 * p * (1 - p))))


def bands(score, width):
    n = len(score)
    order = np.argsort(-score)
    b = np.zeros(n, bool)
    b[order[int((0.30 - width / 2) * n):int((0.30 + width / 2) * n)]] = True
    top = np.zeros(n, bool)
    top[order[:int(0.15 * n)]] = True
    return b, top


def sweep(name, score, y):
    rows = []
    for w in WIDTHS:
        band, top = bands(score, w)
        n_b, p_b = int(band.sum()), float(y[band].mean())
        n_t, p_t = int(top.sum()), float(y[top].mean())
        lam_b, lam_t = endpoint(p_b), endpoint(p_t)
        se_t = sqrt(p_t * (1 - p_t) / n_t) / p_t ** 2
        # decision tier: minimal separation of the two 95% intervals
        se_max = (lam_b - lam_t) / Z - se_t
        eps_dec = se_max / lam_b if se_max > 0 else np.nan
        rows.append({"domain": name, "width": w, "n_B": n_b, "p_B": p_b,
                     "lambda_feas": lam_b, "p_top": p_t, "lambda_star": lam_t,
                     "n_for_5pct": n_required(p_b, .05),
                     "n_for_10pct": n_required(p_b, .10),
                     "shortfall_5pct": n_required(p_b, .05) / n_b,
                     "shortfall_10pct": n_required(p_b, .10) / n_b,
                     "eps_dec": eps_dec,
                     "n_dec": n_required(p_b, eps_dec) if np.isfinite(eps_dec) else -1,
                     "decision_reachable": bool(np.isfinite(eps_dec) and
                                                n_b >= n_required(p_b, eps_dec))})
    return rows


def decision_row(name, score, y):
    band, top = bands(score, 0.02)
    n_b, p_b = int(band.sum()), float(y[band].mean())
    n_t, p_t = int(top.sum()), float(y[top].mean())
    lam_b, lam_t = endpoint(p_b), endpoint(p_t)
    se_b = sqrt(p_b * (1 - p_b) / n_b) / p_b ** 2
    se_t = sqrt(p_t * (1 - p_t) / n_t) / p_t ** 2
    gap = lam_b - lam_t
    se_max = gap / Z - se_t
    eps_dec = se_max / lam_b
    n_dec = n_required(p_b, eps_dec)
    z_stat = gap / sqrt(se_b ** 2 + se_t ** 2)
    power = float(0.5 * (1 + erf((z_stat - Z) / sqrt(2))))
    ci_lo, ci_hi = lam_b - Z * se_b, lam_b + Z * se_b
    out = {"domain": name, "n_B": n_b, "p_B": p_b, "lambda_feas": lam_b,
           "lambda_star": lam_t, "se_feas": se_b, "se_top": se_t, "gap": gap,
           "eps_available": se_b / lam_b, "eps_dec": eps_dec, "n_for_decision": n_dec,
           "n_for_report_10pct": n_required(p_b, .10), "n_for_report_5pct": n_required(p_b, .05),
           "z_stat": z_stat, "power_at_available": power,
           "feas_ci_lo": ci_lo, "feas_ci_hi": ci_hi,
           "interval_excludes_lambda_star": bool(ci_lo > lam_t),
           "decision_tier_reachable": bool(n_b >= n_dec),
           "report_10pct_reachable": bool(n_b >= n_required(p_b, .10)),
           "report_5pct_reachable": bool(n_b >= n_required(p_b, .05))}
    return out


def main():
    sweep_rows, dec_rows = [], []
    # E2
    tr = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    te = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(tr)
    Xte, _, _ = build_features(te, feature_cols=cols, fill_values=fill)
    yte, ytr = te.y_true.to_numpy(int), tr.y_true.to_numpy(int)
    app_tr = tr.approved.to_numpy(bool)
    sm = fit_logistic(Xtr[app_tr], ytr[app_tr], CFG)
    score_e2 = np.asarray(predict_logistic(sm, Xte))
    sweep_rows += sweep("E2", score_e2, yte)
    dec_rows.append(decision_row("E2", score_e2, yte))

    # UCI
    data = pd.read_csv(ROOT / "data" / "uci_credit.csv")
    ycol = "default payment next month"
    y = data[ycol].to_numpy(int)
    X = data.drop(columns=[ycol, "ID"]).to_numpy(float)
    Xtr2, Xte2, ytr2, yte2 = train_test_split(X, y, test_size=.4, random_state=SEED, stratify=y)
    m2 = LogisticRegression(max_iter=1000).fit(Xtr2, ytr2)
    score_uci = m2.predict_proba(Xte2)[:, 1]
    sweep_rows += sweep("UCI", score_uci, yte2)
    dec_rows.append(decision_row("UCI", score_uci, yte2))

    # credit-g
    try:
        from sklearn.datasets import fetch_openml
        cg = fetch_openml(name="credit-g", version=1, as_frame=True).frame
        ycg = (cg["class"].astype(str) == "bad").to_numpy(int)
        Xcg = pd.get_dummies(cg.drop(columns=["class"]), dummy_na=True, dtype=float)
        Xa, Xb, ya, yb = train_test_split(Xcg, ycg, test_size=.4, random_state=SEED, stratify=ycg)
        m3 = LogisticRegression(max_iter=3000).fit(Xa, ya)
        sweep_rows += sweep("credit-g", m3.predict_proba(Xb)[:, 1], yb)
        dec_rows.append(decision_row("credit-g", m3.predict_proba(Xb)[:, 1], yb))
    except Exception as e:  # pragma: no cover
        print("credit-g unavailable:", e)

    sw = pd.DataFrame(sweep_rows)
    sw.to_csv(OUT / "bandwidth_sweep.csv", index=False)
    dec = pd.DataFrame(dec_rows)
    dec.to_csv(OUT / "decision_tier.csv", index=False)
    (OUT / "decision_tier.json").write_text(json.dumps({
        "z": Z, "z_power": Z_POWER,
        "definition": "eps_dec solves (lambda_feas-lambda_star)/z = SE_feas + SE_top; "
                      "the separation test has size 0.05 and the power reported is that of "
                      "the non-overlap rule at the available labels.",
        "rows": dec.to_dict(orient="records")}, indent=2), encoding="utf-8")
    print(sw[["domain", "width", "n_B", "p_B", "lambda_feas", "n_for_5pct",
              "shortfall_5pct", "eps_dec", "n_dec"]].round(3).to_string(index=False))
    print()
    print(dec[["domain", "n_B", "lambda_feas", "lambda_star", "eps_available", "eps_dec",
               "n_for_decision", "power_at_available", "decision_tier_reachable",
               "report_10pct_reachable", "report_5pct_reachable"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
