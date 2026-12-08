#!/usr/bin/env python3
"""X1: a prospective acquisition program built on real outcomes.

Every real domain in the paper has a fully labelled band, so random purchase and
the 1.72:1 allocation have no real instance. That is a property of the logs, not
of the outcomes. This script hides a fraction of the real band labels under two
schemes at the same marginal rate:

  random hide     each row kept with probability r, independent of the outcome
  outcome hide    kept with probability a1 if y=1 and a0 if y=0, calibrated so
                  that the marginal kept rate equals r (an approval-like process)

Then it estimates the band rate from what remains and measures coverage of the
feasibility endpoint against the full-label truth. The outcomes and the band are
real; only the acquisition is engineered, which is precisely the one degree of
freedom a prospective program has.
"""
from __future__ import annotations

import json
import sys
from math import sqrt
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
R = 2000
RATES = [0.5, 0.8]
Z = 1.96


def endpoint(p):
    return 1 / p - 1 if 0 < p < 1 else np.nan


def wilson_ci(p, n, z=Z):
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(c - h, 1e-9), min(c + h, 1 - 1e-9)


def outcome_rates(p_b, target_rate, asymmetry=0.30):
    """pi1/pi0 = asymmetry, marginal kept rate = target_rate."""
    # p_b*pi1 + (1-p_b)*pi0 = target_rate, pi1 = asymmetry*pi0
    pi0 = target_rate / (asymmetry * p_b + (1 - p_b))
    return asymmetry * pi0, pi0


def run(domain, band_y, rate, scheme, rng):
    n = len(band_y)
    p_true = float(band_y.mean())
    truth = endpoint(p_true)
    a1, a0 = outcome_rates(p_true, rate)
    est, cov, keep = [], [], []
    for _ in range(R):
        if scheme == "random":
            keep_mask = rng.random(n) < rate
        else:
            pi = np.where(band_y == 1, a1, a0)
            keep_mask = rng.random(n) < pi
        if keep_mask.sum() < 5:
            continue
        p_hat = float(band_y[keep_mask].mean())
        lo, hi = wilson_ci(p_hat, int(keep_mask.sum()))
        lo_lam, hi_lam = 1 / hi - 1, 1 / lo - 1
        est.append(p_hat)
        cov.append(float(lo_lam <= truth <= hi_lam))
        keep.append(int(keep_mask.sum()))
    p_mean = float(np.mean(est))
    return {"domain": domain, "scheme": scheme, "target_rate": rate,
            "kept_labels": int(np.mean(keep)),
            "marginal_kept_rate": float(np.mean(keep) / n),
            "pi_given_y1": a1, "pi_given_y0": a0,
            "p_B_true": p_true, "p_B_hat": p_mean,
            "bias_pct": float((p_mean - p_true) / p_true * 100),
            "coverage_lambda_feas": float(np.mean(cov)),
            "replications": len(cov)}


def main():
    rng = np.random.default_rng(SEED)
    rows = []

    tr = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    te = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(tr)
    Xte, _, _ = build_features(te, feature_cols=cols, fill_values=fill)
    app = tr.approved.to_numpy(bool)
    sm = fit_logistic(Xtr[app], tr.y_true.to_numpy(int)[app], CFG)
    score = np.asarray(predict_logistic(sm, Xte))
    y = te.y_true.to_numpy(int)
    n = len(y); order = np.argsort(-score)
    band = np.zeros(n, bool); band[order[int(.29 * n):int(.31 * n)]] = True
    for rate in RATES:
        for scheme in ["random", "outcome"]:
            rows.append(run("E2", y[band], rate, scheme, rng))

    data = pd.read_csv(ROOT / "data" / "uci_credit.csv")
    ycol = "default payment next month"
    yu = data[ycol].to_numpy(int)
    X = data.drop(columns=[ycol, "ID"]).to_numpy(float)
    Xtr2, Xte2, ytr2, yte2 = train_test_split(X, yu, test_size=.4, random_state=SEED, stratify=yu)
    m = LogisticRegression(max_iter=1000).fit(Xtr2, ytr2)
    su = m.predict_proba(Xte2)[:, 1]
    nu = len(yte2); orderu = np.argsort(-su)
    bandu = np.zeros(nu, bool); bandu[orderu[int(.29 * nu):int(.31 * nu)]] = True
    for rate in RATES:
        for scheme in ["random", "outcome"]:
            rows.append(run("UCI", yte2[bandu], rate, scheme, rng))

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "engineered_hiding.csv", index=False)
    (OUT / "engineered_hiding.json").write_text(json.dumps({
        "note": "real outcomes, engineered acquisition; outcome-dependent rates are "
                "calibrated to the same marginal kept rate as the random arm",
        "replications": R, "rows": df.to_dict(orient="records")}, indent=2), encoding="utf-8")
    cols = ["domain", "scheme", "target_rate", "kept_labels", "p_B_hat", "bias_pct",
            "coverage_lambda_feas"]
    print(df[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
